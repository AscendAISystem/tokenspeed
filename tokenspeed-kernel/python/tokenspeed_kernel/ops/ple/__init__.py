# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Fused kernels for the PLE (predictive latent embedding) block.

Every launcher here works on the packed-free layout: a flat
``[total_tokens, ...]`` tensor plus per-token ``(req, col)`` coordinates and
per-request ``starts``, with the pre-batch state carried in a separate
``[bs, ...]`` tensor. Kernels that span the request boundary address the
virtual sequence ``[carried state | tokens]`` and pick each tap's source from
the two, so the padded ``[bs, max_len, ...]`` intermediates of the eager path
are never built.

Block configurations are static heuristics, so every launcher is CUDA-graph
capturable. PDL is enabled per launch from :func:`pdl_enabled`, matching the
rest of the package.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from tokenspeed_kernel._triton import triton as _triton
from tokenspeed_kernel.ops.ple.triton import (
    _ngram_ids_kernel,
    _ple_conv_state_kernel,
    _ple_gate_norm_kernel,
    _ple_host_gather_kernel,
    _ple_host_gather_persistent_kernel,
    _ple_page_gather_pair_kernel,
    _ple_page_scatter_kernel,
)
from tokenspeed_kernel.platform import current_platform, pdl_enabled
from tokenspeed_kernel.warmup import kernel_launcher

__all__ = [
    "ple_conv_sequences",
    "ple_gate_norm",
    "ple_host_gather",
    "ple_ngram_ids",
    "prepare_ngram_reciprocals",
    "ple_page_gather_pair",
    "ple_page_scatter",
]


# ===-----------------------------------------------------------------------===#
# Ascend torch_npu solution (R-26 self-developed op)
# ===-----------------------------------------------------------------------===#
# The PLE block has no fused Ascend kernel. The public launchers dispatch to
# these torch compositions on NPU: they keep the same contracts and are
# registered under the ``torch_npu`` solution name. This is the documented
# performance-degraded path (the project's Triton PLE kernels carry CUDA-only
# PDL primitives that triton-ascend rejects).


def _npu_ple_page_gather_pair(
    context: torch.Tensor,
    conv: torch.Tensor,
    page_ids: torch.Tensor,
    context_stride: int,
    conv_stride: int,
    context_default: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Torch composition of :func:`ple_page_gather_pair` on NPU.

    ``index_select`` reads each row through the field's own row stride; null
    pages (id 0) take ``context_default`` for the context row and zero for the
    conv row, matching the Triton kernel and the runtime's CPU fallback.
    """
    del context_stride, conv_stride  # index_select honours the tensor stride
    rows = page_ids.shape[0]
    context_out = context.new_empty((rows, *context.shape[1:]))
    conv_out = conv.new_empty((rows, *conv.shape[1:]))
    if rows == 0:
        return context_out, conv_out
    valid = page_ids > 0
    safe = page_ids.to(torch.long).clamp_min(0)
    ctx = context.index_select(0, safe)
    cv = conv.index_select(0, safe)
    context_out = torch.where(
        valid.view(-1, *([1] * (ctx.ndim - 1))),
        ctx,
        torch.full_like(ctx, context_default),
    )
    conv_out = torch.where(
        valid.view(-1, *([1] * (cv.ndim - 1))), cv, torch.zeros_like(cv)
    )
    return context_out, conv_out


def _npu_ple_page_scatter(
    field: torch.Tensor,
    page_ids: torch.Tensor,
    values: torch.Tensor,
    row_stride: int,
) -> None:
    """Torch composition of :func:`ple_page_scatter` on NPU (null pages no-op)."""
    del row_stride  # index_copy_ honours the field's own row stride
    rows = page_ids.shape[0]
    if rows == 0:
        return
    valid = page_ids > 0
    safe = page_ids.to(torch.long).clamp_min(0)
    null_row = field[0].unsqueeze(0).expand_as(values)
    stored = torch.where(
        valid.view(-1, *([1] * (values.ndim - 1))),
        values.to(field.dtype),
        null_row,
    )
    field.index_copy_(0, safe, stored)


def _npu_ple_ngram_ids(
    input_ids: torch.Tensor,
    initial: torch.Tensor,
    req: torch.Tensor,
    col: torch.Tensor,
    lengths: torch.Tensor,
    starts: torch.Tensor,
    multipliers: torch.Tensor,
    vocab_sizes: torch.Tensor,
    offsets: torch.Tensor,
    *,
    ngram_size: int,
    heads_per_ngram: int,
    eos_token_id: int,
    uniform_length: int,
    mod_reciprocals: torch.Tensor | None,
    need_tail: bool = False,
    tail_out: torch.Tensor | None = None,
    tail_block_rows: int = 0,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Torch composition of :func:`ple_ngram_ids` on NPU.

    Mirrors the reference CPU hash: each row walks left from its anchor over
    the virtual ``[carried context | tokens]`` sequence, zeroes tokens behind
    an EOS boundary, folds the SplitMix multipliers with XOR and emits every
    head's ``mixed % prime + offset`` id. ``mod_reciprocals`` is unused because
    ``torch.remainder`` matches the exact integer remainder.
    """
    del lengths, mod_reciprocals
    device = input_ids.device
    batch_size = initial.shape[0]
    context_len = ngram_size - 1
    ngram_heads = context_len * heads_per_ngram
    if uniform_length > 0:
        total = batch_size * uniform_length
        rows = torch.arange(total, device=device, dtype=torch.long)
        req = rows // uniform_length
        col = rows - req * uniform_length
        starts = (
            torch.arange(batch_size, device=device, dtype=torch.long) * uniform_length
        )
    else:
        total = input_ids.shape[0]
    ids = torch.empty((total, ngram_heads), dtype=torch.long, device=device)
    tail = (
        torch.empty((total, context_len), dtype=torch.long, device=device)
        if need_tail and tail_out is None
        else None
    )
    if total == 0:
        return ids, tail
    # Window [total, ngram_size] with the anchor in the last column (the
    # ``_ngram_ids_torch`` layout): walk ``left`` steps from the anchor.
    left = torch.arange(ngram_size - 1, -1, -1, device=device)
    aug_idx = (context_len + col.to(torch.long))[:, None] - left[None, :]
    req_idx = req.to(torch.long)[:, None].expand(total, ngram_size)
    in_init = aug_idx < context_len
    # Clamp BOTH bounds: ``aug_idx`` can reach ``context_len + (ngram_size - 1)``
    # for tokens past the carried window, which overruns ``initial``'s dim 1
    # (size ``context_len``). Those out-of-window rows are discarded by the
    # ``torch.where(in_init, ...)`` below, so reading a legal in-range row keeps
    # the semantics while avoiding an out-of-bounds read (CPU IndexError, NPU
    # IndexCheckKernel assertion / aivec 507035). ``in_init`` rows already lie
    # in ``[0, context_len - 1]`` so the clamp is a no-op for them.
    init_vals = initial.to(torch.long)[req_idx, aug_idx.clamp(0, context_len - 1)]
    tok_idx = (starts.to(torch.long)[req_idx] + (aug_idx - context_len)).clamp(
        0, total - 1
    )
    tok_vals = input_ids.to(torch.long)[tok_idx]
    contexts = torch.where(in_init, init_vals, tok_vals)
    eos = eos_token_id
    anchor = contexts[:, -1]
    mixed = anchor * multipliers[0]
    blocked = torch.zeros_like(anchor, dtype=torch.bool)
    blocks = []
    for position in range(1, ngram_size):
        tok = contexts[:, ngram_size - 1 - position]
        tok = torch.where(blocked, torch.full_like(tok, eos), tok)
        mixed = torch.bitwise_xor(mixed, tok * multipliers[position])
        blocked = blocked | (tok == eos)
        head_start = (position - 1) * heads_per_ngram
        head_end = head_start + heads_per_ngram
        sizes = vocab_sizes[head_start:head_end]
        offs = offsets[head_start:head_end]
        blocks.append(
            torch.remainder(mixed.unsqueeze(-1), sizes.view(1, -1)) + offs.view(1, -1)
        )
    if blocks:
        ids = torch.cat(blocks, dim=-1)
    tail_window = contexts[:, 1:]
    if tail_out is not None:
        dest = req.to(torch.long) * tail_block_rows + 1 + col.to(torch.long)
        tail_out[dest] = tail_window
        tail = None
    elif need_tail:
        tail = tail_window
    return ids, tail


def _npu_ple_gate_norm(
    key: torch.Tensor,
    query: torch.Tensor,
    value: torch.Tensor,
    key_weight: torch.Tensor,
    query_weight: torch.Tensor,
    conv_weight: torch.Tensor,
    *,
    hc_count: int,
    hidden_size: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Torch composition of :func:`ple_gate_norm` on NPU.

    Replicates the reference fallback: three grouped Gemma RMSNorms (multiplier
    ``1 + weight`` already folded into the passed ``gemma_weight``) and the
    signed-sqrt query-key gate, then the conv-input norm.
    """
    total = key.shape[0]
    gated = key.new_empty((total, hc_count * hidden_size))
    normalized = torch.empty_like(gated)
    if total == 0:
        return gated, normalized

    def _grouped_gemma(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        orig = x.shape
        groups = x.reshape(-1, hc_count, hidden_size).float()
        variance = groups.pow(2).mean(dim=-1, keepdim=True)
        normed = groups * torch.rsqrt(variance + eps)
        w = weight.reshape(hc_count, hidden_size).float()
        return (normed * w.unsqueeze(0)).reshape(orig).to(x.dtype)

    key_norm = _grouped_gemma(key, key_weight).unflatten(-1, (hc_count, hidden_size))
    query_norm = _grouped_gemma(query, query_weight).unflatten(
        -1, (hc_count, hidden_size)
    )
    gate = (key_norm * query_norm).sum(-1, keepdim=True) / math.sqrt(hidden_size)
    gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
    gated = (torch.sigmoid(gate) * value.unsqueeze(-2)).flatten(-2)
    normalized = _grouped_gemma(gated, conv_weight)
    return gated, normalized


def _npu_ple_conv_sequences(
    values: torch.Tensor,
    initial: torch.Tensor,
    weight: torch.Tensor,
    req: torch.Tensor,
    col: torch.Tensor,
    lengths: torch.Tensor,
    starts: torch.Tensor,
    *,
    total_tokens: int,
    batch_size: int,
    dilation: int,
    kernel_size: int,
    state_len: int,
    write_final: bool,
    weights_independent: bool,
    add_terms: tuple[torch.Tensor, ...] = (),
    windows: torch.Tensor | None = None,
    windows_block_rows: int = 0,
    scatter_windows: bool = False,
    compact_windows: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Torch composition of :func:`ple_conv_sequences` on NPU.

    Packs the variable-length batch into ``[bs, state_len + max_len, C]`` (each
    request prefixed by its carried conv window), runs one grouped dilated
    conv + SiLU, gathers the per-token outputs, folds the addends, and derives
    the trailing state / window tensors. Matches the project's reference
    fallback.
    """
    del weights_independent, starts, compact_windows
    device = values.device
    channels = values.shape[-1]
    values_c = values.contiguous()
    max_len = int(lengths.max().item()) if lengths.numel() else 0
    conv_output = torch.empty_like(values_c)
    packed = values.new_zeros((batch_size, state_len + max_len, channels))
    req_l = req.to(torch.long)
    col_l = col.to(torch.long)
    if state_len:
        packed[:, :state_len, :] = initial.transpose(1, 2).to(values.dtype)
    packed[req_l, state_len + col_l, :] = values
    packed_t = packed.transpose(1, 2).contiguous()  # [bs, C, state_len + max_len]
    conv = F.conv1d(
        packed_t,
        weight.to(values.dtype).reshape(channels, 1, kernel_size),
        dilation=dilation,
        groups=channels,
    )
    conv = F.silu(conv)
    conv_output = conv[req_l, :, col_l]
    for term in add_terms:
        conv_output = conv_output + term
    if state_len:
        windows_full = packed_t.unfold(2, state_len, 1)  # [bs, C, max_len+1, state_len]
        rows = torch.arange(batch_size, device=device)
        intermediate = windows_full[req_l, :, col_l + 1, :]
        final_conv = windows_full[rows, :, lengths.to(torch.long), :]
    else:
        intermediate = values.new_empty((total_tokens, channels, 0))
        final_conv = values.new_empty((batch_size, channels, 0))
    if not write_final:
        final_conv = values.new_empty((0, channels, state_len))
    if windows is None:
        windows_out = values.new_empty((0, channels, state_len))
    else:
        windows_out = windows
        if scatter_windows and intermediate.numel():
            windows_out[req_l * windows_block_rows + 1 + col_l] = intermediate
    return conv_output, final_conv, windows_out


def ple_host_gather(
    table: torch.Tensor,
    ids: torch.Tensor,
    out: torch.Tensor,
    vocab_start: int,
    vocab_end: int,
    scale: float | None,
    row_scale: torch.Tensor | None,
    *,
    table_shards: int,
    shard_ptrs: torch.Tensor | None = None,
) -> torch.Tensor:
    """Gather global n-gram IDs from a sharded table in pinned host memory.

    Args:
        table: Contiguous mapped host table shaped ``[local_vocab, head_dim]``.
            May be a page-locked CPU tensor or a zero-copy CUDA alias of shared
            host storage. A CUDA alias does not imply that the bytes occupy HBM.
        ids: Device int64 global row IDs in any shape; flattened for lookup.
        out: Device output with ``ids.numel() * head_dim`` elements, reshapeable
            to ``[ids.numel(), head_dim]``. Rows outside this shard are zeroed.
        vocab_start: Inclusive global ID of the first local table row.
        vocab_end: Exclusive global ID after the last local table row.
        scale: Per-tensor dequantization factor for an offline FP8 table, or
            ``None`` when using per-row scaling or compute-dtype storage.
        row_scale: Device tensor with one dequantization factor per local row
            for an online-quantized FP8 table, or ``None`` for scalar scaling
            or compute-dtype storage. Unsupported with shard_ptrs.
        shard_ptrs: Optional device int64 array of mapped shard addresses in vocab order.
            All shards have the same physical row count as table, including padding.
        table_shards: Number of table partitions, or one for a complete table.
            Large lookups can be sorted when the table has one partition.

    Returns:
        The supplied ``out`` tensor, filled with gathered and dequantized rows.
    """

    if shard_ptrs is not None and row_scale is not None:
        raise ValueError("row_scale is unsupported with shard_ptrs")
    if table_shards < 1:
        raise ValueError("table_shards must be positive")
    rows = ids.numel()
    if rows == 0:
        return out
    head_dim = out.shape[-1]
    flat_ids = ids.reshape(-1)
    if shard_ptrs is None and table_shards == 1 and rows >= 131072:
        block_rows = 32
        sms = torch.cuda.get_device_properties(ids.device).multi_processor_count
        grid = min(_triton.cdiv(rows, block_rows), sms)
        flat_ids, destination = torch.sort(flat_ids)
        _ple_host_gather_persistent_kernel[(grid,)](
            current_platform().device_visible_data_ptr(table),
            flat_ids,
            scale if scale is not None else 1.0,
            row_scale if row_scale is not None else out,
            out.view(rows, head_dim),
            head_dim,
            vocab_start,
            vocab_end,
            rows,
            grid,
            destination,
            IS_FP8=table.dtype == torch.float8_e4m3fn,
            HAS_SCALE=row_scale is not None or scale is not None,
            ROW_SCALE=row_scale is not None,
            BLOCK_D=_triton.next_power_of_2(head_dim),
            BLOCK_R=block_rows,
            num_warps=8,
        )
        return out
    block_rows = 4 if rows >= 256 else 1
    _ple_host_gather_kernel[(_triton.cdiv(rows, block_rows),)](
        (
            current_platform().device_visible_data_ptr(table)
            if shard_ptrs is None
            else shard_ptrs
        ),
        flat_ids,
        scale if scale is not None else 1.0,
        row_scale if row_scale is not None else out,
        out.view(rows, head_dim),
        head_dim,
        vocab_start,
        vocab_end,
        rows,
        SHARD_ROWS=table.shape[0] if shard_ptrs is not None else 0,
        IS_FP8=table.dtype == torch.float8_e4m3fn,
        HAS_SCALE=row_scale is not None or scale is not None,
        ROW_SCALE=row_scale is not None,
        BLOCK_D=_triton.next_power_of_2(head_dim),
        BLOCK_R=block_rows,
        num_warps=block_rows,
    )
    return out


def prepare_ngram_reciprocals(
    vocab_sizes: list[int], *, device: torch.device
) -> torch.Tensor:
    """Prepare exact unsigned reciprocal parameters from host-known moduli.

    Each size must be in [1, 2**63). Call once outside graph capture, and keep
    the result paired with the identical device vocab_sizes tensor.
    """
    if any(not 1 <= size < 2**63 for size in vocab_sizes):
        raise ValueError("ngram moduli must be positive signed int64 values")
    return torch.tensor(
        [0 if size == 1 else (1 << 64) // size for size in vocab_sizes],
        dtype=torch.uint64,
        device=device,
    )


def ple_ngram_ids(
    input_ids: torch.Tensor,
    initial: torch.Tensor,
    req: torch.Tensor,
    col: torch.Tensor,
    lengths: torch.Tensor,
    starts: torch.Tensor,
    multipliers: torch.Tensor,
    vocab_sizes: torch.Tensor,
    offsets: torch.Tensor,
    *,
    ngram_size: int,
    heads_per_ngram: int,
    eos_token_id: int,
    uniform_length: int,
    mod_reciprocals: torch.Tensor | None,
    need_tail: bool = False,
    tail_out: torch.Tensor | None = None,
    tail_block_rows: int = 0,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Hash one n-gram id per head straight from the flat token stream.

    Args:
        input_ids: Flat token ids shaped ``[total_tokens]``.
        initial: Carried context ids shaped ``[bs, ngram_size - 1]``.
        req: Owning request index per token row.
        col: Position within the request per token row.
        lengths: Number of tokens in each request.
        starts: First flat row of each request, shaped ``[bs]``.
        multipliers: Int64 SplitMix multipliers shaped ``[ngram_size]``.
        vocab_sizes: Per-head hash moduli shaped ``[ngram_heads]``.
        offsets: Per-head id base shaped ``[ngram_heads]``.
        ngram_size: Window width, including the anchor.
        heads_per_ngram: Independent hash heads per window position.
        eos_token_id: Token that blocks the window from reaching further left.
        uniform_length: Common request length to derive and write the index
            tensors in this kernel, or zero when the tensors are already filled.
        mod_reciprocals: Explicitly select exact integer reciprocal remainder;
            uint64 floor(2**64 / size) per head (zero for size one), prepared
            from the same positive sizes. None selects the division baseline.
        need_tail: Also return the packed raw trailing windows.
        tail_out: Optional verify scratch receiving carried and trailing contexts.
        tail_block_rows: Rows reserved per request in ``tail_out``.

    Returns:
        A pair of the int64 ids shaped ``[total_tokens, ngram_heads]`` and, when
        ``need_tail`` is set, the raw window shaped
        ``[total_tokens, ngram_size - 1]`` (``None`` otherwise).
    """

    if need_tail and tail_out is not None:
        raise ValueError("need_tail and tail_out are mutually exclusive")
    total = input_ids.shape[0]
    batch_size = initial.shape[0]
    if uniform_length < 0 or (uniform_length and total != batch_size * uniform_length):
        raise ValueError("uniform_length must cover every input token")
    device = input_ids.device
    context_len = ngram_size - 1
    ngram_heads = context_len * heads_per_ngram
    if mod_reciprocals is not None and (
        mod_reciprocals.dtype != torch.uint64
        or mod_reciprocals.device != device
        or mod_reciprocals.shape != (ngram_heads,)
        or not mod_reciprocals.is_contiguous()
    ):
        raise ValueError("mod_reciprocals must be a contiguous uint64 per-head tensor")
    ids = torch.empty((total, ngram_heads), dtype=torch.long, device=device)
    tail = (
        torch.empty((total, context_len), dtype=torch.long, device=device)
        if need_tail
        else None
    )
    scatter_tail = tail_out is not None
    if scatter_tail:
        if (
            tail_out.device != device
            or tail_out.dtype != initial.dtype
            or not tail_out.is_contiguous()
            or tail_out.ndim != 2
            or tail_out.shape[1] != context_len
        ):
            raise ValueError("tail_out must be a contiguous context scratch tensor")
        if tail_block_rows <= 0 or tail_out.shape[0] < batch_size * tail_block_rows:
            raise ValueError("tail_out is smaller than the requested block layout")
    if current_platform().is_npu:
        return _npu_ple_ngram_ids(
            input_ids,
            initial,
            req,
            col,
            lengths,
            starts,
            multipliers,
            vocab_sizes,
            offsets,
            ngram_size=ngram_size,
            heads_per_ngram=heads_per_ngram,
            eos_token_id=eos_token_id,
            uniform_length=uniform_length,
            mod_reciprocals=mod_reciprocals,
            need_tail=need_tail,
            tail_out=tail_out,
            tail_block_rows=tail_block_rows,
        )
    work_items = max(total, batch_size) if scatter_tail else total
    if work_items == 0:
        return ids, tail
    work_items *= ngram_heads
    block = min(256, max(32, _triton.next_power_of_2(work_items)))
    use_pdl = pdl_enabled()
    kernel_launcher(_ngram_ids_kernel, (_triton.cdiv(work_items, block),))(
        input_ids.contiguous(),
        initial.contiguous(),
        req,
        col,
        lengths,
        starts,
        multipliers,
        vocab_sizes,
        offsets,
        mod_reciprocals if mod_reciprocals is not None else vocab_sizes,
        ids,
        tail_out if scatter_tail else tail if need_tail else ids,
        total,
        batch_size,
        tail_block_rows,
        eos_token_id,
        N=ngram_size,
        HPN=heads_per_ngram,
        H=ngram_heads,
        uniform_length=uniform_length,
        WRITE_TAIL=need_tail or scatter_tail,
        SCATTER_TAIL=scatter_tail,
        USE_RECIPROCAL=mod_reciprocals is not None,
        ENABLE_PDL=use_pdl,
        BLOCK=block,
        num_warps=1 if block <= 32 else 4,
        **({"launch_pdl": True} if use_pdl else {}),
    )
    return ids, tail


def ple_page_gather_pair(
    context: torch.Tensor,
    conv: torch.Tensor,
    page_ids: torch.Tensor,
    context_stride: int,
    conv_stride: int,
    context_default: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Read context and convolution state for the same page IDs in one launch."""

    rows = page_ids.shape[0]
    context_out = context.new_empty((rows, *context.shape[1:]))
    conv_out = conv.new_empty((rows, *conv.shape[1:]))
    if rows == 0:
        return context_out, conv_out
    if current_platform().is_npu:
        return _npu_ple_page_gather_pair(
            context,
            conv,
            page_ids,
            context_stride,
            conv_stride,
            context_default,
        )
    context_numel = context_out[0].numel()
    conv_numel = conv_out[0].numel()
    block = min(1024, _triton.next_power_of_2(max(context_numel, conv_numel)))
    use_pdl = pdl_enabled()
    _ple_page_gather_pair_kernel[
        (rows, _triton.cdiv(max(context_numel, conv_numel), block))
    ](
        context,
        conv,
        page_ids,
        context_out,
        conv_out,
        context_default,
        context_stride,
        conv_stride,
        CONTEXT_N=context_numel,
        CONV_N=conv_numel,
        ENABLE_PDL=use_pdl,
        BLOCK=block,
        **({"launch_pdl": True} if use_pdl else {}),
    )
    return context_out, conv_out


def ple_page_scatter(
    field: torch.Tensor,
    page_ids: torch.Tensor,
    values: torch.Tensor,
    row_stride: int,
) -> None:
    """Store one row per page id, skipping null pages.

    Args:
        field: Cache field whose first dimension is indexed by page id.
        page_ids: One page id per input row; id 0 is the null page.
        values: Rows to store, shaped ``[len(page_ids), *field.shape[1:]]``.
        row_stride: Element stride between pages.
    """

    rows = page_ids.shape[0]
    if rows == 0:
        return
    if current_platform().is_npu:
        _npu_ple_page_scatter(field, page_ids, values, row_stride)
        return
    numel = values[0].numel()
    block = min(1024, _triton.next_power_of_2(numel))
    use_pdl = pdl_enabled()
    _ple_page_scatter_kernel[(rows, _triton.cdiv(numel, block))](
        field,
        page_ids,
        values.contiguous(),
        row_stride,
        numel,
        ENABLE_PDL=use_pdl,
        BLOCK=block,
        **({"launch_pdl": True} if use_pdl else {}),
    )


def ple_conv_sequences(
    values: torch.Tensor,
    initial: torch.Tensor,
    weight: torch.Tensor,
    req: torch.Tensor,
    col: torch.Tensor,
    lengths: torch.Tensor,
    starts: torch.Tensor,
    *,
    total_tokens: int,
    batch_size: int,
    dilation: int,
    kernel_size: int,
    state_len: int,
    write_final: bool,
    weights_independent: bool,
    add_terms: tuple[torch.Tensor, ...] = (),
    windows: torch.Tensor | None = None,
    windows_block_rows: int = 0,
    scatter_windows: bool = False,
    compact_windows: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Dilated depthwise conv + SiLU, plus the state carried to the next step.

    Args:
        values: Flat conv input shaped ``[total_tokens, channels]``.
        initial: Carried conv state shaped ``[bs, channels, state_len]``.
        weight: Depthwise taps shaped ``[channels, kernel_size]``.
        req: Owning request index per token row.
        col: Position within the request per token row.
        lengths: Token count per request, shaped ``[bs]``.
        starts: First flat row of each request, shaped ``[bs]``.
        total_tokens: Real rows of ``values``. A padded-bucket replay passes
            more rows than that, whose tail is filler: those output rows stay
            untouched rather than being computed.
        batch_size: Number of requests, i.e. the row count of ``initial``.
        dilation: Stride between consecutive taps.
        kernel_size: Number of taps.
        state_len: Width of the carried state, ``(kernel_size - 1) * dilation``.
        write_final: Produce trailing request states. Verify may disable this
            while still writing carried rows and all rollback windows.
        weights_independent: Weights are ready independently of the preceding
            kernel. Enables pre-wait loads unless contiguity requires a copy.
        add_terms: Up to two full-width addends folded into the epilogue, each
            applied in order with a round to the output dtype in between. Only
            the last dimension has to be dense.
        windows: Destination for sliding state windows. ``None`` skips them.
        windows_block_rows: Rows per request in ``windows`` when scattering.
        compact_windows: Keep one channel vector per candidate in scattered
            verify scratch. The carried state remains in the first row.
        scatter_windows: Place carried state in each block's first row and token
            windows at ``req * windows_block_rows + 1 + col`` instead of packed
            rows.

    Returns:
        A triple of the conv output shaped like ``values``, the trailing state
        shaped ``[bs, channels, state_len]`` (zero rows if disabled), and the
        window tensor (an empty placeholder when ``windows`` is ``None``).
    """

    if compact_windows and not scatter_windows:
        raise ValueError("compact layout requires scattered verify scratch")
    if len(add_terms) > 2:
        raise ValueError("the fused conv epilogue folds at most two addends")
    channels = values.shape[-1]
    initial_c = initial.contiguous()
    values_c = values.contiguous()
    conv_output = torch.empty_like(values_c)
    # Row strides let strided addends feed the kernel without a contiguity
    # copy; only the last dim must be dense. Unused slots alias values_c,
    # which the ADD_* constexprs keep unread.
    addends = [
        term if term.stride(-1) == 1 else term.contiguous() for term in add_terms
    ]
    gated = addends[0] if len(addends) > 0 else values_c
    residual = addends[1] if len(addends) > 1 else values_c
    if windows is None:
        if scatter_windows:
            raise ValueError("scatter_windows requires a windows destination")
        # Dummy target: WRITE_WINDOWS=False never stores through it. Decode
        # and non-verify prefill skip the [T, C, state_len] materialization.
        windows = values.new_empty((0, channels, state_len))
        write_windows = False
    else:
        # The kernel addresses rows as a dense [rows, C, state_len] block, and
        # a copy would silently drop the writes, so refuse anything else
        # rather than repack.
        if (
            windows.device != values.device
            or not windows.is_contiguous()
            or windows.ndim != 3
            or tuple(windows.shape[1:]) != (channels, state_len)
        ):
            raise ValueError("windows must be a contiguous state-window tensor")
        if scatter_windows and (
            windows_block_rows <= 0
            or windows.shape[0] < batch_size * windows_block_rows
        ):
            raise ValueError("windows is smaller than the requested block layout")
        write_windows = True
    if current_platform().is_npu:
        return _npu_ple_conv_sequences(
            values,
            initial,
            weight,
            req,
            col,
            lengths,
            starts,
            total_tokens=total_tokens,
            batch_size=batch_size,
            dilation=dilation,
            kernel_size=kernel_size,
            state_len=state_len,
            write_final=write_final,
            weights_independent=weights_independent,
            add_terms=add_terms,
            windows=windows,
            windows_block_rows=windows_block_rows,
            scatter_windows=scatter_windows,
            compact_windows=compact_windows,
        )
    tiled = (
        total_tokens >= 1024
        and channels >= 1024
        and not write_windows
        and values.dtype == torch.bfloat16
        and current_platform().is_blackwell
    )
    block_t, block_c = (8, 128) if tiled else (1, 256)
    use_pdl = pdl_enabled()
    pdl_kwargs = {"launch_pdl": True} if use_pdl else {}
    final_conv = values.new_empty(
        (batch_size if write_final else 0, channels, state_len)
    )
    work_items = max(
        _triton.cdiv(total_tokens, block_t),
        batch_size if write_final or scatter_windows else 0,
    )
    if work_items:
        grid = (work_items, _triton.cdiv(channels, block_c))
        kernel_launcher(_ple_conv_state_kernel, grid)(
            values_c,
            initial_c,
            weight.contiguous(),
            req,
            col,
            lengths,
            starts,
            conv_output,
            final_conv,
            windows,
            gated,
            residual,
            windows_block_rows,
            gated.stride(0),
            residual.stride(0),
            channels,
            TOTAL=total_tokens,
            BATCH=batch_size,
            D=dilation,
            K=kernel_size,
            STATE=state_len,
            WRITE_WINDOWS=write_windows,
            SCATTER_WINDOWS=scatter_windows,
            WRITE_FINAL=write_final,
            WEIGHTS_INDEPENDENT=weights_independent and weight.is_contiguous(),
            ADD_GATED=len(addends) > 0,
            ADD_RESIDUAL=len(addends) > 1,
            ENABLE_PDL=use_pdl,
            BLOCK_C=block_c,
            BLOCK_T=block_t,
            COMPACT_WINDOWS=compact_windows,
            **pdl_kwargs,
        )
    return conv_output, final_conv, windows


def ple_gate_norm(
    key: torch.Tensor,
    query: torch.Tensor,
    value: torch.Tensor,
    key_weight: torch.Tensor,
    query_weight: torch.Tensor,
    conv_weight: torch.Tensor,
    *,
    hc_count: int,
    hidden_size: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fuse the three grouped Gemma RMSNorms and the query-key gate.

    Args:
        key: Key stream shaped ``[total_tokens, hc_count * hidden_size]``. Only
            the last dimension has to be dense.
        query: Query stream with the same shape as ``key``.
        value: Value stream shaped ``[total_tokens, hidden_size]``, shared by
            every branch.
        key_weight: Grouped Gemma gamma for the key norm, shaped
            ``[hc_count * hidden_size]``.
        query_weight: Grouped Gemma gamma for the query norm.
        conv_weight: Grouped Gemma gamma for the conv-input norm.
        hc_count: Number of hyper-connection branches.
        hidden_size: Width of one branch.
        eps: Epsilon shared by the three norms.

    Returns:
        A pair of the gated value stream and its normalized form, both shaped
        ``[total_tokens, hc_count * hidden_size]``.
    """

    total = key.shape[0]
    gated = key.new_empty((total, hc_count * hidden_size))
    normalized = torch.empty_like(gated)
    if total == 0:
        return gated, normalized
    if current_platform().is_npu:
        return _npu_ple_gate_norm(
            key,
            query,
            value,
            key_weight,
            query_weight,
            conv_weight,
            hc_count=hc_count,
            hidden_size=hidden_size,
            eps=eps,
        )
    # Row strides let kv_proj's split views feed the kernel without a
    # contiguity copy; only the last dim must be dense.
    if key.stride(-1) != 1:
        key = key.contiguous()
    if query.stride(-1) != 1:
        query = query.contiguous()
    if value.stride(-1) != 1:
        value = value.contiguous()
    use_pdl = pdl_enabled()
    _ple_gate_norm_kernel[(total, hc_count)](
        key,
        query,
        value,
        key_weight,
        query_weight,
        conv_weight,
        gated,
        normalized,
        eps,
        1.0 / math.sqrt(hidden_size),
        key.stride(0),
        query.stride(0),
        value.stride(0),
        HC=hc_count,
        D=hidden_size,
        ENABLE_PDL=use_pdl,
        BLOCK_D=_triton.next_power_of_2(hidden_size),
        **({"launch_pdl": True} if use_pdl else {}),
    )
    return gated, normalized


# ===-----------------------------------------------------------------------===#
# Ascend torch_npu registrations (R-26 注册落位)
# ===-----------------------------------------------------------------------===#
# The public PLE launchers dispatch to the torch compositions on NPU above;
# these registrations publish the solution under the standard kernel-solution
# name so platform-aware selection and tooling see the Ascend implementation.
if current_platform().is_npu:
    from tokenspeed_kernel.platform import CapabilityRequirement
    from tokenspeed_kernel.registry import Priority, register_kernel
    from tokenspeed_kernel.signature import format_signatures

    _ASCEND_CAP = CapabilityRequirement(vendors=frozenset({"ascend"}))
    _PLE_FLOAT = {torch.bfloat16, torch.float16, torch.float32}

    @register_kernel(
        "ple",
        "ple_ngram_ids",
        name="torch_npu_ple_ngram_ids",
        solution="torch_npu",
        capability=_ASCEND_CAP,
        priority=Priority.PORTABLE,
        signatures=format_signatures(
            ("input_ids", "initial", "req", "col", "lengths", "starts"),
            "dense",
            {torch.int64},
        ),
    )
    def torch_npu_ple_ngram_ids(*args, **kwargs):
        return _npu_ple_ngram_ids(*args, **kwargs)

    @register_kernel(
        "ple",
        "ple_gate_norm",
        name="torch_npu_ple_gate_norm",
        solution="torch_npu",
        capability=_ASCEND_CAP,
        priority=Priority.PORTABLE,
        signatures=format_signatures(
            ("key", "query", "value", "key_weight", "query_weight", "conv_weight"),
            "dense",
            _PLE_FLOAT,
        ),
    )
    def torch_npu_ple_gate_norm(*args, **kwargs):
        return _npu_ple_gate_norm(*args, **kwargs)

    @register_kernel(
        "ple",
        "ple_page_gather_pair",
        name="torch_npu_ple_page_gather_pair",
        solution="torch_npu",
        capability=_ASCEND_CAP,
        priority=Priority.PORTABLE,
        signatures=format_signatures(("context", "conv"), "dense", _PLE_FLOAT),
    )
    def torch_npu_ple_page_gather_pair(*args, **kwargs):
        return _npu_ple_page_gather_pair(*args, **kwargs)

    @register_kernel(
        "ple",
        "ple_page_scatter",
        name="torch_npu_ple_page_scatter",
        solution="torch_npu",
        capability=_ASCEND_CAP,
        priority=Priority.PORTABLE,
        signatures=format_signatures(("field", "values"), "dense", _PLE_FLOAT),
    )
    def torch_npu_ple_page_scatter(*args, **kwargs):
        return _npu_ple_page_scatter(*args, **kwargs)

    @register_kernel(
        "ple",
        "ple_conv_sequences",
        name="torch_npu_ple_conv_sequences",
        solution="torch_npu",
        capability=_ASCEND_CAP,
        priority=Priority.PORTABLE,
        signatures=format_signatures(
            ("values", "initial", "weight"), "dense", _PLE_FLOAT
        ),
    )
    def torch_npu_ple_conv_sequences(*args, **kwargs):
        return _npu_ple_conv_sequences(*args, **kwargs)
