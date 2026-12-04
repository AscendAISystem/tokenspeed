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

"""Ascend multi-head attention kernels."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
import torch_npu

# Head dims `npu_fused_infer_attention_score` serves on every layout it is
# asked for here (TND prefill/extend, BSH decode). Anything else (for example
# Qwen3.5's head_dim 256) fails the op's own 64/128/192 check with 561002, so
# those shapes fall back to the torch paths below.
_FIA_HEAD_DIMS = frozenset({64, 128, 192})

_CAUSAL_MASKS: dict[torch.device, torch.Tensor] = {}


def _causal_mask(device: torch.device) -> torch.Tensor:
    mask = _CAUSAL_MASKS.get(device)
    if mask is None:
        # Warmup must allocate the shared mask outside the graph private pool.
        # Every layer and batch bucket reads it across graph releases.
        if torch.npu.is_current_stream_capturing():
            raise RuntimeError("Initialize the Ascend causal mask before capture")
        mask = torch.triu(
            torch.ones((2048, 2048), dtype=torch.bool, device=device), diagonal=1
        )
        _CAUSAL_MASKS[device] = mask
    return mask


def _scale(q: torch.Tensor, softmax_scale: float | None) -> float:
    return softmax_scale if softmax_scale is not None else 1.0 / math.sqrt(q.shape[-1])


def _check_options(
    *,
    window_left: int,
    logit_cap: float,
    sinks: torch.Tensor | None,
    return_lse: bool,
) -> None:
    if window_left >= 0:
        raise NotImplementedError("Ascend MHA does not support sliding windows")
    if logit_cap:
        raise NotImplementedError("Ascend MHA does not support logit caps")
    if sinks is not None:
        raise NotImplementedError("Ascend MHA does not support attention sinks")
    if return_lse:
        raise NotImplementedError("Ascend MHA does not return LSE")


# --- head_dim fallbacks ------------------------------------------------------
#
# ``npu_fused_infer_attention_score`` only accepts query/key/value head dims of
# 64/128/192, so larger head dims (Qwen3.5 uses 256) return error 561002. The
# three helpers below cover the prefill, extend and decode shapes with torch
# ops instead. GQA is handled explicitly, and the decode variant stays on
# plain matmul + masked softmax because ``scaled_dot_product_attention``
# launches on a side stream that ACL Graph capture rejects (107025).


def _gather_paged_rows(cache: torch.Tensor, page_table_row: torch.Tensor) -> torch.Tensor:
    """Materialise one request's dense ``[S, num_kv_heads, head_dim]`` rows.

    ``cache`` is ``[num_pages, page_size, num_kv_heads, head_dim]`` and
    ``page_table_row`` lists the request's page ids in order. Any trailing
    rows past the request's real length are harmless gathers the caller
    truncates.
    """
    block_size = cache.shape[1]
    pages = page_table_row.long()
    rows = (
        pages.unsqueeze(-1) * block_size
        + torch.arange(block_size, device=cache.device)
    ).reshape(-1)
    return cache.flatten(0, 1)[rows]


def _mha_prefill_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_cpu: list[int],
    softmax_scale: float | None,
) -> torch.Tensor:
    """Causal packed prefill through per-sequence torch SDPA.

    Each packed sequence attends only its own causal block; the per-sequence
    outputs are concatenated back into the packed ``[total_tokens, heads,
    head_dim]`` layout. Slices of a fused qkv view are non-contiguous, so the
    helper materialises each sequence before SDPA.
    """
    scale = _scale(q, softmax_scale)
    outputs = []
    for seq in range(len(cu_seqlens_cpu) - 1):
        start = cu_seqlens_cpu[seq]
        end = cu_seqlens_cpu[seq + 1]
        if end <= start:
            continue
        # SDPA wants [batch, heads, seq, dim].
        q_i = q[start:end].contiguous().unsqueeze(0).transpose(1, 2)
        k_i = k[start:end].contiguous().unsqueeze(0).transpose(1, 2)
        v_i = v[start:end].contiguous().unsqueeze(0).transpose(1, 2)
        out_i = F.scaled_dot_product_attention(
            q_i, k_i, v_i, is_causal=True, enable_gqa=True, scale=scale
        )
        outputs.append(out_i[0].transpose(0, 1))
    if not outputs:
        return q.contiguous()
    return torch.cat(outputs, dim=0)


def _mha_extend_sdpa(
    q: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    is_causal: bool,
    softmax_scale: float | None,
) -> torch.Tensor:
    """Cached-prefix extend through per-request torch SDPA.

    The prologue writes the new K/V into the cache before attention, so each
    request's query tail aligns with the tail of its dense cache. A causal
    query at local position ``t`` has global position ``prefix_len + t`` and
    therefore attends keys ``j < prefix_len + t + 1``.
    """
    scale = _scale(q, softmax_scale)
    cu_q_cpu = [int(x) for x in cu_seqlens_q.tolist()]
    seq_lens_cpu = [int(x) for x in cache_seqlens.tolist()]
    gathered = page_table.shape[1] * k_cache.shape[1]
    outputs = []
    for req in range(len(seq_lens_cpu)):
        start = cu_q_cpu[req]
        end = cu_q_cpu[req + 1]
        extend_len = end - start
        if extend_len <= 0:
            continue
        seq_len = min(seq_lens_cpu[req], gathered)
        prefix_len = seq_len - extend_len
        k_dense = _gather_paged_rows(k_cache, page_table[req])[:seq_len]
        v_dense = _gather_paged_rows(v_cache, page_table[req])[:seq_len]
        q_i = q[start:end].contiguous().unsqueeze(0).transpose(1, 2)
        k_i = k_dense.unsqueeze(0).transpose(1, 2)
        v_i = v_dense.unsqueeze(0).transpose(1, 2)
        if is_causal:
            queries = torch.arange(extend_len, device=q.device)
            keys = torch.arange(seq_len, device=q.device)
            attn_mask = keys[None, :] < (prefix_len + queries[:, None] + 1)
            out_i = F.scaled_dot_product_attention(
                q_i, k_i, v_i, attn_mask=attn_mask, enable_gqa=True, scale=scale
            )
        else:
            out_i = F.scaled_dot_product_attention(
                q_i, k_i, v_i, enable_gqa=True, scale=scale
            )
        outputs.append(out_i[0].transpose(0, 1))
    if not outputs:
        return q.contiguous()
    return torch.cat(outputs, dim=0)


def _mha_decode_fallback(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    softmax_scale: float | None,
    max_seqlen_q: int = 1,
) -> torch.Tensor:
    """Graph-capturable decode through manual grouped attention.

    ``scaled_dot_product_attention`` is not ACL Graph capturable (it launches
    on a side stream; capture ends with 107025), so the fixed-shape decode
    fallback is plain matmul + masked softmax. Every input read is a device
    tensor, so a replayed graph sees the refreshed page table and sequence
    lengths in place rather than the values captured.

    ``max_seqlen_q`` > 1 is a compact speculative decode: ``q`` packs
    ``q_len`` uniformly spaced rows per request and row ``r`` attends the
    causal keys ``[0, seq_len - q_len + 1 + r)`` (the committed prefix plus
    the draft rows up to itself), matching the portable decode kernel's
    ``row_end = max(seq_len - (q_len - 1 - q_pos), 0)``.
    """
    total_rows, num_q_heads, head_dim = q.shape
    batch_size = cache_seqlens.shape[0]
    q_len = max_seqlen_q
    assert total_rows == batch_size * q_len, (
        f"decode q rows {total_rows} != batch {batch_size} * q_len {q_len}"
    )
    block_size = k_cache.shape[1]
    num_kv_heads = k_cache.shape[2]
    max_keys = page_table.shape[1] * block_size
    scale = _scale(q, softmax_scale)

    # Paged -> dense [batch, num_kv_heads, max_keys, head_dim] gather.
    rows = (
        page_table.unsqueeze(-1) * block_size
        + torch.arange(block_size, device=page_table.device, dtype=page_table.dtype)
    ).reshape(batch_size, max_keys)
    k_dense = k_cache.flatten(0, 1)[rows.long()].transpose(1, 2)
    v_dense = v_cache.flatten(0, 1)[rows.long()].transpose(1, 2)

    # Split the q heads into their KV group so the grouped matmul never
    # materialises [batch, max_keys, num_q_heads, dim]. k_dense/v_dense are
    # already [B, KV, max_keys, D].
    group_size = num_q_heads // num_kv_heads
    q_g = q.reshape(batch_size, q_len, num_kv_heads, group_size, head_dim)
    scores = torch.einsum("bqkgd,bkmd->bqkgm", q_g, k_dense) * scale
    # Row r of a request sees seq_len - q_len + 1 + r causal keys.
    row_off = torch.arange(q_len, device=cache_seqlens.device)
    limit = cache_seqlens[:, None] - (q_len - 1) + row_off[None, :]  # [B, q_len]
    valid = (
        torch.arange(max_keys, device=cache_seqlens.device)[None, None, :]
        < limit[:, :, None]
    )
    scores = scores.masked_fill(
        ~valid[:, :, None, None, :], torch.finfo(scores.dtype).min
    )
    probs = torch.softmax(scores, dim=-1)
    out = torch.einsum("bqkgm,bkmd->bqkgd", probs, v_dense)
    return out.reshape(total_rows, num_q_heads, head_dim)


def mha_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.Tensor,
    cu_seqlens_cpu: list[int],
    max_seqlen: int,
    window_left: int = -1,
    logit_cap: float = 0.0,
    sinks: torch.Tensor | None = None,
    return_lse: bool = False,
    softmax_scale: float | None = None,
) -> torch.Tensor:
    """Run causal variable-length MHA over uncached K/V."""
    del cu_seqlens, max_seqlen
    _check_options(
        window_left=window_left,
        logit_cap=logit_cap,
        sinks=sinks,
        return_lse=return_lse,
    )
    if q.shape[-1] not in _FIA_HEAD_DIMS:
        return _mha_prefill_sdpa(q, k, v, cu_seqlens_cpu, softmax_scale)
    # q/k/v usually arrive as views split out of one fused qkv projection, and
    # the non-paged FIA path rejects non-contiguous inputs.
    output, _ = torch_npu.npu_fused_infer_attention_score(
        q.contiguous(),
        k.contiguous(),
        v.contiguous(),
        atten_mask=_causal_mask(q.device),
        actual_seq_lengths=cu_seqlens_cpu[1:],
        actual_seq_lengths_kv=cu_seqlens_cpu[1:],
        num_heads=q.shape[1],
        num_key_value_heads=k.shape[1],
        scale=_scale(q, softmax_scale),
        input_layout="TND",
        sparse_mode=2,
    )
    return output


def mha_extend_with_kvcache(
    q: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_kv: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    is_causal: bool = False,
    window_left: int = -1,
    logit_cap: float = 0.0,
    sinks: torch.Tensor | None = None,
    return_lse: bool = False,
    softmax_scale: float | None = None,
    q_scale: torch.Tensor | None = None,
    k_scale: torch.Tensor | None = None,
    v_scale: torch.Tensor | None = None,
    enable_pdl: bool = False,
) -> torch.Tensor:
    """Run variable-length MHA over a paged K/V cache."""
    del cu_seqlens_kv, max_seqlen_q, max_seqlen_k, enable_pdl
    _check_options(
        window_left=window_left,
        logit_cap=logit_cap,
        sinks=sinks,
        return_lse=return_lse,
    )
    if q_scale is not None or k_scale is not None or v_scale is not None:
        raise NotImplementedError("Ascend MHA does not support scaled FP8 cache")
    if q.shape[-1] not in _FIA_HEAD_DIMS:
        return _mha_extend_sdpa(
            q,
            cu_seqlens_q,
            k_cache,
            v_cache,
            page_table,
            cache_seqlens,
            is_causal,
            softmax_scale,
        )

    output, _ = torch_npu.npu_fused_infer_attention_score(
        q,
        k_cache.flatten(2),
        v_cache.flatten(2),
        atten_mask=_causal_mask(q.device) if is_causal else None,
        actual_seq_lengths=cu_seqlens_q[1:],
        actual_seq_lengths_kv=cache_seqlens,
        block_table=page_table,
        num_heads=q.shape[1],
        num_key_value_heads=k_cache.shape[2],
        scale=_scale(q, softmax_scale),
        input_layout="TND",
        sparse_mode=3 if is_causal else 0,
        block_size=k_cache.shape[1],
    )
    return output


def mha_decode_with_kvcache(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    max_seqlen_k: int,
    max_seqlen_q: int = 1,
    window_left: int = -1,
    logit_cap: float = 0.0,
    sinks: torch.Tensor | None = None,
    return_lse: bool = False,
    softmax_scale: float | None = None,
    q_scale: torch.Tensor | None = None,
    k_scale: torch.Tensor | None = None,
    v_scale: torch.Tensor | None = None,
    enable_pdl: bool = False,
) -> torch.Tensor:
    """Run fixed-shape, graph-capturable decode over a paged K/V cache."""
    _check_options(
        window_left=window_left,
        logit_cap=logit_cap,
        sinks=sinks,
        return_lse=return_lse,
    )
    if q_scale is not None or k_scale is not None or v_scale is not None:
        raise NotImplementedError("Ascend MHA does not support scaled FP8 cache")
    if max_seqlen_q != 1 or q.shape[-1] not in _FIA_HEAD_DIMS:
        # Compact speculative decode (q_len > 1) or a head dim FIA rejects
        # (256): the manual grouped fallback applies the causal per-row mask
        # and is graph-capturable.
        return _mha_decode_fallback(
            q,
            k_cache,
            v_cache,
            page_table,
            cache_seqlens,
            softmax_scale,
            max_seqlen_q=max_seqlen_q,
        ).reshape_as(q)

    del max_seqlen_k, enable_pdl
    batch_size = cache_seqlens.shape[0]
    actual_seq_lengths_kv = (
        [1] * batch_size if torch.npu.is_current_stream_capturing() else cache_seqlens
    )
    output, _ = torch_npu.npu_fused_infer_attention_score(
        q.reshape(batch_size, 1, -1),
        k_cache.flatten(2),
        v_cache.flatten(2),
        actual_seq_lengths_kv=actual_seq_lengths_kv,
        block_table=page_table,
        num_heads=q.shape[1],
        num_key_value_heads=k_cache.shape[2],
        scale=_scale(q, softmax_scale),
        input_layout="BSH",
        block_size=k_cache.shape[1],
    )
    return output.reshape_as(q)


__all__ = [
    "mha_decode_with_kvcache",
    "mha_extend_with_kvcache",
    "mha_prefill",
]
