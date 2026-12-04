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
import torch_npu

_CAUSAL_MASKS: dict[torch.device, torch.Tensor] = {}
_BAND_MASKS: dict[tuple[torch.device, int], torch.Tensor] = {}
# FIA v2 sparse-mode masks are the fixed 2048x2048 upper-left band the Ascend
# kernel reads. A window wider than the mask cannot be represented by it, and
# a larger mask is not a safe substitute without confirming the kernel's
# layout contract, so reject instead of indexing past the rows.
_BAND_MASK_SIZE = 2048

# Known Ascend MHA limits. FIA v2 learnable_sink is the attention sinks
# carrier: it only accepts a per-query-head BF16 scalar, TND-family layouts,
# and head_dim <= 128. FIA also has no logit-cap or LSE output. The runtime
# backend (``MHAAttnBackend``) mirrors these as traits and rejects an
# unsupported layer before this kernel runs; these constants keep the
# last-line check for callers that reach the kernel directly.
_SINK_DTYPE = torch.bfloat16
_SINK_MAX_HEAD_DIM = 128
_SUPPORTS_LOGIT_CAP = False
_SUPPORTS_LSE = False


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


def _band_mask(device: torch.device, window_size: int) -> torch.Tensor:
    """Causal band mask keeping only the last ``window_size`` keys of a row."""
    if window_size > _BAND_MASK_SIZE:
        raise NotImplementedError(
            "Ascend MHA sliding window needs the FIA v2 band mask, whose fixed "
            f"size is {_BAND_MASK_SIZE}; got window_size={window_size}. A "
            "window wider than the mask cannot be represented without leaving "
            "the kernel's 2048x2048 sparse-mode layout."
        )
    if window_size <= 0:
        raise ValueError(f"window_size must be positive, got {window_size}")
    key = (device, window_size)
    mask = _BAND_MASKS.get(key)
    if mask is None:
        if torch.npu.is_current_stream_capturing():
            raise RuntimeError("Initialize the Ascend band mask before capture")
        rows = torch.arange(_BAND_MASK_SIZE, device=device).unsqueeze(1)
        cols = torch.arange(_BAND_MASK_SIZE, device=device).unsqueeze(0)
        distance = rows - cols
        keep = (distance >= 0) & (distance < window_size)
        mask = ~keep
        _BAND_MASKS[key] = mask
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
    if not _SUPPORTS_LOGIT_CAP and logit_cap:
        raise NotImplementedError("Ascend MHA does not support logit caps")
    if not _SUPPORTS_LSE and return_lse:
        raise NotImplementedError("Ascend MHA does not return LSE")
    if sinks is not None and sinks.dtype != _SINK_DTYPE:
        raise NotImplementedError(
            "Ascend MHA sinks go through FIA v2 learnable_sink, which needs "
            f"{_SINK_DTYPE}"
        )


def _check_sink_head_dim(q: torch.Tensor, sinks: torch.Tensor | None) -> None:
    if sinks is not None and q.shape[-1] > _SINK_MAX_HEAD_DIM:
        raise NotImplementedError(
            "Ascend MHA learnable_sink needs head_dim <= "
            f"{_SINK_MAX_HEAD_DIM}, got {q.shape[-1]}"
        )


def _uses_v2(window_left: int, sinks: torch.Tensor | None) -> bool:
    """FIA v1 has no sink carrier and cannot window a decode; both need v2."""
    return sinks is not None or window_left >= 0


def _window_size(window_left: int) -> int:
    """Number of keys a sliding-window row keeps, including its own position."""
    return window_left + 1


def _windowed_kv(
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    window_size: int,
) -> tuple[torch.Tensor, torch.Tensor, list[int], torch.Tensor]:
    """Crop a paged decode cache to each request's most recent ``window_size`` keys.

    Returns dense packed K/V ``[batch * window_size, kv_heads, head_dim]``, the
    per-request cumulative KV lengths, and a ``[batch, 1, window_size]`` mask.
    Requests shorter than the window keep their keys at the front and pad the
    tail with a duplicate; the mask excludes those padded positions.
    """
    batch = cache_seqlens.shape[0]
    device = k_cache.device
    page_size = k_cache.shape[1]
    lengths = cache_seqlens.to(torch.long)
    start = (lengths - window_size).clamp_min(0)
    offsets = torch.arange(window_size, device=device, dtype=torch.long)
    positions = start[:, None] + offsets[None, :]
    valid = positions < lengths[:, None]
    safe_positions = positions.clamp_min(0)
    page_index = page_table.long().gather(
        1, (safe_positions // page_size).clamp_max(page_table.shape[1] - 1)
    )
    page_offset = safe_positions % page_size
    k = k_cache[page_index, page_offset]
    v = v_cache[page_index, page_offset]
    # The padded tail repeats a real key; the mask is what keeps it out of softmax.
    used = (lengths - start).clamp_max(window_size)
    tail_index = (used - 1).clamp_min(0)[:, None]
    gather_index = torch.minimum(offsets[None, :], tail_index)
    gather_index = gather_index[:, :, None, None].expand(
        batch, window_size, k_cache.shape[2], k_cache.shape[3]
    )
    k = torch.gather(k, 1, gather_index)
    v = torch.gather(v, 1, gather_index)
    k = k.reshape(batch * window_size, k_cache.shape[2], k_cache.shape[3])
    v = v.reshape(batch * window_size, v_cache.shape[2], v_cache.shape[3])
    kv_cumulative = [window_size * (request + 1) for request in range(batch)]
    mask = (~valid).unsqueeze(1)
    return k, v, kv_cumulative, mask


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
    _check_sink_head_dim(q, sinks)
    scale = _scale(q, softmax_scale)
    # q/k/v usually arrive as views split out of one fused qkv projection, and
    # the non-paged FIA path rejects non-contiguous inputs.
    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()
    if _uses_v2(window_left, sinks):
        options = {
            "learnable_sink": sinks,
            "actual_seq_qlen": cu_seqlens_cpu[1:],
            "actual_seq_kvlen": cu_seqlens_cpu[1:],
            "num_query_heads": q.shape[1],
            "num_key_value_heads": k.shape[1],
            "softmax_scale": scale,
            "input_layout": "TND",
        }
        if window_left >= 0:
            window_size = _window_size(window_left)
            options.update(
                atten_mask=_band_mask(q.device, window_size),
                sparse_mode=4,
                pre_tokens=window_size,
                next_tokens=0,
            )
        else:
            options.update(atten_mask=_causal_mask(q.device), sparse_mode=2)
        output, _ = torch_npu.npu_fused_infer_attention_score_v2(q, k, v, **options)
        return output
    output, _ = torch_npu.npu_fused_infer_attention_score(
        q,
        k,
        v,
        atten_mask=_causal_mask(q.device),
        actual_seq_lengths=cu_seqlens_cpu[1:],
        actual_seq_lengths_kv=cu_seqlens_cpu[1:],
        num_heads=q.shape[1],
        num_key_value_heads=k.shape[1],
        scale=scale,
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
    _check_sink_head_dim(q, sinks)
    if q_scale is not None or k_scale is not None or v_scale is not None:
        raise NotImplementedError("Ascend MHA does not support scaled FP8 cache")
    if window_left >= 0 and not is_causal:
        raise NotImplementedError(
            "Ascend MHA sliding windows need the causal extend path"
        )

    scale = _scale(q, softmax_scale)
    if _uses_v2(window_left, sinks):
        options = {
            "learnable_sink": sinks,
            "block_table": page_table,
            "actual_seq_qlen": cu_seqlens_q[1:],
            "actual_seq_kvlen": cache_seqlens,
            "num_query_heads": q.shape[1],
            "num_key_value_heads": k_cache.shape[2],
            "softmax_scale": scale,
            "input_layout": "TND",
            "block_size": k_cache.shape[1],
        }
        if window_left >= 0:
            # Every query row keeps its own last `window_size` keys; the band
            # mask trims the paged read without cropping the shared cache.
            window_size = _window_size(window_left)
            options.update(
                atten_mask=_band_mask(q.device, window_size),
                sparse_mode=4,
                pre_tokens=window_size,
                next_tokens=0,
            )
        elif is_causal:
            options.update(atten_mask=_causal_mask(q.device), sparse_mode=3)
        else:
            options.update(sparse_mode=0)
        output, _ = torch_npu.npu_fused_infer_attention_score_v2(
            q.contiguous(), k_cache.flatten(2), v_cache.flatten(2), **options
        )
        return output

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
        scale=scale,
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
    _check_sink_head_dim(q, sinks)
    if max_seqlen_q != 1:
        raise NotImplementedError("Ascend MHA decode supports one query per request")
    if q_scale is not None or k_scale is not None or v_scale is not None:
        raise NotImplementedError("Ascend MHA does not support scaled FP8 cache")

    del max_seqlen_k, enable_pdl
    batch_size = cache_seqlens.shape[0]
    scale = _scale(q, softmax_scale)
    if _uses_v2(window_left, sinks):
        query = q.reshape(batch_size, q.shape[1], q.shape[-1]).contiguous()
        query_lengths = list(range(1, batch_size + 1))
        if window_left >= 0:
            # A decode row sees only the most recent keys. Cropping on the
            # cache side is exact here (one query per request), whereas FIA's
            # pre/next_tokens are ignored when Q_S == 1.
            window_size = _window_size(window_left)
            keys, values, kv_lengths, atten_mask = _windowed_kv(
                k_cache, v_cache, page_table, cache_seqlens, window_size
            )
            output, _ = torch_npu.npu_fused_infer_attention_score_v2(
                query,
                keys,
                values,
                learnable_sink=sinks,
                atten_mask=atten_mask,
                actual_seq_qlen=query_lengths,
                actual_seq_kvlen=kv_lengths,
                num_query_heads=q.shape[1],
                num_key_value_heads=k_cache.shape[2],
                softmax_scale=scale,
                input_layout="TND",
                sparse_mode=0,
            )
        else:
            kv_lengths = (
                [1] * batch_size
                if torch.npu.is_current_stream_capturing()
                else cache_seqlens
            )
            output, _ = torch_npu.npu_fused_infer_attention_score_v2(
                query,
                k_cache.flatten(2),
                v_cache.flatten(2),
                learnable_sink=sinks,
                actual_seq_qlen=query_lengths,
                actual_seq_kvlen=kv_lengths,
                block_table=page_table,
                num_query_heads=q.shape[1],
                num_key_value_heads=k_cache.shape[2],
                softmax_scale=scale,
                input_layout="TND",
                block_size=k_cache.shape[1],
            )
        return output.reshape_as(q)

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
        scale=scale,
        input_layout="BSH",
        block_size=k_cache.shape[1],
    )
    return output.reshape_as(q)


__all__ = [
    "mha_decode_with_kvcache",
    "mha_extend_with_kvcache",
    "mha_prefill",
]
