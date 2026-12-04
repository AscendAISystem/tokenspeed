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

"""Ascend causal conv1d kernels.

The GDN linear-attention layers (Qwen3.5 and family) run a depthwise causal
conv1d over their packed q/k/v projections. The portable Triton kernels
compile neither in split-output form (``causal_conv1d_prefill_qkv``: "ptr type
from different source not supported") nor in single-output form
(``causal_conv1d_prefill``: Ascend UB overflow) on Triton-Ascend, so the NPU
solutions below implement the same convolution with torch ops. ``F.conv1d``
accumulates in fp32 like the Triton kernels do; the state rolling rule is
identical: after a sequence the state holds the last ``width - 1`` tokens of
``concat(state, x)``.
"""

from __future__ import annotations

import torch

PAD_SLOT_ID = -1

_SILU_ACTIVATIONS = ("silu", "swish")


def _normalize_activation(activation: str | bool | None) -> str | None:
    if isinstance(activation, bool):
        return "silu" if activation else None
    if activation in _SILU_ACTIVATIONS:
        return "silu"
    return None


def _causal_conv1d_core(
    x_ext: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    activation: str | None,
) -> torch.Tensor:
    """Causal depthwise conv over ``[dim, S]`` with ``weight`` ``[dim, width]``.

    Returns ``y`` where ``y[t] = silu(bias + sum_k weight[:, k] * x_ext[:, t+k])``
    (weight column 0 is the oldest tap, the same stacking as the Triton
    kernels). Accumulation is fp32 to match the Triton kernels. The taps are
    summed explicitly instead of ``F.conv1d``: depthwise ``groups=dim`` conv1d
    returns wrong values on this torch_npu build.
    """
    dim, length = x_ext.shape
    width = weight.shape[1]
    y = torch.zeros(
        (dim, length - width + 1), dtype=torch.float32, device=x_ext.device
    )
    for tap in range(width):
        y.add_(x_ext[:, tap : tap + length - width + 1].float() * weight[:, tap : tap + 1].float())
    if bias is not None:
        y.add_(bias.float().unsqueeze(1))
    if activation == "silu":
        y = y / (1.0 + torch.exp(-y))
    return y.to(x_ext.dtype)


def causal_conv1d_prefill(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    conv_states: torch.Tensor,
    query_start_loc: torch.Tensor,
    cache_indices: torch.Tensor | None = None,
    has_initial_state: torch.Tensor | None = None,
    activation: str | None = "silu",
    pad_slot_id: int = PAD_SLOT_ID,
    validate_data=False,
    *,
    prefill_metadata,
) -> torch.Tensor:
    """Causal conv1d over packed variable-length sequences.

    ``x`` is ``[dim, total_tokens]`` channel-first; the result is written to
    ``[total_tokens, dim]`` token-major, matching the Triton leaf.
    """
    del prefill_metadata
    dim, total = x.shape
    state_len = weight.shape[1] - 1
    width = weight.shape[1]
    activation = _normalize_activation(activation)
    cu = query_start_loc.tolist()
    out = torch.empty((total, dim), dtype=x.dtype, device=x.device)
    for seq in range(len(cu) - 1):
        start = int(cu[seq])
        end = int(cu[seq + 1])
        seq_len = end - start
        if seq_len <= 0:
            continue
        line = int(cache_indices[seq]) if cache_indices is not None else seq
        if line == pad_slot_id:
            continue
        use_init = (
            bool(has_initial_state[seq]) if has_initial_state is not None else False
        )
        if use_init:
            state_b = conv_states[line]
        else:
            state_b = torch.zeros(
                (dim, state_len), dtype=x.dtype, device=x.device
            )
        x_ext = torch.cat([state_b, x[:, start:end]], dim=1)  # [dim, state_len+seq_len]
        y_full = _causal_conv1d_core(x_ext, weight, bias, activation)  # [dim, state_len+seq_len-width+1]
        y = y_full[
            :, state_len - (width - 1) : state_len - (width - 1) + seq_len
        ]  # [dim, seq_len]
        out[start:end] = y.transpose(0, 1)
        conv_states[line].copy_(x_ext[:, -state_len:])
    return out


def causal_conv1d_prefill_qkv(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    conv_states: torch.Tensor,
    query_start_loc: torch.Tensor,
    cache_indices: torch.Tensor | None = None,
    has_initial_state: torch.Tensor | None = None,
    activation: str | None = "silu",
    pad_slot_id: int = PAD_SLOT_ID,
    validate_data=False,
    *,
    prefill_metadata,
    key_dim: int,
    l2norm_head_dim: int | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``causal_conv1d_prefill`` written straight to contiguous q, k, v rows.

    The packed ``[q | k | v]`` channels of ``x`` leave as ``[total, key_dim]``,
    ``[total, key_dim]`` and ``[total, dim - 2 * key_dim]`` tensors with the
    values the packed output followed by a q/k/v split would hold. Like the
    Triton leaf, q and k are not L2-normalized (l2norm_head_dim must be None).
    """
    if l2norm_head_dim is not None:
        raise ValueError(
            "the NPU q/k/v convolution has no q/k L2 norm "
            f"(l2norm_head_dim={l2norm_head_dim})"
        )
    dim, total = x.shape
    value_dim = dim - 2 * key_dim
    state_len = weight.shape[1] - 1
    width = weight.shape[1]
    activation = _normalize_activation(activation)
    cu = query_start_loc.tolist()
    q = x.new_empty((total, key_dim))
    k = x.new_empty((total, key_dim))
    v = x.new_empty((total, value_dim))
    for seq in range(len(cu) - 1):
        start = int(cu[seq])
        end = int(cu[seq + 1])
        seq_len = end - start
        if seq_len <= 0:
            continue
        line = int(cache_indices[seq]) if cache_indices is not None else seq
        if line == pad_slot_id:
            continue
        use_init = (
            bool(has_initial_state[seq]) if has_initial_state is not None else False
        )
        if use_init:
            state_b = conv_states[line]
        else:
            state_b = torch.zeros(
                (dim, state_len), dtype=x.dtype, device=x.device
            )
        x_ext = torch.cat([state_b, x[:, start:end]], dim=1)
        y_full = _causal_conv1d_core(x_ext, weight, bias, activation)
        y = y_full[
            :, state_len - (width - 1) : state_len - (width - 1) + seq_len
        ]  # [dim, seq_len]
        q[start:end] = y[:key_dim].transpose(0, 1)
        k[start:end] = y[key_dim : 2 * key_dim].transpose(0, 1)
        v[start:end] = y[2 * key_dim :].transpose(0, 1)
        conv_states[line].copy_(x_ext[:, -state_len:])
    return q, k, v


def causal_conv1d_update(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    activation: bool | str | None = None,
    cache_seqlens: torch.Tensor | None = None,
    conv_state_indices: torch.Tensor | None = None,
    num_accepted_tokens: torch.Tensor | None = None,
    intermediate_conv_window: torch.Tensor | None = None,
    output_state_indices: torch.Tensor | None = None,
    pad_slot_id: int = PAD_SLOT_ID,
    validate_data=False,
    *,
    parent_indices: torch.Tensor | None,
    out: torch.Tensor | None = None,
    replay_payload=None,
):
    """Single/multi-token decode update over a rolling conv state.

    Mirrors the Triton leaf: reads each row's window from ``conv_state``,
    writes the convolved output (in place over ``x`` when ``out`` is None) and
    either rolls the state in place or scatters the per-token post-consumption
    window to ``output_state_indices`` rows.

    Decode runs inside an ACL Graph capture, so no host read of a device tensor
    is allowed. Reads gather with the clamped indices and padded rows write
    their current state back (a no-op), which stays correct under replay.
    """
    del validate_data
    if parent_indices is not None:
        raise NotImplementedError("Ascend conv does not support tree updates")
    if replay_payload is not None:
        raise NotImplementedError("Ascend conv does not support replay payloads")
    if cache_seqlens is not None:
        raise NotImplementedError("Ascend conv does not support circular caches")
    if num_accepted_tokens is not None:
        raise NotImplementedError("Ascend conv does not support spec-decode rolling")
    if intermediate_conv_window is not None:
        raise NotImplementedError("Ascend conv does not save intermediate windows")
    unsqueeze = x.dim() == 2
    if unsqueeze:
        x = x.unsqueeze(-1)
    batch, dim, seqlen = x.shape
    state_len = conv_state.shape[2]
    width = weight.shape[1]
    activation = _normalize_activation(activation)
    if out is None:
        out = x
    elif out.dim() == 2:
        out = out.unsqueeze(-1)

    if conv_state_indices is not None:
        read_safe = torch.where(
            conv_state_indices != pad_slot_id,
            conv_state_indices,
            torch.zeros_like(conv_state_indices),
        ).long()
        row_valid = conv_state_indices != pad_slot_id
    else:
        read_safe = torch.arange(batch, device=x.device)
        row_valid = torch.ones(batch, dtype=torch.bool, device=x.device)

    # [batch, dim, state_len + seqlen]; gather is a device op, capture-safe.
    state_read = conv_state.index_select(0, read_safe)
    x_ext = torch.cat([state_read, x], dim=2)
    y = torch.zeros((batch, dim, seqlen), dtype=torch.float32, device=x.device)
    for tap in range(width):
        y.add_(
            x_ext[:, :, tap : tap + seqlen].float()
            * weight[:, tap].float().view(1, dim, 1)
        )
    if bias is not None:
        y.add_(bias.float().view(1, dim, 1))
    if activation == "silu":
        y = y / (1.0 + torch.exp(-y))
    y = torch.where(row_valid.view(batch, 1, 1), y.to(x.dtype), torch.zeros_like(x))
    out.copy_(y)

    if output_state_indices is not None:
        # Scatter the post-consumption window to output_state_indices rows;
        # -1 rows write their current state back (no-op). The conv input may
        # arrive fp32 while the state pool is bf16: cast the writeback to the
        # pool dtype (aclnnInplaceIndexCopy demands matching dtypes).
        for t in range(seqlen):
            for b in range(batch):
                idx = output_state_indices[b, t].long()
                valid = idx >= 0
                target = torch.where(valid, idx, torch.zeros_like(idx))
                window = x_ext[b, :, t + 1 : t + 1 + state_len]
                current = conv_state.index_select(0, target.view(1))[0]
                writeback = torch.where(valid, window, current).to(conv_state.dtype)
                conv_state.index_copy_(0, target.view(1), writeback.unsqueeze(0))
    else:
        # In-place roll: new state = last state_len tokens of concat(state, x);
        # padded rows write their current state back.
        new_state = x_ext[:, :, -state_len:]
        if conv_state_indices is not None:
            new_state = torch.where(
                row_valid.view(batch, 1, 1),
                new_state,
                conv_state.index_select(0, read_safe),
            ).to(conv_state.dtype)
            conv_state.index_copy_(0, read_safe, new_state)
        else:
            conv_state[:batch].copy_(new_state.to(conv_state.dtype))
    if unsqueeze:
        return out.squeeze(-1)
    return out


__all__ = [
    "causal_conv1d_prefill",
    "causal_conv1d_prefill_qkv",
    "causal_conv1d_update",
]
