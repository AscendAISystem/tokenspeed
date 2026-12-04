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

"""Ascend normalization operators."""

from __future__ import annotations

import torch
import torch_npu


def rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    residual: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Apply RMSNorm, optionally adding and updating a residual tensor."""
    if x.shape[0] == 0:
        result = x if out is None else out
        return (result, residual) if residual is not None else result
    # CANN requires matching activation and scale dtypes. Keep FP32 checkpoint
    # scales intact, then restore the caller's activation/storage dtype.
    compute_dtype = torch.promote_types(x.dtype, weight.dtype)
    norm_x = x.to(compute_dtype)
    norm_weight = weight.to(compute_dtype)
    if residual is not None:
        result, _, residual_out = torch_npu.npu_add_rms_norm(
            norm_x, residual.to(compute_dtype), norm_weight, epsilon=eps
        )
        residual.copy_(residual_out)
        return result.to(x.dtype), residual
    result, _ = torch_npu.npu_rms_norm(norm_x, norm_weight, epsilon=eps)
    result = result.to(x.dtype)
    if out is not None:
        out.copy_(result)
        result = out
    return result


def add_rmsnorm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    x2: torch.Tensor | None,
    out: torch.Tensor,
    gemma: bool,
) -> None:
    """``residual += x (+ x2)`` then RMSNorm of the sum into ``out``.

    ``npu_add_rms_norm`` fuses the add and the norm; the residual stream is
    updated in place to the summed value. ``gemma`` scales by ``1 + weight``
    (checkpoint offset) instead of ``weight``.
    """
    if x.shape[0] == 0:
        return
    compute_dtype = torch.promote_types(x.dtype, weight.dtype)
    summand = x if x2 is None else x + x2
    norm_weight = weight.to(compute_dtype)
    if gemma:
        norm_weight = norm_weight + torch.ones_like(norm_weight)
    result, _, residual_out = torch_npu.npu_add_rms_norm(
        summand.to(compute_dtype),
        residual.to(compute_dtype),
        norm_weight,
        epsilon=eps,
    )
    residual.copy_(residual_out)
    out.copy_(result.to(x.dtype))


def qk_rmsnorm(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    eps: float,
    enable_pdl: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply per-head RMSNorm to query and key tensors."""
    del enable_pdl
    head_dim = q_weight.numel()
    if k_weight.numel() != head_dim:
        raise ValueError("q and k weights must have the same head dimension")
    if q.shape[-1] % head_dim or k.shape[-1] % head_dim:
        raise ValueError("q and k widths must be divisible by the head dimension")

    q_out = rmsnorm(q.reshape(-1, head_dim), q_weight, eps).reshape_as(q)
    k_out = rmsnorm(k.reshape(-1, head_dim), k_weight, eps).reshape_as(k)
    return q_out, k_out


def grouped_gemma_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    group_size: int,
    eps: float,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Gemma RMSNorm (multiplier ``1 + weight``) over contiguous groups.

    The Ascend torch composition of :func:`grouped_gemma_rmsnorm`: variance is
    per contiguous ``group_size`` feature group, computed in FP32.
    """
    width = int(x.shape[-1])
    num_groups = width // group_size
    groups = x.reshape(-1, num_groups, group_size).float()
    variance = groups.pow(2).mean(dim=-1, keepdim=True)
    normed = groups * torch.rsqrt(variance + eps)
    w = (1.0 + weight.float()).reshape(num_groups, group_size)
    result = (normed * w.unsqueeze(0)).to(x.dtype).reshape(x.shape)
    if out is not None:
        out.copy_(result)
        return out
    return result


def gemma_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    residual: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Gemma RMSNorm, optionally adding into a residual stream.

    With ``residual`` this is the fused add + norm (``npu_add_rms_norm`` with
    the ``1 + weight`` multiplier); without it, the per-row Gemma norm.
    """
    if residual is None:
        return grouped_gemma_rmsnorm(x, weight, int(x.shape[-1]), eps)
    x_rows = (
        x if x.ndim == 2 and x.stride(-1) == 1 else x.reshape(-1, x.shape[-1])
    )
    residual_rows = (
        residual
        if residual.ndim == 2 and residual.stride(-1) == 1
        else residual.reshape(-1, residual.shape[-1])
    )
    add_rmsnorm(
        x_rows,
        residual_rows,
        weight,
        eps,
        x2=None,
        out=x_rows,
        gemma=True,
    )
    return x_rows.view(x.shape), residual_rows.view(residual.shape)


__all__ = [
    "add_rmsnorm",
    "gemma_rmsnorm",
    "grouped_gemma_rmsnorm",
    "qk_rmsnorm",
    "rmsnorm",
]
