# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Activation kernel entry points."""

from __future__ import annotations

import torch
from tokenspeed_kernel.ops.activation.flashinfer import (
    silu_and_mul as flashinfer_silu_and_mul,
)
from tokenspeed_kernel.ops.activation.triton import (
    add3,
)
from tokenspeed_kernel.ops.activation.triton import (
    fused_gate_sigmoid_mul_add as triton_fused_gate_sigmoid_mul_add,
)
from tokenspeed_kernel.ops.activation.triton import (
    relu2,
)
from tokenspeed_kernel.ops.activation.triton import sigmoid_mul as triton_sigmoid_mul
from tokenspeed_kernel.ops.activation.triton import silu_and_mul as triton_silu_and_mul
from tokenspeed_kernel.ops.activation.triton import situ_and_mul as triton_situ_and_mul
from tokenspeed_kernel.platform import current_platform, pdl_enabled
from tokenspeed_kernel.registry import error_fn


def silu_and_mul(
    x: torch.Tensor,
    out: torch.Tensor | None = None,
    limit: float | None = None,
) -> torch.Tensor:
    """Apply SwiGLU through the platform implementation.

    Positive ``limit`` values use the portable Triton implementation because
    the CUDA implementation does not expose the checkpoint's clamp semantics.

    An empty ``x`` returns an empty output without reaching a leaf: SwiGLU is
    elementwise, but a zero-row launch is a zero grid dimension, which CUDA
    rejects ("invalid configuration argument"). Rows legitimately reach zero on
    an idle attention-DP rank or a block drafter's idle forward, which still
    runs its layers so its collectives stay aligned with its peers.
    """
    if x.numel() == 0:
        if out is not None:
            return out
        return torch.empty(
            (*x.shape[:-1], x.shape[-1] // 2), dtype=x.dtype, device=x.device
        )
    if current_platform().is_npu and limit is None:
        from tokenspeed_kernel.ops.activation.ascend import silu_and_mul as npu_swiglu

        return npu_swiglu(x, out)
    if (
        limit is not None
        or current_platform().is_amd
        or flashinfer_silu_and_mul is error_fn
    ):
        return triton_silu_and_mul(x, out, limit=limit)
    return flashinfer_silu_and_mul(x, out, enable_pdl=pdl_enabled())


def _npu_sigmoid_mul(
    x: torch.Tensor,
    gate: torch.Tensor,
    head_bias: torch.Tensor | None,
) -> torch.Tensor:
    """Ascend torch composition of ``sigmoid_mul`` (R-12 selection point).

    Preserves the Triton kernel's contract: in-place ``x *= sigmoid(gate)``,
    contiguous 2D ``x``, a 2D or 3D gate (unit inner stride), and an optional
    per-head ``head_bias``. Sigmoid is computed in FP32 and rounded once to
    ``x``'s dtype.
    """
    if x.ndim != 2:
        raise ValueError(f"x must be 2D, got {x.ndim}D")
    if not x.is_contiguous():
        raise ValueError("x must be contiguous")
    if gate.stride(-1) != 1:
        raise ValueError(f"gate must have stride(-1) == 1, got {gate.stride()}")
    if x.dtype != gate.dtype:
        raise ValueError(f"dtype mismatch: x={x.dtype} gate={gate.dtype}")
    num_tokens, hidden_dim = x.shape
    g = gate.float()
    if head_bias is not None:
        if head_bias.ndim != 1 or not head_bias.is_contiguous():
            raise ValueError("head_bias must be contiguous 1D")
        bias_heads = head_bias.numel()
        if gate.ndim == 3:
            if bias_heads != gate.shape[1]:
                raise ValueError(
                    f"num_heads mismatch: gate={gate.shape[1]} head_bias={bias_heads}"
                )
            g = g + head_bias.float().view(1, -1, 1)
        else:
            if bias_heads == 0 or hidden_dim % bias_heads != 0:
                raise ValueError(
                    f"hidden_dim={hidden_dim} is not a multiple of head_bias={bias_heads}"
                )
            g = g.reshape(num_tokens, bias_heads, -1) + head_bias.float().view(
                1, bias_heads, 1
            )
    if x.numel() == 0:
        return x
    x.mul_(torch.sigmoid(g).reshape(x.shape).to(x.dtype))
    return x


def sigmoid_mul(
    x: torch.Tensor, gate: torch.Tensor, head_bias: torch.Tensor | None = None
) -> torch.Tensor:
    """In-place ``x *= sigmoid(gate)`` (platform dispatch, R-12 selection point).

    NPU: torch composition (``_npu_sigmoid_mul``); other platforms: the
    portable Triton kernel. See ``triton.sigmoid_mul`` for the full contract.
    """
    if current_platform().is_npu:
        return _npu_sigmoid_mul(x, gate, head_bias)
    return triton_sigmoid_mul(x, gate, head_bias)


def situ_and_mul(
    x: torch.Tensor,
    out: torch.Tensor | None = None,
    *,
    beta: float = 1.0,
    linear_beta: float | None = None,
) -> torch.Tensor:
    """Apply SiTU through the portable Triton implementation."""

    return triton_situ_and_mul(
        x,
        out,
        beta=beta,
        linear_beta=linear_beta,
    )


def fused_gate_sigmoid_mul_add(
    hidden_states: torch.Tensor,
    gate_weight: torch.Tensor,
    shared_output: torch.Tensor,
    final_hidden_states: torch.Tensor,
) -> torch.Tensor:
    """Fused ``final_hidden_states += sigmoid(hidden_states @ gate_weight) * shared_output``.

    Platform dispatch (R-13 selection point):
    - NPU: torch composition with FP32 accumulate and one rounding to the
      output dtype (``torch_npu`` API 组合兜底, numerically equivalent to the
      registered ``torch_fused_gate_sigmoid_mul_add`` reference; a fused
      sigmoid-mul L4 op has the same arithmetic).
    - Other platforms: the portable Triton kernel.
    """
    if current_platform().is_npu:
        gate = (hidden_states.float() @ gate_weight.float().unsqueeze(1)).sigmoid()
        out = final_hidden_states.float() + gate * shared_output.float()
        return out.to(final_hidden_states.dtype)
    return triton_fused_gate_sigmoid_mul_add(
        hidden_states, gate_weight, shared_output, final_hidden_states
    )


__all__ = [
    "add3",
    "fused_gate_sigmoid_mul_add",
    "relu2",
    "sigmoid_mul",
    "silu_and_mul",
    "situ_and_mul",
]
