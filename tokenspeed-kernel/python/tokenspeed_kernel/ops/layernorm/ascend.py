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

"""Ascend layernorm kernels."""

import torch
from tokenspeed_kernel.platform import CapabilityRequirement
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import format_signatures
from tokenspeed_kernel_npu.ops.layernorm import gemma_rmsnorm as _npu_gemma_rmsnorm
from tokenspeed_kernel_npu.ops.layernorm import qk_rmsnorm as _npu_qk_rmsnorm
from tokenspeed_kernel_npu.ops.layernorm import rmsnorm

__all__ = ["qk_rmsnorm", "rmsnorm", "weightless_rmsnorm_gated_sigmoid"]

_FLOAT_DTYPES = {torch.float16, torch.bfloat16, torch.float32}


@register_kernel(
    "layernorm",
    "gemma_rmsnorm",
    name="torch_npu_gemma_rmsnorm",
    solution="torch_npu",
    capability=CapabilityRequirement(vendors=frozenset({"ascend"})),
    signatures=format_signatures("x", "dense", _FLOAT_DTYPES),
    priority=Priority.PERFORMANT,
)
def gemma_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    residual: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Ascend Gemma RMSNorm: the Triton kernel (add_rmsnorm) fails to compile
    on Triton-Ascend, so the NPU torch composition is selected instead."""
    return _npu_gemma_rmsnorm(x, weight, eps, residual)


@register_kernel(
    "layernorm",
    "weightless_rmsnorm_gated_sigmoid",
    name="torch_npu_weightless_rmsnorm_gated_sigmoid",
    solution="torch_npu",
    capability=CapabilityRequirement(vendors=frozenset({"ascend"})),
    signatures=format_signatures(("x", "gate"), "dense", _FLOAT_DTYPES),
    priority=Priority.PERFORMANT + 2,
)
def weightless_rmsnorm_gated_sigmoid(
    x: torch.Tensor,
    gate: torch.Tensor,
    num_heads: int,
    head_dim: int,
    eps: float,
    enable_pdl: bool,
) -> torch.Tensor:
    """Per-head weightless RMSNorm fused with an elementwise sigmoid gate.

    The Ascend torch-native combination of the portable Triton kernel:
    ``x * rsqrt(mean(x^2 over head_dim) + eps) * sigmoid(gate)`` per head,
    computed in FP32 and rounded once to the input dtype.
    """
    del enable_pdl  # No programmatic dependent launch on Ascend.
    if num_heads <= 0 or head_dim <= 0:
        raise ValueError("num_heads and head_dim must be positive")
    if x.ndim != 2 or gate.shape != x.shape or x.shape[1] != num_heads * head_dim:
        raise ValueError("x and gate must have shape [tokens, num_heads * head_dim]")
    if x.dtype != gate.dtype or x.device != gate.device:
        raise ValueError("x and gate must share dtype and device")
    if not x.is_contiguous() or gate.stride(1) != 1:
        raise ValueError("x must be contiguous and gate must have unit inner stride")
    output = torch.empty_like(x)
    if x.shape[0] == 0:
        return output
    tokens = x.shape[0]
    values = x.view(tokens, num_heads, head_dim).float()
    gates = gate.reshape(tokens, num_heads, head_dim).float()
    variance = values.pow(2).mean(dim=-1, keepdim=True)
    normalized = values * torch.rsqrt(variance + eps)
    gated = normalized * torch.sigmoid(gates)
    output.copy_(gated.to(x.dtype).view(tokens, num_heads * head_dim))
    return output


def qk_rmsnorm(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    eps: float,
    *,
    weight_offset: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The NPU per-head norm, with ``weight_offset + weight`` formed in the weight dtype."""
    if weight_offset:
        q_weight = (q_weight.float() + weight_offset).to(q_weight.dtype)
        k_weight = (k_weight.float() + weight_offset).to(k_weight.dtype)
    return _npu_qk_rmsnorm(q, k, q_weight, k_weight, eps)
