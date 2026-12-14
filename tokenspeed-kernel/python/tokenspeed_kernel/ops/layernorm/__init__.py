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

"""Layernorm kernel entry points."""

from __future__ import annotations

import tokenspeed_kernel.ops.layernorm._triton.weightless  # noqa: F401
import tokenspeed_kernel.ops.layernorm.gluon  # noqa: F401

# Registers the ``layernorm.qk_rmsnorm_ssmax`` kernels at package import (the
# module itself imports ``tokenspeed_kernel.ops.layernorm.triton``). The package
# attribute ``qk_rmsnorm_ssmax`` stays the module, which holds the facade of the
# same name.
import tokenspeed_kernel.ops.layernorm.qk_rmsnorm_ssmax  # noqa: F401
import torch
from tokenspeed_kernel.ops.layernorm.fused_norm import (
    affine_rmsnorm,
    weightless_qk_rmsnorm,
    weightless_rmsnorm,
    weightless_rmsnorm_gated_sigmoid,
)
from tokenspeed_kernel.ops.layernorm.triton import add_rmsnorm as _triton_add_rmsnorm
from tokenspeed_kernel.ops.layernorm.triton import (
    gated_residual_combine_norm as _gated_residual_combine_norm,
)
from tokenspeed_kernel.ops.layernorm.triton import (
    grouped_gemma_rmsnorm as _grouped_gemma_rmsnorm,
)
from tokenspeed_kernel.ops.layernorm.triton import grouped_rmsnorm as _grouped_rmsnorm
from tokenspeed_kernel.ops.layernorm.triton import (
    nvfp4_copy_supported,
    reference_rmsnorm,
)
from tokenspeed_kernel.platform import current_platform
from tokenspeed_kernel.selection import select_kernel
from tokenspeed_kernel.signature import dense_tensor_format, format_signature

_platform = current_platform()

if _platform.is_npu:
    from tokenspeed_kernel.ops.layernorm.ascend import qk_rmsnorm as _qk_rmsnorm
    from tokenspeed_kernel.ops.layernorm.ascend import rmsnorm as _rmsnorm
elif _platform.is_amd:
    from tokenspeed_kernel.ops.layernorm.triton import qk_rmsnorm as _qk_rmsnorm
    from tokenspeed_kernel.ops.layernorm.triton import rmsnorm as triton_rmsnorm
else:
    from tokenspeed_kernel.ops.layernorm.flashinfer import (
        fused_add_rmsnorm as _fused_add_rmsnorm,
    )
    from tokenspeed_kernel.ops.layernorm.flashinfer import rmsnorm as _rmsnorm
    from tokenspeed_kernel.ops.layernorm.triton import qk_rmsnorm as _qk_rmsnorm


def _npu_add_rmsnorm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    x2: torch.Tensor | None,
    out: torch.Tensor,
    out_fp8: torch.Tensor | None,
    fp8_scale: torch.Tensor | None,
    out_fp4: tuple[torch.Tensor, torch.Tensor] | None,
    fp4_scale: torch.Tensor | None,
    gemma: bool,
) -> None:
    """Ascend ``add_rmsnorm`` built from ``torch_npu.npu_add_rms_norm``.

    The Ascend primitive sums ``x (+ x2)`` with the residual and normalizes in
    one launch; the updated residual is written back in place. The optional
    FP8 copy is quantized with plain Torch. The NVIDIA-only NVFP4 copy has no
    Ascend equivalent and is rejected explicitly rather than silently skipped.
    """
    import torch_npu

    if (out_fp8 is None) != (fp8_scale is None):
        raise ValueError("out_fp8 and fp8_scale are given together")
    if (out_fp4 is None) != (fp4_scale is None):
        raise ValueError("out_fp4 and fp4_scale are given together")
    if out_fp4 is not None:
        raise NotImplementedError("add_rmsnorm NVFP4 copy is NVIDIA-only")
    if x.shape[0] == 0:
        return

    addend = x if x2 is None else x + x2
    if gemma:
        weight = weight + 1.0
    compute_dtype = torch.promote_types(addend.dtype, weight.dtype)
    result, _, residual_out = torch_npu.npu_add_rms_norm(
        addend.to(compute_dtype),
        residual.to(compute_dtype),
        weight.to(compute_dtype),
        epsilon=eps,
    )
    residual.copy_(residual_out.to(residual.dtype))
    out.copy_(result.to(out.dtype))
    if out_fp8 is not None:
        inv_scale = 1.0 / fp8_scale.to(torch.float32)
        out_fp8.copy_((out.to(torch.float32) * inv_scale).to(out_fp8.dtype))


def add_rmsnorm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    x2: torch.Tensor | None,
    out: torch.Tensor,
    out_fp8: torch.Tensor | None,
    fp8_scale: torch.Tensor | None,
    out_fp4: tuple[torch.Tensor, torch.Tensor] | None,
    fp4_scale: torch.Tensor | None,
    gemma: bool,
) -> None:
    """``residual += x (+ x2)``, then RMSNorm, one platform-independent contract."""
    if _platform.is_npu:
        return _npu_add_rmsnorm(
            x,
            residual,
            weight,
            eps,
            x2=x2,
            out=out,
            out_fp8=out_fp8,
            fp8_scale=fp8_scale,
            out_fp4=out_fp4,
            fp4_scale=fp4_scale,
            gemma=gemma,
        )
    return _triton_add_rmsnorm(
        x,
        residual,
        weight,
        eps,
        x2=x2,
        out=out,
        out_fp8=out_fp8,
        fp8_scale=fp8_scale,
        out_fp4=out_fp4,
        fp4_scale=fp4_scale,
        gemma=gemma,
    )


def rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    residual: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Apply RMSNorm with one platform-independent call contract."""
    if _platform.is_amd:
        if residual is not None:
            if out is not None:
                raise ValueError("fused add rmsnorm does not support out")
            return triton_rmsnorm(
                x,
                weight,
                eps,
                residual=residual,
            )
        return triton_rmsnorm(
            x,
            weight,
            eps,
            out=out,
        )
    if _platform.is_nvidia and residual is not None:
        if out is not None:
            raise ValueError("fused_add_rmsnorm does not support out")
        _fused_add_rmsnorm(
            x,
            residual,
            weight,
            eps,
        )
        return x, residual
    if _platform.is_nvidia:
        return _rmsnorm(x, weight, eps, out=out)
    if residual is not None:
        if out is not None:
            raise ValueError("rmsnorm does not support residual and out together")
        return _rmsnorm(x, weight, eps, residual=residual)
    return _rmsnorm(x, weight, eps, out=out)


def gemma_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    residual: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Apply Gemma RMSNorm (multiplier ``1 + weight``) over the last dimension
    through kernel selection.

    Args:
        x: GPU input shaped ``[..., hidden_size]``.
        weight: Gemma checkpoint weight offset shaped ``[hidden_size]``.
        eps: Epsilon added to the mean of squares.
        residual: Optional ``x``-shaped residual stream. When given, the FP32
            sum ``x + residual`` is normalized and its rounded copy becomes the
            new residual; both results are written in place where the layouts
            allow (dense rows), as FlashInfer's ``gemma_fused_add_rmsnorm`` does.

    Returns:
        The normalized tensor, or ``(normalized, new_residual)`` with ``residual``.
    """
    kernel = select_kernel(
        "layernorm",
        "gemma_rmsnorm",
        format_signature(x=dense_tensor_format(x.dtype)),
    )
    return kernel(x, weight, eps, residual)


def qk_rmsnorm(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    eps: float,
    *,
    weight_offset: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply the platform per-head Q/K RMSNorm implementation; heads scale by
    ``weight_offset + weight`` (1.0 for Gemma-style weights), formed in fp32
    except on Ascend, which rounds it to the weight dtype."""
    return _qk_rmsnorm(q, k, q_weight, k_weight, eps, weight_offset=weight_offset)


def _npu_grouped_gemma_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    group_size: int,
    eps: float,
    out: torch.Tensor | None,
) -> torch.Tensor:
    """Ascend torch composition of :func:`grouped_gemma_rmsnorm` (R-28).

    Variance is per contiguous ``group_size`` feature group and the effective
    multiplier is ``1 + weight`` (the checkpoint offset), matching the
    portable Triton kernel the CUDA path uses.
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


def grouped_gemma_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    group_size: int | None,
    eps: float,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply Gemma RMSNorm independently to last-dimension groups.

    Args:
        x: GPU input shaped ``[..., width]``.
        weight: Gemma checkpoint weight offset shaped ``[width]``; the
            effective multiplier is ``1 + weight``.
        group_size: Elements sharing one variance statistic. ``None`` means
            the full last dimension.
        eps: Epsilon added before reciprocal square root.
        out: Optional contiguous output matching ``x``.

    Returns:
        Normalized tensor matching ``x`` shape and dtype.
    """
    if not x.is_cuda and not current_platform().is_npu:
        raise ValueError("grouped_gemma_rmsnorm requires GPU tensors")
    width = int(x.shape[-1])
    effective_group_size = width if group_size is None else int(group_size)
    if current_platform().is_npu:
        return _npu_grouped_gemma_rmsnorm(x, weight, effective_group_size, eps, out=out)
    return _grouped_gemma_rmsnorm(x, weight, effective_group_size, eps, out=out)


def grouped_rmsnorm(
    x: torch.Tensor,
    group_size: int,
    eps: float,
    *,
    out: torch.Tensor | None,
) -> torch.Tensor:
    """Apply weight-free RMSNorm to contiguous groups of the last dimension.

    Args:
        x: GPU input shaped ``[..., width]``.
        group_size: Number of contiguous values sharing one RMS statistic.
        eps: Epsilon added before reciprocal square root.
        out: Optional contiguous output matching ``x``; may alias ``x``.

    Returns:
        Normalized tensor matching ``x`` shape and dtype.
    """
    if not x.is_cuda:
        raise ValueError("grouped_rmsnorm requires GPU tensors")
    return _grouped_rmsnorm(x, int(group_size), eps, out=out)


def _npu_gated_residual_combine_norm(
    block_output: torch.Tensor,
    residual: torch.Tensor,
    inject_logits: torch.Tensor,
    weight: torch.Tensor,
    group_size: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Ascend torch composition of :func:`gated_residual_combine_norm`.

    Replicates the Triton kernel: ``combined = residual + block_output *
    2 * sigmoid(inject_logits)`` rounded once to the input dtype, then the
    grouped Gemma RMSNorm of each branch with effective multiplier
    ``1 + weight``.
    """
    width = int(residual.shape[-1])
    groups = width // group_size
    leading = residual.shape[:-1]
    r = residual.reshape(-1, groups, group_size).float()
    b = block_output.reshape(-1, group_size).float()
    logits = inject_logits.reshape(-1, groups).float()
    combined_f = r + b.unsqueeze(-2) * 2.0 * torch.sigmoid(logits.unsqueeze(-1))
    combined = combined_f.to(residual.dtype).to(torch.float32)
    variance = combined.pow(2).mean(dim=-1, keepdim=True)
    if weight.numel() == width:
        w = (1.0 + weight.float()).reshape(groups, group_size)
    else:
        w = (1.0 + weight.float()).reshape(1, group_size)
    normalized = combined * torch.rsqrt(variance + eps) * w.unsqueeze(0)
    combined_out = combined.to(residual.dtype).reshape(residual.shape)
    normalized_out = normalized.to(residual.dtype).reshape(residual.shape)
    return combined_out, normalized_out


def gated_residual_combine_norm(
    block_output: torch.Tensor,
    residual: torch.Tensor,
    inject_logits: torch.Tensor,
    weight: torch.Tensor,
    hc_count: int,
    hidden_size: int,
    eps: float,
    *,
    preload_residual: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Inject a sublayer output and normalize each updated residual branch.

    One CTA computes both outputs for one token and branch. The updated
    residual is rounded to the input dtype before computing RMS statistics,
    matching a standalone combine followed by grouped Gemma RMSNorm.

    Args:
        block_output: GPU sublayer output shaped ``[..., hidden_size]``.
        residual: GPU residual streams shaped ``[..., hc_count * hidden_size]``.
        inject_logits: Per-branch gate logits shaped ``[..., hc_count]``.
            The injection multiplier is ``2 * sigmoid(inject_logits)``.
        weight: Gemma weight offsets shaped ``[hc_count * hidden_size]`` or
            ``[hidden_size]`` for weights shared across branches. The effective
            norm multiplier is ``1 + weight``.
        hc_count: Number of residual branches, greater than one.
        hidden_size: Width of one branch and the RMS reduction size.
        eps: Epsilon added to the per-branch mean square.
        preload_residual: Whether residual and weight are already visible before
            the current PDL producer starts. If true, load both before the PDL
            wait; block output and injection logits are always read after it.

    Returns:
        Updated residual and normalized residual, both matching the residual
        shape and dtype. Inputs are left unchanged.
    """
    if not residual.is_cuda and not current_platform().is_npu:
        raise ValueError("gated_residual_combine_norm requires GPU tensors")
    if hc_count <= 1 or hidden_size <= 0:
        raise ValueError("hc_count must exceed one and hidden_size must be positive")
    if residual.ndim < 1 or residual.shape[-1] != hc_count * hidden_size:
        raise ValueError("residual last dimension must equal hc_count * hidden_size")
    if current_platform().is_npu:
        return _npu_gated_residual_combine_norm(
            block_output,
            residual,
            inject_logits,
            weight,
            hidden_size,
            eps,
        )
    return _gated_residual_combine_norm(
        block_output,
        residual,
        inject_logits,
        weight,
        hidden_size,
        eps,
        preload_residual,
    )


def _npu_gated_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    z: torch.Tensor | None,
    eps: float,
    group: int,
    norm_before_gate: bool,
    sigmoid_gate: bool,
    fp8_scale: torch.Tensor | None,
) -> torch.Tensor:
    """Ascend torch composition of :func:`gated_rmsnorm` (R-15 selection point).

    Computes each group's RMSNorm in FP32 and applies the silu/sigmoid gate and
    the norm weight, rounding once to ``x``'s dtype. The portable Triton kernel
    cannot run on Ascend (it queries CUDA properties), so this branch is the NPU
    implementation.
    """
    if fp8_scale is not None:
        raise NotImplementedError("gated_rmsnorm FP8 output is not supported on NPU")
    orig_shape = x.shape
    width = x.shape[-1]
    rows = x.reshape(-1, group).float()

    def gate_fn(t: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(t) if sigmoid_gate else torch.nn.functional.silu(t)

    def rms(t: torch.Tensor) -> torch.Tensor:
        var = t.pow(2).mean(dim=-1, keepdim=True)
        return t * torch.rsqrt(var + eps)

    if z is None:
        normed = rms(rows)
    else:
        zr = z.reshape(-1, group).float()
        if norm_before_gate:
            normed = rms(rows) * gate_fn(zr)
        else:
            normed = rms(rows * gate_fn(zr))
    if weight.shape[-1] == group:
        out = normed * weight.float()
    else:
        out = normed.reshape(-1, width) * weight.float()
    return out.to(x.dtype).reshape(orig_shape)


def gated_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    z: torch.Tensor | None,
    *,
    eps: float,
    group_size: int | None,
    norm_before_gate: bool,
    sigmoid_gate: bool,
    fp8_scale: torch.Tensor | None,
    weights_independent: bool,
) -> torch.Tensor:
    """Apply gated RMSNorm over groups of the last dimension through kernel selection.

    Args:
        x: GPU input shaped ``[..., width]``.
        weight: Norm weight shaped ``[width]``, or ``[group_size]`` shared by
            every group.
        z: Gate input shaped like ``x`` (unit inner stride, any row stride),
            or ``None`` for a plain grouped RMSNorm.
        eps: Epsilon added to each group's mean square.
        group_size: Features sharing one RMS statistic; ``None`` means the
            whole last dimension.
        norm_before_gate: ``norm(x) * gate(z)``; otherwise
            ``norm(x * gate(z))``.
        sigmoid_gate: Gate with ``sigmoid(z)``; otherwise ``silu(z)``.
        fp8_scale: Static FP8 scale of the consumer: the output is quantized
            to ``float8_e4m3fn`` with it. ``None`` keeps x's dtype.
        weights_independent: The weight is visible before the preceding PDL
            producer starts, so a PDL launch may load it before its wait.
            Pass False for producer-written weights.

    Returns:
        The normalized tensor, shaped like ``x``.
    """
    group = x.shape[-1] if group_size is None else int(group_size)
    if current_platform().is_npu:
        return _npu_gated_rmsnorm(
            x,
            weight,
            z,
            eps,
            group,
            norm_before_gate,
            sigmoid_gate,
            fp8_scale,
        )
    kernel = select_kernel(
        "layernorm",
        "gated_rmsnorm",
        format_signature(x=dense_tensor_format(x.dtype)),
        traits={"group_size": group, "fp8_out": fp8_scale is not None},
    )
    return kernel(
        x,
        weight,
        z,
        eps,
        group,
        norm_before_gate,
        sigmoid_gate,
        fp8_scale,
        weights_independent,
    )


__all__ = [
    "add_rmsnorm",
    "affine_rmsnorm",
    "gated_residual_combine_norm",
    "gated_rmsnorm",
    "gemma_rmsnorm",
    "grouped_gemma_rmsnorm",
    "grouped_rmsnorm",
    "nvfp4_copy_supported",
    "qk_rmsnorm",
    "reference_rmsnorm",
    "rmsnorm",
    "weightless_qk_rmsnorm",
    "weightless_rmsnorm",
    "weightless_rmsnorm_gated_sigmoid",
]
