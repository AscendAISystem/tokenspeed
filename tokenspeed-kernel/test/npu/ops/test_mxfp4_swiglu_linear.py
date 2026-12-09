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

"""The Ascend MXFP4 SwiGLU kernel keeps the generic ``[gate; up]`` contract.

The generic family splits the projection output into concatenated halves
(rows ``[0, N/2)`` gate, ``[N/2, N)`` up) and applies ``silu(gate) * up``.
GPT-OSS's interleaved, clipped variant is served by the composed MoE apply,
so this kernel must never bake in those model-specific semantics.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from tokenspeed_kernel.numerics.torch.quantization import dequantize_mxfp4
from tokenspeed_kernel.ops.gemm import (
    mxfp4_swiglu_linear,
    prepare_mxfp4_linear,
)
from tokenspeed_kernel.ops.gemm.triton import MXFP4_LINEAR_SIGNATURE
from tokenspeed_kernel.platform import current_platform
from tokenspeed_kernel.selection import select_kernel

pytestmark = pytest.mark.skipif(
    not current_platform().is_npu, reason="requires an Ascend NPU"
)


@pytest.fixture(autouse=True, scope="module")
def _requires_npu():
    if not torch.npu.is_available():
        pytest.skip("requires an Ascend NPU")
    torch.npu.set_device(0)


def _packed_swiglu_projection(
    n: int, k: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Packed MXFP4 weight with the generic ``[gate; up]`` row order."""
    weight = torch.randint(0, 256, (n, k // 2), device=device, dtype=torch.uint8)
    scale = torch.randint(118, 122, (n, k // 32), device=device, dtype=torch.uint8)
    return weight, scale


def _reference_swiglu(
    x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    """Dequantize, project to ``[gate | up]`` halves, then ``silu(gate) * up``."""
    # Match the kernel's BF16 weight expansion, then accumulate in FP32.
    dequantized = dequantize_mxfp4(weight, scale).to(torch.bfloat16).float()
    gate_up = x.float() @ dequantized.T
    gate, up = gate_up.chunk(2, dim=-1)
    return F.silu(gate) * up


def test_selects_the_ascend_generic_kernel():
    n, k = 512, 256
    weight, scale = _packed_swiglu_projection(n, k, torch.device("npu:0"))
    prepared = prepare_mxfp4_linear(weight, scale, swiglu=True)
    kernel = select_kernel(
        "gemm",
        "mxfp4_swiglu_linear",
        MXFP4_LINEAR_SIGNATURE,
        traits={
            "n": n,
            "k": k,
            "weight_elements": n * k,
            "weight_layout": prepared.layout,
        },
    )
    assert kernel.name == "torch_npu_mxfp4_swiglu_linear"
    # The checkpoint order is already the generic layout; no reorder happened.
    assert prepared.weight.data_ptr() == weight.data_ptr()


@pytest.mark.parametrize("m", [1, 4])
def test_standard_swiglu_matches_dequantized_reference(m: int):
    torch.manual_seed(1000 + m)
    n, k = 512, 256
    device = torch.device("npu:0")
    weight, scale = _packed_swiglu_projection(n, k, device)
    prepared = prepare_mxfp4_linear(weight, scale, swiglu=True)
    x = torch.randn((m, k), device=device, dtype=torch.bfloat16) * 3

    out = mxfp4_swiglu_linear(x, prepared)
    expected = _reference_swiglu(x, weight, scale)

    assert out.shape == (m, n // 2)
    assert out.dtype == torch.bfloat16
    torch.testing.assert_close(out.float(), expected, atol=2e-2, rtol=2e-2)


def test_standard_swiglu_writes_out_buffer():
    torch.manual_seed(1010)
    n, k = 512, 256
    device = torch.device("npu:0")
    weight, scale = _packed_swiglu_projection(n, k, device)
    prepared = prepare_mxfp4_linear(weight, scale, swiglu=True)
    x = torch.randn((3, k), device=device, dtype=torch.bfloat16) * 3
    out = torch.empty((3, n // 2), device=device, dtype=torch.bfloat16)

    returned = mxfp4_swiglu_linear(x, prepared, out=out)

    assert returned is out
    expected = _reference_swiglu(x, weight, scale)
    torch.testing.assert_close(out.float(), expected, atol=2e-2, rtol=2e-2)


def test_standard_swiglu_zero_rows():
    n, k = 512, 256
    device = torch.device("npu:0")
    weight, scale = _packed_swiglu_projection(n, k, device)
    prepared = prepare_mxfp4_linear(weight, scale, swiglu=True)
    x = torch.empty((0, k), device=device, dtype=torch.bfloat16)

    out = mxfp4_swiglu_linear(x, prepared)
    assert out.shape == (0, n // 2)
    assert out.dtype == torch.bfloat16

    buffer = torch.empty((0, n // 2), device=device, dtype=torch.bfloat16)
    returned = mxfp4_swiglu_linear(x, prepared, out=buffer)
    assert returned is buffer
