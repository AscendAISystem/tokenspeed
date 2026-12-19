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

"""Dense GEMM keeps the [N, K] weight layout for square and rectangular NK."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from tokenspeed_kernel.numerics.torch.gemm import torch_mm


def _inputs(weight_shape: tuple[int, int], dtype: torch.dtype, rows: int = 3):
    torch.manual_seed(0)
    k = 8
    a = torch.randn(rows, k, dtype=dtype)
    b = torch.randn(*weight_shape, dtype=dtype)
    if weight_shape[0] == weight_shape[1]:
        # Random square NK weights are non-symmetric; a mistaken transpose of
        # the [K, K] operand would produce a visibly different result.
        assert not torch.equal(b, b.T)
    return a, b


@pytest.mark.parametrize(
    ("a_dtype", "out_dtype", "atol", "rtol"),
    [
        (torch.float32, torch.float32, 1e-6, 1e-5),
        (torch.bfloat16, torch.bfloat16, 1e-2, 1e-2),
    ],
)
@pytest.mark.parametrize("weight_shape", [(8, 8), (16, 8)])
def test_torch_mm_nk_weight_layout_cpu(
    weight_shape, a_dtype, out_dtype, atol, rtol
):
    a, b = _inputs(weight_shape, a_dtype)
    expected = F.linear(a.float(), b.float())
    actual = torch_mm(a, b, None, None, out_dtype)
    assert actual.shape == expected.shape
    torch.testing.assert_close(actual.float(), expected, atol=atol, rtol=rtol)


@pytest.mark.parametrize("weight_shape", [(8, 8), (16, 8)])
def test_npu_mm_matches_float32_linear_reference(weight_shape):
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("requires Ascend NPU")

    from tokenspeed_kernel.ops.gemm import mm

    torch.manual_seed(0)
    k = 8
    a = (torch.randn(4, k) * 0.5).to(torch.bfloat16)
    b = (torch.randn(*weight_shape) * 0.5).to(torch.bfloat16)
    if weight_shape[0] == weight_shape[1]:
        assert not torch.equal(b, b.T)

    reference = F.linear(a.float(), b.float())
    a_device = a.npu()
    b_device = b.npu()
    direct = torch_mm(a_device, b_device, None, None, torch.bfloat16)
    dispatched = mm(a_device, b_device)

    for name, actual in (("torch_mm", direct), ("mm", dispatched)):
        assert actual.shape == reference.shape, name
        torch.testing.assert_close(
            actual.cpu().float(), reference, atol=1e-2, rtol=1e-2
        )
