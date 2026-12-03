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

"""Ascend attention prologue: the torch_npu solution chain.

The NPU GQA prologue runs the step-by-step chain whose per-step ops dispatch
to the Ascend implementations -- per-head QK RMSNorm (``layernorm/ascend.py``),
RoPE (``embedding/ascend.py``) and the KV-cache write (the ``kvcache`` scatter
dispatch) -- registered here under ``solution="torch_npu"`` so runtime
selection names the NPU path explicitly instead of the generic composite.
"""

from __future__ import annotations

import torch
from tokenspeed_kernel.ops.attention.prologue.composite import composite_gqa_prologue
from tokenspeed_kernel.ops.attention.prologue.types import (
    BOOLS,
    KV_CONVS,
    ROPE_STYLES,
    GQAPrologueOutput,
    HeadKVCache,
    HeadNorm,
    RelativeHeadNorm,
    Rotary,
)
from tokenspeed_kernel.platform import CapabilityRequirement
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import format_signatures


@register_kernel(
    "attention",
    "gqa_prologue",
    name="torch_npu_gqa_prologue",
    solution="torch_npu",
    features=frozenset({"materialized_qk_norm"}),
    capability=CapabilityRequirement(vendors=frozenset({"ascend"})),
    signatures=format_signatures(("q",), "dense", {torch.float16, torch.bfloat16}),
    priority=Priority.PERFORMANT,
    traits={
        "has_norm": BOOLS,
        "relative_norm": BOOLS,
        "kv_conv": KV_CONVS,
        "kv_format": frozenset({"native", "fp8", "mxfp8"}),
        "kv_convert": BOOLS,
        "mrope": BOOLS,
        "partial_rotary": BOOLS,
        "return_kv": BOOLS,
        "rope_style": ROPE_STYLES,
    },
)
def torch_npu_gqa_prologue(
    *,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    norm: HeadNorm | RelativeHeadNorm | None,
    rotary: Rotary | None,
    cache: HeadKVCache,
    query_dtype: torch.dtype,
    return_kv: bool,
    enable_pdl: bool,
) -> GQAPrologueOutput:
    """The NPU GQA prologue: the composite step chain, whose per-step ops
    dispatch to the Ascend torch_npu implementations."""
    return composite_gqa_prologue(
        q=q,
        k=k,
        v=v,
        norm=norm,
        rotary=rotary,
        cache=cache,
        query_dtype=query_dtype,
        return_kv=return_kv,
        enable_pdl=enable_pdl,
    )


__all__ = ["torch_npu_gqa_prologue"]
