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

from __future__ import annotations

import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)

# Activations applied to the up projection alone; their w13 has no gate half.
NON_GATED_ACTIVATIONS = frozenset({"relu2"})

# The all-to-all backend DeepEP owns an NVSHMEM transport, so it has no
# Ascend implementation. On NPU the exchange runs through the device
# CommBackend (HCCL) like the backend-neutral path, so a layer asking for
# DeepEP declares "none" there instead of naming a transport it cannot run.
_DEEPEP_BACKEND = "deepep"
_NPU_DEEPEP_REPLACEMENT = "none"

# Every MoE layer resolves its backend at construction, so warn only from the
# first NPU rewrite instead of once per layer. The rewrite itself is silent but
# supported, so this is a notice, not an error.
_warned_npu_deepep_fallback = False


def _warn_npu_deepep_fallback() -> None:
    global _warned_npu_deepep_fallback
    if _warned_npu_deepep_fallback:
        return
    _warned_npu_deepep_fallback = True
    logger.warning(
        "DeepEP all-to-all is unavailable on Ascend NPU: it depends on the "
        "NVSHMEM transport and has no NPU implementation. The requested "
        "'deepep' backend is running through the backend-neutral HCCL path "
        "instead (a2a_backend falls back to %r).",
        _NPU_DEEPEP_REPLACEMENT,
    )


def resolve_a2a_backend(a2a_backend: str) -> str:
    """Map the requested all-to-all backend onto the platform's transport."""
    if a2a_backend != _DEEPEP_BACKEND:
        return a2a_backend
    from tokenspeed_kernel.platform import current_platform

    if current_platform().is_npu:
        _warn_npu_deepep_fallback()
        return _NPU_DEEPEP_REPLACEMENT
    return a2a_backend



@dataclass(frozen=True)
class MoELayerSpec:
    top_k: int
    num_experts: int
    num_local_experts: int
    hidden_size: int
    intermediate_size: int
    activation: str
    tp_rank: int
    tp_size: int
    ep_rank: int
    ep_size: int
    prefix: str = ""
    a2a_backend: str = "none"

    def __post_init__(self) -> None:
        object.__setattr__(self, "a2a_backend", resolve_a2a_backend(self.a2a_backend))

    @property
    def gated(self) -> bool:
        """Whether GEMM1 stacks gate and up projections (``w13`` is ``2 * I`` rows)."""
        return self.activation not in NON_GATED_ACTIVATIONS

    @property
    def use_deepep(self) -> bool:
        return self.a2a_backend == "deepep"

    @property
    def use_gluon_petit(self) -> bool:
        return self.a2a_backend == "gluon_petit"
