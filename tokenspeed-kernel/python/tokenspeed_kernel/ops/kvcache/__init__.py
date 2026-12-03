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

"""KV cache kernel entry points."""

import torch
from tokenspeed_kernel.platform import current_platform


def _npu_scatter_pa_kv_cache(
    k_src: torch.Tensor,
    v_src: torch.Tensor,
    k_dst: torch.Tensor,
    v_dst: torch.Tensor,
    loc: torch.Tensor,
) -> None:
    """Torch-native paged KV-cache scatter, the Ascend fallback.

    Semantically equivalent to :func:`store_kv_cache`: every source row lands
    at its destination slot (a page offset in the ``[pages, rows, heads, dim]``
    layout). The fused ``torch_npu.npu_scatter_pa_kv_cache`` rejects this
    cache geometry on 910B3/CANN 9.0.0 (aclnn error 561002), so the write is
    expressed with torch indexing, which Ascend executes natively.
    """
    rows = k_src.shape[0]
    head_geom = k_dst.shape[-2:]
    if k_src.ndim == 2:
        ks = k_src.reshape(rows, *head_geom)
        vs = v_src.reshape(rows, *head_geom)
    else:
        ks, vs = k_src, v_src
    if k_dst.ndim == 4:
        page_size = k_dst.shape[1]
        pages = loc // page_size
        offsets = loc % page_size
        k_dst[pages, offsets] = ks
        v_dst[pages, offsets] = vs
    else:
        k_dst[loc] = ks
        v_dst[loc] = vs


def scatter_pa_kv_cache(
    k_src: torch.Tensor,
    v_src: torch.Tensor,
    k_dst: torch.Tensor,
    v_dst: torch.Tensor,
    loc: torch.Tensor,
    enable_pdl: bool | None = None,
) -> None:
    """Fused per-token KV-cache scatter with platform dispatch.

    ``k_dst``/``v_dst`` are ``[slots, heads, dim]`` rows or ``[pages, rows,
    heads, dim]`` pages; ``loc`` indexes token slots as in
    :func:`store_kv_cache`. Ascend NPU routes through the torch-native scatter
    (the fused torch_npu paged kernel is unavailable for this geometry), every
    other platform keeps the portable Triton store.
    """
    n_tokens = k_src.shape[0]
    if n_tokens == 0:
        return
    if current_platform().is_npu:
        _npu_scatter_pa_kv_cache(k_src, v_src, k_dst, v_dst, loc)
        return
    from tokenspeed_kernel.ops.kvcache.triton import store_kv_cache

    store_kv_cache(k_src, v_src, k_dst, v_dst, loc, enable_pdl=enable_pdl)


def zero_byte_ranges(
    backing: torch.Tensor, ranges: list[tuple[int, int]], *, device: str | torch.device
) -> None:
    """Zero byte ranges using the allocation's placement and execution device.

    Args:
        backing: Contiguous uint8 allocation; CUDA execution requires pinned
            memory when the allocation is on the host.
        ranges: (byte offset, byte count) pairs relative to the tensor's data_ptr.
        device: Execution device. GPU work follows its current stream; callers
            retain host allocations until that work completes. CPU execution
            clears CPU allocations synchronously.
    """
    if not ranges:
        return
    if backing.dtype != torch.uint8 or not backing.is_contiguous():
        raise ValueError("backing must be a contiguous uint8 tensor")
    if any(
        offset < 0 or size <= 0 or offset + size > backing.numel()
        for offset, size in ranges
    ):
        raise ValueError("ranges must be non-empty and lie within backing")

    execution_device = torch.device(device)
    if execution_device.type == "cpu":
        if backing.device.type != "cpu":
            raise ValueError("CPU zeroing requires host storage")
        for offset, size in ranges:
            backing[offset : offset + size].zero_()
    elif backing.device.type == "cpu":
        from tokenspeed_kernel.ops.kvcache.cute_dsl import (
            cute_dsl_zero_host_byte_ranges,
        )

        cute_dsl_zero_host_byte_ranges(backing, ranges, device=execution_device)
    else:
        from tokenspeed_kernel.ops.kvcache.triton import (
            zero_byte_ranges as zero_device_byte_ranges,
        )

        zero_device_byte_ranges(backing, ranges)
