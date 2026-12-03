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

"""Ascend draft-tree window attention (R-09, NextN tree speculative verify).

The portable Triton leaf (``attention/tree/triton.py``) attends, for every
verify / drafting query row, the *rest* of a request's keys (the committed
prefix tail plus the tree window) and merges that into the causal prefix
partial it is handed. This Ascend leaf gets the same result from one
``npu_fused_infer_attention_score`` call per request over the gathered
tail+window keys, then an online-softmax (base-2) merge with the prefix
partial:

* keys are gathered from the paged cache through ``page_table`` -- the tree
  index organization -- into one dense ``tail+window`` block per request;
* per-row tree visibility (prefix tail + mask bits) becomes the FIA
  ``atten_mask`` (True = masked);
* FIA returns the rest attention output and its natural-log LSE, which is
  converted to base 2 and merged with the caller's base-2 ``prefix_lse``.

Only MHA/GQA rows are served (``q`` has ``head_dim`` channels, no rotary
tail); MLA butterfly rows (``ROPE_DIM > 0``) are not mounted here and raise.
"""

from __future__ import annotations

import torch
import torch_npu

_LOG2_E = 1.4426950408889634


def tree_window_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    seq_lens: torch.Tensor,
    mask: torch.Tensor,
    prefix_out: torch.Tensor,
    prefix_lse: torch.Tensor,
    *,
    rows_per_req: int,
    window: int,
    causal_prefix: bool,
    page_size: int,
    sm_scale: float,
) -> torch.Tensor:
    """Finish draft-tree attention from a causal prefix partial on Ascend.

    Same contract as ``tokenspeed_kernel.ops.attention.tree.tree_window_attention``:
    ``q`` is ``[bs * rows_per_req, num_q_heads, key_dim]``, the caches are paged
    ``[slots, num_kv_heads, *dim]`` rows, ``prefix_lse`` is the base-2
    log-sum-exp of the caller's causal prefix partial, and the return is
    ``[bs * rows_per_req, num_q_heads, head_dim]`` in ``q.dtype``.
    """
    num_rows, num_q_heads, q_dim = q.shape
    num_kv_heads = k_cache.shape[1]
    head_dim = v_cache.shape[2]
    rope_dim = q_dim - head_dim
    if rope_dim != 0:
        raise NotImplementedError(
            "Ascend tree_window_attention serves MHA/GQA rows (key_dim == "
            f"head_dim); MLA rotary rows (ROPE_DIM={rope_dim}) are not mounted"
        )

    rows = rows_per_req
    width = window
    bs = num_rows // rows
    out = q.new_empty(num_rows, num_q_heads, head_dim)
    if bs == 0:
        return out

    tail = rows - 1 if causal_prefix else 0
    total = tail + width
    words = (width + 63) // 64
    # A tail+window block can only reach total (<= rows-1+window) keys; every row
    # of a request reads the same block, distinguished only by its mask.
    device = q.device
    prefix = (seq_lens - width).to(torch.int64)  # [bs] committed prefix per request
    first = prefix - tail  # [bs] first gathered key of the tail+window block
    cols = torch.arange(total, device=device, dtype=torch.int64)
    pos = first[:, None] + cols[None, :]  # [bs, total] logical key positions
    # Gather the block through the page table (tree index organization).
    pages = pos // page_size
    offsets = pos % page_size
    page_ids = page_table.gather(1, pages.clamp(0, page_table.shape[1] - 1))
    slots = page_ids.to(torch.int64) * page_size + offsets
    slots = slots.clamp(0, k_cache.shape[0] - 1)  # invalid slots are masked below
    k_tail = k_cache[slots]  # [bs, total, num_kv_heads, head_dim]
    v_tail = v_cache[slots]  # [bs, total, num_kv_heads, head_dim]

    # Per-(request, row) visibility over the gathered block.
    in_range = pos >= 0  # [bs, total]
    visible = torch.zeros(bs, rows, total, dtype=torch.bool, device=device)
    if tail > 0:
        r_idx = torch.arange(rows, device=device)
        # A causal prefix partial of row r covers [0, first + r); the tail
        # position first + c is visible iff pos >= first + r, i.e. c >= r.
        tail_vis = (r_idx[None, :, None] <= cols[None, None, :tail]) & (
            in_range[:, None, :tail]
        )
        visible[:, :, :tail] = tail_vis
    if width > 0:
        g = torch.arange(bs * rows, device=device)
        wcol = torch.arange(width, device=device)
        # mask holds one int64 word per 64 window keys, per row, contiguous.
        words_vals = mask[g[:, None] * words + (wcol[None, :] // 64)]
        bit = ((words_vals >> (wcol[None, :] % 64)) & 1) == 1
        visible[:, :, tail:] = bit.reshape(bs, rows, width) & in_range[:, None, tail:]

    any_visible = visible.reshape(bs * rows, total).any(dim=1)  # [bs*rows]

    # Expand each request's block to its rows: every row of a request reads it.
    k_rows = (
        k_tail.unsqueeze(1)
        .expand(bs, rows, total, num_kv_heads, head_dim)
        .reshape(bs * rows, total, num_kv_heads, head_dim)
        .transpose(1, 2)
        .contiguous()
    )
    v_rows = (
        v_tail.unsqueeze(1)
        .expand(bs, rows, total, num_kv_heads, head_dim)
        .reshape(bs * rows, total, num_kv_heads, head_dim)
        .transpose(1, 2)
        .contiguous()
    )
    q_bnsd = q.reshape(bs * rows, num_q_heads, 1, head_dim).contiguous()
    # atten_mask True == masked; a query row attends its visible block keys.
    atten_mask = (~visible).reshape(bs * rows, 1, 1, total).contiguous()

    rest_out, rest_lse = torch_npu.npu_fused_infer_attention_score(
        q_bnsd,
        k_rows,
        v_rows,
        atten_mask=atten_mask,
        num_heads=num_q_heads,
        num_key_value_heads=num_kv_heads,
        scale=sm_scale,
        input_layout="BNSD",
        sparse_mode=0,
        softmax_lse_flag=True,
    )
    rest_out = rest_out.reshape(bs * rows, num_q_heads, head_dim)
    rest_lse = rest_lse.reshape(bs * rows, num_q_heads)  # natural log
    # A row whose block is entirely masked contributes nothing; FIA does not
    # guarantee -inf LSE there, so zero it explicitly (the Triton leaf does the
    # same through its run_sum > 0 guard).
    neg_inf = torch.full_like(rest_lse, float("-inf"))
    rest_lse = torch.where(any_visible[:, None], rest_lse, neg_inf)
    rest_out = torch.where(
        any_visible[:, None, None], rest_out, torch.zeros_like(rest_out)
    )
    # Natural-log -> base-2 LSE, matching the caller's prefix_lse domain.
    rest_lse_log2 = rest_lse * _LOG2_E

    p_out = prefix_out.reshape(bs * rows, num_q_heads, head_dim)
    p_lse = prefix_lse.reshape(bs * rows, num_q_heads)  # base-2, -inf if no key

    # Two-part online-softmax merge: out = (out_p * 2^(lse_p - L) +
    # out_r * 2^(lse_r - L)), L = logaddexp2(lse_p, lse_r).
    total_lse = torch.logaddexp2(p_lse, rest_lse_log2)
    finite = torch.isfinite(total_lse)
    w_p = torch.where(
        torch.isfinite(p_lse),
        torch.exp2(p_lse - total_lse),
        torch.zeros_like(p_lse),
    )
    w_r = torch.where(
        torch.isfinite(rest_lse_log2),
        torch.exp2(rest_lse_log2 - total_lse),
        torch.zeros_like(rest_lse_log2),
    )
    merged = w_p[..., None] * p_out + w_r[..., None] * rest_out
    merged = torch.where(finite[..., None], merged, torch.zeros_like(merged))
    out = merged.to(q.dtype)
    return out


__all__ = ["tree_window_attention"]
