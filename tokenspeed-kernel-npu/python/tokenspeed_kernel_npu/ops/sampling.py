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

"""Ascend graph-safe sampling primitives provided by flash-npu-kernel.

The optional ``flash_ops`` extension supplies the native ``npu_sample``
operators. When it is not installed this module stays importable and serves
portable Torch fallbacks for probability filtering, min-p renormalization,
inverse-CDF sampling, greedy chain verification and target-only chain
speculative verification. The fallbacks avoid host scalar reads so they can be
captured into device graphs like the native operators.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import torch

logger = logging.getLogger(__name__)

try:
    import flash_ops  # noqa: F401

    _FLASH_OPS_AVAILABLE = True
except ModuleNotFoundError as exc:
    # Only a missing ``flash_ops`` extension itself means the portable
    # fallbacks should be used. A broken installation (a missing dependency
    # inside ``flash_ops``, a failed import, or a load error) must surface
    # instead of silently degrading.
    if exc.name != "flash_ops":
        raise
    _FLASH_OPS_AVAILABLE = False
    logger.warning(
        "flash_ops is unavailable; using the portable Torch sampling "
        "fallbacks (graph-safe, slower than native kernels)."
    )

_NATIVE_OP_NAMES = (
    "fused_topk_topp_renorm",
    "npu_sampling_workspace",
    "npu_sample_from_probs",
    "npu_verify_chain_greedy",
    "npu_chain_speculative_sampling_target_only",
    "npu_min_p_renorm",
)

if _FLASH_OPS_AVAILABLE:
    for _name in _NATIVE_OP_NAMES:
        if not hasattr(torch.ops.custom, _name):
            raise RuntimeError(
                f"Missing custom::{_name}; rebuild flash_ops with sampling operators"
            )


@dataclass(frozen=True)
class SamplingWorkspace:
    """Retain the operator-allocated scratch tensors across graph replay."""

    partial_sums: torch.Tensor
    selected_blocks: torch.Tensor
    residuals: torch.Tensor
    rejected_ids: torch.Tensor
    sample_positions: torch.Tensor

    @classmethod
    def create(cls, max_rows: int, vocab_size: int, device: torch.device | str):
        if max_rows <= 0 or vocab_size <= 0:
            raise ValueError(
                "max_rows and vocab_size must be positive, got "
                f"max_rows={max_rows}, vocab_size={vocab_size}"
            )
        device = torch.device(device)
        if _FLASH_OPS_AVAILABLE:
            return cls(
                *torch.ops.custom.npu_sampling_workspace(
                    max_rows, vocab_size, device
                )
            )
        # The portable fallbacks keep no scratch state; empty placeholders keep
        # the dataclass shape so callers can hold and pass the workspace.
        return cls(
            partial_sums=torch.empty(0, dtype=torch.float32, device=device),
            selected_blocks=torch.empty(0, dtype=torch.int32, device=device),
            residuals=torch.empty(0, dtype=torch.float32, device=device),
            rejected_ids=torch.empty(0, dtype=torch.int32, device=device),
            sample_positions=torch.empty(0, dtype=torch.int32, device=device),
        )


def _torch_fused_topk_topp_renorm(
    probs: torch.Tensor,
    top_ks: torch.Tensor,
    top_ps: torch.Tensor,
) -> torch.Tensor:
    """Softmax each row's top-k logits, apply top-p and renormalize.

    ``probs`` is the temperature-scaled logits accepted by the native
    operator despite the historical parameter name.
    """
    logits = probs.float()
    rows, vocab = logits.shape
    if rows == 0:
        return logits.clone()
    # Sort instead of per-row topk so every row's dynamic top_k feeds a
    # tensor mask: no host scalar read, graph-capture safe.
    ks = top_ks.to(torch.long).clamp(min=1, max=vocab)
    order = torch.argsort(logits, dim=-1, descending=True, stable=True)
    sorted_logits = logits.gather(-1, order)
    positions = torch.arange(vocab, device=logits.device).unsqueeze(0)
    topk_mask = positions < ks.unsqueeze(1)
    kept = torch.softmax(
        sorted_logits.masked_fill(~topk_mask, float("-inf")), dim=-1
    )
    top_p = top_ps.to(torch.float32).unsqueeze(1)
    # Match torch_topk_topp_renorm: p >= 1 disables the top-p cutoff and
    # 0 <= p < 1 keeps the smallest prefix whose cumulative mass reaches p.
    # Shifting the inclusive cumulative sum avoids subtracting a probability
    # from its own prefix (which can round a boundary back below top_p), so a
    # prefix landing exactly on p does not keep an extra token. Position 0 is
    # always kept, so p <= 0 still retains the first token.
    cumulative = kept.cumsum(dim=-1)
    cumulative_before = torch.cat(
        (torch.zeros_like(cumulative[:, :1]), cumulative[:, :-1]), dim=-1
    )
    keep_mask = (top_p >= 1.0) | (cumulative_before < top_p) | (positions == 0)
    kept = kept.masked_fill(~keep_mask, 0.0)
    kept = kept / kept.sum(dim=-1, keepdim=True).clamp_min(1.0e-20)
    out = torch.zeros_like(logits)
    out.scatter_(1, order, kept)
    return out


def _torch_min_p_renorm_prob(
    probs: torch.Tensor, min_p: torch.Tensor
) -> torch.Tensor:
    """Zero probabilities below ``min_p * row_max`` and renormalize."""
    threshold = min_p.to(probs.dtype).view(-1, 1) * probs.max(
        dim=-1, keepdim=True
    ).values
    out = torch.where(probs >= threshold, probs, torch.zeros_like(probs))
    return out / out.sum(dim=-1, keepdim=True).clamp_min(1.0e-20)


def _torch_sample_from_probs(
    probs: torch.Tensor,
    coins: torch.Tensor,
    workspace: SamplingWorkspace,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Inverse-CDF sampling with caller-provided coins."""
    del workspace
    if out is None:
        out = torch.empty((probs.shape[0],), dtype=torch.int32, device=probs.device)
    cdf = torch.cumsum(probs.float(), dim=-1)
    # Match the native operator contract: coins are fractions of the row's
    # total probability mass, so unnormalized probs are handled correctly too.
    targets = coins.float().unsqueeze(-1) * cdf[:, -1:]
    indices = (cdf <= targets).sum(dim=-1)
    out.copy_(indices.clamp(max=probs.shape[-1] - 1).to(out.dtype))
    return out


def _torch_verify_chain_greedy(
    predicts: torch.Tensor,
    accept_index: torch.Tensor,
    accept_token_num: torch.Tensor,
    candidates: torch.Tensor,
    target_predict: torch.Tensor,
) -> None:
    """Pure-torch greedy chain verification (same contract as greedy.py)."""
    bs, n = candidates.shape
    if target_predict.ndim == 1:
        target_predict = target_predict.reshape(bs, n)
    match = candidates[:, 1:] == target_predict[:, :-1].to(candidates.dtype)
    leading = torch.cumprod(match.to(torch.int32), dim=1)
    num_accepted = leading.sum(dim=1).to(torch.int32)
    predicts.copy_(target_predict.reshape(-1).to(predicts.dtype))
    device = candidates.device
    pos = torch.arange(n, device=device).unsqueeze(0)
    batch_off = torch.arange(bs, device=device).unsqueeze(1) * n
    flat_idx = (batch_off + pos).to(torch.int32)
    valid = pos <= num_accepted.unsqueeze(1)
    accept_index.copy_(torch.where(valid, flat_idx, torch.full_like(accept_index, -1)))
    accept_token_num.copy_(num_accepted)


def _torch_chain_speculative_sampling_target_only(
    predicts: torch.Tensor,
    accept_index: torch.Tensor,
    accept_token_num: torch.Tensor,
    candidates: torch.Tensor,
    uniform_samples: torch.Tensor,
    uniform_samples_for_final_sampling: torch.Tensor,
    target_probs: torch.Tensor,
    *,
    threshold_single: float = 1.0,
    threshold_acc: float = 1.0,
) -> None:
    """Portable target-only chain verification mirroring the native operator.

    Column 0 of ``candidates`` is the anchor and columns 1..N-1 are drafts.
    Draft ``i`` is accepted while ``coin[i-1] <= p_i / threshold_acc`` (or
    ``p_i >= threshold_single``), stopping at the first rejection. The
    residual/bonus token is drawn with the final coin from
    ``target_probs[row, num_accepted]``, with the rejected draft lane zeroed
    when a rejection occurred. Like the native operator, only the accepted
    prefix slots and the bonus slot are written; the unused tail of
    ``predicts`` keeps the caller's original values. All steps are tensor ops
    without host reads, so the same code runs inside device graph capture.
    """
    if candidates.ndim != 2:
        raise ValueError(f"candidates must be 2D, got {candidates.ndim}D")
    bs, width = candidates.shape
    if width < 1:
        raise ValueError("a verification chain must contain its anchor token")
    vocab = target_probs.shape[-1]
    if target_probs.shape[:2] != (bs, width):
        raise ValueError(
            f"target_probs shape {tuple(target_probs.shape)} does not match "
            f"candidates ({bs}, {width})"
        )
    if accept_index.shape[0] < bs or accept_index.shape[1] != width:
        raise ValueError(
            f"accept_index shape {tuple(accept_index.shape)} does not match "
            f"candidates ({bs}, {width})"
        )
    if accept_token_num.numel() < bs:
        raise ValueError(
            f"accept_token_num has {accept_token_num.numel()} entries, need {bs}"
        )
    predicts_flat = predicts.view(-1)
    if predicts_flat.numel() < bs * width:
        raise ValueError(
            f"predicts has {predicts_flat.numel()} entries, need {bs * width}"
        )
    device = candidates.device
    rows = torch.arange(bs, device=device)
    base = rows * width
    target_probs_f = target_probs.float()

    if width > 1:
        drafts = candidates[:, 1:].to(torch.long)
        draft_probs = (
            target_probs_f[:, : width - 1, :]
            .gather(-1, drafts.unsqueeze(-1))
            .squeeze(-1)
        )
        coins = uniform_samples[:, : width - 1].float()
        accepted = (draft_probs >= threshold_single) | (
            coins <= draft_probs / max(float(threshold_acc), 1e-9)
        )
        active = torch.cumprod(accepted.to(torch.int32), dim=1).to(torch.bool)
        num_accepted = active.sum(dim=1).to(torch.int32)
    else:
        drafts = None
        active = torch.zeros((bs, 0), dtype=torch.bool, device=device)
        num_accepted = torch.zeros((bs,), dtype=torch.int32, device=device)

    final_probs = target_probs_f.gather(
        1, num_accepted.long().view(bs, 1, 1).expand(bs, 1, vocab)
    ).squeeze(1)
    if width > 1:
        has_rejection = num_accepted < (width - 1)
        rejected_col = torch.where(
            has_rejection,
            num_accepted + 1,
            torch.zeros_like(num_accepted),
        ).to(torch.long)
        rejected_ids = candidates.gather(1, rejected_col.unsqueeze(1)).squeeze(
            1
        ).to(torch.long).clamp(0, vocab - 1)
        reject_mask = torch.zeros_like(final_probs, dtype=torch.bool)
        reject_mask.scatter_(
            1, rejected_ids.unsqueeze(1), has_rejection.unsqueeze(1)
        )
        final_probs = final_probs.masked_fill(reject_mask, 0.0)

    final_coins = uniform_samples_for_final_sampling.float()
    u = final_coins * final_probs.sum(dim=-1)
    cdf = torch.cumsum(final_probs, dim=-1)
    sampled = (cdf <= u.unsqueeze(-1)).sum(dim=-1).clamp(max=vocab - 1)

    accept_vals = torch.full((bs, width), -1, dtype=torch.int32, device=device)
    first_col = torch.ones((bs, 1), dtype=torch.bool, device=device)
    if width > 1:
        cols = torch.arange(width, device=device, dtype=torch.int32).unsqueeze(0)
        flat_ids = base.to(torch.int32).unsqueeze(1) + cols
        valid = torch.cat([first_col, active], dim=1)
        accept_vals = torch.where(valid, flat_ids, accept_vals)
    else:
        accept_vals = torch.where(
            first_col, base.to(torch.int32).unsqueeze(1), accept_vals
        )
    accept_index[:bs].copy_(accept_vals)
    accept_token_num[:bs].copy_(num_accepted)

    draft_slots = torch.zeros((bs, width), dtype=torch.int32, device=device)
    draft_mask = torch.zeros((bs, width), dtype=torch.bool, device=device)
    if width > 1:
        draft_slots[:, : width - 1] = torch.where(
            active,
            drafts.to(torch.int32),
            draft_slots[:, : width - 1],
        )
        draft_mask[:, : width - 1] = active
    num_accepted_long = num_accepted.to(torch.long)
    final_slots = base + num_accepted_long
    out_flat = draft_slots.reshape(-1).scatter(
        0, final_slots, sampled.to(torch.int32)
    )
    columns = torch.arange(width, device=device, dtype=torch.long).unsqueeze(0)
    write_mask = draft_mask | (
        columns == num_accepted_long.unsqueeze(1)
    )
    existing = predicts_flat[: bs * width]
    existing.copy_(torch.where(write_mask.reshape(-1), out_flat, existing))


def fused_topk_topp_renorm(probs, top_ks, top_ps, *, out=None):
    """Filter each row through the native top-k/top-p operator."""
    if out is not None and (
        out.shape != probs.shape
        or out.dtype != torch.float32
        or out.device != probs.device
    ):
        raise ValueError(
            "out must match probs in shape and device and have float32 dtype"
        )
    if _FLASH_OPS_AVAILABLE:
        result = torch.ops.custom.fused_topk_topp_renorm(probs, top_ks, top_ps)
    else:
        result = _torch_fused_topk_topp_renorm(probs, top_ks, top_ps)
    if out is not None:
        out.copy_(result)
        return out
    return result


def sample_from_probs(probs, coins, workspace, *, out=None):
    """Sample using caller-provided coins, outputs and retained scratch."""
    if out is None:
        out = torch.empty((probs.shape[0],), dtype=torch.int32, device=probs.device)
    if not _FLASH_OPS_AVAILABLE:
        return _torch_sample_from_probs(probs, coins, workspace, out=out)
    return torch.ops.custom.npu_sample_from_probs(
        probs,
        coins,
        workspace.partial_sums,
        workspace.selected_blocks,
        workspace.residuals,
        workspace.rejected_ids,
        workspace.sample_positions,
        out,
    )


def chain_speculative_sampling_target_only(
    predicts,
    accept_index,
    accept_token_num,
    candidates,
    uniform_samples,
    uniform_samples_for_final_sampling,
    target_probs,
    workspace,
    *,
    threshold_single=1.0,
    threshold_acc=1.0,
):
    """Verify a chain through the native operator or the portable fallback."""
    if not _FLASH_OPS_AVAILABLE:
        return _torch_chain_speculative_sampling_target_only(
            predicts,
            accept_index,
            accept_token_num,
            candidates,
            uniform_samples,
            uniform_samples_for_final_sampling,
            target_probs,
            threshold_single=threshold_single,
            threshold_acc=threshold_acc,
        )
    torch.ops.custom.npu_chain_speculative_sampling_target_only(
        predicts,
        accept_index,
        accept_token_num,
        candidates,
        uniform_samples,
        uniform_samples_for_final_sampling,
        target_probs,
        workspace.partial_sums,
        workspace.selected_blocks,
        workspace.residuals,
        workspace.rejected_ids,
        workspace.sample_positions,
        threshold_single,
        threshold_acc,
    )


def verify_chain_greedy(
    predicts, accept_index, accept_token_num, candidates, target_predict
):
    """Verify the greedy prefix into the caller-owned output tensors."""
    if not _FLASH_OPS_AVAILABLE:
        return _torch_verify_chain_greedy(
            predicts, accept_index, accept_token_num, candidates, target_predict
        )
    torch.ops.custom.npu_verify_chain_greedy(
        predicts, accept_index, accept_token_num, candidates, target_predict
    )


def min_p_renorm_prob(probs, min_p):
    """Apply min-p renormalization through the native operator or fallback."""
    if _FLASH_OPS_AVAILABLE:
        return torch.ops.custom.npu_min_p_renorm(probs, min_p)
    return _torch_min_p_renorm_prob(probs, min_p)


__all__ = [
    "SamplingWorkspace",
    "chain_speculative_sampling_target_only",
    "fused_topk_topp_renorm",
    "min_p_renorm_prob",
    "sample_from_probs",
    "verify_chain_greedy",
]
