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

"""Portable Torch sampling fallbacks on Ascend, including graph replay."""

from __future__ import annotations

import math
import os
import subprocess
import sys
import textwrap

import pytest
import torch

pytest.importorskip("torch_npu")
pytestmark = pytest.mark.skipif(
    not torch.npu.is_available(), reason="requires Ascend NPU"
)

_LOGITS = [
    [3.0, 1.0, 2.0, 0.0, -1.0, 4.0, 2.5, -2.0],
    [0.1, -0.2, 0.5, 2.0, -1.0, 1.0, 0.3, 0.0],
    [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
]


@pytest.fixture
def portable_sampling(monkeypatch):
    """Import the module and force the portable fallback dispatch path."""
    import tokenspeed_kernel_npu.ops.sampling as sampling

    monkeypatch.setattr(sampling, "_FLASH_OPS_AVAILABLE", False)
    return sampling


def _reference_topk_topp(
    logits: torch.Tensor, top_ks: torch.Tensor, top_ps: torch.Tensor
) -> torch.Tensor:
    """CPU reference: softmax logits, then the repository torch operator."""
    from tokenspeed_kernel.numerics.torch.sampling import torch_topk_topp_renorm

    return torch_topk_topp_renorm(
        torch.softmax(logits.float(), dim=-1), top_ks, top_ps
    )


@pytest.mark.parametrize(
    ("top_ks", "top_ps"),
    [
        ([3, 4, 2], [0.7, 0.8, 1.0]),
        ([1, 8, 5], [1.0, 0.55, 0.75]),
    ],
)
def test_portable_topk_topp_matches_cpu(portable_sampling, top_ks, top_ps):
    host_logits = torch.tensor(_LOGITS, dtype=torch.float32)
    host_ks = torch.tensor(top_ks, dtype=torch.int32)
    host_ps = torch.tensor(top_ps, dtype=torch.float32)
    actual = portable_sampling.fused_topk_topp_renorm(
        host_logits.npu(), host_ks.npu(), host_ps.npu()
    ).cpu()
    expected = _reference_topk_topp(host_logits, host_ks, host_ps)

    assert actual.shape == host_logits.shape
    assert (actual >= 0).all()
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(
        actual.sum(dim=-1), torch.ones(len(_LOGITS)), atol=1e-5, rtol=0
    )
    order = torch.argsort(host_logits, dim=-1, descending=True, stable=True)
    for row in range(len(_LOGITS)):
        outside = order[row, int(top_ks[row]) :]
        assert torch.count_nonzero(actual[row, outside]).item() == 0


def test_topk_topp_boundaries_match_reference(portable_sampling):
    host_logits = torch.tensor(
        [
            [3.0, 1.0, 2.0, 0.0],  # top_p == 1.0: no top-p cutoff
            [math.log(3.0), 0.0, -100.0, -100.0],  # prefix cumsum == top_p
            [1.0, 2.0, 4.0, 3.0],  # top_p == 0: keep at least the first token
            [0.5, 3.0, 1.0, 2.0],  # negative top_p behaves like zero
        ],
        dtype=torch.float32,
    )
    host_ks = torch.tensor([4, 2, 4, 4], dtype=torch.int32)
    exact_cumulative = torch.softmax(host_logits[1], dim=-1)[0].item()
    host_ps = torch.tensor(
        [1.0, exact_cumulative, 0.0, -0.5], dtype=torch.float32
    )
    expected = _reference_topk_topp(host_logits, host_ks, host_ps)
    actual = portable_sampling.fused_topk_topp_renorm(
        host_logits.npu(), host_ks.npu(), host_ps.npu()
    ).cpu()

    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    # p >= 1 keeps the full vocabulary.
    assert torch.count_nonzero(actual[0]).item() == 4
    # A prefix whose cumulative mass equals top_p exactly is the final prefix:
    # the next token is not retained.
    assert torch.count_nonzero(actual[1]).item() == 1
    assert actual[1, 0].item() == pytest.approx(1.0)
    # p <= 0 still keeps the (first) highest-probability token.
    for row, top_token in ((2, 2), (3, 1)):
        assert torch.count_nonzero(actual[row]).item() == 1
        assert actual[row, top_token].item() == pytest.approx(1.0)


def test_portable_min_p_renorm_zeroes_below_threshold(portable_sampling):
    from tokenspeed_kernel.numerics.torch.sampling import torch_min_p_renorm_prob

    host_probs = torch.tensor(
        [[0.5, 0.3, 0.15, 0.05], [0.1, 0.2, 0.3, 0.4]],
        dtype=torch.float32,
    )
    host_min_p = torch.tensor([0.45, 0.55], dtype=torch.float32)
    actual = portable_sampling.min_p_renorm_prob(
        host_probs.npu(), host_min_p.npu()
    ).cpu()
    expected = torch_min_p_renorm_prob(host_probs, host_min_p)

    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)
    threshold = host_min_p.view(-1, 1) * host_probs.max(dim=-1, keepdim=True).values
    assert torch.count_nonzero(actual[host_probs < threshold]).item() == 0
    torch.testing.assert_close(
        actual.sum(dim=-1), torch.ones(2), atol=1e-6, rtol=0
    )
    assert actual[0, 0] > 0
    assert actual[1, 3] > 0


def _reference_sample_from_probs(
    host_probs: torch.Tensor, host_coins: torch.Tensor
) -> torch.Tensor:
    """Independent inverse-CDF reference over double-precision rows."""
    cdf_double = torch.cumsum(host_probs.double(), dim=-1)
    cdf_total = cdf_double[:, -1:]
    coins_double = host_coins.double()
    indices = torch.searchsorted(
        cdf_double, coins_double[:, None] * cdf_total, right=True
    ).squeeze(1)
    return indices.clamp(max=host_probs.shape[-1] - 1).to(torch.int32)


def test_portable_sample_from_probs_matches_cpu(portable_sampling):
    host_probs = torch.tensor(
        [
            [0.1, 0.2, 0.3, 0.2, 0.2],
            [0.2, 0.2, 0.2, 0.2, 0.2],
            [0.0, 0.0, 0.0, 0.0, 1.0],
            [0.2, 0.4, 1.2, 0.2, 0.0],
            [0.25, 0.25, 0.25, 0.25, 0.0],
            [0.0, 3.0, 1.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )
    host_coins = torch.tensor(
        [0.05, 0.55, 0.99, 0.75, 0.5, 0.8], dtype=torch.float32
    )
    assert (host_probs.sum(dim=-1) != 1).any()
    rows, vocab = host_probs.shape
    workspace = portable_sampling.SamplingWorkspace.create(rows, vocab, "npu")
    out = torch.empty(rows, dtype=torch.int32, device="npu")
    probs = host_probs.npu()
    coins = host_coins.npu()

    result = portable_sampling.sample_from_probs(
        probs, coins, workspace, out=out
    )
    assert result.data_ptr() == out.data_ptr()
    expected = _reference_sample_from_probs(host_probs, host_coins)
    torch.testing.assert_close(result.cpu(), expected, atol=0, rtol=0)

    public_result = portable_sampling.sample_from_probs(probs, coins, workspace)
    assert public_result.shape == (rows,)
    torch.testing.assert_close(public_result.cpu(), expected, atol=0, rtol=0)


def test_portable_verify_chain_greedy_matches_manual(portable_sampling):
    candidates = torch.tensor(
        [[10, 11, 12, 13], [20, 21, 22, 23], [30, 31, 32, 33]],
        dtype=torch.int32,
        device="npu",
    )
    target_predict = torch.tensor(
        [
            [11, 12, 99, 14],  # first two drafts match
            [29, 21, 22, 23],  # first draft mismatches
            [31, 32, 33, 34],  # all three drafts match
        ],
        dtype=torch.int64,
        device="npu",
    )
    bs, width = candidates.shape
    predicts = torch.full((bs * width,), -7, dtype=torch.int32, device="npu")
    accept_index = torch.full((bs, width), -7, dtype=torch.int32, device="npu")
    accept_token_num = torch.full((bs,), -7, dtype=torch.int32, device="npu")

    portable_sampling.verify_chain_greedy(
        predicts, accept_index, accept_token_num, candidates, target_predict
    )

    expected_predicts = target_predict.to(torch.int32).reshape(-1).cpu()
    expected_index = torch.tensor(
        [[0, 1, 2, -1], [4, -1, -1, -1], [8, 9, 10, 11]],
        dtype=torch.int32,
    )
    expected_num = torch.tensor([2, 0, 3], dtype=torch.int32)
    torch.testing.assert_close(predicts.cpu(), expected_predicts, atol=0, rtol=0)
    torch.testing.assert_close(accept_index.cpu(), expected_index, atol=0, rtol=0)
    torch.testing.assert_close(accept_token_num.cpu(), expected_num, atol=0, rtol=0)


def test_portable_chain_target_only_width_one(portable_sampling):
    bs, width, vocab = 2, 1, 5
    candidates = torch.tensor([[3], [1]], dtype=torch.int32, device="npu")
    target_probs = torch.zeros(bs, width, vocab, device="npu")
    target_probs[0, 0, 3] = 1.0
    target_probs[1, 0, 0] = 1.0
    uniform_samples = torch.zeros((bs, 0), device="npu")
    final_coins = torch.tensor([0.5, 0.5], device="npu")
    predicts = torch.full((bs * width,), -1, dtype=torch.int32, device="npu")
    accept_index = torch.full((bs, width), -1, dtype=torch.int32, device="npu")
    accept_token_num = torch.full((bs,), -1, dtype=torch.int32, device="npu")
    workspace = portable_sampling.SamplingWorkspace.create(bs, vocab, "npu")

    portable_sampling.chain_speculative_sampling_target_only(
        predicts,
        accept_index,
        accept_token_num,
        candidates,
        uniform_samples,
        final_coins,
        target_probs,
        workspace,
    )

    assert accept_index.shape == (bs, width)
    assert accept_token_num.shape == (bs,)
    torch.testing.assert_close(
        predicts.cpu(), torch.tensor([3, 0], dtype=torch.int32), atol=0, rtol=0
    )
    torch.testing.assert_close(
        accept_index.cpu(),
        torch.tensor([[0], [1]], dtype=torch.int32),
        atol=0,
        rtol=0,
    )
    torch.testing.assert_close(
        accept_token_num.cpu(),
        torch.tensor([0, 0], dtype=torch.int32),
        atol=0,
        rtol=0,
    )
    assert ((predicts >= 0) & (predicts < vocab)).all()


def test_portable_chain_target_only_width_two(portable_sampling):
    bs, width, vocab = 2, 2, 5
    candidates = torch.tensor([[4, 1], [2, 3]], dtype=torch.int32, device="npu")
    target_probs = torch.zeros(bs, width, vocab, device="npu")
    target_probs[0, 0] = torch.tensor([0.2, 0.8, 0.0, 0.0, 0.0], device="npu")
    target_probs[0, 1] = torch.tensor([0.0, 0.0, 0.0, 0.0, 1.0], device="npu")
    # Row 1 rejects draft token 3 (p=0.4 < coin=0.5); the rejected token's
    # probability is zeroed before drawing the bonus token.
    target_probs[1, 0] = torch.tensor([0.1, 0.1, 0.2, 0.4, 0.2], device="npu")
    target_probs[1, 1] = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0], device="npu")
    uniform_samples = torch.tensor([[0.5], [0.5]], device="npu")
    final_coins = torch.tensor([0.5, 0.5], device="npu")
    predicts = torch.full((bs * width,), -1, dtype=torch.int32, device="npu")
    accept_index = torch.full((bs, width), -1, dtype=torch.int32, device="npu")
    accept_token_num = torch.full((bs,), -1, dtype=torch.int32, device="npu")
    workspace = portable_sampling.SamplingWorkspace.create(bs, vocab, "npu")

    portable_sampling.chain_speculative_sampling_target_only(
        predicts,
        accept_index,
        accept_token_num,
        candidates,
        uniform_samples,
        final_coins,
        target_probs,
        workspace,
    )

    assert accept_index.shape == (bs, width)
    assert accept_token_num.shape == (bs,)
    cpu_predicts = predicts.cpu()
    # Row 1 rejects its only draft, so only the bonus slot (0) is written; the
    # unused tail slot (1) keeps the caller's -1 sentinel.
    torch.testing.assert_close(
        cpu_predicts,
        torch.tensor([1, 4, 2, -1], dtype=torch.int32),
        atol=0,
        rtol=0,
    )
    written = cpu_predicts[:3]
    assert ((written >= 0) & (written < vocab)).all()
    torch.testing.assert_close(
        accept_index.cpu(),
        torch.tensor([[0, 1], [2, -1]], dtype=torch.int32),
        atol=0,
        rtol=0,
    )
    torch.testing.assert_close(
        accept_token_num.cpu(),
        torch.tensor([1, 0], dtype=torch.int32),
        atol=0,
        rtol=0,
    )


def test_portable_chain_target_only_preserves_unused_tail(portable_sampling):
    bs, width, vocab = 2, 4, 5
    candidates = torch.tensor(
        [[0, 1, 2, 3], [0, 3, 4, 1]], dtype=torch.int32, device="npu"
    )
    host_target_probs = torch.zeros(bs, width, vocab, dtype=torch.float32)
    host_target_probs[0, 0] = torch.tensor([0.0, 0.9, 0.0, 0.0, 0.0])
    host_target_probs[0, 1] = torch.tensor([0.0, 0.0, 0.2, 0.0, 0.8])
    host_target_probs[0, 2] = torch.tensor([0.0, 0.0, 0.0, 0.0, 1.0])
    host_target_probs[1, 0] = torch.tensor([0.0, 0.5, 0.4, 0.1, 0.0])
    host_target_probs[1, 1] = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0])
    host_target_probs[1, 2] = torch.tensor([0.0, 1.0, 0.0, 0.0, 0.0])
    target_probs = host_target_probs.npu()

    uniform_samples = torch.full(
        (bs, width), 0.5, dtype=torch.float32, device="npu"
    )
    final_coins = torch.full((bs,), 0.5, dtype=torch.float32, device="npu")
    sentinels = torch.tensor(
        [90, 91, 92, 93, 94, 95, 96, 97], dtype=torch.int32, device="npu"
    )
    predicts = sentinels.clone()
    accept_index = torch.full((bs, width), -1, dtype=torch.int32, device="npu")
    accept_token_num = torch.full((bs,), -1, dtype=torch.int32, device="npu")
    workspace = portable_sampling.SamplingWorkspace.create(bs, vocab, "npu")

    portable_sampling.chain_speculative_sampling_target_only(
        predicts,
        accept_index,
        accept_token_num,
        candidates,
        uniform_samples,
        final_coins,
        target_probs,
        workspace,
    )

    # Row 0 accepts draft 1 then rejects draft 2: slots 0 (draft) and 1
    # (bonus) are written; slots 2-3 keep their sentinels. Row 1 rejects
    # draft 1 immediately: only slot 0 (bonus) is written; slots 1-3 keep
    # their sentinels.
    assert predicts.cpu().tolist() == [1, 4, 92, 93, 1, 95, 96, 97]
    assert accept_index.cpu().tolist() == [[0, 1, -1, -1], [4, -1, -1, -1]]
    assert accept_token_num.cpu().tolist() == [1, 0]


def test_portable_topk_topp_survives_npu_graph_replay(portable_sampling):
    host_logits = torch.tensor(_LOGITS, dtype=torch.float32)
    host_ks = torch.tensor([3, 4, 2], dtype=torch.int32)
    host_ps = torch.tensor([0.7, 0.8, 1.0], dtype=torch.float32)
    logits = host_logits.npu()
    top_ks = host_ks.npu()
    top_ps = host_ps.npu()

    # Warm up before capture so the graph contains only steady-state ops.
    portable_sampling.fused_topk_topp_renorm(logits, top_ks, top_ps)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        captured = portable_sampling.fused_topk_topp_renorm(
            logits, top_ks, top_ps
        )
    graph.replay()
    torch.npu.synchronize()
    torch.testing.assert_close(
        captured.cpu(),
        _reference_topk_topp(host_logits, host_ks, host_ps),
        atol=1e-5,
        rtol=1e-5,
    )

    new_logits = torch.tensor(
        [
            [0.2, -0.5, 2.0, 1.0, -1.0, 0.0, 0.3, 0.1],
            [5.0, 4.0, 3.0, 2.0, 1.0, 0.0, -1.0, -2.0],
            [8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0],
        ],
        dtype=torch.float32,
    )
    new_ks = torch.tensor([4, 2, 5], dtype=torch.int32)
    new_ps = torch.tensor([0.7, 0.95, 0.8], dtype=torch.float32)
    logits.copy_(new_logits.npu())
    top_ks.copy_(new_ks.npu())
    top_ps.copy_(new_ps.npu())
    graph.replay()
    torch.npu.synchronize()
    torch.testing.assert_close(
        captured.cpu(),
        _reference_topk_topp(new_logits, new_ks, new_ps),
        atol=1e-5,
        rtol=1e-5,
    )


def test_portable_chain_target_only_width_three(portable_sampling):
    bs, width, vocab = 1, 3, 4
    candidates = torch.tensor([[0, 1, 2]], dtype=torch.int32, device="npu")
    target_probs = torch.zeros(bs, width, vocab, device="npu")
    target_probs[0, 0] = torch.tensor([0.1, 0.9, 0.0, 0.0], device="npu")
    target_probs[0, 1] = torch.tensor([0.0, 0.0, 1.0, 0.0], device="npu")
    target_probs[0, 2] = torch.tensor([0.0, 0.0, 1.0, 0.0], device="npu")
    uniform_samples = torch.tensor([[0.5, 0.5]], device="npu")
    final_coins = torch.tensor([0.5], device="npu")
    predicts = torch.full((bs * width,), -1, dtype=torch.int32, device="npu")
    accept_index = torch.full((bs, width), -1, dtype=torch.int32, device="npu")
    accept_token_num = torch.full((bs,), -1, dtype=torch.int32, device="npu")
    workspace = portable_sampling.SamplingWorkspace.create(bs, vocab, "npu")

    portable_sampling.chain_speculative_sampling_target_only(
        predicts,
        accept_index,
        accept_token_num,
        candidates,
        uniform_samples,
        final_coins,
        target_probs,
        workspace,
    )

    assert accept_index.shape == (bs, width)
    assert accept_token_num.shape == (bs,)
    assert accept_index.cpu().tolist() == [[0, 1, 2]]
    assert accept_token_num.cpu().tolist() == [2]
    assert predicts.cpu().tolist() == [1, 2, 2]


@pytest.mark.parametrize("width", [1, 2, 4])
@pytest.mark.parametrize("pattern", ["all", "none", "partial", "invalid_tail"])
def test_portable_verify_chain_greedy_matches_runtime_torch_reference(
    portable_sampling, width, pattern
):
    from tokenspeed.runtime.sampling.backends.greedy import (
        _verify_chain_greedy_torch,
    )

    bs = 4
    target_cpu = (
        torch.arange(bs * width, dtype=torch.int64).view(bs, width) + 100
    )
    candidates_cpu = torch.full((bs, width), -7, dtype=torch.int32)
    if width > 1:
        candidates_cpu[:, 1:] = target_cpu[:, :-1].to(torch.int32)
        if pattern == "none":
            candidates_cpu[:, 1:] = -5
        elif pattern == "partial":
            accepted = torch.arange(bs) % width
            mismatch = accepted < width - 1
            rows = torch.arange(bs)[mismatch]
            candidates_cpu[rows, accepted[mismatch] + 1] = -2
        elif pattern == "invalid_tail":
            target_cpu[:, -1] = -1
            candidates_cpu[:, -1] = -1

    expected_predicts = torch.full((bs * width,), 777, dtype=torch.int32)
    expected_accept_index = torch.full((bs, width), 17, dtype=torch.int32)
    expected_accept_token_num = torch.full((bs,), 99, dtype=torch.int32)
    _verify_chain_greedy_torch(
        expected_predicts,
        expected_accept_index,
        expected_accept_token_num,
        candidates_cpu,
        target_cpu,
        bs,
        width,
    )

    candidates = candidates_cpu.to("npu")
    target_predict = target_cpu.to("npu")
    predicts = torch.full((bs * width,), 777, dtype=torch.int32, device="npu")
    accept_index = torch.full((bs, width), 17, dtype=torch.int32, device="npu")
    accept_token_num = torch.full((bs,), 99, dtype=torch.int32, device="npu")
    portable_sampling.verify_chain_greedy(
        predicts,
        accept_index,
        accept_token_num,
        candidates,
        target_predict,
    )

    torch.testing.assert_close(predicts.cpu(), expected_predicts, atol=0, rtol=0)
    torch.testing.assert_close(
        accept_index.cpu(), expected_accept_index, atol=0, rtol=0
    )
    torch.testing.assert_close(
        accept_token_num.cpu(), expected_accept_token_num, atol=0, rtol=0
    )


def test_portable_sampling_workspace_contract(portable_sampling):
    workspace = portable_sampling.SamplingWorkspace.create(4, 11, "npu")
    expected = {
        "partial_sums": torch.float32,
        "selected_blocks": torch.int32,
        "residuals": torch.float32,
        "rejected_ids": torch.int32,
        "sample_positions": torch.int32,
    }
    for field_name, dtype in expected.items():
        tensor = getattr(workspace, field_name)
        assert tensor.shape == (0,)
        assert tensor.dtype == dtype
        assert tensor.device.type == "npu"

    for max_rows, vocab in ((0, 4), (-1, 4), (1, 0), (1, -2)):
        with pytest.raises(ValueError, match="must be positive"):
            portable_sampling.SamplingWorkspace.create(max_rows, vocab, "npu")


def test_native_and_portable_sampling_ops_agree_when_available(monkeypatch):
    import tokenspeed_kernel_npu.ops.sampling as sampling

    if not sampling._FLASH_OPS_AVAILABLE:
        pytest.skip("flash_ops native sampling operators are unavailable")
    try:
        custom = torch.ops.custom
        missing = [
            name for name in sampling._NATIVE_OP_NAMES if not hasattr(custom, name)
        ]
    except Exception:
        missing = list(sampling._NATIVE_OP_NAMES)
    if missing:
        pytest.skip(
            f"torch.ops.custom native sampling operators unavailable: {missing}"
        )

    def set_native(enabled: bool) -> None:
        monkeypatch.setattr(sampling, "_FLASH_OPS_AVAILABLE", enabled)

    logits = torch.tensor(_LOGITS, dtype=torch.float32, device="npu")
    top_ks = torch.tensor([3, 4, 2], dtype=torch.int32, device="npu")
    top_ps = torch.tensor([0.7, 0.8, 1.0], dtype=torch.float32, device="npu")
    set_native(True)
    native_topk = sampling.fused_topk_topp_renorm(logits, top_ks, top_ps).cpu()
    set_native(False)
    fallback_topk = sampling.fused_topk_topp_renorm(logits, top_ks, top_ps).cpu()
    torch.testing.assert_close(native_topk, fallback_topk, atol=1e-5, rtol=1e-5)

    host_probs = torch.tensor(
        [[0.5, 0.3, 0.15, 0.05], [0.1, 0.2, 0.3, 0.4]],
        dtype=torch.float32,
    )
    min_p = torch.tensor([0.45, 0.55], dtype=torch.float32, device="npu")
    min_p_probs = host_probs.to("npu")
    set_native(True)
    native_min_p = sampling.min_p_renorm_prob(min_p_probs, min_p).cpu()
    set_native(False)
    fallback_min_p = sampling.min_p_renorm_prob(min_p_probs, min_p).cpu()
    torch.testing.assert_close(native_min_p, fallback_min_p, atol=1e-5, rtol=1e-5)

    sample_probs_host = torch.tensor(
        [
            [0.1, 0.2, 0.3, 0.2, 0.2],
            [0.2, 0.2, 0.2, 0.2, 0.2],
            [0.0, 0.0, 0.0, 0.0, 1.0],
            [0.2, 0.4, 1.2, 0.2, 0.0],
            [0.25, 0.25, 0.25, 0.25, 0.0],
        ],
        dtype=torch.float32,
    )
    sample_coins_host = torch.tensor(
        [0.05, 0.55, 0.99, 0.75, 0.5], dtype=torch.float32
    )
    sample_probs = sample_probs_host.to("npu")
    sample_coins = sample_coins_host.to("npu")
    sample_rows, sample_vocab = sample_probs_host.shape
    set_native(True)
    native_workspace = sampling.SamplingWorkspace.create(
        sample_rows, sample_vocab, "npu"
    )
    native_samples = sampling.sample_from_probs(
        sample_probs, sample_coins, native_workspace
    ).cpu()
    set_native(False)
    fallback_workspace = sampling.SamplingWorkspace.create(
        sample_rows, sample_vocab, "npu"
    )
    fallback_samples = sampling.sample_from_probs(
        sample_probs, sample_coins, fallback_workspace
    ).cpu()
    torch.testing.assert_close(native_samples, fallback_samples, atol=0, rtol=0)

    greedy_candidates = torch.tensor(
        [[10, 11, 12, 13], [20, 21, 22, 23], [30, 31, 32, 33]],
        dtype=torch.int32,
        device="npu",
    )
    greedy_target = torch.tensor(
        [[11, 12, 99, 14], [29, 21, 22, 23], [31, 32, 33, 34]],
        dtype=torch.int64,
        device="npu",
    )
    greedy_bs, greedy_width = greedy_candidates.shape

    def run_greedy():
        predicts = torch.full(
            (greedy_bs * greedy_width,), -7, dtype=torch.int32, device="npu"
        )
        accept_index = torch.full(
            (greedy_bs, greedy_width), -7, dtype=torch.int32, device="npu"
        )
        accept_token_num = torch.full(
            (greedy_bs,), -7, dtype=torch.int32, device="npu"
        )
        sampling.verify_chain_greedy(
            predicts,
            accept_index,
            accept_token_num,
            greedy_candidates,
            greedy_target,
        )
        return predicts.cpu(), accept_index.cpu(), accept_token_num.cpu()

    set_native(True)
    native_greedy = run_greedy()
    set_native(False)
    fallback_greedy = run_greedy()
    for native_tensor, fallback_tensor in zip(native_greedy, fallback_greedy):
        torch.testing.assert_close(native_tensor, fallback_tensor, atol=0, rtol=0)

    target_bs, target_width, target_vocab = 2, 2, 5
    target_candidates = torch.tensor(
        [[4, 1], [2, 3]], dtype=torch.int32, device="npu"
    )
    target_probs = torch.zeros(target_bs, target_width, target_vocab, device="npu")
    target_probs[0, 0] = torch.tensor([0.2, 0.8, 0.0, 0.0, 0.0], device="npu")
    target_probs[0, 1] = torch.tensor([0.0, 0.0, 0.0, 0.0, 1.0], device="npu")
    target_probs[1, 0] = torch.tensor([0.1, 0.1, 0.2, 0.4, 0.2], device="npu")
    target_probs[1, 1] = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0], device="npu")
    uniform_samples = torch.tensor([[0.5], [0.5]], device="npu")
    final_coins = torch.tensor([0.5, 0.5], device="npu")

    def run_target_only(workspace):
        predicts = torch.full(
            (target_bs * target_width,), -1, dtype=torch.int32, device="npu"
        )
        accept_index = torch.full(
            (target_bs, target_width), -1, dtype=torch.int32, device="npu"
        )
        accept_token_num = torch.full(
            (target_bs,), -1, dtype=torch.int32, device="npu"
        )
        sampling.chain_speculative_sampling_target_only(
            predicts,
            accept_index,
            accept_token_num,
            target_candidates,
            uniform_samples,
            final_coins,
            target_probs,
            workspace,
        )
        return predicts.cpu(), accept_index.cpu(), accept_token_num.cpu()

    set_native(True)
    native_target_workspace = sampling.SamplingWorkspace.create(
        target_bs, target_vocab, "npu"
    )
    native_target = run_target_only(native_target_workspace)
    set_native(False)
    fallback_target_workspace = sampling.SamplingWorkspace.create(
        target_bs, target_vocab, "npu"
    )
    fallback_target = run_target_only(fallback_target_workspace)
    for native_tensor, fallback_tensor in zip(native_target, fallback_target):
        torch.testing.assert_close(native_tensor, fallback_tensor, atol=0, rtol=0)


def test_ascend_full_coin_refill_semantics():
    from tokenspeed.runtime.sampling.backends.ascend_full import (
        AscendFullSamplingBackend,
    )
    from tokenspeed.runtime.sampling.backends.base import SamplingBackendConfig
    from tokenspeed.runtime.sampling.utils import coin_eps

    backend = AscendFullSamplingBackend(
        SamplingBackendConfig(
            synthetic_acceptance_length=None,
            enable_speculative_sampling=False,
            sampling_stream="batch",
            logprob_order="torch",
            max_bs=3,
            max_draft_tokens_per_req=3,
            max_req_pool_size=3,
            vocab_size=8,
            device="npu",
            enable_tp_sync=False,
        )
    )
    lo = coin_eps(torch.float32)
    capture_seed = 1234
    slot_seeds = {1: 11, 3: 33}

    # Capture path fills the leading rows/columns from the capture generator.
    backend._coins_buf.zero_()
    backend._final_coins_buf.zero_()
    backend._capture_gen.manual_seed(capture_seed)
    backend.prepare_capture(bs=2, num_tokens_per_req=2)
    capture_coins = backend._coins_buf[:2, :2].cpu().clone()
    capture_final = backend._final_coins_buf[:2].cpu().clone()

    capture_ref_gen = torch.Generator(device="cpu")
    capture_ref_gen.manual_seed(capture_seed)
    expected_capture_coins = torch.empty((2, 2), dtype=torch.float32)
    expected_capture_final = torch.empty((2,), dtype=torch.float32)
    expected_capture_coins.uniform_(lo, 1.0, generator=capture_ref_gen)
    expected_capture_final.uniform_(lo, 1.0, generator=capture_ref_gen)
    torch.testing.assert_close(capture_coins, expected_capture_coins, atol=0, rtol=0)
    torch.testing.assert_close(capture_final, expected_capture_final, atol=0, rtol=0)
    assert ((capture_coins >= lo) & (capture_coins <= 1.0)).all()
    assert ((capture_final >= lo) & (capture_final <= 1.0)).all()
    assert torch.count_nonzero(backend._coins_buf[:2, 2].cpu()) == 0
    assert torch.count_nonzero(backend._coins_buf[2:].cpu()) == 0
    assert torch.count_nonzero(backend._final_coins_buf[2:].cpu()) == 0

    # Replaying the same generator state reproduces the same buffers.
    backend._coins_buf.zero_()
    backend._final_coins_buf.zero_()
    backend._capture_gen.manual_seed(capture_seed)
    backend._prepare_step_hook(2, 2, None)
    torch.testing.assert_close(
        backend._coins_buf[:2, :2].cpu(), capture_coins, atol=0, rtol=0
    )
    torch.testing.assert_close(
        backend._final_coins_buf[:2].cpu(), capture_final, atol=0, rtol=0
    )

    # Per-slot path draws each row from that slot's own deterministic generator.
    slot_order = [1, 3]
    for slot in slot_order:
        generator = torch.Generator(device="cpu")
        generator.manual_seed(slot_seeds[slot])
        backend._cpu_generator_per_slot[slot] = generator
    backend._coins_buf.zero_()
    backend._final_coins_buf.zero_()
    backend._prepare_step_hook(2, 2, slot_order)
    slot_coins = backend._coins_buf[:2, :2].cpu().clone()
    slot_final = backend._final_coins_buf[:2].cpu().clone()

    expected_slot_coins = torch.empty((2, 2), dtype=torch.float32)
    expected_slot_final = torch.empty((2,), dtype=torch.float32)
    for row, slot in enumerate(slot_order):
        generator = torch.Generator(device="cpu")
        generator.manual_seed(slot_seeds[slot])
        expected_slot_coins[row].uniform_(lo, 1.0, generator=generator)
        expected_slot_final[row].uniform_(lo, 1.0, generator=generator)
    torch.testing.assert_close(slot_coins, expected_slot_coins, atol=0, rtol=0)
    torch.testing.assert_close(slot_final, expected_slot_final, atol=0, rtol=0)
    assert slot_coins.shape == capture_coins.shape
    assert ((slot_coins >= lo) & (slot_coins <= 1.0)).all()
    assert ((slot_final >= lo) & (slot_final <= 1.0)).all()
    assert torch.count_nonzero(backend._coins_buf[:2, 2].cpu()) == 0
    assert torch.count_nonzero(backend._coins_buf[2:].cpu()) == 0
    assert torch.count_nonzero(backend._final_coins_buf[2:].cpu()) == 0

    # A slot without an initialized generator must fail before touching buffers.
    backend._cpu_generator_per_slot[2] = None
    backend._coins_buf.zero_()
    backend._final_coins_buf.zero_()
    with pytest.raises(RuntimeError, match="sampling slot 2"):
        backend._prepare_step_hook(1, 1, [2])
    assert torch.count_nonzero(backend._coins_buf.cpu()) == 0
    assert torch.count_nonzero(backend._final_coins_buf.cpu()) == 0


def _run_import_probe(script: str, *, pythonpath_prepend=None):
    env = os.environ.copy()
    if pythonpath_prepend is not None:
        existing = env.get("PYTHONPATH")
        env["PYTHONPATH"] = (
            str(pythonpath_prepend)
            if not existing
            else os.pathsep.join([str(pythonpath_prepend), existing])
        )
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(script)],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
    )


def test_missing_flash_ops_uses_portable_fallback():
    script = """
        import importlib.abc
        import sys

        import torch

        class _BlockFlashOps(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname == "flash_ops":
                    raise ModuleNotFoundError(
                        "No module named 'flash_ops'", name="flash_ops"
                    )
                return None

        sys.meta_path.insert(0, _BlockFlashOps())
        import tokenspeed_kernel_npu.ops.sampling as sampling
        assert sampling._FLASH_OPS_AVAILABLE is False
        out = sampling.fused_topk_topp_renorm(
            torch.tensor([[1.0, 0.0]], dtype=torch.float32),
            torch.tensor([2], dtype=torch.int32),
            torch.tensor([1.0], dtype=torch.float32),
        )
        assert out.shape == (1, 2)
        assert torch.isfinite(out).all()
        print("PORTABLE_FALLBACK")
    """
    result = _run_import_probe(script)
    assert result.returncode == 0, (result.stdout, result.stderr)
    assert "PORTABLE_FALLBACK" in result.stdout


@pytest.mark.parametrize(
    ("flash_ops_source", "expected_type", "expected_name", "message_part"),
    [
        (
            "raise ImportError('flash_ops native import failed')\n",
            "ImportError",
            "",
            "flash_ops native import failed",
        ),
        (
            "raise OSError('flash_ops shared library failed to load')\n",
            "OSError",
            "",
            "flash_ops shared library failed to load",
        ),
        (
            "import _missing_flash_ops_dependency_xyz\n",
            "ModuleNotFoundError",
            "_missing_flash_ops_dependency_xyz",
            "_missing_flash_ops_dependency_xyz",
        ),
    ],
)
def test_flash_ops_import_errors_propagate(
    tmp_path, flash_ops_source, expected_type, expected_name, message_part
):
    (tmp_path / "flash_ops.py").write_text(flash_ops_source)
    script = """
        import sys

        try:
            import tokenspeed_kernel_npu.ops.sampling as sampling
        except Exception as exc:
            print(f"EXC_TYPE:{type(exc).__name__}")
            print(f"EXC_NAME:{getattr(exc, 'name', '') or ''}")
            print(f"EXC_MSG:{exc}")
            sys.exit(0)
        print("NO_RAISE")
        print(sampling._FLASH_OPS_AVAILABLE)
        sys.exit(3)
    """
    result = _run_import_probe(script, pythonpath_prepend=tmp_path)
    assert result.returncode == 0, (result.stdout, result.stderr)
    assert "NO_RAISE" not in result.stdout
    fields = {}
    for line in result.stdout.splitlines():
        if line.startswith("EXC_") and ":" in line:
            key, value = line.split(":", 1)
            fields[key] = value
    assert fields.get("EXC_TYPE") == expected_type
    assert fields.get("EXC_NAME") == expected_name
    assert message_part in fields.get("EXC_MSG", "")
