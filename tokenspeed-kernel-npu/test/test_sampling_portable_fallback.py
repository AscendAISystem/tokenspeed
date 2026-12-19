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


def _cpu_fused_topk_topp(
    logits: torch.Tensor, top_ks: torch.Tensor, top_ps: torch.Tensor
) -> torch.Tensor:
    logits = logits.float()
    rows, vocab = logits.shape
    out = torch.zeros_like(logits)
    positions = torch.arange(vocab)
    for row in range(rows):
        k = int(top_ks[row].item())
        p = float(top_ps[row].item())
        order = torch.argsort(logits[row], descending=True, stable=True)
        sorted_logits = logits[row].gather(0, order)
        kept = torch.softmax(
            sorted_logits.masked_fill(positions >= k, float("-inf")), dim=-1
        )
        remove = kept.cumsum(dim=-1) - kept > p
        kept = kept.masked_fill(remove, 0.0)
        kept = kept / kept.sum(dim=-1).clamp_min(1.0e-20)
        out[row].scatter_(0, order, kept)
    return out


@pytest.mark.parametrize(
    ("top_ks", "top_ps"),
    [
        ([3, 4, 2], [0.7, 0.8, 1.0]),
        ([1, 8, 5], [1.0, 0.55, 0.75]),
    ],
)
def test_portable_topk_topp_matches_cpu(top_ks, top_ps):
    from tokenspeed_kernel_npu.ops.sampling import _torch_fused_topk_topp_renorm

    host_logits = torch.tensor(_LOGITS, dtype=torch.float32)
    host_ks = torch.tensor(top_ks, dtype=torch.int32)
    host_ps = torch.tensor(top_ps, dtype=torch.float32)
    actual = _torch_fused_topk_topp_renorm(
        host_logits.npu(), host_ks.npu(), host_ps.npu()
    ).cpu()
    expected = _cpu_fused_topk_topp(host_logits, host_ks, host_ps)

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


def test_portable_min_p_renorm_zeroes_below_threshold():
    from tokenspeed_kernel_npu.ops.sampling import _torch_min_p_renorm_prob

    host_probs = torch.tensor(
        [[0.5, 0.3, 0.15, 0.05], [0.1, 0.2, 0.3, 0.4]],
        dtype=torch.float32,
    )
    host_min_p = torch.tensor([0.45, 0.55], dtype=torch.float32)
    actual = _torch_min_p_renorm_prob(host_probs.npu(), host_min_p.npu()).cpu()

    threshold = host_min_p.view(-1, 1) * host_probs.max(dim=-1, keepdim=True).values
    expected = torch.where(
        host_probs >= threshold, host_probs, torch.zeros_like(host_probs)
    )
    expected = expected / expected.sum(dim=-1, keepdim=True).clamp_min(1.0e-20)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)
    assert torch.count_nonzero(actual[host_probs < threshold]).item() == 0
    torch.testing.assert_close(
        actual.sum(dim=-1), torch.ones(2), atol=1e-6, rtol=0
    )
    assert actual[0, 0] > 0
    assert actual[1, 3] > 0


def test_portable_sample_from_probs_matches_cpu():
    from tokenspeed_kernel_npu.ops.sampling import (
        SamplingWorkspace,
        _torch_sample_from_probs,
        sample_from_probs,
    )

    host_probs = torch.tensor(
        [
            [0.1, 0.2, 0.3, 0.2, 0.2],
            [0.2, 0.2, 0.2, 0.2, 0.2],
            [0.0, 0.0, 0.0, 0.0, 1.0],
            [0.2, 0.4, 1.2, 0.2, 0.0],
        ],
        dtype=torch.float32,
    )
    host_coins = torch.tensor([0.05, 0.55, 0.99, 0.75], dtype=torch.float32)
    rows, vocab = host_probs.shape
    workspace = SamplingWorkspace.create(rows, vocab, "npu")
    out = torch.empty(rows, dtype=torch.int32, device="npu")
    probs = host_probs.npu()
    coins = host_coins.npu()

    result = _torch_sample_from_probs(probs, coins, workspace, out=out)
    assert result.data_ptr() == out.data_ptr()
    cdf = torch.cumsum(host_probs, dim=-1)
    expected = (
        (cdf <= host_coins.unsqueeze(-1) * cdf[:, -1:])
        .sum(dim=-1)
        .clamp(max=vocab - 1)
        .to(torch.int32)
    )
    torch.testing.assert_close(result.cpu(), expected, atol=0, rtol=0)

    public_out = torch.empty(rows, dtype=torch.int32, device="npu")
    public_result = sample_from_probs(probs, coins, workspace, out=public_out)
    assert public_result.data_ptr() == public_out.data_ptr()
    torch.testing.assert_close(public_result.cpu(), expected, atol=0, rtol=0)


def test_portable_verify_chain_greedy_matches_manual():
    from tokenspeed_kernel_npu.ops.sampling import _torch_verify_chain_greedy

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

    _torch_verify_chain_greedy(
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


def test_portable_chain_target_only_width_one():
    from tokenspeed_kernel_npu.ops.sampling import (
        _torch_chain_speculative_sampling_target_only,
    )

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

    _torch_chain_speculative_sampling_target_only(
        predicts,
        accept_index,
        accept_token_num,
        candidates,
        uniform_samples,
        final_coins,
        target_probs,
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


def test_portable_chain_target_only_width_two():
    from tokenspeed_kernel_npu.ops.sampling import (
        _torch_chain_speculative_sampling_target_only,
    )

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

    _torch_chain_speculative_sampling_target_only(
        predicts,
        accept_index,
        accept_token_num,
        candidates,
        uniform_samples,
        final_coins,
        target_probs,
    )

    assert accept_index.shape == (bs, width)
    assert accept_token_num.shape == (bs,)
    torch.testing.assert_close(
        predicts.cpu(),
        torch.tensor([1, 4, 2, 0], dtype=torch.int32),
        atol=0,
        rtol=0,
    )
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
    assert ((predicts >= 0) & (predicts < vocab)).all()


def test_portable_topk_topp_survives_npu_graph_replay():
    from tokenspeed_kernel_npu.ops.sampling import _torch_fused_topk_topp_renorm

    host_logits = torch.tensor(_LOGITS, dtype=torch.float32)
    host_ks = torch.tensor([3, 4, 2], dtype=torch.int32)
    host_ps = torch.tensor([0.7, 0.8, 1.0], dtype=torch.float32)
    logits = host_logits.npu()
    top_ks = host_ks.npu()
    top_ps = host_ps.npu()

    # Warm up before capture so the graph contains only steady-state ops.
    _torch_fused_topk_topp_renorm(logits, top_ks, top_ps)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        captured = _torch_fused_topk_topp_renorm(logits, top_ks, top_ps)
    graph.replay()
    torch.npu.synchronize()
    torch.testing.assert_close(
        captured.cpu(),
        _cpu_fused_topk_topp(host_logits, host_ks, host_ps),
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
        _cpu_fused_topk_topp(new_logits, new_ks, new_ps),
        atol=1e-5,
        rtol=1e-5,
    )


def test_portable_chain_target_only_width_three():
    from tokenspeed_kernel_npu.ops.sampling import (
        _torch_chain_speculative_sampling_target_only,
    )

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

    _torch_chain_speculative_sampling_target_only(
        predicts,
        accept_index,
        accept_token_num,
        candidates,
        uniform_samples,
        final_coins,
        target_probs,
    )

    assert accept_index.shape == (bs, width)
    assert accept_token_num.shape == (bs,)
    assert accept_index.cpu().tolist() == [[0, 1, 2]]
    assert accept_token_num.cpu().tolist() == [2]
    assert predicts.cpu().tolist() == [1, 2, 2]
