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


def test_portable_sample_from_probs_matches_cpu(portable_sampling):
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
    workspace = portable_sampling.SamplingWorkspace.create(rows, vocab, "npu")
    out = torch.empty(rows, dtype=torch.int32, device="npu")
    probs = host_probs.npu()
    coins = host_coins.npu()

    result = portable_sampling.sample_from_probs(
        probs, coins, workspace, out=out
    )
    assert result.data_ptr() == out.data_ptr()
    cdf = torch.cumsum(host_probs, dim=-1)
    expected = (
        (cdf <= host_coins.unsqueeze(-1) * cdf[:, -1:])
        .sum(dim=-1)
        .clamp(max=vocab - 1)
        .to(torch.int32)
    )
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
