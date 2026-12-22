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

"""Ascend remediation contracts: server args, int32 RoPE and embedding shard."""

from __future__ import annotations

import pytest
import torch

_NPU_AVAILABLE = hasattr(torch, "npu") and torch.npu.is_available()


def _is_a2_npu() -> bool:
    if not _NPU_AVAILABLE:
        return False
    try:
        from tokenspeed_kernel.platform import current_platform

        return bool(current_platform().is_ascend_a2)
    except Exception:
        return False


_A2_AVAILABLE = _is_a2_npu()
requires_npu = pytest.mark.skipif(not _NPU_AVAILABLE, reason="requires Ascend NPU")
requires_a2_npu = pytest.mark.skipif(
    not _A2_AVAILABLE, reason="requires Ascend A2 NPU"
)

from tokenspeed.runtime.utils.server_args import ServerArgs

_MODEL = "Llama-3.2-1B-Instruct"


def _npu_args(**overrides) -> ServerArgs:
    kwargs = {
        "model": _MODEL,
        "device": "npu",
        "attention_backend": "mha",
        "max_num_seqs": 1,
    }
    kwargs.update(overrides)
    return ServerArgs(**kwargs)


@requires_npu
def test_npu_server_args_requires_disable_pdl():
    with pytest.raises(ValueError, match="disable-pdl"):
        _npu_args()


@requires_npu
def test_npu_server_args_accepts_disable_pdl():
    args = _npu_args(disable_pdl=True)
    assert args.device == "npu"
    assert args.disable_pdl is True


@requires_a2_npu
def test_npu_server_args_rejects_quantization_fp8():
    with pytest.raises(ValueError) as exc_info:
        _npu_args(disable_pdl=True, quantization="fp8")
    message = str(exc_info.value)
    assert "BF16" in message or "quantization" in message


@requires_a2_npu
def test_npu_server_args_rejects_fp8_kv_cache_dtype():
    with pytest.raises(ValueError, match="kv-cache-dtype"):
        _npu_args(disable_pdl=True, kv_cache_dtype="fp8_e4m3")


@requires_a2_npu
def test_npu_server_args_rejects_runai_streamer():
    with pytest.raises(ValueError, match="runai_streamer"):
        _npu_args(disable_pdl=True, load_format="runai_streamer")


@requires_a2_npu
def test_npu_server_args_rejects_negative_base_gpu_id():
    from tokenspeed.runtime.utils.ascend_server_args import (
        validate_ascend_server_args,
    )

    args = _npu_args(disable_pdl=True)
    args.base_gpu_id = -1
    with pytest.raises(ValueError, match="base-gpu-id"):
        validate_ascend_server_args(args)


@requires_a2_npu
def test_npu_server_args_rejects_kv_cache_quant_method():
    with pytest.raises(ValueError, match="kv-cache-quant-method"):
        _npu_args(disable_pdl=True, kv_cache_quant_method="fp8")


@requires_npu
def test_cuda_server_args_bypasses_npu_guards():
    args = ServerArgs(
        model=_MODEL,
        device="cuda",
        attention_backend="mha",
        max_num_seqs=1,
    )
    assert args.device == "cuda"
    assert args.disable_pdl is False

    fp8_args = ServerArgs(
        model=_MODEL,
        device="cuda",
        attention_backend="mha",
        quantization="fp8",
        max_num_seqs=1,
    )
    assert fp8_args.quantization == "fp8"


@requires_npu
def test_npu_apply_rope_accepts_int32_positions():
    from tokenspeed_kernel.ops.embedding import apply_rope

    torch.manual_seed(0)
    q = torch.randn(2, 64, dtype=torch.bfloat16, device="npu")
    k = torch.randn(2, 64, dtype=torch.bfloat16, device="npu")
    cache = torch.randn(8, 32, dtype=torch.bfloat16, device="npu")
    positions = torch.tensor([1, 6], dtype=torch.int32, device="npu")

    q_i32, k_i32 = apply_rope(positions, q.clone(), k.clone(), 64, cache)
    assert q_i32.shape == (2, 64)
    assert k_i32.shape == (2, 64)
    assert torch.isfinite(q_i32).all()
    assert torch.isfinite(k_i32).all()

    q_i64, k_i64 = apply_rope(
        positions.to(torch.int64), q.clone(), k.clone(), 64, cache
    )
    torch.testing.assert_close(q_i32, q_i64, atol=0, rtol=0)
    torch.testing.assert_close(k_i32, k_i64, atol=0, rtol=0)


@requires_npu
@pytest.mark.parametrize("ndim", [2, 3])
def test_npu_rotary_embedding_apply_rope_accepts_int32_positions(ndim):
    from tokenspeed_kernel_npu.ops.rotary_embedding import apply_rope

    torch.manual_seed(0)
    shape = (2, 64) if ndim == 2 else (2, 2, 64)
    q = torch.randn(*shape, dtype=torch.bfloat16, device="npu")
    k = torch.randn(*shape, dtype=torch.bfloat16, device="npu")
    cache = torch.randn(8, 32, dtype=torch.bfloat16, device="npu")
    positions = torch.tensor([1, 6], dtype=torch.int32, device="npu")

    q_i32, k_i32 = q.clone(), k.clone()
    apply_rope(
        positions=positions,
        q=q_i32,
        k=k_i32,
        head_size=64,
        cos_sin_cache=cache,
    )
    q_i64, k_i64 = q.clone(), k.clone()
    apply_rope(
        positions=positions.to(torch.int64),
        q=q_i64,
        k=k_i64,
        head_size=64,
        cos_sin_cache=cache,
    )
    assert q_i32.shape == shape
    assert k_i32.shape == shape
    assert torch.isfinite(q_i32).all()
    assert torch.isfinite(k_i32).all()
    torch.testing.assert_close(q_i32, q_i64, atol=0, rtol=0)
    torch.testing.assert_close(k_i32, k_i64, atol=0, rtol=0)


@requires_npu
def test_npu_vocab_parallel_embedding_uses_non_fused_path():
    from tokenspeed.runtime.layers.vocab_parallel_embedding import (
        VocabParallelEmbedding,
    )

    emb = VocabParallelEmbedding.__new__(VocabParallelEmbedding)
    torch.nn.Module.__init__(emb)
    emb.tp_size = 1
    emb.num_embeddings_padded = 8
    emb.weight = torch.nn.Parameter(
        torch.arange(32, dtype=torch.float32, device="npu").reshape(8, 4)
    )

    class _QuantMethod:
        @staticmethod
        def embedding(layer, ids):
            return torch.nn.functional.embedding(ids, layer.weight)

    emb.quant_method = _QuantMethod()
    ids = torch.tensor([0, 3, 5, 7, 99], dtype=torch.int64, device="npu")

    assert emb._fused_shard_gather(ids) is False
    out = emb._partial_lookup(ids)
    expected = torch.nn.functional.embedding(ids.clamp(0, 7), emb.weight)
    torch.testing.assert_close(out, expected, atol=0, rtol=0)
