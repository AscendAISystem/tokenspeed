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

"""Scope the Llama-3.2 Ascend serving contract to Llama-3.2 models."""

from __future__ import annotations

import json
import logging
from types import SimpleNamespace

import pytest
import torch

_NPU_AVAILABLE = hasattr(torch, "npu") and torch.npu.is_available()
requires_npu = pytest.mark.skipif(not _NPU_AVAILABLE, reason="requires Ascend NPU")

from tokenspeed.runtime.utils import ascend_server_args
from tokenspeed.runtime.utils.ascend_server_args import (
    _is_llama32_model,
    validate_ascend_launch_devices,
    validate_ascend_server_args,
)
from tokenspeed.runtime.utils.server_args import ServerArgs

_LLAMA32_NAME = "Llama-3.2-1B-Instruct"
_LLAMA32_PATH = "/models/Llama-3.2-1B-Instruct"
_GPT_OSS = "openai/gpt-oss-20b"


def _llama32_config(**overrides):
    config = {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "vocab_size": 128256,
        "tie_word_embeddings": True,
        "hidden_size": 2048,
        "num_hidden_layers": 16,
    }
    config.update(overrides)
    return config


def _platform(*, generation: str = "a2", device_count: int = 8):
    return SimpleNamespace(
        is_npu=True,
        is_ascend_a2=generation == "a2",
        generation=generation,
        device_count=device_count,
    )


def _set_platform(
    monkeypatch: pytest.MonkeyPatch, *, generation: str, device_count: int = 8
) -> None:
    monkeypatch.setattr(
        ascend_server_args,
        "current_platform",
        lambda: _platform(generation=generation, device_count=device_count),
    )
    monkeypatch.setattr(ascend_server_args, "_warned_generations", set())


@pytest.fixture(autouse=True)
def _a2_platform(monkeypatch):
    """Default every test to a deterministic A2 platform with 8 devices."""
    _set_platform(monkeypatch, generation="a2", device_count=8)


def _npu_args(model: str, **overrides) -> ServerArgs:
    kwargs = {
        "model": model,
        "device": "npu",
        "disable_pdl": True,
        "attention_backend": "mha",
        "max_num_seqs": 1,
    }
    kwargs.update(overrides)
    return ServerArgs(**kwargs)


@requires_npu
def test_gpt_oss_mxfp4_server_args_constructs():
    args = ServerArgs(
        model="openai/gpt-oss-20b",
        device="npu",
        disable_pdl=True,
        attention_backend="mha",
        max_num_seqs=1,
        quantization="mxfp4",
        kv_cache_dtype="auto",
        dtype="bfloat16",
    )
    assert args.device == "npu"
    assert args.quantization == "mxfp4"
    assert args.kv_cache_dtype == "auto"
    assert args.dtype == "bfloat16"
    assert validate_ascend_server_args(args) is None


@requires_npu
@pytest.mark.parametrize("model", [_LLAMA32_NAME, _LLAMA32_PATH])
@pytest.mark.parametrize("quantization", ["fp8", "mxfp4"])
def test_llama32_rejects_quantization(model, quantization):
    with pytest.raises(ValueError, match="quantization"):
        _npu_args(model, quantization=quantization)


@requires_npu
@pytest.mark.parametrize("model", [_LLAMA32_NAME, _LLAMA32_PATH])
def test_llama32_rejects_fp8_kv_cache_dtype(model):
    with pytest.raises(ValueError, match="kv-cache-dtype"):
        _npu_args(model, kv_cache_dtype="fp8_e4m3")


@requires_npu
@pytest.mark.parametrize("model", [_LLAMA32_NAME, _LLAMA32_PATH])
def test_llama32_rejects_kv_cache_quant_method(model):
    with pytest.raises(ValueError, match="kv-cache-quant-method"):
        _npu_args(model, kv_cache_quant_method="fp8")


@requires_npu
@pytest.mark.parametrize("model", [_LLAMA32_NAME, _LLAMA32_PATH])
def test_llama32_rejects_runai_streamer(model):
    with pytest.raises(ValueError, match="runai_streamer"):
        _npu_args(model, load_format="runai_streamer")


@requires_npu
@pytest.mark.parametrize("model", [_LLAMA32_NAME, _LLAMA32_PATH, "llama3.2"])
def test_llama32_accepts_bf16_configuration(model):
    args = _npu_args(
        model,
        dtype="bfloat16",
        kv_cache_dtype="auto",
        load_format="auto",
    )
    assert args.model == model
    assert args.quantization is None
    assert args.kv_cache_dtype == "auto"
    assert args.kv_cache_quant_method == "none"
    assert args.load_format == "auto"
    assert validate_ascend_server_args(args) is None


@requires_npu
@pytest.mark.parametrize("model", [_LLAMA32_NAME, _LLAMA32_PATH])
def test_llama32_rejects_non_bf16_dtype(model):
    with pytest.raises(ValueError, match="--dtype"):
        _npu_args(model, dtype="float16")


@requires_npu
def test_npu_rejects_invalid_gpu_id_step():
    args = _npu_args(_LLAMA32_NAME, dtype="bfloat16")
    args.gpu_id_step = 0
    with pytest.raises(ValueError, match="gpu-id-step"):
        validate_ascend_server_args(args)


@requires_npu
def test_npu_rejects_base_gpu_id_rank_overflow(monkeypatch):
    _set_platform(monkeypatch, generation="a2", device_count=2)
    args = SimpleNamespace(
        model=_LLAMA32_NAME,
        base_gpu_id=1,
        gpu_id_step=1,
        mapping=SimpleNamespace(nprocs_per_node=2),
        dtype="bfloat16",
        quantization=None,
        kv_cache_dtype="auto",
        kv_cache_quant_method="none",
        load_format="auto",
    )
    with pytest.raises(ValueError, match="last_ordinal"):
        validate_ascend_launch_devices(args)


@requires_npu
def test_npu_rejects_negative_base_gpu_id():
    args = _npu_args(_LLAMA32_NAME, dtype="bfloat16")
    args.base_gpu_id = -1
    with pytest.raises(ValueError, match="base-gpu-id"):
        validate_ascend_server_args(args)


@requires_npu
def test_npu_server_args_construct_ignores_visible_device_count(monkeypatch):
    _set_platform(monkeypatch, generation="a2", device_count=1)
    args = ServerArgs(
        model=_LLAMA32_NAME,
        device="npu",
        attention_backend="mha",
        disable_prefill_graph=True,
        disable_pdl=True,
        world_size=4,
        attn_tp_size=4,
        dense_tp_size=4,
        max_num_seqs=1,
        dtype="bfloat16",
        kv_cache_dtype="auto",
        load_format="auto",
    )
    assert args.mapping.world_size == 4
    assert validate_ascend_server_args(args) is None


@requires_npu
def test_npu_launch_accepts_ordinals_within_visible_devices(monkeypatch):
    _set_platform(monkeypatch, generation="a2", device_count=2)
    args = SimpleNamespace(
        model=_LLAMA32_NAME,
        base_gpu_id=0,
        gpu_id_step=1,
        mapping=SimpleNamespace(nprocs_per_node=2),
        dtype="bfloat16",
        quantization=None,
        kv_cache_dtype="auto",
        kv_cache_quant_method="none",
        load_format="auto",
    )
    assert validate_ascend_launch_devices(args) is None


@requires_npu
@pytest.mark.parametrize(
    "overrides",
    [
        {"kv_cache_dtype": "fp8_e4m3"},
        {"kv_cache_quant_method": "fp8"},
        {"load_format": "runai_streamer"},
    ],
)
def test_gpt_oss_bypasses_llama32_only_limits(overrides):
    args = _npu_args(_GPT_OSS, dtype="bfloat16", **overrides)
    assert args.model == _GPT_OSS
    for key, value in overrides.items():
        assert getattr(args, key) == value
    assert validate_ascend_server_args(args) is None


@pytest.mark.parametrize("generation", ["a3", "a5"])
@pytest.mark.parametrize(
    "overrides",
    [
        {"kv_cache_dtype": "fp8_e4m3"},
        {"quantization": "fp8"},
        {"kv_cache_quant_method": "fp8"},
        {"load_format": "runai_streamer"},
        {"dtype": "float16"},
        {"gpu_id_step": 0},
        {"base_gpu_id": -1},
        {
            "base_gpu_id": 4,
            "mapping": SimpleNamespace(nprocs_per_node=8),
        },
    ],
)
def test_non_a2_generation_skips_validation_and_warns_once(
    monkeypatch, caplog, generation, overrides
):
    _set_platform(monkeypatch, generation=generation, device_count=1)
    values = {
        "model": _LLAMA32_NAME,
        "base_gpu_id": 0,
        "gpu_id_step": 1,
        "mapping": SimpleNamespace(nprocs_per_node=4),
        "dtype": "bfloat16",
        "quantization": None,
        "kv_cache_dtype": "auto",
        "kv_cache_quant_method": "none",
        "load_format": "auto",
    }
    values.update(overrides)
    args = SimpleNamespace(**values)

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=ascend_server_args.__name__):
        assert validate_ascend_server_args(args) is None
        assert validate_ascend_server_args(args) is None

    warnings = [
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.WARNING
        and record.name == ascend_server_args.__name__
    ]
    assert len(warnings) == 1
    assert generation in warnings[0]
    assert "skipped" in warnings[0]
    assert ascend_server_args._warned_generations == {generation}


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("Llama-3.2-1B-Instruct", True),
        ("/models/Llama-3.2-1B-Instruct", True),
        ("llama3.2", True),
        ("LLAMA-3.2-1B-INSTRUCT", True),
        ("Llama-3.1-8B-Instruct", False),
        ("openai/gpt-oss-20b", False),
        ("/data/llama-3.2-tests/gpt-oss-20b", False),
        ("meta-llama/Llama-3.2-1B-Instruct", True),
        ("notllama-3.2", False),
    ],
)
def test_is_llama32_model(model, expected):
    assert _is_llama32_model(model) is expected


def test_is_llama32_model_probes_local_checkpoint_config(tmp_path):
    renamed = tmp_path / "renamed-checkpoint"
    renamed.mkdir()
    (renamed / "config.json").write_text(
        json.dumps(_llama32_config()), encoding="utf-8"
    )
    assert _is_llama32_model(str(renamed)) is True

    renamed_3b = tmp_path / "renamed-checkpoint-3b"
    renamed_3b.mkdir()
    (renamed_3b / "config.json").write_text(
        json.dumps(_llama32_config(hidden_size=3072, num_hidden_layers=28)),
        encoding="utf-8",
    )
    assert _is_llama32_model(str(renamed_3b)) is True


def test_is_llama32_model_rejects_other_llama_configs(tmp_path):
    other_llama = tmp_path / "renamed-llama31"
    other_llama.mkdir()
    (other_llama / "config.json").write_text(
        json.dumps(
            _llama32_config(
                hidden_size=4096,
                num_hidden_layers=32,
                tie_word_embeddings=False,
            )
        ),
        encoding="utf-8",
    )
    assert _is_llama32_model(str(other_llama)) is False

    untied = tmp_path / "untied-llama"
    untied.mkdir()
    (untied / "config.json").write_text(
        json.dumps(_llama32_config(tie_word_embeddings=False)), encoding="utf-8"
    )
    assert _is_llama32_model(str(untied)) is False


def test_is_llama32_model_falls_back_to_basename_on_bad_config(tmp_path):
    bad_config = tmp_path / "renamed-bad"
    bad_config.mkdir()
    (bad_config / "config.json").write_text("{not json", encoding="utf-8")
    assert _is_llama32_model(str(bad_config)) is False

    llama_named = tmp_path / "Llama-3.2-local"
    llama_named.mkdir()
    (llama_named / "config.json").write_text("{not json", encoding="utf-8")
    assert _is_llama32_model(str(llama_named)) is True

    other = tmp_path / "other-checkpoint"
    other.mkdir()
    (other / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["MistralForCausalLM"],
                "model_type": "mistral",
            }
        ),
        encoding="utf-8",
    )
    assert _is_llama32_model(str(other)) is False
