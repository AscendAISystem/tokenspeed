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

"""Ascend-specific ServerArgs validation kept out of the shared CUDA paths."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

from tokenspeed_kernel.platform import current_platform

logger = logging.getLogger(__name__)

_warned_generations: set[str] = set()

_LLAMA32_MODEL_RE = re.compile(
    r"(?<![A-Za-z0-9])llama[-_. ]?3\.2(?![0-9])", re.IGNORECASE
)
_LLAMA32_CONFIG_SHAPES = frozenset({(2048, 16), (3072, 28)})


def _is_llama32_config(config: object) -> bool:
    if not isinstance(config, dict):
        return False
    architectures = config.get("architectures")
    hidden_size = config.get("hidden_size")
    num_layers = config.get("num_hidden_layers")
    return (
        config.get("model_type") == "llama"
        and isinstance(architectures, (list, tuple))
        and "LlamaForCausalLM" in architectures
        and config.get("vocab_size") == 128256
        and config.get("tie_word_embeddings") is True
        and (hidden_size, num_layers) in _LLAMA32_CONFIG_SHAPES
    )


def _is_llama32_model(model: object) -> bool:
    """Identify Llama-3.2 checkpoints from a model name or local path."""
    if not isinstance(model, str):
        return False
    # Match the checkpoint name (the final path component) so parent directory
    # names such as /data/llama-3.2-tests/gpt-oss do not accidentally match.
    name = model.rstrip("/").rsplit("/", 1)[-1]
    if _LLAMA32_MODEL_RE.search(name) is not None:
        return True
    # Renamed local checkpoints keep their identity in config.json; require the
    # Llama-3.2 text-model signature so Llama-2/3/3.1 checkpoints are not
    # matched as Llama-3.2.
    try:
        model_dir = Path(model)
        config_path = model_dir / "config.json"
        if not model_dir.is_dir() or not config_path.is_file():
            return False
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return False
    return _is_llama32_config(config)


def _warn_unvalidated_generation(platform) -> None:
    if platform.is_ascend_a2:
        return
    generation = getattr(platform, "generation", "unknown")
    if generation in _warned_generations:
        return
    _warned_generations.add(generation)
    logger.warning(
        "Ascend generation %r is outside the validated A2 test set; "
        "A2-only server-argument validation is skipped.",
        generation,
    )


def _validate_ascend_gpu_id_config(args) -> None:
    if getattr(args, "gpu_id_step", 1) < 1:
        raise ValueError(
            "--gpu-id-step must be a positive integer, "
            f"got gpu_id_step={args.gpu_id_step}"
        )
    if getattr(args, "base_gpu_id", 0) < 0:
        raise ValueError(
            "--base-gpu-id must be a non-negative integer, "
            f"got base_gpu_id={args.base_gpu_id}"
        )


def validate_ascend_server_args(args) -> None:
    """Validate the NPU serving contract for the validated A2 path."""
    platform = current_platform()
    if not platform.is_npu:
        return
    if not platform.is_ascend_a2:
        _warn_unvalidated_generation(platform)
        return
    _validate_ascend_gpu_id_config(args)

    # The validated Llama-3.2 Ascend path serves BF16 original weights and a
    # BF16 KV cache. Other NPU models keep their existing behaviour (for
    # example GPT-OSS serves --quantization mxfp4).
    if _is_llama32_model(getattr(args, "model", None)):
        if getattr(args, "dtype", "auto") not in ("auto", "bfloat16", "bf16"):
            raise ValueError(
                "NPU runs Llama-3.2 with BF16 weights: --dtype must be bfloat16 "
                f"or auto, got {args.dtype!r}"
            )
        if args.quantization not in (None, "unquant"):
            raise ValueError(
                "NPU runs BF16 original weights (--quantization disabled): "
                f"got --quantization {args.quantization!r}"
            )
        if args.kv_cache_dtype not in ("auto", "bfloat16"):
            raise ValueError(
                "NPU uses a BF16 KV cache: --kv-cache-dtype must be auto or "
                f"bfloat16, got {args.kv_cache_dtype!r}"
            )
        if args.kv_cache_quant_method != "none":
            raise ValueError(
                "NPU uses a BF16 KV cache: --kv-cache-quant-method must be "
                f"none, got {args.kv_cache_quant_method!r}"
            )
        if args.load_format == "runai_streamer":
            raise ValueError(
                "NPU does not enable --load-format runai_streamer: use auto, "
                "safetensors, pt, or dummy"
            )


def validate_ascend_launch_devices(args) -> None:
    """Validate that local NPU rank ordinals fit the launch-visible devices."""
    platform = current_platform()
    if not platform.is_npu or not platform.is_ascend_a2:
        return
    _validate_ascend_gpu_id_config(args)
    # Device visibility depends on the launched process's environment
    # (ASCEND_RT_VISIBLE_DEVICES), so this range check runs right before
    # launch instead of during ServerArgs construction.
    visible_npus = platform.device_count
    if visible_npus > 0:
        mapping = getattr(args, "mapping", None)
        local_ranks = getattr(mapping, "nprocs_per_node", None) or 1
        last_ordinal = args.base_gpu_id + max(0, local_ranks - 1) * args.gpu_id_step
        if last_ordinal >= visible_npus:
            raise ValueError(
                "--base-gpu-id/--gpu-id-step must keep every local NPU "
                "rank within the visible logical NPU ordinals: "
                f"ASCEND_RT_VISIBLE_DEVICES exposes {visible_npus} device(s), "
                f"base_gpu_id={args.base_gpu_id}, "
                f"gpu_id_step={args.gpu_id_step}, local_ranks={local_ranks}, "
                f"last_ordinal={last_ordinal}"
            )
