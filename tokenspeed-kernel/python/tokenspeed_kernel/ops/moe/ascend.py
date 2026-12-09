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

"""Ascend MoE kernel registrations."""

import torch
from tokenspeed_kernel.platform import CapabilityRequirement, current_platform
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import format_signatures

if current_platform().is_npu:
    import torch_npu

    from tokenspeed_kernel_npu.ops.moe import (
        ascend_bf16_precomputed_moe_apply as _moe_apply,
    )
    from tokenspeed_kernel_npu.ops.moe import (
        ascend_bf16_process_moe_weights as _process_weights,
    )
    from tokenspeed_kernel_npu.ops.moe import (
        ascend_int8_precomputed_moe_apply as _int8_moe_apply,
    )
    from tokenspeed_kernel_npu.ops.moe import (
        ascend_int8_process_moe_weights as _int8_process_weights,
    )
    from tokenspeed_kernel_npu.ops.moe import (
        ascend_softmax_bias_topk as _softmax_bias_topk,
    )

    _CAPABILITY = CapabilityRequirement(vendors=frozenset({"ascend"}))

    @register_kernel(
        "moe",
        "softmax_bias_topk",
        name="ascend_softmax_bias_topk",
        solution="torch_npu",
        capability=_CAPABILITY,
        signatures=format_signatures(
            "router_logits", "dense", {torch.float16, torch.bfloat16, torch.float32}
        ),
        priority=Priority.SPECIALIZED,
        features={"ascend", "latency"},
    )
    def softmax_bias_topk(**kwargs):
        return _softmax_bias_topk(**kwargs)

    @register_kernel(
        "moe",
        "apply",
        name="ascend_bf16_precomputed_moe_apply",
        solution="torch_npu",
        capability=_CAPABILITY,
        signatures=format_signatures("x", "dense", {torch.bfloat16}),
        traits={
            "weight_dtype": frozenset({"unquant"}),
            "activation": frozenset({"silu", "swiglu"}),
            "routing_mode": frozenset({"precomputed_topk"}),
            "supports_deferred_finalize": frozenset({False}),
            "supports_ep": frozenset({True}),
            "supports_all_to_all_ep": frozenset({False}),
            "ispp_alignment": frozenset({32}),
            "internal_activation_dtype": frozenset({"input"}),
            "supports_bias": frozenset({False}),
            # npu_swiglu splits the concatenated [gate | up] epilogue in half;
            # declaring the form keeps generalized (interleaved, alpha/beta)
            # layers from selecting this standard-only kernel.
            "swiglu_form": frozenset({"standard"}),
        },
        priority=Priority.SPECIALIZED,
        features={"ascend", "cuda_graph"},
        weight_preprocessor=_process_weights,
    )
    def moe_apply(**kwargs):
        return _moe_apply(**kwargs)

    @register_kernel(
        "moe",
        "apply",
        name="ascend_int8_precomputed_moe_apply",
        solution="torch_npu",
        capability=_CAPABILITY,
        signatures=format_signatures("x", "dense", {torch.bfloat16}),
        traits={
            "weight_dtype": frozenset({"int8"}),
            "activation": frozenset({"silu", "swiglu"}),
            "routing_mode": frozenset({"precomputed_topk"}),
            "supports_deferred_finalize": frozenset({False}),
            "supports_ep": frozenset({True}),
            "supports_all_to_all_ep": frozenset({False}),
            "ispp_alignment": frozenset({32}),
            "internal_activation_dtype": frozenset({"int8"}),
            "supports_bias": frozenset({False}),
        },
        priority=Priority.SPECIALIZED,
        features={"ascend", "npu_graph", "w8a8", "nz"},
        weight_preprocessor=_int8_process_weights,
    )
    def int8_moe_apply(**kwargs):
        return _int8_moe_apply(**kwargs)

    # ===-------------------------------------------------------------------===#
    # GPT-OSS composed MoE apply (R-12)
    #
    # No fused Ascend kernel serves GPT-OSS experts (interleaved w13, per-expert
    # bias, SwiGLU+1 with alpha/limit, MXFP4-or-BF16 weights). This branch
    # composes the chain from torch_npu primitives, as validated on 910B3:
    #   init_routing_v2 -> grouped_matmul(w13) -> +w13_bias
    #   -> clipped_swiglu(interleaved, alpha, limit, beta) -> grouped_matmul(w2)
    #   -> +w2_bias -> finalize_routing
    # Three layout rules are load-bearing and are kept in named helpers so the
    # verification suite can assert them directly:
    #   1. grouped_matmul reads 3D weights as [E, K, N]; canonical expert banks
    #      store [E, N, K], so transpose(1, 2).
    #   2. grouped_matmul takes no per-expert 1D bias with a single 3D weight;
    #      expand each expert bias along its routed token count.
    #   3. finalize_routing indexes expanded_src_to_dst_row column-major
    #      (``row + k * num_rows``), so the row-major init-routing map is
    #      reshaped [N, K] and transposed before flattening.
    # ===-------------------------------------------------------------------===#

    def _ascend_composed_gmm_weight(weight: torch.Tensor) -> torch.Tensor:
        """Return a 3D expert bank in grouped_matmul's ``[E, K, N]`` layout."""
        if weight.ndim != 3:
            raise ValueError(
                "Ascend composed MoE expects 3D expert weights [E, out, in]"
            )
        return weight.transpose(1, 2).contiguous()

    def _ascend_composed_bias_per_token(
        bias: torch.Tensor | None,
        expert_counts: torch.Tensor,
        total_rows: int,
    ) -> torch.Tensor | None:
        """Expand a per-expert bias to one row per routed token.

        ``torch.repeat_interleave`` reads the repeat counts back to the host,
        which performs a stream synchronize. That is illegal inside an ACL
        Graph capture (the capture stream cannot be synchronized), so this
        expands the bias with device-only ops instead: the expert end offsets
        are a cumulative sum of the counts, and row ``r`` belongs to the first
        expert whose end offset is greater than ``r``. ``total_rows`` is the
        static number of routed rows (``tokens * top_k``); passing it avoids a
        host read of the cumulative sum. Output matches ``repeat_interleave``
        exactly, including zero-count experts, and is capture-safe.
        """
        if bias is None:
            return None
        if bias.shape[0] != expert_counts.shape[0]:
            raise ValueError("Expert bias count must match the routing group count")
        if total_rows < 0:
            raise ValueError("Expanded bias row count must be non-negative")
        ends = torch.cumsum(expert_counts.to(torch.int64), dim=0)
        rows = torch.arange(total_rows, dtype=torch.int64, device=bias.device)
        # ``side="right"`` is ignored by the NPU searchsorted; ``right=True``
        # is honoured, and clamps padding rows to the last expert so a batch
        # whose static rows exceed the live routes stays in range.
        expert_rows = torch.searchsorted(ends, rows, right=True).clamp(
            max=bias.shape[0] - 1
        )
        return bias.index_select(0, expert_rows)

    def _ascend_composed_finalize_row_map(
        mapping: torch.Tensor, num_rows: int, top_k: int
    ) -> torch.Tensor:
        """Reorder the row-major init-routing map for finalize's column-major read."""
        if mapping.numel() != num_rows * top_k:
            raise ValueError("Init-routing map size must equal num_rows * top_k")
        return mapping.reshape(num_rows, top_k).transpose(0, 1).reshape(-1).contiguous()

    def _ascend_composed_dequant_mxfp4(
        packed: torch.Tensor, scales: torch.Tensor, *, group_size: int = 32
    ) -> torch.Tensor:
        """Decode packed OCP E2M1 experts with one UE8M0 scale per group to BF16."""
        if packed.dtype != torch.uint8 or scales.dtype != torch.uint8:
            raise TypeError("MXFP4 expert weights need uint8 codes and E8M0 scales")
        lead = packed.shape[:-1]
        rows, half_k = packed.reshape(-1, packed.shape[-1]).shape
        width = half_k * 2
        if scales.shape[:-1] != lead or scales.shape[-1] != width // group_size:
            raise ValueError("MXFP4 expert scales do not describe the packed codes")
        lut = torch.tensor(
            (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0),
            dtype=torch.float32,
            device=packed.device,
        )
        lut = torch.cat((lut, -lut))
        codes = torch.stack((packed & 0x0F, packed >> 4), dim=-1).reshape(rows, -1)
        values = lut[codes.long()].reshape(rows, -1, group_size)
        scale = torch.exp2(scales.reshape(rows, -1).float() - 127.0).unsqueeze(-1)
        return (values * scale).reshape(*lead, width).to(torch.bfloat16)

    def ascend_composed_process_moe_weights(
        *, plan: dict, w: torch.nn.Module
    ) -> None:
        """Decode GPT-OSS experts and put them in grouped-matmul layout."""
        del plan
        if getattr(w, "_ascend_composed_moe_weights_processed", False):
            return
        if getattr(w, "w13_input_layout", "concatenated") != "interleaved":
            raise ValueError(
                "Ascend composed MoE apply reads interleaved gate/up expert rows"
            )
        w13 = w.w13_weight.data
        w2 = w.w2_weight.data
        if w13.dtype == torch.uint8:
            w13 = _ascend_composed_dequant_mxfp4(w13, w.w13_weight_scale.data)
            w2 = _ascend_composed_dequant_mxfp4(w2, w.w2_weight_scale.data)
        elif w13.dtype != torch.bfloat16:
            raise TypeError(
                "Ascend composed MoE experts must be MXFP4 (uint8) or BF16"
            )
        if w2.dtype != w13.dtype:
            raise TypeError("Ascend composed MoE expert banks must share a dtype")
        w.w13_weight.data = _ascend_composed_gmm_weight(w13)
        w.w2_weight.data = _ascend_composed_gmm_weight(w2)
        w._ascend_composed_moe_weights_processed = True

    def ascend_bf16_composed_moe_apply(
        plan: dict,
        x: torch.Tensor,
        w: torch.nn.Module,
        router_logits: torch.Tensor,
        topk_weights: torch.Tensor | None = None,
        topk_ids: torch.Tensor | None = None,
        num_tokens_global: int | None = None,
        max_num_tokens_per_gpu: int | None = None,
        do_finalize: bool = True,
        enable_pdl: bool = False,
    ) -> torch.Tensor:
        """Apply GPT-OSS experts by composing torch_npu routing/GEMM/swiglu ops."""
        del router_logits, num_tokens_global, max_num_tokens_per_gpu, enable_pdl
        if not do_finalize:
            raise ValueError(
                "Ascend composed MoE does not support deferred finalization"
            )
        if topk_weights is None or topk_ids is None:
            raise ValueError("Ascend composed MoE requires precomputed top-k tensors")
        if x.ndim != 2 or topk_ids.ndim != 2 or topk_weights.shape != topk_ids.shape:
            raise ValueError("x and top-k tensors must be rank-2")
        if topk_ids.shape[0] != x.shape[0] or topk_ids.shape[1] == 0:
            raise ValueError("top-k tensors must have shape [tokens, top_k > 0]")
        if x.dtype != torch.bfloat16 or x.device.type != "npu":
            raise TypeError("Ascend composed MoE requires BF16 NPU hidden states")
        if topk_ids.device != x.device or topk_weights.device != x.device:
            raise ValueError("top-k tensors and hidden states must share a device")
        if plan.get("activation") != "swiglu":
            raise ValueError("Ascend composed MoE serves the GPT-OSS SwiGLU experts")
        if not getattr(w, "_ascend_composed_moe_weights_processed", False):
            raise RuntimeError("Ascend composed MoE weights were not processed")
        if x.shape[0] == 0:
            return torch.empty_like(x)

        local_experts = int(w.num_local_experts)
        hidden_size = int(w.hidden_size)
        # Expert banks are sharded along the intermediate dim when MoE TP > 1,
        # so the expected layout uses the local shard width, not the global
        # ``w.intermediate_size`` (equal only at TP1).
        local_intermediate = int(w.w2_weight.shape[1])
        if tuple(w.w13_weight.shape) != (
            local_experts,
            hidden_size,
            2 * local_intermediate,
        ) or tuple(w.w2_weight.shape) != (
            local_experts,
            local_intermediate,
            hidden_size,
        ):
            raise ValueError("Ascend composed MoE weights have an incompatible layout")
        if w.w13_weight.dtype != x.dtype or w.w2_weight.dtype != x.dtype:
            raise TypeError(
                "hidden states and Ascend composed MoE weights must share a dtype"
            )

        swiglu = getattr(w, "swiglu_arg", None)
        alpha = 1.702 if swiglu is None or swiglu.alpha is None else float(swiglu.alpha)
        limit = 7.0 if swiglu is None or swiglu.limit is None else float(swiglu.limit)
        beta = 1.0 if getattr(w, "swiglu_beta", None) is None else float(w.swiglu_beta)

        num_experts = int(w.num_experts)
        expert_lo = int(w.ep_rank) * local_experts
        expert_hi = expert_lo + local_experts
        ep_size = int(w.ep_size)
        if expert_hi > num_experts or ep_size <= 0:
            raise ValueError("Ascend composed MoE requires contiguous EP ownership")
        ids = topk_ids.to(torch.int32)
        num_rows, top_k = int(ids.shape[0]), int(ids.shape[1])
        routing_num_experts = num_experts
        if ep_size == 1:
            routing_num_experts += int(plan.get("num_zero_experts", 0))
        expanded, row_indices, expert_counts, _ = torch_npu.npu_moe_init_routing_v2(
            x,
            ids,
            scale=None,
            active_num=ids.numel(),
            expert_num=routing_num_experts,
            quant_mode=-1,
            active_expert_range=[expert_lo, expert_hi],
            expert_tokens_num_type=1,
            expert_tokens_num_flag=True,
            row_idx_type=0,
            drop_pad_mode=0,
        )
        hidden = torch_npu.npu_grouped_matmul(
            [expanded],
            [w.w13_weight],
            group_list=expert_counts,
            split_item=2,
            group_type=0,
            group_list_type=1,
        )[0]
        w13_bias = _ascend_composed_bias_per_token(
            getattr(w, "w13_weight_bias", None), expert_counts, int(hidden.shape[0])
        )
        if w13_bias is not None:
            hidden = hidden + w13_bias
        hidden = torch_npu.npu_clipped_swiglu(
            hidden,
            group_index=expert_counts,
            dim=-1,
            alpha=alpha,
            limit=limit,
            bias=beta,
            interleaved=True,
        )
        out = torch_npu.npu_grouped_matmul(
            [hidden],
            [w.w2_weight],
            group_list=expert_counts,
            split_item=2,
            group_type=0,
            group_list_type=1,
        )[0]
        w2_bias = _ascend_composed_bias_per_token(
            getattr(w, "w2_weight_bias", None), expert_counts, int(out.shape[0])
        )
        if w2_bias is not None:
            out = out + w2_bias
        src_to_dst = _ascend_composed_finalize_row_map(row_indices, num_rows, top_k)
        if ep_size > 1:
            # Under expert parallelism this rank computes only its contiguous
            # expert shard: a route to a remote expert comes back from
            # init_routing with ``-1``. ``npu_moe_finalize_routing`` reads -1
            # as a real row index and scatters uninitialized tail rows, so a
            # token routed only to remote experts would poison the partial.
            # Active routes are packed into the leading rows (0..active-1);
            # zero the unused tail rows and point every -1 slot at the first
            # zeroed tail row. The post-MoE all-reduce over the EP group then
            # sums each rank's true local routes only.
            total_rows = int(out.shape[0])
            active_rows = (row_indices >= 0).sum()
            keep = (torch.arange(total_rows, device=out.device) < active_rows).unsqueeze(1)
            out = torch.where(keep, out, torch.zeros_like(out))
            src_to_dst = torch.where(
                src_to_dst < 0,
                active_rows.to(src_to_dst.dtype).expand_as(src_to_dst),
                src_to_dst,
            )
        return torch_npu.npu_moe_finalize_routing(
            out, None, None, None, topk_weights, src_to_dst, ids, 0
        )

    @register_kernel(
        "moe",
        "apply",
        name="ascend_bf16_composed_moe_apply",
        solution="torch_npu",
        capability=_CAPABILITY,
        signatures=format_signatures("x", "dense", {torch.bfloat16}),
        traits={
            "weight_dtype": frozenset({"mxfp4", "unquant"}),
            "activation": frozenset({"swiglu"}),
            "swiglu_form": frozenset({"generalized"}),
            "routing_mode": frozenset({"precomputed_topk"}),
            "supports_deferred_finalize": frozenset({False}),
            "supports_ep": frozenset({True}),
            "supports_all_to_all_ep": frozenset({False}),
            "ispp_alignment": frozenset({32}),
            "internal_activation_dtype": frozenset({"input"}),
            "supports_bias": frozenset({True}),
            "topk_weights_dtype": frozenset({torch.float32}),
        },
        priority=Priority.SPECIALIZED,
        # The composed chain builds the per-expert bias expansion with device
        # ops only, so it can be captured/replayed as an ACL Graph.
        features={"ascend", "npu_graph"},
        weight_preprocessor=ascend_composed_process_moe_weights,
    )
    def composed_moe_apply(**kwargs):
        return ascend_bf16_composed_moe_apply(**kwargs)


__all__ = ["moe_apply", "softmax_bias_topk"]
