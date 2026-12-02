# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Ergo MoE prefill: sigmoid top-8 router, 256 routed ReLU^2 experts with a per-expert output RMSNorm, and a
shared expert with its own output RMSNorm.

Routing is DeepSeek-V3's with one expert group: ``sigmoid(x @ W)`` scores, the correction bias added for
selection only, top-8, the selected scores normalized and scaled by ``sqrt(8)``; ``moe_grouped_topk`` does
all of it with ``n_groups=1`` and sentinel-marks the pad rows of a chunk. Dispatch, combine and the weighted
reduce are the DeepSeek expert-parallel modules GPT-OSS prefill composes (EP=32, 8 experts per chip, one
dispatch group per mesh column). The fused routed-expert kernels only implement gated activations, so each
local expert runs as extract -> ``relu(x @ up)^2 @ down`` -> its own RMSNorm -> insert. The norm has to sit
between the expert and the weighted sum, which is why it cannot fold into the down projection.
"""


import ttnn
from models.demos.deepseek_v3_d_p.tt.mla.utils import rotated_chip_real_token_counts
from models.demos.deepseek_v3_d_p.tt.moe.init_helpers import (
    ExpertMapping,
    compute_constants,
    extract_mesh_config,
    get_ep_mesh_mapper,
)
from models.demos.deepseek_v3_d_p.tt.moe.tt_combine import TtCombineModule
from models.demos.deepseek_v3_d_p.tt.moe.tt_dispatch import TtDispatchModule
from models.demos.deepseek_v3_d_p.tt.moe.tt_moe_gate_prefill import padding_config_tensor
from models.demos.deepseek_v3_d_p.tt.moe.tt_moe_routing_setup import TtMoERoutingSetup
from models.demos.deepseek_v3_d_p.tt.moe.tt_reduce import TtReduceModule
from models.demos.gpt_oss_d_p.utils.general_utils import get_cache_file_name

from .mlp import ReluSquaredMLP

DISPATCH_CAPACITY_FACTOR = 2


class ErgoMoE:
    def __init__(
        self,
        mesh_device,
        config,
        state_dict,
        ccl_manager,
        mesh_config,
        seq_len_per_chip,
        cache_path,
        expert_dtype=ttnn.bfloat4_b,
    ):
        self.mesh_device = mesh_device
        self.config = config
        self.mesh_config = mesh_config
        self.ccl = ccl_manager
        self.seq_len_per_chip = seq_len_per_chip
        rows, cols = tuple(mesh_device.shape)
        num_experts, top_k = config.num_experts, config.num_experts_per_tok
        hidden, inter = config.hidden_size, config.moe_intermediate_size
        mc = extract_mesh_config(mesh_device)
        self.experts_per_chip, metadata_len, max_buffer, self.max_tokens = compute_constants(
            seq_len_per_chip,
            num_experts,
            top_k,
            mesh_device.get_num_devices(),
            mc.dispatch_group_size,
            DISPATCH_CAPACITY_FACTOR,
        )
        replicate = ttnn.ReplicateTensorToMesh(mesh_device)

        router_w = router_bias = shared_up = shared_down = shared_norm = None
        routed = norms = None
        if state_dict:
            router_w = state_dict["feed_forward.gate_kernel"].float()[None, None]
            router_bias = state_dict["feed_forward.router_bias"].float()[None, None, None]
            shared_up = state_dict["feed_forward.shared_up_proj"]
            shared_down = state_dict["feed_forward.shared_down_proj"]
            shared_norm = state_dict["feed_forward.shared_expert_output_norm.scale"].float().reshape(1, 1, -1, 32)
            up, down = state_dict["feed_forward.up_proj"], state_dict["feed_forward.down_proj"]
            gamma = state_dict["feed_forward.expert_output_norm.scale"].float()
            routed, norms = [], []
            for local in range(self.experts_per_chip):
                ids = [
                    ExpertMapping.get_global_expert_idx(
                        group=c,
                        chip=r,
                        local_expert=local,
                        experts_per_chip=self.experts_per_chip,
                        dispatch_group_size=rows,
                        num_dispatch_groups=cols,
                    )
                    for r in range(rows)
                    for c in range(cols)
                ]
                routed.append(
                    (
                        up[ids].reshape(rows, cols, hidden, inter),
                        down[ids].reshape(rows, cols, inter, hidden),
                    )
                )
                norms.append(gamma[ids].reshape(rows, cols, hidden // 32, 32))

        self.router_w = ttnn.as_tensor(
            router_w,
            device=mesh_device,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=replicate,
            cache_file_name=get_cache_file_name(cache_path, "router_w"),
        )
        bias_row = ttnn.as_tensor(
            router_bias,
            device=mesh_device,
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=replicate,
            cache_file_name=get_cache_file_name(cache_path, "router_bias"),
        )
        # moe_grouped_topk takes the bias at the logits' shape.
        self.router_bias = ttnn.reshape(
            ttnn.repeat(bias_row, ttnn.Shape([1, 1, seq_len_per_chip, 1])), (seq_len_per_chip, num_experts)
        )
        bias_row.deallocate(True)
        weights_mapper = ExpertMapping.get_weights_mesh_mapper(mesh_device)
        self.up, self.down, self.expert_norm = [], [], []
        for local in range(self.experts_per_chip):
            up_w, down_w = routed[local] if routed else (None, None)
            for tensors, w, name in ((self.up, up_w, "up"), (self.down, down_w, "down")):
                tensors.append(
                    ttnn.as_tensor(
                        w,
                        device=mesh_device,
                        dtype=expert_dtype,
                        layout=ttnn.TILE_LAYOUT,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG,
                        mesh_mapper=weights_mapper,
                        cache_file_name=get_cache_file_name(cache_path, f"expert_{local}_{name}"),
                    )
                )
            self.expert_norm.append(
                ttnn.as_tensor(
                    norms[local] if norms else None,
                    device=mesh_device,
                    dtype=ttnn.bfloat16,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    mesh_mapper=weights_mapper,
                    cache_file_name=get_cache_file_name(cache_path, f"expert_{local}_norm"),
                )
            )
        self.shared = ReluSquaredMLP(
            mesh_device, shared_up, shared_down, ccl_manager, mesh_config, get_cache_file_name(cache_path, "shared")
        )
        self.shared_norm = ttnn.as_tensor(
            shared_norm,
            device=mesh_device,
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=replicate,
            cache_file_name=get_cache_file_name(cache_path, "shared_norm"),
        )

        dispatch_table = ExpertMapping.create_dispatch_table(
            num_experts, mc.dispatch_group_size, mc.num_dispatch_groups
        )
        self.routing_setup = TtMoERoutingSetup(
            mesh_device, dispatch_table, num_links=ccl_manager.num_links, experts_per_chip=self.experts_per_chip
        )
        self.dispatch_table = TtDispatchModule.shard_expert_dispatch_table(mesh_device, dispatch_table, dispatch_axis=0)
        self.dispatch = TtDispatchModule(
            mesh_device=mesh_device,
            dispatch_group_size=mc.dispatch_group_size,
            experts_per_chip=self.experts_per_chip,
            num_routed_experts=num_experts,
            num_experts_per_tok=top_k,
            metadata_len=metadata_len,
            max_dispatch_buffer_token_size=max_buffer,
            seq_len_per_chip=seq_len_per_chip,
            emb_dim=hidden,
            cluster_axis=0,
            num_links=ccl_manager.num_links,
            topology=ttnn.Topology.Linear,
            subdevice_id=None,
        )
        self.combine = TtCombineModule(
            mesh_device=mesh_device,
            dispatch_group_size=mc.dispatch_group_size,
            num_dispatch_groups=mc.num_dispatch_groups,
            experts_per_chip=self.experts_per_chip,
            num_experts_per_tok=top_k,
            seq_len_per_chip=seq_len_per_chip,
            cluster_axis=0,
            num_links=ccl_manager.num_links,
            topology=ttnn.Topology.Linear,
            init_zeros=True,
        )
        self.reduce = TtReduceModule(
            mesh_device=mesh_device,
            topk_dim=3,
            cluster_axis=1,
            num_links=ccl_manager.num_links,
            topology=ttnn.Topology.Linear,
        )
        global_idx = ttnn.from_torch(
            ExpertMapping.create_global_expert_idx_table(
                experts_per_chip=self.experts_per_chip,
                dispatch_group_size=mc.dispatch_group_size,
                num_dispatch_groups=mc.num_dispatch_groups,
            ),
            mesh_mapper=get_ep_mesh_mapper(mesh_device),
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh_device,
            dtype=ttnn.uint32,
        )
        self.global_expert_idx = ttnn.squeeze(ttnn.squeeze(global_idx, 0), 0)
        self.router_compute = ttnn.init_device_compute_kernel_config(
            mesh_device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=False
        )
        self.expert_compute = ttnn.init_device_compute_kernel_config(
            mesh_device.arch(), math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True, packer_l1_acc=True
        )
        self.norm_compute = ttnn.init_device_compute_kernel_config(
            mesh_device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True
        )
        self._padding = {}

    def _padding_config(self, actual_start: int, actual_len: int) -> ttnn.Tensor:
        """Per-chip real-token counts of this chunk, so pad rows route nowhere."""
        key = (actual_start, actual_len)
        if key not in self._padding:
            sp = self.mesh_config.sp
            counts = rotated_chip_real_token_counts(actual_start, actual_len, sp, self.seq_len_per_chip)
            self._padding[key] = padding_config_tensor(
                self.mesh_device, [[c, 0] for c in counts], sp_axis=self.mesh_config.sp_axis
            )
        return self._padding[key]

    def _experts(self, dispatched, counts, offsets):
        """Each local expert in turn: extract its tokens, ReLU^2 FFN, its RMSNorm, insert back in place."""
        for local in range(self.experts_per_chip):
            tokens = ttnn.experimental.deepseek_prefill.extract(
                dispatched,
                offsets,
                counts,
                self.global_expert_idx,
                local_expert_id=local,
                max_dispatched_tokens_per_expert=self.max_tokens,
            )
            rows = tokens.shape[0]
            h = ttnn.linear(
                ttnn.reshape(tokens, (1, 1, rows, tokens.shape[1])),
                self.up[local],
                dtype=ttnn.bfloat16,
                activation="relu",
                compute_kernel_config=self.expert_compute,
            )
            tokens.deallocate(True)
            h2 = ttnn.square(h)
            h.deallocate(True)
            y = ttnn.linear(h2, self.down[local], dtype=ttnn.bfloat16, compute_kernel_config=self.expert_compute)
            h2.deallocate(True)
            y_norm = ttnn.rms_norm(
                y,
                weight=self.expert_norm[local],
                epsilon=self.config.rms_norm_eps,
                compute_kernel_config=self.norm_compute,
            )
            y.deallocate(True)
            ttnn.experimental.deepseek_prefill.insert(
                dispatched,
                ttnn.reshape(y_norm, (rows, y_norm.shape[-1])),
                offsets,
                counts,
                self.global_expert_idx,
                local_expert_id=local,
            )
            y_norm.deallocate(True)
        return dispatched

    def route(self, x, actual_start: int, actual_len: int):
        """Top-k weights and expert ids [chunk/SP, k] of ``x``; pad rows get the sentinel expert."""
        seq_local = x.shape[-2]
        logits = ttnn.linear(x, self.router_w, dtype=ttnn.float32, compute_kernel_config=self.router_compute)
        weights, indices = ttnn.experimental.deepseek_prefill.moe_grouped_topk(
            ttnn.reshape(logits, (seq_local, logits.shape[-1])),
            self.router_bias,
            n_groups=1,
            summed_experts_per_group=1,
            topk_groups=1,
            n_activated_experts=self.config.num_experts_per_tok,
            route_scale=self.config.moe_routed_scaling_factor,
            stable_sort=True,
            epsilon=1e-20,
            score_func="sigmoid",
            padding_config=self._padding_config(actual_start, actual_len),
            weights_layout=ttnn.ROW_MAJOR_LAYOUT,
        )
        logits.deallocate(True)
        return weights, indices

    def __call__(self, x, actual_start: int, actual_len: int):
        """``x`` [1, 1, chunk/SP, hidden], full hidden on every chip -> routed + shared expert output."""
        seq_local, hidden = x.shape[-2], x.shape[-1]
        weights, indices = self.route(x, actual_start, actual_len)
        offsets, counts, region_offsets, _, _ = self.routing_setup(
            ttnn_top_k_experts_indices=indices,
            num_routed_experts=self.config.num_experts,
            num_experts_per_tok=self.config.num_experts_per_tok,
        )
        top_k = self.config.num_experts_per_tok
        indices = ttnn.reshape(ttnn.to_layout(indices, ttnn.ROW_MAJOR_LAYOUT), (1, seq_local, top_k))
        weights = ttnn.reshape(ttnn.to_layout(weights, ttnn.ROW_MAJOR_LAYOUT), (1, seq_local, top_k))
        x3d = ttnn.reshape(x, (1, seq_local, hidden))
        dispatched, metadata = self.dispatch(
            x3d,
            weights,
            indices,
            offsets,
            self.dispatch_table,
            padding_config=self._padding_config(actual_start, actual_len),
        )
        weights = ttnn.to_memory_config(weights, ttnn.DRAM_MEMORY_CONFIG)
        indices = ttnn.to_memory_config(indices, ttnn.DRAM_MEMORY_CONFIG)
        dispatched_tiled = ttnn.to_layout(
            ttnn.squeeze(ttnn.squeeze(dispatched, dim=0), dim=0), ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16
        )
        ttnn.deallocate(dispatched)
        expert_out = self._experts(dispatched_tiled, counts, region_offsets)
        combined = self.combine(
            ttnn.unsqueeze(ttnn.unsqueeze(expert_out, dim=0), dim=0),
            metadata,
            counts,
            region_offsets,
            seq_len_per_chip=seq_local,
        )
        ttnn.deallocate(expert_out)
        routed = self.reduce(combined, weights=weights, indices=indices, expert_dispatch_table=self.dispatch_table)
        routed = ttnn.reshape(routed, (1, 1, seq_local, routed.shape[-1]))
        routed_full = self.mesh_config.allgather(routed, self.ccl, axis=self.mesh_config.tp_axis, dim=3)
        routed.deallocate(True)

        shared = self.shared(x)
        shared_normed = ttnn.rms_norm(
            shared, weight=self.shared_norm, epsilon=self.config.rms_norm_eps, compute_kernel_config=self.norm_compute
        )
        shared.deallocate(True)
        out = ttnn.add(routed_full, shared_normed, dtype=ttnn.bfloat16)
        routed_full.deallocate(True)
        shared_normed.deallocate(True)
        return out
