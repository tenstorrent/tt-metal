# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Ergo MoE prefill: sigmoid top-8 router, 256 routed ReLU^2 experts with a per-expert output RMSNorm, and a
shared expert with its own output RMSNorm.

Routing is DeepSeek-V3's with one expert group: ``sigmoid(x @ W)`` scores, the correction bias added for
selection only, top-8, the selected scores normalized and scaled by ``sqrt(8)``; ``moe_grouped_topk`` does
all of it with ``n_groups=1`` and sentinel-marks the pad rows of a chunk. The per-chip real-token counts it
and the dispatch read are derived on device from the chunk metadata (``moe_padding_config``) into one persistent
tensor, so a captured trace stays right for every chunk. Dispatch, combine and the weighted reduce are the
DeepSeek expert-parallel modules GPT-OSS prefill composes (EP=32, 8 experts per chip, one dispatch group per
mesh column). All local experts run in one ``unified_routed_expert_moe`` launch, bounded by each expert's real
token count on device: its ungated ReLU^2 activation reads only the up and down weights and computes
``relu(x @ up)^2``, with no gate projection. Its weights sit DRAM ND-sharded (DeepSeek's placement), so each core reads
its N slice in one request per K-row. Each expert's output RMSNorm then runs in place on its real rows, all local
experts in one ``routed_expert_rms_norm`` launch; it has to sit between the expert and the weighted sum, so it cannot
fold into the down projection. The weighted sum and the TP reduce-scatter run as one program
(``post_combine_reduce_scatter``): the sum writes its rows in batches and the ring sends each batch as soon as it is
written, bit-identical to the two ops run one after the other. On a line fabric the two ops run instead. The output
stays reduce-scattered over TP, the residual stream's layout.

The shared expert runs beside dispatch, as in DeepSeek prefill's TtMoe: a sub-device manager splits the Tensix grid
into the dispatch row and the rest, loaded around the two. Dispatch is enqueued first, so no buffer the shared expert
frees inside that window can be handed to it while it still runs, and the clear after it waits for both sub-devices.
The load and clear go through the model's trace controller, which splits a captured trace there.

Movable experts (``expert_labels``): slot j of chip (r, c) always serves label ``(c * rows + r) * experts_per_chip +
j``, so the dispatch table, the global idx table and the kernels that bake the contiguous map stay as built. The gate
emits ``labels[e]`` instead of expert id e from the model-wide label table, one row per MoE layer, read on device, so
a captured trace follows the table's current contents. Moving an expert to another slot rewrites that slot's weights
and gamma in place (``move_expert_slot`` or ``place_experts``) and its table entry; addresses never change. The
layer keeps its per-label token counts of the last chunk (``route_counts``) for the model's ledger.

The label table has ``label_slices`` rows per layer, and token row t of a chip's tokens reads row t % label_slices, so
an expert served under several labels has its tokens dealt over them by row. ``spare_slots`` adds that many slots per
chip (W = experts + spare_slots x chips labels, E = W / chips slots per chip): the home slots keep every expert once,
expert e under home label ``e + e // homes_per_chip x spare_slots``, and a spare holds a replica of an expert of its
mesh column or nothing. Spare tensors share the home slots' spec and are allocated with them, before any capture; no
label names a spare until a replica is copied in, and a slot with no tokens is skipped, so its content is never read.
Every op downstream of the gate takes W and E, and the gate's pad sentinel is W, the dispatch table's skip column.
"""

import torch

import ttnn
from models.demos.deepseek_v3_d_p.tt.mla.rope import ChunkMetadata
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
from models.demos.deepseek_v3_d_p.tt.moe.tt_routed_expert import routed_expert_weight_memory_config
from models.demos.deepseek_v3_d_p.utils.sub_device_trace import SubDeviceTraceController
from models.demos.gpt_oss_d_p.utils.general_utils import get_cache_file_name

from .expert_placement import owners
from .mlp import ReluSquaredMLP
from .norm import load_tp_row, tp_rms_norm

DISPATCH_CAPACITY_FACTOR = 2
# Dispatch's senders and workers share one row.
DISPATCH_ROWS = 1
# Row batches the fused reduce-scatter streams.
REDUCE_ROW_BATCHES = 2
# Swept on one chip at 1,280 x 8,192 x 256.
ROUTER_GRID = ttnn.CoreCoord(8, 10)
ROUTER_IN0_BLOCK_W = 16


def label_slot(label: int, mesh_shape: tuple[int, int], experts_per_chip: int) -> tuple[ttnn.MeshCoordinate, int]:
    """The chip and local slot that serve ``label``: the inverse of ``ExpertMapping.get_global_expert_idx``."""
    rows = mesh_shape[0]
    device, local = divmod(label, experts_per_chip)
    return ttnn.MeshCoordinate(device % rows, device // rows), local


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
        trace_controller: SubDeviceTraceController,
        expert_dtype=ttnn.bfloat4_b,
        expert_labels=None,
        labels_row=0,
        label_slices=1,
        spare_slots=0,
    ):
        assert expert_labels is not None or not spare_slots, "spare slots need an expert label table"
        self.mesh_device = mesh_device
        self.config = config
        self.cache_path = cache_path
        self.expert_dtype = expert_dtype
        self.expert_labels = expert_labels
        self.labels_row = labels_row
        self.label_slices = label_slices
        self.route_counts = None
        self.mesh_config = mesh_config
        self.ccl = ccl_manager
        self.seq_len_per_chip = seq_len_per_chip
        self.trace_controller = trace_controller
        grid = mesh_device.compute_with_storage_grid_size()
        dispatch_cores = ttnn.CoreRangeSet(
            {ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, DISPATCH_ROWS - 1))}
        )
        shared_cores = ttnn.CoreRangeSet(
            {ttnn.CoreRange(ttnn.CoreCoord(0, DISPATCH_ROWS), ttnn.CoreCoord(grid.x - 1, grid.y - 1))}
        )
        self.sub_device_manager = mesh_device.create_sub_device_manager(
            [ttnn.SubDevice([dispatch_cores]), ttnn.SubDevice([shared_cores])], 0
        )
        dispatch_sub_device, shared_sub_device = ttnn.SubDeviceId(0), ttnn.SubDeviceId(1)
        rows, cols = tuple(mesh_device.shape)
        num_chips = mesh_device.get_num_devices()
        num_experts, top_k = config.num_experts, config.num_experts_per_tok
        hidden, inter = config.hidden_size, config.moe_intermediate_size
        mc = extract_mesh_config(mesh_device)
        self.homes_per_chip = num_experts // num_chips
        self.num_labels = num_experts + spare_slots * num_chips
        self.experts_per_chip, metadata_len, max_buffer, self.max_tokens = compute_constants(
            seq_len_per_chip,
            self.num_labels,
            top_k,
            num_chips,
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
            shared_norm = state_dict["feed_forward.shared_expert_output_norm.scale"].float().reshape(1, 1, 1, -1)
            up, down = state_dict["feed_forward.up_proj"], state_dict["feed_forward.down_proj"]
            gamma = state_dict["feed_forward.expert_output_norm.scale"].float()
            routed, norms = [], []
            for local in range(self.homes_per_chip):
                ids = [
                    ExpertMapping.get_global_expert_idx(
                        group=c,
                        chip=r,
                        local_expert=local,
                        experts_per_chip=self.homes_per_chip,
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
                norms.append(gamma[ids].reshape(rows, cols, 1, hidden))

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
        for local in range(self.homes_per_chip):
            up_w, down_w = routed[local] if routed else (None, None)
            for tensors, w, name in ((self.up, up_w, "up"), (self.down, down_w, "down")):
                host = ttnn.as_tensor(
                    w,
                    dtype=expert_dtype,
                    layout=ttnn.TILE_LAYOUT,
                    mesh_mapper=weights_mapper,
                    cache_file_name=get_cache_file_name(cache_path, f"expert_{local}_{name}"),
                )
                host = ttnn.squeeze(ttnn.squeeze(host, dim=0), dim=0)
                memory_config = routed_expert_weight_memory_config(mesh_device, host.shape[-1], dram_nd_sharded=True)
                tensors.append(ttnn.to_device(host, mesh_device, memory_config=memory_config))
            self.expert_norm.append(
                ttnn.as_tensor(
                    norms[local] if norms else None,
                    device=mesh_device,
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    mesh_mapper=weights_mapper,
                    cache_file_name=get_cache_file_name(cache_path, f"expert_{local}_norm"),
                )
            )
        for tensors in (self.up, self.down, self.expert_norm):
            tensors += [ttnn.allocate_tensor_on_device(tensors[0].spec, mesh_device) for _ in range(spare_slots)]
        self.shared = ReluSquaredMLP(
            mesh_device,
            shared_up,
            shared_down,
            ccl_manager,
            mesh_config,
            get_cache_file_name(cache_path, "shared"),
            sub_device_id=shared_sub_device,
            sub_device_cores=shared_cores,
        )
        self.shared_norm = load_tp_row(
            shared_norm, mesh_device, mesh_config, get_cache_file_name(cache_path, "shared_norm")
        )

        dispatch_table = ExpertMapping.create_dispatch_table(
            self.num_labels, mc.dispatch_group_size, mc.num_dispatch_groups
        )
        self.routing_setup = TtMoERoutingSetup(
            mesh_device, dispatch_table, num_links=ccl_manager.num_links, experts_per_chip=self.experts_per_chip
        )
        self.dispatch_table = TtDispatchModule.shard_expert_dispatch_table(mesh_device, dispatch_table, dispatch_axis=0)
        self.dispatch = TtDispatchModule(
            mesh_device=mesh_device,
            dispatch_group_size=mc.dispatch_group_size,
            experts_per_chip=self.experts_per_chip,
            num_routed_experts=self.num_labels,
            num_experts_per_tok=top_k,
            metadata_len=metadata_len,
            max_dispatch_buffer_token_size=max_buffer,
            seq_len_per_chip=seq_len_per_chip,
            emb_dim=hidden,
            cluster_axis=0,
            num_links=ccl_manager.num_links,
            topology=ccl_manager.topology,
            subdevice_id=dispatch_sub_device,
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
            topology=ccl_manager.topology,
            init_zeros=False,
        )
        # The fused reduce-scatter needs a ring.
        self.fused_reduce_scatter = ccl_manager.topology == ttnn.Topology.Ring
        self.reduce = (
            None
            if self.fused_reduce_scatter
            else TtReduceModule(
                mesh_device=mesh_device,
                topk_dim=3,
                cluster_axis=1,
                num_links=ccl_manager.num_links,
                topology=ccl_manager.topology,
            )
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
            mesh_device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi3,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=False,
        )
        m_per_core = -(-seq_len_per_chip // (ttnn.TILE_SIZE * ROUTER_GRID.y))
        n_per_core = -(-num_experts // (ttnn.TILE_SIZE * ROUTER_GRID.x))
        self.router_program = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
            compute_with_storage_grid_size=ROUTER_GRID,
            in0_block_w=ROUTER_IN0_BLOCK_W,
            out_subblock_h=max(h for h in range(1, 5) if m_per_core % h == 0),
            out_subblock_w=1,
            out_block_h=m_per_core,
            out_block_w=n_per_core,
            per_core_M=m_per_core,
            per_core_N=n_per_core,
            transpose_mcast=False,
            fuse_batch=True,
        )
        # Kimi K3.1 / GLM-5.3: bfp4 experts at LoFi.
        self.expert_compute = ttnn.init_device_compute_kernel_config(
            mesh_device.arch(),
            math_fidelity=ttnn.MathFidelity.LoFi,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )
        self.norm_compute = ttnn.init_device_compute_kernel_config(
            mesh_device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True
        )
        self.padding_config = padding_config_tensor(mesh_device, [[0, 0]] * mesh_config.sp, sp_axis=mesh_config.sp_axis)

    def _experts(self, dispatched, counts, offsets):
        """All local experts in one launch, then all their output RMSNorms in place in another."""
        out = ttnn.experimental.deepseek_prefill.unified_routed_expert_moe(
            dispatched,
            offsets,
            counts,
            self.global_expert_idx,
            [],
            self.up,
            self.down,
            max_dispatched_tokens_per_expert=self.max_tokens,
            compute_kernel_config=self.expert_compute,
            activation=ttnn.RoutedExpertActivation.ReluSquared,
        )
        return ttnn.experimental.deepseek_prefill.routed_expert_rms_norm(
            out,
            offsets,
            counts,
            self.global_expert_idx,
            self.expert_norm,
            epsilon=self.config.rms_norm_eps,
            compute_kernel_config=self.norm_compute,
        )

    def _reduce_scatter(self, combined, weights, indices, seq_local):
        """Weighted top-k sum reduce-scattered over TP: one fused program on a ring, two ops on a line."""
        if self.fused_reduce_scatter:
            return ttnn.experimental.deepseek_prefill.post_combine_reduce_scatter(
                combined,
                ttnn.unsqueeze(weights, dim=0),
                indices,
                self.dispatch_table,
                cluster_axis=1,
                expert_dim=3,
                num_links=self.ccl.num_links,
                topology=self.ccl.topology,
                num_row_batches=REDUCE_ROW_BATCHES,
            )
        routed = self.reduce(combined, weights=weights, indices=indices, expert_dispatch_table=self.dispatch_table)
        return ttnn.reshape(routed, (1, 1, seq_local, routed.shape[-1]))

    def route(self, x, metadata: ChunkMetadata) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        """Top-k weights and expert ids [chunk/SP, k] of ``x``; pad rows get the sentinel expert."""
        seq_local = x.shape[-2]
        # Per-chip real-token counts: pad rows route nowhere.
        ttnn.experimental.deepseek_prefill.moe_padding_config(
            self.padding_config,
            metadata.actual_start,
            metadata.actual_end,
            tokens_per_chip=self.seq_len_per_chip,
            pad_side=0,
            cluster_axis=self.mesh_config.sp_axis,
        )
        logits = ttnn.linear(
            x,
            self.router_w,
            dtype=ttnn.float32,
            program_config=self.router_program,
            compute_kernel_config=self.router_compute,
        )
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
            padding_config=self.padding_config,
            weights_layout=ttnn.ROW_MAJOR_LAYOUT,
            expert_labels=self.expert_labels,
            labels_row=self.labels_row,
            label_slices=self.label_slices,
            sentinel=self.num_labels,
        )
        logits.deallocate(True)
        return weights, indices

    def __call__(self, x, metadata: ChunkMetadata) -> ttnn.Tensor:
        """``x`` [1, 1, chunk/SP, hidden], full hidden on every chip -> routed + shared expert output, TP-sharded."""
        seq_local, hidden = x.shape[-2], x.shape[-1]
        weights, indices = self.route(x, metadata)
        offsets, counts, region_offsets, _, _ = self.routing_setup(
            ttnn_top_k_experts_indices=indices,
            num_routed_experts=self.num_labels,
            num_experts_per_tok=self.config.num_experts_per_tok,
        )
        if self.expert_labels is not None:
            self.route_counts = counts
        top_k = self.config.num_experts_per_tok
        indices = ttnn.reshape(ttnn.to_layout(indices, ttnn.ROW_MAJOR_LAYOUT), (1, seq_local, top_k))
        weights = ttnn.reshape(ttnn.to_layout(weights, ttnn.ROW_MAJOR_LAYOUT), (1, seq_local, top_k))
        x3d = ttnn.reshape(x, (1, seq_local, hidden))
        self.trace_controller.sub_device_load(self.sub_device_manager)
        dispatched, dispatch_metadata = self.dispatch(
            x3d,
            weights,
            indices,
            offsets,
            self.dispatch_table,
            padding_config=self.padding_config,
        )
        shared = self.shared(x)
        self.trace_controller.sub_device_clear()
        weights = ttnn.to_memory_config(weights, ttnn.DRAM_MEMORY_CONFIG)
        indices = ttnn.to_memory_config(indices, ttnn.DRAM_MEMORY_CONFIG)
        expert_out = self._experts(ttnn.squeeze(ttnn.squeeze(dispatched, dim=0), dim=0), counts, region_offsets)
        ttnn.deallocate(dispatched)
        combined = self.combine(
            ttnn.unsqueeze(ttnn.unsqueeze(expert_out, dim=0), dim=0),
            dispatch_metadata,
            counts,
            region_offsets,
            seq_len_per_chip=seq_local,
        )
        ttnn.deallocate(expert_out)
        routed = self._reduce_scatter(combined, weights, indices, seq_local)
        shared_normed = tp_rms_norm(
            shared,
            self.shared_norm,
            self.mesh_config,
            self.ccl,
            self.config.rms_norm_eps,
            self.norm_compute,
            gate=False,
        )
        shared.deallocate(True)
        out = ttnn.add(routed, shared_normed, dtype=ttnn.bfloat16)
        routed.deallocate(True)
        shared_normed.deallocate(True)
        return out

    def place_experts(self, labels: torch.Tensor, previous: torch.Tensor) -> None:
        """Rewrites from the weight cache each slot whose expert differs between tables ``previous`` and ``labels``."""
        rows, cols = tuple(self.mesh_device.shape)
        epc = self.experts_per_chip
        owner, previous_owner = (owners(t, self.num_labels) for t in (labels, previous))
        changed = torch.nonzero((owner != previous_owner) & (owner >= 0)).flatten()
        locals_to_write = sorted({int(label) % epc for label in changed})
        weights_mapper = ExpertMapping.get_weights_mesh_mapper(self.mesh_device)
        dtypes = {"up": self.expert_dtype, "down": self.expert_dtype, "norm": ttnn.bfloat16}
        cached = {}

        def shards(name, local):
            if (name, local) not in cached:
                host = ttnn.as_tensor(
                    None,
                    dtype=dtypes[name],
                    layout=ttnn.TILE_LAYOUT,
                    mesh_mapper=weights_mapper,
                    cache_file_name=get_cache_file_name(self.cache_path, f"expert_{local}_{name}"),
                )
                cached[(name, local)] = ttnn.get_device_tensors(host)
            return cached[(name, local)]

        for local in locals_to_write:
            for name, tensors in (("up", self.up), ("down", self.down), ("norm", self.expert_norm)):
                placed = []
                for r in range(rows):
                    for c in range(cols):
                        # Free spares take any shard.
                        expert = max(int(owner[(c * rows + r) * epc + local]), 0)
                        coord, src_local = label_slot(expert, (rows, cols), self.homes_per_chip)
                        placed.append(shards(name, src_local)[coord[0] * cols + coord[1]])
                host = ttnn.from_host_shards(placed, self.mesh_device.shape)
                if name != "norm":
                    host = ttnn.squeeze(ttnn.squeeze(host, dim=0), dim=0)
                ttnn.copy_host_to_device_tensor(host, tensors[local])
