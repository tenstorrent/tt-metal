# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""MAGI-2 preview DiT multi-head MoE layer (SandAI-org/MAGI-2-preview @ f68a0f9, `MultiHeadMoELayer` and
`CoreMultiHeadMoE` of `inference/model/magi2_preview.py`).

12 heads x 256 experts (256 -> 1280 -> 256, swiglu7), sigmoid router with expert bias, top-6, L1-normalised, x4.9,
beside a shared expert and a per-modality shared expert (1280 each). Mesh: heads over TP (3 per device), each head's
experts over SP (32 per device, plus a copy of the previous SP device's 32 for ring balancing). Per call every device
(ops of ttnn.experimental.moe_block):
  1. packs its x rows into tile pages (moe_pack_rows_split) and routes its own rows at fp32 accuracy (top-6 ids and
     weights as one tile tensor) while a third of the x heads is all-gathered over SP (moe_router_all_gather);
  2. all-gathers the routing over SP, then builds the routing index of the experts that run on it this call while the
     rest of x is all-gathered (moe_routing_index_all_gather);
  3. runs those experts on their rows (per_core_routed_expert_moe);
  4. sums each (head, row)'s expert outputs times its routing weights and reduce-scatters over SP
     (moe_routed_combine_reduce_scatter).
The layer output is one matmul over [MoE heads | shared hidden | modality-masked hidden] (K-concatenated) and the
stacked merge / shared fc2 / modality fc2 weights, summed over TP.
"""

from __future__ import annotations

import torch

import ttnn

from ....layers.module import Module, Parameter
from ....utils import tensor
from .eltwise_kernel import moe_kcat
from .layer_kernels import swiglu7
from .layers_magi2 import (
    TILE,
    MagiLinear,
    concat_chunks,
    row_chunks,
    MeshLayout,
    ModalityMasks,
    MultiModalityRMSNorm,
    all_gather,
    deinterleave_perm,
    hifi4,
    to_bf16,
)

HIDDEN = 3072
SHARED = 1280  # the shared and the per-modality shared expert's intermediate
EXPERT_BLOCK = 128  # hidden columns per gate / up weight block of the expert op (contiguous per expert)
# The experts' output rows per device: this many times the expected routes (the ring balancing keeps every device near
# the mean); past it the call is run again with every route's rows (CoreMultiHeadMoE.load_capacity).
LOAD_CAPACITY = 2.0

moe_ops = ttnn.experimental.moe_block


def _compute_config(device, fidelity) -> ttnn.DeviceComputeKernelConfig:
    return ttnn.init_device_compute_kernel_config(
        device.arch(), math_fidelity=fidelity, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True
    )


def _sp_sharded(layout: MeshLayout, t: torch.Tensor) -> ttnn.Tensor:
    """Host [sp, ...] int32 -> per SP device its row as uint32 row-major (replicated over TP)."""
    dev = layout.mesh_device
    dims = [None, None]
    dims[layout.sp_axis] = 0
    return ttnn.from_torch(t, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev,
                           memory_config=ttnn.DRAM_MEMORY_CONFIG,
                           mesh_mapper=ttnn.ShardTensor2dMesh(dev, mesh_shape=tuple(dev.shape), dims=dims))  # fmt: skip


class CoreMultiHeadMoE(Module):
    """The routed experts of one MoE layer: 12 heads x 256 experts. Weights load as the reference's (router gate,
    expert bias, W_gate / W_up / W_down); the expert op's layout (own and previous SP group per head, gate / up
    blocked) and the router's gate pieces are derived by `prepare`."""

    keep_routing = False  # debug: keep each call's routing in last_routing (tests; a copy per MoE layer)

    def __init__(self, layout: MeshLayout):
        super().__init__()
        self.layout = layout
        num_heads, num_experts, d, inter = 12, 256, 256, 1280
        self.num_heads, self.num_experts, self.d, self.inter = num_heads, num_experts, d, inter
        self.top_k, self.route_scale = 6, 4.9
        assert num_heads % layout.tp == 0 and num_experts % layout.sp == 0, (num_heads, num_experts)
        self.local_heads, self.local_experts = num_heads // layout.tp, num_experts // layout.sp
        dev, ta, sa = layout.mesh_device, layout.tp_axis, layout.sp_axis
        # gate [H, d, E] per head group; expert weights row-major [H, E * d, I] (gate, up, and down transposed),
        # experts over SP
        self.gate = Parameter(total_shape=[num_heads, d, num_experts], mesh_axes=[ta, None, None], device=dev,
                              dtype=ttnn.float32)  # fmt: skip
        self.expert_bias = Parameter(total_shape=[num_heads, 1, num_experts], mesh_axes=[ta, None, None],
                                     device=dev, dtype=ttnn.float32)  # fmt: skip
        rm = dict(mesh_axes=[ta, sa, None], device=dev, layout=ttnn.ROW_MAJOR_LAYOUT)
        self.w_gate = Parameter(total_shape=[num_heads, num_experts * d, inter], **rm)
        self.w_up = Parameter(total_shape=[num_heads, num_experts * d, inter], **rm)
        self.w_down_t = Parameter(total_shape=[num_heads, num_experts * d, inter], **rm)
        self.expert_compute = _compute_config(dev, ttnn.MathFidelity.HiFi2)
        self.expert_dtype = ttnn.bfloat16
        self._experts: tuple[ttnn.Tensor, ttnn.Tensor, ttnn.Tensor] | None = None
        self._gate_pieces: ttnn.Tensor | None = None
        self._expert_table: ttnn.Tensor | None = None
        self._fused_sems: tuple | None = None
        self.last_routing: ttnn.Tensor | None = None  # the last call's routing [1, hl, R, 3k] uint16, keep_routing
        self.skip_padding = True  # padding rows to no expert (False: routed like any row; for comparisons)
        # the most rows per device a call takes: the routing ops then build one program for every row count up to it;
        # None: one per row count
        self.capacity_rows: int | None = None
        # the experts' output sized for this many times the expected routes per device (all of a call's rows x 6
        # routes x the local heads / SP devices), not for every route on one device; a call past it is detected
        # (`needed`) and run again without it (Magi2PreviewTransformer). None: every route's.
        self.load_capacity: float | None = LOAD_CAPACITY
        self.needed: list | None = None  # set by the model: per call (counts' needed-entries slice, capacity)
        # False: no ring balancing, every expert on its own SP device only (the previous group's copies unused; for
        # comparisons: the per-call plan then never moves an expert)
        self.ring_balance = True
        self._own_table: ttnn.Tensor | None = None

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        h, e, d, i = self.num_heads, self.num_experts, self.d, self.inter
        if "gate" in state:
            state["gate"] = state["gate"].float().view(h, e, d).transpose(1, 2).contiguous()
        if "router.expert_bias" in state:
            state["expert_bias"] = state.pop("router.expert_bias").float().view(h, 1, e)
        state.pop("router.expert_bias_ema", None)
        for name, key in (("W_gate", "w_gate"), ("W_up", "w_up")):
            if name in state:  # [H*E, d, I] -> [H, E*d, I]
                state[key] = state.pop(name).reshape(h, e * d, i)
        if "W_down" in state:  # [H*E, I, d] -> [H, E*d, I] (transposed)
            state["w_down_t"] = state.pop("W_down").view(h, e, i, d).transpose(2, 3).reshape(h, e * d, i)

    def prepare(self) -> None:
        """Derives the expert op's weights, the router's gate pieces and the local -> global expert table from the
        loaded weights (once; the first forward does it otherwise). The loaded expert weights are freed after: only
        the derived ones are read (save a cache before this)."""
        if self._experts is None:
            self._experts = self._expert_weights()
            for w in (self.w_gate, self.w_up, self.w_down_t):
                w.deallocate()
        if self._gate_pieces is None:
            ta = self.layout.tp_axis
            gate = tensor.to_torch(self.gate.data, mesh_axes=[ta, None, None]).float()
            pieces = ttnn.to_torch(moe_ops.prepare_moe_router_gate(ttnn.from_torch(gate, dtype=ttnn.float32)))
            self._gate_pieces = tensor.from_torch(pieces, device=self.layout.mesh_device, dtype=ttnn.bfloat16,
                                                  mesh_axes=[ta, None, None])  # fmt: skip
        if self._expert_table is None:
            self._expert_table = _sp_sharded(self.layout, self._global_ids())

    def _table(self) -> ttnn.Tensor:
        """The expert table the ops take: with ring balancing every local expert's global id, else the previous
        group's entries invalid (no rows there)."""
        if self.ring_balance:
            return self._expert_table
        if self._own_table is None:
            ids = self._global_ids()
            prev = (torch.arange(ids.shape[1]) % (2 * self.local_experts)) >= self.local_experts
            ids[:, prev] = 0x7FFFFFFF
            self._own_table = _sp_sharded(self.layout, ids)
        return self._own_table

    def _global_ids(self) -> torch.Tensor:
        """[sp, hl * 2 E_local]: per SP device and local expert (per head: own group, then the previous device's) its
        global id h * E + e, as the router numbers the head group's experts."""
        sp, ec, e = self.layout.sp, self.local_experts, self.num_experts
        own = torch.arange(ec)
        rows = []
        for s in range(sp):
            per_head = torch.cat([s * ec + own, (s - 1) % sp * ec + own])
            rows.append(torch.cat([h * e + per_head for h in range(self.local_heads)]))
        return torch.stack(rows).to(torch.int32)

    def _prev_group(self, w: ttnn.Tensor) -> ttnn.Tensor:
        """w [hl, ec * d, I] row-major per device (this device's group) -> the previous SP device's [hl, ec * d, I]: an
        all-gather over SP, then each device's rows picked by an embedding with per-device row ids (exact copies)."""
        lay, hl, ec, d = self.layout, self.local_heads, self.local_experts, self.d
        sp, inter = lay.sp, w.shape[-1]
        g = all_gather(lay.ccl_manager, ttnn.reshape(w, [1, hl, ec * d, inter]), dim=2, mesh_axis=lay.sp_axis)
        table = ttnn.reshape(g, [hl * sp * ec * d, inter])
        r = torch.arange(ec * d)
        ids = torch.stack([torch.cat([h * sp * ec * d + (s - 1) % sp * ec * d + r for h in range(hl)])
                           for s in range(sp)]).to(torch.int32)  # fmt: skip
        idx = _sp_sharded(lay, ids)
        out = ttnn.embedding(idx, table, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.bfloat16)
        ttnn.deallocate(g)
        ttnn.deallocate(idx)
        return ttnn.reshape(out, [hl, ec * d, inter])

    def _expert_weights(self) -> tuple[ttnn.Tensor, ttnn.Tensor, ttnn.Tensor]:
        """Per head this device's experts then the previous SP device's (the expert table's order): gate / up blocked
        [g2, I / B, d, B], down [g2, I, d], TILE in `expert_dtype` (exact copies of the weights)."""
        hl, ec, d, inter = self.local_heads, self.local_experts, self.d, self.inter
        g2 = hl * 2 * ec
        out = []
        for k, w in enumerate((self.w_gate, self.w_up, self.w_down_t)):
            prev = self._prev_group(w.data)
            both = ttnn.concat([ttnn.reshape(w.data, [hl, ec * d, inter]), prev], dim=1)  # [hl, 2 ec d, I] row-major
            ttnn.deallocate(prev)
            if k < 2:
                blocked = ttnn.permute(ttnn.reshape(both, [g2, d, inter // EXPERT_BLOCK, EXPERT_BLOCK]), (0, 2, 1, 3))
                t = ttnn.to_layout(blocked, ttnn.TILE_LAYOUT)
                ttnn.deallocate(blocked)
            else:  # w_down_t holds down transposed: [g2, d, I] -> [g2, I, d]
                dt = ttnn.to_layout(ttnn.reshape(both, [g2, d, inter]), ttnn.TILE_LAYOUT)
                t = ttnn.transpose(dt, -2, -1)
                ttnn.deallocate(dt)
            ttnn.deallocate(both)
            if self.expert_dtype != ttnn.bfloat16:
                t8 = ttnn.typecast(t, self.expert_dtype)
                ttnn.deallocate(t)
                t = t8
            out.append(t)
        return tuple(out)

    def set_low_precision(self) -> None:
        """The low-precision configuration: routed experts at LoFi with bfloat8_b weights (fp32 accumulation kept)."""
        self.expert_compute = _compute_config(self.layout.mesh_device, ttnn.MathFidelity.LoFi)
        if self.expert_dtype == ttnn.bfloat8_b:
            return
        self.expert_dtype = ttnn.bfloat8_b
        if self._experts is not None:
            old, self._experts = self._experts, tuple(ttnn.typecast(t, ttnn.bfloat8_b) for t in self._experts)
            for t in old:
                ttnn.deallocate(t)

    def deallocate_weights(self) -> None:
        for t in (*(self._experts or ()), self._gate_pieces, self._expert_table, self._own_table):
            if t is not None:
                ttnn.deallocate(t)
        self._experts = self._gate_pieces = self._expert_table = self._own_table = None
        self._fused_sems = None
        super().deallocate_weights()

    def _pad_id_mask(self, masks) -> ttnn.Tensor | None:
        """uint16 [1, hl, R, 3k] (this SP device's rows): 0xFFFF in the expert ids of the padding rows
        (`masks.pad_rows`), 0 elsewhere; OR-ed into the routing so padding rows go to no expert ("no row"). Without it
        they are identical rows that all pick the same experts and load those experts' cores. Made by the first MoE
        layer that runs on `masks` and kept there (`masks.pad_ids`) for the others."""
        pad_rows = getattr(masks, "pad_rows", None)
        if pad_rows is None or not bool(pad_rows.any()):
            return None
        if getattr(masks, "pad_ids", None) is None:
            k = self.top_k
            m = torch.zeros(1, self.local_heads, pad_rows.numel(), 3 * k, dtype=torch.int32)
            m[0, :, pad_rows, :k] = 0xFFFF
            masks.pad_ids = self.layout.rows(m, dtype=ttnn.uint16)
        return masks.pad_ids

    def forward(self, x: ttnn.Tensor, masks=None) -> ttnn.Tensor:
        """x [1, 1, R, hl * d] bf16 (this device's head group of the split linear's output) -> [1, hl, R, d] bf16: per
        (head, row) the routed experts' outputs summed with their routing weights. `masks.pad_rows` (host bool, every
        SP device's R rows in device order): the padding rows, routed to no expert (their output rows are not used)."""
        lay, hl, d, k = self.layout, self.local_heads, self.d, self.top_k
        ccl, sa = lay.ccl_manager, lay.sp_axis
        self.prepare()
        x_heads = ttnn.experimental.nlp_create_qkv_heads(x, num_heads=hl, num_kv_heads=0, transpose_k_heads=False)[0]
        r = x_heads.shape[2]
        # x's all-gather split by heads: a third travel with the router scores, the rest with the routing index.
        x3 = ttnn.reshape(x_heads, [hl, r, d])
        x_a, x_b = moe_ops.moe_pack_rows_split(x_heads, hl // 3)
        hyper = {**ccl.get_ag_hyperparams(x_a.shape), "num_workers_per_link": 2}
        routing, x_a_all = moe_ops.moe_router_all_gather(
            x3, self._gate_pieces, self.expert_bias.data, k, x_a, 2, sa, ccl.get_ag_ping_pong_semaphore(sa),
            barrier_semaphore=ccl.get_barrier_semaphore(sa), num_links=ccl.num_links, topology=ccl.topology,
            route_scale=self.route_scale, **hyper,
        )  # fmt: skip
        ttnn.deallocate(x_a)
        routing = ttnn.reshape(routing, [1, hl, r, routing.shape[-1]])
        pad_ids = self._pad_id_mask(masks) if self.skip_padding else None
        if pad_ids is not None:
            unpadded = routing
            routing = ttnn.bitwise_or(unpadded, pad_ids)
            ttnn.deallocate(unpadded)
        if self.keep_routing:
            if self.last_routing is not None:
                ttnn.deallocate(self.last_routing)
            self.last_routing = ttnn.clone(routing)
        ttnn.deallocate(x_heads)
        routing_all = all_gather(ccl, routing, dim=2, mesh_axis=sa, use_hyperparams=True)
        ttnn.deallocate(routing)
        table = self._table()
        g = hl * self.num_experts
        cap = 0
        # x_row_index entries: the expected routes x load_capacity plus each region's alignment; only in a checked
        # forward (`needed` set: an overflow is detected there and the forward run again)
        if self.load_capacity and self.needed is not None:
            cap = 16 * -(-int(self.load_capacity * hl * r * k) // 16) + 16 * table.shape[-1]
        counts, offsets, x_row_index, combine_row_index, x_b_all = moe_ops.moe_routing_index_all_gather(
            routing_all, table, hl * self.num_experts, x_b, 2, sa,
            ccl.get_ag_ping_pong_semaphore(sa), barrier_semaphore=ccl.get_barrier_semaphore(sa),
            num_links=ccl.num_links, topology=ccl.topology, ring_size=lay.sp if self.ring_balance else 1,
            experts_per_device=self.local_experts,
            **ccl.get_ag_hyperparams(x_b.shape),
            row_capacity=hl * self.capacity_rows * lay.sp if self.capacity_rows else 0, entries_capacity=cap,
        )  # fmt: skip
        if cap:  # the entries the call needed, checked after the forward
            self.needed.append((ttnn.slice(counts, [0, g], [1, g + 16]), cap))
        ttnn.deallocate(x_b)
        gate, up, down = self._experts
        y = moe_ops.per_core_routed_expert_moe(
            x_a_all, offsets, counts, table, gate, up, down, (self.capacity_rows or r) * lay.sp,
            compute_kernel_config=self.expert_compute, activation=ttnn.RoutedExpertActivation.SwiGluOai,
            x_row_index=x_row_index, dispatched_buffer_tail=x_b_all,
        )  # fmt: skip
        for t in (x_a_all, counts, offsets, x_row_index, x_b_all):
            ttnn.deallocate(t)
        # the fused combine + reduce-scatter needs semaphores no other op uses
        out = moe_ops.moe_routed_combine_reduce_scatter(
            y, combine_row_index, routing_all, sa, *self._fused_semaphores(), num_links=ccl.num_links,
            topology=ccl.reduce_scatter_topology, num_batches=hl, dtype=ttnn.bfloat16,
        )  # fmt: skip
        out = ttnn.reshape(out, [1, hl, r, d])
        for t in (y, combine_row_index, routing_all):
            ttnn.deallocate(t)
        return out

    def _fused_semaphores(self):
        """moe_routed_combine_reduce_scatter's own semaphores (3 for the reduce-scatter, 1 barrier), made once and
        used by this layer's calls of that op only."""
        if self._fused_sems is None:
            dev = self.layout.mesh_device
            g = dev.compute_with_storage_grid_size()
            cores = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))})
            sems = [ttnn.create_global_semaphore(dev, cores, 0) for _ in range(4)]
            self._fused_sems = (sems[:3], sems[3])
        return self._fused_sems


class RowChunks:
    """The row chunks of the row-split residual's MoE layers (MultiHeadMoELayer.forward_chunks): `c` rows per TP
    device a chunk (C = tp * c gathered), the chunks' (first local row, rows) `chunks` (the last the remainder), per chunk
    its gathered rows' masks (modality masks with their bf16 copies, `pad_rows`, the tail row-tiles holding the whole
    input's tail rows, `tail_cfg_rows`), and `cfg_rows` = R (the matmul blockings). Made once per sequence (host
    work and small uploads); its masks hold the shared padding-id masks the MoE layers make."""

    def __init__(self, layout: MeshLayout, masks, rows: int, chunk_rows: int):
        tp, sp = layout.tp, layout.sp
        rl, c = rows // tp, chunk_rows // tp
        assert rl * tp == rows and c * tp == chunk_rows and c % TILE == 0 and rl % TILE == 0 and c < rl, (rows, c)
        self.c, self.cfg_rows = c, rows
        self.chunks = row_chunks(rl, c)
        modality = masks.modality.view(sp, rows)
        tail = masks.tail or []
        tail_rows = TILE * sum(b - a for a, b in tail)
        self.masks = []
        for start, n in self.chunks:
            idx = torch.cat([t * rl + start + torch.arange(n) for t in range(tp)])  # the chunk's rows in R
            mod = modality[:, idx].reshape(-1)
            host = [(mod == m).float().view(1, 1, -1, 1) for m in range(3)]
            cm = ModalityMasks(layout.rows(h, dtype=ttnn.float32) for h in host)
            cm.bf16 = [layout.rows(h, dtype=ttnn.bfloat16) for h in host]
            cm.modality, cm.pad_rows = mod, mod < 0
            # the whole input's tail row-tiles among the chunk's, in chunk row-tiles (merged where adjacent)
            ranges = []
            for t in range(tp):
                p0 = (t * rl + start) // TILE  # piece t: R row-tiles p0 .. p0 + n / 32
                for a, b in tail:
                    lo, hi = max(a, p0), min(b, p0 + n // TILE)
                    if lo < hi:
                        r0 = t * (n // TILE) + lo - p0
                        if ranges and ranges[-1][1] == r0:
                            ranges[-1] = (ranges[-1][0], r0 + hi - lo)
                        else:
                            ranges.append((r0, r0 + hi - lo))
            # no tail on the input: its multi-modality linears run K-concatenated on every row, the chunk's too
            cm.tail, cm.tail_cfg_rows = (ranges if masks.tail is not None else None), tail_rows
            self.masks.append(cm)

    def release(self) -> None:
        for cm in self.masks:
            for t in [*cm, *cm.bf16, cm.pad_ids]:
                if t is not None:
                    ttnn.deallocate(t)
        self.masks = []


class MultiHeadMoELayer(Module):
    """`MultiHeadMoELayer`: pre-norm (3 modalities), split linear -> multi-head MoE -> merge linear, plus a shared
    expert (1280) and a per-modality shared expert (1280), swiglu7 over both."""

    def __init__(self, layout: MeshLayout):
        super().__init__()
        self.layout = layout
        dev = layout.mesh_device
        self.pre_norm = MultiModalityRMSNorm(HIDDEN, num_modality=3, mesh_device=dev)
        self.split_linear = MagiLinear(HIDDEN, HIDDEN, layout=layout, mode="col")
        # HiFi4: the split linear's output is the exact fp32 router's input (top-6 agreement with the reference)
        self.split_linear.compute = hifi4(dev)
        self.merge_linear = MagiLinear(HIDDEN, HIDDEN, layout=layout, mode="row")
        self.moe_mlp = CoreMultiHeadMoE(layout)
        kw = dict(layout=layout, mode="col", segments=[SHARED] * 2, out_perm=deinterleave_perm(2 * SHARED))
        self.shared_expert_fc1 = MagiLinear(HIDDEN, 2 * SHARED, num_modality=1, **kw)
        self.modality_specific_shared_expert_fc1 = MagiLinear(HIDDEN, 2 * SHARED, num_modality=3, **kw)
        self.shared_expert_fc2 = MagiLinear(SHARED, HIDDEN, layout=layout, mode="row")
        self.modality_specific_shared_expert_fc2 = MagiLinear(SHARED, HIDDEN, layout=layout, mode="row", num_modality=3)
        self._sum_w: tuple[tuple, ttnn.Tensor] | None = None

    def _sum_weight(self) -> ttnn.Tensor:
        """[merge; shared fc2; modality fc2 (K-concatenated)] stacked along K: [768 + 320 + 3 * 320, 3072] per device,
        made on device from the current weights (again after the low-precision configuration retypes them); the
        modality fc2's own K-concatenated copy is dropped (DRAM)."""
        mod = self.modality_specific_shared_expert_fc2
        ws = (self.merge_linear.weight.data, self.shared_expert_fc2.weight.data, mod.weight.data)
        if self._sum_w is None or any(a is not b for a, b in zip(self._sum_w[0], ws)):
            if self._sum_w is not None:
                ttnn.deallocate(self._sum_w[1])
            kc = MagiLinear.kcat_blocks(ws[2], mod.num_modality)
            self._sum_w = (ws, ttnn.concat([ws[0], ws[1], kc], dim=0))
            ttnn.deallocate(kc)
            if getattr(mod, "_kcat", None) is not None:
                ttnn.deallocate(mod._kcat[1])
                mod._kcat = None
        return self._sum_w[1]

    def keep_forward_weights(self) -> None:
        """The resident form (see Magi2PreviewTransformer.keep_forward_weights): the stacked merge / fc2 weight made
        now and the three weights it is made from freed; the modality fc1 as MagiLinear.keep_forward_layouts."""
        self._sum_weight()
        for t in self._sum_w[0]:
            ttnn.deallocate(t)
        self.modality_specific_shared_expert_fc1.keep_forward_layouts()

    def deallocate_weights(self) -> None:
        if self._sum_w is not None:
            ttnn.deallocate(self._sum_w[1])
            self._sum_w = None
        super().deallocate_weights()

    def forward_chunks(self, xn: ttnn.Tensor, plan: RowChunks) -> ttnn.Tensor:
        """forward on the row-split residual, one fixed-size row chunk at a time: xn [1, 1, R / tp, 3072] bf16 (this TP
        device's rows, pre-normed) -> the layer's output rows [1, 1, R / tp, 3072] bf16 (summed over TP). Per chunk
        every TP device's rows start .. start + c are gathered over TP (C = tp * c rows: the MoE ops all-gather those
        over SP), run through the layer with the chunk's masks and the whole input's matmul blockings, and the
        row-parallel output comes back reduce-scattered to each device's rows. Every row's routing, experts and
        products are its own: the same as one pass over all rows, but for the ring balancing's plan (per call, from
        the call's expert loads): an expert moved to the next SP device there changes which device's bf16 partial sum
        of the combine holds that row's term. The last chunk is the remainder (the MoE ops take its rows at run time:
        one program for both chunk sizes)."""
        lay = self.layout
        outs = []
        lay.rs_rows, lay.cfg_rows = True, plan.cfg_rows
        self.moe_mlp.capacity_rows = plan.c * lay.tp  # one routing / expert program for the whole and last chunks
        try:
            for (start, n), masks in zip(plan.chunks, plan.masks):
                part = ttnn.slice(xn, [0, 0, start, 0], [1, 1, start + n, xn.shape[-1]])
                x = lay.rows_full(part)
                ttnn.deallocate(part)
                outs.append(self(x, masks))
                ttnn.deallocate(x)
        finally:
            lay.rs_rows, lay.cfg_rows = False, None
            self.moe_mlp.capacity_rows = None
        return concat_chunks(outs)

    def forward(self, x: ttnn.Tensor, masks: list[ttnn.Tensor]) -> ttnn.Tensor:
        """x [1, 1, R, 3072] bf16 (pre_norm's output, applied by PreviewLayer) -> [1, 1, R, 3072] bf16; `masks` with
        their bf16 copies (layers_magi2.modality_masks)."""
        heads = self.moe_mlp(self.split_linear(x), masks)  # [1, hl, R, 256]
        x1 = swiglu7(self.shared_expert_fc1(x))
        x2 = swiglu7(self.modality_specific_shared_expert_fc1(x, masks))
        xc = moe_kcat(heads, x1, x2, list(masks)[:3])
        out = self.layout.matmul_sum(xc, self._sum_weight(), self.merge_linear.compute)
        ttnn.deallocate(xc)
        return to_bf16(out)
