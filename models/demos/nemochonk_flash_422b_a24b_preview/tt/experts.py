# SPDX-FileCopyrightText: (c) 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Routed experts of the latent MoE (dsa_moe / linear_moe experts) on the [SP, TP] = [8, 4] mesh.

2D expert parallelism on the latent (deepseek_v3_d_p/tt/moe): 4 dispatch groups, one per TP column, of 8 chips
(dispatch along axis 0). Group c owns experts [128 c, 128 c + 128); chip (r, c) holds experts 128 c + 16 r + l,
l < 16. Each column routes its SP row's tokens only to its own group's experts (the dispatch table masks the others),
so the 4 groups' partial sums add up to the full output.

    counts  = masked_bincount(ids)                    the chip's picks per expert of its group, [512] uint32
    offsets = offset_cumsum(counts, axis 0)           write offsets, per-expert totals and region starts
    buf     = dispatch(z, ids)                        z rows to their expert's chip (axis 0), flat buffer
    per local expert l (extract / insert, in place):
        h   = x w1^T                                  w1 [I, L] bfp8 as stored ([out, in]: exact MXFP4), transpose_b;
                                                      HiFi4 + fp32 acc, fp32 out
        a   = relu(clamp tanh(h / clamp))^2           clamp in fp32, accurate tanh, cast to bf16, relu, square
        y   = a w2^T                                  w2 [L, I] bfp8, transpose_b; bf16 out
    comb    = combine(buf)                            y rows back to their token's top-k slot (axis 0)
    part    = post_combine_reduce(comb, weights)      sum_k weight_k y_k over the group's slots, bf16
    out     = all_reduce(part, axis 1)                fp32: sums the 4 groups -> [blk, L] on every chip

In: latent_down's full row z [1, 1, blk, L] bf16 and the router's (ids [1, 1, blk, k] uint32, weights [1, 1, blk, k]
fp32), all identical on the TP chips of an SP row. Out: the full latent row [1, 1, blk, L] fp32, identical on the TP
chips of a row (latent_up's RMSNorm needs the whole row).
"""

from __future__ import annotations

import torch

import ttnn

from .gdp import compute_config
from .layout import sp_order
from .settings import settings


def _expert_weight(ck, prefix: str, e: int, w: str) -> torch.Tensor:
    from models.demos.nemochonk_flash_422b_a24b_preview.reference.weights import dequantize_mxfp4

    return dequantize_mxfp4(ck[f"{prefix}experts.{e}.{w}.weight"], ck[f"{prefix}experts.{e}.{w}.weight_scale"])


class TtRoutedExperts:
    def __init__(self, mesh, ck, prefix: str, sp_axis: int = 0, tp_axis: int = 1):
        assert (sp_axis, tp_axis) == (0, 1), "mesh [SP, TP]: dispatch along axis 0, one group per column"
        c = ck.config
        self.mesh, self.sp_axis, self.tp_axis = mesh, sp_axis, tp_axis
        self.dg, self.groups = tuple(mesh.shape)
        self.E, self.k = int(c["n_routed_experts"]), int(c["num_experts_per_tok"])
        self.L, self.I = int(c["moe_latent_size"]), int(c["moe_intermediate_size"])
        self.clamp = float(c["activation_tanh_clamp_scale"])
        assert self.E % (self.dg * self.groups) == 0
        self.epc = self.E // (self.dg * self.groups)  # experts per chip (16)
        self.blk = None  # SP row's tokens; set on the first call (the dispatch / combine shapes)

        # dispatch table [groups, E + 1]: expert -> chip within its group, -1 outside the group (and the sentinel)
        per_group = self.E // self.groups
        table = torch.full((self.groups, self.E + 1), -1, dtype=torch.int32)
        for g in range(self.groups):
            e = torch.arange(g * per_group, (g + 1) * per_group)
            table[g, e] = ((e - g * per_group) // self.epc).to(torch.int32)
        self.table = ttnn.from_torch(
            table,
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=tuple(mesh.shape), dims=(None, 0)),
        )  # per chip [1, E + 1]: its column's row
        # local expert -> global id on chip (r, c): [dg, groups, epc] -> per chip [1, 1, epc] -> [1, epc]
        gid = torch.zeros(self.dg, self.groups, self.epc, dtype=torch.int32)
        for r in range(self.dg):
            for g in range(self.groups):
                gid[r, g] = self._global(r, g, torch.arange(self.epc)).to(torch.int32)
        gidx = ttnn.from_torch(
            gid,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=tuple(mesh.shape), dims=(0, 1)),
        )
        self.gidx = ttnn.reshape(gidx, (1, self.epc))

        # weights: per local expert l one [dg, groups, out, in] tensor sharded (0, 1) -> per chip [1, 1, out, in],
        # bfp8 in the checkpoint's [out, in] orientation (a bfp8 block runs along in: inside one MXFP4 scale block,
        # so the dequantized values are exact); the matmuls read them with transpose_b
        def shard(stack):
            return ttnn.from_torch(
                stack,
                dtype=ttnn.bfloat8_b,
                layout=ttnn.TILE_LAYOUT,
                device=mesh,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=tuple(mesh.shape), dims=(0, 1)),
            )

        self.w1, self.w2 = [], []
        for l in range(self.epc):
            for name, dst, shape in (("w1", self.w1, (self.I, self.L)), ("w2", self.w2, (self.L, self.I))):
                stack = torch.empty(self.dg, self.groups, *shape, dtype=torch.bfloat16)
                for r in range(self.dg):
                    for g in range(self.groups):
                        stack[r, g] = _expert_weight(ck, prefix, int(self._global(r, g, l)), name)
                dst.append(shard(stack))
                del stack
        self.mm_cfg = compute_config(mesh, settings.get("EXPERTS_FIDELITY"), settings.get("EXPERTS_FP32_ACC"))

    def _global(self, r: int, g: int, l):
        return (g * self.dg + r) * self.epc + l

    def __call__(self, z: ttnn.Tensor, ids: ttnn.Tensor, wt: ttnn.Tensor) -> ttnn.Tensor:
        dram = ttnn.DRAM_MEMORY_CONFIG
        blk = z.shape[-2]
        assert blk % 64 == 0, f"{blk} rows per SP row: masked_bincount needs a multiple of 64"
        k, L = self.k, self.L

        # routing metadata: uint16 ids (TILE for the bincount, ROW_MAJOR for dispatch / reduce), bf16 weights
        ids16 = ttnn.typecast(ids, ttnn.uint16, memory_config=dram)
        hist = ttnn.experimental.deepseek_prefill.masked_bincount(ttnn.reshape(ids16, (blk, k)), self.table, self.E, k)
        offsets, counts, regions, all_offsets = ttnn.experimental.deepseek_prefill.offset_cumsum(
            hist, cluster_axis=self.sp_axis, num_links=1, experts_per_chip=self.epc, memory_config=dram
        )
        ttnn.deallocate(hist)
        ttnn.deallocate(all_offsets)
        ids_rm = ttnn.to_layout(ids16, ttnn.ROW_MAJOR_LAYOUT, memory_config=dram)
        ttnn.deallocate(ids16)
        wt16 = ttnn.typecast(wt, ttnn.bfloat16, memory_config=dram)
        wt_rm = ttnn.to_layout(wt16, ttnn.ROW_MAJOR_LAYOUT, memory_config=dram)
        ttnn.deallocate(wt16)

        # dispatch: worst case every pick of the group's blk x dg tokens lands on this chip, plus a tile of
        # alignment per local expert region
        per_expert = settings.get("EXPERTS_MAX_TOKENS") or self.dg * blk
        cap = self.dg * blk * min(k, self.epc) + 32 * (self.epc - 1)
        buf, meta = ttnn.experimental.deepseek_prefill.dispatch(
            input_tensor=ttnn.reshape(z, (1, blk, L)),
            indices_tensor=ttnn.reshape(ids_rm, (1, blk, k)),
            expert_offsets_tensor=offsets,
            expert_dispatch_table_tensor=self.table,
            dispatch_group_size=self.dg,
            experts_per_chip=self.epc,
            num_routed_experts=self.E,
            num_experts_per_tok=k,
            metadata_len=3,
            max_dispatch_buffer_token_size=cap,
            cluster_axis=self.sp_axis,
            num_links=1,
            topology=ttnn.Topology.Linear,
        )
        ttnn.deallocate(offsets)
        x = ttnn.to_layout(buf, ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, memory_config=dram)
        ttnn.deallocate(buf)
        x = ttnn.reshape(x, (x.shape[-2], L))

        # local experts: extract the region, the clamped-ReLU^2 FFN, insert the result in place
        for l in range(self.epc):
            t = ttnn.experimental.deepseek_prefill.extract(
                x, regions, counts, self.gidx, local_expert_id=l, max_dispatched_tokens_per_expert=per_expert
            )
            t4 = ttnn.reshape(t, (1, 1, per_expert, L))
            h = ttnn.linear(
                t4,
                self.w1[l],
                transpose_b=True,
                dtype=ttnn.float32,
                memory_config=dram,
                compute_kernel_config=self.mm_cfg,
            )
            ttnn.deallocate(t)
            if self.clamp > 0:
                s = ttnn.multiply(h, 1.0 / self.clamp, memory_config=dram)
                ttnn.deallocate(h)
                th = ttnn.tanh(s, fast_and_approximate_mode=False, memory_config=dram)
                ttnn.deallocate(s)
                h = ttnn.multiply(th, self.clamp, memory_config=dram)
                ttnn.deallocate(th)
            c = ttnn.typecast(h, ttnn.bfloat16, memory_config=dram)
            ttnn.deallocate(h)
            r = ttnn.relu(c, memory_config=dram)
            ttnn.deallocate(c)
            a = ttnn.square(r, memory_config=dram)
            ttnn.deallocate(r)
            y = ttnn.linear(
                a,
                self.w2[l],
                transpose_b=True,
                dtype=ttnn.bfloat16,
                memory_config=dram,
                compute_kernel_config=self.mm_cfg,
            )
            ttnn.deallocate(a)
            x = ttnn.experimental.deepseek_prefill.insert(
                x, ttnn.reshape(y, (per_expert, L)), regions, counts, self.gidx, local_expert_id=l
            )
            ttnn.deallocate(y)

        # combine: y rows back to their token's top-k slot; the slots of other groups' experts stay 0
        comb = ttnn.experimental.deepseek_prefill.combine(
            ttnn.reshape(x, (1, 1, x.shape[-2], L)),
            meta,
            counts,
            regions,
            dispatch_group_size=self.dg,
            experts_per_chip=self.epc,
            num_experts_per_tok=k,
            seq_len_per_chip=blk,
            cluster_axis=self.sp_axis,
            num_links=1,
            topology=ttnn.Topology.Linear,
            memory_config=dram,
            init_zeros=True,
        )
        for t in (x, meta, counts, regions):
            ttnn.deallocate(t)
        part = ttnn.experimental.deepseek_prefill.post_combine_reduce(
            comb,
            ttnn.reshape(wt_rm, (1, 1, blk, k)),
            ttnn.reshape(ids_rm, (1, 1, blk, k)),
            self.table,
            expert_dim=3,
            output_memory_config=dram,
        )
        for t in (comb, wt_rm, ids_rm):
            ttnn.deallocate(t)
        part32 = ttnn.typecast(part, ttnn.float32, memory_config=dram)
        ttnn.deallocate(part)
        out = ttnn.all_reduce(part32, cluster_axis=self.tp_axis, memory_config=dram)
        ttnn.deallocate(part32)
        return ttnn.reshape(out, (1, 1, blk, L))


def routing_to_device(mesh, r: torch.Tensor, start: int, k: int) -> tuple[ttnn.Tensor, ttnn.Tensor]:
    """The reference's dense routing weights [T, E] -> the router's per-chip layout: ids [1, 1, blk, k] uint32 and
    weights [1, 1, blk, k] fp32, TILE, the SP row's positions, replicated over TP. A row with fewer than k picks is
    padded with weight 0 on unused experts."""
    sp, _ = tuple(mesh.shape)
    r = r.float()
    T, E = r.shape
    nz = r != 0
    assert int(nz.sum(-1).max()) <= k, f"a row picks more than {k} experts"
    key = nz.float() * 2 + torch.arange(E, 0, -1).float() / (2 * E)  # picked first, then the lowest unused ids
    ids = key.topk(k, dim=-1).indices
    wt = r.gather(1, ids)
    order = sp_order(start, T, sp)

    def put(t, dtype):
        return ttnn.from_torch(
            t[order].reshape(1, 1, T, k).contiguous(),
            dtype=dtype,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=tuple(mesh.shape), dims=(2, None)),
        )

    return put(ids.to(torch.int32), ttnn.uint32), put(wt, ttnn.float32)
