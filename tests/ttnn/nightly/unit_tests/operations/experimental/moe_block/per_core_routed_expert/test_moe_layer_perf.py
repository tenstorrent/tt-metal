# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Time of a multi-head routed MoE layer on a 4x8 Blackhole Galaxy, whole and per stage, traced."""

import os
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.tt_dit.parallel.manager import CCLManager
from models.tt_dit.utils.test import ring_params_8k_req_exact_devices
from tt_py_test_utils_common.utility_functions import is_blackhole

HEAD_AXIS, RING_AXIS = 0, 1
HEADS_PER_DEVICE, EXPERTS, TOP_K, D, HIDDEN, BLOCK = 3, 256, 6, 256, 1280, 128
ROUTE_SCALE = 4.9

ops = ttnn.experimental.moe_block


def with_env(env, fn):
    """fn with the environment variables `env` set (the MoE ops read their switches per call), then restored."""

    def run(*args, **kwargs):
        old = {k: os.environ.get(k) for k in env}
        os.environ.update(env)
        try:
            return fn(*args, **kwargs)
        finally:
            for k, v in old.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    return run


FUSED_TOPK = {"MOE_ROUTER_FUSED_TOPK": "1"}


# the back's settings timed by the "back" variants (MOE_COMBINE_OPTS)
BACK_SETTINGS = {"base": "0", "pairs": "1", "pairs + writer W": "3"}


def combine_pairs_on():
    """MOE_COMBINE_OPTS bit 0: the routing index writes per-tile pair lists, the combine reads them (read per call;
    bit 1, the weight matrices on the combine's writer RISC, is read by the op)."""
    return int(os.environ.get("MOE_COMBINE_OPTS", "0"), 0) & 1 != 0


def pairs_kwargs(index):
    """The combine's combine_pairs= from the index (its fifth entry when the index wrote pair lists)."""
    return {"combine_pairs": index[4]} if len(index) > 4 else {}


def traced_ms(mesh_device, fn, reps=3, runs=5):
    """Mean time of fn per call: reps calls captured in a trace, replayed runs times."""
    fn()
    ttnn.synchronize_device(mesh_device)
    tid = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    outs = [fn() for _ in range(reps)]
    ttnn.end_trace_capture(mesh_device, tid, cq_id=0)
    ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=True)
    t0 = time.time()
    for _ in range(runs):
        ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=False)
    ttnn.synchronize_device(mesh_device)
    ms = (time.time() - t0) * 1000 / (runs * reps)
    ttnn.release_trace(mesh_device, tid)
    del outs
    return ms


class Layer:
    def __init__(self, mesh_device, rows, seed=7):
        self.mesh = mesh_device
        self.ring = mesh_device.shape[RING_AXIS]
        self.rows, self.n = rows, rows * self.ring
        hl, self.g_local = HEADS_PER_DEVICE, HEADS_PER_DEVICE * 2 * (EXPERTS // self.ring)
        self.num_experts = hl * EXPERTS
        self.ccl = CCLManager(mesh_device=mesh_device, num_links=2, topology=ttnn.Topology.Ring)
        # moe_routed_combine_reduce_scatter's own semaphores: created once, used by that op only (see its docstring)
        self.fused_sems = [ttnn.create_global_semaphore(mesh_device, self.ccl.ccl_cores, 0) for _ in range(3)]
        self.fused_barrier = ttnn.create_global_semaphore(mesh_device, self.ccl.ccl_cores, 0)
        gen = torch.Generator().manual_seed(seed)
        heads_total = hl * mesh_device.shape[HEAD_AXIS]
        x = torch.randn(1, heads_total, self.n, D, generator=gen).bfloat16()
        dims = [None, None]
        dims[HEAD_AXIS], dims[RING_AXIS] = 1, 2
        self.x = ttnn.from_torch(
            x,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, dims=dims, mesh_shape=tuple(mesh_device.shape)),
        )
        gate = torch.randn(hl, D, EXPERTS, generator=gen) * D**-0.5
        self.gate = ttnn.to_device(ops.prepare_moe_router_gate(ttnn.from_torch(gate, dtype=ttnn.float32)), mesh_device)
        bias = torch.randn(hl, 1, EXPERTS, generator=gen) * 0.02
        self.bias = ttnn.from_torch(bias, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh_device)
        # per ring position p: each head's own experts, then its predecessor's (global id h * EXPERTS + e)
        per = EXPERTS // self.ring
        tables = []
        for p in range(self.ring):
            t = []
            for h in range(hl):
                t += [h * EXPERTS + p * per + j for j in range(per)]
                t += [h * EXPERTS + ((p - 1) % self.ring) * per + j for j in range(per)]
            tables.append(t)
        table = torch.tensor(tables, dtype=torch.int32).reshape(self.ring, 1, -1)
        table = table.unsqueeze(0).expand(mesh_device.shape[HEAD_AXIS], -1, -1, -1).contiguous()
        tdims = [None, None]
        tdims[HEAD_AXIS], tdims[RING_AXIS] = 0, 1
        self.table = ttnn.from_torch(
            table,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh_device,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, dims=tdims, mesh_shape=tuple(mesh_device.shape)),
        )
        self.table = ttnn.reshape(self.table, [1, self.g_local])

        def weight(shape, fan_in, seed):
            a = 3**0.5 * fan_in**-0.5  # unit variance outputs
            return ttnn.rand(shape, mesh_device, dtype=ttnn.bfloat16, low=-a, high=a, seed=seed)

        g = self.g_local
        self.w_gate = weight([g, HIDDEN // BLOCK, D, BLOCK], D, 1)
        self.w_up = weight([g, HIDDEN // BLOCK, D, BLOCK], D, 2)
        self.w_down = weight([g, HIDDEN, D], HIDDEN, 3)
        lp = os.environ.get("MOE_LAYER_LP") == "1"  # the low-precision path: bf8 expert weights, LoFi
        if lp:
            self.w_gate, self.w_up, self.w_down = (
                ttnn.typecast(w, ttnn.bfloat8_b) for w in (self.w_gate, self.w_up, self.w_down)
            )
        self.compute = ttnn.init_device_compute_kernel_config(
            mesh_device.arch(),
            math_fidelity=ttnn.MathFidelity.LoFi if lp else ttnn.MathFidelity.HiFi2,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )

    def route(self, x):
        return ops.moe_router(
            ttnn.reshape(x, [HEADS_PER_DEVICE, self.rows, D]), self.gate, self.bias, TOP_K, route_scale=ROUTE_SCALE
        )

    def gather_rows(self, x):
        return self.ccl.all_gather(x, dim=2, mesh_axis=RING_AXIS, use_hyperparams=True)

    def gather_routing(self, t):
        """[H, rows, k] -> [H * n, k] in ring order, gathered as 16-row pages (the gather needs DRAM-aligned pages)."""
        t = ttnn.reshape(t, [1, HEADS_PER_DEVICE, self.rows // 16, 16 * TOP_K])
        t = self.ccl.all_gather(t, dim=2, mesh_axis=RING_AXIS, use_hyperparams=True)
        return ttnn.reshape(t, [HEADS_PER_DEVICE * self.n, TOP_K])

    def index(self, ids_all):
        return ops.moe_routing_index(
            ids_all, self.table, self.num_experts, ring_size=self.ring, experts_per_device=EXPERTS // self.ring
        )

    def untilize(self, x_all):
        return ttnn.to_layout(ttnn.reshape(x_all, [HEADS_PER_DEVICE * self.n, D]), ttnn.ROW_MAJOR_LAYOUT)

    def experts(self, x_rows, index, x_tail=None):
        counts, offsets, x_row_index, _ = index[:4]
        return ops.per_core_routed_expert_moe(
            x_rows,
            offsets,
            counts,
            self.table,
            self.w_gate,
            self.w_up,
            self.w_down,
            self.n,
            compute_kernel_config=self.compute,
            activation=ttnn.RoutedExpertActivation.SwiGluOai,
            x_row_index=x_row_index,
            dispatched_buffer_tail=x_tail,
        )

    def combine(self, y, index, w_all):
        return ops.moe_routed_combine([y], index[3], w_all, dtype=ttnn.bfloat16, **pairs_kwargs(index))

    def reduce_scatter(self, combined, **kwargs):
        return ttnn.reduce_scatter(
            ttnn.reshape(combined, [1, HEADS_PER_DEVICE, self.n, D]),
            2,
            cluster_axis=RING_AXIS,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            num_links=self.ccl.num_links,
            topology=self.ccl.reduce_scatter_topology,
            **kwargs,
        )

    def router_gather_rows(
        self, x, rows, num_workers_per_link=None, gather_routing=False, pack_rest_from=0, index_ranks=False
    ):
        hyper = self.ccl.get_ag_hyperparams(rows.shape)
        if num_workers_per_link is not None:
            hyper["num_workers_per_link"] = num_workers_per_link
        if gather_routing:
            hyper["gather_routing"] = True
        if index_ranks:
            hyper["index_ranks"] = True
        if pack_rest_from:
            hyper["pack_rest_from"] = pack_rest_from
        return ops.moe_router_packed_all_gather(
            ttnn.reshape(x, [HEADS_PER_DEVICE, self.rows, D]),
            self.gate,
            self.bias,
            TOP_K,
            rows,
            2,
            RING_AXIS,
            self.ccl.get_ag_ping_pong_semaphore(RING_AXIS),
            barrier_semaphore=self.ccl.get_barrier_semaphore(RING_AXIS),
            num_links=self.ccl.num_links,
            topology=self.ccl.topology,
            route_scale=ROUTE_SCALE,
            **hyper,
        )

    def combine_reduce_scatter(self, y, index, w_all, sems=None, **kwargs):
        sems, barrier = sems or (self.fused_sems, self.fused_barrier)
        out = ops.moe_routed_combine_reduce_scatter(
            [y],
            index[3],
            w_all,
            RING_AXIS,
            sems,
            barrier,
            num_links=self.ccl.num_links,
            topology=self.ccl.reduce_scatter_topology,
            num_batches=HEADS_PER_DEVICE,
            dtype=ttnn.bfloat16,
            **pairs_kwargs(index),
            **kwargs,
        )
        return ttnn.reshape(out, [1, HEADS_PER_DEVICE, self.n // self.ring, D])

    def experts_back(self, x_rows, index, w_all, x_tail=None, **kwargs):
        """The experts, the combine and the reduce-scatter in one program (moe_experts_combine_reduce_scatter)."""
        counts, offsets, x_row_index, combine_row_index = index[:4]
        kwargs = {**pairs_kwargs(index), **kwargs}
        out = ops.moe_experts_combine_reduce_scatter(
            x_rows,
            offsets,
            counts,
            self.table,
            self.w_gate,
            self.w_up,
            self.w_down,
            self.n,
            combine_row_index,
            w_all,
            RING_AXIS,
            self.fused_sems,
            self.fused_barrier,
            compute_kernel_config=self.compute,
            activation=ttnn.RoutedExpertActivation.SwiGluOai,
            x_row_index=x_row_index,
            dispatched_buffer_tail=x_tail,
            num_links=self.ccl.num_links,
            topology=self.ccl.reduce_scatter_topology,
            num_batches=HEADS_PER_DEVICE,
            dtype=ttnn.bfloat16,
            **kwargs,
        )
        return ttnn.reshape(out, [1, HEADS_PER_DEVICE, self.n // self.ring, D])

    def index_gather_rows(self, ids_all, x, num_workers_per_link=None, counts_all=None):
        hyper = self.ccl.get_ag_hyperparams(x.shape)
        if num_workers_per_link is not None:
            hyper["num_workers_per_link"] = num_workers_per_link
        if counts_all is not None:
            hyper["counts_all"] = counts_all
        pairs = None
        if combine_pairs_on() and counts_all is None:
            pairs = hyper["combine_pairs"] = ops.moe_combine_pairs_buffer(ids_all)
        *index, x_all = ops.moe_routing_index_all_gather(
            ids_all,
            self.table,
            self.num_experts,
            x,
            2,
            RING_AXIS,
            self.ccl.get_ag_ping_pong_semaphore(RING_AXIS),
            barrier_semaphore=self.ccl.get_barrier_semaphore(RING_AXIS),
            num_links=self.ccl.num_links,
            topology=self.ccl.topology,
            ring_size=self.ring,
            experts_per_device=EXPERTS // self.ring,
            **hyper,
        )
        if pairs is not None:
            index = [*index, pairs]
        return index, x_all

    def experts_gather_rest(self, x_rows, index, x_rest, num_workers_per_link=2):
        """The experts with x's rest all-gathered in their program (moe_experts_all_gather): units head by head,
        head 0's (x_rows) while the rest travels. Returns (y, the gathered rest)."""
        counts, offsets, x_row_index, _ = index[:4]
        hyper = self.ccl.get_ag_hyperparams(x_rest.shape)
        if num_workers_per_link is not None:
            hyper["num_workers_per_link"] = num_workers_per_link
        return ops.moe_experts_all_gather(
            x_rows,
            offsets,
            counts,
            self.table,
            self.w_gate,
            self.w_up,
            self.w_down,
            self.n,
            x_row_index,
            x_rest,
            2,
            RING_AXIS,
            self.ccl.get_ag_ping_pong_semaphore(RING_AXIS),
            HEADS_PER_DEVICE,
            barrier_semaphore=self.ccl.get_barrier_semaphore(RING_AXIS),
            num_links=self.ccl.num_links,
            topology=self.ccl.topology,
            compute_kernel_config=self.compute,
            activation=ttnn.RoutedExpertActivation.SwiGluOai,
            **hyper,
        )

    @property
    def x_cols(self):
        """x [1, H, rows, D] as [1, 1, rows, H * D]: the heads side by side, as the split linear writes them."""
        if getattr(self, "_x_cols", None) is None:
            self._x_cols = ttnn.reshape(ttnn.permute(self.x, (0, 2, 1, 3)), [1, 1, self.rows, HEADS_PER_DEVICE * D])
        return self._x_cols

    def heads(self, x_cols):
        """The head split the model runs before the MoE (nlp_create_qkv_heads)."""
        return ttnn.experimental.nlp_create_qkv_heads(
            x_cols, num_heads=HEADS_PER_DEVICE, num_kv_heads=0, transpose_k_heads=False
        )[0]

    def front_columns(self, x_cols):
        """The split front from x with the heads in its columns (no head split): pack and router read it in place."""
        x_first, x_rest = ops.moe_pack_rows_split(x_cols, 1, column_heads=HEADS_PER_DEVICE)
        hyper = {**self.ccl.get_ag_hyperparams(x_first.shape), "num_workers_per_link": 2}
        routing, x_first_all = ops.moe_router_packed_all_gather(
            ttnn.reshape(x_cols, [1, self.rows, HEADS_PER_DEVICE * D]),
            self.gate,
            self.bias,
            TOP_K,
            x_first,
            2,
            RING_AXIS,
            self.ccl.get_ag_ping_pong_semaphore(RING_AXIS),
            barrier_semaphore=self.ccl.get_barrier_semaphore(RING_AXIS),
            num_links=self.ccl.num_links,
            topology=self.ccl.topology,
            route_scale=ROUTE_SCALE,
            **hyper,
        )
        return routing, x_first_all, x_rest

    def layer_columns(self, x_cols, experts_gather=False):
        """split_fuse (or split_fuse_eag) from x with the heads in its columns."""
        routing, x_first_all, x_rest = self.front_columns(x_cols)
        routing_all = self.gather_rows(ttnn.reshape(routing, [1, HEADS_PER_DEVICE, self.rows, 3 * TOP_K]))
        if experts_gather:
            index = self.index(routing_all)
            y, _ = self.experts_gather_rest(x_first_all, index, x_rest)
        else:
            index, x_rest_all = self.index_gather_rows(routing_all, x_rest)
            y = self.experts(x_first_all, index, x_tail=x_rest_all)
        return self.combine_reduce_scatter(y, index, routing_all)

    def layer_experts_gather(self, x, num_workers_per_link=2, ag_workers=2):
        """split_fuse with x[1:]'s all-gather moved from the index's program to the experts' (heads 1-2 hidden under
        head 0's experts); the index runs alone."""
        x_first, x_rest = ops.moe_pack_rows_split(x, 1)
        routing, x_first_all = self.router_gather_rows(x, x_first, num_workers_per_link)
        routing_all = self.gather_rows(ttnn.reshape(routing, [1, HEADS_PER_DEVICE, self.rows, 3 * TOP_K]))
        index = self.index(routing_all)
        y, _ = self.experts_gather_rest(x_first_all, index, x_rest, ag_workers)
        return self.combine_reduce_scatter(y, index, routing_all)

    def experts_gather_stage_times(self, rounds=2):
        """Same job: the experts alone (whole grid; and head batches, one row left out, as in the fused program), the
        experts with x[1:]'s all-gather in their program, the index alone and with x[1:]'s all-gather."""
        x = self.x
        x_first, x_rest = ops.moe_pack_rows_split(x, 1)
        routing, x_first_all = self.router_gather_rows(x, x_first, 2)
        routing_all = self.gather_rows(ttnn.reshape(routing, [1, HEADS_PER_DEVICE, self.rows, 3 * TOP_K]))
        index, x_rest_all = self.index_gather_rows(routing_all, x_rest)
        t = lambda fn: traced_ms(self.mesh, fn)  # noqa: E731
        y_ref = ttnn.to_torch(self.experts(x_first_all, index, x_tail=x_rest_all), mesh_composer=ttnn.ConcatMeshToTensor(self.mesh, dim=0))
        y_ag, rest_ag = self.experts_gather_rest(x_first_all, index, x_rest)
        y_ag = ttnn.to_torch(y_ag, mesh_composer=ttnn.ConcatMeshToTensor(self.mesh, dim=0))
        # only the routed rows are written: compare those (the regions of the experts computed here)
        counts = ttnn.to_torch(index[0], mesh_composer=ttnn.ConcatMeshToTensor(self.mesh, dim=0)).to(torch.int64)
        offsets = ttnn.to_torch(index[1], mesh_composer=ttnn.ConcatMeshToTensor(self.mesh, dim=0)).to(torch.int64)
        rows_per_dev = y_ref.shape[0] // counts.shape[0]
        same = True
        for dv in range(counts.shape[0]):
            for c, o in zip(counts[dv].flatten().tolist(), offsets[dv].flatten().tolist()):
                if c:
                    a = y_ref[dv * rows_per_dev + o : dv * rows_per_dev + o + c]
                    b = y_ag[dv * rows_per_dev + o : dv * rows_per_dev + o + c]
                    same = same and torch.equal(a, b)
        times = {"experts + x[1:] all-gather: routed rows bit-identical to the experts alone": str(same)}
        heads_env = {"MOE_EXPERT_OPTS": str(HEADS_PER_DEVICE << 24)}
        row_env = {"MOE_EXPERT_OPTS": str((HEADS_PER_DEVICE << 24) | (1 << 16))}
        for r in range(rounds):
            times[f"experts alone (round {r})"] = t(lambda: self.experts(x_first_all, index, x_tail=x_rest_all))
            times[f"experts alone, head batches (round {r})"] = t(
                with_env(heads_env, lambda: self.experts(x_first_all, index, x_tail=x_rest_all))
            )
            times[f"experts alone, head batches, one row left out (round {r})"] = t(
                with_env(row_env, lambda: self.experts(x_first_all, index, x_tail=x_rest_all))
            )
            for w in (1, 2):
                times[f"experts + x[1:] all-gather, {w} workers a link (round {r})"] = t(
                    lambda: self.experts_gather_rest(x_first_all, index, x_rest, w)
                )
            times[f"index + x[1:] all-gather (round {r})"] = t(lambda: self.index_gather_rows(routing_all, x_rest))
            for opts in ("0", "1"):
                times[f"index alone, index opts {opts} (round {r})"] = t(
                    with_env({"MOE_INDEX_OPTS": opts}, lambda: self.index(routing_all))
                )
        times["x[1:] all-gather alone"] = t(lambda: self.gather_rows(x_rest))
        return times

    def layer(self, x, pack_x=False, pack_routing=False, overlap=False, fuse_back=False):
        """pack_x: x's rows packed into tile pages before the all-gather (the experts read them, no untilize);
        pack_routing: the routing as one tile tensor (tile all-gather); overlap: the routing index while x travels;
        fuse_back: the combine and the reduce-scatter in one program (moe_routed_combine_reduce_scatter).
        """
        x_moved = ops.moe_pack_rows(x) if pack_x else x
        if pack_routing:
            routing = ops.moe_router_packed(
                ttnn.reshape(x, [HEADS_PER_DEVICE, self.rows, D]), self.gate, self.bias, TOP_K, route_scale=ROUTE_SCALE
            )
            routing = self.gather_rows(ttnn.reshape(routing, [1, HEADS_PER_DEVICE, self.rows, 3 * TOP_K]))
            ids_all = w_all = routing
        else:
            weights, ids = self.route(x)
            ids_all, w_all = self.gather_routing(ids), self.gather_routing(weights)
        if overlap:
            index, x_all = self.index_gather_rows(ids_all, x_moved)
        else:
            x_all = self.gather_rows(x_moved)
            index = self.index(ids_all)
        y = self.experts(x_all if pack_x else self.untilize(x_all), index)
        if fuse_back:
            return self.combine_reduce_scatter(y, index, w_all)
        return self.reduce_scatter(self.combine(y, index, w_all))

    def layer_split_front(
        self,
        x,
        split=1,
        num_workers_per_link=2,
        fuse_back=False,
        gather_routing=False,
        pack_rest=False,
        index_workers=None,
        merge_index=False,
        experts_back=None,
    ):
        """x's all-gather split by heads: [0, split) with the router scores, the rest with the routing index.
        gather_routing: the routing's all-gather in the router's program (fused top-k); pack_rest (with it): the
        rest of x packed by the router's reader (only the first part by moe_pack_rows); merge_index (with it): the
        routing index merged from the senders' ranks and counts. experts_back (dict of
        moe_experts_combine_reduce_scatter keywords): the experts and the back in one program."""
        if split in (0, HEADS_PER_DEVICE):
            return self.layer(x, pack_x=True, pack_routing=True, overlap=True, fuse_back=fuse_back)
        counts_all = None
        if gather_routing or pack_rest or merge_index:
            if pack_rest:
                x_first = ops.moe_pack_rows(x, first_heads=split)
            else:
                x_first, x_rest = ops.moe_pack_rows_split(x, split)
            out = self.router_gather_rows(
                x, x_first, num_workers_per_link, True, split if pack_rest else 0, merge_index
            )
            _, x_first_all, routing_all, *more = out
            if merge_index:
                counts_all = more.pop(0)
            if pack_rest:
                x_rest = more.pop(0)
        else:
            x_first, x_rest = ops.moe_pack_rows_split(x, split)
            routing, x_first_all = self.router_gather_rows(x, x_first, num_workers_per_link)
            routing_all = self.gather_rows(ttnn.reshape(routing, [1, HEADS_PER_DEVICE, self.rows, 3 * TOP_K]))
        index, x_rest_all = self.index_gather_rows(routing_all, x_rest, index_workers, counts_all)
        if experts_back is not None:
            return self.experts_back(x_first_all, index, routing_all, x_tail=x_rest_all, **experts_back)
        y = self.experts(x_first_all, index, x_tail=x_rest_all)
        if fuse_back:
            return self.combine_reduce_scatter(y, index, routing_all)
        return self.reduce_scatter(self.combine(y, index, routing_all))

    def stage_times(self):
        x = self.x
        weights, ids = self.route(x)
        x_all = self.gather_rows(x)
        ids_all, w_all = self.gather_routing(ids), self.gather_routing(weights)
        index = self.index(ids_all)
        x_rows = self.untilize(x_all)
        y = self.experts(x_rows, index)
        combined = self.combine(y, index, w_all)
        t = lambda fn: traced_ms(self.mesh, fn)  # noqa: E731
        times = {
            "router": t(lambda: self.route(x)),
            "x all-gather": t(lambda: self.gather_rows(x)),
            "routing all-gather": t(lambda: (self.gather_routing(ids), self.gather_routing(weights))),
            "index": t(lambda: self.index(ids_all)),
            "untilize": t(lambda: self.untilize(x_all)),
            "experts": t(lambda: self.experts(x_rows, index)),
            "combine": t(lambda: self.combine(y, index, w_all)),
            "reduce-scatter": t(lambda: self.reduce_scatter(combined)),
        }
        loads = ttnn.to_torch(index[0], mesh_composer=ttnn.ConcatMeshToTensor(self.mesh, dim=0))
        loads = (loads.to(torch.int64) & 0xFFFFFFFF).sum(-1)
        times["pairs per device (max / mean)"] = f"{loads.max().item()} / {loads.float().mean().item():.0f}"
        return times

    def opt_stage_times(self):
        x = self.x
        x_packed = ops.moe_pack_rows(x)
        x3 = ttnn.reshape(x, [HEADS_PER_DEVICE, self.rows, D])
        routing = ops.moe_router_packed(x3, self.gate, self.bias, TOP_K, route_scale=ROUTE_SCALE)
        routing4 = ttnn.reshape(routing, [1, HEADS_PER_DEVICE, self.rows, 3 * TOP_K])
        routing_all = self.gather_rows(routing4)
        index, x_all = self.index_gather_rows(routing_all, x_packed)
        y = self.experts(x_all, index)
        t = lambda fn: traced_ms(self.mesh, fn)  # noqa: E731
        times = {
            "pack x": t(lambda: ops.moe_pack_rows(x)),
            "packed router": t(lambda: ops.moe_router_packed(x3, self.gate, self.bias, TOP_K, route_scale=ROUTE_SCALE)),
            "packed routing all-gather": t(lambda: self.gather_rows(routing4)),
            "packed x all-gather": t(lambda: self.gather_rows(x_packed)),
            "index (packed routing)": t(lambda: self.index(routing_all)),
            "index + x all-gather": t(lambda: self.index_gather_rows(routing_all, x_packed)),
            "experts (packed x)": t(lambda: self.experts(x_all, index)),
            "combine (packed routing)": t(lambda: self.combine(y, index, routing_all)),
            "combine, then reduce-scatter": t(lambda: self.reduce_scatter(self.combine(y, index, routing_all))),
        }
        for w in (None, 2, 3, 4, 6, 8):
            name = f"combine + reduce-scatter (fused, workers per link {w or 'default'})"
            kwargs = {} if w is None else {"num_workers_per_link": w}
            try:
                times[name] = t(lambda: self.combine_reduce_scatter(y, index, routing_all, **kwargs))
            except RuntimeError as e:  # e.g. the reduce-scatter's cores leave no row for the combine
                times[name] = f"not run ({str(e).splitlines()[0][:120]})"
        for w in (6, 8):
            times[f"combine, then reduce-scatter (workers per link {w})"] = t(
                lambda: self.reduce_scatter(self.combine(y, index, routing_all), num_workers_per_link=w)
            )
        return times

    def split_stage_times(self, split=1, num_workers_per_link=None):
        x = self.x
        x_first, x_rest = ops.moe_pack_rows_split(x, split)
        routing, x_first_all = self.router_gather_rows(x, x_first, num_workers_per_link)
        routing_all = self.gather_rows(ttnn.reshape(routing, [1, HEADS_PER_DEVICE, self.rows, 3 * TOP_K]))
        index, x_rest_all = self.index_gather_rows(routing_all, x_rest)
        t = lambda fn: traced_ms(self.mesh, fn)  # noqa: E731
        w = "" if num_workers_per_link is None else f", {num_workers_per_link} workers a link"
        return {
            f"pack x split ({split})": t(lambda: ops.moe_pack_rows_split(x, split)),
            f"x[:{split}] all-gather alone{w}": t(
                lambda: self.ccl.all_gather(
                    x_first, dim=2, mesh_axis=RING_AXIS, use_hyperparams=True, num_workers_per_link=num_workers_per_link
                )
            ),
            f"packed router + x[:{split}] all-gather{w}": t(
                lambda: self.router_gather_rows(x, x_first, num_workers_per_link)
            ),
            f"x[{split}:] all-gather alone": t(lambda: self.gather_rows(x_rest)),
            f"index + x[{split}:] all-gather": t(lambda: self.index_gather_rows(routing_all, x_rest)),
            f"experts (two x parts)": t(lambda: self.experts(x_first_all, index, x_tail=x_rest_all)),
            f"experts, then combine + reduce-scatter (fused, w2)": t(
                lambda: self.combine_reduce_scatter(
                    self.experts(x_first_all, index, x_tail=x_rest_all), index, routing_all, num_workers_per_link=2
                )
            ),
            **{
                f"experts + combine + reduce-scatter (one program, {r} expert rows)": t(
                    lambda r=r: self.experts_back(x_first_all, index, routing_all, x_tail=x_rest_all, expert_rows=r)
                )
                for r in EXPERT_ROWS
            },
        }

    def front_stage_times(self, gather_routing=False):
        """The front's stages, base and with the fused top-k (same job, interleaved)."""
        x = self.x
        x3 = ttnn.reshape(x, [HEADS_PER_DEVICE, self.rows, D])
        x_first, x_rest = ops.moe_pack_rows_split(x, 1)
        x_packed = ops.moe_pack_rows(x)
        routing, _ = self.router_gather_rows(x, x_first, 2)
        routing_all = self.gather_rows(ttnn.reshape(routing, [1, HEADS_PER_DEVICE, self.rows, 3 * TOP_K]))
        t = lambda fn: traced_ms(self.mesh, fn)  # noqa: E731
        router = lambda: ops.moe_router_packed(x3, self.gate, self.bias, TOP_K, route_scale=ROUTE_SCALE)  # noqa: E731
        router_ag = lambda: self.router_gather_rows(x, x_first, 2)  # noqa: E731
        times = {}
        for r in range(2):
            times[f"packed router (round {r})"] = t(router)
            times[f"packed router, fused top-k (round {r})"] = t(with_env(FUSED_TOPK, router))
            times[f"packed router + x[:1] all-gather (round {r})"] = t(router_ag)
            times[f"packed router + x[:1] all-gather, fused top-k (round {r})"] = t(with_env(FUSED_TOPK, router_ag))
            if gather_routing:
                times[f"packed router + x[:1] all-gather + routing all-gather, one program (round {r})"] = t(
                    lambda: self.router_gather_rows(x, x_first, 2, True)
                )
                times[f"... + x[1:] packed by the router's reader (round {r})"] = t(
                    lambda: self.router_gather_rows(x, x_first, 2, True, 1)
                )
                times[f"pack x[:1] only (round {r})"] = t(lambda: ops.moe_pack_rows(x, first_heads=1))
        times["pack x split (1)"] = t(lambda: ops.moe_pack_rows_split(x, 1))
        times["x[:1] all-gather alone, 2 workers a link"] = t(
            lambda: self.ccl.all_gather(x_first, dim=2, mesh_axis=RING_AXIS, use_hyperparams=True, num_workers_per_link=2)
        )
        times["packed routing all-gather"] = t(
            lambda: self.gather_rows(ttnn.reshape(routing, [1, HEADS_PER_DEVICE, self.rows, 3 * TOP_K]))
        )
        times["index + x[1:] all-gather"] = t(lambda: self.index_gather_rows(routing_all, x_rest))
        times["x[1:] all-gather alone"] = t(lambda: self.gather_rows(x_rest))
        times["index alone"] = t(lambda: self.index(routing_all))
        times["packed x all-gather (all of x)"] = t(lambda: self.gather_rows(x_packed))
        return times

    def select_stage_times(self):
        """The router's stages under each MOE_ROUTER_SELECT_OPTS value (same job), and the index's."""
        x = self.x
        x3 = ttnn.reshape(x, [HEADS_PER_DEVICE, self.rows, D])
        x_first, x_rest = ops.moe_pack_rows_split(x, 1)
        routing, _ = self.router_gather_rows(x, x_first, 2)
        routing_all = self.gather_rows(ttnn.reshape(routing, [1, HEADS_PER_DEVICE, self.rows, 3 * TOP_K]))
        t = lambda fn: traced_ms(self.mesh, fn)  # noqa: E731
        router = lambda: ops.moe_router_packed(x3, self.gate, self.bias, TOP_K, route_scale=ROUTE_SCALE)  # noqa: E731
        router_ag = lambda: self.router_gather_rows(x, x_first, 2)  # noqa: E731
        times = {}
        for r in range(2):
            for opts in ("0", "1", "2", "3"):
                env = {"MOE_ROUTER_SELECT_OPTS": opts}
                times[f"packed router, select opts {opts} (round {r})"] = t(with_env(env, router))
                times[f"packed router + x[:1] all-gather, select opts {opts} (round {r})"] = t(with_env(env, router_ag))
        for r in range(2):
            for opts in ("0", "1"):
                env = {"MOE_INDEX_OPTS": opts}
                times[f"index + x[1:] all-gather, index opts {opts} (round {r})"] = t(
                    with_env(env, lambda: self.index_gather_rows(routing_all, x_rest))
                )
                times[f"index alone, index opts {opts} (round {r})"] = t(with_env(env, lambda: self.index(routing_all)))
        times["x[1:] all-gather alone"] = t(lambda: self.gather_rows(x_rest))
        return times

    def back_stage_times(self, settings=BACK_SETTINGS, rounds=2):
        """The back's stages (index + x[1:] all-gather, combine, fused combine + reduce-scatter) per MOE_COMBINE_OPTS
        setting, interleaved over rounds; the combine's output of each setting against the first, bit for bit."""
        x = self.x
        x_first, x_rest = ops.moe_pack_rows_split(x, 1)
        routing, x_first_all = self.router_gather_rows(x, x_first, 2)
        routing_all = self.gather_rows(ttnn.reshape(routing, [1, HEADS_PER_DEVICE, self.rows, 3 * TOP_K]))
        t = lambda fn: traced_ms(self.mesh, fn)  # noqa: E731
        composer = ttnn.ConcatMeshToTensor(self.mesh, dim=0)
        times, ref = {}, None
        for r in range(rounds):
            for tag, opts in settings.items():
                env = {"MOE_COMBINE_OPTS": opts}
                index, x_rest_all = with_env(env, self.index_gather_rows)(routing_all, x_rest)
                y = self.experts(x_first_all, index, x_tail=x_rest_all)
                if r == 0:
                    out = ttnn.to_torch(with_env(env, self.combine)(y, index, routing_all), mesh_composer=composer)
                    if ref is None:
                        ref = out
                    else:
                        times[f"combine {tag}: bit-identical to {next(iter(settings))}"] = str(torch.equal(out, ref))
                times[f"index + x[1:] all-gather, {tag} (round {r})"] = t(
                    with_env(env, lambda: self.index_gather_rows(routing_all, x_rest))
                )
                times[f"combine, {tag} (round {r})"] = t(with_env(env, lambda: self.combine(y, index, routing_all)))
                times[f"combine + reduce-scatter (fused), {tag} (round {r})"] = t(
                    with_env(env, lambda: self.combine_reduce_scatter(y, index, routing_all))
                )
        return times

    def to_host(self, out):
        dims = [None, None]
        dims[HEAD_AXIS], dims[RING_AXIS] = 1, 2
        return ttnn.to_torch(
            out, mesh_composer=ttnn.ConcatMesh2dToTensor(self.mesh, mesh_shape=tuple(self.mesh.shape), dims=dims)
        )


VARIANTS = {
    "base": lambda layer, x: layer.layer(x),
    "pack_x": lambda layer, x: layer.layer(x, pack_x=True),
    "overlap": lambda layer, x: layer.layer(x, pack_x=True, overlap=True),
    "pack_routing": lambda layer, x: layer.layer(x, pack_x=True, pack_routing=True),
    "all": lambda layer, x: layer.layer(x, pack_x=True, pack_routing=True, overlap=True),
    # the chosen split: 1 of 3 heads with the router scores, its all-gather on 2 workers a link (one grid row)
    "split_front": lambda layer, x: layer.layer_split_front(x, split=1, num_workers_per_link=2),
    "split_front_w3": lambda layer, x: layer.layer_split_front(x, split=1),
    "split_front2": lambda layer, x: layer.layer_split_front(x, split=2),
    "split_front2_w2": lambda layer, x: layer.layer_split_front(x, split=2, num_workers_per_link=2),
    "fuse_back": lambda layer, x: layer.layer(x, pack_x=True, pack_routing=True, overlap=True, fuse_back=True),
    # both: the split front and the fused back (what MAGI-2 runs)
    "split_fuse": lambda layer, x: layer.layer_split_front(x, split=1, num_workers_per_link=2, fuse_back=True),
    # split_fuse with the routing index's pair lists read by the combine (MOE_COMBINE_OPTS bit 0), and with the
    # weight matrices built on the combine's writer RISC too (bit 1)
    "split_fuse_cp": with_env(
        {"MOE_COMBINE_OPTS": "1"},
        lambda layer, x: layer.layer_split_front(x, split=1, num_workers_per_link=2, fuse_back=True),
    ),
    "split_fuse_cpw": with_env(
        {"MOE_COMBINE_OPTS": "3"},
        lambda layer, x: layer.layer_split_front(x, split=1, num_workers_per_link=2, fuse_back=True),
    ),
    # the split front, then the experts, the combine and the reduce-scatter in one program
    "split_experts_back":lambda layer, x: layer.layer_split_front(x, split=1, num_workers_per_link=2, experts_back={}),
    # split_fuse with the router's top-k fused into the router scores' program (MOE_ROUTER_FUSED_TOPK=1)
    "split_fuse_ft": with_env(
        FUSED_TOPK, lambda layer, x: layer.layer_split_front(x, split=1, num_workers_per_link=2, fuse_back=True)
    ),
    # split_fuse_ft with the selection on both data-movement RISCs
    "split_fuse_ss": with_env(
        {**FUSED_TOPK, "MOE_ROUTER_SPLIT_SELECT": "1"},
        lambda layer, x: layer.layer_split_front(x, split=1, num_workers_per_link=2, fuse_back=True),
    ),
    # the kept switches together: fused top-k with split selection, NoC packing
    "split_fuse_sspn": with_env(
        {**FUSED_TOPK, "MOE_ROUTER_SPLIT_SELECT": "1", "MOE_PACK_NOC": "1"},
        lambda layer, x: layer.layer_split_front(x, split=1, num_workers_per_link=2, fuse_back=True),
    ),
    # split selection, the routing's all-gather and x[1:]'s packing in the router's program, NoC packing of x[:1]
    "split_fuse_ss_pr": with_env(
        {"MOE_ROUTER_SPLIT_SELECT": "1", "MOE_PACK_NOC": "1"},
        lambda layer, x: layer.layer_split_front(
            x, split=1, num_workers_per_link=2, fuse_back=True, gather_routing=True, pack_rest=True
        ),
    ),
    # split_fuse_ft with the routing's all-gather in the router's program (gather_routing)
    "split_fuse_rg":lambda layer, x: layer.layer_split_front(
        x, split=1, num_workers_per_link=2, fuse_back=True, gather_routing=True
    ),
    # split_fuse_rg with x's rest packed by the router's reader
    "split_fuse_pr": lambda layer, x: layer.layer_split_front(
        x, split=1, num_workers_per_link=2, fuse_back=True, gather_routing=True, pack_rest=True
    ),
    # split_fuse with 6 all-gather workers a link for x[1:] (with the index)
    "split_fuse_w6": lambda layer, x: layer.layer_split_front(
        x, split=1, num_workers_per_link=2, fuse_back=True, index_workers=6
    ),
    # split_fuse with moe_pack_rows' reorder as NoC writes (MOE_PACK_NOC=1)
    "split_fuse_pn": with_env(
        {"MOE_PACK_NOC": "1"},
        lambda layer, x: layer.layer_split_front(x, split=1, num_workers_per_link=2, fuse_back=True),
    ),
    # split_fuse_pr with the routing index merged from the senders' ranks and counts
    "split_fuse_ix": lambda layer, x: layer.layer_split_front(
        x, split=1, num_workers_per_link=2, fuse_back=True, gather_routing=True, pack_rest=True, merge_index=True
    ),
    # all of the front's switches: fused top-k, routing and x[1:]'s packing in the router's program, merged index,
    # NoC packing, 6 workers a link for x[1:]
    "split_fuse_best": with_env(
        {"MOE_PACK_NOC": "1"},
        lambda layer, x: layer.layer_split_front(
            x,
            split=1,
            num_workers_per_link=2,
            fuse_back=True,
            gather_routing=True,
            pack_rest=True,
            index_workers=6,
            merge_index=True,
        ),
    ),
}
# the router selection's options (MOE_ROUTER_SELECT_OPTS: 1 the L0 data cache, 2 group maxima, 3 both)
for _name, _opts in (("split_fuse_sc", "1"), ("split_fuse_gm", "2"), ("split_fuse_gc", "3")):
    VARIANTS[_name] = with_env(
        {"MOE_ROUTER_SELECT_OPTS": _opts},
        lambda layer, x: layer.layer_split_front(x, split=1, num_workers_per_link=2, fuse_back=True),
    )
# the index's per-pair passes on local-RAM tables with the L0 data cache (MOE_INDEX_OPTS=1), alone and with the
# router's group maxima + cache (MOE_ROUTER_SELECT_OPTS=3)
VARIANTS["split_fuse_ix1"] = with_env(
    {"MOE_INDEX_OPTS": "1"},
    lambda layer, x: layer.layer_split_front(x, split=1, num_workers_per_link=2, fuse_back=True),
)
# x[1:]'s all-gather in the experts' program (moe_experts_all_gather), the index alone (plain / MOE_INDEX_OPTS=1 /
# with the router's group maxima + cache too)
VARIANTS["split_fuse_eag"] = lambda layer, x: layer.layer_experts_gather(x)
VARIANTS["split_fuse_eagix"] = with_env({"MOE_INDEX_OPTS": "1"}, lambda layer, x: layer.layer_experts_gather(x))
VARIANTS["split_fuse_eagall"] = with_env(
    {"MOE_INDEX_OPTS": "1", "MOE_ROUTER_SELECT_OPTS": "3"}, lambda layer, x: layer.layer_experts_gather(x)
)
# x with the heads in its columns (the split linear's output; no nlp_create_qkv_heads): the layer from layer.x_cols
# (the head split timed separately: "heads" below)
VARIANTS["heads_fuse"] = lambda layer, x: layer.layer_split_front(
    layer.heads(layer.x_cols), split=1, num_workers_per_link=2, fuse_back=True
)
VARIANTS["heads_eagall"] = with_env(
    {"MOE_INDEX_OPTS": "1", "MOE_ROUTER_SELECT_OPTS": "3"},
    lambda layer, x: layer.layer_experts_gather(layer.heads(layer.x_cols)),
)
VARIANTS["cols_fuse"] = lambda layer, x: layer.layer_columns(layer.x_cols)
VARIANTS["cols_eagall"] = with_env(
    {"MOE_INDEX_OPTS": "1", "MOE_ROUTER_SELECT_OPTS": "3"},
    lambda layer, x: layer.layer_columns(layer.x_cols, experts_gather=True),
)
VARIANTS["split_fuse_gcix"] = with_env(
    {"MOE_ROUTER_SELECT_OPTS": "3", "MOE_INDEX_OPTS": "1"},
    lambda layer, x: layer.layer_split_front(x, split=1, num_workers_per_link=2, fuse_back=True),
)
# expert grid rows timed for the one-program experts + back (MOE_EXPERT_ROWS, e.g. "8_7")
EXPERT_ROWS = [int(r) for r in os.environ.get("MOE_EXPERT_ROWS", "8").split("_")]
# the split stages timed with each split variant: (split, num_workers_per_link)
SPLIT_STAGES = {
    "split_front": (1, 2),
    "split_front_w3": (1, None),
    "split_front2": (2, None),
    "split_front2_w2": (2, 2),
}


def pcc_rmse(got, want):
    got, want = got.flatten().double(), want.flatten().double()
    pcc = torch.corrcoef(torch.stack([got, want]))[0, 1].item()
    return pcc, ((got - want).pow(2).mean().sqrt() / want.std()).item()


@pytest.mark.skipif(not is_blackhole(), reason="the per-core MoE ops are Blackhole-only")
@pytest.mark.skipif(os.environ.get("CI") == "true", reason="Performance test - skip on CI")
@pytest.mark.parametrize(
    "variants",
    [
        "base",
        "base,pack_x,overlap,pack_routing,all",
        "base,all,split_front,fuse_back,split_fuse",
        "all,split_front,split_front_w3,split_front2,split_front2_w2",
        "split_fuse,split_fuse_ft",
        "split_fuse,split_fuse_ft,split_fuse_rg",
        "split_fuse,split_fuse_ft,split_fuse_rg,split_fuse_pr",
        "split_fuse,split_fuse_ft,split_fuse_pr,split_fuse_ix,split_fuse_w6,split_fuse_pn,split_fuse_best",
        "split_fuse,split_fuse_pn,split_fuse_ft,split_fuse_ss,split_fuse_ss_pr,split_fuse_best",
        "split_fuse,split_fuse_pn,split_fuse_ss,split_fuse_sspn",
        "split_fuse,split_fuse_sc,split_fuse_gm,split_fuse_gc",
        "split_fuse,split_fuse_sc,split_fuse_gm,split_fuse_gc,stages",
        "split_fuse,split_fuse_sc,split_fuse_gm,split_fuse_gc,split_fuse_ix1,split_fuse_gcix",
        "split_fuse,split_fuse_gc,split_fuse_ix1,split_fuse_gcix,stages",
        "split_fuse,split_fuse_gcix,split_fuse_eag,split_fuse_eagix,split_fuse_eagall",
        "split_fuse,split_fuse_eag,eagstages",
        "heads_fuse,cols_fuse,heads_eagall,cols_eagall",
        "base,all,split_front,fuse_back,split_fuse,split_experts_back",
        "split_fuse,split_fuse_cp,split_fuse_cpw",
    ],
    ids=[
        "baseline_stages",
        "variants",
        "opt",
        "split_sweep",
        "front",
        "front_rg",
        "front_pr",
        "frontab",
        "frontss",
        "frontkeep",
        "selab",
        "selstages",
        "ixab",
        "ixstages",
        "eagab",
        "eagst",
        "colab",
        "back_opt",
        "backpairs",
    ],
)
# (7264 rows a device: one CFG sequence; 14528: MAGI-2's preview pass, both CFG sequences in one set of rows)
@pytest.mark.parametrize("rows", [7264, 14528], ids=["rows7264", "rows14528"])
@pytest.mark.parametrize(
    "mesh_device, device_params",
    [pytest.param((4, 8), {**ring_params_8k_req_exact_devices, "trace_region_size": 200_000_000}, id="4x8")],
    indirect=["mesh_device", "device_params"],
)
@pytest.mark.timeout(900)
def test_moe_layer_perf(mesh_device, device_params, rows, variants):
    layer = Layer(mesh_device, rows)
    names = variants.split(",")
    want_select_stages = "stages" in names
    want_eag_stages = "eagstages" in names
    names = [n for n in names if n not in ("stages", "eagstages")]
    ref = None
    outs = {}
    for name in names:
        fn = VARIANTS[name]
        try:
            out = layer.to_host(fn(layer, layer.x)).float()
        except RuntimeError as e:  # a setting the mesh does not support (e.g. more links than it has)
            logger.warning(f"MOE LAYER {name}: not run ({str(e).splitlines()[0]})")
            continue
        if os.environ.get("MOE_LAYER_DUMP") and name == names[-1] == "all":  # compared across builds
            torch.save(out.bfloat16(), os.environ["MOE_LAYER_DUMP"])
        if ref is None:
            ref = out
            msg = "reference"
        else:
            pcc, rmse = pcc_rmse(out, ref)
            exact = torch.equal(out, ref)
            msg = f"vs {names[0]}: PCC {pcc:.7f}, RMSE/std {rmse:.4%}, bit-identical {exact}"
            if name == "fuse_back" and "all" in outs:  # same stages, the back two fused: must be lossless
                msg += f"; vs all: bit-identical {torch.equal(out, outs['all'])}"
        outs[name] = out
        ms = traced_ms(mesh_device, lambda: fn(layer, layer.x))
        logger.info(f"MOE LAYER {name}: {ms:.3f} ms per layer ({msg})")
    if want_eag_stages:
        stages = layer.experts_gather_stage_times()
    elif want_select_stages:
        stages = layer.select_stage_times()
    elif variants == "base":
        stages = layer.stage_times()
    elif "split_fuse_cp" in names:
        stages = layer.back_stage_times()
    elif any(n in names for n in ("split_fuse_best", "split_fuse_sspn", "split_fuse_gc", "split_fuse_eag", "cols_fuse")):
        # layer times only
        stages = {}
    elif "split_fuse_ft" in names:
        stages = layer.front_stage_times("split_fuse_rg" in names or "split_fuse_pr" in names)
    else:
        stages = layer.opt_stage_times()
    for name in names:
        if name in SPLIT_STAGES:
            stages.update(layer.split_stage_times(*SPLIT_STAGES[name]))
    if stages:
        for k, v in stages.items():
            logger.info(f"MOE STAGE {k}: {v if isinstance(v, str) else f'{v:.3f} ms'}")


def set_expert_opts(value):
    """per_core_routed_expert_moe's experimental kernel options (env MOE_EXPERT_OPTS, read at program creation)."""
    os.environ["MOE_EXPERT_OPTS"] = str(value)


@pytest.mark.skipif(not is_blackhole(), reason="the per-core MoE ops are Blackhole-only")
@pytest.mark.skipif(os.environ.get("CI") == "true", reason="Performance test - skip on CI")
@pytest.mark.parametrize("precision", ["lossless", "lp"])
@pytest.mark.parametrize("rows", [7264, 14528], ids=["rows7264", "rows14528"])
@pytest.mark.parametrize(
    "mesh_device, device_params",
    [pytest.param((4, 8), {**ring_params_8k_req_exact_devices, "trace_region_size": 200_000_000}, id="4x8")],
    indirect=["mesh_device", "device_params"],
)
@pytest.mark.timeout(900)
def test_moe_experts_opts(mesh_device, device_params, rows, precision):
    """The experts on the layer's inputs (split front, as MAGI-2 runs them) under each MOE_EXPERT_OPTS value of
    MOE_EXPERT_AB (comma- or colon-separated, default "0"): output bit-identical to the first value's, and the traced time of
    each value, the values interleaved over MOE_EXPERT_ROUNDS rounds (default 3). lp: bf8 expert weights and LoFi.
    MOE_EXPERTS_PROFILE=1: only a few eager calls per value (for the device profiler), no timing; values with bit 0
    are repeated with bit 2 (per-acquire counters)."""
    layer = Layer(mesh_device, rows)
    if precision == "lp":
        layer.w_gate, layer.w_up, layer.w_down = (
            ttnn.typecast(w, ttnn.bfloat8_b) for w in (layer.w_gate, layer.w_up, layer.w_down)
        )
        layer.compute = ttnn.init_device_compute_kernel_config(
            mesh_device.arch(),
            math_fidelity=ttnn.MathFidelity.LoFi,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )
    x = layer.x
    x_first, x_rest = ops.moe_pack_rows_split(x, 1)
    routing, x_first_all = layer.router_gather_rows(x, x_first, 2)
    routing_all = layer.gather_rows(ttnn.reshape(routing, [1, HEADS_PER_DEVICE, layer.rows, 3 * TOP_K]))
    index, x_rest_all = layer.index_gather_rows(routing_all, x_rest)
    run = lambda: layer.experts(x_first_all, index, x_tail=x_rest_all)  # noqa: E731

    def per_device(t):
        return ttnn.to_torch(t, mesh_composer=ttnn.ConcatMeshToTensor(mesh_device, dim=0))

    values = [int(v, 0) for v in os.environ.get("MOE_EXPERT_AB", "0").replace(":", ",").split(",")]
    saved = os.environ.get("MOE_EXPERT_OPTS")
    try:
        if os.environ.get("MOE_EXPERTS_PROFILE"):
            # each value with the counters (bit 0) is run again with the per-acquire counters (bit 2) as well
            values += [v | 4 for v in values if v & 1 and not v & 4]
            for v in values:
                set_expert_opts(v)
                for _ in range(3):
                    run()
                ttnn.synchronize_device(mesh_device)
                logger.info(f"MOE EXPERTS PROFILE {precision} rows {rows} opts {v}: 3 calls")
            return
        if os.environ.get("MOE_EXPERTS_SUSTAIN"):
            # sustained load: 20 calls per trace, the trace replayed back to back for ~MOE_EXPERTS_SUSTAIN seconds;
            # per-replay times show whether the chip slows down (AICLK / throttling) over a sustained run
            for v in values:
                set_expert_opts(v)
                run()
                ttnn.synchronize_device(mesh_device)
                tid = ttnn.begin_trace_capture(mesh_device, cq_id=0)
                outs = [run() for _ in range(20)]
                ttnn.end_trace_capture(mesh_device, tid, cq_id=0)
                ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=True)
                per = []
                t_end = time.time() + float(os.environ["MOE_EXPERTS_SUSTAIN"])
                while time.time() < t_end:
                    t0 = time.time()
                    ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=True)
                    per.append((time.time() - t0) * 1000 / 20)
                ttnn.release_trace(mesh_device, tid)
                del outs
                n = len(per)
                q = max(1, n // 10)
                logger.info(
                    f"MOE EXPERTS SUSTAIN {precision} rows {rows} opts {v}: {n} replays x 20 calls; ms per call "
                    f"first {per[0]:.3f}, first 10 % {sum(per[:q]) / q:.3f}, last 10 % {sum(per[-q:]) / q:.3f}, "
                    f"min {min(per):.3f}, max {max(per):.3f}"
                )
            return
        ref = None
        for v in values:
            set_expert_opts(v)
            # compared after the combine: it reads only the routed rows (the experts write no others)
            out = per_device(layer.combine(run(), index, routing_all))
            if ref is None:
                ref = out
                logger.info(f"MOE EXPERTS {precision} rows {rows} opts {v}: reference")
            else:
                same = torch.equal(out, ref)
                diff = (out.float() - ref.float()).abs().max().item()
                logger.info(f"MOE EXPERTS {precision} rows {rows} opts {v}: bit-identical {same} (max |diff| {diff})")
        times = {v: [] for v in values}
        for _ in range(int(os.environ.get("MOE_EXPERT_ROUNDS", "3"))):
            for v in values:
                set_expert_opts(v)
                times[v].append(traced_ms(mesh_device, run))
        for v in values:
            ts = " ".join(f"{t:.3f}" for t in times[v])
            logger.info(f"MOE EXPERTS {precision} rows {rows} opts {v}: {min(times[v]):.3f} ms min ({ts})")
    finally:
        if saved is None:
            os.environ.pop("MOE_EXPERT_OPTS", None)
        else:
            os.environ["MOE_EXPERT_OPTS"] = saved


@pytest.mark.skipif(not is_blackhole(), reason="the per-core MoE ops are Blackhole-only")
@pytest.mark.parametrize(
    "mesh_device, device_params",
    [pytest.param((4, 8), ring_params_8k_req_exact_devices, id="4x8")],
    indirect=["mesh_device", "device_params"],
)
@pytest.mark.timeout(900)
def test_moe_split_front(mesh_device, device_params):
    layer = Layer(mesh_device, 1024)
    x = layer.x

    def per_device(t):  # [devices, ...]
        return ttnn.to_torch(t, mesh_composer=ttnn.ConcatMeshToTensor(mesh_device, dim=0))

    packed = ops.moe_pack_rows(x)
    x3 = ttnn.reshape(x, [HEADS_PER_DEVICE, layer.rows, D])
    want_routing = per_device(ops.moe_router_packed(x3, layer.gate, layer.bias, TOP_K, route_scale=ROUTE_SCALE))
    want_all = per_device(layer.gather_rows(packed))  # [devices, H, n * d / 32, 32]
    want_packed = per_device(packed)
    for split in range(1, HEADS_PER_DEVICE):
        first, rest = ops.moe_pack_rows_split(x, split)
        got = torch.cat([per_device(first), per_device(rest)], dim=1)
        assert torch.equal(got, want_packed), f"moe_pack_rows_split {split}"
        for workers in (None, 2):
            routing, first_all = layer.router_gather_rows(x, first, workers)
            assert torch.equal(per_device(routing), want_routing), f"routing, split {split}"
            assert torch.equal(per_device(first_all), want_all[:, :split]), f"gathered rows, split {split}"
    routing_tt = ops.moe_router_packed(x3, layer.gate, layer.bias, TOP_K, route_scale=ROUTE_SCALE)
    want_routing_all = per_device(
        layer.gather_rows(ttnn.reshape(routing_tt, [1, HEADS_PER_DEVICE, layer.rows, 3 * TOP_K]))
    )
    for split in range(1, HEADS_PER_DEVICE):
        first, _ = ops.moe_pack_rows_split(x, split)
        for workers in (None, 2):
            for call in range(2):  # a cache hit as well
                routing, first_all, routing_all = layer.router_gather_rows(x, first, workers, True)
                assert torch.equal(per_device(routing), want_routing), f"gather_routing: routing, split {split}"
                assert torch.equal(per_device(first_all), want_all[:, :split]), f"gather_routing: rows, split {split}"
                assert torch.equal(per_device(routing_all), want_routing_all), f"gather_routing: routing all-gather"
            first_only = ops.moe_pack_rows(x, first_heads=split)
            assert torch.equal(per_device(first_only), want_packed[:, :split]), f"pack first heads, split {split}"
            routing, first_all, routing_all, rest = layer.router_gather_rows(x, first_only, workers, True, split)
            assert torch.equal(per_device(rest), want_packed[:, split:]), f"pack_rest_from, split {split}"
            assert torch.equal(per_device(routing_all), want_routing_all), f"pack_rest_from: routing all-gather"
            assert torch.equal(per_device(first_all), want_all[:, :split]), f"pack_rest_from: rows, split {split}"
    # the routing index merged from the senders' ranks and counts: the scan's outputs, bit for bit
    def u32(t):
        return per_device(t).to(torch.int64) & 0xFFFFFFFF

    first, rest = ops.moe_pack_rows_split(x, 1)
    for call in range(2):
        _, _, routing_all, counts_all = layer.router_gather_rows(x, first, 2, True, 0, True)
        scan, _ = layer.index_gather_rows(routing_all, rest)
        merged, _ = layer.index_gather_rows(routing_all, rest, None, counts_all)
        counts, offsets = u32(scan[0]), u32(scan[1])
        for name, a, b in zip(("counts", "offsets", "combine_row_index"), (scan[0], scan[1], scan[3]), (merged[0], merged[1], merged[3])):
            assert torch.equal(u32(a), u32(b)), f"merged index, call {call}: {name}"
        xs, xm = u32(scan[2]), u32(merged[2])
        for dev in range(xs.shape[0]):
            for o, c in zip(offsets[dev].flatten().tolist(), counts[dev].flatten().tolist()):
                assert torch.equal(xs[dev].flatten()[o : o + c], xm[dev].flatten()[o : o + c]), "merged x_row_index"
    ref = layer.to_host(VARIANTS["all"](layer, x)).float()
    for split in range(HEADS_PER_DEVICE + 1):
        for workers in (None, 2):
            out = layer.to_host(layer.layer_split_front(x, split, workers)).float()
            assert torch.equal(out, ref), f"layer, split {split}, {workers} workers a link"
            if 0 < split < HEADS_PER_DEVICE:
                out = layer.to_host(layer.layer_split_front(x, split, workers, gather_routing=True)).float()
                assert torch.equal(out, ref), f"layer with gather_routing, split {split}, {workers} workers a link"
                out = layer.to_host(layer.layer_split_front(x, split, workers, pack_rest=True)).float()
                assert torch.equal(out, ref), f"layer with pack_rest, split {split}, {workers} workers a link"
                out = layer.to_host(layer.layer_split_front(x, split, workers, pack_rest=True, merge_index=True)).float()
                assert torch.equal(out, ref), f"layer with the merged index, split {split}, {workers} workers a link"


@pytest.mark.skipif(not is_blackhole(), reason="the per-core MoE ops are Blackhole-only")
@pytest.mark.skipif(os.environ.get("CI") == "true", reason="Performance test - skip on CI")
@pytest.mark.parametrize("rows", [14528], ids=["rows14528"])
@pytest.mark.parametrize(
    "mesh_device, device_params",
    [pytest.param((4, 8), {**ring_params_8k_req_exact_devices, "trace_region_size": 200_000_000}, id="4x8")],
    indirect=["mesh_device", "device_params"],
)
@pytest.mark.timeout(900)
def test_moe_front_profile(mesh_device, device_params, rows):
    """Untraced calls for a device profile: the split_fuse layer, then the front's ops alone (packed router, the whole
    packed x all-gather)."""
    layer = Layer(mesh_device, rows)
    x3 = ttnn.reshape(layer.x, [HEADS_PER_DEVICE, rows, D])
    x_packed = ops.moe_pack_rows(layer.x)
    for name in ("split_fuse", "split_fuse_ft", "split_fuse_ss", "split_fuse_best"):
        for _ in range(3):
            VARIANTS[name](layer, layer.x)
            ttnn.synchronize_device(mesh_device)
    for _ in range(2):
        ops.moe_router_packed(x3, layer.gate, layer.bias, TOP_K, route_scale=ROUTE_SCALE)
        layer.gather_rows(x_packed)
        ttnn.synchronize_device(mesh_device)


@pytest.mark.skipif(not is_blackhole(), reason="the per-core MoE ops are Blackhole-only")
@pytest.mark.skipif(os.environ.get("CI") == "true", reason="Performance test - skip on CI")
@pytest.mark.parametrize("rows", [14528], ids=["rows14528"])
@pytest.mark.parametrize(
    "mesh_device, device_params",
    [pytest.param((4, 8), {**ring_params_8k_req_exact_devices, "trace_region_size": 200_000_000}, id="4x8")],
    indirect=["mesh_device", "device_params"],
)
@pytest.mark.timeout(900)
def test_moe_front_profile_opts(mesh_device, device_params, rows):
    """Untraced calls for a device profile of the front's switches, in this order (2 calls each): the fused router
    + x[:1] all-gather with MOE_ROUTER_SELECT_OPTS 0 then 3; the index alone with MOE_INDEX_OPTS 0 then 1; the
    experts alone; the experts with x[1:]'s all-gather (moe_experts_all_gather)."""
    layer = Layer(mesh_device, rows)
    x = layer.x
    x_first, x_rest = ops.moe_pack_rows_split(x, 1)
    routing, x_first_all = layer.router_gather_rows(x, x_first, 2)
    routing_all = layer.gather_rows(ttnn.reshape(routing, [1, HEADS_PER_DEVICE, rows, 3 * TOP_K]))
    index, x_rest_all = layer.index_gather_rows(routing_all, x_rest)
    ttnn.synchronize_device(mesh_device)
    for opts in ("0", "3"):
        for _ in range(2):
            with_env({"MOE_ROUTER_SELECT_OPTS": opts}, lambda: layer.router_gather_rows(x, x_first, 2))()
            ttnn.synchronize_device(mesh_device)
    for opts in ("0", "1"):
        for _ in range(2):
            with_env({"MOE_INDEX_OPTS": opts}, lambda: layer.index(routing_all))()
            ttnn.synchronize_device(mesh_device)
    for _ in range(2):
        layer.experts(x_first_all, index, x_tail=x_rest_all)
        ttnn.synchronize_device(mesh_device)
    for _ in range(2):
        layer.experts_gather_rest(x_first_all, index, x_rest)
        ttnn.synchronize_device(mesh_device)


@pytest.mark.skipif(not is_blackhole(), reason="the per-core MoE ops are Blackhole-only")
@pytest.mark.skipif(os.environ.get("CI") == "true", reason="Performance test - skip on CI")
@pytest.mark.parametrize("rows", [14528], ids=["rows14528"])
@pytest.mark.parametrize(
    "mesh_device, device_params",
    [pytest.param((4, 8), {**ring_params_8k_req_exact_devices, "trace_region_size": 200_000_000}, id="4x8")],
    indirect=["mesh_device", "device_params"],
)
@pytest.mark.timeout(900)
def test_x_all_gather_links(mesh_device, device_params, rows):
    """Fabric links per neighbour pair on each mesh axis, and the packed x all-gather's time and rate per
    link-direction for 1-4 links and 2-8 workers a link."""
    shape = tuple(mesh_device.shape)
    for axis in (0, 1):
        counts = []
        for row in range(shape[0]):
            for col in range(shape[1]):
                src = [row, col]
                dst = list(src)
                dst[axis] = (dst[axis] + 1) % shape[axis]
                try:
                    a = mesh_device.get_fabric_node_id(ttnn.MeshCoordinate(src))
                    b = mesh_device.get_fabric_node_id(ttnn.MeshCoordinate(dst))
                    counts.append(len(ttnn.get_forwarding_link_indices(mesh_device, a, b)))
                except RuntimeError as e:
                    counts.append(f"err {str(e).splitlines()[0][:60]}")
        logger.info(f"MOE LINKS axis {axis}: forwarding links to the next device, per device: {counts}")
    try:
        logger.info(f"MOE LINKS max fabric payload {ttnn.get_tt_fabric_max_payload_size_bytes()} B")
    except Exception as e:  # noqa: BLE001
        logger.info(f"MOE LINKS payload query failed: {e}")
    layer = Layer(mesh_device, rows)
    x_packed = ops.moe_pack_rows(layer.x)
    ring = shape[RING_AXIS]
    per_dev = HEADS_PER_DEVICE * rows * D * 2
    for links in (1, 2, 3, 4):
        try:
            ccl = CCLManager(mesh_device=mesh_device, num_links=links, topology=ttnn.Topology.Ring)
        except RuntimeError as e:
            logger.info(f"MOE AG links {links}: no manager ({str(e).splitlines()[0][:100]})")
            continue
        for w in (2, 3, 4, 6, 8):
            try:
                ms = traced_ms(
                    mesh_device,
                    lambda: ccl.all_gather(
                        x_packed, dim=2, mesh_axis=RING_AXIS, use_hyperparams=True, num_workers_per_link=w
                    ),
                )
            except RuntimeError as e:
                logger.info(f"MOE AG links {links} workers {w}: not run ({str(e).splitlines()[0][:120]})")
                continue
            per_link_dir = per_dev * (ring - 1) / (2 * links)
            logger.info(
                f"MOE AG links {links} workers {w}: {ms:.3f} ms, {per_link_dir / 1e6:.1f} MB per link-direction, "
                f"{per_link_dir / ms / 1e6:.1f} GB/s per link-direction"
            )


@pytest.mark.skipif(os.environ.get("CI") == "true", reason="Performance test - skip on CI")
@pytest.mark.parametrize(
    "mesh_device, device_params",
    [pytest.param((4, 8), ring_params_8k_req_exact_devices, id="4x8")],
    indirect=["mesh_device", "device_params"],
)
@pytest.mark.timeout(900)
def test_moe_combine_profile(mesh_device, device_params):
    """The plain combine at 14528 rows, twice (run under the device profiler: kernel zones CR-*, CC-*, CW-*)."""
    layer = Layer(mesh_device, 14528)
    x3 = ttnn.reshape(layer.x, [HEADS_PER_DEVICE, layer.rows, D])
    routing = ops.moe_router_packed(x3, layer.gate, layer.bias, TOP_K, route_scale=ROUTE_SCALE)
    routing_all = layer.gather_rows(ttnn.reshape(routing, [1, HEADS_PER_DEVICE, layer.rows, 3 * TOP_K]))
    index, x_all = layer.index_gather_rows(routing_all, ops.moe_pack_rows(layer.x))
    y = layer.experts(x_all, index)
    for _ in range(2):
        layer.combine(y, index, routing_all)
        ttnn.synchronize_device(mesh_device)
    ttnn.ReadDeviceProfiler(mesh_device)
    logger.info("PROFILED combine")


@pytest.mark.parametrize("workers", [None, 3], ids=["workers_default", "workers3"])
@pytest.mark.parametrize("rows", [512, 7264], ids=["rows512", "rows7264"])
@pytest.mark.parametrize(
    "mesh_device, device_params",
    [pytest.param((4, 8), {**ring_params_8k_req_exact_devices, "trace_region_size": 200_000_000}, id="4x8")],
    indirect=["mesh_device", "device_params"],
)
@pytest.mark.timeout(900)
def test_moe_combine_reduce_scatter(mesh_device, device_params, rows, workers):
    """Fused combine + reduce-scatter matches the unfused ops bit for bit, eager and traced."""
    layer = Layer(mesh_device, rows)
    kwargs = {} if workers is None else {"num_workers_per_link": workers}
    x3 = ttnn.reshape(layer.x, [HEADS_PER_DEVICE, rows, D])
    routing = ops.moe_router_packed(x3, layer.gate, layer.bias, TOP_K, route_scale=ROUTE_SCALE)
    routing_all = layer.gather_rows(ttnn.reshape(routing, [1, HEADS_PER_DEVICE, rows, 3 * TOP_K]))
    x_packed = ops.moe_pack_rows(layer.x)

    def front():
        index, x_all = layer.index_gather_rows(routing_all, x_packed)
        y = layer.experts(x_all, index)
        for t in (x_all, *index[:3]):
            ttnn.deallocate(t)
        return y, index

    y, index = front()
    want = layer.to_host(layer.reduce_scatter(layer.combine(y, index, routing_all))).float()
    assert torch.isfinite(want).all()
    heads_total, ring = want.shape[1], mesh_device.shape[RING_AXIS]
    chunk = rows  # rows per (head, ring position) in the gathered output

    def blocks_differing(got):
        bad = []
        for h in range(heads_total):
            for p in range(ring):
                g = got[0, h, p * chunk : (p + 1) * chunk]
                w = want[0, h, p * chunk : (p + 1) * chunk]
                if not torch.equal(g, w):
                    bad.append(f"head {h} ring {p}: max |diff| {(g - w).abs().max().item():.3g}")
        return bad

    def tail(y, index, sems=None):
        out = layer.combine_reduce_scatter(y, index, routing_all, sems=sems, **kwargs)
        for t in (y, index[3]):
            ttnn.deallocate(t)
        return out

    def run(label, calls, sems=None):
        outs = [tail(*front(), sems=sems) for _ in range(calls)]  # no host sync in between
        failures = []
        for c, out in enumerate(outs):
            bad = blocks_differing(layer.to_host(out).float())
            logger.info(f"rows {rows} {label} call {c}: {len(bad)} of {heads_total * ring} (head, ring) blocks differ")
            for b in bad[:8]:
                logger.info(f"  {b}")
            if bad:
                failures.append(f"{label} call {c}: {len(bad)} blocks")
        return failures

    failures = run("eager", 4)

    # the same inside a trace: experts then the fused op, twice per trace, the trace replayed back to back
    ttnn.synchronize_device(mesh_device)
    tid = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    traced = [tail(*front()) for _ in range(2)]
    ttnn.end_trace_capture(mesh_device, tid, cq_id=0)
    for r in range(3):
        ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=False)
    ttnn.synchronize_device(mesh_device)
    for c, out in enumerate(traced):
        bad = blocks_differing(layer.to_host(out).float())
        logger.info(f"rows {rows} traced call {c}: {len(bad)} of {heads_total * ring} (head, ring) blocks differ")
        for b in bad[:8]:
            logger.info(f"  {b}")
        if bad:
            failures.append(f"traced call {c}: {len(bad)} blocks")
    ttnn.release_trace(mesh_device, tid)

    if os.environ.get("MOE_FUSED_SHARED_SEMS"):
        shared = run(
            "shared CCLManager semaphores",
            4,
            sems=(layer.ccl.get_rs_ping_pong_semaphore(RING_AXIS), layer.ccl.get_barrier_semaphore(RING_AXIS)),
        )
        logger.info(f"MOE FUSED shared semaphores (diagnostic): {shared or 'bit-identical'}")
    assert not failures, failures
