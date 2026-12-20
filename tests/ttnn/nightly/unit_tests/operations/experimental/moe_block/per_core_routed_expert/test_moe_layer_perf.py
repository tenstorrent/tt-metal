# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""MAGI-2's multi-head routed MoE layer on a 4x8 Blackhole Galaxy: the fused ops against the unfused ones, and its
time (traced)."""

import os
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.tt_dit.parallel.manager import CCLManager
from models.tt_dit.utils.test import ring_params_8k_req_exact_devices
from tt_py_test_utils_common.utility_functions import is_blackhole

pytestmark = pytest.mark.skipif(not is_blackhole(), reason="the per-core MoE ops are Blackhole-only")

HEAD_AXIS, RING_AXIS = 0, 1
HEADS_PER_DEVICE, EXPERTS, TOP_K, D, HIDDEN, BLOCK = 3, 256, 6, 256, 1280, 128
ROUTE_SCALE = 4.9
# heads of x gathered with the router scores (the rest with the routing index); MOE_SPLIT for studies
SPLIT = int(os.environ.get("MOE_SPLIT", "1"))

ops = ttnn.experimental.moe_block
GALAXY = [pytest.param((4, 8), {**ring_params_8k_req_exact_devices, "trace_region_size": 200_000_000}, id="4x8")]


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
    """MAGI-2's routed experts (models/tt_dit/models/transformers/magi2/moe_magi2.py): per device 3 heads x (32 own +
    32 ring-predecessor) experts, ring balancing over the 8 devices of a row."""

    def __init__(self, mesh_device, rows, weight_dtype=ttnn.bfloat16, seed=7):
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
        x = torch.randn(1, hl * mesh_device.shape[HEAD_AXIS], self.n, D, generator=gen).bfloat16()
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
        # MOE_ROUTING_SKEW: a popular eighth of each head's experts (bias + skew; MAGI-2's routing is uneven)
        bias[:, :, : EXPERTS // 8] += float(os.environ.get("MOE_ROUTING_SKEW", "0"))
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
            w = ttnn.rand(shape, mesh_device, dtype=ttnn.bfloat16, low=-a, high=a, seed=seed)
            return w if weight_dtype == ttnn.bfloat16 else ttnn.typecast(w, weight_dtype)

        g = self.g_local
        self.w_gate = weight([g, HIDDEN // BLOCK, D, BLOCK], D, 1)
        self.w_up = weight([g, HIDDEN // BLOCK, D, BLOCK], D, 2)
        self.w_down = weight([g, HIDDEN, D], HIDDEN, 3)
        # MAGI-2's low-precision configuration: LoFi with bfloat8_b weights
        self.compute = ttnn.init_device_compute_kernel_config(
            mesh_device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi2 if weight_dtype == ttnn.bfloat16 else ttnn.MathFidelity.LoFi,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )

    def gather(self, t, **hyper):
        return self.ccl.all_gather(t, dim=2, mesh_axis=RING_AXIS, use_hyperparams=True, **hyper)

    def ag_args(self, rows):
        return dict(
            dim=2,
            cluster_axis=RING_AXIS,
            multi_device_global_semaphore=self.ccl.get_ag_ping_pong_semaphore(RING_AXIS),
            barrier_semaphore=self.ccl.get_barrier_semaphore(RING_AXIS),
            num_links=self.ccl.num_links,
            topology=self.ccl.topology,
            **self.ccl.get_ag_hyperparams(rows.shape),
        )

    def experts(self, x_all, index, x_tail=None):
        counts, offsets, x_row_index, _ = index
        y = ops.per_core_routed_expert_moe(
            x_all,
            offsets,
            counts,
            self.table,
            self.w_gate,
            self.w_up,
            self.w_down,
            self.n,
            x_row_index=x_row_index,
            compute_kernel_config=self.compute,
            activation=ttnn.RoutedExpertActivation.SwiGluOai,
            dispatched_buffer_tail=x_tail,
        )
        for t in (x_all, counts, offsets, x_row_index, *([x_tail] if x_tail is not None else [])):
            ttnn.deallocate(t)
        return y

    def fused(self, x, l1_handover=True, pair_lists=True):
        """MAGI-2's forward: a third of x gathered with the router scores, the rest with the routing index; the
        combine and the reduce-scatter in one program (l1_handover: the combine's rows to the reduce-scatter through
        L1, else through DRAM)."""
        x3 = ttnn.reshape(x, [HEADS_PER_DEVICE, self.rows, D])
        x_a, x_b = ops.moe_pack_rows_split(x, SPLIT)
        args = {**self.ag_args(x_a), "num_workers_per_link": 2}
        routing, x_a_all = ops.moe_router_all_gather(
            x3, self.gate, self.bias, TOP_K, x_a, route_scale=ROUTE_SCALE, **args
        )
        ttnn.deallocate(x_a)
        routing_all = self.gather(ttnn.reshape(routing, [1, HEADS_PER_DEVICE, self.rows, 3 * TOP_K]))
        *index, x_b_all = ops.moe_routing_index_all_gather(
            routing_all,
            self.table,
            self.num_experts,
            x_b,
            ring_size=self.ring,
            experts_per_device=EXPERTS // self.ring,
            **self.ag_args(x_b),
        )
        ttnn.deallocate(x_b)
        y = self.experts(x_a_all, index, x_tail=x_b_all)
        out = ops.moe_routed_combine_reduce_scatter(
            y,
            index[3],
            routing_all,
            RING_AXIS,
            self.fused_sems,
            self.fused_barrier,
            num_links=self.ccl.num_links,
            topology=self.ccl.reduce_scatter_topology,
            num_batches=HEADS_PER_DEVICE,
            dtype=ttnn.bfloat16,
            l1_handover=l1_handover,
            pair_lists=pair_lists,
        )
        for t in (y, index[3], routing_all):
            ttnn.deallocate(t)
        return ttnn.reshape(out, [1, HEADS_PER_DEVICE, self.n // self.ring, D])

    def unfused(self, x):
        """The same layer from the unfused ops and the CCLs."""
        routing = ops.moe_router(
            ttnn.reshape(x, [HEADS_PER_DEVICE, self.rows, D]), self.gate, self.bias, TOP_K, route_scale=ROUTE_SCALE
        )
        routing_all = self.gather(ttnn.reshape(routing, [1, HEADS_PER_DEVICE, self.rows, 3 * TOP_K]))
        index = ops.moe_routing_index(
            routing_all, self.table, self.num_experts, ring_size=self.ring, experts_per_device=EXPERTS // self.ring
        )
        y = self.experts(self.gather(ops.moe_pack_rows(x)), index)
        combined = ops.moe_routed_combine(y, index[3], routing_all, dtype=ttnn.bfloat16)
        return ttnn.reduce_scatter(
            ttnn.reshape(combined, [1, HEADS_PER_DEVICE, self.n, D]),
            2,
            cluster_axis=RING_AXIS,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            num_links=self.ccl.num_links,
            topology=self.ccl.reduce_scatter_topology,
        )

    def to_host(self, out):
        dims = [None, None]
        dims[HEAD_AXIS], dims[RING_AXIS] = 1, 2
        return ttnn.to_torch(
            out, mesh_composer=ttnn.ConcatMesh2dToTensor(self.mesh, mesh_shape=tuple(self.mesh.shape), dims=dims)
        ).float()


@pytest.mark.parametrize("rows", [512, 7264], ids=["rows512", "rows7264"])
@pytest.mark.parametrize("mesh_device, device_params", GALAXY, indirect=["mesh_device", "device_params"])
@pytest.mark.timeout(900)
def test_moe_layer_fused(mesh_device, device_params, rows):
    """The fused layer matches the unfused ops bit for bit: calls back to back (no host sync in between), and
    replayed in a trace."""
    layer = Layer(mesh_device, rows)
    want = layer.to_host(layer.unfused(layer.x))
    assert torch.isfinite(want).all()
    failures = []
    outs = [layer.fused(layer.x) for _ in range(4)]
    for c, out in enumerate(outs):
        if not torch.equal(layer.to_host(out), want):
            failures.append(f"eager call {c}")
    ttnn.synchronize_device(mesh_device)
    tid = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    traced = [layer.fused(layer.x) for _ in range(2)]
    ttnn.end_trace_capture(mesh_device, tid, cq_id=0)
    for _ in range(3):
        ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=False)
    ttnn.synchronize_device(mesh_device)
    for c, out in enumerate(traced):
        if not torch.equal(layer.to_host(out), want):
            failures.append(f"traced call {c}")
    ttnn.release_trace(mesh_device, tid)
    logger.info(f"rows {rows}: fused vs unfused differences: {failures or 'none'}")
    assert not failures, failures


@pytest.mark.parametrize("rows", [512, 7264], ids=["rows512", "rows7264"])
@pytest.mark.parametrize("mesh_device, device_params", GALAXY, indirect=["mesh_device", "device_params"])
@pytest.mark.timeout(900)
def test_moe_layer_fused_l1_handover(mesh_device, device_params, rows):
    """The reduce-scatter's L1 input (reduce_scatter_minimal_async's input_staging, fed by the combine) and the
    DRAM hand-over give the unfused ops' result bit for bit, alternating calls (each program from the cache)."""
    layer = Layer(mesh_device, rows)
    want = layer.to_host(layer.unfused(layer.x))
    failures = []
    for c, l1 in enumerate([True, False, True, False]):
        if not torch.equal(layer.to_host(layer.fused(layer.x, l1_handover=l1)), want):
            failures.append(f"call {c} l1_handover={l1}")
    logger.info(f"rows {rows}: L1 / DRAM hand-over vs unfused differences: {failures or 'none'}")
    assert not failures, failures


@pytest.mark.skipif(os.environ.get("CI") == "true", reason="Performance test - skip on CI")
@pytest.mark.parametrize("weight_dtype", [ttnn.bfloat16, ttnn.bfloat8_b], ids=["bf16", "bf8"])
# (7264 rows a device: one CFG sequence; 14528: MAGI-2's preview pass, both CFG sequences in one set of rows)
@pytest.mark.parametrize("rows", [7264, 14528], ids=["rows7264", "rows14528"])
@pytest.mark.parametrize("mesh_device, device_params", GALAXY, indirect=["mesh_device", "device_params"])
@pytest.mark.timeout(900)
def test_moe_layer_perf(mesh_device, device_params, rows, weight_dtype):
    layer = Layer(mesh_device, rows, weight_dtype)
    if os.environ.get("MOE_LAYER_EAGER"):  # device-profiler runs: plain calls, no trace
        for _ in range(3):
            layer.fused(layer.x)
            ttnn.synchronize_device(mesh_device)
        return
    for l1 in (False, True):
        ms = traced_ms(mesh_device, lambda: layer.fused(layer.x, l1_handover=l1))
        logger.info(f"MOE LAYER rows {rows} {weight_dtype} l1_handover={l1}: {ms:.3f} ms per layer")


@pytest.mark.skipif(os.environ.get("CI") == "true", reason="Performance test - skip on CI")
@pytest.mark.parametrize("rows", [14528], ids=["rows14528"])
@pytest.mark.parametrize("mesh_device, device_params", GALAXY, indirect=["mesh_device", "device_params"])
@pytest.mark.timeout(900)
def test_moe_back_perf(mesh_device, device_params, rows):
    """The layer's back alone (traced): the combine, and the combine fused with the reduce-scatter, on one call's
    expert outputs; with a checksum of each output to compare code versions."""
    import hashlib

    layer = Layer(mesh_device, rows)
    x = layer.x
    x3 = ttnn.reshape(x, [HEADS_PER_DEVICE, layer.rows, D])
    x_a, x_b = ops.moe_pack_rows_split(x, SPLIT)
    routing, x_a_all = ops.moe_router_all_gather(
        x3, layer.gate, layer.bias, TOP_K, x_a, route_scale=ROUTE_SCALE, **{**layer.ag_args(x_a), "num_workers_per_link": 2}
    )
    routing_all = layer.gather(ttnn.reshape(routing, [1, HEADS_PER_DEVICE, layer.rows, 3 * TOP_K]))
    *index, x_b_all = ops.moe_routing_index_all_gather(
        routing_all,
        layer.table,
        layer.num_experts,
        x_b,
        ring_size=layer.ring,
        experts_per_device=EXPERTS // layer.ring,
        **layer.ag_args(x_b),
    )
    cri = index[3]
    y = layer.experts(x_a_all, index, x_tail=x_b_all)

    def combine(pair_lists=False, grid_rows=0):
        return ops.moe_routed_combine(
            y, cri, routing_all, dtype=ttnn.bfloat16, pair_lists=pair_lists, grid_rows=grid_rows
        )

    def back(l1_handover=True, pair_lists=False):
        return ops.moe_routed_combine_reduce_scatter(
            y,
            cri,
            routing_all,
            RING_AXIS,
            layer.fused_sems,
            layer.fused_barrier,
            num_links=layer.ccl.num_links,
            topology=layer.ccl.reduce_scatter_topology,
            num_batches=HEADS_PER_DEVICE,
            dtype=ttnn.bfloat16,
            l1_handover=l1_handover,
            pair_lists=pair_lists,
        )

    def digest(t):
        host = ttnn.to_torch(t, mesh_composer=ttnn.ConcatMeshToTensor(mesh_device, dim=0))
        return hashlib.sha1(host.view(torch.int16).numpy().tobytes()).hexdigest()[:16]

    if os.environ.get("MOE_BACK_EAGER"):  # device-profiler runs: plain calls, no trace
        for fn in (combine, back, combine, back):
            fn()
            ttnn.synchronize_device(mesh_device)
        return
    sums = {"combine": digest(combine()), "combine_lists": digest(combine(True)), "back": digest(back(False)),
            "back_l1": digest(back(True)), "back_lists": digest(back(True, True))}  # fmt: skip
    ms_c = traced_ms(mesh_device, combine)
    ms_c_lists = traced_ms(mesh_device, lambda: combine(True))
    # on one and two grid rows: the per-core cost (core-ms) with and without the pair lists
    for gr in (1, 2):
        ms_plain, ms_lists = (traced_ms(mesh_device, lambda pl=pl: combine(pl, gr)) for pl in (False, True))
        cores = gr * mesh_device.compute_with_storage_grid_size().x
        logger.info(
            f"MOE COMBINE {cores} cores: {ms_plain:.3f} ms ({ms_plain * cores:.0f} core-ms), with pair lists "
            f"{ms_lists:.3f} ms ({ms_lists * cores:.0f} core-ms)"
        )
    ms_b = traced_ms(mesh_device, lambda: back(False))
    ms_l1 = traced_ms(mesh_device, lambda: back(True))
    ms_lists = traced_ms(mesh_device, lambda: back(True, True))
    ms_lists_dram = traced_ms(mesh_device, lambda: back(False, True))
    logger.info(
        f"MOE STAGE rows {rows}: combine {ms_c:.3f} ms ({ms_c_lists:.3f} ms with pair lists), combine+RS {ms_b:.3f} ms (DRAM hand-over), "
        f"{ms_l1:.3f} ms (L1 hand-over), {ms_lists:.3f} ms (L1, pair lists), {ms_lists_dram:.3f} ms (DRAM, pair "
        f"lists); checksums combine {sums['combine']} back {sums['back']} back_l1 {sums['back_l1']} back_lists "
        f"{sums['back_lists']}"
    )
    assert sums["combine"] == sums["combine_lists"] and sums["back"] == sums["back_l1"] == sums["back_lists"]
