# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Time of a whole multi-head routed MoE layer on a 4x8 Blackhole Galaxy, built from the per-core MoE op family.

Mesh: heads over axis 0 (3 heads of 256 experts per device), token rows over axis 1 (a ring of 8; each device holds
32 experts per head and, for ring balancing, its predecessor's 32). Per call every device routes its own rows,
all-gathers the rows and the routing over the ring, builds the routing index, runs its experts, combines each row's
routed outputs and reduce-scatters the result over the ring. Times: the whole layer and each stage, traced (no host
dispatch in the time). Variants run in one process, and their outputs are compared with the first one's.
"""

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

ops = ttnn.experimental.deepseek_prefill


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
    """Device inputs and weights of one layer (random, seeded); `rows` token rows per device."""

    def __init__(self, mesh_device, rows, seed=7):
        self.mesh = mesh_device
        self.ring = mesh_device.shape[RING_AXIS]
        self.rows, self.n = rows, rows * self.ring
        hl, self.g_local = HEADS_PER_DEVICE, HEADS_PER_DEVICE * 2 * (EXPERTS // self.ring)
        self.num_experts = hl * EXPERTS
        self.ccl = CCLManager(mesh_device=mesh_device, num_links=2, topology=ttnn.Topology.Ring)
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
        self.compute = ttnn.init_device_compute_kernel_config(
            mesh_device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi2,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )

    # ---- stages of the baseline layer

    def route(self, x):
        return ops.moe_router(
            ttnn.reshape(x, [HEADS_PER_DEVICE, self.rows, D]), self.gate, self.bias, TOP_K, route_scale=ROUTE_SCALE
        )

    def gather_rows(self, x):
        return self.ccl.all_gather(x, dim=2, mesh_axis=RING_AXIS, use_hyperparams=True)

    def gather_routing(self, t):
        """[H, rows, k] row-major -> [H * n, k] in ring order (gathered as pages of 16 rows: the gather needs
        DRAM-aligned pages)."""
        t = ttnn.reshape(t, [1, HEADS_PER_DEVICE, self.rows // 16, 16 * TOP_K])
        t = self.ccl.all_gather(t, dim=2, mesh_axis=RING_AXIS, use_hyperparams=True)
        return ttnn.reshape(t, [HEADS_PER_DEVICE * self.n, TOP_K])

    def index(self, ids_all):
        return ops.moe_routing_index(
            ids_all, self.table, self.num_experts, ring_size=self.ring, experts_per_device=EXPERTS // self.ring
        )

    def untilize(self, x_all):
        return ttnn.to_layout(ttnn.reshape(x_all, [HEADS_PER_DEVICE * self.n, D]), ttnn.ROW_MAJOR_LAYOUT)

    def experts(self, x_rows, index):
        counts, offsets, x_row_index, _ = index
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
        )

    def combine(self, y, index, w_all):
        return ops.moe_routed_combine([y], index[3], w_all, dtype=ttnn.bfloat16)

    def reduce_scatter(self, combined):
        return self.ccl.reduce_scatter(
            ttnn.reshape(combined, [1, HEADS_PER_DEVICE, self.n, D]), dim=2, mesh_axis=RING_AXIS
        )

    def index_gather_rows(self, ids_all, x):
        """The routing index while x is all-gathered over the ring (one program)."""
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
            **self.ccl.get_ag_hyperparams(x.shape),
        )
        return index, x_all

    def combine_reduce_scatter(self, y, index, w_all, num_batches=HEADS_PER_DEVICE, **rs):
        """The combine and the reduce-scatter in one program, a batch (head) at a time (rs: reduce-scatter
        settings over the CCL manager's)."""
        ccl = self.ccl
        out = ops.moe_routed_combine_reduce_scatter(
            [y],
            index[3],
            w_all,
            RING_AXIS,
            ccl.get_rs_ping_pong_semaphore(RING_AXIS),
            barrier_semaphore=ccl.get_barrier_semaphore(RING_AXIS),
            num_links=ccl.num_links,
            topology=ccl.topology,
            num_batches=num_batches,
            **{**ccl.get_rs_hyperparams(None), **rs},
        )
        return ttnn.reshape(out, [1, HEADS_PER_DEVICE, self.rows, D])

    def layer(self, x, pack_x=False, pack_routing=False, overlap=False, fuse_back=0, **back):
        """pack_x: x's rows packed into tile pages before the all-gather (the experts read them, no untilize);
        pack_routing: the routing as one tile tensor (tile all-gather); overlap: the routing index while x travels;
        fuse_back: the combine and the reduce-scatter in one program, in that many batches of rows.
        """
        x_moved = ops.moe_pack_rows(x) if pack_x else x
        if pack_routing:
            routing = ops.moe_router_packed(
                ttnn.reshape(x, [HEADS_PER_DEVICE, self.rows, D]), self.gate, self.bias, TOP_K, route_scale=ROUTE_SCALE
            )
            routing = self.gather_rows(ttnn.reshape(routing, [1, HEADS_PER_DEVICE, self.rows, 2 * TOP_K]))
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
            return self.combine_reduce_scatter(y, index, w_all, fuse_back, **back)
        return self.reduce_scatter(self.combine(y, index, w_all))

    def stage_times(self):
        """Each baseline stage alone, traced, on the outputs of the stages before it."""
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
        """The stages the optimised layer changes, each alone, traced."""
        x = self.x
        x_packed = ops.moe_pack_rows(x)
        x3 = ttnn.reshape(x, [HEADS_PER_DEVICE, self.rows, D])
        routing = ops.moe_router_packed(x3, self.gate, self.bias, TOP_K, route_scale=ROUTE_SCALE)
        routing4 = ttnn.reshape(routing, [1, HEADS_PER_DEVICE, self.rows, 2 * TOP_K])
        routing_all = self.gather_rows(routing4)
        index, x_all = self.index_gather_rows(routing_all, x_packed)
        y = self.experts(x_all, index)
        t = lambda fn: traced_ms(self.mesh, fn)  # noqa: E731
        return {
            "pack x": t(lambda: ops.moe_pack_rows(x)),
            "packed router": t(lambda: ops.moe_router_packed(x3, self.gate, self.bias, TOP_K, route_scale=ROUTE_SCALE)),
            "packed routing all-gather": t(lambda: self.gather_rows(routing4)),
            "packed x all-gather": t(lambda: self.gather_rows(x_packed)),
            "index (packed routing)": t(lambda: self.index(routing_all)),
            "index + x all-gather": t(lambda: self.index_gather_rows(routing_all, x_packed)),
            "experts (packed x)": t(lambda: self.experts(x_all, index)),
            "combine (packed routing)": t(lambda: self.combine(y, index, routing_all)),
            "combine, then reduce-scatter": t(lambda: self.reduce_scatter(self.combine(y, index, routing_all))),
            "combine + reduce-scatter (one program, 3 batches)": t(
                lambda: self.combine_reduce_scatter(y, index, routing_all)
            ),
        }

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
    "fuse_back": lambda layer, x: layer.layer(x, pack_x=True, pack_routing=True, overlap=True, fuse_back=3),
    # reduce-scatter settings of the fused back end
    **{
        f"rs_workers{w}": (
            lambda w: lambda layer, x: layer.layer(
                x, pack_x=True, pack_routing=True, overlap=True, fuse_back=3, num_workers_per_link=w
            )
        )(w)
        for w in (3, 4, 5, 6)
    },
    "rs_workers4_sync4": lambda layer, x: layer.layer(
        x, pack_x=True, pack_routing=True, overlap=True, fuse_back=3, num_workers_per_link=4, chunks_per_sync=4
    ),
}


def pcc_rmse(got, want):
    got, want = got.flatten().double(), want.flatten().double()
    pcc = torch.corrcoef(torch.stack([got, want]))[0, 1].item()
    return pcc, ((got - want).pow(2).mean().sqrt() / want.std()).item()


@pytest.mark.skipif(not is_blackhole(), reason="the per-core MoE ops are Blackhole-only")
@pytest.mark.parametrize(
    "variants",
    [
        "base",
        "base,pack_x,overlap,pack_routing,all,fuse_back",
        "base,fuse_back",
        "fuse_back,rs_workers3,rs_workers4,rs_workers5,rs_workers6,rs_workers4_sync4",
        "fuse_back,rs_workers3",
        "base,all",
    ],
    ids=["baseline_stages", "variants", "opt", "rs_sweep", "prod", "sep"],
)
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
    ref = None
    for name in names:
        fn = VARIANTS[name]
        try:
            out = layer.to_host(fn(layer, layer.x)).float()
        except RuntimeError as e:  # a setting the mesh does not support (e.g. more links than it has)
            logger.warning(f"MOE LAYER {name}: not run ({str(e).splitlines()[0]})")
            continue
        if os.environ.get("MOE_LAYER_DUMP") and name == names[-1] and name in ("fuse_back", "all"):  # compared across builds
            torch.save(out.bfloat16(), os.environ["MOE_LAYER_DUMP"])
        if ref is None:
            ref = out
            msg = "reference"
        else:
            pcc, rmse = pcc_rmse(out, ref)
            exact = torch.equal(out, ref)
            msg = f"vs {names[0]}: PCC {pcc:.7f}, RMSE/std {rmse:.4%}, bit-identical {exact}"
        ms = traced_ms(mesh_device, lambda: fn(layer, layer.x))
        logger.info(f"MOE LAYER {name}: {ms:.3f} ms per layer ({msg})")
    if variants.startswith("fuse_back,"):
        return
    stages = layer.stage_times() if variants == "base" else layer.opt_stage_times()
    if stages:
        for k, v in stages.items():
            logger.info(f"MOE STAGE {k}: {v if isinstance(v, str) else f'{v:.3f} ms'}")


@pytest.mark.skipif(not is_blackhole(), reason="the per-core MoE ops are Blackhole-only")
@pytest.mark.parametrize("rows", [512, 7264], ids=["rows512", "rows7264"])
@pytest.mark.parametrize(
    "mesh_device, device_params",
    [pytest.param((4, 8), {**ring_params_8k_req_exact_devices, "trace_region_size": 200_000_000}, id="4x8")],
    indirect=["mesh_device", "device_params"],
)
@pytest.mark.timeout(900)
def test_moe_combine_reduce_scatter(mesh_device, device_params, rows):
    """moe_routed_combine_reduce_scatter (a batch per head) against moe_routed_combine, then the reduce-scatter, on
    the layer's routed rows: bit for bit on every head and ring position, called straight after the experts (no host
    sync) with their inputs freed, as a model calls it, several times."""
    layer = Layer(mesh_device, rows)
    x3 = ttnn.reshape(layer.x, [HEADS_PER_DEVICE, rows, D])
    routing = ops.moe_router_packed(x3, layer.gate, layer.bias, TOP_K, route_scale=ROUTE_SCALE)
    routing_all = layer.gather_rows(ttnn.reshape(routing, [1, HEADS_PER_DEVICE, rows, 2 * TOP_K]))

    def front():
        index, x_all = layer.index_gather_rows(routing_all, ops.moe_pack_rows(layer.x))
        y = layer.experts(x_all, index)
        for t in (x_all, *index[:3]):
            ttnn.deallocate(t)
        return y, index[3]

    y, cri = front()
    want = layer.to_host(layer.reduce_scatter(ops.moe_routed_combine([y], cri, routing_all, dtype=ttnn.bfloat16)))
    want = want.float()
    assert torch.isfinite(want).all()
    heads_total, ring = want.shape[1], mesh_device.shape[RING_AXIS]
    own_barrier = ttnn.create_global_semaphore(mesh_device, layer.ccl.ccl_cores, 0)
    tails = {
        "fused": lambda y, cri: layer.combine_reduce_scatter(y, (None, None, None, cri), routing_all),
        "separate": lambda y, cri: layer.reduce_scatter(
            ops.moe_routed_combine([y], cri, routing_all, dtype=ttnn.bfloat16)
        ),
        "fused_own_barrier": lambda y, cri: ttnn.reshape(
            ops.moe_routed_combine_reduce_scatter(
                [y],
                cri,
                routing_all,
                RING_AXIS,
                layer.ccl.get_rs_ping_pong_semaphore(RING_AXIS),
                barrier_semaphore=own_barrier,
                num_links=layer.ccl.num_links,
                topology=layer.ccl.topology,
                num_batches=HEADS_PER_DEVICE,
                **layer.ccl.get_rs_hyperparams(None),
            ),
            [1, HEADS_PER_DEVICE, rows, D],
        ),
    }
    failures = []
    for call in range(6):
        name = list(tails)[call % len(tails)]
        y, cri = front()
        out = tails[name](y, cri)
        for t in (y, cri):
            ttnn.deallocate(t)
        got = layer.to_host(out).float()
        bad = []
        for h in range(heads_total):
            for p in range(ring):
                g = got[0, h, p * rows : (p + 1) * rows]
                w = want[0, h, p * rows : (p + 1) * rows]
                if not torch.equal(g, w):
                    bad.append(f"head {h} ring {p}: max |diff| {(g - w).abs().max().item():.3g}")
        logger.info(f"rows {rows} call {call} {name}: {len(bad)} of {heads_total * ring} (head, ring) blocks differ")
        for b in bad[:8]:
            logger.info(f"  {b}")
        if bad:
            failures.append(f"call {call} {name}: {len(bad)} blocks")
    assert not failures, failures
