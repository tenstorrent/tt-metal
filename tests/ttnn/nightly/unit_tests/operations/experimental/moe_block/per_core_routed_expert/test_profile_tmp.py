# TEMPORARY (never commit): what bounds the MoE layer's reduce-scatter.
import os
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.tt_dit.parallel.manager import CCLManager
from models.tt_dit.utils.test import ring_params_8k_req_exact_devices, ring_params_4k_req_exact_devices


def traced_ms(mesh_device, fn, reps=3, runs=5):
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


@pytest.mark.parametrize("rows", [7264, 14528], ids=["rows7264", "rows14528"])
@pytest.mark.parametrize(
    "mesh_device, device_params",
    [pytest.param((4, 8), {**ring_params_8k_req_exact_devices, "trace_region_size": 200_000_000}, id="4x8"),
     pytest.param((4, 8), {**ring_params_4k_req_exact_devices, "trace_region_size": 200_000_000}, id="4x8_4k")],
    indirect=["mesh_device", "device_params"],
)
@pytest.mark.timeout(900)
def test_rs_bound(mesh_device, device_params, rows):
    ccl = CCLManager(mesh_device=mesh_device, num_links=2, topology=ttnn.Topology.Ring)
    n = rows * 8
    dram = ttnn.DRAM_MEMORY_CONFIG
    rep = ttnn.ReplicateTensorToMesh(mesh_device)
    x = ttnn.from_torch(torch.randn(1, 3, n, 256).bfloat16(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                        device=mesh_device, memory_config=dram, mesh_mapper=rep)
    xs = ttnn.from_torch(torch.randn(1, 3, rows, 256).bfloat16(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                         device=mesh_device, memory_config=dram, mesh_mapper=rep)
    mb = 3 * n * 256 * 2 / 1e6
    fp32 = ttnn.init_device_compute_kernel_config(mesh_device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4,
                                                  fp32_dest_acc_en=True)

    def rs(links=2, w=None, ckc=None):
        kw = {} if w is None else {"num_workers_per_link": w}
        return lambda: ttnn.reduce_scatter(x, 2, cluster_axis=1, memory_config=dram, num_links=links,
                                           topology=ccl.reduce_scatter_topology, compute_kernel_config=ckc, **kw)

    ag = lambda links, w=None: lambda: ttnn.all_gather(xs, 2, cluster_axis=1, memory_config=dram, num_links=links,
                                                       topology=ccl.reduce_scatter_topology,
                                                       **({} if w is None else {"num_workers_per_link": w}))
    if os.environ.get("RSB_LINKS"):
        cases = {"plain RS": rs(), "RS 3 links": rs(links=3), "RS 4 links": rs(links=4), "RS 4 links w4": rs(links=4, w=4),
                 "AG 1 link": ag(1), "AG 2 links": ag(2), "AG 2 links w8": ag(2, 8), "AG 4 links": ag(4)}
    else:
      cases = {
        "plain RS": rs(),
        "RS w8": rs(w=8),
        "RS w10": rs(w=10),
        "RS w4": rs(w=4),
        "RS 1 link w8": rs(links=1, w=8),
        "RS 1 link w12": rs(links=1, w=12),
        "RS fp32 dest": rs(ckc=fp32),
        "all-gather (same link bytes)": lambda: ttnn.all_gather(xs, 2, cluster_axis=1, memory_config=dram,
                                                                num_links=2, topology=ccl.reduce_scatter_topology),
        "clone (DRAM r+w input)": lambda: ttnn.clone(x, memory_config=dram),
        "add x+x (DRAM 2r+w)": lambda: ttnn.add(x, x, memory_config=dram),
    }
    for name, fn in cases.items():
        try:
            logger.info(f"RSB rows{rows} {name}: {traced_ms(mesh_device, fn):.3f} ms (input {mb:.1f} MB a device)")
        except RuntimeError as e:
            logger.warning(f"RSB rows{rows} {name}: not run ({str(e).splitlines()[0][:160]})")


@pytest.mark.parametrize("rows", [14528], ids=["rows14528"])
@pytest.mark.parametrize(
    "mesh_device, device_params",
    [pytest.param((4, 8), {**ring_params_8k_req_exact_devices, "trace_region_size": 200_000_000}, id="4x8")],
    indirect=["mesh_device", "device_params"],
)
@pytest.mark.timeout(900)
def test_fused_profile(mesh_device, device_params, rows):
    """Eager runs of the back of the layer for the device profiler: combine, RS, fused (default workers)."""
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from test_moe_layer_perf import Layer, ops, HEADS_PER_DEVICE, TOP_K, ROUTE_SCALE, D
    layer = Layer(mesh_device, rows)
    x3 = ttnn.reshape(layer.x, [HEADS_PER_DEVICE, rows, D])
    routing = ops.moe_router_packed(x3, layer.gate, layer.bias, TOP_K, route_scale=ROUTE_SCALE)
    routing_all = layer.gather_rows(ttnn.reshape(routing, [1, HEADS_PER_DEVICE, rows, 3 * TOP_K]))
    index, x_all = layer.index_gather_rows(routing_all, ops.moe_pack_rows(layer.x))
    y = layer.experts(x_all, index)
    w = int(os.environ.get("RSB_W", "0")) or None
    kw = {} if w is None else {"num_workers_per_link": w}
    for _ in range(3):
        c = layer.combine(y, index, routing_all)
        ttnn.synchronize_device(mesh_device)
        layer.reduce_scatter(c)
        ttnn.synchronize_device(mesh_device)
        layer.combine_reduce_scatter(y, index, routing_all, **kw)
        ttnn.synchronize_device(mesh_device)
    logger.info(f"RSB fused profile rows{rows} t {traced_ms(mesh_device, lambda: layer.combine_reduce_scatter(y, index, routing_all, **kw)):.3f} ms")
