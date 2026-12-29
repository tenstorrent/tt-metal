# TEMPORARY (never commit): reduce-scatter settings at the MoE layer's shape.
import itertools
import pytest
import torch
from loguru import logger
import ttnn
from models.tt_dit.parallel.manager import CCLManager
from models.tt_dit.utils.test import ring_params_8k_req_exact_devices
import time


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
    [pytest.param((4, 8), {**ring_params_8k_req_exact_devices, "trace_region_size": 200_000_000}, id="4x8")],
    indirect=["mesh_device", "device_params"],
)
@pytest.mark.timeout(900)
def test_rs_sweep(mesh_device, device_params, rows):
    ccl = CCLManager(mesh_device=mesh_device, num_links=2, topology=ttnn.Topology.Ring)
    n = rows * 8
    x = ttnn.from_torch(torch.randn(1, 3, n, 256).bfloat16(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                        device=mesh_device, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device))
    plain = lambda: ttnn.reduce_scatter(x, 2, cluster_axis=1, memory_config=ttnn.DRAM_MEMORY_CONFIG, num_links=2,
                                        topology=ccl.reduce_scatter_topology)
    logger.info(f"RS rows{rows} ttnn.reduce_scatter: {traced_ms(mesh_device, plain):.3f} ms")
    for w, c, b in itertools.product([2, 3, 4, 6], [2, 8], [2, 4]):
        fn = lambda: ttnn.experimental.reduce_scatter_minimal_async(
            x, persistent_output_buffers=None, barrier_semaphore=ccl.get_barrier_semaphore(1), dim=2,
            multi_device_global_semaphore=ccl.get_rs_ping_pong_semaphore(1), num_links=2,
            memory_config=ttnn.DRAM_MEMORY_CONFIG, topology=ccl.reduce_scatter_topology, cluster_axis=1,
            chunks_per_sync=c, num_workers_per_link=w, num_buffers_per_channel=b)
        try:
            logger.info(f"RS rows{rows} minimal w{w} c{c} b{b}: {traced_ms(mesh_device, fn):.3f} ms")
        except RuntimeError as e:
            logger.warning(f"RS rows{rows} w{w} c{c} b{b}: not run ({str(e).splitlines()[0]})")
