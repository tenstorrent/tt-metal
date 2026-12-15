# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""ttnn.experimental.all_to_all_matmul on a Blackhole Galaxy 4x4 stage, every 4x4 layout one Galaxy can open.

The mesh graph descriptor in TT_MESH_GRAPH_DESC_PATH picks the layout (run_galaxy_4x4.sh sets it up, one pytest
process per layout):
    [LINE, RING]  a tray half, FABRIC_2D_TORUS_X: the production 4x4 prefill stage (TP on the axis-1 ring)
    [LINE, LINE]  a tray half, FABRIC_2D: no wrap on either axis
    [RING, RING]  the 16-chip sub-torus, FABRIC_2D_TORUS_XY
    [RING, LINE]  the sub-torus with a ring on axis 0 only, FABRIC_2D_TORUS_Y
Each test runs the exchange along cluster_axis 0 and 1 (four groups of four side by side), with topology=Ring on a
wrapped axis and Linear on the other, at the 2560-token stage chunk: q-stem S = 640 rows per chip in, T = 160 rows per
chip after the exchange, the Kimi K3.1 and GLM-5.3 shapes. Accuracy against the torch reference on all 16 chips, then
the device time of back-to-back traced replays (logged where the real-time profiler is active; no gate yet). Without a 4x4 descriptor every test skips.

A 4x4 split over two Galaxies (a seam stage of the SC4 [RING,RING] carve: one host holds rows 0-1, the other rows 2-3)
runs the same tests under tt-run, one process per host (run_seam_4x4.sh): each process checks the chips it drives.
"""

from __future__ import annotations

import os
import re

import pytest
import torch
from loguru import logger

import ttnn
from tests.tt_eager.python_api_testing.sweep_tests.comparison_funcs import comp_pcc
from tests.ttnn.unit_tests.operations.experimental.all_to_all_matmul import test_all_to_all_matmul_bh as fwd
from tests.ttnn.unit_tests.operations.experimental.all_to_all_matmul.test_all_to_all_matmul_perf_bh import (
    CONVERSE_KERNEL,
    QSTEM_KERNEL,
    traced_device_ns,
)
from tt_py_test_utils_common.utility_functions import skip_for_wormhole_b0

MESH = (4, 4)
G = 4
STAGE_ROWS = 640  # q-stem rows per chip in: a 2560-token chunk over the 4-way sequence split
T = STAGE_ROWS // G  # rows per chip after the exchange
FABRIC = {
    ("LINE", "RING"): ttnn.FabricConfig.FABRIC_2D_TORUS_X,
    ("LINE", "LINE"): ttnn.FabricConfig.FABRIC_2D,
    ("RING", "RING"): ttnn.FabricConfig.FABRIC_2D_TORUS_XY,
    ("RING", "LINE"): ttnn.FabricConfig.FABRIC_2D_TORUS_Y,
}
TOPOLOGY = {"RING": ttnn.Topology.Ring, "LINE": ttnn.Topology.Linear}
BUFFERS = {"dram": ttnn.DRAM_MEMORY_CONFIG, "l1": ttnn.L1_MEMORY_CONFIG}
QSTEM = {"kimi_k31": fwd.KIMI, "glm_53": fwd.GLM}  # (H, K, R, N, S=640)
CONVERSE = {"kimi_k31": (96, 512, 128), "glm_53": (64, 512, 256)}  # (H, kv_lora_rank, v_head_dim)


def layout():
    """dim_types of a 4x4 descriptor in TT_MESH_GRAPH_DESC_PATH, else None."""
    path = os.environ.get("TT_MESH_GRAPH_DESC_PATH", "")
    if not os.path.isfile(path):
        return None
    m = re.search(r"dims:\s*\[\s*4\s*,\s*4\s*\]\s*dim_types:\s*\[\s*(\w+)\s*,\s*(\w+)\s*\]", open(path).read())
    return (m.group(1), m.group(2)) if m else None


@pytest.fixture(scope="module")
def mesh_device():
    dims = layout()
    if dims not in FABRIC:
        pytest.skip("needs TT_MESH_GRAPH_DESC_PATH naming a 4x4 Galaxy descriptor (see run_galaxy_4x4.sh)")
    from tt_py_test_utils_common.device_params import get_updated_device_params

    params = get_updated_device_params({"trace_region_size": 1 << 20})
    params.pop("require_exact_physical_num_devices", None)
    params.pop("fabric_config", None)
    params.pop("fabric_router_config", None)
    ttnn.set_fabric_config(
        FABRIC[dims],
        ttnn.FabricReliabilityMode.STRICT_INIT,
        None,
        ttnn.FabricTensixConfig.DISABLED,
        ttnn.FabricUDMMode.DISABLED,
        ttnn.FabricManagerMode.DEFAULT,
        fwd.router_config(),
    )
    mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(*MESH), **params)
    try:
        yield mesh
    finally:
        barrier()
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


def barrier():
    if ttnn.using_distributed_env():
        ttnn.distributed_context_barrier()


def local_shards(tensor, mesh_device):
    """`[(coord, torch tensor)]` for the chips this process drives: every chip on one host, half a seam stage's."""
    view = mesh_device.get_view()
    coords = [c for c in tensor.device_coords() if view.is_local(c)]
    assert coords, "this process drives no chip of the mesh"
    return [(c, ttnn.to_torch(s)) for c, s in zip(coords, tensor.cpu_shards(coords))]


def mapper(mesh_device, axis, dim):
    """Shard `dim` along cluster axis `axis`, replicated along the other axis (every group gets the same data)."""
    dims = (dim, None) if axis == 0 else (None, dim)
    return ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=MESH, dims=dims)


def traced(mesh_device, run_once, kernel, label):
    """A captured trace of run_once, replayed: (its outputs, median device ns or None). The device time needs the
    real-time profiler; where it is not active (some CI runners) the replays still run and the outputs are checked."""
    if ttnn.device.IsProgramRealtimeProfilerActive():
        median_ns, durations, outs = traced_device_ns(mesh_device, run_once, kernel, label)
        return outs, (median_ns, min(durations), max(durations))
    trace_id = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    outs = run_once()
    ttnn.end_trace_capture(mesh_device, trace_id, cq_id=0)
    try:
        for _ in range(3):
            ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=True)
    finally:
        ttnn.release_trace(mesh_device, trace_id)
    return outs, None


def log_time(what, times):
    if times is None:
        logger.info(f"A2AMM-PERF {what}: not measured (real-time profiler not active)")
    else:
        median_ns, lo, hi = times
        logger.info(f"A2AMM-PERF {what}: median {median_ns / 1e3:.2f} us (min {lo / 1e3:.2f}, max {hi / 1e3:.2f})")


def tag(axis):
    dims = layout()
    where = f"seam rank {int(ttnn.distributed_context_get_rank())}" if ttnn.using_distributed_env() else "galaxy"
    return f"{where} 4x4 {dims[0].lower()}-{dims[1].lower()} axis{axis} {TOPOLOGY[dims[axis]].name.lower()}"


_blackhole = skip_for_wormhole_b0("all_to_all_matmul runs on Blackhole")


# The cores GLM-5.3's shared MLA layer runs the q-stem on beside its KV stem at T rows: sparse_sdpa's sub-device on the
# 12x10 grid (rows 3-8, then 8 cores of row 9), not a rectangle.
ATTENTION_CORES = ttnn.CoreRangeSet(
    [
        ttnn.CoreRange(ttnn.CoreCoord(0, 3), ttnn.CoreCoord(11, 8)),
        ttnn.CoreRange(ttnn.CoreCoord(0, 9), ttnn.CoreCoord(7, 9)),
    ]
)
# The attention-cores q-stem and the concat_heads converse run on one axis and buffer, not on every case: the TP axis
# (1, the ring of the production [LINE, RING] stage), as MLA runs them.
VARIANT_AXIS, VARIANT_BUF = 1, "l1"


@_blackhole
@pytest.mark.parametrize(
    "axis, case, buf, cores",
    [(axis, case, buf, "all") for axis in (0, 1) for case in QSTEM for buf in BUFFERS]
    + [(VARIANT_AXIS, case, VARIANT_BUF, "attention") for case in QSTEM],
)
def test_qstem_4x4(mesh_device, axis, case, buf, cores):
    shape = QSTEM[case]
    H, K, R, N, S = shape
    q, w = fwd.qstem_inputs(shape, seed=0)
    q_tt = ttnn.from_torch(
        q,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh_device,
        memory_config=BUFFERS[buf],
        mesh_mapper=mapper(mesh_device, axis, 1),
    )
    w_tt = fwd.weight_to_mesh(w, mesh_device, ttnn.bfloat16)
    kw = dict(
        cluster_axis=axis,
        topology=TOPOLOGY[layout()[axis]],
        memory_config=ttnn.L1_MEMORY_CONFIG,
        compute_kernel_config=fwd.compute_config(),
        qk_rope_head_dim=R,
    )
    core_grid = ATTENTION_CORES if cores == "attention" else None
    res = ttnn.experimental.all_to_all_matmul_resources(q_tt, w_tt, core_grid=core_grid, **kw)

    def run_once():
        return ttnn.experimental.all_to_all_matmul(
            q_tt, w_tt, resources=res, rope_memory_config=ttnn.DRAM_MEMORY_CONFIG, **kw
        )

    ref = fwd.qstem_reference(q, w, shape)

    def check(prefix, rope_seq, what):
        for (coord, got_p), (_, got_r) in zip(local_shards(prefix, mesh_device), local_shards(rope_seq, mesh_device)):
            want_p, want_r = ref[coord[axis]]
            assert torch.equal(got_r.view(torch.int16), want_r.view(torch.int16)), f"{what} chip {coord}: rope_seq"
            ok, pcc = comp_pcc(want_p, got_p.float(), fwd.PCC[ttnn.bfloat16])
            assert ok, f"{what} chip {coord}: prefix PCC {pcc}"

    prefix, rope_seq = run_once()
    ttnn.synchronize_device(mesh_device)
    check(prefix, rope_seq, "eager")
    for t in (prefix, rope_seq):
        ttnn.deallocate(t)
    outs, times = traced(mesh_device, run_once, QSTEM_KERNEL, case)
    check(*outs, "traced")
    for t in outs:
        ttnn.deallocate(t)
    log_time(f"{tag(axis)} qstem {case} {buf} input, {cores} cores", times)


@_blackhole
@pytest.mark.parametrize(
    "axis, case, buf, concat_heads",
    [(axis, case, buf, False) for axis in (0, 1) for case in CONVERSE for buf in BUFFERS]
    + [(VARIANT_AXIS, case, VARIANT_BUF, True) for case in CONVERSE],
)
def test_converse_4x4(mesh_device, axis, case, buf, concat_heads):
    H, L, V = CONVERSE[case]
    torch.manual_seed(0)
    chips = [torch.randn(1, H, T, L, dtype=torch.float32).to(torch.bfloat16) for _ in range(G)]
    w = (torch.randn(1, H, L, V, dtype=torch.float32) * 0.05).to(torch.bfloat16)
    attn_tt = ttnn.from_torch(
        torch.cat(chips, dim=2),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh_device,
        memory_config=BUFFERS[buf],
        mesh_mapper=mapper(mesh_device, axis, 2),
    )
    w_tt = fwd.weight_to_mesh(w, mesh_device, ttnn.bfloat8_b)
    w_dev = local_shards(w_tt, mesh_device)[0][1].to(torch.float64)
    hpc = H // G
    expected = [
        torch.matmul(
            torch.cat([c[:, r * hpc : (r + 1) * hpc].to(torch.float64) for c in chips], dim=2),
            w_dev[:, r * hpc : (r + 1) * hpc],
        ).to(torch.float32)
        for r in range(G)
    ]
    if concat_heads:  # (1, H/G, T*G, V) -> (1, 1, T*G, H/G*V), as nlp_concat_heads
        expected = [e.permute(0, 2, 1, 3).reshape(1, 1, T * G, hpc * V) for e in expected]
    kw = dict(
        cluster_axis=axis,
        topology=TOPOLOGY[layout()[axis]],
        compute_kernel_config=fwd.compute_config(),
        in_dim=2,
        out_dim=1,
    )
    res = ttnn.experimental.all_to_all_matmul_resources(attn_tt, w_tt, **kw)

    def run_once():
        return ttnn.experimental.all_to_all_matmul(attn_tt, w_tt, resources=res, concat_heads=concat_heads, **kw)

    def check(out, what):
        for coord, got in local_shards(out, mesh_device):
            assert list(got.shape) == list(expected[coord[axis]].shape), f"{what} chip {coord}: shape {got.shape}"
            ok, pcc = comp_pcc(expected[coord[axis]], got.float(), 0.9995)
            assert ok, f"{what} chip {coord}: PCC {pcc}"

    out = run_once()
    ttnn.synchronize_device(mesh_device)
    check(out, "eager")
    ttnn.deallocate(out)
    outs, times = traced(mesh_device, run_once, CONVERSE_KERNEL, case)
    check(outs, "traced")
    ttnn.deallocate(outs)
    log_time(f"{tag(axis)} converse {case} {buf} input{' concat_heads' if concat_heads else ''}", times)


@_blackhole
def test_concat_heads_refuses_heads_sharded_on_other_axis_4x4(mesh_device, expect_error):
    """concat_heads folds the heads into the width; heads also sharded along the other axis would have no label."""
    axis, other = VARIANT_AXIS, 1 - VARIANT_AXIS
    H, L, V = CONVERSE["glm_53"]
    attn = torch.randn(1, H * G, T * G, L, dtype=torch.float32).to(torch.bfloat16)
    w = (torch.randn(1, H * G, L, V, dtype=torch.float32) * 0.05).to(torch.bfloat16)
    attn_dims = [None, None]
    attn_dims[axis], attn_dims[other] = 2, 1
    w_dims = [None, None]
    w_dims[other] = 1
    attn_tt = ttnn.from_torch(
        attn,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh_device,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=MESH, dims=tuple(attn_dims)),
    )
    w_tt = ttnn.from_torch(
        w,
        dtype=ttnn.bfloat8_b,
        layout=ttnn.TILE_LAYOUT,
        device=mesh_device,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=MESH, dims=tuple(w_dims)),
    )
    kw = dict(
        cluster_axis=axis,
        topology=TOPOLOGY[layout()[axis]],
        compute_kernel_config=fwd.compute_config(),
        in_dim=2,
        out_dim=1,
    )
    res = ttnn.experimental.all_to_all_matmul_resources(attn_tt, w_tt, **kw)
    with expect_error(RuntimeError, "concat_heads needs the heads whole"):
        ttnn.experimental.all_to_all_matmul(attn_tt, w_tt, resources=res, concat_heads=True, **kw)


@_blackhole
@pytest.mark.parametrize("axis", [0, 1])
def test_wrong_topology_refused_4x4(mesh_device, axis, expect_error):
    """The topology that does not match the axis's wiring is refused before anything is built."""
    H, K, R, N, S = fwd.QSTEM_SMALL
    q, w = fwd.qstem_inputs(fwd.QSTEM_SMALL, seed=0)
    q_tt = ttnn.from_torch(
        q, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh_device, mesh_mapper=mapper(mesh_device, axis, 1)
    )
    w_tt = fwd.weight_to_mesh(w, mesh_device, ttnn.bfloat16)
    ring = layout()[axis] == "RING"
    wrong = ttnn.Topology.Linear if ring else ttnn.Topology.Ring
    with expect_error(ValueError, "does not wrap" if ring else "no wrap link"):
        ttnn.experimental.all_to_all_matmul_resources(q_tt, w_tt, cluster_axis=axis, topology=wrong, qk_rope_head_dim=R)


@_blackhole
@pytest.mark.parametrize("cores", ["ports_only", "outside_grid"])
def test_core_grid_refused_4x4(mesh_device, cores, expect_error):
    """A core_grid with no core left for the matmul once the ports are placed, or past the grid, is refused."""
    H, K, R, N, S = fwd.QSTEM_SMALL
    q, w = fwd.qstem_inputs(fwd.QSTEM_SMALL, seed=0)
    q_tt = ttnn.from_torch(
        q, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh_device, mesh_mapper=mapper(mesh_device, 1, 1)
    )
    w_tt = fwd.weight_to_mesh(w, mesh_device, ttnn.bfloat16)
    grid = mesh_device.compute_with_storage_grid_size()
    end = ttnn.CoreCoord(3, 0) if cores == "ports_only" else ttnn.CoreCoord(grid.x, 0)  # 2 links: 4 port cores
    core_grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), end)])
    with expect_error(ValueError, "core_grid"):
        ttnn.experimental.all_to_all_matmul_resources(
            q_tt,
            w_tt,
            cluster_axis=1,
            topology=TOPOLOGY[layout()[1]],
            qk_rope_head_dim=R,
            num_links=2,
            core_grid=core_grid,
        )
