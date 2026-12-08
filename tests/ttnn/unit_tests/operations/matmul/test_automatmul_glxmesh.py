# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Blackhole Galaxy meshes. GLX (2026-11-27): automatmul.matmul (no fused collectives) on the whole 8 x 4 mesh and a
1 x 8 row, one SPMD program over every chip (the dies share the translated logical-to-NoC map), replicated / column- /
row-parallel weights.

GCL (2026-12-01): the fused collectives on the 8 x 4 mesh, on either axis (axis 0: four groups of 8 dies, the columns;
axis 1: eight groups of 4, the rows), with the topology the fabric gives: FABRIC_1D_RING on a torus-cabled Galaxy
makes every group a ring, FABRIC_1D a line (and the debug hook CCL_LINE=1 at prep forces the line on a ring). Each
group gathers / reduces its own data (x differs per group; per-die weights), checked per die by PCC against torch fp32
on the bf16-rounded input: every all_gather_matmul path (fused, split, priced; SwiGLU; one sub-block per chunk and
multi-chunk; the per-worker gate stress), every matmul_reduce_scatter path the group prices finite, traced replays, and
the activation placements FIX-1 converts (L1 interleaved, L1 width-sharded). Skipped off a Galaxy. Run each case in its
own process (a hang then costs one case: kill, reset)."""
import math
import os
import sys

import pytest
import torch

import ttnn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_automatmul import mesh_fp32_case as _mesh_fp32_case  # noqa: E402
from test_automatmul import test_automatmul_mesh as _mesh_case  # noqa: E402


def _galaxy():
    try:
        return "GALAXY" in str(ttnn.cluster.get_cluster_type()).upper()
    except Exception:  # noqa: BLE001
        return False


pytestmark = pytest.mark.skipif(not _galaxy(), reason="Blackhole Galaxy only")


@pytest.mark.parametrize("mesh_device", [(8, 4), (1, 8)], indirect=True)
@pytest.mark.parametrize("shard", [None, 1, 0], ids=["replicated", "column_parallel", "row_parallel"])
@pytest.mark.parametrize("M", [1, 128, 1024])
def test_automatmul_galaxy_mesh(mesh_device, shard, M):
    _mesh_case(mesh_device, shard, M)


@pytest.mark.parametrize("mesh_device", [(8, 4), (1, 8)], indirect=True)
@pytest.mark.parametrize("shard", [None, 1, 0], ids=["replicated", "column_parallel", "row_parallel"])
@pytest.mark.parametrize("M", [32, 512])
def test_automatmul_galaxy_mesh_fp32(mesh_device, shard, M):
    """HRV: prepare_weight(dtype=float32) on the Galaxy mesh (as ttnn.matmul takes a float32 weight there)."""
    _mesh_fp32_case(mesh_device, shard, M)


# ------------------------------------------------------------------------------------------------ GCL: collectives
R, C = 8, 4
TIMEOUT = 300  # seconds per case: 32 dies' programs (JIT on the first process of a sweep)
DT = {"bf8": ttnn.bfloat8_b, "bf4": ttnn.bfloat4_b}
GMESH = pytest.mark.parametrize("mesh_device", [(R, C)], indirect=True)


def _params(fabric):
    return {"fabric_config": fabric, "l1_small_size": 24576, "trace_region_size": 64 << 20}


RING = pytest.param(_params(ttnn.FabricConfig.FABRIC_1D_RING), id="ring")
LINE = pytest.param(_params(ttnn.FabricConfig.FABRIC_1D), id="line")
FABRICS = pytest.mark.parametrize("device_params", [RING, LINE], indirect=True)
RING_ONLY = pytest.mark.parametrize("device_params", [RING], indirect=True)
AXES = pytest.mark.parametrize("axis", [0, 1], ids=["axis0_n8", "axis1_n4"])


def amm():
    from ttnn._experimental import automatmul

    return automatmul


def forced(**kv):
    from ttnn._experimental.automatmul import _debug

    return _debug.force(**kv)


def pcc(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm() + 1e-30))


def ngroups(axis):
    return (R, C)[1 - axis], (R, C)[axis]  # (groups, dies per group)


def die_of(axis, g, r):
    """row-major index of rank r of group g"""
    return (g * C + r) if axis == 1 else (r * C + g)


def per_die(t):
    return [ttnn.to_torch(d).float() for d in ttnn.get_device_tensors(t)]


def group_x(mesh, axis, S, Kr, seed=1):
    """x [1, 1, S, Kr] per die, different on every die: xs[g][r] is rank r's of group g"""
    G, n = ngroups(axis)
    torch.manual_seed(seed)
    xs = [[(torch.randn(S, Kr) * 0.5) for _ in range(n)] for _ in range(G)]
    full = torch.stack([torch.cat(xs[g], dim=-1) for g in range(G)]).reshape(G, 1, S, n * Kr)
    dims = (0, 3) if axis == 1 else (3, 0)
    x = ttnn.from_torch(full, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                        mesh_mapper=ttnn.ShardTensor2dMesh(mesh, dims=dims, mesh_shape=(R, C)),
                        memory_config=ttnn.DRAM_MEMORY_CONFIG)
    return x, [[t.to(torch.bfloat16).float() for t in row] for row in xs]


def place(mesh, x, S, K, kind):
    """FIX-1 placements: "dram" as is, "l1" interleaved, "l1_width" width-sharded over 8 cores"""
    if kind == "dram":
        return x
    if kind == "l1":
        mc = ttnn.L1_MEMORY_CONFIG
    else:
        crs = ttnn.num_cores_to_corerangeset(8, mesh.compute_with_storage_grid_size(), True)
        mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1,
                               ttnn.ShardSpec(crs, (S, K // 8), ttnn.ShardOrientation.ROW_MAJOR))
    y = ttnn.to_memory_config(x, mc)
    ttnn.deallocate(x)
    return y


# all_gather_matmul shapes (gathered K, N per die, dtype, fidelity, activation, PCC floor): Qwen3.8-27B TP8 GDN out
# (6144 gathered), Llama-70B 8 x 4 FF2 input (3584 gathered), a SwiGLU MLP; N kept small for test time
AG = {
    "gdn_out": (6144, 640, "bf8", "HiFi2", None, 0.999),
    "l70_ff2": (3584, 512, "bf8", "HiFi2", None, 0.999),
    "mlp": (5120, 544, "bf4", "LoFi", "swiglu", 0.98),
}
_W = {}
_SEEN = set()

# IO-6 (NAT, 2026-12-04): the weight caches below are keyed by id(device). The device / mesh_device fixtures are
# function-scoped, so in one pytest process a later test's device can be allocated at a closed device's address: the
# same id() then returned the closed device's prepared weight (freed buffers: a segfault in matmul_reduce_scatter after
# 25 ccl cases). The cache now lives exactly as long as the test's device: cleared before the device closes.
@pytest.fixture(autouse=True)
def _weights_live_with_the_device(mesh_device):
    import os

    log = os.environ.get("AMM_IO6_LOG")
    if log:
        with open(log, "a") as f:
            f.write(f"{__name__} {id(mesh_device)} {'REUSED' if id(mesh_device) in _SEEN else 'new'}\n")
    _SEEN.add(id(mesh_device))
    yield
    _W.clear()



def ag_weight(mesh, axis, op, line=False):
    key = (id(mesh), axis, op, line)
    if key not in _W:
        Kf, Nn, dt, fid, act, _ = AG[op]
        torch.manual_seed(0)
        nd = R * C
        with forced(CCL_LINE="1" if line else None):
            if act == "swiglu":
                Wg = [torch.randn(Kf, Nn) / math.sqrt(Kf) for _ in range(nd)]
                Wu = [torch.randn(Kf, Nn) / math.sqrt(Kf) for _ in range(nd)]
                cw = amm().prepare_ag_weight(mesh, list(zip(Wg, Wu)), dtype=DT[dt], math_fidelity=fid, swiglu=True,
                                             cluster_axis=axis)
                ref = lambda f, d: torch.nn.functional.silu(f @ Wg[d]) * (f @ Wu[d])
            else:
                Ws = [torch.randn(Kf, Nn) / math.sqrt(Kf) for _ in range(nd)]
                cw = amm().prepare_ag_weight(mesh, Ws, dtype=DT[dt], math_fidelity=fid, cluster_axis=axis)
                ref = lambda f, d: f @ Ws[d]
        _W[key] = (cw, ref)
    return _W[key]


def check_ag(mesh, axis, op, S, path, calls=2, kind="dram", seed0=1, line=False, **hooks):
    Kf, Nn, _, _, act, floor = AG[op]
    G, n = ngroups(axis)
    cw, ref = ag_weight(mesh, axis, op, line)
    assert cw.axis == axis
    for i in range(calls):
        x, xs = group_x(mesh, axis, S, Kf // n, seed=seed0 + i)
        x = place(mesh, x, S, Kf // n, kind)
        with forced(AG_PATH=path, **hooks):
            y = amm().all_gather_matmul(x, cw, activation=act)
        assert x.is_allocated()
        assert list(y.shape) == [1, 1, S, Nn]
        got = per_die(y)
        for g in range(G):
            f = torch.cat(xs[g], dim=-1)
            for r in range(n):
                d = die_of(axis, g, r)
                p = pcc(got[d].reshape(S, Nn), ref(f, d))
                assert p >= floor, f"{op} axis {axis} S={S} path={path} call {i} group {g} rank {r}: PCC {p:.6f}"
        ttnn.deallocate(y)
        ttnn.deallocate(x)


@GMESH
@FABRICS
@AXES
@pytest.mark.timeout(TIMEOUT)
@pytest.mark.parametrize("path", ["fused", "split", None], ids=["fused", "split", "priced"])
@pytest.mark.parametrize("op, S", [("gdn_out", 128), ("l70_ff2", 512)])
def test_glx_all_gather_matmul(mesh_device, axis, op, S, path):
    check_ag(mesh_device, axis, op, S, path)


@GMESH
@FABRICS
@AXES
@pytest.mark.timeout(TIMEOUT)
@pytest.mark.parametrize("path", ["fused", "split"])
def test_glx_all_gather_matmul_swiglu(mesh_device, axis, path):
    check_ag(mesh_device, axis, "mlp", 128, path)


@GMESH
@FABRICS
@AXES
@pytest.mark.timeout(TIMEOUT)
@pytest.mark.parametrize("S", [32, 4096])
def test_glx_all_gather_matmul_segments(mesh_device, axis, S):
    """S = 32: one gather sub-block per chunk (the gates' SEGK = 1 events); S = 4096: 2 M chunks (chunk-major order)."""
    check_ag(mesh_device, axis, "gdn_out", S, "fused", calls=1 if S > 1024 else 2)


@GMESH
@FABRICS
@AXES
@pytest.mark.timeout(TIMEOUT)
@pytest.mark.parametrize("swap", ["0", "1"], ids=["noc1_sender", "noc0_sender"])
def test_glx_all_gather_matmul_gate_stress(mesh_device, axis, swap):
    """X3's gate stress on a fresh gather buffer: 8 calls of new data each (a gate opened before its block landed shows
    the previous call's data), both sender NoCs (a timing perturbation)."""
    from ttnn._experimental.automatmul import _ccl

    cw, _ = ag_weight(mesh_device, axis, "gdn_out")
    cw._calls.clear()
    for k in [k for k in _ccl._BUFS if k[1] == "G"]:
        del _ccl._BUFS[k]
    check_ag(mesh_device, axis, "gdn_out", 1024, "fused", calls=8, seed0=100, CCL_SWAP=swap)
    cw._calls.clear()


@GMESH
@RING_ONLY
@AXES
@pytest.mark.timeout(TIMEOUT)
@pytest.mark.parametrize("path", ["fused", "split"])
def test_glx_all_gather_matmul_forced_line(mesh_device, axis, path):
    """The line schedule on a ring-capable fabric: a weight prepared under the debug hook CCL_LINE=1 keeps it."""
    check_ag(mesh_device, axis, "l70_ff2", 256, path, line=True)


@GMESH
@FABRICS
@AXES
@pytest.mark.timeout(TIMEOUT)
@pytest.mark.parametrize("kind", ["l1", "l1_width"])
@pytest.mark.parametrize("path", ["fused", "split"])
def test_glx_all_gather_matmul_x_placement(mesh_device, axis, path, kind):
    """FIX-1: an L1 / L1 width-sharded x is copied to DRAM interleaved for the gather (the caller's x stays)."""
    check_ag(mesh_device, axis, "gdn_out", 128, path, calls=1, kind=kind, seed0=40)


# matmul_reduce_scatter shapes (K per die, full N, dtype, fidelity, PCC floor): Qwen3.8-27B TP8 down (17408 / 8 ->
# 5120), Llama-70B 8 x 4 FF1 partial (2048 per die -> 3584)
RS = {
    "q_down": (2176, 5120, "bf8", "HiFi2", 0.999),
    "l70_ff1": (2048, 3584, "bf4", "LoFi", 0.99),
    # a block width the decoupled RS's bank pairs take on both axes (N / n / 32 % 8 == 0): Qwen TP8 wo-like K
    "rsd": (1536, 4096, "bf8", "HiFi2", 0.999),
}


def rs_weight(mesh, axis, op):
    key = (id(mesh), axis, "rs", op)
    if key not in _W:
        K, Nf, dt, fid, _ = RS[op]
        _, n = ngroups(axis)
        torch.manual_seed(0)
        Ws = [torch.randn(K, Nf) / math.sqrt(n * K) for _ in range(R * C)]
        _W[key] = (amm().prepare_rs_weight(mesh, Ws, dtype=DT[dt], math_fidelity=fid, cluster_axis=axis), Ws)
    return _W[key]


def check_rs(mesh, axis, op, S, path, calls=2, kind="dram", seed0=1):
    K, Nf, _, _, floor = RS[op]
    G, n = ngroups(axis)
    Nb = Nf // n
    cw, Ws = rs_weight(mesh, axis, op)
    for i in range(calls):
        x, xs = group_x(mesh, axis, S, K, seed=seed0 + i)
        x = place(mesh, x, S, K, kind)
        with forced(RS_PATH=path):
            y = amm().matmul_reduce_scatter(x, cw)
        assert list(y.shape) == [1, 1, S, Nb]
        got = per_die(y)
        for g in range(G):
            part = sum(xs[g][q] @ Ws[die_of(axis, g, q)] for q in range(n))
            for r in range(n):
                p = pcc(got[die_of(axis, g, r)].reshape(S, Nb), part[:, r * Nb:(r + 1) * Nb])
                assert p >= floor, f"{op} axis {axis} S={S} path={path} call {i} group {g} rank {r}: PCC {p:.6f}"
        ttnn.deallocate(y)
        ttnn.deallocate(x)


def rs_paths(mesh, axis, op, S):
    """every RS path this group runs: those priced finite"""
    from ttnn._experimental.automatmul import _ccl

    cw, _ = rs_weight(mesh, axis, op)
    return [p for p, t in _ccl.rs_prices(cw, S).items() if p in ("split", "fused", "decoupled") and t < math.inf]


@GMESH
@FABRICS
@AXES
@pytest.mark.timeout(TIMEOUT)
@pytest.mark.parametrize("op, S", [("q_down", 512), ("l70_ff1", 128), ("q_down", 2048), ("rsd", 512), ("rsd", 4096)])
def test_glx_matmul_reduce_scatter(mesh_device, axis, op, S):
    paths = rs_paths(mesh_device, axis, op, S)
    assert "split" in paths
    for path in paths + [None]:
        check_rs(mesh_device, axis, op, S, path)


@GMESH
@FABRICS
@AXES
@pytest.mark.timeout(TIMEOUT)
@pytest.mark.parametrize("kind", ["l1", "l1_width"])
def test_glx_matmul_reduce_scatter_x_placement(mesh_device, axis, kind):
    """FIX-1: the fused RS paths copy a non-DRAM x to DRAM interleaved; the split path takes it as it is."""
    for path in rs_paths(mesh_device, axis, "rsd", 256):  # K 1536: 8-core shards of whole tiles
        check_rs(mesh_device, axis, "rsd", 256, path, calls=1, kind=kind, seed0=50)


@GMESH
@FABRICS
@AXES
@pytest.mark.timeout(TIMEOUT)
def test_glx_ccl_traced(mesh_device, axis):
    """The fused gather and every RS path captured in one trace after an eager warm-up, replayed twice."""
    mesh = mesh_device
    G, n = ngroups(axis)
    Kf, Nn = AG["gdn_out"][:2]
    cw, ref = ag_weight(mesh, axis, "gdn_out")
    K, Nf = RS["q_down"][:2]
    rw, Ws = rs_weight(mesh, axis, "q_down")
    S = 256
    paths = rs_paths(mesh, axis, "q_down", S)
    x, xs = group_x(mesh, axis, S, Kf // n)
    xr, xrs = group_x(mesh, axis, S, K, seed=7)

    def calls():
        with forced(AG_PATH="fused"):
            y = amm().all_gather_matmul(x, cw)
        zs = []
        for p in paths:
            with forced(RS_PATH=p):
                zs.append(amm().matmul_reduce_scatter(xr, rw))
        return y, zs

    calls()
    ttnn.synchronize_device(mesh)
    tid = ttnn.begin_trace_capture(mesh, cq_id=0)
    y, zs = calls()
    ttnn.end_trace_capture(mesh, tid, cq_id=0)
    for _ in range(2):
        ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
    Nb = Nf // n
    gy, gz = per_die(y), [per_die(z) for z in zs]
    for g in range(G):
        f = torch.cat(xs[g], dim=-1)
        part = sum(xrs[g][q] @ Ws[die_of(axis, g, q)] for q in range(n))
        for r in range(n):
            d = die_of(axis, g, r)
            assert pcc(gy[d].reshape(S, Nn), ref(f, d)) >= 0.999
            for p, z in zip(paths, gz):
                assert pcc(z[d].reshape(S, Nb), part[:, r * Nb:(r + 1) * Nb]) >= 0.999, p
    ttnn.release_trace(mesh, tid)


@GMESH
@FABRICS
@pytest.mark.timeout(TIMEOUT)
def test_glx_ccl_axis_checks(mesh_device, device_params):
    """A 2D mesh needs cluster_axis; FABRIC_1D makes every group a line (the axis' topology: _ccl.topology)."""
    from ttnn._experimental.automatmul import _ccl

    Kf, Nn = AG["gdn_out"][:2]
    with pytest.raises(ValueError, match="cluster_axis"):
        amm().prepare_ag_weight(mesh_device, [torch.randn(Kf, Nn) for _ in range(4)])
    topo = [_ccl.topology(mesh_device, a) for a in (0, 1)]
    print("GCL topology axis 0 / 1:", topo)
    if device_params["fabric_config"] == ttnn.FabricConfig.FABRIC_1D:
        assert topo == ["line", "line"]


# ------------------------------------------------------------------------------------------------ GCL: other QB2 paths
# on the Galaxy mesh (task 5: QB2 features beyond the collectives, on the whole 8 x 4 mesh, every die checked)
def _all_dies(t, rows, cols):
    return [ttnn.to_torch(d).float().reshape(-1, cols)[:rows] for d in ttnn.get_device_tensors(t)]


@pytest.mark.parametrize("mesh_device", [(R, C)], indirect=True)
@pytest.mark.parametrize("M", [8, 32])
@pytest.mark.parametrize("plan", ["fused", "split"])
@pytest.mark.timeout(TIMEOUT)
def test_glx_mesh_mlp(mesh_device, M, plan):
    """The decode MLP (amm.mlp, fused program and split) on the mesh: replicated weights and activation."""
    import torch.nn.functional as F

    K, n = 2560, 160
    torch.manual_seed(0)
    Wg, Wu, Wd = torch.randn(K, n) / math.sqrt(K), torch.randn(K, n) / math.sqrt(K), torch.randn(n, K) / math.sqrt(n)
    X = torch.randn(1, 1, M, K) * 0.5
    wm = amm().prepare_mlp(mesh_device, Wg, Wu, Wd, dtype=ttnn.bfloat8_b, down_dtype=ttnn.bfloat8_b,
                           math_fidelity="HiFi2")
    x = ttnn.from_torch(X, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh_device,
                        memory_config=ttnn.L1_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device))
    y = amm().mlp(x, wm, memory_config=ttnn.DRAM_MEMORY_CONFIG, plan=plan)
    if plan == "fused":
        assert wm.last_info["mode"] == "MLP_FUSED", wm.last_info.get("mode")
    x32 = X[0, 0].double()
    ref = (F.silu(x32 @ Wg.double()) * (x32 @ Wu.double())) @ Wd.double()
    for d, got in enumerate(_all_dies(y, M, K)):
        assert pcc(got, ref) >= 0.99, f"die {d}"


@pytest.mark.parametrize("mesh_device", [(R, C)], indirect=True)
@pytest.mark.parametrize("M", [1, 32, 128])
@pytest.mark.timeout(TIMEOUT)
def test_glx_mesh_l1_sharded(mesh_device, M):
    """The L1-sharded activation route (GATHER or the converted plan) on the mesh: x width-sharded over 8 cores."""
    K, N = 2560, 1536
    torch.manual_seed(0)
    w_t = torch.randn(K, N) / math.sqrt(K)
    w = amm().prepare_weight(mesh_device, w_t, dtype=ttnn.bfloat8_b, math_fidelity="HiFi2")
    crs = ttnn.num_cores_to_corerangeset(8, mesh_device.compute_with_storage_grid_size(), True)
    mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1,
                           ttnn.ShardSpec(crs, (-(-M // 32) * 32, K // 8), ttnn.ShardOrientation.ROW_MAJOR))
    a_t = torch.randn(1, 1, M, K) * 0.5
    a = ttnn.from_torch(a_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh_device, memory_config=mc,
                        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device))
    y = amm().matmul(a, w)
    ref = a_t[0, 0].float() @ w_t
    for d, got in enumerate(_all_dies(y, M, N)):
        assert pcc(got, ref) >= 0.999, f"die {d}"


@pytest.mark.parametrize("mesh_device", [(R, C)], indirect=True)
@pytest.mark.parametrize("M", [1, 32, 512])
@pytest.mark.timeout(TIMEOUT)
def test_glx_mesh_dram_sharded_weight(mesh_device, M):
    """A model's ttnn DRAM-sharded weight (WIDTH_SHARDED over the 8 banks), replicated on the mesh, read in place."""
    K, N = 2560, 4352
    torch.manual_seed(0)
    w_t = torch.randn(K, N) / math.sqrt(K)
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 0))})
    wmc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.DRAM,
                            ttnn.ShardSpec(grid, (K, N // 8), ttnn.ShardOrientation.ROW_MAJOR))
    wt = ttnn.from_torch(w_t.reshape(1, 1, K, N), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=mesh_device,
                         memory_config=wmc, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device))
    a_t = torch.randn(1, 1, M, K) * 0.5
    a = ttnn.from_torch(a_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh_device,
                        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device))
    y = amm().matmul(a, wt)
    ref = a_t[0, 0].float() @ w_t
    for d, got in enumerate(_all_dies(y, M, N)):
        assert pcc(got, ref) >= 0.999, f"die {d}"


@GMESH
@FABRICS
@AXES
@pytest.mark.timeout(TIMEOUT)
@pytest.mark.parametrize("op, S", [("gdn_out", 128), ("l70_ff2", 512), ("gdn_out", 4096)])
def test_glx_all_gather_matmul_multicast(mesh_device, axis, op, S):
    """GCL: the multicast gather (debug hook CCL_MC=1; off by default, DESIGN §2.23): fused calls on fresh data (on the
    4-die ring the hook changes nothing: the QB2 schedule runs there)."""
    cw, _ = ag_weight(mesh_device, axis, op)
    cw._calls.clear()
    check_ag(mesh_device, axis, op, S, "fused", calls=2 if S < 4096 else 1, seed0=60, CCL_MC="1")
    cw._calls.clear()
