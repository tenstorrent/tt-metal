# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""Hardware tests of automatmul's collective calls on QB2's (1, 4) mesh (4 Blackhole dies, FABRIC_1D; the Galaxy
groups of either axis, rings or lines, are test_automatmul_glxmesh.py's):
prepare_ag_weight / all_gather_matmul and prepare_rs_weight / matmul_reduce_scatter, each path (fused, split, priced;
RS also decoupled), forced through the debug hooks AG_PATH / RS_PATH,
repeated calls (the persistent G / P / R buffers and the workers' counters are reused) and a traced replay.
Correctness is PCC per die against torch fp32 on the bf16-rounded input. Skipped unless 4 Blackhole devices are present.
Run each case in its own process for isolation (fp_model/x3/run_ccl_tests.py does: reset, one node id per process, a
process timeout); every case also has a pytest-timeout."""
import math

import pytest
import torch

import ttnn
from models.common.utility_functions import is_blackhole

def _galaxy():
    try:
        return "GALAXY" in str(ttnn.cluster.get_cluster_type()).upper()
    except Exception:  # noqa: BLE001
        return False


pytestmark = [
    pytest.mark.skipif(not is_blackhole(), reason="automatmul targets Blackhole"),
    pytest.mark.skipif(ttnn.get_num_devices() < 4, reason="needs the 4-die (1, 4) ring (QB2)"),
    # GCL: a Galaxy's collectives are tested on its 8 x 4 mesh, both axes (test_automatmul_glxmesh.py)
    pytest.mark.skipif(_galaxy(), reason="QB2's (1, 4) ring; Galaxy: test_automatmul_glxmesh.py"),
]
MESH = pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
PARAMS = pytest.mark.parametrize(
    "device_params",
    [{"fabric_config": ttnn.FabricConfig.FABRIC_1D, "l1_small_size": 24576, "trace_region_size": 32 << 20}],
    indirect=True,
)
TIMEOUT = 120  # seconds per case (JIT included; the second process of a sweep hits the kernel cache)
N = 4
DT = {"bf8": ttnn.bfloat8_b, "bf4": ttnn.bfloat4_b}


def pcc(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm() + 1e-30))


def per_die(t):
    return [ttnn.to_torch(d).float() for d in ttnn.get_device_tensors(t)]


def amm():
    from ttnn._experimental import automatmul

    return automatmul


def forced(**kv):
    """the debug hooks (automatmul._debug) for one call: AG_PATH / RS_PATH force a collective's path (None: priced)"""
    from ttnn._experimental.automatmul import _debug

    return _debug.force(**kv)


def ag_call(x, cw, path=None, **kw):
    with forced(AG_PATH=path):
        return amm().all_gather_matmul(x, cw, **kw)


def rs_call(x, cw, path=None):
    with forced(RS_PATH=path):
        return amm().matmul_reduce_scatter(x, cw)


def sharded_x(mesh, S, K, seed=1):
    torch.manual_seed(seed)
    xs = [torch.randn(S, K) * 0.5 for _ in range(N)]
    x = ttnn.from_torch(torch.cat(xs, dim=-1).reshape(1, 1, S, N * K), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                        device=mesh, mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=3),
                        memory_config=ttnn.DRAM_MEMORY_CONFIG)
    return x, [t.to(torch.bfloat16).float() for t in xs]


# ------------------------------------------------------------------------------------------------ all-gather + matmul
# (name, gathered K, N per die, weight dtype, fidelity, activation, PCC floor)
AG = {
    "gdn_out": (6144, 1280, "bf8", "HiFi2", None, 0.999),
    "gdn_in": (5120, 4128, "bf8", "HiFi2", None, 0.999),
    "mlp": (5120, 4352, "bf4", "LoFi", "swiglu", 0.98),
}
_AGW = {}


def ag_weight(mesh, op):
    if (id(mesh), op) not in _AGW:
        Kf, Nn, dt, fid, act, _ = AG[op]
        torch.manual_seed(0)
        if act == "swiglu":
            Wg = [torch.randn(Kf, Nn) / math.sqrt(Kf) for _ in range(N)]
            Wu = [torch.randn(Kf, Nn) / math.sqrt(Kf) for _ in range(N)]
            cw = amm().prepare_ag_weight(mesh, list(zip(Wg, Wu)), dtype=DT[dt], math_fidelity=fid, swiglu=True)
            ref = lambda f, r: torch.nn.functional.silu(f @ Wg[r]) * (f @ Wu[r])
        else:
            Ws = [torch.randn(Kf, Nn) / math.sqrt(Kf) for _ in range(N)]
            cw = amm().prepare_ag_weight(mesh, Ws, dtype=DT[dt], math_fidelity=fid)
            ref = lambda f, r: f @ Ws[r]
        _AGW[(id(mesh), op)] = (cw, ref)
    return _AGW[(id(mesh), op)]


def check_ag(mesh, op, S, path, calls=2):
    Kf, Nn, _, _, act, floor = AG[op]
    cw, ref = ag_weight(mesh, op)
    for i in range(calls):
        x, xb = sharded_x(mesh, S, Kf // N, seed=1 + i)
        y = ag_call(x, cw, path, activation=act)
        assert list(y.shape) == [1, 1, S, Nn]
        f = torch.cat(xb, dim=-1)
        got = per_die(y)
        for r in range(N):
            p = pcc(got[r].reshape(S, Nn), ref(f, r))
            assert p >= floor, f"{op} S={S} path={path} call {i} die {r}: PCC {p:.6f} < {floor}"
        ttnn.deallocate(y)
        ttnn.deallocate(x)


@MESH
@PARAMS
@pytest.mark.timeout(TIMEOUT)
@pytest.mark.parametrize("path", ["fused", "split", None], ids=["fused", "split", "priced"])
@pytest.mark.parametrize("op, S", [("gdn_out", 128), ("gdn_in", 512), ("gdn_out", 32)])
def test_all_gather_matmul(mesh_device, op, S, path):
    check_ag(mesh_device, op, S, path)


@MESH
@PARAMS
@pytest.mark.timeout(TIMEOUT)
@pytest.mark.parametrize("path", ["fused", "split"])
def test_all_gather_matmul_swiglu(mesh_device, path):
    check_ag(mesh_device, "mlp", 128, path)


@MESH
@PARAMS
@pytest.mark.timeout(TIMEOUT)
def test_all_gather_matmul_multichunk(mesh_device):
    """S = 4096 on gdn_in plans 2 M chunks (2 programs, chunk-major gather order)."""
    check_ag(mesh_device, "gdn_in", 4096, "fused", calls=1)


@MESH
@PARAMS
@pytest.mark.timeout(TIMEOUT)
@pytest.mark.parametrize("swap", ["0", "1"], ids=["noc1_sender", "noc0_sender"])
@pytest.mark.parametrize("op, S", [("gdn_out", 128), ("gdn_in", 1024)])
def test_all_gather_matmul_gate_stress(mesh_device, op, S, swap):
    """The fused gather's per-K-block gates on a fresh gather buffer, 16 calls with new data each (a block opened
    before its data landed shows the previous call's data). X3 found X1 / X2's summed gates racy this way: 4 / 80 calls
    stale with the stock NoC assignment, nearly every call on one die with the fabric sender on NoC0 (debug hook CCL_SWAP=1,
    which changes the timing); fixed with one gate semaphore per worker."""
    from ttnn._experimental.automatmul import _ccl

    mesh = mesh_device
    Kf, Nn, _, _, _, floor = AG[op]
    cw, ref = ag_weight(mesh, op)
    cw._calls.clear()  # programs built under this swap setting
    for k in [k for k in _ccl._BUFS if k[1] == "G"]:
        del _ccl._BUFS[k]  # a newly allocated G
    for i in range(16):
        x, xb = sharded_x(mesh, S, Kf // N, seed=100 + i)
        with forced(CCL_SWAP=swap):
            y = ag_call(x, cw, "fused")
        f = torch.cat(xb, dim=-1)
        got = per_die(y)
        for r in range(N):
            p = pcc(got[r].reshape(S, Nn), ref(f, r))
            assert p >= floor, f"{op} S={S} swap={swap} call {i} die {r}: PCC {p:.6f} (stale gathered block?)"
        ttnn.deallocate(y)
        ttnn.deallocate(x)
    cw._calls.clear()


# ------------------------------------------------------------------------------------------------ matmul + reduce-scatter
# (name, K per die, full N, weight dtype, fidelity, PCC floor)
RS = {
    "down": (4352, 5120, "bf8", "LoFi", 0.999),
    "wo": (1536, 5120, "bf8", "HiFi2", 0.999),
}
_RSW = {}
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
    _AGW.clear()
    _RSW.clear()



def rs_weight(mesh, op):
    if (id(mesh), op) not in _RSW:
        K, Nf, dt, fid, _ = RS[op]
        torch.manual_seed(0)
        Ws = [torch.randn(K, Nf) / math.sqrt(N * K) for _ in range(N)]
        _RSW[(id(mesh), op)] = (amm().prepare_rs_weight(mesh, Ws, dtype=DT[dt], math_fidelity=fid), Ws)
    return _RSW[(id(mesh), op)]


def check_rs(mesh, op, S, path, calls=2):
    K, Nf, _, _, floor = RS[op]
    Nb = Nf // N
    cw, Ws = rs_weight(mesh, op)
    for i in range(calls):
        x, xb = sharded_x(mesh, S, K, seed=1 + i)
        y = rs_call(x, cw, path)
        assert list(y.shape) == [1, 1, S, Nb]
        part = sum(xb[q] @ Ws[q] for q in range(N))
        got = per_die(y)
        for r in range(N):
            p = pcc(got[r].reshape(S, Nb), part[:, r * Nb:(r + 1) * Nb])
            assert p >= floor, f"{op} S={S} path={path} call {i} die {r}: PCC {p:.6f} < {floor}"
        ttnn.deallocate(y)
        ttnn.deallocate(x)


@MESH
@PARAMS
@pytest.mark.timeout(TIMEOUT)
@pytest.mark.parametrize("path", ["fused", "split", None], ids=["fused", "split", "priced"])
@pytest.mark.parametrize("op, S", [("down", 1024), ("wo", 512), ("down", 128)])
def test_matmul_reduce_scatter(mesh_device, op, S, path):
    check_rs(mesh_device, op, S, path)


@MESH
@PARAMS
@pytest.mark.timeout(TIMEOUT)
def test_matmul_reduce_scatter_multichunk(mesh_device):
    """down at S = 4096 plans 2 M chunks: FusedRS1 runs one multi-phase program per chunk."""
    check_rs(mesh_device, "down", 4096, "fused", calls=1)


# X4: the decoupled reduce-scatter (FusedRSD: the RS workers add, the matmul never waits)
@MESH
@PARAMS
@pytest.mark.timeout(TIMEOUT)
@pytest.mark.parametrize("op, S", [("wo", 512), ("down", 1024), ("wo", 2048), ("wo", 4096)])
def test_matmul_reduce_scatter_decoupled(mesh_device, op, S):
    check_rs(mesh_device, op, S, "decoupled")


@MESH
@PARAMS
@pytest.mark.timeout(TIMEOUT)
def test_matmul_reduce_scatter_decoupled_even_chunks(mesh_device):
    """X5: the decoupled RS's bank pairs need even chunk rows; the plan search keeps them (_ccl.rsd_mult), so down at
    S = 4096 plans 2 even M chunks (48 + 80 rows) and runs; S = 32 (one tile row) has no such plan: priced inf (never
    chosen) and forcing it raises instead of falling back silently."""
    from ttnn._experimental.automatmul import _ccl

    cw, _ = rs_weight(mesh_device, "down")
    assert _ccl.rs_prices(cw, 4096)["decoupled"] < math.inf
    check_rs(mesh_device, "down", 4096, "decoupled", calls=1)
    assert _ccl.rs_prices(cw, 32)["decoupled"] == math.inf
    assert _ccl.choose_rs(cw, 32) != "decoupled"
    x, _ = sharded_x(mesh_device, 32, RS["down"][0])
    with pytest.raises(ValueError):
        rs_call(x, cw, "decoupled")
    cw._calls.clear()


@MESH
@PARAMS
@pytest.mark.timeout(TIMEOUT)
@pytest.mark.parametrize("place, noc", [("rows", "0"), ("row", "1")], ids=["rows_noc0", "row_noc1"])
@pytest.mark.parametrize("fin", ["1", "0"], ids=["finishers", "no_finishers"])
def test_matmul_reduce_scatter_decoupled_stress(mesh_device, place, noc, fin):
    """Fresh activation every call (8 calls; the persistent P / R and the workers' counters reused), with the route-
    priced placement (workers in distinct rows, senders on NoC0) and the historical one (one row, NoC1)."""
    cw, _ = rs_weight(mesh_device, "wo")
    cw._calls.clear()
    with forced(XRD_PLACE=place, XRD_NOC=noc, XRD_FIN=fin):
        check_rs(mesh_device, "wo", 256, "decoupled", calls=8)
    cw._calls.clear()


# ------------------------------------------------------------------------------------------------ traced replay
@MESH
@PARAMS
@pytest.mark.timeout(TIMEOUT)
def test_ccl_traced(mesh_device):
    """Both fused calls captured in one trace (after an eager warm-up call, which creates the global semaphores and the
    persistent buffers) and replayed twice; the replay's outputs match torch."""
    mesh = mesh_device
    Kf, Nn, _, _, _, _ = AG["gdn_out"]
    cw, ref = ag_weight(mesh, "gdn_out")
    K, Nf, _, _, _ = RS["wo"]
    rw, Ws = rs_weight(mesh, "wo")
    S = 256
    x, xb = sharded_x(mesh, S, Kf // N)
    xr, xrb = sharded_x(mesh, S, K, seed=7)
    y = ag_call(x, cw, "fused")
    z = rs_call(xr, rw, "fused")
    zd = rs_call(xr, rw, "decoupled")
    ttnn.synchronize_device(mesh)
    tid = ttnn.begin_trace_capture(mesh, cq_id=0)
    y = ag_call(x, cw, "fused")
    z = rs_call(xr, rw, "fused")
    zd = rs_call(xr, rw, "decoupled")
    ttnn.end_trace_capture(mesh, tid, cq_id=0)
    for _ in range(2):
        ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
    f = torch.cat(xb, dim=-1)
    Nb = Nf // N
    part = sum(xrb[q] @ Ws[q] for q in range(N))
    gy, gz, gd = per_die(y), per_die(z), per_die(zd)
    for r in range(N):
        assert pcc(gy[r].reshape(S, Nn), ref(f, r)) >= 0.999
        assert pcc(gz[r].reshape(S, Nb), part[:, r * Nb:(r + 1) * Nb]) >= 0.999
        assert pcc(gd[r].reshape(S, Nb), part[:, r * Nb:(r + 1) * Nb]) >= 0.999
    ttnn.release_trace(mesh, tid)


# ------------------------------------------------------------------------------------------------ per-core-args launch
@MESH
@PARAMS
@pytest.mark.timeout(TIMEOUT)
@pytest.mark.parametrize("mode", ["argtab0", "mixed"])
def test_ccl_per_core_args(mesh_device, mode, monkeypatch):
    """X7 (rc7c): the per-die programs' per-core-args launch (the C++ mesh launch's MeshProgramDescriptor path, taken
    when a kernel's table is refused: ARGTAB=0, a full store, or N13's growth chunk under a caller L1 buffer). "argtab0":
    every kernel keeps per-core args; "mixed": every other table placement is refused, so tables and per-core args mix
    in one program. Each path is called three times with its io tensors at new addresses (a DRAM tensor held in between
    shifts them; rc7c kept the first call's addresses: fused RS hangs, garbage), then once in a traced replay."""
    # (C++ op: "mixed" refuses every other table placement with the debug hook ARGTAB=alt)
    mesh = mesh_device
    Kf, Nn, _, _, _, _ = AG["gdn_out"]
    cw, ref = ag_weight(mesh, "gdn_out")
    K, Nf, _, _, _ = RS["wo"]
    rw, Ws = rs_weight(mesh, "wo")
    Nb = Nf // N
    cw._calls.clear()
    rw._calls.clear()
    S = 256
    calls = [("ag", "fused"), ("rs", "fused"), ("rs", "decoupled")]
    held = []
    with forced(ARGTAB="0" if mode == "argtab0" else "alt"):
        for i in range(3):
            for kind, path in calls:
                if kind == "ag":
                    x, xb = sharded_x(mesh, S, Kf // N, seed=11 + i)
                    y = ag_call(x, cw, path)
                    want = [ref(torch.cat(xb, dim=-1), r) for r in range(N)]
                    w = Nn
                else:
                    x, xb = sharded_x(mesh, S, K, seed=21 + i)
                    y = rs_call(x, rw, path)
                    part = sum(xb[q] @ Ws[q] for q in range(N))
                    want = [part[:, r * Nb:(r + 1) * Nb] for r in range(N)]
                    w = Nb
                got = per_die(y)
                for r in range(N):
                    p = pcc(got[r].reshape(S, w), want[r])
                    assert p >= 0.999, f"{mode} {kind} {path} call {i} die {r}: PCC {p:.6f}"
                held.append(ttnn.from_torch(torch.zeros(1, 1, 32 * (i + 1), 4096), dtype=ttnn.bfloat16,
                                            layout=ttnn.TILE_LAYOUT, device=mesh,
                                            memory_config=ttnn.DRAM_MEMORY_CONFIG))  # next call's io elsewhere
                ttnn.deallocate(y)
                ttnn.deallocate(x)
        if mode == "argtab0":  # every fused program went through the per-core-args (MeshProgramDescriptor) path
            for c in (cw, rw):
                for ent in c._calls.values():
                    for ln in getattr(ent[1], "launchers", None) or []:
                        assert not ln.spmd and ln.core_slots
        x, xb = sharded_x(mesh, S, Kf // N, seed=31)
        xr, xrb = sharded_x(mesh, S, K, seed=32)
        ag_call(x, cw, "fused")
        rs_call(xr, rw, "fused")
        ttnn.synchronize_device(mesh)
        tid = ttnn.begin_trace_capture(mesh, cq_id=0)
        y = ag_call(x, cw, "fused")
        z = rs_call(xr, rw, "fused")
        ttnn.end_trace_capture(mesh, tid, cq_id=0)
        ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
        f = torch.cat(xb, dim=-1)
        part = sum(xrb[q] @ Ws[q] for q in range(N))
        gy, gz = per_die(y), per_die(z)
        for r in range(N):
            assert pcc(gy[r].reshape(S, Nn), ref(f, r)) >= 0.999
            assert pcc(gz[r].reshape(S, Nb), part[:, r * Nb:(r + 1) * Nb]) >= 0.999
        ttnn.release_trace(mesh, tid)
    cw._calls.clear()
    rw._calls.clear()


# ------------------------------------------------------------------------------------------------ x placement (FIX-1)
def placed_x(mesh, S, K, kind, seed=1):
    """sharded_x moved to `kind`: "dram" (as is), "l1" (L1 interleaved) or "l1_width" (L1 width-sharded over 8 cores)."""
    x, xb = sharded_x(mesh, S, K, seed)
    if kind == "dram":
        return x, xb
    if kind == "l1":
        mc = ttnn.L1_MEMORY_CONFIG
    else:
        crs = ttnn.num_cores_to_corerangeset(8, mesh.compute_with_storage_grid_size(), True)
        mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1,
                               ttnn.ShardSpec(crs, (S, K // 8), ttnn.ShardOrientation.ROW_MAJOR))
    y = ttnn.to_memory_config(x, mc)
    ttnn.deallocate(x)
    return y, xb


@MESH
@PARAMS
@pytest.mark.timeout(TIMEOUT)
@pytest.mark.parametrize("kind", ["l1", "l1_width"])
@pytest.mark.parametrize("path", ["fused", "split"])
def test_all_gather_matmul_x_placement(mesh_device, path, kind):
    """FIX-1 (2026-11-27): both AG paths read x as DRAM-interleaved pages; an L1-interleaved or L1-sharded x used to be
    read as if it were DRAM (wrong results), and the call cache ignored x's placement. Now it is copied to DRAM first
    and the cache keys on (buffer type, layout). One call shape, the placement alternating DRAM / kind / DRAM; the
    caller's x stays allocated."""
    mesh, op, S = mesh_device, "gdn_out", 128
    Kf, Nn, _, _, _, floor = AG[op]
    cw, ref = ag_weight(mesh, op)
    for i, k in enumerate(["dram", kind, "dram"]):
        x, xb = placed_x(mesh, S, Kf // N, k, seed=40 + i)
        y = ag_call(x, cw, path)
        assert x.is_allocated()
        f = torch.cat(xb, dim=-1)
        got = per_die(y)
        for r in range(N):
            p = pcc(got[r].reshape(S, Nn), ref(f, r))
            assert p >= floor, f"{path} x {k} call {i} die {r}: PCC {p:.6f} < {floor}"
        ttnn.deallocate(y)
        ttnn.deallocate(x)


@MESH
@PARAMS
@pytest.mark.timeout(TIMEOUT)
@pytest.mark.parametrize("kind", ["l1", "l1_width"])
@pytest.mark.parametrize("path", ["fused", "decoupled", "split"])
def test_matmul_reduce_scatter_x_placement(mesh_device, path, kind):
    """FIX-1 (2026-11-27): the fused RS paths read x as interleaved pages with the in0 sender's IN0_DRAM fixed at build
    (sharded x: wrong; an L1 call after a DRAM one: DRAM reads of an L1 address). Now they copy x to DRAM interleaved
    and the cache keys on its placement; the split path passes x to automatmul.matmul as it is."""
    mesh, op, S = mesh_device, "wo", 256
    K, Nf, _, _, floor = RS[op]
    Nb = Nf // N
    cw, Ws = rs_weight(mesh, op)
    for i, k in enumerate(["dram", kind, "dram"]):
        x, xb = placed_x(mesh, S, K, k, seed=50 + i)
        y = rs_call(x, cw, path)
        assert x.is_allocated()
        part = sum(xb[q] @ Ws[q] for q in range(N))
        got = per_die(y)
        for r in range(N):
            p = pcc(got[r].reshape(S, Nb), part[:, r * Nb:(r + 1) * Nb])
            assert p >= floor, f"{path} x {k} call {i} die {r}: PCC {p:.6f} < {floor}"
        ttnn.deallocate(y)
        ttnn.deallocate(x)


@MESH
@PARAMS
@pytest.mark.timeout(TIMEOUT)
def test_ccl_input_checks(mesh_device):
    """FIX-1: refused before anything runs: RS x whose K is not the weight's per-die K (the fused paths used to read
    past it), x in 16-row tiles, a gather K block that does not divide the slice, a mesh that is not 2D (GCL: any 2D
    mesh's axis runs the collectives; was: not (1, 4))."""
    from ttnn._experimental.automatmul import _ccl

    mesh = mesh_device
    K = RS["wo"][0]
    cw, _ = rs_weight(mesh, "wo")
    x, _ = sharded_x(mesh, 32, K - 64)
    with pytest.raises(ValueError, match="does not match"):
        rs_call(x, cw, "fused")
    ttnn.deallocate(x)
    x16 = ttnn.from_torch(torch.randn(1, 1, 32, N * K), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                          mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=3), tile=ttnn.Tile((16, 32)))
    with pytest.raises(ValueError, match="32x32 tiles"):
        rs_call(x16, cw, "fused")
    ttnn.deallocate(x16)
    Kf, Nn = AG["gdn_out"][:2]
    with pytest.raises(ValueError, match="kbw"):
        amm().prepare_ag_weight(mesh, [torch.randn(Kf, Nn) for _ in range(N)], kbw=5)

    class Mesh3D:
        shape = (1, 2, 2)

    with pytest.raises(ValueError, match="2D mesh"):
        _ccl._mesh_check(Mesh3D())
