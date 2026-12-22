# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
import math

import pytest
import torch

import ttnn
from models.common.utility_functions import is_blackhole

pytestmark = pytest.mark.skipif(not is_blackhole(), reason="automatmul targets Blackhole")

DTYPES = {"bf16": ttnn.bfloat16, "bf8": ttnn.bfloat8_b, "bf4": ttnn.bfloat4_b}
# expected PCC floor per weight dtype (bf16 activations, fp32 accumulation)
PCC = {"bf16": 0.999, "bf8": 0.998, "bf4": 0.99}


def pcc(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm()))


def run(device, M, K, N, wdt, fid, in_mc, tile_h=32, plan=None, calls=1):
    torch.manual_seed(0)
    w_t = torch.randn(K, N) / math.sqrt(K)
    w = ttnn.experimental.automatmul.prepare_weight(device, w_t, dtype=DTYPES[wdt], math_fidelity=fid)
    for i in range(calls):
        a_t = torch.randn(1, 1, M, K) * 0.5
        a = ttnn.from_torch(
            a_t,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=in_mc,
            tile=ttnn.Tile((tile_h, 32)),
        )
        y = ttnn.experimental.automatmul.matmul(a, w, plan=plan)
        assert list(y.shape) == [1, 1, M, N]
        got = ttnn.to_torch(y).float()
        ref = a_t.float() @ w_t.float()
        p = pcc(got, ref)
        assert p >= PCC[wdt], f"call {i}: PCC {p:.5f} < {PCC[wdt]} ({w.last_info.get('mode')})"
        ttnn.deallocate(y)
        ttnn.deallocate(a)
    return w


# (K, N): wide / narrow / odd tile counts / N not a multiple of 32 per strip
SHAPES = [(2560, 4160), (4096, 2048), (1024, 512), (2560, 1000), (5120, 2880)]



def dram_sharded(device, w_t, dtype=ttnn.bfloat8_b):
    """tt-metal's DRAM-sharded weight [1, 1, K, N] (WIDTH_SHARDED over the 8 banks, N = 8 equal shards), as models build
    it for ttnn.linear; automatmul reads it in place"""
    K, N = w_t.shape
    assert N % 256 == 0, N
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 0))})
    mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.DRAM,
                           ttnn.ShardSpec(grid, (K, N // 8), ttnn.ShardOrientation.ROW_MAJOR))
    return ttnn.from_torch(w_t.reshape(1, 1, K, N), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mc)

@pytest.mark.parametrize("K, N", SHAPES)
@pytest.mark.parametrize("M", [1, 8, 32, 64, 128, 512])
@pytest.mark.parametrize("in_mc", [ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG], ids=["dram", "l1"])
def test_automatmul_bf8_lofi(device, M, K, N, in_mc):
    if in_mc == ttnn.L1_MEMORY_CONFIG and M * K * 2 > 4 << 20:
        pytest.skip("activation too large for L1")
    run(device, M, K, N, "bf8", "LoFi", in_mc)


@pytest.mark.parametrize(
    "wdt, fid",
    [("bf16", "HiFi4"), ("bf16", "HiFi2"), ("bf16", "LoFi"), ("bf8", "HiFi2"), ("bf8", "HiFi4"), ("bf4", "LoFi")],
)
@pytest.mark.parametrize("M", [1, 32, 128, 1024])
def test_automatmul_precisions(device, M, wdt, fid):
    run(device, M, 2560, 4160, wdt, fid, ttnn.DRAM_MEMORY_CONFIG)


@pytest.mark.parametrize("M, tile_h", [(1, 8), (8, 8), (16, 16), (12, 16)])
def test_automatmul_tiny_tiles(device, M, tile_h):
    run(device, M, 2560, 4160, "bf8", "LoFi", ttnn.DRAM_MEMORY_CONFIG, tile_h=tile_h)


@pytest.mark.parametrize("M, plan", [(128, "2D"), (128, "BANDS"), (256, 2), (64, 1)])
def test_automatmul_forced_paths(device, M, plan):
    run(device, M, 2560, 4160, "bf8", "LoFi", ttnn.DRAM_MEMORY_CONFIG, plan=plan)


@pytest.mark.parametrize("hook", [None, "2:1:2", "1:2:2", "2:3"], ids=["default", "nob_m", "nob_n", "nob_mn"])
def test_automatmul_nob(device, hook):
    """NOB1 (DESIGN.md 2.110): interleaved output blocks (nob / nobw, the posted writers + fence). M 4096 K 2560 N 4160
    bf8 LoFi plans nob by default where the clock sits at the floor (a 75 W Galaxy die); debug hook 2D_NOB=m[:w[:min]]
    runs the nob pass on any die and narrows it to one form (M blocks, N blocks, both). Two calls: the second replays
    the cached program."""
    from ttnn._experimental.automatmul import _debug

    if hook is None:
        w = run(device, 4096, 2560, 4160, "bf8", "LoFi", ttnn.DRAM_MEMORY_CONFIG, calls=2)
    else:
        with _debug.force(**{"2D_NOB": hook}):
            w = run(device, 4096, 2560, 4160, "bf8", "LoFi", ttnn.DRAM_MEMORY_CONFIG, calls=2)
    assert w.last_info.get("mode") == "2D", w.last_info


# NOB2 (DESIGN.md 2.112): interleaved output blocks on a weight read tile by tile (no strips: an in-place interleaved
# weight with ceil(N / 32) % 8 != 0, or [N, K]); the planner picks these at a pinned clock / the 75 W Galaxy floor.
# (M, K, N, wdt, fid, transposed weight, chunk: ibw, sub_h, sub_w, pcm, pcn, tr, nob, nobw)
NOB_IL = {
    # the 75 W Galaxy / pin-1000 split-arm pick of a gather M 4096 K 6144 N 640: M blocks, transposed grid
    "m_tr": (4096, 6144, 640, "bf8", "HiFi2", False, (8, 1, 2, 6, 2, True, 2, 1)),
    # N blocks: the last grid column's second N block lies wholly past N (82 tiles = 10 x 8 + 2): not read, not written
    "n_pad": (4096, 5120, 2600, "bf8", "HiFi2", False, (8, 1, 2, 13, 4, False, 1, 2)),
    # both, the pin-1000 q4_mlp_gu split-arm pick's geometry (N 8704 there is read tile by tile for its SwiGLU pairs;
    # here N 8640 = 270 tiles, not a multiple of 8 banks, so a plain weight is read so too; last column 18 tiles)
    "mn_tr": (4096, 5120, 8640, "bf4", "LoFi", False, (16, 1, 2, 6, 14, True, 2, 2)),
    # an [N, K] weight (transpose_b): the next N block is pcn Kt tiles on
    "n_trb": (2048, 2048, 2600, "bf8", "HiFi2", True, (8, 1, 2, 7, 4, False, 1, 2)),
}


@pytest.mark.parametrize("case", list(NOB_IL))
def test_automatmul_nob_il(device, case):
    """NOB2: the 2D in1 sender's tile-by-tile read with AMM_NOB (it failed to compile before: the full N blocks' args
    were declared on the strip path only), built through the explicit chunk API so the geometry is fixed. Two calls."""
    import ttnn._experimental.automatmul as amm

    M, K, N, wdt, fid, trb, (ibw, sh, sw, pcm, pcn, tr, nob, nobw) = NOB_IL[case]
    g = device.compute_with_storage_grid_size()
    Mt, Nt = M // 32, (N + 31) // 32
    nbx, nby = -(-Nt // (pcn * nobw)), -(-Mt // (pcm * nob))
    if (nby > g.x or nbx > g.y) if tr else (nbx > g.x or nby > g.y):
        pytest.skip(f"grid {g.x}x{g.y} too small for {nbx}x{nby}")
    torch.manual_seed(0)
    w_t = torch.randn(K, N) / math.sqrt(K)
    wm = ttnn.from_torch(w_t.t().contiguous() if trb else w_t, dtype=DTYPES[wdt], layout=ttnn.TILE_LAYOUT,
                         device=device)
    w = amm._raw_weight(wm, fid, transposed=trb)
    assert w.layout.il, f"{case}: the weight is not read tile by tile"
    ch = amm._op().Automatmul2DChunk(Mt=Mt, Nt=Nt, ibw=ibw, sub_h=sh, sub_w=sw, pcm=pcm, pcn=pcn, in0="amm", tr=tr,
                                      nob=nob, nobw=nobw)
    for i in range(2):
        a_t = torch.randn(1, 1, M, K) * 0.5
        a = ttnn.from_torch(a_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
        y = amm._op().automatmul_2d(a, wm, w.layout, [ch], kernel_dir=amm.KDIR)
        p = pcc(ttnn.to_torch(y).float()[..., :M, :N], a_t.float() @ w_t.float())
        assert p >= PCC[wdt], f"{case} call {i}: PCC {p:.5f}"
        ttnn.deallocate(y)
        ttnn.deallocate(a)


def test_automatmul_debug_hook_program_key(device):
    """a kernel-define-only debug hook (TOUT=reconf: AMM_OUT_RECONF on the BANDS compute kernel, the same launch, the
    same output) must not share the unforced call's program-cache entry (native_launch_hash carries the hook table;
    without it a forced call in one process reran the unforced program). One weight, one activation for every call."""
    from ttnn._experimental.automatmul import _debug

    M, K, N = 128, 2560, 4160
    torch.manual_seed(0)
    w_t = torch.randn(K, N) / math.sqrt(K)
    w = ttnn.experimental.automatmul.prepare_weight(device, w_t, dtype=ttnn.bfloat8_b, math_fidelity="LoFi")
    a_t = torch.randn(1, 1, M, K) * 0.5
    a = ttnn.from_torch(a_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    ref = a_t.float() @ w_t.float()

    def call():
        y = ttnn.experimental.automatmul.matmul(a, w, plan="BANDS")
        p = pcc(ttnn.to_torch(y).float(), ref)
        ttnn.deallocate(y)
        assert p >= PCC["bf8"], f"PCC {p:.5f}"
        return device.num_program_cache_entries()

    call()
    assert w.last_info.get("mode") == "BANDS", w.last_info
    n0 = call()  # warm: the unforced call hits its own entry
    with _debug.force(TOUT="reconf"):
        n1 = call()
    assert n1 > n0, "the forced call reused the unforced call's program (the hook is not in the program key)"
    assert call() == n1, "the unforced call missed its own entry after the forced one"
    ttnn.deallocate(a)


@pytest.mark.parametrize("M, P", [(96, 2), (320, 3), (1024, 7)])
def test_automatmul_uneven_bands(device, M, P):
    """BANDS with a band count that does not divide the row tiles (the last band short)"""
    run(device, M, 2560, 352, "bf8", "HiFi2", ttnn.DRAM_MEMORY_CONFIG, plan=P)


@pytest.mark.parametrize("K, N, wdt, fid", [(2560, 256, "bf8", "HiFi2"), (2560, 352, "bf8", "HiFi2"),
                                            (2560, 256, "bf4", "LoFi")])
@pytest.mark.parametrize("in_mc", [ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG], ids=["dram", "l1"])
def test_automatmul_rows(device, K, N, wdt, fid, in_mc):
    """ROWS (every core computes whole output rows, the weight resident everywhere), forced, at M = 4096"""
    if in_mc == ttnn.L1_MEMORY_CONFIG and N > 256:
        pytest.skip("a 4096 x 2560 activation in L1 leaves no room")
    run(device, 4096, K, N, wdt, fid, in_mc, plan="ROWS", calls=2)


def test_automatmul_rows_refused(device):
    """ROWS needs the weight resident in L1 next to the activation: a 2.6 MB bf16 weight is refused, not run"""
    w = ttnn.experimental.automatmul.prepare_weight(device, torch.randn(2560, 512), dtype=ttnn.bfloat16,
                                                    math_fidelity="HiFi4")
    with pytest.raises(ValueError, match="no ROWS config"):
        w.plan(4096, th=32, force="ROWS")


def test_automatmul_rows_chosen(device):
    """the planner takes ROWS where it measured faster (qsa_kv M=4096)"""
    w = ttnn.experimental.automatmul.prepare_weight(device, torch.randn(2560, 256), dtype=ttnn.bfloat8_b,
                                                    math_fidelity="HiFi2")
    p, _ = w.plan(4096, th=32)
    assert p.mode == "ROWS"


@pytest.mark.parametrize("plan", ["P1c1k4", "P1c1k5", "P1c1k8", "P1c1k10"])
@pytest.mark.parametrize("M", [1, 64])
@pytest.mark.parametrize("in_mc", [ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG], ids=["dram", "l1"])
def test_automatmul_k_split_wide(device, M, plan, in_mc):
    """K splits over 4-10 bands (band 0 adds ks - 1 fp32 partials; qsa_kv's 80 K tiles per bank, QKV)"""
    run(device, M, 2560, 256, "bf8", "HiFi2", in_mc, plan=plan)


@pytest.mark.parametrize("K, N, M", [(16384, 1024, 1), (16384, 1024, 32), (8192, 2048, 32), (14336, 4096, 8)])
def test_automatmul_k_split(device, K, N, M):
    # long K at decode: shapes where the planner considers the 2-band K split (fp32 partials added by band 0)
    run(device, M, K, N, "bf8", "HiFi2", ttnn.DRAM_MEMORY_CONFIG)


@pytest.mark.parametrize("K, N, M", [(4096, 14336, 128), (4096, 14336, 256), (4096, 8000, 128), (2560, 8192, 128)])
def test_automatmul_column_split(device, K, N, M):
    # compute-bound mid M: shapes where the planner shares each strip between 2-3 cores of a band
    run(device, M, K, N, "bf8", "LoFi", ttnn.DRAM_MEMORY_CONFIG)


@pytest.mark.parametrize("M", [1, 128, 1024])
def test_automatmul_program_reuse(device, M):
    """Repeated calls reuse the cached program with new input / output addresses."""
    run(device, M, 2560, 4160, "bf8", "LoFi", ttnn.DRAM_MEMORY_CONFIG, calls=3)


@pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
@pytest.mark.parametrize("shard", [None, 1, 0], ids=["replicated", "column_parallel", "row_parallel"])
@pytest.mark.parametrize("M", [1, 128, 1024])
def test_automatmul_mesh(mesh_device, shard, M):
    """1x4 mesh: per-device weight shards like ttnn.ShardTensorToMesh; replicated activation, per-device outputs."""
    nd = mesh_device.get_num_devices()
    K, N = 2560, 4160 * nd if shard == 1 else 4160
    K = K * nd if shard == 0 else K
    torch.manual_seed(0)
    w_t = torch.randn(K, N) / math.sqrt(K)
    w = ttnn.experimental.automatmul.prepare_weight(
        mesh_device, w_t, dtype=ttnn.bfloat8_b, math_fidelity="HiFi2", mesh_shard_dim=shard
    )
    a_t = torch.randn(1, 1, M, K) * 0.5
    if shard == 0:  # row-parallel: device d gets its K slice of the activation
        a = ttnn.from_torch(
            a_t,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh_device,
            mesh_mapper=ttnn.ShardTensorToMesh(mesh_device, dim=-1),
        )
    else:
        a = ttnn.from_torch(
            a_t,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh_device,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        )
    y = ttnn.experimental.automatmul.matmul(a, w)
    got = ttnn.to_torch(y, mesh_composer=ttnn.ConcatMeshToTensor(mesh_device, dim=0)).float()  # [nd, 1, M, N/d]
    for d in range(nd):
        if shard == 1:
            ref = a_t @ w_t[:, d * (N // nd) : (d + 1) * (N // nd)]
        elif shard == 0:
            ref = a_t[..., d * (K // nd) : (d + 1) * (K // nd)] @ w_t[d * (K // nd) : (d + 1) * (K // nd)]
        else:
            ref = a_t @ w_t
        p = pcc(got[d], ref)
        assert p >= PCC["bf8"], f"device {d}: PCC {p:.5f}"


def mesh_fp32_case(mesh_device, shard, M):
    """A float32 weight on a mesh (prepare_weight(dtype=float32): DRAM-interleaved float32 per device, read in place):
    replicated, column- or row-parallel, as ttnn.matmul takes a float32 weight on a mesh."""
    nd = mesh_device.get_num_devices()
    K, N = 1024, 1024 * nd if shard == 1 else 1024
    K = K * nd if shard == 0 else K
    torch.manual_seed(0)
    w_t = torch.randn(K, N) / math.sqrt(K)
    w = ttnn.experimental.automatmul.prepare_weight(mesh_device, w_t, dtype=ttnn.float32, math_fidelity="HiFi4",
                                                    mesh_shard_dim=shard)
    a_t = torch.randn(1, 1, M, K) * 0.5
    mapper = ttnn.ShardTensorToMesh(mesh_device, dim=-1) if shard == 0 else ttnn.ReplicateTensorToMesh(mesh_device)
    a = ttnn.from_torch(a_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh_device, mesh_mapper=mapper)
    a_q = ttnn.to_torch(a, mesh_composer=ttnn.ConcatMeshToTensor(mesh_device, dim=0)).float()
    y = ttnn.experimental.automatmul.matmul(a, w)
    got = ttnn.to_torch(y, mesh_composer=ttnn.ConcatMeshToTensor(mesh_device, dim=0)).float()
    for d in range(nd):
        if shard == 1:
            ref = a_q[d] @ w_t[:, d * (N // nd) : (d + 1) * (N // nd)]
        elif shard == 0:
            ref = a_q[d] @ w_t[d * (K // nd) : (d + 1) * (K // nd)]
        else:
            ref = a_q[d] @ w_t
        p = pcc(got[d], ref)
        assert p >= 0.999, f"device {d}: PCC {p:.5f}"


@pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
@pytest.mark.parametrize("shard", [None, 1, 0], ids=["replicated", "column_parallel", "row_parallel"])
@pytest.mark.parametrize("M", [32, 512])
def test_automatmul_mesh_fp32(mesh_device, shard, M):
    mesh_fp32_case(mesh_device, shard, M)


@pytest.mark.parametrize("K, N", [(2560, 4352), (2560, 256), (4096, 2048)])
@pytest.mark.parametrize("M", [1, 32, 128, 1024])
def test_automatmul_dram_sharded(device, M, K, N):
    """tt-metal's standard DRAM-sharded weight, read in place by the same kernels."""
    torch.manual_seed(0)
    w_t = torch.randn(K, N) / math.sqrt(K)
    w = ttnn.experimental.automatmul.prepare_weight(device, dram_sharded(device, w_t), math_fidelity="HiFi2")
    a_t = torch.randn(1, 1, M, K) * 0.5
    a = ttnn.from_torch(a_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    got = ttnn.to_torch(ttnn.experimental.automatmul.matmul(a, w)).float()
    assert pcc(got, a_t @ w_t) >= PCC["bf8"]


def _uneven_dram_ws(device, K, N, shard_w, dtype=ttnn.bfloat8_b):
    """a DRAM WIDTH_SHARDED weight over the 8 banks with shard [K, shard_w] whose last shard is partial"""
    torch.manual_seed(0)
    w_t = torch.randn(K, N) / math.sqrt(K)
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 0))})
    mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.DRAM,
                           ttnn.ShardSpec(grid, (K, shard_w), ttnn.ShardOrientation.ROW_MAJOR))
    return w_t, ttnn.from_torch(w_t.reshape(1, 1, K, N), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device,
                                memory_config=mc)


@pytest.mark.parametrize("M, in_l1ws", [(1, False), (32, False), (32, True), (256, False), (2048, False)])
def test_automatmul_uneven_dram_sharded_weight(device, M, in_l1ws):
    """Llama-70B BH Galaxy (W1W3_RING_MEMCFG; CMP l70_ff1_p2k): a 2048 x 3584 bf8 weight WIDTH_SHARDED over the 8 DRAM
    banks as 8 x 480 columns (15 tiles per bank, 7 in the last). Read in place (rows 15 tiles apart, the last bank's
    strips cut at column 112); before IO it stopped with a TT_FATAL in weight_prep."""
    amm = ttnn.experimental.automatmul
    K, N = 2048, 3584
    w_t, t = _uneven_dram_ws(device, K, N, 480)
    mc = ttnn.DRAM_MEMORY_CONFIG
    if in_l1ws:
        grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 1))})
        mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1,
                               ttnn.ShardSpec(grid, (32, K // 16), ttnn.ShardOrientation.ROW_MAJOR))
    a_t = torch.randn(1, 1, M, K) * 0.5
    a = ttnn.from_torch(a_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mc)
    y = amm.linear(a, t)
    assert list(y.shape) == [1, 1, M, N]
    w = amm._raw_weight(t, None)
    assert w.layout_kind == "dram_sharded"
    assert [s for s in w.last_info["io"] if not s.startswith("route:")] == []
    p = pcc(ttnn.to_torch(y).float(), a_t @ w_t)
    assert p >= PCC["bf8"], f"PCC {p:.5f} ({w.last_info})"
    assert amm.prepare_weight(device, t, math_fidelity="HiFi2").layout_kind == "dram_sharded"  # in place, no copy


def test_automatmul_uneven_dram_sharded_weight_three_widths(device):
    """an uneven DRAM-sharded weight whose cut last shard leaves strips of three widths (N = 3400 as 8 x 480: 2 of 15
    tiles in bank 7). Refused before NAT6; since NAT6 F15 / F16 (DESIGN.md, SUPPORT_MATRIX "native") read in place tile
    by tile through its TensorAccessor, no conversion (REL3 2026-12-19: Galaxy 297213 found the old refusal test stale).
    prepare_weight keeps it in place too (layout_kind "dram_sharded", as test_automatmul_uneven_dram_sharded_weight)."""
    amm = ttnn.experimental.automatmul
    K, N = 1024, 3400
    w_t, t = _uneven_dram_ws(device, K, N, 480)
    a_t = torch.randn(1, 1, 32, K) * 0.5
    a = ttnn.from_torch(a_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    y = amm.linear(a, t)
    assert list(y.shape) == [1, 1, 32, N]
    info = amm._raw_weight(t, None).last_info or {}  # (as test_automatmul_uneven_dram_sharded_weight)
    assert [s for s in (info.get("io") or []) if not s.startswith("route:")] == [], info.get("io")
    p = pcc(ttnn.to_torch(y).float(), a_t @ w_t)
    assert p >= PCC["bf8"], f"PCC {p:.5f} ({info})"
    w = amm.prepare_weight(device, t, math_fidelity="HiFi2")
    assert w.layout_kind == "dram_sharded"  # in place, no copy (Galaxy 297901)
    assert pcc(ttnn.to_torch(amm.linear(a, w)).float(), a_t @ w_t) >= PCC["bf8"]


@pytest.mark.parametrize("M", [1, 256])
def test_automatmul_wraps_ttnn_weight(device, M):
    """An existing ttnn DRAM-sharded weight (as models create it for ttnn.linear) is used in place."""
    K, N, banks = 2560, 4160, 8
    torch.manual_seed(0)
    w_t = torch.randn(K, N) / math.sqrt(K)
    bw = -(-N // (32 * banks)) * 32
    wp = torch.zeros(1, 1, K, bw * banks)
    wp[..., :N] = w_t
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(banks - 1, 0))})
    mc = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.DRAM,
        ttnn.ShardSpec(grid, (K, bw), ttnn.ShardOrientation.ROW_MAJOR),
    )
    wd = ttnn.from_torch(wp, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mc)
    w = ttnn.experimental.automatmul.prepare_weight(device, wd, math_fidelity="HiFi2")
    a_t = torch.randn(1, 1, M, K) * 0.5
    a = ttnn.from_torch(a_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    got = ttnn.to_torch(ttnn.experimental.automatmul.matmul(a, w)).float()[..., :N]
    assert pcc(got, a_t @ w_t) >= PCC["bf8"]


# VOC (2026-11-26): strip widths with no common weight ring within the ring budget (w / w + 1 with w > 8: 9 / 10 at
# 4096 x 9728; the vocabulary head's 60 / 61 at 5120 x 62080) run on slot-padded rings (bands_geometry width_rings / ring_slot,
# AMM_WSLOT in wstream.cpp / compute.cpp): decode (P1), M bands with forwarding partners (P2, P3), the K split, L1 input,
# fp32 output and the L1-sharded GATHER program.
@pytest.mark.parametrize("M, plan, in_l1", [(1, "P1c1k1", False), (32, "P1c1k1", False), (8, "P1c1k1", True),
                                            (128, "P2c1k1", False), (128, "P1c1k2", False), (256, "P3c1k1", False)])
def test_automatmul_padded_ring(device, M, plan, in_l1):
    w = run(device, M, 4096, 9728, "bf8", "HiFi2", ttnn.L1_MEMORY_CONFIG if in_l1 else ttnn.DRAM_MEMORY_CONFIG,
            plan=plan, calls=2)
    assert w.last_info["mode"] == "BANDS" and w.last_info["wslot"] == 10, w.last_info


def test_automatmul_padded_ring_fp32_out_and_gather(device):
    torch.manual_seed(0)
    K, N, M = 4096, 9728, 32
    w_t = torch.randn(K, N) / math.sqrt(K)
    w = ttnn.experimental.automatmul.prepare_weight(device, w_t, dtype=ttnn.bfloat8_b, math_fidelity="HiFi2")
    a_t = torch.randn(1, 1, M, K) * 0.5
    ref = a_t.float() @ w_t.float()
    a = ttnn.from_torch(a_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    y = ttnn.experimental.automatmul.matmul(a, w, dtype=ttnn.float32, plan="P1c1k1")
    assert y.dtype == ttnn.float32 and w.last_info["wslot"] == 10
    assert pcc(ttnn.to_torch(y).float(), ref) >= PCC["bf8"]
    g = device.compute_with_storage_grid_size()
    smc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1, ttnn.ShardSpec(
        ttnn.num_cores_to_corerangeset(8, g, True), (32, K // 8), ttnn.ShardOrientation.ROW_MAJOR))
    a_s = ttnn.from_torch(a_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=smc)
    y = ttnn.experimental.automatmul.matmul(a_s, w, plan="gather:P=1,cs=1,ks=1")
    assert w.last_info["mode"] == "L1S_GATHER" and w.last_info["wslot"] == 10, w.last_info
    assert pcc(ttnn.to_torch(y).float(), ref) >= PCC["bf8"]


@pytest.mark.parametrize("M", [1, 32, 128])
def test_automatmul_vocab_head(device, M):
    """Qwen3.8-27B's vocabulary head per die, 5120 x 62080 (Nt 1940: strips of 60 / 61 tiles), one call (DESIGN G29)"""
    w = run(device, M, 5120, 62080, "bf8", "HiFi2", ttnn.DRAM_MEMORY_CONFIG)
    assert w.last_info["mode"] == "BANDS", w.last_info


def test_automatmul_vocab_head_ttnn_weight(device):
    """the same head as tt-metal's DRAM-sharded weight (8 shards of 243 tiles, N padded to 62208), read in place"""
    K, N, banks = 5120, 62080, 8
    torch.manual_seed(0)
    w_t = torch.randn(K, N) / math.sqrt(K)
    bw = -(-N // (32 * banks)) * 32
    wp = torch.zeros(1, 1, K, bw * banks)
    wp[..., :N] = w_t
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(banks - 1, 0))})
    mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.DRAM,
                           ttnn.ShardSpec(grid, (K, bw), ttnn.ShardOrientation.ROW_MAJOR))
    wd = ttnn.from_torch(wp, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mc)
    w = ttnn.experimental.automatmul.prepare_weight(device, wd, math_fidelity="HiFi2")
    a_t = torch.randn(1, 1, 8, K) * 0.5
    a = ttnn.from_torch(a_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    got = ttnn.to_torch(ttnn.experimental.automatmul.matmul(a, w)).float()[..., :N]
    assert pcc(got, a_t @ w_t) >= PCC["bf8"]


# ------------------------------------------------------------------------------------------------ input checks (FIX)
def _dram_out(device, shape, dtype):
    return ttnn.allocate_tensor_on_device(
        ttnn.TensorSpec(ttnn.Shape(shape), dtype, ttnn.TILE_LAYOUT, buffer_type=ttnn.BufferType.DRAM), device)


def test_automatmul_output_tensor_checked(device):
    """FIX-5 (2026-11-27): a preallocated output must have the default output's shape, dtype and tile; a wrong one is
    refused, also after its call signature was memoized (the call cache used to key only on the output's memory config,
    so a float32 output of the right shape replayed the bf16 call's programs into it)."""
    amm = ttnn.experimental.automatmul
    torch.manual_seed(0)
    M, K, N = 32, 2560, 1024
    w_t = torch.randn(K, N) / math.sqrt(K)
    w = amm.prepare_weight(device, w_t, dtype=ttnn.bfloat8_b, math_fidelity="HiFi2")
    a_t = torch.randn(1, 1, M, K) * 0.5
    a = ttnn.from_torch(a_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    good = _dram_out(device, [1, 1, M, N], ttnn.bfloat16)
    for _ in range(2):  # the second call replays the memoized one
        y = amm.matmul(a, w, output_tensor=good)
        assert y is good
        assert pcc(ttnn.to_torch(y).float(), a_t @ w_t) >= PCC["bf8"]
    # IO (2026-12-01): a float32 output_tensor without dtype= is filled as float32 (dtype defaults to the output's)
    y = amm.matmul(a, w, output_tensor=_dram_out(device, [1, 1, M, N], ttnn.float32))
    assert y.dtype == ttnn.float32 and pcc(ttnn.to_torch(y).float(), a_t @ w_t) >= PCC["bf8"]
    for shape, dt in (([1, 1, M, N + 256], ttnn.bfloat16), ([1, 1, 2 * M, N], ttnn.bfloat16)):
        bad = _dram_out(device, shape, dt)
        with pytest.raises(ValueError, match="output_tensor must be"):
            amm.matmul(a, w, output_tensor=bad)
        ttnn.deallocate(bad)
    y = amm.matmul(a, w, output_tensor=_dram_out(device, [1, 1, M, N], ttnn.float32), dtype=ttnn.float32)
    assert y.dtype == ttnn.float32 and pcc(ttnn.to_torch(y).float(), a_t @ w_t) >= PCC["bf8"]


def test_automatmul_tile_width_checked(device):
    """FIX-5: the call cache keys on the whole input tile shape: after a 32x32-tile call is memoized, an input of the
    same shape in 32x16 tiles must not replay the 32x32 programs over 32x16 tiles: it is refused (IO, 2026-12-01: not
    converted either, since ttnn's device untilize returns wrong data for 32x16 tiles)."""
    amm = ttnn.experimental.automatmul
    torch.manual_seed(0)
    M, K, N = 32, 2560, 1024
    w_t = torch.randn(K, N) / math.sqrt(K)
    w = amm.prepare_weight(device, w_t, dtype=ttnn.bfloat8_b, math_fidelity="HiFi2")
    a_t = torch.randn(1, 1, M, K) * 0.5
    a = ttnn.from_torch(a_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    for _ in range(2):
        ttnn.deallocate(amm.matmul(a, w))
    try:
        a16 = ttnn.from_torch(a_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, tile=ttnn.Tile((32, 16)))
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"no 32x16 bf16 tiles in this tt-metal: {e}")
    with pytest.raises(ValueError, match="tile width must be 32"):
        amm.matmul(a16, w)
