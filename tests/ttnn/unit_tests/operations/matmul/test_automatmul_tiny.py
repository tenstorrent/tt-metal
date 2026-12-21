"""TINY (DESIGN.md 2.71): tt-metal's tiny activation tiles (8x32, 16x32) through every BANDS plan the op can build.

The bug (NAT5's diag3, QB2 291068): bands::shape5 turned a given 8-row tile height into 16 whenever the shape spilled
its Dst (m_r x the widest strip > 8 tiles) or split K, so forced plan strings (P<P>c<cs>k<ks>) and the fused MLP built a
16-row program over 8x32-tile pages (PCC 0.03-0.13, bf16 too). The unforced walk skipped those shapes, which left 8-row
calls with wide strips without a plan (refused). Now the program runs on the input's own tile height: 8-row spill and K
split are native. Checks: accuracy against torch fp32 on the device-quantized operands, and the tile height the program
ran on (last_info tile_h)."""
import math

import pytest
import torch
import torch.nn.functional as F

import ttnn
from models.common.utility_functions import is_blackhole

pytestmark = pytest.mark.skipif(not is_blackhole(), reason="automatmul targets Blackhole")

amm = ttnn.experimental.automatmul
DT = {"bf16": ttnn.bfloat16, "bf8": ttnn.bfloat8_b, "bf4": ttnn.bfloat4_b, "fp32": ttnn.float32}
PCC = {"bf16": 0.999, "bf8": 0.998, "bf4": 0.99, "fp32": 0.999}


def pcc(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm()))


def run(device, M, K, N, th, plan=None, wdt="bf16", odt="bf16", fid="HiFi2", seed=0, idt="bf16", a_mem=None, ret=None):
    torch.manual_seed(seed)
    w_t = torch.randn(K, N) / math.sqrt(K)
    w = ttnn.from_torch(w_t, dtype=DT[wdt], layout=ttnn.TILE_LAYOUT, device=device)
    a = ttnn.from_torch(torch.randn(1, 1, M, K) * 0.5, dtype=DT[idt], layout=ttnn.TILE_LAYOUT, device=device,
                        tile=ttnn.Tile((th, 32)), memory_config=a_mem)
    ref = ttnn.to_torch(a).float().reshape(M, K) @ ttnn.to_torch(w).float()
    y = amm.matmul(a, w, plan=plan, dtype=DT[odt], math_fidelity=fid)
    info = dict(amm.last_info(w) or {})
    assert list(y.tile.tile_shape) == [th, 32], y.tile.tile_shape
    got = ttnn.to_torch(y).float().reshape(M, N)
    p = pcc(got, ref)
    rel = float((got - ref).norm() / ref.norm())
    floor = min(PCC[wdt], PCC[odt])
    assert p >= floor, f"PCC {p:.5f} < {floor} rel {rel:.4f} ({info})"
    assert str(info.get("tile_h")) == str(th), info
    if ret is not None:
        ret.append(got)
    ttnn.deallocate(y)
    return info


# NAT5's diag3 failures (8x32 at M 8..32, K 1024-4096, square weights) and their neighbours: every forced plan the
# planner builds for these shapes; a plan it does not build raises ValueError ("no such BANDS plan")
@pytest.mark.parametrize("plan", ["P1c1k1", "P1c1k2", "P1c2k1", "P1c1k4", "P1c2k2", "P1c3k1"])
@pytest.mark.parametrize("K", [1024, 2048, 4096])
@pytest.mark.parametrize("M, th", [(8, 8), (16, 8), (24, 8), (32, 8), (16, 16), (48, 16)])
def test_tiny_forced_plans(device, M, th, K, plan):
    try:
        info = run(device, M, K, K, th, plan=plan)
    except ValueError as e:
        assert "no such BANDS plan" in str(e) or "no plan" in str(e), e
        return
    assert info.get("mode") == "BANDS", info


# 8-row calls the head refused (every plan spilled or split K): now native, no retile
@pytest.mark.parametrize("M, K, N", [(24, 4096, 4096), (32, 4096, 8192), (32, 8192, 4096), (16, 2048, 16384),
                                     (8, 8192, 11008)])
@pytest.mark.parametrize("wdt, fid", [("bf8", "HiFi2"), ("bf4", "LoFi"), ("bf16", "HiFi4")])
def test_tiny8_wide_native(device, M, K, N, wdt, fid):
    info = run(device, M, K, N, 8, wdt=wdt, fid=fid)
    assert info.get("mode") == "BANDS" and not info.get("io"), info


@pytest.mark.parametrize("odt", ["fp32", "bf16"])
@pytest.mark.parametrize("plan", [None, "P1c1k2", "P1c1k1"])
def test_tiny8_spill_out_dtypes(device, odt, plan):
    run(device, 32, 4096, 4096, 8, plan=plan, odt=odt)


def test_tiny8_debug_hook_repro(device):
    """TINY_SPILL=16 rebuilds the old 16-row program on the 8-row pages: its result must be wrong (the sweep's detector
    works), and the default after it right again (the hook is part of the program key)."""
    from ttnn._experimental.automatmul import _debug

    M, K = 24, 2048
    torch.manual_seed(3)
    w_t = torch.randn(K, K) / math.sqrt(K)
    w = ttnn.from_torch(w_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    a = ttnn.from_torch(torch.randn(1, 1, M, K) * 0.5, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device,
                        tile=ttnn.Tile((8, 32)))
    ref = ttnn.to_torch(a).float().reshape(M, K) @ ttnn.to_torch(w).float()
    with _debug.force(TINY_SPILL="16"):
        try:
            y = amm.matmul(a, w, plan="P1c1k2")
            bad = pcc(ttnn.to_torch(y).float().reshape(M, K), ref)
            ttnn.deallocate(y)
        except Exception:  # noqa: BLE001 (the program factory's guard refuses the 16-row program: also fine)
            bad = None
    assert bad is None or bad < 0.9, bad
    y = amm.matmul(a, w, plan="P1c1k2")
    assert pcc(ttnn.to_torch(y).float().reshape(M, K), ref) >= 0.999


@pytest.mark.parametrize("M, th", [(1, 8), (8, 8), (24, 8), (32, 8), (16, 16), (32, 16), (12, 16)])
def test_tiny_mlp(device, M, th):
    """the fused MLP (plan="fused") and the split pair on tiny tiles, wide enough that phase A spills; the output in the
    input's tile shape (the fused path built a 32-row output spec: 8-row outputs garbled, Galaxy 291686)"""
    K, n = 2048, 2816
    torch.manual_seed(0)
    Wg, Wu, Wd = torch.randn(K, n) / math.sqrt(K), torch.randn(K, n) / math.sqrt(K), torch.randn(n, K) / math.sqrt(n)
    X = torch.randn(1, 1, M, K) * 0.5
    wm = amm.prepare_mlp(device, Wg, Wu, Wd, dtype=ttnn.bfloat8_b, math_fidelity="HiFi2")
    x = ttnn.from_torch(X, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, tile=ttnn.Tile((th, 32)))
    xq = ttnn.to_torch(x).float()[0, 0].double()
    ref = (F.silu(xq @ Wg.double()) * (xq @ Wu.double())) @ Wd.double()
    for plan in ("fused", "split"):
        y = amm.mlp(x, wm, plan=plan)
        assert list(y.tile.tile_shape) == [th, 32], (plan, y.tile.tile_shape)
        p = pcc(ttnn.to_torch(y).float().reshape(M, K), ref)
        assert p >= 0.99, (plan, p, wm.last_info)
        ttnn.deallocate(y)


@pytest.mark.parametrize("M, th", [(8, 8), (24, 8), (32, 8), (16, 16)])
@pytest.mark.parametrize("K, N, C", [(4096, 4096, 16), (8192, 2048, 32)])
def test_tiny_gather(device, M, th, K, N, C):
    """L1-sharded tiny-tile activation and output (GATHER) on shapes whose 8-row plans spill or split K"""
    g = device.compute_with_storage_grid_size()
    crs = ttnn.num_cores_to_corerangeset(C, g, True)
    Mt = -(-M // th)
    in_mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1,
                              ttnn.ShardSpec(crs, (Mt * th, -(-K // (32 * C)) * 32), ttnn.ShardOrientation.ROW_MAJOR))
    torch.manual_seed(0)
    w_t = torch.randn(K, N) / math.sqrt(K)
    w = amm.prepare_weight(device, w_t, dtype=ttnn.bfloat8_b, math_fidelity="HiFi2")
    a = ttnn.from_torch(torch.randn(1, 1, M, K) * 0.5, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device,
                        memory_config=in_mc, tile=ttnn.Tile((th, 32)))
    ref = ttnn.to_torch(a).float().reshape(M, K) @ w_t
    y = amm.matmul(a, w, memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG)
    p = pcc(ttnn.to_torch(y).float().reshape(M, N), ref)
    assert p >= 0.998, (p, w.last_info)


@pytest.mark.parametrize("th", [1, 2, 4, 8, 16])
def test_tiny_sparse_long_k(device, th):
    """sparse_matmul (the 2D batched program) on tiny tiles with K in many blocks (the fp32 partials path)"""
    from tests.ttnn.unit_tests.operations.matmul.test_automatmul_sparse import run_case

    run_case(device, (1, 1, th, 4096), 8, 4096, 1024, mask_shape=(1, 1, 1, 8), k=3, th=th, nnz="exact",
             check_tt="if_accepted")


@pytest.mark.parametrize("M", [16, 48])
@pytest.mark.parametrize("odt", ["bf8", "bf4"])
@pytest.mark.parametrize("out", ["dram", "l1ws"])
def test_tiny_gather_bfp_out(device, M, odt, out):
    """NAT15 hotfix (DESIGN.md 2.75): GATHER (l1s_astream.cpp) with block-float outputs in 16x32 tiles (544 / 288 B in
    64 B CB slots, AMM_OUT_DSTRIDE): every tile from its slot, the DRAM fence 64 B-aligned; repeated calls identical"""
    g = device.compute_with_storage_grid_size()
    K, N, C = 4096, 2048, 16
    crs = ttnn.num_cores_to_corerangeset(C, g, True)
    in_mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1,
                              ttnn.ShardSpec(crs, (-(-M // 16) * 16, K // C), ttnn.ShardOrientation.ROW_MAJOR))
    torch.manual_seed(0)
    w_t = torch.randn(K, N) / math.sqrt(K)
    w = amm.prepare_weight(device, w_t, dtype=ttnn.bfloat8_b, math_fidelity="HiFi2")
    a = ttnn.from_torch(torch.randn(1, 1, M, K) * 0.5, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device,
                        memory_config=in_mc, tile=ttnn.Tile((16, 32)))
    ref = ttnn.to_torch(a).float().reshape(M, K) @ w_t
    omc = ttnn.DRAM_MEMORY_CONFIG if out == "dram" else ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG
    dt = ttnn.bfloat8_b if odt == "bf8" else ttnn.bfloat4_b
    ys = [ttnn.to_torch(amm.matmul(a, w, memory_config=omc, dtype=dt)).float().reshape(M, N) for _ in range(4)]
    for y in ys:
        p = pcc(y, ref)
        assert p >= (0.998 if odt == "bf8" else 0.98), (p, w.last_info)
    assert all(torch.equal(ys[0], y) for y in ys[1:]), "repeated calls differ"


# TINY10 (DESIGN.md 2.97): the 1D program on 8-row tiles (NAT7's port): tt-metal's own default for these calls (1D
# mcast_in0 on 8x32 tiles). The planner prices it beside BANDS at M > 32 (blocks of at most 8 reads per reader per bank);
# forced plan="1D" builds it at any M. Checks: accuracy, the 8-row output tiles, no conversion (io empty), and an unforced
# pick priced at or below both forced families (the pick is the cheapest priced plan, whichever family).
@pytest.mark.parametrize("M, K, N", [(40, 3072, 4096), (40, 1024, 16384), (40, 2048, 8192), (40, 4096, 4096),
                                     (64, 2048, 8192), (128, 1024, 16384)])
def test_tiny8_1d_native(device, M, K, N):
    info = run(device, M, K, N, 8, fid="HiFi4")
    assert not info.get("io"), info
    f1 = run(device, M, K, N, 8, plan="1D", fid="HiFi4")
    assert f1.get("mode") == "1D" and not f1.get("io"), f1
    fb = run(device, M, K, N, 8, plan="BANDS", fid="HiFi4")
    assert fb.get("mode") == "BANDS", fb
    assert float(info["t_us"]) <= min(float(f1["t_us"]), float(fb["t_us"])) * (1 + 1e-6), (info, f1, fb)


@pytest.mark.parametrize("M, K, N, odt", [(8, 1024, 2048, "bf16"), (33, 2048, 2048, "fp32"), (96, 4096, 2048, "bf16"),
                                          (128, 2048, 4096, "fp32"), (40, 5120, 1280, "bf16")])
def test_tiny8_1d_forced(device, M, K, N, odt):
    info = run(device, M, K, N, 8, plan="1D", odt=odt, fid="HiFi4")
    assert info.get("mode") == "1D" and not info.get("io"), info


def test_tiny8_1d_scope(device):
    """What the 8-row 1D does not take is refused when forced (a bias, the hooks TINY_1D=0 and TINY_PK=0) and priced
    as before. (PK, DESIGN.md 2.103: a block-float weight is the 32-row compute's, taken by the PK program.)"""
    from ttnn._experimental.automatmul import _debug

    with _debug.force(TINY_1D="0", TINY_PK="0"):
        with pytest.raises(ValueError, match="no 1D config"):
            run(device, 40, 3072, 4096, 8, plan="1D", fid="HiFi4")
        assert run(device, 40, 3072, 4096, 8, fid="HiFi4").get("mode") == "BANDS"
    with _debug.force(TINY_PK="0"):
        with pytest.raises(ValueError, match="no 1D config"):
            run(device, 40, 2048, 2048, 8, plan="1D", wdt="bf8", fid="HiFi2")  # (8-row tiles, block-float weight: BANDS)
    with _debug.force(PK_CB="0"):
        info = run(device, 40, 2048, 2048, 8, plan="1D", wdt="bf8", fid="HiFi2")
    assert info.get("mode") == "1D" and str(info.get("in0")) == "pk4", info
    # TINY16 (DESIGN.md 2.97 TINY16): PK only where its compute binds; this call (M 40, bf8: its compute block under the il
    # read of its block at every slice width) is not offered PK, so the 1D has no program for it
    with pytest.raises(ValueError, match="no 1D config"):
        run(device, 40, 2048, 2048, 8, plan="1D", wdt="bf8", fid="HiFi2")


def test_tiny_pk_rep(device):
    """TINY17 (DESIGN.md 2.97 TINY17): where the 1D on 8-row tiles takes the call (M 64 K 2048 N 2048 bf16: below BANDS'
    price), PK replaces it without the compute test (the terms they share: the sender's pages, the il read, the writer's
    pages; PK's compute the shorter); PK_REP=0: TINY16's test, which refuses PK here (its block under the il read of its
    block at one slice per core), so the th-row program keeps the call."""
    from ttnn._experimental.automatmul import _debug

    info = run(device, 64, 2048, 2048, 8, fid="HiFi4")
    assert info.get("mode") == "1D" and str(info.get("in0")) == "pk4", info
    with _debug.force(PK_REP="0"):
        info0 = run(device, 64, 2048, 2048, 8, fid="HiFi4")
    assert info0.get("mode") == "1D" and str(info0.get("in0")) == "tt", info0
    assert float(info["t_us"]) < float(info0["t_us"]), (info, info0)


def test_tiny_pk_call(device):
    """TINY18 (DESIGN.md 2.97 TINY18): TINY16's PK test is the call's in the block depth. M 192 K 2048 N 16384 bf16 on
    16-row tiles: PK's compute binds at the shallow block depths only (ibw 1: its per-block pack in the block), so the
    per-candidate test (PK_CALL=0) leaves PK at ibw 1; with the rule the pick's slice is kept and a deeper block of it is
    taken (cheaper). On a Galaxy the rule applies only with a pinned clock (section 4 TINY18-1), so the planner's clock is
    pinned here (amm.set_clock: planning only, the device's clock is not changed) and cleared after."""
    from ttnn._experimental.automatmul import _debug

    amm.set_clock(device, 1000)
    try:
        info = run(device, 192, 2048, 16384, 16, fid="HiFi4")
        assert info.get("mode") == "1D" and str(info.get("in0")) == "pk2", info
        with _debug.force(PK_CALL="0"):
            info0 = run(device, 192, 2048, 16384, 16, fid="HiFi4")
        assert info0.get("mode") == "1D" and str(info0.get("in0")) == "pk2", info0
        assert int(info["ibw"]) > int(info0["ibw"]) and float(info["t_us"]) < float(info0["t_us"]), (info, info0)
    finally:
        amm.set_clock(device, None)


# PK (DESIGN.md 2.103): 8 / 16-row calls computed on 32-row tiles in the 1D program: the amm in0 sender stacks 32 / th
# pages of a K column into one 32-row tile (one read per page), the row MOP reads the stacked 8-row pages with its own SrcB
# walk (16-row pages are the 32x32 face layout already), the writer splits each 32-row output tile back into th-row pages
# (two half-page writes per 8-row page). TINY_PK=force takes it wherever it applies. Rows past the tensor in the last
# 32-row tile (M not a multiple of 32) are computed on whatever the slot held and never written. Checks: accuracy against
# torch on the device-quantized operands, th-row output tiles, the program (in0 pk4 / pk2), repeat calls bit-identical.
def run_pk(device, M, K, N, th, **kw):
    from ttnn._experimental.automatmul import _debug

    outs = []
    with _debug.force(TINY_PK="force", PK_CB="0"):  # (TINY16: the program wherever it applies, not PK's price scope)
        for _ in range(2):
            info = run(device, M, K, N, th, plan="1D", ret=outs, **kw)
    assert info.get("mode") == "1D" and not info.get("io") and str(info.get("in0")) == f"pk{32 // th}", info
    assert torch.equal(outs[0], outs[1]), "repeated calls differ"
    return info


@pytest.mark.parametrize("M", [8, 16, 24, 32, 40, 56, 64, 72, 104, 128])
@pytest.mark.parametrize("K, N", [(512, 2048), (2048, 4096), (4096, 2048)])
def test_tiny_pk8(device, M, K, N):
    run_pk(device, M, K, N, 8, fid="HiFi4")


@pytest.mark.parametrize("M", [16, 32, 48, 80, 128, 256])
@pytest.mark.parametrize("K, N", [(1024, 2048), (4096, 4096)])
def test_tiny_pk16(device, M, K, N):
    run_pk(device, M, K, N, 16, fid="HiFi4")


@pytest.mark.parametrize("th, M", [(8, 40), (8, 64), (16, 48)])
@pytest.mark.parametrize("wdt, fid, odt", [("bf8", "HiFi2", "bf16"), ("bf4", "LoFi", "bf16"), ("bf16", "HiFi4", "fp32"),
                                           ("bf8", "HiFi4", "fp32"), ("bf16", "LoFi", "bf16")])
def test_tiny_pk_dtypes(device, th, M, wdt, fid, odt):
    run_pk(device, M, 3072, 4096, th, wdt=wdt, fid=fid, odt=odt)


def test_tiny_pk_l1_input(device):
    run_pk(device, 40, 2048, 2048, 8, fid="HiFi4", a_mem=ttnn.L1_MEMORY_CONFIG)


def test_tiny_pk_fabric_bit(device):
    """Under the fabric bit (NoC1 DRAM reads <= 1 KiB; amm_dram_read)."""
    from ttnn._experimental.automatmul import _debug

    with _debug.force(FABRIC_BIT="1"):
        run_pk(device, 40, 3072, 4096, 8, fid="HiFi4")
        run_pk(device, 48, 2048, 2048, 16, fid="HiFi4", odt="fp32")


def test_tiny_pk_scope(device):
    """TINY_PK=0: the th-row program as before; an L1 output keeps the th-row program (PK writes DRAM pages)."""
    from ttnn._experimental.automatmul import _debug

    with _debug.force(TINY_PK="0"):
        info = run(device, 64, 2048, 2048, 8, plan="1D", fid="HiFi4")
    assert info.get("mode") == "1D" and str(info.get("in0")) == "tt", info
    with _debug.force(TINY_PK="force"):
        torch.manual_seed(0)
        w = ttnn.from_torch(torch.randn(2048, 2048) / 45.0, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
        a = ttnn.from_torch(torch.randn(1, 1, 64, 2048), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device,
                            tile=ttnn.Tile((8, 32)))
        y = amm.matmul(a, w, plan="1D", memory_config=ttnn.L1_MEMORY_CONFIG, math_fidelity="HiFi4")
        info = dict(amm.last_info(w) or {})
        assert str(info.get("in0")) == "tt", info
        ref = ttnn.to_torch(a).float().reshape(64, 2048) @ ttnn.to_torch(w).float()
        assert pcc(ttnn.to_torch(y).float().reshape(64, 2048), ref) >= 0.999
        ttnn.deallocate(y)
