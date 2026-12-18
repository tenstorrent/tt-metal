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


def run(device, M, K, N, th, plan=None, wdt="bf16", odt="bf16", fid="HiFi2", seed=0):
    torch.manual_seed(seed)
    w_t = torch.randn(K, N) / math.sqrt(K)
    w = ttnn.from_torch(w_t, dtype=DT[wdt], layout=ttnn.TILE_LAYOUT, device=device)
    a = ttnn.from_torch(torch.randn(1, 1, M, K) * 0.5, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device,
                        tile=ttnn.Tile((th, 32)))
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
    info = run(device, M, K, N, 8, wdt=wdt, fid=fid)  # (correct: PCC and the 8-row output tiles, in run())
    # TINY3 (coordinator, 2026-12-18): the check is correctness, no io, and the pick's price, not its family: since NAT7 /
    # TINY2 the tiny 1D / 2D are priced beside BANDS and win some cells (Galaxy 293248: bf16 HiFi4 M 32 4096 x 8192 and
    # M 16 2048 x 16384 pick the 8-row 1D). The pick is priced at or below the BANDS plan the planner would force here.
    assert not info.get("io"), info
    bands = run(device, M, K, N, 8, plan="BANDS", wdt=wdt, fid=fid)
    assert bands.get("mode") == "BANDS" and not bands.get("io"), bands
    assert float(info["t_us"]) <= float(bands["t_us"]) * (1 + 1e-9), (info, bands)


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


# TINY2 (DESIGN.md 2.77, R2 / F1): bf16 tiny tiles above the BANDS caps (8-row: 128 rows, 16-row: 256 rows, batches
# folded) run natively on the 1D / 2D tiny-tile programs (NAT7), output in the input's tiles, nothing converted
@pytest.mark.parametrize("M, th, B", [(512, 16, 1), (1024, 16, 1), (136, 8, 1), (256, 8, 1), (512, 8, 1), (96, 8, 2),
                                      (160, 16, 2)])
@pytest.mark.parametrize("odt", ["bf16", "fp32"])
def test_tiny_above_caps_native(device, M, th, B, odt):
    K, N = 2048, 1024
    torch.manual_seed(M + th)
    w = ttnn.from_torch(torch.randn(K, N) / math.sqrt(K), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    a = ttnn.from_torch(torch.randn(B, 1, M, K) * 0.5, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device,
                        tile=ttnn.Tile((th, 32)))
    ref = ttnn.to_torch(a).float().reshape(B, 1, M, K) @ ttnn.to_torch(w).float()
    y = amm.matmul(a, w, dtype=DT[odt], math_fidelity="HiFi4")
    info = dict(amm.last_info(w) or {})
    assert list(y.tile.tile_shape) == [th, 32], y.tile.tile_shape
    assert str(info.get("mode")) in ("1D", "2D"), info
    assert not [s for s in (info.get("io") or []) if "in0" in str(s) and "folded" not in str(s)], info.get("io")
    p = pcc(ttnn.to_torch(y).float().reshape(ref.shape), ref)
    assert p >= 0.999, f"PCC {p:.5f} ({info})"


# above the caps with a bias in the input's tiles (TINY2: fused by the tiny 2D / 1D, NAT7-3) and a block-float output
# or activation (64 B-aligned slots, NAT7-1): native, nothing converted; an 8x32 call with a block-float weight: refused
# (tt-metal's 1D / 2D refuse it, its reuse config is the only one)
@pytest.mark.parametrize("th, M", [(16, 512), (16, 1024), (8, 256)])
@pytest.mark.parametrize("bdt", ["bf16", "fp32"])
def test_tiny_above_caps_bias_native(device, th, M, bdt):
    K, N = 2048, 1024
    w = ttnn.from_torch(torch.randn(K, N) / math.sqrt(K), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    a = ttnn.from_torch(torch.randn(1, 1, M, K) * 0.5, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device,
                        tile=ttnn.Tile((th, 32)))
    b = ttnn.from_torch(torch.randn(1, N), dtype=DT[bdt], layout=ttnn.TILE_LAYOUT, device=device, tile=ttnn.Tile((th, 32)))
    ref = ttnn.to_torch(a).float().reshape(M, K) @ ttnn.to_torch(w).float() + ttnn.to_torch(b).float().reshape(-1, N)[:1]
    y = amm.linear(a, w, bias=b, dtype=ttnn.bfloat16, math_fidelity="HiFi4")
    info = dict(amm.last_info(w) or {})
    assert str(info.get("mode")) in ("1D", "2D") and list(y.tile.tile_shape) == [th, 32], (info, y.tile.tile_shape)
    assert not info.get("io"), info.get("io")
    assert pcc(ttnn.to_torch(y).float().reshape(M, N), ref) >= 0.999


@pytest.mark.parametrize("adt, odt, M", [("bf16", "bf8", 512), ("bf16", "bf4", 512), ("bf8", "bf16", 512),
                                         ("bf4", "bf16", 1024), ("bf8", "bf8", 300), ("bf16", "bf8", 256)])
def test_tiny16_bfp_2d_native(device, adt, odt, M):
    K, N = 2048, 1024
    w = ttnn.from_torch(torch.randn(K, N) / math.sqrt(K), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device)
    a = ttnn.from_torch(torch.randn(1, 1, M, K) * 0.5, dtype=DT[adt], layout=ttnn.TILE_LAYOUT, device=device,
                        tile=ttnn.Tile((16, 32)))
    ref = ttnn.to_torch(a).float().reshape(M, K) @ ttnn.to_torch(w).float()
    kw = {"plan": "2D"} if M <= 256 else {}
    y = amm.matmul(a, w, dtype=DT[odt], math_fidelity="HiFi2", **kw)
    info = dict(amm.last_info(w) or {})
    assert str(info.get("mode")) == "2D" and y.dtype == DT[odt] and list(y.tile.tile_shape) == [16, 32], info
    assert not info.get("io"), info.get("io")
    assert pcc(ttnn.to_torch(y).float().reshape(M, N), ref) >= min(PCC[adt], PCC[odt]) - (0.01 if "bf4" in (adt, odt) else 0)


def test_tiny8_above_caps_bfp_weight_native(device):
    """F1: 8x32 above 128 rows with a block-float weight (tt-metal: its reuse config only, PCC 0.99999): the tiny 2D"""
    M, K, N = 256, 2048, 1024
    w = ttnn.from_torch(torch.randn(K, N) / math.sqrt(K), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device)
    a = ttnn.from_torch(torch.randn(1, 1, M, K) * 0.5, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device,
                        tile=ttnn.Tile((8, 32)))
    ref = ttnn.to_torch(a).float().reshape(M, K) @ ttnn.to_torch(w).float()
    y = amm.matmul(a, w, dtype=ttnn.bfloat16, math_fidelity="HiFi2")
    info = dict(amm.last_info(w) or {})
    assert str(info.get("mode")) in ("1D", "2D") and list(y.tile.tile_shape) == [8, 32], info
    assert pcc(ttnn.to_torch(y).float().reshape(M, N), ref) >= 0.998


# TINY3 (DESIGN.md 2.77, R10 / R12d): a bf8 / bf4 output of an 8x32-tile input is refused before any device work. Packed
# by our kernels (BANDS, the tiny 2D) it read back at PCC ~0 on Galaxy 293441 for every plan, as tt-metal's own (QB2
# 292943 / 292973); converting from bf16 would need ttnn.typecast of th x 32 tiles, which writes past its buffer (T-1).
# The preallocated output tensor and a sentinel after a freed hole stay untouched.
@pytest.mark.parametrize("odt", ["bf8", "bf4"])
@pytest.mark.parametrize("M, plan", [(8, None), (32, None), (128, None), (32, "P1c1k2"), (256, None)])
def test_tiny8_bfp_output_refused(device, odt, M, plan):
    K, N = 4096, 2048
    w = ttnn.from_torch(torch.randn(K, N) / math.sqrt(K), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device)
    a = ttnn.from_torch(torch.randn(1, 1, M, K) * 0.5, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device,
                        tile=ttnn.Tile((8, 32)))
    with pytest.raises(ValueError, match="8x32 tiles are wrong on Blackhole"):
        amm.matmul(a, w, plan=plan, dtype=DT[odt], math_fidelity="HiFi2")


@pytest.mark.parametrize("odt", ["bf8", "bf4"])
def test_tiny8_bfp_output_tensor_refused(device, odt):
    M, K, N = 32, 2048, 1024
    w = ttnn.from_torch(torch.randn(K, N) / math.sqrt(K), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    a = ttnn.from_torch(torch.randn(1, 1, M, K) * 0.5, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device,
                        tile=ttnn.Tile((8, 32)))
    o_t = torch.full((1, 1, M, N), 3.0)
    o = ttnn.from_torch(o_t, dtype=DT[odt], layout=ttnn.TILE_LAYOUT, device=device, tile=ttnn.Tile((8, 32)))
    before = ttnn.to_torch(o).float()
    with pytest.raises(ValueError, match="8x32 tiles are wrong on Blackhole"):
        amm.matmul(a, w, dtype=DT[odt], optional_output_tensor=o, math_fidelity="HiFi4")
    assert torch.equal(ttnn.to_torch(o).float(), before)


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
