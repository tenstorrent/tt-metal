# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""NAT5 (2026-12-17): I/O cases that went through a conversion op and are now read / written in place, each against
ttnn.matmul / ttnn.linear on the same tensors (PCC) and against torch:

* a row bias on a ROWS plan: fused (wdist distributes the bias as one more block; compute.cpp adds it after all of K);
* in0_column_offset (ttnn.linear's wider-input read): the K-column window read in place (1D / 2D: the tt in0 sender's
  row stride; BANDS / ROWS: astream_out's row stride Kt_in and AMM_IN_KOFF);
* float32 activations in 16x32 / 8x32 tiles: read by the tiny-tile plans as they are (a Float32 in0 CB).

Every case asserts that last_info()["io"] lists no conversion.
"""
import math

import pytest
import torch

import ttnn
from models.common.utility_functions import is_blackhole

pytestmark = pytest.mark.skipif(not is_blackhole(), reason="automatmul targets Blackhole")

amm = ttnn.experimental.automatmul


def pcc(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm()))


def ttw(device, K, N, dt=ttnn.bfloat8_b, seed=0):
    torch.manual_seed(seed)
    w_t = torch.randn(K, N) / math.sqrt(K)
    w = ttnn.from_torch(w_t, dtype=dt, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    return w_t, w


def act(device, shape, dtype=ttnn.bfloat16, tile=None, seed=1, mc=None):
    torch.manual_seed(seed)
    a_t = torch.randn(*shape) * 0.5
    kw = {} if tile is None else {"tile": ttnn.Tile(tile)}
    a = ttnn.from_torch(a_t, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device,
                        memory_config=mc or ttnn.DRAM_MEMORY_CONFIG, **kw)
    return a, ttnn.to_torch(a).float()


def bias_t(device, N, dt=ttnn.bfloat16, seed=5):
    torch.manual_seed(seed)
    b = ttnn.from_torch(torch.randn(1, N), dtype=dt, layout=ttnn.TILE_LAYOUT, device=device)
    return b, ttnn.to_torch(b).float().reshape(1, N)


def ckc(fid=ttnn.MathFidelity.HiFi2):
    return ttnn.init_device_compute_kernel_config(ttnn.device.Arch.BLACKHOLE, math_fidelity=fid, fp32_dest_acc_en=True,
                                                  packer_l1_acc=True, math_approx_mode=False)


def cfg2d(device, M, N, K, act=None):
    """a 2D multicast config on the whole grid (what ttnn.linear's in0_column_offset needs)"""
    g = device.compute_with_storage_grid_size()
    Mt, Nt = -(-M // 32), -(-N // 32)
    pcm, pcn = -(-Mt // g.y), -(-Nt // g.x)
    ibw = max(d for d in range(1, 5) if (K // 32) % d == 0)
    sw = max(d for d in range(1, 5) if pcn % d == 0)
    sh = max(d for d in range(1, 5) if pcm % d == 0 and d * sw <= 4)  # (fp32 Dst: 4 tiles per subblock)
    return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=(g.x, g.y), in0_block_w=ibw, out_subblock_h=sh, out_subblock_w=sw,
        out_block_h=pcm, out_block_w=pcn, per_core_M=pcm, per_core_N=pcn, transpose_mcast=False,
        fused_activation=act, fuse_batch=True)


def no_conv(li):
    return [s for s in (li or {}).get("io", []) if not s.startswith("in0: batch")]


# --------------------------------------------------------------------------------------------- ROWS fused bias
@pytest.mark.parametrize("bdt", ["bf16", "bf8", "fp32"])
@pytest.mark.parametrize("activation", [None, "silu"])
@pytest.mark.parametrize("odt", ["bf16", "fp32"])
def test_nat5_rows_bias(device, bdt, activation, odt):
    """a row bias on a ROWS plan (forced): fused, nothing after the call; vs ttnn.linear and torch"""
    M, K, N = 4096, 1024, 256
    w_t, w = ttw(device, K, N)
    a, a_q = act(device, (1, 1, M, K))
    b, b_q = bias_t(device, N, {"bf16": ttnn.bfloat16, "bf8": ttnn.bfloat8_b, "fp32": ttnn.float32}[bdt])
    odtt = {"bf16": ttnn.bfloat16, "fp32": ttnn.float32}[odt]
    y = amm.linear(a, w, bias=b, activation=activation, plan="ROWS", dtype=odtt, compute_kernel_config=ckc())
    li = amm.last_info(w)
    assert li["mode"] == "ROWS", li
    assert no_conv(li) == [], li["io"]
    f = torch.nn.functional.silu if activation == "silu" else (lambda x: x)
    ref = f(a_q @ w_t + b_q)
    got = ttnn.to_torch(y).float().reshape(ref.shape)
    assert pcc(got, ref) >= 0.998, pcc(got, ref)
    yt = ttnn.linear(a, w, bias=b, activation=activation, dtype=odtt, compute_kernel_config=ckc())
    assert pcc(got, ttnn.to_torch(yt).float().reshape(ref.shape)) >= 0.998


@pytest.mark.parametrize("M, K, N", [(4096, 5120, 1024), (8192, 2048, 512), (4096, 2048, 256)])
def test_nat5_rows_bias_planned(device, M, K, N):
    """unforced: whatever the planner picks (ROWS where it is the cheapest, now with the bias fused) runs no op after
    the call"""
    w_t, w = ttw(device, K, N)
    a, a_q = act(device, (1, 1, M, K))
    b, b_q = bias_t(device, N)
    y = amm.linear(a, w, bias=b, compute_kernel_config=ckc())
    li = amm.last_info(w)
    assert no_conv(li) == [], (li["mode"], li["io"])
    ref = a_q @ w_t + b_q
    assert pcc(ttnn.to_torch(y).float().reshape(ref.shape), ref) >= 0.998


def test_nat5_rows_bias_inplace_perm(device):
    """ROWS on an in-place DRAM-interleaved weight read as strips (ceil(N / 32) % 8 == 0: the output permutation, so
    the bias pages go through AMM_OCOL too) with a bf16 bias"""
    M, K, N = 4096, 1024, 512
    w_t, w = ttw(device, K, N)
    a, a_q = act(device, (1, 1, M, K))
    b, b_q = bias_t(device, N)
    y = amm.linear(a, w, bias=b, plan="ROWS", compute_kernel_config=ckc())
    li = amm.last_info(w)
    assert li["mode"] == "ROWS" and no_conv(li) == [], li
    ref = a_q @ w_t + b_q
    assert pcc(ttnn.to_torch(y).float().reshape(ref.shape), ref) >= 0.998


# --------------------------------------------------------------------------------------------- in0_column_offset
@pytest.mark.parametrize("M", [32, 128, 512, 1024])
@pytest.mark.parametrize("off, extra", [(0, 64), (96, 128), (256, 512)])
@pytest.mark.parametrize("plan", [None, "2D", "1D", "BANDS"])
@pytest.mark.parametrize("with_bias", [False, True])
def test_nat5_in0_column_offset(device, M, off, extra, plan, with_bias):
    """ttnn.linear's in0_column_offset read in place (1D / 2D: the tt in0 sender's row stride = a's width, start tile +
    offset / 32; BANDS: astream_out's Kt_in = a's width, AMM_IN_KOFF): no slice; vs ttnn.linear with a 2D config (the
    only config tt-metal reads the window with) and torch"""
    K, N = 1024, 1024
    if plan == "1D" and (M > 512 or M < 64):
        pytest.skip("1D serves 64 <= M <= 512 here")
    if plan == "BANDS" and M > 256:
        pytest.skip("BANDS serves M <= 256")
    w_t, w = ttw(device, K, N)
    a, a_q = act(device, (1, 1, M, off + K + extra))
    kw = {}
    b_q = 0
    if with_bias:
        kw["bias"], b_q = bias_t(device, N)
    y = amm.linear(a, w, in0_column_offset=off, plan=plan, activation="silu", compute_kernel_config=ckc(), **kw)
    li = amm.last_info(w)
    assert li["mode"] in ("2D", "1D", "BANDS", "ROWS") and no_conv(li) == [], li
    if plan is not None:
        assert li["mode"] == plan, li
    ref = torch.nn.functional.silu(a_q[..., off:off + K] @ w_t + b_q)
    got = ttnn.to_torch(y).float().reshape(ref.shape)
    assert list(y.shape) == [1, 1, M, N]
    assert pcc(got, ref) >= 0.998, pcc(got, ref)
    yt = ttnn.linear(a, w, in0_column_offset=off, program_config=cfg2d(device, M, N, K, ttnn.UnaryWithParam(
        ttnn.UnaryOpType.SILU)), compute_kernel_config=ckc(), **kw)
    assert pcc(got, ttnn.to_torch(yt).float().reshape(ref.shape)) >= 0.998


def test_nat5_in0_column_offset_rows(device):
    """the window on a ROWS plan (astream_out's Kt_in / AMM_IN_KOFF on every core's own rows) with a fused bias"""
    M, K, N, off = 4096, 1024, 256, 160
    w_t, w = ttw(device, K, N)
    a, a_q = act(device, (1, 1, M, off + K + 96))
    b, b_q = bias_t(device, N)
    y = amm.linear(a, w, bias=b, in0_column_offset=off, plan="ROWS", compute_kernel_config=ckc())
    li = amm.last_info(w)
    assert li["mode"] == "ROWS" and no_conv(li) == [], li
    ref = a_q[..., off:off + K] @ w_t + b_q
    assert pcc(ttnn.to_torch(y).float().reshape(ref.shape), ref) >= 0.998


def test_nat5_in0_column_offset_refused(device):
    """as tt-metal's validate_matmul_in0_column_window: not tile-aligned, outside a, transpose_a, a sharded a"""
    K, N = 1024, 512
    w_t, w = ttw(device, K, N)
    a, _ = act(device, (1, 1, 64, K + 64))
    for off in (16, 128):
        with pytest.raises(ValueError, match="in0_column_offset"):
            amm.linear(a, w, in0_column_offset=off)


# --------------------------------------------------------------------------------------------- fp32 tiny tiles
WDT = {"bf8": ttnn.bfloat8_b, "bf4": ttnn.bfloat4_b, "bf16": ttnn.bfloat16, "fp32": ttnn.float32}


@pytest.mark.parametrize("K", [1024, 2048, 4096])
@pytest.mark.parametrize("M", [16, 32, 48, 64, 128, 256])
@pytest.mark.parametrize("wdt", ["bf8", "bf4", "bf16"])
@pytest.mark.parametrize("plan", [None, "P1c1k1", "P1c1k2"])
def test_nat5_fp32_tiny_tiles(device, M, K, wdt, plan):
    """float32 activations in 16x32 tiles up to 256 rows, read natively by the tiny-tile plans, correct vs torch and
    ttnn.matmul at every M, K, weight dtype and forced plan. Regression (NAT5): the route before NAT5 typecast the input
    to bf16, and ttnn.typecast of fp32 tiny tiles is wrong on BH from the second tile row on; no io test had fp32 in tiny
    tiles."""
    torch.manual_seed(K)
    w_t = torch.randn(K, K) / math.sqrt(K)
    w = ttnn.from_torch(w_t, dtype=WDT[wdt], layout=ttnn.TILE_LAYOUT, device=device)
    a, a_q = act(device, (1, 1, M, K), dtype=ttnn.float32, tile=(16, 32))
    try:
        y = amm.matmul(a, w, dtype=ttnn.bfloat16, compute_kernel_config=ckc(), plan=plan)
    except ValueError as e:
        if plan is not None and "no such BANDS plan" in str(e):
            pytest.skip(f"{plan}: no such plan at M {M}, K {K}")
        raise
    li = amm.last_info(w)
    assert no_conv(li) == [] and li["tile_h"] == 16, li
    ref = a_q @ ttnn.to_torch(w).float()
    got = ttnn.to_torch(y).float().reshape(ref.shape)
    assert pcc(got, ref) >= (0.99 if wdt == "bf4" else 0.998), (pcc(got, ref), li)
    yt = ttnn.matmul(a, w, dtype=ttnn.bfloat16, compute_kernel_config=ckc())
    assert pcc(got, ttnn.to_torch(yt).float().reshape(ref.shape)) >= (0.99 if wdt == "bf4" else 0.998)


@pytest.mark.parametrize("K", [1024, 2048])
@pytest.mark.parametrize("M", [288, 512, 1024, 2048])
@pytest.mark.parametrize("wdt", ["bf8", "bf4", "bf16"])
def test_nat9_fp32_16x32_above_256_rows(device, M, K, wdt):
    """R3 (NAT9): float32 activations in 16x32 tiles above 256 rows, an in-place (raw ttnn) weight: read as they are by
    NAT7's 1D / 2D tiny-tile programs (no retile, no typecast), 16x32 output tiles, correct vs torch and vs ttnn.matmul.
    Regression: before NAT5 these were retiled through ttnn's untilize, wrong on BH (QB2 291539: PCC 0.05 at M 288); NAT5
    refused them."""
    torch.manual_seed(K + M)
    w_t = torch.randn(K, K) / math.sqrt(K)
    w = ttnn.from_torch(w_t, dtype=WDT[wdt], layout=ttnn.TILE_LAYOUT, device=device)
    a, a_q = act(device, (1, 1, M, K), dtype=ttnn.float32, tile=(16, 32))
    y = amm.matmul(a, w, dtype=ttnn.bfloat16, compute_kernel_config=ckc())
    li = amm.last_info(w)
    assert no_conv(li) == [] and li["tile_h"] == 16 and li["mode"] in ("1D", "2D"), li
    assert y.tile.tile_shape[0] == 16
    ref = a_q @ ttnn.to_torch(w).float()
    got = ttnn.to_torch(y).float().reshape(ref.shape)
    tol = 0.99 if wdt == "bf4" else 0.998
    assert pcc(got, ref) >= tol, (pcc(got, ref), li)
    yt = ttnn.matmul(a, w, dtype=ttnn.bfloat16, compute_kernel_config=ckc())
    assert pcc(got, ttnn.to_torch(yt).float().reshape(ref.shape)) >= tol


@pytest.mark.parametrize("shape, plan, odt", [((1, 1, 512, 2048), "2D", "bf16"), ((1, 1, 256, 2048), "1D", "bf16"),
                                              ((1, 1, 128, 2048), "2D", "bf16"), ((1, 1, 1024, 2048), None, "fp32"),
                                              ((2, 1, 160, 2048), None, "bf16"), ((3, 4, 48, 2048), None, "bf16")])
def test_nat9_fp32_16x32_plans_batches(device, shape, plan, odt):
    """R3 (NAT9): fp32 16x32 activations on a forced 1D / 2D plan (also below 256 rows), an fp32 output, and leading
    batch dims folded into M above 256 rows (2 x 160, 12 x 48): no conversion, correct vs torch."""
    K = shape[-1]
    torch.manual_seed(7)
    w_t = torch.randn(K, 1536) / math.sqrt(K)
    w = ttnn.from_torch(w_t, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device)
    a, a_q = act(device, shape, dtype=ttnn.float32, tile=(16, 32))
    y = amm.matmul(a, w, dtype=WDT[odt], compute_kernel_config=ckc(), plan=plan)
    li = amm.last_info(w)
    assert no_conv(li) == [] and li["tile_h"] == 16, li
    if plan is not None:
        assert li["mode"] == plan, li
    ref = a_q @ ttnn.to_torch(w).float()
    got = ttnn.to_torch(y).float().reshape(ref.shape)
    assert pcc(got, ref) >= 0.998, (pcc(got, ref), li)


def test_nat9_fp32_16x32_transpose_a_refused(device):
    """fp32 16x32 tiles with transpose_a: refused (tt-metal refuses tiny-tile transpose_a; no correct fp32 retile)"""
    K, M = 1024, 64
    w = ttnn.from_torch(torch.randn(K, K) / 32, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device)
    a, _ = act(device, (1, 1, K, M), dtype=ttnn.float32, tile=(16, 32))
    with pytest.raises(ValueError, match="transpose_a"):
        amm.matmul(a, w, transpose_a=True, compute_kernel_config=ckc())


@pytest.mark.parametrize("K", [1024, 2048, 4096])
@pytest.mark.parametrize("M", [8, 16, 24, 32, 64, 128])
@pytest.mark.parametrize("wdt", ["bf8", "bf4", "bf16"])
@pytest.mark.parametrize("plan", [None, "P1c1k1", "P1c1k2"])
def test_nat9_fp32_8x32(device, M, K, wdt, plan):
    """NAT9: float32 activations in 8x32 tiles up to 128 rows read natively (a Float32 in0 CB of 8 x 32 tiles) by the
    8-row BANDS plans, incl. their K split (TINY's fix), correct vs torch and ttnn.matmul (bf16 weights: tt-metal refuses
    block-float weights with 8-row tiles, #42927). Regression: before NAT5 a typecast that is wrong on BH (every row of
    an 8x32 tile); NAT5 refused them until the 8-row K-split fix (QB2 291068: forced P1c1k2 PCC 0.03-0.13)."""
    torch.manual_seed(K + M)
    w_t = torch.randn(K, K) / math.sqrt(K)
    w = ttnn.from_torch(w_t, dtype=WDT[wdt], layout=ttnn.TILE_LAYOUT, device=device)
    a, a_q = act(device, (1, 1, M, K), dtype=ttnn.float32, tile=(8, 32))
    try:
        y = amm.matmul(a, w, dtype=ttnn.bfloat16, compute_kernel_config=ckc(), plan=plan)
    except ValueError as e:
        if plan is not None and "no such BANDS plan" in str(e):
            pytest.skip(f"{plan}: no such plan at M {M}, K {K}")
        if wdt != "bf16" and "no plan reads 8x32" in str(e):
            pytest.skip(f"no 8-row BANDS plan at M {M}, K {K} with a {wdt} weight (tt-metal refuses block-float weights with 8-row tiles)")
        raise
    li = amm.last_info(w)
    assert no_conv(li) == [] and li["tile_h"] == 8, li
    assert y.tile.tile_shape[0] == 8
    ref = a_q @ ttnn.to_torch(w).float()
    got = ttnn.to_torch(y).float().reshape(ref.shape)
    tol = 0.99 if wdt == "bf4" else 0.998
    assert pcc(got, ref) >= tol, (pcc(got, ref), li)
    if wdt == "bf16":
        yt = ttnn.matmul(a, w, dtype=ttnn.bfloat16, compute_kernel_config=ckc())
        assert pcc(got, ttnn.to_torch(yt).float().reshape(ref.shape)) >= tol


def test_nat14_fp32_8x32_above_128_refused(device):
    """NAT14: float32 activations in 8x32 tiles above 128 rows (no 8-row plan; no retile of 8x32 tiles is correct, and
    no typecast of tiny tiles ever runs, NAT11 T-1 / T-3) are refused before any device work, and fallback=True gives
    the right result (ttnn.matmul reads them correctly)."""
    M, K = 136, 1024
    torch.manual_seed(1)
    w_t = torch.randn(K, K) / math.sqrt(K)
    w = ttnn.from_torch(w_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    a, a_q = act(device, (1, 1, M, K), dtype=ttnn.float32, tile=(8, 32))
    with pytest.raises(ValueError, match="8-row tiles are read natively up to 128 rows"):
        amm.matmul(a, w, dtype=ttnn.bfloat16, compute_kernel_config=ckc())
    y = amm.matmul(a, w, dtype=ttnn.bfloat16, compute_kernel_config=ckc(), fallback=True)
    assert amm.last_info(w)["mode"] == "ttnn.matmul"
    ref = a_q @ ttnn.to_torch(w).float()
    assert pcc(ttnn.to_torch(y).float().reshape(ref.shape), ref) >= 0.998
