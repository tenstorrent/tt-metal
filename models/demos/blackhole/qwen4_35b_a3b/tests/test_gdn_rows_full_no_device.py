# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""G-A0b CPU tests (DFLASH2_PLAN.md K-A).

1. ``QWEN4_GDN_ROWS_FULL`` / ``QWEN4_GDN_ROWS_REPLAY`` host plumbing and the contract ``run`` refuses to break; the kernels' off path (every G-A0b line behind a constexpr that is false by default).
2. The K-A ORACLE of the real multi-row layer step (torch fp32 on the real shapes): one W-row round of a lane = conv with the ring roles, per-row gates, l2 norms, the chained recurrence, the gated
   norm, and the accepted-prefix commit (state replayed from the pending records, ring = the last 3 inputs of the committed window), for a rejection at EVERY position x 3 draws.
   * V2 serial replay of the first n records is BIT-equal to the serial chain of 1-row ``gdn_step.reference_step`` calls (the exactness contract of KSPEC);
   * the CHUNKED (UT / WY) form of the same round, the candidate for the <= 6 us/row real kernel (DFLASH2_PLAN K-A design): one fixed pass over S_0 for all rows, a W x W triangular system inverted
     as (I - L)(I + L^2)(I + L^4), the commit as ONE matmul from the records: equal to the serial chain only to fp32 reassociation (error budget measured here), not bitwise; its prefix property
     (U[:n] does not depend on rows >= n) holds.  The lazy-decay sequential variant (state kept divided by the running decay) overflows on strong decays and is NOT usable.
"""

import math
import re
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from models.demos.blackhole.qwen4_35b_a3b import gdn_dims as D
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import gdn_step as gs

KDIR = Path(gs.__file__).parent / "kernels"
SRC = {n: re.sub(r"\s+", " ", (KDIR / f"{n}.cpp").read_text()) for n in ("compute", "reader", "writer")}


# ---------------------------------------------------------------- host plumbing
def test_default_off(monkeypatch):
    for key in (gs.ROWS_FULL_ENV, gs.ROWS_REPLAY_ENV):
        monkeypatch.delenv(key, raising=False)
    assert gs.rows_full() == (0, 0)
    monkeypatch.setenv(gs.ROWS_FULL_ENV, "7")
    monkeypatch.setenv(gs.ROWS_REPLAY_ENV, "3")
    assert gs.rows_full() == (7, 3)


@pytest.mark.parametrize(("full", "replay"), [("8", "0"), ("-1", "0"), ("2", "0"), ("4", "0"), ("0", "1"), ("1", "8")])
def test_bad_knobs(monkeypatch, expect_error, full, replay):
    monkeypatch.setenv(gs.ROWS_FULL_ENV, full)
    monkeypatch.setenv(gs.ROWS_REPLAY_ENV, replay)
    with expect_error(ValueError):
        gs.rows_full()


class FakeTensor:
    def __init__(self, shape, dtype=gs.FP32):
        self.shape, self.dtype = shape, dtype


def test_contract(expect_error):
    rec = FakeTensor((4 * 8 * 8, 1, 1, gs.REC_PAGE_ELEMS))
    rs = FakeTensor((8, 4, 128, 128))
    gs.check_rows_full(8, 0, 0, 4, 4, 1, None, None, rs)  # off: nothing is checked
    gs.check_rows_full(8, 1, 0, 4, 32, 1, None, None, rs)  # per-row only: no extra tensors
    with expect_error(ValueError):
        gs.check_rows_full(1, 1, 0, 4, 4, 1, None, None, rs)  # needs the stub (R >= 2)
    with expect_error(ValueError):
        gs.check_rows_full(8, 1, 0, 4, 31, 1, None, None, rs)  # 4 x 8 = 32 projection rows
    with expect_error(ValueError):
        gs.check_rows_full(8, 1, 0, 8, 64, 1, None, None, rs)  # B = 8 at W = 8 is 64 rows: no program supports it
    with expect_error(ValueError):
        gs.check_rows_full(8, 1, 0, 4, 32, 2, None, None, rs)  # two items on a core
    with expect_error(ValueError):
        gs.check_rows_full(8, 3, 0, 4, 32, 1, None, None, rs)  # records bit without the record tensor
    gs.check_rows_full(8, 3, 3, 4, 32, 1, rec, None, rs)
    with expect_error(ValueError):
        gs.check_rows_full(4, 3, 4, 4, 16, 1, rec, None, rs)  # replay P = R: the previous round wrote R records, P < R
    with expect_error(ValueError):
        gs.check_rows_full(8, 5, 0, 4, 32, 1, None, [rs] * 3, rs)  # R - 1 = 7 snapshot tensors


def test_v1_only_modes_may_double_buffer(monkeypatch, expect_error):
    monkeypatch.setenv("QWEN4_GDN_DEPTH_IN_ITEMS", "1")
    monkeypatch.setattr(gs, "DEPTH_OUT", 2)
    gs.check_rows_stub(8, 1, snap_only=True)  # every repetition hands its state over: snew and outs advance together
    with expect_error(ValueError):
        gs.check_rows_stub(8, 1)  # the drops of the plain stub need one-deep CBs


def test_kernels_off_path_is_the_old_code():
    for name in ("compute", "reader", "writer"):
        assert re.search(r"#ifndef GDN_ROWS_FULL #define GDN_ROWS_FULL 0 #endif", SRC[name]), name
    assert "constexpr bool pr = stub && (GDN_ROWS_FULL & 1)" in SRC["compute"]
    assert "constexpr bool pr = GDN_ROWS_STUB > 1 && (GDN_ROWS_FULL & 1);" in SRC["reader"]
    assert "constexpr bool pr = GDN_ROWS_STUB > 1 && (GDN_ROWS_FULL & 1)" in SRC["writer"]
    # the reader's and the writer's per-row paths are a constexpr branch around the old code (the else keeps it verbatim)
    assert SRC["reader"].count("if constexpr (pr) {") >= 1 and SRC["writer"].count("if constexpr (pr) {") == 1
    assert "} else { { // the item's decay and beta" in SRC["reader"]
    # the compute's waits for decay / beta / mask moved under constexpr guards, false by default
    assert "if constexpr (!pr) { // G-A0b: every repetition has its own decay / beta / mask tile" in SRC["compute"]
    assert "if constexpr (rec_on) { record_pack(); }" in SRC["compute"]
    assert "if constexpr (replay_n) { for (uint32_t p = 0; p < replay_n; ++p) { replay_pass(); } }" in SRC["compute"]
    # the record layout the three kernels agree on: k 512 B | u 512 B | g 64 B at the writer's and the reader's offsets
    assert "REC_PAGE_BYTES = 1088" in (Path(gs.__file__).read_text())
    assert (
        "{.page_id = page, .offset_bytes = 1024}" in SRC["writer"]
        and "{.page_id = page, .offset_bytes = 1024}" in SRC["reader"]
    )
    assert "{.page_id = page, .offset_bytes = 512 + src}" in SRC["reader"]
    assert "{.page_id = page, .offset_bytes = (t * 2 + half) * 64}" in SRC["writer"]


# ---------------------------------------------------------------- the oracle (real shapes, torch fp32)
C, QK, HV, DK = D.QKV_WIDTH, D.QK_WIDTH, D.HEADS, D.HEAD_DIM
W_MAX = 8


def make_inputs(seed):
    g = torch.Generator().manual_seed(seed)
    bf = lambda *shape, scale=1.0: (torch.randn(*shape, generator=g) * scale).to(torch.bfloat16)  # noqa: E731
    return dict(
        x=bf(W_MAX, gs.PROJECTION_WIDTH),
        ring=bf(3, C),
        taps=bf(4, C, scale=0.5),
        dt_bias=torch.randn(HV, generator=g),
        neg_exp_a=-torch.rand(HV, generator=g) * 2.0 - 0.1,
        norm=bf(DK, scale=0.3) + 1,
        state=torch.randn(1, HV, DK, DK, generator=g) * 0.1,
    )


def serial_chain(inp, rows):
    """The serial chain by definition: ``rows`` calls of the 1-row ``reference_step`` with the ring pushed in between.  Returns gated [rows, 1024], states [S_1..S_rows], rings."""
    ring, state, gated, states, rings = [r for r in inp["ring"]], inp["state"], [], [], []
    for j in range(rows):
        row = inp["x"][j : j + 1]
        state, g, *_ = gs.reference_step(
            row, [r.unsqueeze(0) for r in ring], list(inp["taps"]), inp["dt_bias"], inp["neg_exp_a"], inp["norm"], state
        )
        ring = [*ring[1:], row[0, :C]]
        gated.append(g[0])
        states.append(state.clone())
        rings.append(torch.stack(ring))
    return torch.stack(gated), states, rings


def _prologue(inp, x, ring3):
    """conv + SiLU with the ring roles (tap i of row j reads the window [ring0..2, x_0..x_{rows-1}] at j + i), q / k / v (l2-normalised, q scaled), z, the gates: the elementwise ops of ``reference_step``."""
    rows = x.shape[0]
    window = torch.cat([ring3, x[:, :C]])  # [3 + rows, C]
    conv = sum(window[i : i + rows].float() * inp["taps"][i].float() for i in range(4)).to(torch.bfloat16)
    conv = F.silu(conv)
    gq = HV // D.QK_HEADS
    q = conv[:, :QK].reshape(rows, D.QK_HEADS, DK).repeat_interleave(gq, dim=1).float()
    k = conv[:, QK : 2 * QK].reshape(rows, D.QK_HEADS, DK).repeat_interleave(gq, dim=1).float()
    v = conv[:, 2 * QK :].reshape(rows, HV, DK).float()
    l2 = lambda t: t * torch.rsqrt((t * t).sum(-1, keepdim=True) + 1e-6)  # noqa: E731  (reference._l2_norm)
    q, k = l2(q) * (1.0 / math.sqrt(DK)), l2(k)
    z = x[:, gs.QKV_WIDTH : gs.A_COLUMN].reshape(rows, HV, DK)
    a = x[:, gs.A_COLUMN : gs.A_COLUMN + HV].float()
    b = x[:, gs.B_COLUMN : gs.B_COLUMN + HV]
    beta = b.sigmoid().float()
    log_g = inp["neg_exp_a"].float() * F.softplus(a + inp["dt_bias"].float())
    return q, k, v, z, beta, log_g


def row_inputs(inp, rows, vectorised=False):
    """The per-row inputs of the round.  ``vectorised=True``: one call over all rows (what the real kernel does in its prologue: the rows of one tile).  Default: row by row, which is bit-equal to the
    serial chain on the CPU (torch's SIMD exp / softplus give different last bits at different vector positions; the SFPU on device computes every element with the same op, so there the two agree).
    """
    if vectorised:
        return _prologue(inp, inp["x"][:rows], inp["ring"])
    window = torch.cat([inp["ring"], inp["x"][:rows, :C]])
    parts = [_prologue(inp, inp["x"][j : j + 1], window[j : j + 3]) for j in range(rows)]
    return tuple(torch.cat([p[i] for p in parts]) for i in range(6))


def gated_out(inp, o, z):
    """The gated RMSNorm of ``reference_step`` for o [rows, 8, 128] (the kernel's input dtype is bf16)."""
    o = o.to(torch.bfloat16)
    normalized = o.float() * torch.rsqrt(o.float().square().mean(dim=-1, keepdim=True) + gs.EPS)
    normalized = inp["norm"] * normalized.to(o.dtype)
    return (normalized * torch.sigmoid(z.float())).to(o.dtype).reshape(o.shape[0], -1)


def chain_round(inp, rows):
    """V2 chain of the round: o_j and the pending record (k_j, u_j, g_j) per row from S_0 (the same ops, in the same order, as ``gated_delta_recurrent``), S_1.. NOT kept."""
    q, k, v, z, beta, log_g = row_inputs(inp, rows)
    s, outs, records = inp["state"].clone(), [], []
    for j in range(rows):
        g = log_g[j].exp()  # [8]
        s = s * g[None, :, None, None]
        remembered = (s * k[j][None, :, :, None]).sum(dim=-2)
        u = (v[j][None] - remembered) * beta[j][None, :, None]
        s = s + k[j][None, :, :, None] * u[:, :, None, :]
        outs.append((s * q[j][None, :, :, None]).sum(dim=-2)[0])
        records.append((k[j].clone(), u[0].clone(), g.clone()))
    return gated_out(inp, torch.stack(outs), z), records


def replay(s0, records, n):
    s = s0
    for kj, uj, gj in records[:n]:
        s = s * gj[None, :, None, None]
        s = s + kj[None, :, :, None] * uj[None, :, None, :]
    return s


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_round_and_every_rejection_position_equal_the_serial_chain_bitwise(seed):
    inp = make_inputs(seed)
    gated_ref, states, rings = serial_chain(inp, W_MAX)
    gated, records = chain_round(inp, W_MAX)
    assert torch.equal(gated, gated_ref), "all W rows' gated outputs of the round = the serial chain's"
    for n in range(1, W_MAX + 1):  # a rejection after n - 1 proposals: rows 0..n-1 are committed
        poisoned = [
            (kj * float("nan"), uj * float("inf"), gj * float("nan")) if j >= n else (kj, uj, gj)
            for j, (kj, uj, gj) in enumerate(records)
        ]
        committed = replay(inp["state"], poisoned, n)
        assert torch.equal(committed, states[n - 1]), (seed, n)
        window = torch.cat([inp["ring"], inp["x"][:n, :C]])
        assert torch.equal(window[n : n + 3], rings[n - 1]), (
            seed,
            n,
        )  # the ring after n tokens = the last three of the committed window
        assert torch.isfinite(committed).all()


# ---- the chunked (UT / WY) form of the round: the real-kernel candidate
def wy_round(s0, q, k, v, beta, log_g, n_commit=None, neumann=True):
    """One round of one lane, all heads: S_0 [8, DK, DK]; q (scaled), k [W, 8, DK], v [W, 8, DK], beta / log_g [W, 8].  Returns o [W, 8, DK], U [W, 8, DK] (= the records' u_j), the state committed
    after ``n_commit`` rows (default W) rebuilt in ONE matmul from the records, and the (I + L)^-1 used."""
    w = k.shape[0]
    cum = log_g.cumsum(0)  # [W, 8]
    # [j, i, h] = decay j..i+1 (<= 1 below the diagonal).  The upper part is masked, never used, but exp of its positive exponent overflows to inf for strong decays and inf * 0 = NaN: the exponent
    # is CLAMPED to <= 0 before exp (the kernel does the same with an SFPU min), see test_chunked_form_is_finite_and_exact_for_strong_decays
    gam = (cum[:, None, :] - cum[None, :, :]).clamp(max=0).exp()
    low = torch.tril(torch.ones(w, w), diagonal=-1)[:, :, None]  # strictly lower
    incl = torch.tril(torch.ones(w, w))[:, :, None]
    kk = torch.einsum("jhd,ihd->jih", k, k)
    qk = torch.einsum("jhd,ihd->jih", q, k)
    ks0 = torch.einsum("jhd,hde->jhe", k, s0)  # ONE pass over S_0 for every row (and the same for q)
    qs0 = torch.einsum("jhd,hde->jhe", q, s0)
    rhs = beta[:, :, None] * (v - cum.exp()[:, :, None] * ks0)
    lmat = (beta[:, None, :] * gam * kk * low).permute(2, 0, 1)  # [h, j, i]
    eye = torch.eye(w)
    if neumann:  # L^W = 0: (I + L)^-1 = (I - L)(I + L^2)(I + L^4) (3 products for W <= 8, 2 for W <= 4)
        inv = eye - lmat
        p = lmat
        for _ in range(max(1, math.ceil(math.log2(w))) if w > 1 else 0):
            p = p @ p
            inv = inv @ (eye + p)
    else:
        inv = torch.linalg.solve_triangular(eye + lmat, eye.expand_as(lmat), upper=False, unitriangular=True)
    u = torch.einsum("hji,ihe->jhe", inv, rhs)
    o = cum.exp()[:, :, None] * qs0 + torch.einsum("jih,ihe->jhe", qk * incl * gam, u)
    n = w if n_commit is None else n_commit
    wgt = (cum[n - 1][None, :] - cum[:n]).exp()  # [n, 8]: decay from row i to the end of the committed prefix
    s_n = cum[n - 1].exp()[:, None, None] * s0 + torch.einsum("ihd,ihe->hde", k[:n] * wgt[:, :, None], u[:n])
    return o, u, s_n, inv


@pytest.mark.parametrize("seed", [1, 2, 3])
@pytest.mark.parametrize("w", [2, 4, 6, 8])
def test_chunked_round_matches_the_serial_chain_to_fp32_reassociation(seed, w):
    inp = make_inputs(seed)
    q, k, v, z, beta, log_g = row_inputs(inp, w)
    _, states, _ = serial_chain(inp, w)
    gated_chain, records = chain_round(inp, w)
    s0 = inp["state"][0]
    o, u, s_n, _ = wy_round(s0, q, k, v, beta, log_g)
    u_chain = torch.stack([r[1] for r in records])
    rel = lambda a, b: float((a - b).abs().max() / b.abs().max())  # noqa: E731
    assert rel(u, u_chain) < 2e-5
    assert rel(s_n, states[w - 1][0]) < 2e-5
    gated = gated_out(inp, o, z)
    ref = gated_chain.float()
    assert (
        float((gated.float() - ref).abs().max() / ref.abs().max()) < 2e-2
    )  # bf16 outputs: a flip of one bf16 ulp is 2^-8
    # the neumann product IS the inverse (L^8 = 0), and a solver gives the same u
    _, u_solve, _, _ = wy_round(s0, q, k, v, beta, log_g, neumann=False)
    assert rel(u, u_solve) < 1e-5


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_chunked_commit_from_the_records_at_every_rejection_position(seed):
    inp = make_inputs(seed)
    q, k, v, z, beta, log_g = row_inputs(inp, W_MAX)
    _, states, _ = serial_chain(inp, W_MAX)
    s0 = inp["state"][0]
    _, u, _, _ = wy_round(s0, q, k, v, beta, log_g)
    for n in range(1, W_MAX + 1):
        _, _, s_n, _ = wy_round(s0, q, k, v, beta, log_g, n_commit=n)
        assert float((s_n - states[n - 1][0]).abs().max() / states[n - 1][0].abs().max()) < 2e-5, (seed, n)
        # the prefix property: rows >= n (finite garbage: a rejected draft's row) change neither U[:n] nor the committed state
        k2, v2 = k.clone(), v.clone()
        k2[n:], v2[n:] = k2[n:] * 3 + 1, v2[n:] * -2
        _, u2, s_n2, _ = wy_round(s0, q, k2, v2, beta, log_g, n_commit=n)
        torch.testing.assert_close(u2[:n], u[:n], rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(s_n2, s_n, rtol=1e-5, atol=1e-6)


def test_lazy_decay_sequential_form_overflows_and_the_chunked_form_does_not():
    """A sequential kernel could skip the per-row S * g by keeping S' = S / (running decay product): fp32 overflows after a few strong decays (g = 1e-12 per row)."""
    log_g = torch.full((8,), math.log(1e-12))
    assert not torch.isfinite((-log_g.cumsum(0)).exp()[-1]), "exp(+sum |log g|) = 1e96 is inf in fp32"
    cum = log_g.cumsum(0)
    ratios = (cum[:, None] - cum[None, :]).exp().tril()
    assert (
        torch.isfinite(ratios).all() and float(ratios.max()) <= 1.0
    )  # the chunked form only ever forms exp(c_j - c_i), j >= i


def test_pending_record_and_traffic_numbers():
    rec_bytes = gs.REC_PAGE_BYTES
    assert rec_bytes == 1088 and rec_bytes == 4 * (
        2 * DK + 16
    )  # k, u (fp32 x 128) and g (one 64 B segment) per (row, head)
    assert W_MAX * rec_bytes * HV * 4 == 278528  # per layer per chip at B = 4, W = 8: 272 KB written per round


def test_vectorised_prologue_equals_the_row_by_row_one_to_fp32_rounding():
    inp = make_inputs(4)
    for a, b in zip(row_inputs(inp, W_MAX, vectorised=True), row_inputs(inp, W_MAX)):
        torch.testing.assert_close(a.float(), b.float(), rtol=1e-6, atol=1e-7)


# ---- numerics bound of the chunked / WY form on a device-like operand model (the oracle's job: bound what the batched form adds to the serial fp32 recurrence) ----
def _tf32(x):
    """Round to nearest even to 10 mantissa bits: what the unpacker hands the matrix engine (fp32 accumulate)."""
    b = x.contiguous().float().view(torch.int32)
    return ((b + 0xFFF + ((b >> 13) & 1)) & ~0x1FFF).view(torch.float32)


def _tf32_chain(s0, q, k, v, beta, log_g, tf, dtype):
    t = _tf32 if tf else (lambda x: x)
    s, outs = s0.to(dtype), []
    for j in range(q.shape[0]):
        s = s * log_g[j].to(dtype).exp()[:, None, None]
        rem = (t(s).to(dtype) * t(k[j]).to(dtype)[:, :, None]).sum(-2)
        u = (v[j].to(dtype) - rem) * beta[j].to(dtype)[:, None]
        s = s + t(k[j]).to(dtype)[:, :, None] * t(u).to(dtype)[:, None, :]
        outs.append((t(s).to(dtype) * t(q[j]).to(dtype)[:, :, None]).sum(-2))
    return torch.stack(outs), s


def _wy_tf32(s0, q, k, v, beta, log_g, n_commit=None):
    """``wy_round`` with every matmul operand truncated to tf32 (the real kernel's operand precision)."""
    orig = torch.einsum
    torch.einsum = lambda eq, *ops: orig(eq, *[_tf32(o) for o in ops])
    try:
        return wy_round(s0, q, k, v, beta, log_g, n_commit=n_commit)
    finally:
        torch.einsum = orig


@pytest.mark.parametrize("w", [4, 5, 8])
def test_chunked_form_error_bound_with_tf32_operands(w):
    """Gate numbers for the real K-A kernel (measured at W = 4, 5, 8, seeds 1-3: serial o <= 5.0e-4, S <= 4.8e-4; chunked o <= 5.1e-4, S <= 9.8e-4 vs fp64): the batched form adds no more than the
    serial recurrence's own operand error, to within 2x; the bounds below are 3x the measured worst."""
    rel = lambda a, b: float((a.double() - b.double()).abs().max() / b.double().abs().max())  # noqa: E731
    for seed in (1, 2, 3):
        inp = make_inputs(seed)
        q, k, v, z, beta, log_g = row_inputs(inp, w)
        s0 = inp["state"][0]
        o64, s64 = _tf32_chain(s0, q, k, v, beta, log_g, False, torch.float64)
        o_s, s_s = _tf32_chain(s0, q, k, v, beta, log_g, True, torch.float32)
        o_c, _, s_c, _ = _wy_tf32(s0, q, k, v, beta, log_g)
        assert rel(o_s, o64) < 1.5e-3 and rel(s_s, s64) < 1.5e-3, (seed, "serial")
        assert rel(o_c, o64) < 1.5e-3 and rel(s_c, s64) < 3e-3, (seed, "chunked")
        assert rel(o_c, o_s) < 1.8e-3 and rel(s_c, s_s) < 3e-3, (seed, "chunked vs serial")


def test_chunked_form_error_does_not_accumulate_over_rounds():
    """The state is re-fed every round (V2 rebuilds it from the records each round): 32 rounds of W = 8 at a random accepted prefix n in 1..8, chunked + tf32 operands vs the fp64 serial chain over
    the accepted rows only.  Measured (128 rounds, W = 4 and 8, 2 seeds): S rel stays in 3e-4 .. 1.1e-3 with no trend (the delta rule is contractive), the serial tf32 chain in 2e-4 .. 5e-4.
    """
    gen = torch.Generator().manual_seed(0)
    s_c = make_inputs(1)["state"][0].clone()
    s_64 = s_c.double()
    worst = 0.0
    for r in range(1, 33):
        q, k, v, z, beta, log_g = row_inputs(make_inputs(1000 + r), 8)
        n = int(torch.randint(1, 9, (1,), generator=gen))
        _, _, s_c, _ = _wy_tf32(s_c, q, k, v, beta, log_g, n_commit=n)
        _, s_64 = _tf32_chain(s_64, q[:n], k[:n], v[:n], beta[:n], log_g[:n], False, torch.float64)
        worst = max(worst, float((s_c.double() - s_64).abs().max() / s_64.abs().max()))
    assert worst < 3e-3, worst


@pytest.mark.parametrize("log_g", [-5.0, -20.0, math.log(1e-12), -60.0])
def test_chunked_form_is_finite_and_exact_for_strong_decays(log_g):
    """Strong per-row decays (cum over 8 rows down to -480, exp(+480) = inf in fp32): the masked upper triangle of exp(cum_j - cum_i) must not poison the round with inf * 0 = NaN (the unclamped form did)."""
    inp = make_inputs(1)
    q, k, v, z, beta, _ = row_inputs(inp, 8)
    log_gs = torch.full((8, 8), log_g)
    s0 = inp["state"][0]
    o, u, s_n, _ = wy_round(s0, q, k, v, beta, log_gs)
    assert all(bool(torch.isfinite(t).all()) for t in (o, u, s_n))
    o64, s64 = _tf32_chain(s0, q, k, v, beta, log_gs, False, torch.float64)
    rel = lambda a, b: float((a.double() - b.double()).abs().max() / b.double().abs().max())  # noqa: E731
    assert rel(o, o64) < 1e-5 and rel(s_n, s64) < 1e-5, (rel(o, o64), rel(s_n, s64))
