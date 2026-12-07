# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""b2-qsa F-QSA (a): host oracle of the sparse_sdpa K-split (sink + ones column merge, selection split, post merge as tile math). No ttnn / device.
Run: env -u TT_VISIBLE_DEVICES python -m pytest --noconftest -p no:cacheprovider <this file>"""
import importlib.util
import sys
from pathlib import Path

import pytest
import torch

_p = Path(__file__).resolve().parents[1] / "ttnn" / "ksplit.py"
_s = importlib.util.spec_from_file_location("ksplit", _p)
ksp = importlib.util.module_from_spec(_s)
sys.modules["ksplit"] = ksp  # dataclasses resolve cls.__module__
_s.loader.exec_module(ksp)

SCALE = 256**-0.5
CTX = 2200  # tokens per user in the toy pools (the real one is 8320)
CONFIGS = [(2, 16), (4, 8), (8, 8), (2, 4), (16, 2), (1, 2)]  # (lanes, k)


def _tables(row0, lanes, pos_per_lane, ctx=CTX):
    """The K=1 keep / fill tables exactly as ``StepInputs.host_lanes`` builds them (lane l at position pos_per_lane[l])."""
    keep = torch.zeros(ksp.TILE, ksp.BODY + ksp.TAIL, dtype=torch.int64)
    fill = torch.full((ksp.TILE, ksp.BODY + ksp.TAIL), ksp.SENT, dtype=torch.int64)
    for l in range(lanes):
        length = pos_per_lane[l] + 1
        cb = length // 4
        done = 4 * min(cb, ksp.TOPK)
        tail0 = 4 * cb
        valid = done + (length - tail0)
        keep[row0 + l, :done] = ksp.SENT
        fill[row0 + l, :done] = 0
        fill[row0 + l, done:valid] = torch.arange(length - tail0) + tail0 + l * ctx
    return keep, fill


def test_geometry():
    for lanes, k in CONFIGS:
        ks = ksp.KSplit(k, lanes)
        assert ks.rows == lanes * k <= ksp.MAX_ROWS
        assert ks.cols % ks.chunk == 0 and ks.chunk in (64, 96)
        assert ks.body_cols * k == ksp.BODY and ks.ids_per_row * k == ksp.TOPK
        assert ks.body_cols % 4 == 0
    assert ksp.ROW_BYTES == 1088 and ksp.ROW_BYTES % 64 == 0 and ksp.K_BYTES == 576 and ksp.KV_WIDTH == 544
    assert ksp.KSplit(16, 2).cols == 192 and ksp.KSplit(16, 2).chunk == 96
    assert ksp.KSplit(8, 4).cols == 320 and ksp.KSplit(8, 4).chunk == 64
    assert ksp.KSplit(1, 16).cols == 2112 and ksp.KSplit(1, 16).chunk == 96
    for bad in ((3, 4), (16, 8), (32, 4)):  # k not a power of two / too many virtual rows
        try:
            ksp.KSplit(*bad)
        except ValueError:
            continue
        raise AssertionError(f"KSplit{bad} accepted")


def test_pick_k(monkeypatch):
    monkeypatch.delenv(ksp.ENV_K, raising=False)
    assert [ksp.pick_k(u) for u in (2, 4, 8, 16, 32)] == [16, 8, 8, 1, 1]
    monkeypatch.setenv(ksp.ENV_K, "32")
    assert ksp.pick_k(2) == 32 and ksp.pick_k(4) == 16 and ksp.pick_k(8) == 8  # clipped to lanes * k <= 64
    monkeypatch.delenv(ksp.ENV, raising=False)
    assert not ksp.enabled()
    monkeypatch.setenv(ksp.ENV, "1")
    assert ksp.enabled()


@pytest.mark.parametrize("lanes,k", CONFIGS)
@pytest.mark.parametrize("pos", [0, 5, 100, 700, 2047, 2100, 5000])
def test_selection_split_is_a_partition(lanes, k, pos):
    """Row (l, s) = columns [s * 2048/k, (s + 1) * 2048/k) of the K=1 row (+ the 64 tail columns for the last split), valid entries in the same order."""
    ks, row0, ctx = ksp.KSplit(k, lanes), 16 if lanes <= 16 else 0, 8320
    torch.manual_seed(pos + k)
    ids = torch.stack([torch.randperm(2048 // 4)[: ksp.TOPK] for _ in range(ksp.TILE)]) % (ctx // 4)
    keep, fill = _tables(row0, lanes, [pos + l for l in range(lanes)], ctx=ctx)
    users = list(range(lanes))
    # K=1 reference with the real per-user offsets (user l of tile row row0 + l)
    offs1 = torch.zeros(ksp.TILE, ksp.BODY, dtype=torch.int64)
    for l in range(lanes):
        offs1[row0 + l] = l * ctx + torch.arange(4).repeat(ksp.TOPK)
    one = ksp.selection_ref(ids, offs1, keep, fill)
    got = ksp.selection_split_ref(ids, row0, ctx, users, keep, fill, ks)
    assert got.shape == (ks.rows, ks.cols)
    assert ((got != ksp.SENT).sum(dim=1) >= 1).all()  # F-1: no all-sentinel virtual row reaches sparse_sdpa
    got = ksp.strip_dummy(got, ctx)  # the partition property is about the real keys
    bc = ks.body_cols
    for l in range(lanes):
        ref = one[row0 + l]
        for s in range(k):
            row = got[ks.row(l, s)]
            assert torch.equal(row[:bc], ref[s * bc : (s + 1) * bc]), (l, s)
            tail = ref[ksp.BODY :] if s == k - 1 else torch.full((ksp.TAIL,), ksp.SENT, dtype=torch.int64)
            assert torch.equal(row[bc:], tail), (l, s)
        valid_split = torch.cat([got[ks.row(l, s)] for s in range(k)])
        assert torch.equal(valid_split[valid_split != ksp.SENT], ref[ref != ksp.SENT])
    assert (got <= ksp.SENT).all()


def _toy(lanes, k, pos_list, h=2, seed=0, scale_logits=1.0):
    """A toy pool + queries: per lane a context of ``pos + 1`` tokens in its own region, a K=1 selection (all valid tokens, <= 2112)."""
    g = torch.Generator().manual_seed(seed)
    ctx = CTX
    kv_plain = torch.randn(lanes * ctx, 2 * ksp.HD, generator=g, dtype=torch.float64)  # [V | K]
    q = torch.randn(h, lanes, ksp.HD, generator=g, dtype=torch.float64) * scale_logits
    sel = torch.full((lanes, ksp.BODY + ksp.TAIL), ksp.SENT, dtype=torch.int64)
    for l, pos in enumerate(pos_list):
        n = pos + 1
        sel[l, :n] = l * ctx + torch.arange(n)
    return kv_plain, q, sel


def _full_reference(kv_plain, q, sel):
    qf = torch.cat([torch.zeros_like(q), q], dim=-1)  # V half zero: the logit is q . K
    return ksp.sdpa_ref(qf, kv_plain, sel, ksp.HD, SCALE)


def _split_run(kv_plain, q, sel, ks, sink=ksp.SINK_X):
    """What the chip does: ones column in the pool, K virtual query rows per lane, each on its own slice of the selection, sink, merge."""
    lanes = ks.lanes
    kv_ones = torch.cat(
        [kv_plain[:, : ksp.HD], torch.ones(kv_plain.shape[0], ksp.ONES, dtype=torch.float64), kv_plain[:, ksp.HD :]],
        dim=1,
    )
    qv = torch.zeros(q.shape[0], ks.rows, ksp.KV_WIDTH, dtype=torch.float64)
    qv[:, :, ksp.K_COL :] = q.repeat_interleave(ks.k, dim=1)
    vsel = torch.full((ks.rows, ks.cols), ksp.SENT, dtype=torch.int64)
    bc = ks.body_cols
    for l in range(lanes):
        for s in range(ks.k):
            vsel[ks.row(l, s), :bc] = sel[l, s * bc : (s + 1) * bc]
            if s == ks.k - 1:
                vsel[ks.row(l, s), bc:] = sel[l, ksp.BODY :]
    att = ksp.sdpa_ref(qv, kv_ones, vsel, ksp.V_DIM, SCALE, sink_logit=sink)
    return att


@pytest.mark.parametrize("lanes,k", CONFIGS)
@pytest.mark.parametrize("pos", [0, 3, 90, 700, 2100])
def test_sink_ones_merge_is_exact(lanes, k, pos):
    """sum_s N_s / sum_s D_s equals the dense softmax attention (float64; error ~ D' = sum exp(l - X), << bf16 eps)."""
    ks = ksp.KSplit(k, lanes)
    kv_plain, q, sel = _toy(lanes, k, [pos] * lanes, seed=pos)
    ref = _full_reference(kv_plain, q, sel)  # [H, lanes, 256]
    att = _split_run(kv_plain, q, sel, ks)
    got = ksp.merge_ref(att, ks)
    assert torch.allclose(got, ref, rtol=1e-6, atol=1e-9), (got - ref).abs().max()


def test_fully_masked_split_rows_are_finite():
    """Early positions: most splits select nothing (all sentinel). With the sink the row is exactly 0 / (0 + 1) = 0, no NaN, the merge still sees D > 0."""
    ks = ksp.KSplit(16, 2)
    kv_plain, q, sel = _toy(2, 16, [0, 1])
    att = _split_run(kv_plain, q, sel, ks)
    assert torch.isfinite(att).all()
    assert (att[:, 1:16] == 0).all()  # lane 0, splits 1..15: nothing selected
    assert (ksp.merge_ref(att, ks) == _full_reference(kv_plain, q, sel)).all() or torch.allclose(
        ksp.merge_ref(att, ks), _full_reference(kv_plain, q, sel), rtol=1e-6, atol=1e-9
    )


def test_margin_requirement_is_real():
    """Logits near the sink break the merge (each partial is then normalized by itself): the host check must reject them."""
    ks = ksp.KSplit(4, 4)
    kv_plain, q, sel = _toy(
        4, 4, [900] * 4, seed=3, scale_logits=14.0
    )  # logits of order 14 * 16 * 16 / 16: far above X - 10
    qf = torch.cat([torch.zeros_like(q), q], dim=-1)
    max_logit = max((qf[:, l] @ kv_plain[l * CTX : l * CTX + 901].T * SCALE).max().item() for l in range(4))
    assert not ksp.logit_margin_ok(max_logit)
    ref = _full_reference(kv_plain, q, sel)
    got = ksp.merge_ref(_split_run(kv_plain, q, sel, ks), ks)
    assert not torch.allclose(got, ref, rtol=1e-2, atol=1e-2)
    # the same data with a sink above the margin is exact again
    got2 = ksp.merge_ref(_split_run(kv_plain, q, sel, ks, sink=max_logit + 40.0), ks)
    assert torch.allclose(got2, ref, rtol=1e-6, atol=1e-9)
    assert ksp.logit_margin_ok(30.0) and not ksp.logit_margin_ok(31.0)


@pytest.mark.parametrize("lanes,k,row0", [(2, 16, 0), (2, 16, 16), (4, 8, 16), (8, 8, 8), (16, 2, 16), (1, 2, 31)])
def test_merge_matmul_matches_merge(lanes, k, row0):
    """The group-sum matmul + reciprocal + column broadcast of the post kernel (bf16 inputs, float32 math) == merge_ref, dead rows exactly 0."""
    ks = ksp.KSplit(k, lanes)
    g = torch.Generator().manual_seed(lanes * 100 + k)
    n = torch.randn(ks.rows, ksp.HD, generator=g).bfloat16()
    d = (torch.rand(ks.rows, 1, generator=g) + 0.1).bfloat16()
    att = torch.cat([n, d.expand(ks.rows, ksp.ONES)], dim=1)
    got = ksp.merge_matmul_ref(att, row0, ks)
    ref = ksp.merge_ref(att[None], ks)[0]
    assert got.shape == (ksp.TILE, ksp.HD)
    assert torch.allclose(got[row0 : row0 + lanes].double(), ref, rtol=1e-5, atol=1e-6)
    dead = [r for r in range(ksp.TILE) if not row0 <= r < row0 + lanes]
    assert (got[dead] == 0).all() and torch.isfinite(got).all()
    for g_t in ksp.group_matrices(row0, ks):
        assert g_t.shape == (ksp.TILE, ksp.TILE) and set(g_t.unique().tolist()) <= {0.0, 1.0}
    assert sum(g_t.sum().item() for g_t in ksp.group_matrices(row0, ks)) == ks.rows


def test_row_layouts():
    v, k = torch.randn(ksp.HD), torch.randn(ksp.HD)
    row = ksp.kv_row(v, k)
    assert row.shape == (ksp.KV_WIDTH,) and (row[ksp.HD : ksp.K_COL] == 1).all()
    assert torch.equal(row[: ksp.HD], v.bfloat16()) and torch.equal(row[ksp.K_COL :], k.bfloat16())
    ks = ksp.KSplit(4, 3)
    qn = torch.randn(3, ksp.HD)
    qr = ksp.query_rows(qn, ks)
    assert qr.shape == (12, ksp.KV_WIDTH) and (qr[:, : ksp.K_COL] == 0).all()
    for r in range(12):
        assert torch.equal(qr[r, ksp.K_COL :], qn[r // 4].bfloat16())
    # the stock-op logit over the 544-wide row == q . k (V | ones columns of q are 0)
    logit = (qr[0].float() * row.float()).sum()
    assert torch.allclose(logit, (qn[0].bfloat16().float() * k.bfloat16().float()).sum(), rtol=1e-5)


def test_flag_off_keeps_chain_options(monkeypatch):
    """Plain path untouched when the K-split flag is off: chain_options carries no ksplit key (file-loaded: the package __init__ imports the device stack)."""
    spec = importlib.util.spec_from_file_location(
        "qsa_flag", Path(__file__).resolve().parents[1] / "ttnn" / "qsa_flag.py"
    )
    qf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(qf)
    for name in (qf.ENV, qf.ENV_FID, qf.ENV_KSPLIT):
        monkeypatch.delenv(name, raising=False)
    off = qf.chain_options()
    assert "ksplit" not in off and off == dict(idx_tail=True, sel_pipe=True, post_tiles=2, seg_mask=True, mt_live=True)
    monkeypatch.setenv(qf.ENV_KSPLIT, "1")
    assert qf.chain_options()["ksplit"] is True
    monkeypatch.setenv(qf.ENV_KSPLIT, "0")
    assert qf.chain_options() == off


# ---- integration with the real StepInputs tables (ttnn is imported for QsaShape / StepInputs; no device) -----------------------------------------
def _real_shape(users, ctx=8320):
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.qsa_stock import QsaShape

    return QsaShape(
        hidden=2048, q_heads=8, kv_heads=1, head_dim=256, rope=64, idx_heads=4, idx_dim=128, ratio=4, budget=2048,
        users=users, ctx=ctx, pad_to=2112,
    )  # fmt: skip


@pytest.mark.parametrize("lanes,k", [(2, 16), (4, 8), (8, 8), (2, 4)])
@pytest.mark.parametrize("row0", [0, 16])
@pytest.mark.parametrize("pos", [0, 3, 100, 2047, 2055, 4000])
def test_chain_tables_split_selection_matches_k1(lanes, k, row0, pos):
    """``QsaChipStock.ksplit_host`` on the real ``StepInputs.host`` tables: the K-split selection (emulated like the kernel) holds the K=1 row's tokens."""
    from types import SimpleNamespace

    from models.demos.blackhole.qwen4_35b_a3b.ttnn.qsa_stock import QsaChipStock, StepInputs, block_offsets_host

    s = _real_shape(lanes)
    cos = sin = torch.zeros(s.ctx, s.rope)
    host = StepInputs(s, row0, cos, sin).host(pos)
    ks = ksp.KSplit(k, lanes)
    chain = SimpleNamespace(ks=ks, row0=row0, s=s)
    split = QsaChipStock.ksplit_host(chain, host)
    for name in ("keep_bits", "fill"):
        assert tuple(split[name][0].shape) == (1, 1, ks.rows, ks.cols)
        assert split[name][1:] == host[name][1:]
    assert all(split[n] is host[n] for n in host if n not in ("keep_bits", "fill"))
    g = torch.Generator().manual_seed(pos + k)
    ids = torch.randint(0, (s.ctx // 4), (ksp.TILE, ksp.TOPK), generator=g)
    keep1, fill1 = (host[n][0].reshape(ksp.TILE, -1).to(torch.int64) for n in ("keep_bits", "fill"))
    one = ksp.selection_ref(ids, block_offsets_host(s, row0).to(torch.int64), keep1, fill1)  # K=1 rows (user = lane)
    keep_s, fill_s = (split[n][0].reshape(ks.rows, -1).to(torch.int64) for n in ("keep_bits", "fill"))
    view = ids.reshape(ksp.TILE * k, ks.ids_per_row)[row0 * k : (row0 + lanes) * k]
    got = ksp.selection_ref(view, ksp.split_offsets(s.ctx, list(range(lanes)), ks), keep_s, fill_s)
    assert ((got != ksp.SENT).sum(dim=1) >= 1).all()  # F-1
    got = ksp.strip_dummy(got, s.ctx)
    for lane in range(lanes):
        ref = one[row0 + lane]
        mine = torch.cat([got[ks.row(lane, sp)] for sp in range(k)])
        assert torch.equal(mine[mine != ksp.SENT], ref[ref != ksp.SENT]), (lane, pos)
    # the chain's own ksplit_host is the identity without a K-split
    assert QsaChipStock.ksplit_host(SimpleNamespace(ks=None, row0=row0), host) is host


def test_kv_rows_layout():
    v, k = torch.randn(3, 5, ksp.HD), torch.randn(3, 5, ksp.HD)
    r = ksp.kv_rows(v, k)
    assert r.shape == (3, 5, ksp.KV_WIDTH) and (r[..., ksp.HD : ksp.K_COL] == 1).all()
    assert torch.equal(r[..., ksp.K_COL :], k.bfloat16()) and torch.equal(r[..., : ksp.HD], v.bfloat16())


# ---- the merge precondition measured on real state (probe) -------------------------------------------------------------------------------------
def test_row_max_logits():
    g = torch.Generator().manual_seed(7)
    q = torch.randn(3, 4, ksp.HD, generator=g)
    kv = torch.randn(50, ksp.KV_WIDTH, generator=g)  # the LAST HD columns are the keys (544 layout; 512 works the same)
    sel = torch.full((4, 20), ksp.SENT, dtype=torch.int64)
    sel[0, :5] = torch.tensor([3, 7, 7, 9, 49])
    sel[2, :20] = torch.arange(20)
    got = ksp.row_max_logits(q, kv, sel, SCALE)
    assert got.shape == (3, 4) and torch.isinf(got[:, 1]).all() and torch.isinf(got[:, 3]).all()
    for h in range(3):
        for lane in (0, 2):
            tok = sel[lane][sel[lane] != ksp.SENT]
            ref = max(float((q[h, lane].double() * kv[t, -ksp.HD :].double()).sum()) * SCALE for t in tok.tolist())
            assert abs(float(got[h, lane]) - ref) < 1e-9
    kv512 = torch.cat([kv[:, : ksp.HD], kv[:, ksp.K_COL :]], dim=1)
    assert torch.equal(ksp.row_max_logits(q, kv512, sel, SCALE), got)


def test_margin_report_and_sink_choice():
    ok = ksp.margin_report(torch.tensor([[-20.0, 5.0], [12.0, -ksp.SENT * 0 - torch.inf]]), 40.0)
    assert ok["ok"] and ok["max"] == 12.0 and ok["min"] == -20.0  # -inf (empty lane) ignored
    assert not ksp.margin_report(torch.tensor([31.0]), 40.0)["ok"]  # upper: X - max < 10
    assert not ksp.margin_report(torch.tensor([-36.0]), 40.0)["ok"]  # lower: exp(l - X) underflows
    for hi, lo in [(31, 10), (60, 0), (20, -10), (-20, -50), (5, 5), (-30, -90 + 40)]:
        x = ksp.choose_sink(hi, lo)
        assert x is not None and x - hi >= ksp.MARGIN and x - lo <= ksp.EXP_UNDERFLOW, (hi, lo, x)
        assert ksp.margin_report(torch.tensor([float(hi), float(lo)]), x)["ok"]
    assert ksp.choose_sink(40, -26) is None  # spread 66 > 65: K = 1


def test_d_column_guard_flags_a_violated_margin():
    ks = ksp.KSplit(4, 4)
    kv_plain, q, sel = _toy(4, 4, [900] * 4, seed=5)
    assert ksp.d_column_ok(_split_run(kv_plain, q, sel, ks))
    kv_plain, q, sel = _toy(4, 4, [900] * 4, seed=3, scale_logits=14.0)
    assert not ksp.d_column_ok(_split_run(kv_plain, q, sel, ks))  # D columns ~ 1: the partials were self-normalized


def test_strip_ones_and_sink_env(monkeypatch):
    x = torch.randn(2, 3, ksp.KV_WIDTH)
    y = ksp.strip_ones(x)
    assert (
        y.shape == (2, 3, 2 * ksp.HD)
        and torch.equal(y[..., : ksp.HD], x[..., : ksp.HD])
        and torch.equal(y[..., ksp.HD :], x[..., ksp.K_COL :])
    )
    z = torch.randn(2, 3, 2 * ksp.HD)
    assert ksp.strip_ones(z) is z
    monkeypatch.delenv(ksp.ENV_X, raising=False)
    assert ksp.sink_x() == ksp.SINK_X
    monkeypatch.setenv(ksp.ENV_X, "55")
    assert ksp.sink_x() == 55.0


def test_d81_gain_event_and_program_counts():
    # D-81 report format (absorb_insitu.py): saved_us / (removed x 5.3 us); K-split removes none -> ratio None, ratio_vs_est gates it
    g = ksp.gain_event([100.0, 102.0, 101.0], [60.0, 61.0, 59.0], 0, est_us=80.0)
    assert (g["saved_us"], g["programs_removed"], g["product_us"], g["ratio"], g["ratio_vs_est"]) == (
        41.0,
        0,
        0.0,
        None,
        0.51,
    )
    g = ksp.gain_event([200.0], [150.0], 10)
    assert (g["saved_us"], g["product_us"], g["ratio"]) == (50.0, 53.0, 0.94)
    assert (
        ksp.programs_per_layer(1, 8) == 14 and ksp.programs_per_layer(2, 2) == 15
    )  # MTP: the row-1 index_tail program
    assert (
        ksp.programs_per_layer(1, 2) == 28 and ksp.programs_per_layer(1, 2, tail_fused=True) == 27
    )  # plain B=4 before the key-less pairs
    assert ksp.programs_per_layer(2, 8, tail_fused=True) == 14
    assert (
        ksp.programs_per_layer(2, 8, one_index=True) == 14
        and ksp.programs_per_layer(2, 8, tail_fused=True, one_index=True) == 13
    )
    assert (
        ksp.programs_per_layer(3, 8, one_index=True) == 14 and ksp.programs_per_layer(1, 8, one_index=True) == 14
    )  # K1 folds the rows into one program


def test_d85_expected_saved_us():
    # D-85 gate rule: kernel us of the removed programs + 1.5 us x removed - kernel us added elsewhere (census B=4: (c) hides the smaller 13.7 us tail)
    assert ksp.expected_saved_us(13.7, 1) == 15.2
    assert ksp.expected_saved_us(0.0, 0, 0.0) == 0.0
    assert ksp.expected_saved_us(40.0, 14, 14.7) == 40.0 + 21.0 - 14.7
    # a lever that adds more kernel time than it removes has a negative expectation (K-split at the census context pos 23)
    assert ksp.expected_saved_us(5.0, 0, 8.0) == -3.0


@pytest.mark.parametrize("lanes,k", CONFIGS)
@pytest.mark.parametrize("pos", [0, 3, 7, 64, 255, 700, 1800, 2100])
def test_f1_empty_virtual_rows_get_the_zero_row(lanes, k, pos):
    """F-1 (audit): a virtual row with no valid token holds exactly ONE key, the all-zero pool row ctx - 1; every other row is untouched."""
    ks, row0, ctx = ksp.KSplit(k, lanes), 0, 8320
    keep, fill = _tables(row0, lanes, [pos + l for l in range(lanes)], ctx=ctx)
    kv_, fv_ = ksp.split_tables(keep, fill, row0, ks, ctx)
    raw = fv_.clone()
    for v in range(ks.rows):
        valid = (fv_[v] != ksp.SENT).sum()
        assert valid >= 1, (v, pos)
        if valid == 1 and fv_[v, 0] == ctx - 1:  # an empty row: its keep column is 0 (the dummy comes from fill only)
            assert kv_[v, 0] == 0 and (fv_[v, 1:] == ksp.SENT).all()
    # the dummy key attends the zero row: V = 0 and ones = 0 -> N = D = 0 (the merge is exact even when every other split is empty)
    pool = torch.zeros(ctx, ksp.KV_WIDTH)
    pool[:20, ksp.HD : ksp.K_COL] = 1.0
    q = torch.randn(2, 1, ksp.KV_WIDTH)
    q[..., : ksp.K_COL] = 0.0
    out = ksp.sdpa_ref(q, pool, torch.tensor([[ctx - 1] + [ksp.SENT] * 7]), ksp.V_DIM, 0.0625, sink_logit=ksp.SINK_X)
    assert out.abs().max() == 0.0


def test_qsa_shard_chain_users():
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.layer import QsaShard

    cu = QsaShard.chain_users
    assert cu(0, 16, 4, None, False) == 16  # flag off: unchanged
    assert cu(0, 16, 4, None, True) == 4  # plain slice B = 4: pair 0 takes all, the K-split chain has 4 lanes
    assert cu(1, 16, 4, None, True) == 16  # the pair without live users keeps its pool
    assert cu(0, 16, 8, None, True) == 8 and cu(0, 16, 32, None, True) == 16
    assert (
        cu(0, 16, None, 4, True) == 4 and cu(1, 16, None, 4, True) == 4
    )  # canonical rows: every pair the same live users
    assert cu(0, 8, None, 2, True) == 2  # MTP lanes (rows_per_user 2): B = 4 -> 2 users per pair = 4 lanes
    assert cu(0, 16, None, None, True) == 16  # every lane live


@pytest.mark.parametrize("full,live,rpu", [(8, 2, 2), (8, 4, 2), (16, 4, 1), (16, 8, 1)])
@pytest.mark.parametrize("row0", [0, 16])
def test_live_lanes_pool_keeps_the_lane_tables(full, live, rpu, row0):
    """``QsaShard.chain_users`` (QWEN4_QSA_LIVE_LANES=1 / K-split): the chain with the pool shrunk to the live users builds the SAME per-lane inputs for the live lanes
    (MTP lanes = (user, row) at B = 4 / 8: users 8 -> 2 / 4; plain B = 4 / 8: 16 -> 4 / 8) as the full 16-lane pool: only the per-USER legacy vector ``block_idx`` is shorter.
    """
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.qsa_stock import StepInputs

    sf, sl = _real_shape(full), _real_shape(live)
    g = torch.Generator().manual_seed(full + live)
    cos, sin = torch.randn(sf.ctx, sf.rope, generator=g), torch.randn(sf.ctx, sf.rope, generator=g)
    lp = [100 + 7 * k for k in range(live * rpu)]
    hf = StepInputs(sf, row0, cos, sin, live, rpu).host_lanes(lp)
    hl = StepInputs(sl, row0, cos, sin, live, rpu).host_lanes(lp)
    nl = live * rpu
    for name in hf:
        a, b = hf[name][0], hl[name][0]
        if name == "block_idx":
            assert a.shape[0] == full and b.shape[0] == live
            continue
        assert a.shape == b.shape, name
        rows = [i for i, d in enumerate(a.shape) if d == ksp.TILE]
        if rows:
            d = rows[-2] if len(rows) > 1 and a.shape[-1] != ksp.TILE else rows[0]
            a, b = a.narrow(d, row0, nl), b.narrow(d, row0, nl)
        assert torch.equal(a, b), name


@pytest.mark.parametrize("full,live,rpu", [(8, 1, 2), (8, 2, 2), (8, 4, 2), (16, 4, 1), (16, 8, 1)])
@pytest.mark.parametrize("row0", [0, 16])
def test_live_lanes_pool_keeps_the_fast_lane_tables(full, live, rpu, row0):
    """Stage C / K4 (LIVE_LANES alone, K-split off): the vectorised feed (``host_feed.LaneTables``, what the V2 round feeds after the first round) gives the live lanes of the shrunk pool
    EXACTLY the rows of the full 16-lane pool: B = 1 / 4 / 8 MTP (users 8 -> 1 / 2 / 4 per pair) and plain B = 4 / 8; every table the chain reads, bit for bit.
    """
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.host_feed import SUPPORTED, LaneTables
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.qsa_stock import StepInputs

    sf, sl = _real_shape(full), _real_shape(live)
    g = torch.Generator().manual_seed(full + live + 1)
    cos, sin = torch.randn(sf.ctx, sf.rope, generator=g), torch.randn(sf.ctx, sf.rope, generator=g)
    nl = live * rpu
    a_t, b_t = LaneTables(StepInputs(sf, row0, cos, sin, live, rpu), SUPPORTED), LaneTables(
        StepInputs(sl, row0, cos, sin, live, rpu), SUPPORTED
    )
    for lp in (
        [100 + 7 * k for k in range(nl)],
        [2044 + k for k in range(nl)],
        [3] + [4000 + 5 * k for k in range(nl - 1)],
    ):
        ha, hb = a_t(lp), b_t(lp)
        assert set(ha) == set(hb)
        for name in ha:
            a, b = ha[name][0], hb[name][0]
            assert a.shape == b.shape and ha[name][1:] == hb[name][1:], name
            rows = [i for i, d in enumerate(a.shape) if d == ksp.TILE]
            if rows:
                d = rows[-2] if len(rows) > 1 and a.shape[-1] != ksp.TILE else rows[0]
                a, b = a.narrow(d, row0, nl), b.narrow(d, row0, nl)
            assert torch.equal(a, b), name


def test_live_lanes_pool_at_b1_b4_b8_mtp():
    """The V2 round builds ``QsaShard(users = users // 4, rows_per_user = 2, live_users = B // 2)`` (``model_build.py``): B = 1 / 4 / 8 -> pools of 1 / 2 / 4 users = 2 / 4 / 8 lanes per
    pair with LIVE_LANES, the full 8 users x 2 = 16 lanes without it; a pair without live users (B = 1 on the ring before K7's pair_users plumb) keeps the full pool.
    """
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.layer import QsaShard

    cu = QsaShard.chain_users
    for B, lanes in (
        (2, 2),
        (4, 4),
        (8, 8),
        (16, 16),
    ):  # B = 1 is B = 2's pool until the pair_users plumb: ``live // 2`` is 0 there
        assert cu(0, 8, None, B // 2, True) * 2 == lanes
        assert cu(1, 8, None, B // 2, True) * 2 == lanes  # canonical rows: every pair the same live users
        assert cu(0, 8, None, B // 2, False) == 8
    assert cu(1, 8, None, 0, True) == 8  # idle pair (live_users 0, the B = 1 default today): unchanged


def test_flag_off_is_unchanged(monkeypatch):
    """Default OFF: no K-split chain option, no pool shrink (``chain_users`` identity), the probe gating is inert."""
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import qsa_flag
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.layer import QsaShard

    for env in (qsa_flag.ENV_KSPLIT, qsa_flag.ENV_LIVE):
        monkeypatch.delenv(env, raising=False)
    assert not qsa_flag.ksplit_on() and not qsa_flag.live_lanes_on()
    assert "ksplit" not in qsa_flag.chain_options()
    for users, live_total, live_users in [(16, 4, None), (16, 32, None), (8, None, 2), (16, None, None)]:
        assert QsaShard.chain_users(0, users, live_total, live_users, qsa_flag.live_lanes_on()) == users
    monkeypatch.setenv(qsa_flag.ENV_LIVE, "1")  # LIVE_LANES alone shrinks the pool but does not turn the K-split on
    assert qsa_flag.live_lanes_on() and not qsa_flag.ksplit_on() and "ksplit" not in qsa_flag.chain_options()


def test_one_index_flag_default_off(monkeypatch):
    """K1 (``QWEN4_QSA_ONE_INDEX``): default OFF, no chain option; on = ``one_index`` in the chain options and nothing else changes."""
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import qsa_flag

    monkeypatch.delenv(qsa_flag.ENV_ONE_INDEX, raising=False)
    off = qsa_flag.chain_options()
    assert not qsa_flag.one_index_on() and "one_index" not in off
    monkeypatch.setenv(qsa_flag.ENV_ONE_INDEX, "1")
    assert qsa_flag.one_index_on() and qsa_flag.chain_options() == dict(off, one_index=True)


# ---- audit 2 (D-99): F2-1 tripwire / zero-norm pcc, F2-2 dummy-row guards ---------------------------------------------------------------------------------------


def test_pcc_zero_norm_fails():
    """F2-5: an all-zero (or constant) vector correlates 1.0 only with an EQUAL vector; vs a real one it is 0.0 (it used to be 1.0: R5 passed an all-zero K-split output)."""
    from models.demos.blackhole.qwen4_35b_a3b.tests.perf.qsa import qsa_data as qd

    z, x = torch.zeros(64), torch.randn(64)
    assert qd.pcc(z, x) == 0.0 and qd.pcc(x, z) == 0.0 and qd.pcc(z, z) == 1.0
    assert qd.pcc(torch.full((8,), 3.0), x[:8]) == 0.0 and qd.pcc(x, x) > 0.999999


def test_ks_tripwire_sides():
    """F2-1: the K-split merge tripwire sees the upper side (D column -> 1), the lower side (every numerator exactly 0 = the margin underflow) and NaN."""
    att = torch.zeros(1, 8, 16, ksp.V_DIM)
    att[..., : ksp.HD] = 1e-9  # legit: tiny numerators (e^-X scaled), D ~ 0
    assert ksp.tripwire(att)["ok"]
    bad = att.clone()
    bad[..., ksp.HD :] = 0.5  # upper side: the splits self-normalize
    assert not ksp.tripwire(bad)["ok"] and ksp.tripwire(bad)["dmax"] == 0.5
    low = torch.zeros_like(att)  # lower side: N = D = 0 on every row
    assert not ksp.tripwire(low)["ok"] and ksp.tripwire(low)["nmax"] == 0.0
    nan = att.clone()
    nan[0, 0, 0, 0] = float("nan")
    assert not ksp.tripwire(nan)["ok"] and not ksp.tripwire(nan)["finite"]
    one_empty = att.clone()
    one_empty[0, :, 3, :] = 0.0  # a single exactly-zero row (an empty split) is legal
    assert ksp.tripwire(one_empty)["ok"]


def test_dummy_row_writers_are_guarded():
    """F2-2: ``StepInputs.host(pos >= ctx - 1)`` and ``load_history(hist > ctx - 1)`` raise (they were the two writers of row ctx - 1 without a guard)."""
    from types import SimpleNamespace

    from models.demos.blackhole.qwen4_35b_a3b.ttnn.qsa_stock import QsaChipStock, StepInputs

    s = _real_shape(4)
    cos = sin = torch.zeros(s.ctx, s.rope)
    si = StepInputs(s, 0, cos, sin, 4)
    for pos in (s.ctx - 1, s.ctx, -1):
        try:
            si.host(pos)
        except ValueError as e:
            assert "ctx - 1" in str(e) or "row" in str(e)
            continue
        raise AssertionError(f"host({pos}) accepted")
    si.host(s.ctx - 2)  # the last valid position
    fake = SimpleNamespace(s=s)
    for hist in (s.ctx, s.ctx + 5):
        try:
            QsaChipStock.load_history(fake, torch.zeros(4, 1, hist, 2), torch.zeros(4, 1, hist, 2), None)
        except ValueError:
            continue
        raise AssertionError(f"load_history({hist}) accepted")
