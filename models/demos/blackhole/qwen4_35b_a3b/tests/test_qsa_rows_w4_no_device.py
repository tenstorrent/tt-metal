# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""P4 window W4 (rows path at 256K / 512K / 1M, one layer), CPU only: the pure helpers of ``tests/perf/qsa/tier_stats_w4.py`` that the W4 driver ``run_rows_tier_w4_v1.py`` and its evaluator rely on.

The light recorder agrees with the W3 recorder (``tier_stats``: full sets) on what it keeps, the digests are order independent and see every kind of fault, the streaming output comparison equals ``out_compare``, the
stream is the W3 stream bit for bit, the highest slot and the 8.4M flat row offset are what the driver writes at 1M.
"""
import os

os.environ.pop("TT_VISIBLE_DEVICES", None)


import numpy as np
import torch

from models.demos.blackhole.qwen4_35b_a3b.tests.perf.qsa import tier_stats as ts
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.qsa import tier_stats_w4 as tw
from models.demos.blackhole.qwen4_35b_a3b.ttnn import qsa_rows as rw


def _row(p, seed=0):
    c = (p + 1) // 4
    chosen = np.arange(c) if c <= rw.TOPK else np.arange(rw.TOPK) + (seed * 37 + p) % (c - rw.TOPK + 1)
    return np.array(sorted(rw.composite_positions(p, chosen)))


def _block(slot, cap, p0, n_real, n, a=0, bad=None, order=-1, seed=0):
    """One sub-block of ``n`` rows ([1, 1, n, ROW_W] int64, sentinel padded) for the rows at positions p0 + a + i, in the static layout row = slot * cap + position; ``bad`` = {row index: position to put in place of the last one}."""
    ix = torch.full((1, 1, n, rw.ROW_W), ts.SENT, dtype=torch.int64)
    for i in range(n):
        pos = _row(p0 + a + i if i < n_real else p0 + a + 3, seed)
        if bad and i in bad:
            pos = pos.copy()
            pos[-1] = bad[i]
        ix[0, 0, i, : pos.size] = torch.as_tensor(pos[::order].copy()) + slot * cap
    return [(rw.Block(a, n, False), ix)]


def test_slots_and_the_flat_row_offset_at_1m():
    assert tw.slots_of(2) == [0, 1] and tw.slots_of(8) == [0, 7]
    cap = ts.slot_cap(1048576)
    flat = tw.max_flat_row(8, cap, 1048575)
    assert (
        flat == 7 * cap + 1048574 and 2**23 < flat < 2**24
    )  # the 8.4M case: above 2^23, still exact in float32 and far below 2^32
    assert tw.max_flat_row(2, cap, 1048575) < 2**22


def test_ar1_stream_is_the_w3_loop_bit_for_bit():
    total, hidden, seed = 700, 64, 7
    g = torch.Generator().manual_seed(seed)
    x0 = torch.empty(total, hidden)
    x0[0] = torch.randn(hidden, generator=g)
    for t_ in range(1, total):  # the loop of run_rows_tier_v1.py
        x0[t_] = 0.9 * x0[t_ - 1] + (1 - 0.81) ** 0.5 * torch.randn(hidden, generator=g)
    want = x0.bfloat16()
    for block in (256, 65536):
        got = tw.ar1_stream(total, hidden, seed, block=block)
        assert got.dtype == torch.bfloat16 and torch.equal(got.view(torch.int16), want.view(torch.int16))


def test_row_digests_are_order_independent_and_see_every_fault():
    r = _row(40000)
    base = 7 * 1048832
    ix = torch.full((3, rw.ROW_W), ts.SENT, dtype=torch.int64)
    ix[0, : r.size] = torch.as_tensor(r) + base
    ix[1, : r.size] = torch.as_tensor(r[::-1].copy()) + base  # the same set in another order
    r2 = r.copy()
    r2[10] = r2[10] + 1 if r2[10] + 1 not in r2 else r2[10] - 1  # one token moved
    ix[2, : r.size] = torch.as_tensor(r2) + base
    d = tw.row_digests(ix.numpy(), base)
    assert d.dtype == np.uint64 and d.shape == (3, 4)
    assert (d[0] == d[1]).all() and (d[0] != d[2]).any() and d[0, 0] == r.size
    assert (
        tw.row_digests(ix.numpy(), base)[0] != tw.row_digests(ix.numpy(), base - 1)[0]
    ).any()  # a wrong lane base is visible
    short = ix[:1].clone()
    short[0, r.size - 1] = ts.SENT  # one token dropped
    assert tw.row_digests(short.numpy(), base)[0, 0] == r.size - 1
    empty0 = torch.full((1, rw.ROW_W), ts.SENT, dtype=torch.int64)
    withzero = empty0.clone()
    withzero[0, 0] = base  # token 0 present: only the count tells it from the empty set
    assert tw.row_digests(withzero.numpy(), base)[0, 0] == 1 and tw.row_digests(empty0.numpy(), base)[0, 0] == 0


def test_expected_mask_is_expected_rows():
    for plan in (*ts.tier_plans(16384), [1024, 1028], [2051], [2052], [1024, 4096, 3071]):
        total = sum(plan)
        assert list(np.nonzero(tw.expected_mask(plan, total))[0]) == ts.expected_rows(plan)


def _record(plan, ui, slot, cap, rc, ref, seed=0, bad=None, order=-1, vs=None):
    p0 = 0
    for t_ in plan:
        a = 0
        blocks = []
        while (
            a < t_ and p0 + t_ > rw.DENSE_CTX
        ):  # a chunk that ends in the dense regime runs plain dense attention: it hands no index rows to the recorder
            n = min(64, t_ + (-t_ % 32) - a)
            n_real = min(n, t_ - a)
            blocks += _block(slot, cap, p0, n_real, n, a=a, bad=bad, order=order, seed=seed)
            a += n
        rc.add(ui, p0, t_, blocks, ref=ref, vs=vs)
        p0 += t_


def test_recorder_keeps_what_the_w3_recorder_keeps_in_the_highest_slot():
    cap, slots = 131200, [0, 7]
    plan = [1024, 4096, 3071]  # user 1's shape: a dense chunk, a full chunk, a padded last chunk (3071 real rows)
    rc = tw.Recorder(2, sum(plan), cap, slots)
    _record(plan, 1, 7, cap, rc, ref=True)
    got = rc.check(plan, 1)
    assert (got["missing"], got["extra"], got["ref_bad"], got["n_recorded"]) == (0, 0, 0, sum(plan) - 1024)
    assert (
        got["n_expected"] == sum(plan) - 1024 and got["ref_checked"] == got["n_recorded"]
    )  # the reference ran on EVERY row
    assert 2048 < got["mean_selected_sparse"] < 2056
    # the W3 recorder on the same blocks: the digests are the digests of its sets
    sets, p0 = {}, 0
    for t_ in plan:
        a = 0
        while a < t_ and p0 + t_ > rw.DENSE_CTX:
            n = min(64, t_ + (-t_ % 32) - a)
            sets.update(ts.rows_sets(7, p0, t_, cap, _block(7, cap, p0, min(n, t_ - a), n, a=a)))
            a += n
        p0 += t_
    for (u, p), s in list(sets.items())[:50] + list(sets.items())[-50:]:
        ix = np.full((1, rw.ROW_W), ts.SENT, dtype=np.int64)
        ix[0, : s.size] = s.astype(np.int64) + 7 * cap
        assert (tw.row_digests(ix, 7 * cap)[0] == rc.dig[1, p]).all()
    assert (
        not rc.have[0].any() and rc.have[1, 1024:].all() and not rc.have[1, :1024].any()
    )  # the dense chunk is not a rows chunk; user 0 untouched
    assert (
        all(p % tw.SAMPLE == 0 for (_, p) in rc.sets) and (1, 1067) in rc.sets and (1, 1068) not in rc.sets
    )  # 1067 = 11 x 97: only the sample keeps its set


def test_recorder_reference_names_a_bad_row_and_a_wrong_slot_base():
    cap, slots = 131200, [0, 7]
    plan = [1024, 4096]
    rc = tw.Recorder(2, sum(plan), cap, slots)
    _record(
        plan, 1, 7, cap, rc, ref=True, bad={5: 3}
    )  # the token 3 in place of the last token of row 5 of every block: not causal / tail missing
    got = rc.check(plan, 1)
    assert got["ref_bad"] > 0 and got["ref_first_bad"] is not None
    rc2 = tw.Recorder(
        2, sum(plan), cap, [0, 1]
    )  # the same index rows of slot 7 read with slot 1's base: every token is off by 6 x cap
    _record(plan, 1, 7, cap, rc2, ref=True)
    assert rc2.check(plan, 1)["ref_bad"] > 0
    rc3 = tw.Recorder(2, sum(plan), cap, slots)
    _record(plan, 1, 7, cap, rc3, ref=False)
    assert (
        rc3.check(plan, 1)["ref_bad"] == 0 and rc3.check(plan, 1)["ref_checked"] == 0
    )  # no reference asked: nothing checked, nothing claimed


def test_other_passes_run_the_reference_on_exactly_the_rows_that_differ_from_r():
    cap, slots = 131200, [0, 7]
    plan = [1024, 4096, 4096]
    R = tw.Recorder(2, sum(plan), cap, slots)
    _record(plan, 1, 7, cap, R, ref=True)
    same = tw.Recorder(2, sum(plan), cap, slots)
    _record(plan, 1, 7, cap, same, ref=False, vs=R)  # a pass equal to R: no row needs the reference
    got = same.check(plan, 1)
    assert got["ref_checked"] == 0 and got["ref_bad"] == 0 and got["n_recorded"] == R.check(plan, 1)["n_recorded"]
    diff = tw.Recorder(2, sum(plan), cap, slots)
    _record(
        plan, 1, 7, cap, diff, ref=False, vs=R, seed=1
    )  # other (valid) selections on every sparse row: all of them are checked, all valid
    got = diff.check(plan, 1)
    n_diff = int(
        ((R.dig[1] != diff.dig[1]).any(-1) & diff.have[1]).sum()
    )  # early rows (fewer than TOPK candidates) are selected identically whatever the seed
    assert 0 < n_diff < got["n_recorded"] and got["ref_checked"] == n_diff and got["ref_bad"] == 0
    bad = tw.Recorder(2, sum(plan), cap, slots)
    _record(
        plan, 1, 7, cap, bad, ref=False, vs=R, bad={5: 3}
    )  # a corrupted row that differs from R: the reference names it
    got = bad.check(plan, 1)
    assert got["ref_checked"] > 0 and got["ref_bad"] > 0 and got["ref_first_bad"] is not None


def test_compare_recorders_is_exact_on_all_rows_and_jaccard_on_the_sample():
    cap = 33024
    plan_a, plan_b = ts.tier_plans(16384)
    A, B = tw.Recorder(2, sum(plan_a), cap, [0, 1]), tw.Recorder(2, sum(plan_a), cap, [0, 1])
    _record(plan_a, 0, 0, cap, A, ref=False)
    _record(plan_b, 1, 1, cap, B, ref=False, order=1)  # other plan, other slot, the rows in another entry order
    got = tw.compare_recorders(plan_a, 0, A, plan_b, 1, B)
    assert got["n_positions"] == got["n_common"] == 15359 and got["n_mismatch"] == 0 and got["exact_frac_all"] == 1.0
    assert (
        got["missing_a"] == got["missing_b"] == 0
        and got["mean_jaccard"] == got["min_jaccard"] == 1.0
        and got["n_sample"] > 100
    )
    # one wrong row off the sample, one on it
    C = tw.Recorder(2, sum(plan_a), cap, [0, 1])
    _record(plan_b, 1, 1, cap, C, ref=False)
    C.dig[1, 5001] ^= np.uint64(1)
    got = tw.compare_recorders(plan_a, 0, A, plan_b, 1, C)
    assert (
        got["n_mismatch"] == 1
        and got["first_mismatch"] == [5001]
        and got["exact_frac_all"] < 1.0
        and got["min_jaccard"] == 1.0
    )
    p = 97 * 60  # a sampled position
    C.sets[1, p] = np.concatenate([C.sets[1, p][:-1], np.array([0], np.uint32)])
    got = tw.compare_recorders(plan_a, 0, A, plan_b, 1, C)
    assert got["min_jaccard"] < 1.0 and got["mean_jaccard"] < 1.0
    # a row one side lacks
    C.have[1, 7000] = False
    got = tw.compare_recorders(plan_a, 0, A, plan_b, 1, C)
    assert got["missing_b"] == 1 and got["n_common"] == 15358


def test_out_acc_equals_out_compare_of_the_whole_tensors():
    g = torch.Generator().manual_seed(3)
    a = torch.randn(9000, 32, generator=g).bfloat16()
    b = a.clone()
    b[100] = torch.randn(32, generator=g).bfloat16()  # a dense row differs
    b[5000, 3] = b[5000, 3] + 1  # a sparse row differs
    want = ts.out_compare(a.float(), b.float())
    acc = tw.OutAcc()
    for p0, p1 in (
        (0, 1000),
        (1000, 4096),
        (4096, 9000),
    ):  # irregular pieces, one straddling nothing, one starting inside the sparse regime
        acc.add(a[p0:p1], b[p0:p1], p0)
    got = acc.result()
    assert set(got) == set(want)
    for k in ("pcc_all", "min_token_row_pcc", "pcc_dense_rows", "pcc_sparse_rows", "max_abs"):
        assert abs(got[k] - want[k]) < 2e-6, (k, got[k], want[k])
    assert got["bit_equal"] == want["bit_equal"] and got["nan"] == want["nan"] is False
    one = tw.OutAcc()
    one.add(a[:3000], a[:3000], 0)  # a piece that straddles the dense / sparse boundary
    r = one.result()
    assert r["pcc_all"] == 1.0 and r["bit_equal"] == 1.0 and r["pcc_dense_rows"] == 1.0 and r["pcc_sparse_rows"] == 1.0
    sp = tw.OutAcc()
    sp.add(a[4096:5000], a[4096:5000], 4096)
    assert sp.result()["pcc_dense_rows"] is None  # no dense row in the piece
    bad = tw.OutAcc()
    c = a.clone()
    c[2500, 0] = float("nan")
    bad.add(a[2000:3000], c[2000:3000], 2000)
    assert bad.result()["nan"] is True


def test_out_hash_sees_one_flipped_bit_and_only_that_row():
    g = torch.Generator().manual_seed(5)
    o = torch.randn(6, 2048, generator=g).bfloat16()
    p = o.clone()
    p[3].view(torch.int16)[17] ^= 1  # one bit of one element of row 3
    ho, hp = tw.out_hash(o), tw.out_hash(p)
    assert ho.dtype == torch.int64 and [int(i) for i in (ho != hp).nonzero()] == [3]
    assert torch.equal(ho, tw.out_hash(o.clone()))


def test_host_budget_at_1m_is_below_30_gb_with_the_stream_and_outputs_on_disk():
    """The recorded host state at 1M (the driver's RSS minus the runtime): the stream and R's outputs are on disk (RowFile), so what stays is the digests of R and of the pass under comparison, the sample sets, and one chunk; the peak of the
    cell is the chain's own host pool init (QsaChipStock builds ``torch.zeros(pool).bfloat16()``: a float32 AND a bf16 copy of the pool alive together, measured 30.9 GB incl. the mock device's mirror at 8 users / 1M).
    """
    total, hidden = 1048575, 2048
    chunk = 4096 * hidden * 2 * 4
    digests = 2 * 2 * total * 32 + 2 * total * 8 + 2 * total  # R and one more pass, two users; output hashes; coverage
    sets = 2 * (total // tw.SAMPLE) * 2050 * 4 * 2
    recorder = chunk + digests + sets
    assert recorder < 0.7e9
    pool_k0 = 8 * 1048704 * 512 * 2
    init_peak = (
        pool_k0 * 3 + recorder
    )  # float32 + bf16 copies of the pool + the recorded state (the disk-backed stream / outputs add nothing)
    assert 25e9 < init_peak < 27e9
    assert init_peak + 3e9 < 30e9  # + about 3 GB of runtime / torch: inside the 30 GB budget (H1)
    with_ram_state = init_peak + total * hidden * 2 + total * 2 * hidden * 2
    assert with_ram_state > 30e9  # the RAM-resident stream + outputs (the first draft) would not have fitted


def test_row_file_appends_and_reads_back_bit_exactly(tmp_path, expect_error):
    g = torch.Generator().manual_seed(3)
    f = tw.RowFile(str(tmp_path / "x.bin"), 40)
    parts = [torch.randn(n, 40, generator=g).bfloat16() for n in (7, 33, 1, 64)]
    for x in parts:
        f.append(x)
    whole = torch.cat(parts)
    assert f.n == whole.shape[0]
    for a, t in ((0, 105), (5, 9), (40, 1), (41, 64), (104, 1)):
        assert torch.equal(f.read(a, t), whole[a : a + t])
    with expect_error(AssertionError, "100, 6, 105"):
        f.read(100, 6)
    with expect_error(AssertionError, "exists"):
        tw.RowFile(str(tmp_path / "x.bin"), 40)  # an existing file is refused
    with expect_error(AssertionError, "float32"):
        f.append(torch.zeros(3, 40))  # float32 is refused
    f.remove()
    assert not (tmp_path / "x.bin").exists()


def test_wait_ack_returns_the_windows_answer_or_times_out(tmp_path):
    ack, now = tmp_path / "x.hold_ok", [0.0]

    def clock():
        return now[0]

    def sleep(dt):
        now[0] += dt
        if now[0] >= 6:  # the window writes its answer 6 s in
            ack.write_text("ok 2.31\n")

    assert tw.wait_ack("", 10) == "none"  # no window: nothing to wait for
    assert tw.wait_ack(str(ack), 100, sleep=sleep, clock=clock) == "ok 2.31" and 6 <= now[0] < 9
    ack.unlink()
    now[0] = 0.0
    assert tw.wait_ack(str(ack), 5, sleep=lambda dt: now.__setitem__(0, now[0] + dt), clock=clock) == "timeout"
    ack.write_text("")
    assert tw.wait_ack(str(ack), 5) == "empty"
    ack.write_text("fail 9.9")
    assert tw.wait_ack(str(ack), 5) == "fail 9.9"
