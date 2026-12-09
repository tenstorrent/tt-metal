# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU, P5.2 TK2 (D-493 agent D): the host side of the two-stage top-k (``ttnn/fused/topk_two_stage``).

* ``plan``: the integer arithmetic the kernels do (segments per tier, the user's clamped bound, live columns per segment, chunk counts, the empty / ragged / partial segment rows, the reader's read ranges never leave the row page or the live columns, strided dealing);
* the ranking model: the two-stage result equals the single-stage result exactly under the ascending tie rule and agrees in values / set / cut ties under the descending one (the device rule is pinned by the silicon planted-ties fixture);
* the kernels: the verbatim GLM copies are pinned by SHA-256, the ``TK2:``-tagged hunks of the reader / writer and the compile-time proofs (fused rows only, phantom code 0) by source;
* the wrapper: the compile-time / common / runtime argument lists it builds, cross-checked with the kernels' indexing (fake ``ttnn``).
"""

import hashlib
import re
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import topk_two_stage as tk
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.topk_two_stage import plan as pl

KDIR = Path(tk.__file__).resolve().parent / "kernels"
SENT = pl.SENT
TIERS = {131072: 32832, 262144: 65600, 524288: 131136, 1048576: 262208}  # (tier + 128) // 4 + 32
VERBATIM = {  # GLM-5.3 custom_ops/topk_rows/kernels at 34bbc9722bd, copied byte for byte
    "compute_topk_rows.cpp": "6311ead930eba17ecd305d03e3d95f94d157aa69ad6c0c48de0261b4311b25b3",
    "compute_topk_rows_seg.cpp": "b8d89da24339d7d52929d7e90a5456eb56037ddbbf9671ae1bca1fe83e389884",
    "topk_large_indices_compute_body_mode.hpp": "814395d22e5de91d67c8d89d9fb161ccaa7e19419472143cc94138d6b5799aa2",
    "topk_large_indices_metadata.hpp": "f2968116af413effeeab183253296da7ded8831f63cd6d0f0d95fbaf8e563879",
    "topk_large_indices_runtime_args.hpp": "0b8d603621b95b40941950dd87f524ef09e4a6ae7c2070e96b4e9ad8131c719c",
}


def bf16(x):
    return (np.asarray(x, dtype=np.float32).view(np.uint32) & 0xFFFF0000).view(np.float32).astype(np.float64)


def rows_for(w, seed=0):
    rng = np.random.default_rng(seed)
    return {
        "random": bf16(rng.standard_normal(w)),
        "heavy_ties": bf16(rng.integers(0, 6, w).astype(np.float32)),
        "all_equal": np.full(w, 0.5),
        "two_level": bf16(np.where(rng.random(w) < 0.3, 1.0, 0.25)),
    }


# ---------------------------------------------------------------- plan arithmetic
def test_segments_per_tier(expect_error):
    assert {t: pl.n_segments(w) for t, w in TIERS.items()} == {131072: 3, 262144: 5, 524288: 9, 1048576: 17}
    assert pl.n_segments(4064) == 1 and pl.n_segments(8256) == 1
    assert pl.n_segments(16384) == 1 and pl.n_segments(16385) == 2
    with expect_error(ValueError):
        pl.n_segments(1 << 20, seg=32768)  # 64 chunks: the classic (phantom) body is out of scope
    with expect_error(ValueError):
        pl.n_segments(511)  # a row narrower than K


def test_user_len_clamp(expect_error):
    w = 262208
    for bad in (-1, 1 << 32):  # the kernel reads valid as u32: int32 -1 would be W there and 512 here (audit A-6)
        with expect_error(ValueError):
            pl.user_len(bad, w)
    assert pl.user_len(0xFFFFFFFF, w) == w
    assert [pl.user_len(v, w) for v in (0, 1, 511, 512, 513, w - 1, w, w + 1, 1 << 31)] == [
        512,
        512,
        512,
        512,
        513,
        w - 1,
        w,
        w,
        w,
    ]
    assert pl.user_len(5, 300) == 300 and pl.user_len(5, 512) == 512  # a row narrower than K: its width


def test_seg_live_boundaries():
    w = 262208
    for v, want in {
        511: [512] + [0] * 16,
        512: [512] + [0] * 16,
        513: [513] + [0] * 16,
        16383: [16383] + [0] * 16,
        16384: [16384] + [0] * 16,
    }.items():
        assert [pl.seg_live(v, s, w) for s in range(17)] == want, v
    assert [pl.seg_live(16385, s, w) for s in range(3)] == [16384, 1, 0]
    assert [pl.seg_live(32768, s, w) for s in range(3)] == [16384, 16384, 0]
    assert [pl.seg_live(32769, s, w) for s in range(4)] == [16384, 16384, 1, 0]
    assert [pl.seg_live(262144, s, w) for s in (0, 15, 16)] == [16384, 16384, 0]
    assert [pl.seg_live(262145, s, w) for s in (15, 16)] == [16384, 1]
    assert [pl.seg_live(w, s, w) for s in (15, 16)] == [16384, 64]  # the ragged tail segment holds 64 columns
    assert [pl.seg_live(w + 99, s, w) for s in (15, 16)] == [16384, 64]  # a bound past the row is clamped


def test_chunks():
    assert pl.chunks(0) == (1, 512)  # empty: ONE synthesized chunk
    assert [pl.chunks(n) for n in (1, 64, 511, 512, 513, 1024, 1025, 16384)] == [
        (1, 1),
        (1, 64),
        (1, 511),
        (1, 512),
        (2, 1),
        (2, 512),
        (3, 1),
        (32, 512),
    ]


def test_reader_rows_never_leave_the_row_or_the_live_columns():
    w = 262208
    for valid in ([512, 600, 16384, 16385], [262144, w, 3, 40000], [w - 1, w - 63, w - 64, w - 65]):
        rows = pl.reader_rows(valid, w)
        assert len(rows) == len(valid) * 17
        for i, r in enumerate(rows):
            u, s = divmod(i, 17)
            assert r["page"] == u and r["byte_off"] == s * 16384 * 2
            if not r["synth"]:
                live_cols = (r["n_chunks"] - 1) * 512 + r["tail"]
                assert live_cols == r["live"]
                end = r["byte_off"] + live_cols * 2
                assert end <= w * 2, (valid, i)  # never past the row page
                assert live_cols <= min(16384, w - s * 16384)  # never past the segment
                assert s * 16384 + live_cols <= pl.user_len(valid[u], w)  # never past the user's bound
            else:
                assert r["n_chunks"] == 1


def test_deal_covers_every_row_once():
    for rows in (1, 7, 129, 130, 131, 544, 3000):
        for strided in (True, False):
            got = sorted(sum(pl.dealt_rows(pl.deal(rows, 130, strided)), []))
            assert got == list(range(rows)), (rows, strided)


def test_strided_deal_spreads_a_users_segments():
    d = pl.dealt_rows(pl.deal(32 * 17, 130, True))
    core_of = {r: c for c, rs in enumerate(d) for r in rs}
    for u in range(32):
        assert len({core_of[u * 17 + s] for s in range(17)}) == 17  # 17 segments of a user on 17 different cores
    assert max(map(len, d)) == 5  # 544 rows over 130 cores
    # B real lanes first: the busiest core holds ceil(17 B / 130) of their rows (contiguous dealing holds the 5-row blocks together)
    for lanes, want in ((4, 1), (7, 1), (8, 2), (16, 3)):
        live = set(range(lanes * 17))
        assert max(sum(r in live for r in rs) for rs in d) == want, lanes
    c = pl.dealt_rows(pl.deal(32 * 17, 130, False))
    assert max(sum(r < 8 * 17 for r in rs) for rs in c) == 5  # contiguous: 8 lanes = 27 cores with 5 live rows each


# ---------------------------------------------------------------- ranking model
@pytest.mark.parametrize("w", [4064, 32832, 262208])
def test_two_stage_equals_single_stage_asc(w):
    valids = {511, 512, 513, 16384, 16385, 16384 * 2, 16384 * 2 + 1, w - 64, w - 1, w, w + 7}
    for name, row in rows_for(w).items():
        for v in sorted(valids):
            vals, ids = pl.tk2(row, v, rule="asc")
            rv, ri = pl.single_stage(row, v, "asc")
            assert np.array_equal(ids, ri) and np.array_equal(vals, rv), (name, v)


@pytest.mark.parametrize("rule", pl.TIE_RULES)
def test_two_stage_is_a_valid_topk_under_either_rule(rule):
    w = 32832
    for name, row in rows_for(w, 3).items():
        for v in (512, 513, 16385, 16384 * 2 + 5, w):
            vals, ids = pl.tk2(row, v, rule=rule)
            ok_vals, ok_set, *_ = pl.check_topk(row, v, vals, ids)
            assert ok_vals and ok_set, (name, v, rule)


def test_desc_rule_differs_from_single_stage_on_ties():
    # why the device tie rule must be pinned: under "desc" stage 2 prefers a tied candidate of a later segment but a worse-ranked one within a segment
    row = rows_for(32832)["all_equal"]
    _, ids = pl.tk2(row, 32832, rule="desc")
    assert not np.array_equal(ids, pl.single_stage(row, 32832, "desc")[1])
    assert pl.check_topk(row, 32832, *pl.tk2(row, 32832, rule="desc"))[:2] == (True, True)


def test_planted_maxima_at_segment_boundaries():
    w = 262208
    base = np.full(w, -1.0)
    cols = [0, 16383, 16384, 32767, 32768, 262143, 262144, 262207]
    row = base.copy()
    row[cols] = np.arange(len(cols), 0, -1, dtype=np.float64)  # distinct planted maxima, first column highest
    _, ids = pl.tk2(row, w)
    assert ids[: len(cols)].tolist() == cols
    # the tail columns are dead below a bound that ends before them
    _, ids = pl.tk2(row, 262144)
    assert 262144 not in ids.tolist() and 262207 not in ids.tolist()


def test_poison_beyond_the_bound_changes_nothing():
    w = 262208
    row = rows_for(w, 5)["random"]
    for v in (512, 513, 16385, 40000, 262144):
        dirty = row.copy()
        n = pl.user_len(v, w)
        dirty[n:] = 1e30  # the columns the scorer never wrote
        assert np.array_equal(pl.tk2(row, v)[1], pl.tk2(dirty, v)[1]), v


def test_minus_inf_survivors_are_sentinels_and_finite_neg_is_not():
    w = 32832
    row = np.full(w, -np.inf)
    row[[3, 20000]] = [2.0, 1.0]
    vals, ids = pl.tk2(row, w)
    assert ids[:2].tolist() == [3, 20000] and (ids[2:] == SENT).all() and np.isneginf(vals[2:]).all()
    neg = np.full(w, -3.3895e38)  # the scorer's finite NEG (0xFF7F): a real, rankable score
    _, ids = pl.tk2(neg, w)
    assert (ids != SENT).all() and np.array_equal(ids, np.arange(512))


def _ids_of(row, valid, picks):
    """An answer = the given picks (column ids) padded with SENT to 512."""
    return np.array(list(picks) + [SENT] * (512 - len(picks)), dtype=np.int64)


def test_strict_gates_accept_the_model_under_either_rule():
    w = 32832
    for rule in pl.TIE_RULES:
        for name, row in rows_for(w, 4).items():
            for v in (512, 513, 16385, w):
                _, ids = pl.tk2(row, v, rule=rule)
                r = pl.check_topk_strict(row, v, ids)
                assert r["a1"] and r["a2"], (name, v, rule, r)


def test_strict_gates_canonicalize_signed_zero_and_subnormals():
    """B-1a: the device flushes bf16 subnormals to zero and keeps +0 / -0 apart: an answer that picks zeros where torch.topk has subnormals (or the reverse) is correct."""
    w = 4064
    rng = np.random.default_rng(9)
    row = np.zeros(w)
    row[:100] = 1.0 + np.arange(100)  # 100 distinct positives
    row[100:400] = 9.2e-41  # 300 positive subnormals
    row[400:600] = -0.0
    row[600:700] = -9.2e-41
    row[700:] = -1.0
    truth = pl.single_stage(row, w, "asc")[1]
    assert (row[truth] > 0).sum() == 400  # the float top-512 = 100 positives + 300 subnormals + 112 of the zero class
    zeros = np.flatnonzero(
        (np.abs(row) < 2.0**-126) & (np.arange(w) < 700)
    )  # columns 100..699: the zero class (sub-normals and +-0)
    pick = np.concatenate([np.arange(100)[::-1], rng.permutation(zeros)[:412]])
    r = pl.check_topk_strict(row, w, _ids_of(row, w, pick))
    assert r["a1"] and r["a2"], r
    old = pl.check_topk(
        row, w, row[pick], _ids_of(row, w, pick)
    )  # the superseded gate compares floats: false FAIL on the same answer
    assert old[0] is False


def test_strict_gates_reject_what_the_old_comparator_accepted():
    w = 4064
    row = np.full(w, -np.inf)
    row[:300] = np.arange(300, 0, -1, dtype=np.float64)  # 300 finite, strictly decreasing along the columns
    good = _ids_of(row, w, range(300))
    assert pl.check_topk_strict(row, w, good)["a2"]
    bad = good.copy()
    bad[300] = 3000  # a REAL id on a -inf score in place of a sentinel: same value multiset, wrong ids
    r = pl.check_topk_strict(row, w, bad)
    assert r["a1"] and not r["sent_ok"] and not r["a2"], r
    short = good.copy()
    short[299] = SENT  # a finite score dropped for a sentinel: the count is off and the value multiset too
    r = pl.check_topk_strict(row, w, short)
    assert not r["sent_ok"] and not r["a1"] and not r["a2"], r
    swapped = good.copy()
    swapped[[0, 1]] = swapped[[1, 0]]  # same set, same multiset, not in rank order
    r = pl.check_topk_strict(row, w, swapped)
    assert r["a1"] and r["set_ok"] and not r["ordered"] and not r["a2"], r


def test_strict_gates_reject_bad_ids_and_accept_any_tie_class_member():
    w = 32832
    row = rows_for(w)["all_equal"]
    for rule in pl.TIE_RULES:
        assert pl.check_topk_strict(row, w, pl.tk2(row, w, rule=rule)[1])["a2"]
    rng = np.random.default_rng(1)
    assert pl.check_topk_strict(row, w, rng.permutation(w)[:512])["a2"]  # any 512 distinct columns of an all-equal row
    ids = np.arange(512)
    dup = ids.copy()
    dup[7] = dup[8]
    assert not pl.check_topk_strict(row, w, dup)["distinct"]
    far = ids.copy()
    far[5] = w  # beyond the live prefix
    assert not pl.check_topk_strict(row, 700, far)["ids_ok"]
    assert (
        pl.check_topk_strict(row, 700, ids)["ids_ok"]
        and not pl.check_topk_strict(row, 700, np.arange(512) + 200)["ids_ok"]
    )
    low = rows_for(w, 6)["random"]
    _, got = pl.tk2(low, w)
    worse = got.copy()
    worse[0] = np.argmin(low)  # the best element replaced by the worst: values and set both fail
    r = pl.check_topk_strict(low, w, worse)
    assert not r["values_ok"] and not r["set_ok"]


def test_strict_gates_each_flag_has_its_own_witness():
    """One answer per flag, every other flag still true: a gate that stops looking at its own condition is seen (host mutants of the strict gates)."""
    w = 4064
    # (1) a REAL id on a -inf score with the sentinel COUNT unchanged (one finite pick traded for a sentinel): only sent_ok's first clause sees the real id
    row = np.full(w, -np.inf)
    row[:300] = np.arange(300, 0, -1, dtype=np.float64)
    good = _ids_of(row, w, range(300))
    trade = good.copy()
    trade[299], trade[300] = SENT, 3000  # last finite out, a -inf column in: the SENT count is still 212
    r = pl.check_topk_strict(row, w, trade)
    assert not r["sent_ok"] and not r["a2"] and r["ordered"] and r["ids_ok"] and r["distinct"], r
    # (2) heavy ties: a tie class at the cut with room to swap
    tie = rows_for(w, 2)["heavy_ties"].copy()
    tie[:10] = 9.0 + np.arange(
        10
    )  # ten distinct ids strictly above the tie class (value 5, ~680 members) that holds the cut
    ids = pl.single_stage(tie, w, "asc")[1].copy()
    cut = np.sort(tie)[::-1][511]
    top = int(np.flatnonzero(tie > cut)[0])  # an id strictly above the cut
    spare_tied = [int(i) for i in np.flatnonzero(tie == cut) if int(i) not in set(ids.tolist())]
    below = [int(i) for i in np.flatnonzero(tie < cut)]
    assert spare_tied and below and pl.check_topk_strict(tie, w, ids)["a2"]
    k = int(np.flatnonzero(ids == top)[0])
    dropped_above = ids.copy()
    dropped_above[k] = spare_tied[0]  # an above-cut id replaced by a tied one: only `above <= picked` sees it
    r = pl.check_topk_strict(tie, w, dropped_above)
    assert not r["set_ok"] and r["distinct"] and r["ids_ok"], r
    off_class = ids.copy()
    off_class[-1] = below[0]  # a tie-class member replaced by a below-cut id: only `picked <= above | tied` sees it
    r = pl.check_topk_strict(tie, w, off_class)
    assert not r["set_ok"] and r["distinct"] and r["ids_ok"], r
    short = ids.copy()
    short[-1] = SENT  # one tied pick traded for a sentinel: every id is in the class, only the count is wrong
    r = pl.check_topk_strict(tie, w, short)
    assert not r["set_ok"] and r["distinct"] and r["ids_ok"], r
    # (3) a row narrower than K: the true top-k list is padded with -inf
    narrow = np.arange(300, 0, -1, dtype=np.float64)
    r = pl.check_topk_strict(narrow, 300, _ids_of(narrow, 300, range(300)))
    assert r["a1"] and r["a2"], r


def test_translate_offsets_each_segment():
    ids1 = np.full(3 * 512, SENT, dtype=np.int64)
    ids1[[0, 512, 1024]] = [7, 8, 9]
    assert pl.translate(np.array([0, 512, 1024, 5, SENT]), ids1).tolist() == [7, 16384 + 8, 2 * 16384 + 9, SENT, SENT]


# ---------------------------------------------------------------- kernel sources
def test_verbatim_kernels_are_the_glm_ones():
    for name, sha in VERBATIM.items():
        assert hashlib.sha256((KDIR / name).read_bytes()).hexdigest() == sha, name


def test_reader_tk2_hunks_are_present():
    s = (KDIR / "reader_topk_rows.cpp").read_text()
    assert "const uint32_t row_stride = get_arg_val<uint32_t>(2);" in s
    assert "const uint32_t row = start_row + local_row * row_stride;" in s
    assert "constexpr bool seg_in_row = get_compile_time_arg_val(per_row_base + 4) != 0;" in s
    assert "const uint32_t in_page = seg_in_row ? row / seg_div : row;" in s
    assert "const uint32_t in_off = seg_in_row ? (row % seg_div) * seg_cols * element_bytes : 0;" in s
    assert "{.page_id = in_page, .offset_bytes = in_off + chunk * chunk_bytes + tile_offset}" in s
    assert "const uint32_t user_cap = seg_in_row ? input_width : seg_rows_per_user * seg_cols;" in s
    assert "const uint32_t floor_len = llk_k < user_cap ? llk_k : user_cap;" in s
    assert "const uint32_t v = metadata_length < user_cap ? metadata_length : user_cap;" in s
    assert "return v < floor_len ? floor_len : v;" in s
    assert s.count("tk2_user_len(metadata_length)") == 2  # both derivations of the segment row's length use the clamp
    assert "bounds = {1, llk_k, 0};" in s and "synth_from = 0;" in s  # the empty segment: one synthesized chunk
    # compile-time proof that the classic (phantom) path is unreachable
    assert (
        'static_assert(seg_rows_per_user == 0 || phantom_mode == 0, "TK2: stage-1 rows are fused, no phantom chunks");'
        in s
    )
    assert (
        'static_assert(seg_rows_per_user == 0 || seg_cols <= 32 * 512, "TK2: a stage-1 row is at most 32 chunks (fused)");'
        in s
    )
    assert "get_arg_val<uint32_t>(3)" not in s


def test_writer_tk2_hunks_and_translation_are_present():
    s = (KDIR / "writer_topk_rows_seg.cpp").read_text()
    assert "const uint32_t row_stride = get_arg_val<uint32_t>(2);" in s
    assert "const uint32_t row = start_row + local_row * row_stride;" in s
    assert "g = (local == SENT) ? SENT : (v / K) * seg_len + local;" in s
    assert "const uint32_t page = seg_rows_per_user ? row / seg_div : row;" in s
    assert "const uint32_t col_off = seg_rows_per_user ? (row % seg_div) * indices_page_bytes : 0;" in s


def test_every_tk2_difference_from_glm_is_pinned():
    """The diff against the GLM kernels is exactly the reviewed one: the removed lines (so no logic of the GLM kernels is deleted other than these) and the number of added lines."""
    glm = Path("/home/ttuser/ssinghal/main/tt-metal/models/demos/glm53_flash/custom_ops/topk_rows/kernels")
    if not glm.exists():
        pytest.skip("GLM tree not on this box")
    import difflib

    removed = {
        "reader_topk_rows.cpp": [
            "        const uint32_t row = start_row + local_row;",
            "                constexpr uint32_t user_width = seg_rows_per_user * seg_cols;",
            "                const uint32_t user_len = metadata_length < user_width ? metadata_length : user_width;",
            "                const uint32_t user_width = seg_rows_per_user * seg_cols;",
            "                const uint32_t user_len = metadata_length < user_width ? metadata_length : user_width;",
            "                        {.page_id = row, .offset_bytes = chunk * chunk_bytes + tile_offset},",
        ],
        "writer_topk_rows_seg.cpp": ["        const uint32_t row = start_row + local_row;"],
    }
    added_n = {"reader_topk_rows.cpp": 28, "writer_topk_rows_seg.cpp": 5}
    for name in removed:
        a, b = (glm / name).read_text().splitlines(), (KDIR / name).read_text().splitlines()
        d = [x for x in difflib.unified_diff(a, b, lineterm="", n=0) if not x.startswith(("+++", "---", "@@"))]
        assert [x[1:] for x in d if x.startswith("-")] == removed[name], name
        assert len([x for x in d if x.startswith("+")]) == added_n[name], name


# ---------------------------------------------------------------- wrapper: arguments the kernels index
class _Acc:
    def __init__(self, t):
        self.t = t

    def get_compile_time_args(self):
        return [("acc", self.t.name)]


class _Rt(dict):
    def __missing__(self, k):
        self[k] = _Rt()
        return self[k]


class _T:
    def __init__(self, name, shape, page_bytes, aligned=None, dtype=None):
        self.name, self.shape, self._p, self._a = name, shape, page_bytes, aligned or page_bytes
        self.layout, self.dtype = "RM", dtype
        self.mc = NS(buffer_type="DRAM", memory_layout="INTERLEAVED")

    def memory_config(self):
        return self.mc

    def buffer_address(self):
        return {"scores": 0x1000, "valid": 0x2000, "ids1": 0x3000, "vals1": 0x4000, "out": 0x5000, "cand": 0x6000}[
            self.name
        ]

    def buffer_page_size(self):
        return self._p

    def buffer_aligned_page_size(self):
        return self._a


def _fake_ttnn(calls):
    n = lambda **kw: NS(**kw)
    return NS(
        CBFormatDescriptor=lambda **kw: n(**kw),
        FaceGeometry=lambda *a: a,
        CBDescriptor=lambda **kw: n(**kw),
        KernelDescriptor=lambda **kw: n(**kw),
        ProgramDescriptor=lambda **kw: n(**kw),
        RuntimeArgs=_Rt,
        TensorAccessorArgs=_Acc,
        ReaderConfigDescriptor=lambda: "reader",
        WriterConfigDescriptor=lambda: "writer",
        ComputeConfigDescriptor=lambda **kw: ("compute", kw),
        generic_op=lambda io, prog: calls.append((io, prog)) or io[-1],
        bfloat16="bf16",
        float32="f32",
        uint32="u32",
        ROW_MAJOR_LAYOUT="RM",
        BufferType=NS(DRAM="DRAM"),
        TensorMemoryLayout=NS(INTERLEAVED="INTERLEAVED"),
        typecast=lambda t, dt: calls.append(("typecast", t.name, dt)) or _T("cand", t.shape, t.shape[-1] * 2, dtype=dt),
        deallocate=lambda t: calls.append(("deallocate", t.name)),
    )


def _stages(monkeypatch, width=262208, users=32, strided=True):
    calls = []
    monkeypatch.setattr(tk, "ttnn", _fake_ttnn(calls))
    op = object.__new__(tk.TopkTwoStage)
    op.device, op.width, op.users, op.strided = None, width, users, strided
    op.seg = pl.SEG
    op.S = pl.n_segments(width)
    op.cores = [NS(x=x, y=y) for y in range(10) for x in range(13)]
    op.core_set = "grid"
    S = op.S
    scores, valid = _T("scores", [users, 1, 1, width], width * 2), _T("valid", [users, 1], 4, 64)
    ids1, vals1, out = (
        _T("ids1", [users, 1, 1, S * 512], S * 2048, S * 2048),
        _T("vals1", [users, 1, 1, S * 512], S * 2048, S * 2048),
        _T("out", [users, 1, 1, 512], 2048),
    )
    cand = _T("cand", [users, 1, 1, S * 512], S * 1024)
    op._program(scores, ids1, valid=valid, vals=vals1, seg_rows=S)
    op._program(cand, out, ids1=ids1, translate=True)
    return op, calls


def test_stage_one_arguments(monkeypatch):
    op, calls = _stages(monkeypatch)
    (io, prog), _ = calls
    assert [t.name for t in io] == ["scores", "valid", "vals1", "ids1"]
    rd, cp, wr = prog.kernels
    assert (
        rd.kernel_source.endswith("reader_topk_rows.cpp")
        and cp.kernel_source.endswith("compute_topk_rows_seg.cpp")
        and wr.kernel_source.endswith("writer_topk_rows_seg.cpp")
    )
    # reader: [cb_in, chunk_bytes, tile_bytes, tiles, acc(scores)] [meta flag, meta cb, 0, acc(valid)] [acc(scores)] [per_row, seg rows, seg cols, phantom, seg_in_row]
    assert rd.compile_time_args == [
        0,
        1024,
        2048,
        1,
        ("acc", "scores"),
        1,
        3,
        0,
        ("acc", "valid"),
        ("acc", "scores"),
        1,
        17,
        16384,
        0,
        1,
    ]
    assert rd.common_runtime_args == [
        0x1000,
        0x2000,
        262208,
        262208 * 2,
        0,
    ]  # the row page width is the user's cap (seg_in_row)
    assert cp.compile_time_args == [0, 1, 512, 1, 1, 3, 1, 4, 0]  # fused body, per-row metadata, values CB, phantom 0
    assert cp.common_runtime_args == [262208]
    assert wr.compile_time_args == [
        1,
        2,
        2048,
        32,
        32,
        64,
        ("acc", "ids1"),
        17,
        4,
        0,
        16384,
        5,
        ("acc", "vals1"),
        ("acc", "ids1"),
    ]
    assert wr.common_runtime_args == [0x3000, 0x4000, 0, 17 * 2048]
    assert [c.total_size for c in prog.cbs] == [4096, 4096, 2048, 64, 4096]  # in x2, idx x2, scratch, meta, values x2


def test_stage_two_arguments(monkeypatch):
    op, calls = _stages(monkeypatch)
    io, prog = calls[1]
    assert [t.name for t in io] == ["cand", "ids1", "out"]
    rd, cp, wr = prog.kernels
    assert cp.kernel_source.endswith("compute_topk_rows.cpp")
    assert rd.compile_time_args == [
        0,
        1024,
        2048,
        1,
        ("acc", "cand"),
        0,
        0,
        0,
        ("acc", "cand"),
        ("acc", "cand"),
        0,
        0,
        0,
        0,
        0,
    ]
    assert rd.common_runtime_args == [
        0x6000,
        0,
        17 * 512,
        17 * 1024,
        0,
    ]  # no metadata; the candidate row is 17 chunks (fused)
    assert cp.compile_time_args == [0, 1, 512, 1, 0, 0, 0] and cp.common_runtime_args == [17 * 512]
    assert wr.compile_time_args == [
        1,
        2,
        2048,
        32,
        32,
        64,
        ("acc", "out"),
        0,
        0,
        1,
        16384,
        5,
        ("acc", "out"),
        ("acc", "ids1"),
    ]
    assert wr.common_runtime_args == [0x5000, 0, 0x3000, 17 * 2048]
    assert [c.total_size for c in prog.cbs] == [4096, 4096, 2048, 64, 17 * 2048]


def test_runtime_args_are_the_dealt_rows(monkeypatch):
    for strided in (True, False):
        op, calls = _stages(monkeypatch, strided=strided)
        for (io, prog), rows in zip(calls, (32 * 17, 32)):
            rd, cp, wr = prog.kernels
            want = pl.deal(rows, 130, strided)
            for c, (st, n, sd) in zip(op.cores, want):
                assert rd.runtime_args[c.x][c.y] == [st, n, sd] == wr.runtime_args[c.x][c.y]
                assert cp.runtime_args[c.x][c.y] == [n]
            assert sorted(sum((r for r in pl.dealt_rows(want)), [])) == list(range(rows))


def test_wrapper_refuses_a_candidate_row_beyond_the_fused_body(expect_error):
    with expect_error(ValueError):
        tk.TopkTwoStage(None, width=33 * 16384)
    with expect_error(ValueError):
        tk.TopkTwoStage(None, width=2113, seg=1024)  # W * 2 bytes must be a 64 B aligned DRAM page (audit A-7)


def test_kernel_arg_indices_match_the_wrapper():
    """Cross-read: the reader / writer index their runtime args 0 / 1 / 2 and no more; the compute only its row count."""
    for name, n in (
        ("reader_topk_rows.cpp", 3),
        ("writer_topk_rows_seg.cpp", 3),
        ("compute_topk_rows_seg.cpp", 1),
        ("compute_topk_rows.cpp", 1),
    ):
        s = (KDIR / name).read_text()
        assert sorted(set(re.findall(r"get_arg_val<uint32_t>\((\d)\)", s))) == [str(i) for i in range(n)], name
    r = (KDIR / "reader_topk_rows.cpp").read_text()
    assert [int(x) for x in re.findall(r"get_compile_time_arg_val\(per_row_base \+ (\d)\)", r)] == [1, 2, 3, 4]
    w = (KDIR / "writer_topk_rows_seg.cpp").read_text()
    assert "get_compile_time_arg_val(seg_base);" in w and [
        int(x) for x in re.findall(r"get_compile_time_arg_val\(seg_base \+ (\d)\)", w)
    ] == [1, 2, 3, 4]
    assert [int(x) for x in re.findall(r"get_common_arg_val<uint32_t>\((\d)\)", w)] == [1, 2, 3]


def test_defaults_and_the_call_order(monkeypatch):
    import inspect

    assert (
        inspect.signature(tk.TopkTwoStage.__init__).parameters["strided"].default is True
    )  # strided dealing is the design, contiguous is the A/B knob
    op, calls = _stages(monkeypatch)
    calls.clear()
    w, S = op.width, op.S
    op.ids1, op.vals1 = _T("ids1", [32, 1, 1, S * 512], S * 2048, S * 2048), _T(
        "vals1", [32, 1, 1, S * 512], S * 2048, S * 2048
    )
    scores, valid, out = (
        _T("scores", [32, 1, 1, w], w * 2, dtype="bf16"),
        _T("valid", [32, 1], 4, 64, dtype="u32"),
        _T("out", [32, 1, 1, 512], 2048, dtype="u32"),
    )
    assert op(scores, valid, out) is out
    kinds = [c[0] if isinstance(c[0], str) else "program" for c in calls]
    assert kinds == ["program", "typecast", "program", "deallocate"], kinds
    assert [t.name for t in calls[0][0]] == ["scores", "valid", "vals1", "ids1"]  # stage 1 writes the tables
    assert calls[1][1:] == (
        "vals1",
        "bf16",
    )  # the candidate VALUES (fp32) are rounded back to bf16 for stage 2: exact, they came from bf16
    assert [t.name for t in calls[2][0]] == ["cand", "ids1", "out"] and calls[3] == ("deallocate", "cand")


def test_call_refuses_bad_tensors_with_explicit_errors(monkeypatch, expect_error):
    """Audit A-7: the guards are ``raise ValueError`` (they survive ``python -O``): dtype, shape, one-row pages, u32 ``valid``, INTERLEAVED DRAM."""
    op, calls = _stages(monkeypatch)
    w, S = op.width, op.S
    op.ids1, op.vals1 = _T("ids1", [32, 1, 1, S * 512], S * 2048), _T("vals1", [32, 1, 1, S * 512], S * 2048)
    mk = lambda: (
        _T("scores", [32, 1, 1, w], w * 2, dtype="bf16"),
        _T("valid", [32, 1], 4, 64, dtype="u32"),
        _T("out", [32, 1, 1, 512], 2048, dtype="u32"),
    )
    assert op(*mk()).name == "out"
    scores, valid, out = mk()
    scores.dtype = "f32"
    with expect_error(ValueError):
        op(scores, valid, out)
    scores, valid, out = mk()
    scores._p = 4 * w * 2  # a re-paged row: the in-place segment reads would address the wrong bytes
    with expect_error(ValueError):
        op(scores, valid, out)
    scores, valid, out = mk()
    valid.dtype = "i32"
    with expect_error(ValueError):
        op(scores, valid, out)
    scores, valid, out = mk()
    out.shape = [32, 1, 1, 256]
    with expect_error(ValueError):
        op(scores, valid, out)
    for victim in range(3):
        t = list(mk())
        t[victim].mc = NS(buffer_type="L1", memory_layout="INTERLEAVED")
        with expect_error(ValueError):
            op(*t)
    t = list(mk())
    t[1].mc = NS(buffer_type="DRAM", memory_layout="HEIGHT_SHARDED")
    with expect_error(ValueError):
        op(*t)


def test_seg_parameter_flows_through_the_wrapper(monkeypatch):
    """The toy segment width of the ttsim rung reaches the segment count, the reader's segment columns and the writer's translation length; the default is the production 16384."""
    calls = []
    fk = _fake_ttnn(calls)
    fk.CoreCoord, fk.CoreRange, fk.CoreRangeSet = (lambda x, y: NS(x=x, y=y)), (lambda a, b: (a, b)), (lambda r: r)
    fk.DRAM_MEMORY_CONFIG, fk.from_torch = "dram", lambda t, **kw: NS(shape=list(t.shape))
    monkeypatch.setattr(tk, "ttnn", fk)
    dev = NS(compute_with_storage_grid_size=lambda: NS(x=13, y=10))
    d = tk.TopkTwoStage(dev, width=2112, users=3)
    assert (d.seg, d.S) == (pl.SEG, 1)
    op = tk.TopkTwoStage(dev, width=2112, users=3, seg=1024)
    assert (op.seg, op.S) == (1024, 3)
    scores, valid = _T("scores", [3, 1, 1, 2112], 4224), _T("valid", [3, 1], 4, 64)
    ids1, vals1, out, cand = (
        _T("ids1", [3, 1, 1, 1536], 6144, 6144),
        _T("vals1", [3, 1, 1, 1536], 6144, 6144),
        _T("out", [3, 1, 1, 512], 2048),
        _T("cand", [3, 1, 1, 1536], 3072),
    )
    op._program(scores, ids1, valid=valid, vals=vals1, seg_rows=3)
    op._program(cand, out, ids1=ids1, translate=True)
    (_, p1), (_, p2) = calls
    assert p1.kernels[0].compile_time_args[-4:] == [
        3,
        1024,
        0,
        1,
    ]  # seg rows per user, segment columns, phantom, seg_in_row
    assert p2.kernels[2].compile_time_args[7:12] == [0, 0, 1, 1024, 5]  # stage 2 translation length = the segment width
    assert sorted(sum(pl.dealt_rows(pl.deal(9, 130, True)), [])) == list(range(9))
