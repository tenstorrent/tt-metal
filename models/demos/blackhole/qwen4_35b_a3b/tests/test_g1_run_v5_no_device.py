# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-H (D-732): g1_run_v5.py (the stage table of QWEN4_WIDE_PLE_BATCH 0 vs 1) and ple_batch_model.py (the stage-time model) on the host: exit codes 0 / 1 / 4 / 5, the id gate of every cell, the drift cell, the model's fit of the measured P."""
import json

import pytest

from models.demos.blackhole.qwen4_35b_a3b.tests.perf.wide import g1_run_v5 as V5
from models.demos.blackhole.qwen4_35b_a3b.ttnn import wide_feed as WF
from models.demos.blackhole.qwen4_35b_a3b.ttnn.dfl import wide_plan as WP

M = V5.M


# ---- the model ------------------------------------------------------------------------------------------------------------------------------------------
def test_ring_taps_match_the_static_tap_plan():
    for w in range(2, 9):
        ring = sum(1 for call in WP.ple_tap_kinds(w) for kind, _ in call if kind == "ring")
        assert M.ring_taps(w) == ring
        assert M.same_round_taps(w) == WF.same_round_taps(w)
    assert [M.ring_taps(w) for w in (4, 5, 6, 8)] == [11, 13, 15, 17]


def test_per_call_fit_reproduces_the_measured_stage_p():
    for w, p in M.MEASURED_P.items():
        assert abs(M.p_per_call(w) - p) <= 2.0


def test_batched_band_is_ordered_flat_in_w_and_saves_the_calls():
    prev, prev_w = None, None
    for w in (4, 5, 6, 8):
        r = M.predict(w)
        assert r["lo"] < r["mid"] < r["hi"] < r["p0"]
        assert r["saving_lo"] < r["saving_mid"] < r["saving_hi"]
        assert 400 < r["lo"] and r["hi"] < 600  # one pass: ~0.45 .. 0.5 ms at every width
        if prev is not None:
            assert 0 < (r["mid"] - prev) / (w - prev_w) < 15  # a few small ops per extra row
        prev, prev_w = r["mid"], w
    assert 2700 < M.predict(8)["saving_mid"] < 2900  # ~2.8 ms at W = 8
    assert 1150 < M.predict(4)["saving_mid"] < 1300
    d = M.predict(8, dev=True)
    assert d["p0"] == M.MEASURED_P_DEV[8] and d["mid"] > M.predict(8)["mid"]
    assert len(M.table()) == 5


def test_small_op_count_drops_the_dead_row_multiply_at_32_rows():
    assert M.small_ops(8, 4) == M.small_ops(7, 4) + 0  # 7 x 4 = 28 rows: one more finish op, one fewer stash matmul
    assert M.small_ops(4, 8) == M.small_ops(4, 4) - 1  # 4 x 8 = 32 rows: no dead rows


# ---- the table ------------------------------------------------------------------------------------------------------------------------------------------
def cell_lines(P, *, loop=20.0, ids_ok=True, first=False, strict=True, contaminated=False, repeat_ok=True):
    """The jsonl records of one fake cell; ``P`` = {width: stage P us}."""
    out = []
    for w, p in P.items():
        out.append(
            dict(ev="width", width=w, loop_ms=loop + 0.4 * w, loop_ms_rep=loop + 0.4 * w + 0.2, replay_total_ms=loop - 2 + 0.4 * w, replay_commit_us=400 + 20 * w, stage_us=[385.0, float(p), 14800.0 + 70 * w], repeat_ok=repeat_ok)
        )  # fmt: skip
    if first:
        out.append(dict(ev="feed_ref", feed="off", file="x"))
    else:
        out.append(dict(ev="feed_gate", feed="off", ok=ids_ok, compared=["ref", "zero8"]))
    out.append(
        dict(
            ev="strict",
            ok=strict and ids_ok,
            failed=[] if strict and ids_ok else ["cross-feed ids differ from feed off"],
        )
    )
    out.append(
        dict(
            ev="contamination",
            cell="c",
            max_load1=5.0 if contaminated else 2.0,
            limit=4.5,
            contaminated=contaminated,
            rerun=True,
        )
    )
    return out


def write(tmp_path, name, recs):
    p = tmp_path / f"{name}.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in recs))
    return str(p)


PER_CALL = {w: M.p_per_call(w) for w in (8, 6, 5, 4)}
BATCHED = {w: M.p_batched(w, 8.0) for w in (8, 6, 5, 4)}


def files(tmp_path, **kw):
    f0 = write(tmp_path, "off_b0", cell_lines(PER_CALL, first=True))
    f1 = write(tmp_path, "off_b1", cell_lines(BATCHED, loop=17.3, **kw))
    return [("off_b0", f0), ("off_b1", f1)]


def test_a_good_window_passes_and_prints_the_saving(tmp_path):
    fs = files(tmp_path) + [("off_b0d", write(tmp_path, "off_b0d", cell_lines(PER_CALL, loop=20.4)))]
    r = V5.stage_compare(fs)
    assert r["rc"] == 0 and not r["failed"] and not r["slower"]
    assert r["summary"]["off"]["p_saving_us"] == pytest.approx(PER_CALL[8] - BATCHED[8], abs=0.2)
    assert r["summary"]["off"]["slope_b1"] < 20 < r["summary"]["off"]["slope_b0"]
    text = "\n".join(r["lines"])
    assert (
        "drift cell" in text
        and "ids off_b1: == the reference cell" in text
        and "ids off_b0: wrote the reference ids" in text
    )
    assert text.count(" yes ") == 4  # every width inside the model band


def test_cross_flag_id_difference_fails_strictly(tmp_path):
    r = V5.stage_compare(files(tmp_path, ids_ok=False))
    assert r["rc"] == 4 and any("off_b1" in x and "STRICT GATE FAILED" in x for x in r["failed"])


def test_a_cell_without_the_id_gate_is_a_failure(tmp_path):
    f0 = write(tmp_path, "off_b0", cell_lines(PER_CALL, first=True))
    recs = [r for r in cell_lines(BATCHED) if r["ev"] != "feed_gate"]
    r = V5.stage_compare([("off_b0", f0), ("off_b1", write(tmp_path, "off_b1", recs))])
    assert r["rc"] == 4 and any("NO ID GATE" in x for x in r["failed"])


def test_a_batched_pass_that_is_not_faster_exits_1(tmp_path):
    f0 = write(tmp_path, "off_b0", cell_lines(PER_CALL, first=True))
    slow = dict(BATCHED)
    slow[4] = PER_CALL[4] + 5
    r = V5.stage_compare([("off_b0", f0), ("off_b1", write(tmp_path, "off_b1", cell_lines(slow)))])
    assert r["rc"] == 1 and r["slower"] == ["off W=4"]


def test_contamination_is_exit_5_only_when_nothing_else_failed(tmp_path):
    assert V5.stage_compare(files(tmp_path, contaminated=True))["rc"] == 5
    assert V5.stage_compare(files(tmp_path, contaminated=True, ids_ok=False))["rc"] == 4


def test_a_p_above_the_model_band_is_reported_not_failed(tmp_path):
    f0 = write(tmp_path, "off_b0", cell_lines(PER_CALL, first=True))
    hi = {w: 1.5 * M.predict(w)["hi"] for w in PER_CALL}
    r = V5.stage_compare([("off_b0", f0), ("off_b1", write(tmp_path, "off_b1", cell_lines(hi)))])
    assert r["rc"] == 0 and any("above the model's band" in x for x in r["lines"])


def test_two_feeds_and_label_errors(tmp_path, expect_error):
    fs = files(tmp_path) + [
        ("dev_b0", write(tmp_path, "dev_b0", cell_lines(PER_CALL))),
        ("dev_b1", write(tmp_path, "dev_b1", cell_lines(BATCHED))),
    ]
    r = V5.stage_compare(fs)
    assert r["rc"] == 0 and set(r["summary"]) == {"off", "dev"}
    with expect_error(ValueError, match="must be"):
        V5.split_label("off")
    assert V5.split_label("dev_b0d") == ("dev", "b0d")


def test_ids_against_the_v4_reference(tmp_path):
    doc = dict(
        v=4,
        gdn="chunk",
        ref_w=4,
        n=4,
        prompts="abc",
        ref=[[1, 2, 3, 4]],
        zero={"8": [[1, 2, 3, 4]]},
        mixed={"8": [[1, 2, 3, 4]]},
    )
    bad = dict(doc, ref=[[1, 2, 3, 9]])
    pa, pb, pc = (tmp_path / n for n in ("a.json", "b.json", "c.json"))
    pa.write_text(json.dumps(doc))
    pb.write_text(json.dumps(doc))
    pc.write_text(json.dumps(bad))
    r = V5.stage_compare(files(tmp_path), (str(pa), str(pb)))
    assert any("EQUAL" in x for x in r["lines"]) and r["rc"] == 0
    r = V5.stage_compare(files(tmp_path), (str(pa), str(pc)))
    assert (
        any("DIFFER (informational)" in x for x in r["lines"]) and r["rc"] == 0
    )  # informational: the v4 window may predate a kernel change
    r = V5.stage_compare(files(tmp_path), (str(pa), str(tmp_path / "missing.json")))
    assert any("not compared" in x for x in r["lines"])


def test_main_routes_the_stage_table_and_delegates_every_cell_to_v4(tmp_path, monkeypatch, capsys):
    fs = [f"{lab}={p}" for lab, p in files(tmp_path)]
    assert V5.main(["--stage-compare", *fs]) == 0
    assert '"ev": "stage_compare"' in capsys.readouterr().out
    seen = []
    monkeypatch.setattr(V5.v4, "main", lambda argv: seen.append(list(argv)) or 7)
    assert V5.main(["--users", "4", "--widths", "8,4"]) == 7 and seen == [["--users", "4", "--widths", "8,4"]]
