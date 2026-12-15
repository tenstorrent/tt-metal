# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-H (D-734): g1_run_v6.py (the commit table of QWEN4_WIDE_COMMIT_BATCH 0 vs 1) and commit_batch_model.py on the host: the fit of the measured commit trace, exit codes 0 / 1 / 4 / 5, the id gate of every cell, the drift cell."""
import json

import pytest

from models.demos.blackhole.qwen4_35b_a3b.tests.perf.wide import g1_run_v6 as V6

CM = V6.CM


def test_the_where_chain_fit_reproduces_the_measured_commit_trace():
    for w, us in CM.MEASURED_OFF.items():
        assert abs(CM.commit_per_call(w) - us) <= 1.0
    for w, us in CM.MEASURED_DEV.items():
        assert abs(CM.commit_per_call(w, dev=True) - us) <= 1.0


def test_the_batched_commit_is_flat_and_saves_the_chain():
    lo, hi = CM.commit_batched(8)
    assert 330 < lo < hi < 370 and CM.commit_batched(4) == (lo, hi)  # flat in W
    assert 200 < CM.predict(8)["saving_lo"] < CM.predict(8)["saving_hi"] < 260  # ~0.23 ms at W = 8 (off)
    assert 60 < CM.predict(4)["saving_mid"] < 95
    d = CM.predict(8, dev=True)
    assert (
        d["c0"] == CM.MEASURED_DEV[8] and d["saving_mid"] > CM.predict(8)["saving_mid"]
    )  # dev also loses derive_writes
    assert d["p_saving"] > CM.predict(8)["p_saving"] and len(CM.table()) == 5


def cell_lines(commit, *, first=False, ids_ok=True, strict=True, contaminated=False, loop=17.0):
    out = []
    for w, c in commit.items():
        out.append(dict(ev="width", width=w, loop_ms=loop + 0.1 * w, loop_ms_rep=loop + 0.1 * w + 0.1, replay_total_ms=loop - 1 + c / 1e3, replay_commit_us=c, stage_us=[385.0, 480.0, 14800.0]))  # fmt: skip
    out.append(
        dict(ev="feed_ref", feed="off", file="x")
        if first
        else dict(ev="feed_gate", feed="off", ok=ids_ok, compared=["ref", "zero8"])
    )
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


CHAIN = {w: CM.commit_per_call(w) for w in (8, 6, 5, 4)}
BATCH = {w: 350.0 for w in CHAIN}


def files(tmp_path, **kw):
    return [
        ("off_c0", write(tmp_path, "off_c0", cell_lines(CHAIN, first=True))),
        ("off_c1", write(tmp_path, "off_c1", cell_lines(BATCH, loop=16.8, **kw))),
    ]


def test_a_good_window_passes_and_prints_the_saving(tmp_path):
    fs = files(tmp_path) + [("off_c0d", write(tmp_path, "off_c0d", cell_lines(CHAIN, loop=17.05)))]
    r = V6.commit_compare(fs)
    assert r["rc"] == 0 and not r["failed"] and not r["slower"]
    assert r["summary"]["off"]["commit_saving_us"] == pytest.approx(CHAIN[8] - 350, abs=0.2)
    assert (
        r["summary"]["off"]["slope_c0"] == pytest.approx(38.8, abs=0.5) and abs(r["summary"]["off"]["slope_c1"]) < 1e-6
    )
    text = "\n".join(r["lines"])
    assert "drift cell" in text and "ids off_c1: == the reference cell" in text and text.count(" yes ") == 4


def test_cross_flag_id_difference_fails_strictly(tmp_path):
    r = V6.commit_compare(files(tmp_path, ids_ok=False))
    assert r["rc"] == 4 and any("off_c1" in x and "STRICT GATE FAILED" in x for x in r["failed"])


def test_a_cell_without_the_id_gate_fails(tmp_path):
    f0 = write(tmp_path, "off_c0", cell_lines(CHAIN, first=True))
    recs = [r for r in cell_lines(BATCH) if r["ev"] != "feed_gate"]
    r = V6.commit_compare([("off_c0", f0), ("off_c1", write(tmp_path, "off_c1", recs))])
    assert r["rc"] == 4 and any("NO ID GATE" in x for x in r["failed"])


def test_a_commit_that_is_not_faster_exits_1_and_contamination_5(tmp_path):
    f0 = write(tmp_path, "off_c0", cell_lines(CHAIN, first=True))
    slow = dict(BATCH)
    slow[4] = CHAIN[4] + 1
    r = V6.commit_compare([("off_c0", f0), ("off_c1", write(tmp_path, "off_c1", cell_lines(slow)))])
    assert r["rc"] == 1 and r["slower"] == ["off W=4"]
    assert V6.commit_compare(files(tmp_path, contaminated=True))["rc"] == 5
    assert V6.commit_compare(files(tmp_path, contaminated=True, ids_ok=False))["rc"] == 4


def test_a_commit_outside_the_band_is_reported_not_failed(tmp_path):
    f0 = write(tmp_path, "off_c0", cell_lines(CHAIN, first=True))
    r = V6.commit_compare(
        [("off_c0", f0), ("off_c1", write(tmp_path, "off_c1", cell_lines({w: 410.0 for w in CHAIN})))]
    )
    assert r["rc"] == 0 and any("outside the model's band" in x for x in r["lines"])


def test_labels_two_feeds_and_main_routing(tmp_path, monkeypatch, capsys, expect_error):
    fs = files(tmp_path) + [
        ("dev_c0", write(tmp_path, "dev_c0", cell_lines(CHAIN))),
        ("dev_c1", write(tmp_path, "dev_c1", cell_lines(BATCH))),
    ]
    assert set(V6.commit_compare(fs)["summary"]) == {"off", "dev"}
    with expect_error(ValueError, match="must be"):
        V6.split_label("off_b1")
    assert V6.split_label("dev_c0d") == ("dev", "c0d")
    assert V6.main(["--commit-compare", *[f"{lab}={p}" for lab, p in files(tmp_path)]]) == 0
    assert '"ev": "commit_compare"' in capsys.readouterr().out
    seen = []
    monkeypatch.setattr(V6.v5, "main", lambda argv: seen.append(list(argv)) or 9)
    assert V6.main(["--users", "4"]) == 9 and seen == [["--users", "4"]]
