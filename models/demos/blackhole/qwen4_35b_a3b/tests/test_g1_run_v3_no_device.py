# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-H (D-724): g1_run_v3.py on the host: the cross-feed token gate (patched into v2's ``info_compare``), the comparison table / gates, the argv plumbing."""
import json
from types import SimpleNamespace

from models.demos.blackhole.qwen4_35b_a3b.tests.perf.wide import g1_run_v3 as V3


def width_rec(w, loop, phases, tok=True, host=None):
    return dict(
        ev="width",
        width=w,
        loop_ms=loop,
        host_ms=host,
        tokens_zero_ok=tok,
        tokens_mixed_ok=tok,
        host_phase_ms=dict(read_wait=17.0, **phases),
    )


def phases(rows, lane=0.46, w=8, scale=1.0):
    return dict(
        ids=0.05,
        lane_pos=lane,
        ple_rows=0.05 * rows * scale,
        ple_taps=0.02 * rows * scale,
        stages_launch=0.01,
        accept_masks=0.04 * rows * scale,
        commit_launch=0.005,
    )


def write(tmp_path, name, cells, gates=()):
    p = tmp_path / f"{name}.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in [*cells, *gates]) + "\n")
    return str(p)


def test_pop():
    argv = ["a", "--tokens-out", "x.json", "b", "--tokens-ref", "y.json"]
    assert (
        V3._pop(argv, "--tokens-out") == "x.json"
        and V3._pop(argv, "--tokens-ref") == "y.json"
        and V3._pop(argv, "--nope") is None
    )
    assert argv == ["a", "b"]


def test_feed_gate(tmp_path):
    ref = tmp_path / "ref.json"
    ref.write_text(json.dumps([[1, 2, 3, 4], [5, 6, 7, 8]]))
    assert V3.feed_gate([[1, 2, 3, 4], [5, 6, 7, 8]], str(ref), 4)["ok"]
    g = V3.feed_gate([[1, 2, 9, 4], [5, 6, 7, 8]], str(ref), 4)
    assert not g["ok"] and g["mismatches"][0]["user"] == 0 and g["mismatches"][0]["first"] == 2
    assert not V3.feed_gate([[1, 2, 3], [5, 6, 7, 8]], str(ref), 4)["ok"]  # too short
    assert not V3.feed_gate([[1, 2, 3, 4]], str(ref), 4)["ok"]  # a user missing


def fake_v2(ref_ids, rc=0):
    calls = []
    mod = SimpleNamespace()
    mod.info_compare = lambda ref, files, n: calls.append(("orig", n)) or []

    def main(argv):
        calls.append(("argv", list(argv)))
        mod.info_compare(ref_ids, {}, 4)  # v2's run: right after the reference pass
        return rc

    mod.main = main
    return mod, calls


def test_run_writes_the_reference_and_gates_against_a_saved_one(tmp_path, monkeypatch, capsys):
    ref = [[1, 2, 3, 4], [5, 6, 7, 8]]
    out, saved, jl = tmp_path / "ref_off.json", tmp_path / "saved.json", tmp_path / "run.jsonl"
    mod, calls = fake_v2(ref)
    monkeypatch.setattr(V3, "_load_v2", lambda: mod)
    monkeypatch.setenv("QWEN4_WIDE_FEED", "")
    assert V3.run(["--users", "2", "--tokens-out", str(out), "--out", str(jl)]) == 0
    assert (
        json.loads(out.read_text()) == ref
        and ("argv", ["--users", "2", "--out", str(jl)]) in calls
        and ("orig", 4) in calls
    )
    assert json.loads(jl.read_text().splitlines()[0])["ev"] == "feed_ref"
    # a dev run against the saved off ids: equal -> 0, different -> rc 4 and a feed_gate event
    saved.write_text(json.dumps(ref))
    monkeypatch.setenv("QWEN4_WIDE_FEED", "dev")
    mod, _ = fake_v2(ref)
    monkeypatch.setattr(V3, "_load_v2", lambda: mod)
    assert V3.run(["--tokens-ref", str(saved)]) == 0
    mod, _ = fake_v2([[1, 2, 3, 4], [5, 6, 0, 8]])
    monkeypatch.setattr(V3, "_load_v2", lambda: mod)
    assert V3.run(["--tokens-ref", str(saved), "--out", str(jl)]) == 4
    gate = [json.loads(line) for line in jl.read_text().splitlines() if '"feed_gate"' in line][-1]
    assert gate["feed"] == "dev" and gate["ok"] is False
    # v2's own failure rc passes through
    mod, _ = fake_v2(ref, rc=3)
    monkeypatch.setattr(V3, "_load_v2", lambda: mod)
    assert V3.run([]) == 3


def test_compare_pass_and_targets(tmp_path):
    off = write(tmp_path, "off", [width_rec(8, 20.0, phases(8)), width_rec(4, 17.0, phases(4))])
    dev = write(
        tmp_path,
        "dev",
        [width_rec(8, 18.9, phases(8, scale=0.1)), width_rec(4, 16.2, phases(4, scale=0.1))],
        gates=[dict(ev="feed_gate", ok=True)],
    )
    res = V3.compare(dict(off=off, dev=dev))
    assert res["rc"] == 0 and res["widths"] == [8, 4]
    text = "\n".join(res["lines"])
    assert (
        "dev vs off: loop wall gain per width (ms) {8: 1.1, 4: 0.8}" in text
        and "off: host phases W=8" in text
        and "SLOWER" not in text
    )
    assert res["host_sums"]["dev"][8] < res["host_sums"]["off"][8]


def test_compare_flags_a_slower_dev_and_failed_tokens(tmp_path):
    off = write(tmp_path, "off", [width_rec(8, 20.0, phases(8))])
    slow = write(tmp_path, "slow", [width_rec(8, 20.9, phases(8))])
    assert V3.compare(dict(off=off, host=slow))["rc"] == 1
    badtok = write(tmp_path, "bad", [width_rec(8, 19.0, phases(8), tok=False)])
    assert V3.compare(dict(off=off, dev=badtok))["rc"] == 4
    badgate = write(tmp_path, "badgate", [width_rec(8, 19.0, phases(8))], gates=[dict(ev="feed_gate", ok=False)])
    res = V3.compare(dict(off=off, dev=badgate))
    assert res["rc"] == 4 and "cross-feed ids differ" in "\n".join(res["lines"])


def test_main_dispatch_and_slope(tmp_path, capsys):
    off = write(tmp_path, "off", [width_rec(8, 20.0, phases(8)), width_rec(4, 17.0, phases(4))])
    assert V3.main(["--feed-compare", f"off={off}", "--target-ms", "3", "--target-slope", "1"]) == 0
    out = capsys.readouterr().out
    assert "MET" in out and '"ev": "feed_compare"' in out
    assert V3.fit_slope([4, 8], [1.0, 2.0]) == 0.25 and V3.fit_slope([4], [1.0]) is None
