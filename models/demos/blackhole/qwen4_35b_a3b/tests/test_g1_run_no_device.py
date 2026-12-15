# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-H (D-720): the pure parts of the G1 window runner ``tests/perf/wide/g1_run.py``: the oracle-corruption pattern (every advance 1 .. W occurs, the emitted ids do not depend on it), the token comparison against
the production W = 2 file, the steady-state windowing, the width-slope fit, the gate bands (W = 8 <= 27.1 ms PASS, 28.9 conditional, stop 31.7; W = 6 <= 23.6; W = 5 <= 21.9) and the split of c into the section-9 terms."""
import importlib.util
import json
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location("g1_run_pure", Path(__file__).parent / "perf" / "wide" / "g1_run.py")
g1 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(g1)


@pytest.mark.parametrize("k", [3, 4, 5, 7])
def test_the_pattern_covers_every_accepted_count_for_every_user(k):
    for u in range(4):
        assert {g1.target_accept(r, u, k) for r in range(6 * (k + 1))} == set(range(k + 1))
    assert {g1.target_accept(0, u, k) for u in range(4)} != {0}  # users are out of phase


def test_the_oracle_keeps_exactly_target_accept_references():
    B, k, vocab = 4, 7, 1000
    ref = [[(u * 13 + i * 7) % vocab for i in range(60)] for u in range(B)]
    hook = g1.oracle_hook(ref, B, k, vocab)
    for rnd in range(20):
        emitted = [ref[u][: 5 + rnd + u] for u in range(B)]
        d = hook(rnd, emitted, None)
        assert d.shape == (B, k)
        for u in range(B):
            n, a = len(emitted[u]), g1.target_accept(rnd, u, k)
            assert d[u, :a].tolist() == ref[u][n : n + a]
            if a < k:
                assert d[u, a] != ref[u][n + a]  # the first wrong draft is never the reference id
    ref_short = [r[:8] for r in ref]  # past the end of the reference: pads with 0, never indexes out of range
    d = g1.oracle_hook(ref_short, B, k, vocab)(0, [r[:7] for r in ref_short], None)
    assert d.shape == (B, k)


def test_compare_tokens():
    ref = [[1, 2, 3, 4], [5, 6, 7, 8]]
    assert g1.compare_tokens([[1, 2, 3, 4, 9], [5, 6, 7, 8]], ref, 4)["ok"]
    r = g1.compare_tokens([[1, 2, 9, 4], [5, 6, 7, 8]], ref, 4)
    assert not r["ok"] and r["mismatches"][0] == dict(user=0, first=2, got=[9, 4], ref=[3, 4])
    assert not g1.compare_tokens([[1, 2, 3], [5, 6, 7, 8]], ref, 4)["ok"]  # too short is a mismatch, not a pass
    assert not g1.compare_tokens([[1, 2, 3, 4]], ref, 4)["ok"]  # a missing user


def test_advance_histogram_and_steady_window():
    rounds = [dict(adv=[1, 2, 3, 3]), dict(adv=[3, 1, 1, 2])]
    assert g1.advance_histogram(rounds, 3) == [3, 2, 3]
    stamps = [0.0, 1.0, 1.5, 2.5, 3.0, 3.5, 4.5, 5.0]
    assert g1.steady(stamps, skip=2) == pytest.approx([1.0, 0.5, 0.5, 1.0, 0.5])
    assert g1.summarize_ms([0.020, 0.030, 0.040]) == dict(n=3, median=30.0, q1=25.0, q3=35.0, min=20.0)
    assert g1.summarize_ms([]) == dict(n=0)


def test_fit_line_recovers_the_slope():
    ws = [4, 5, 6, 8]
    c, a = g1.fit_line(ws, [20.2 + 0.84 * w for w in ws])
    assert c == pytest.approx(0.84) and a == pytest.approx(20.2)
    assert g1.fit_line([8], [27.0]) is None


@pytest.mark.parametrize(
    "w,ms,expect",
    [
        (8, 27.1, "PASS"),
        (8, 27.11, "CONDITIONAL"),
        (8, 28.9, "CONDITIONAL"),
        (8, 28.91, "OVER"),
        (8, 31.7, "OVER"),
        (8, 31.71, "STOP"),
        (6, 23.6, "PASS"),
        (6, 23.7, "OVER"),
        (5, 21.9, "PASS"),
        (5, 22.0, "OVER"),
        (4, 19.0, "NA"),
        (8, None, "NA"),
    ],
)
def test_bands(w, ms, expect):
    assert g1.band(w, ms) == expect


def test_verdict_lines_pass_only_with_every_gate_and_every_token_check():
    good = {
        8: dict(loop_ms=26.0, tokens_zero_ok=True, tokens_mixed_ok=True),
        6: dict(loop_ms=22.0, tokens_zero_ok=True, tokens_mixed_ok=True),
        5: dict(loop_ms=21.0, tokens_zero_ok=True, tokens_mixed_ok=True),
        4: dict(loop_ms=20.0, tokens_zero_ok=True, tokens_mixed_ok=True),
    }
    assert g1.verdict_lines(good, dict(total=0.8))[-1] == "G1 PASS"
    slow = {**good, 8: dict(good[8], loop_ms=29.5)}
    assert g1.verdict_lines(slow)[-1].startswith("G1 NOT PASS")
    wrong = {**good, 5: dict(good[5], tokens_mixed_ok=False)}
    assert g1.verdict_lines(wrong)[-1].startswith("G1 NOT PASS")
    untested = {**good, 6: dict(good[6], tokens_zero_ok=None, tokens_mixed_ok=None)}  # no reference file: never a pass
    assert g1.verdict_lines(untested)[-1].startswith("G1 NOT PASS")
    assert g1.verdict_lines(good)[0].startswith(
        "W=8 loop wall 26.0 ms: PASS (<= 27.1, conditional <= 28.9, stop > 31.7)"
    )


def test_terms_split_c_and_combine_reads_the_cell_files(tmp_path):
    t = g1.terms(dict(total=0.84, commit=0.03, host=0.04, gdn=0.10, ple=0.05))
    assert t["qsa"] == g1.BUDGET_C_MS["qsa"]
    assert t["moe_incl_flat_by_difference"] == pytest.approx(0.84 - (0.03 + 0.04 + 0.10 + 0.05 + 0.07), abs=1e-4)
    assert t["measured"] == ["total", "commit", "host", "gdn", "ple"]
    assert g1.terms(dict(total=0.84), qsa_c=0.2)["qsa"] == 0.2
    files = []
    for tag, total in ((None, 0.90), ("gdn", 0.80), ("ple", 0.86)):
        f = tmp_path / f"{tag}.jsonl"
        f.write_text(
            json.dumps(dict(ev="built"))
            + "\n"
            + json.dumps(dict(ev="slope", ablate=tag, ms_per_extra_row=dict(total=total, commit=0.03, host=0.04)))
            + "\n"
        )
        files.append(str(f))
    c = g1.combine(g1.read_slopes(files))
    assert c["gdn"] == pytest.approx(0.10) and c["ple"] == pytest.approx(0.04) and c["commit"] == 0.03
    assert g1.main(["--combine", *files]) == 0  # the host-only entry (no ttnn import)


# ---- v2 (g1_run_v2.py): the in-process reference gate, the cold-artifact checks, the stub label -----------------------------------------------------------------
V2 = importlib.util.spec_from_file_location("g1_run_v2_pure", Path(__file__).parent / "perf" / "wide" / "g1_run_v2.py")
g2 = importlib.util.module_from_spec(V2)
V2.loader.exec_module(g2)

# the first G1 window (v1, base.jsonl): W = 8 ran first and was cold; replay-only totals and host_ms are the measured ones
FIRST_WINDOW = {
    4: dict(loop_ms=27.05, replay_total_ms=26.341, host_ms=0.709),
    5: dict(loop_ms=31.519, replay_total_ms=30.517, host_ms=1.002),
    6: dict(loop_ms=36.006, replay_total_ms=34.64, host_ms=1.366),
    8: dict(loop_ms=61.98, replay_total_ms=42.825, host_ms=19.155),
}


def test_the_cold_width_is_flagged_alone_and_its_steady_wall_is_modelled():
    cold = g2.cold_check(FIRST_WINDOW)
    assert {w for w, c in cold.items() if c["suspect"]} == {8}  # one outlier never flags its neighbours
    assert cold[8]["dev"] > 0.3
    exp = g2.expected_loop_ms(
        FIRST_WINDOW, 8
    )  # 42.825 replay-only + the host time of W = 4 .. 6 extrapolated (~2.0 ms)
    assert exp == pytest.approx(44.84, abs=0.05)
    steady = {**FIRST_WINDOW, 8: dict(loop_ms=44.9, replay_total_ms=42.825, host_ms=2.075)}
    assert not any(c["suspect"] for c in g2.cold_check(steady).values())
    assert g2.cold_check({4: dict(loop_ms=1.0), 8: dict(loop_ms=9.0)}) == {}  # < 3 other widths: no verdict
    assert g2.expected_loop_ms({4: FIRST_WINDOW[4], 8: FIRST_WINDOW[8]}, 8) is None


def test_info_compare_is_first_token_agreement_not_a_gate():
    ref = [[1, 2, 3], [4, 5, 6], [7, 8, 9], [1, 1, 1]]
    prod = [[1, 2, 3], [9, 5, 6], [7, 8, 0], [1, 1, 1]]
    (i,) = g2.info_compare(ref, {"ref_tokens.json": prod}, 3)
    assert i["first_token_equal"] == 3 and not i["ok"] and i["first_mismatch"] == [None, 0, 2, None] and i["users"] == 4
    assert g2.info_compare(ref, {}, 3) == []


def test_v2_verdict_the_tokens_gate_and_the_stub_label():
    cells = {
        8: dict(loop_ms=44.9, tokens_zero_ok=True, tokens_mixed_ok=True),
        4: dict(loop_ms=27.0, tokens_zero_ok=True, tokens_mixed_ok=True),
    }
    info = [dict(label="ref_tokens.json", users=4, first_token_equal=2, ok=False, first_mismatch=[0, 0, 1, 4])]
    stub = g2.verdict_lines_v2(cells, 4, "serial", dict(total=4.5), info)
    assert stub[0].startswith("GDN path: serial") and "STUB-STOP" in stub[1] and "the W=4 reference" in stub[1]
    assert any(line.startswith("info (not a gate) vs ref_tokens.json: first token equal for 2/4") for line in stub)
    assert stub[-1].startswith("G1 STUB: tokens PASS")  # timing is not a gate with the stand-in
    assert g2.verdict_lines_v2({**cells, 8: dict(cells[8], tokens_mixed_ok=False)}, 4, "serial")[-1].startswith(
        "G1 STUB: tokens FAIL"
    )
    chunk = g2.verdict_lines_v2(cells, 4, "chunk")  # the bands are the gate with the chunked kernel
    assert chunk[-1].startswith("G1 NOT PASS") and "STUB" not in " ".join(chunk)
    fast = {
        8: dict(loop_ms=26.0, tokens_zero_ok=True, tokens_mixed_ok=True),
        6: dict(loop_ms=22.0, tokens_zero_ok=True, tokens_mixed_ok=True),
        5: dict(loop_ms=21.0, tokens_zero_ok=True, tokens_mixed_ok=True),
    }
    assert g2.verdict_lines_v2(fast, 4, "chunk")[-1] == "G1 PASS"
    assert g2.verdict_lines_v2({**fast, 5: dict(fast[5], tokens_zero_ok=False)}, 4, "chunk")[-1].startswith(
        "G1 NOT PASS"
    )


def test_v2_combine_entry_is_the_v1_one(tmp_path):
    f = tmp_path / "b.jsonl"
    f.write_text(
        json.dumps(dict(ev="slope", ablate=None, ms_per_extra_row=dict(total=0.9, commit=0.03, host=0.04))) + "\n"
    )
    assert g2.main(["--combine", str(f)]) == 0
