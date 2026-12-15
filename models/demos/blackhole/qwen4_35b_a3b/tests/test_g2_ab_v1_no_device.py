# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-H (D-740): ``g2_ab_run_v1.py`` (the stub / replay / probe loop around K-E's ``g2_run.DraftInLoop``) and its report on the host: the replay drafts reproduce an accept pattern exactly, the stub modes enqueue no draft
step, the probes (one line per decode round: host phases, scheduler totals) and the attribution table, on K-H's FAKE device (``test_mtp_wide_host.make_model``: the real ``MtpWideModel.generate_wide`` loop).  The loop tests
import ``g2_run.py`` of the K-E line (wt/qwen4_wide_g2b: not part of this branch until it is merged) and are skipped when it is not there; the helpers, the report and the window scripts need nothing else."""
import importlib.util
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from models.demos.blackhole.qwen4_35b_a3b.tests.test_mtp_wide_host import greedy, make_model, prompts_of

WIDE = Path(__file__).parent / "perf" / "wide"
G2B = Path("/home/ttuser/ssinghal/wt/qwen4_wide_g2b/models/demos/blackhole/qwen4_35b_a3b/tests/perf/wide")


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ab = _load("g2_ab_run_v1_t", WIDE / "g2_ab_run_v1.py")
g2dir = WIDE if (WIDE / "g2_run.py").exists() else G2B
have_g2 = (g2dir / "g2_run.py").exists()
needs_g2 = pytest.mark.skipif(not have_g2, reason="g2_run.py (K-E line) not available")


# ---- helpers --------------------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("a", [0, 1, 3, 6, 7])
def test_replay_drafts_are_correct_up_to_the_wanted_accept_count_and_wrong_after(a):
    k, ref = 7, [list(range(100, 140)), list(range(200, 240))]
    emitted = [[100, 101, 102], [200]]  # next reference ids: ref[u][len(emitted[u]):]
    d = ab.replay_drafts(ref, emitted, [a, 7], k)
    for u in range(2):
        n = len(emitted[u])
        want = ref[u][n : n + k]
        acc = [a, 7][u]
        assert d[u, :acc].tolist() == want[:acc]  # accepted: the true ids
        if acc < k:
            assert d[u, acc] != want[acc]  # the first wrong one is never the true id: accepted == acc exactly
    assert d.shape == (2, k)


def test_replay_past_the_reference_and_without_a_record_rejects_everything():
    ref = [[5, 6, 7, 8]]
    d = ab.replay_drafts(ref, [[5, 6, 7]], None, 3)  # no record: accept 0
    assert d[0, 0] != 8 and d[0].tolist()[1:] == [0, 0]
    d = ab.replay_drafts(ref, [[5, 6, 7, 8]], [3], 3)  # the stream is over: zeros (wrong at index 3 does not exist)
    assert d.tolist() == [[0, 0, 0]]


def test_replay_tables_prompt_index_and_sched_compact(tmp_path):
    ids = tmp_path / "ids.json"
    rounds = tmp_path / "rounds.jsonl"
    ids.write_text(json.dumps({"4": [1, 2, 3], "5": [4, 5]}))
    rows = [dict(q=1, round=1, acc=[2, 0]), dict(q=1, round=0, acc=[0, 1]), dict(q=2, round=0, acc=[7, 7])]
    rounds.write_text("\n".join(json.dumps(r) for r in rows))
    tab_ids, acc = ab.replay_tables(str(ids), str(rounds))
    assert tab_ids == {4: [1, 2, 3], 5: [4, 5]} and acc == {
        1: [[0, 1], [2, 0]],
        2: [[7, 7]],
    }  # ordered by round, not by file order
    assert ab.prompt_index([[1, 2], [3, 4]]) == {(1, 2): 0, (3, 4): 1}
    snap = {
        "1": ("python", 2_000_000, 500_000, 3, 4, "0-3"),
        "2": ("python", 1_000_000, 0, 1, 0, "1"),
        "3": ("RtProfilerConsu", 4_000_000, 100_000, 9, 2, "0-3"),
    }
    c = ab.sched_compact(snap)
    assert c["run_ms"] == 7.0 and c["delay_ms"] == 0.6 and c["nonvol"] == 6
    assert c["by_comm"] == {"python": [3.0, 0.5, 4], "RtProfilerConsu": [4.0, 0.1, 2]}


# ---- the report -----------------------------------------------------------------------------------------------------------------------------------------------
def rounds_for(base, n_batches=2, n=30, q0=0, slope=0.0, pos0=100, step=3):
    out = []
    for b in range(n_batches):
        for r in range(n):
            out.append(
                dict(
                    batch=b,
                    q=q0 + b,
                    round=r,
                    pos=[pos0 + step * r] * 4,
                    acc=[0] * 4,
                    adv=[1] * 4,
                    verify_ms=base + slope * r,
                    commit_ms=0.2,
                    draft_ms=0.1,
                    loop_ms=base + 1.0,
                )
            )
    return out


def probe_for(rounds, read_wait, feed=0.9, delay=0.5):
    out, cum = [], dict(run_ms=0.0, delay_ms=0.0, nonvol=0)
    for i, r in enumerate(rounds):
        line = dict(
            seq=i,
            ridx=r["round"],
            verify_ms=r["verify_ms"],
            ph=dict(ids=0.05, lane_pos=0.4, ple_rows=0.3, ple_taps=0.05, stages_launch=0.1, read_wait=read_wait),
        )
        cum["run_ms"] += 10.0
        cum["delay_ms"] += delay
        cum["nonvol"] += 3
        if r["round"] % ab.SCHED_EVERY == 0:
            line["sched"] = dict(
                run_ms=cum["run_ms"],
                delay_ms=cum["delay_ms"],
                nonvol=cum["nonvol"],
                by_comm={
                    "python": [cum["run_ms"] / 2, cum["delay_ms"], cum["nonvol"]],
                    "RtProfilerConsu": [cum["run_ms"] / 2, 0.0, 0],
                },
            )
        out.append(line)
    return out


def test_cell_stats_buckets_phases_and_sched():
    r = rounds_for(16.0, slope=0.05)
    c = ab.cell_stats(r, probe_for(r, 15.0))
    assert c["n"] == 2 * (30 - ab.SKIP) and 16.2 < c["verify_med"] < 17.0
    assert (
        list(c["by_round"]) == ["4-8", "8-16", "16-32"] and c["by_round"]["4-8"] < c["by_round"]["16-32"]
    )  # the growth within a batch shows
    assert c["by_depth"] == {"0-300": c["by_depth"]["0-300"]} and c["phases"]["read_wait"] == 15.0
    assert c["feed_ms"] == pytest.approx(0.9) and c["read_wait_ms"] == 15.0
    s = c["sched"]
    assert (
        s["run_ms_round"] == pytest.approx(10.0)
        and s["delay_ms_round"] == pytest.approx(0.5)
        and s["nonvol_round"] == pytest.approx(3.0)
    )
    assert set(s["top_run_ms_round"]) == {"python", "RtProfilerConsu"}


def test_attribution_splits_the_offset_into_the_measured_terms_and_names_the_largest():
    short, longr = rounds_for(16.1, q0=0), rounds_for(16.4, q0=0)
    real = rounds_for(19.4, q0=0)
    cells = {
        "stub_short": ab.cell_stats(short, []),
        "stub_long": ab.cell_stats(longr, []),
        "real_short": ab.cell_stats(real, []),
    }
    att = ab.attribute(cells, 16.058, 19.74)
    t = att["terms"]
    assert att["offset"] == pytest.approx(3.682)
    assert t["harness (G2 build + stub, G1 depth) - G1"] == pytest.approx(0.042)
    assert t["depth + real text + accept pattern: stub_long - stub_short"] == pytest.approx(0.3)
    assert t["drafter presence, short depth, same window: real_short - stub_short"] == pytest.approx(3.3)
    assert t["drafter presence, long depth, vs K-E main (other window): main - stub_long"] == pytest.approx(3.34)
    txt = ab.render(cells, att)
    assert "LARGEST TERM: drafter presence" in txt and "G1 v6 launch_read" in txt


def test_report_reads_the_cell_files_and_the_main_cell_of_the_same_quartets(tmp_path):
    for lab, base in (("stub_short", 16.1), ("stub_long", 16.5)):
        r = rounds_for(base, q0=1)
        (tmp_path / f"g2ab1_S_{lab}_rounds.jsonl").write_text("\n".join(json.dumps(x) for x in r))
        (tmp_path / f"g2ab1_S_{lab}_probe.jsonl").write_text("\n".join(json.dumps(x) for x in probe_for(r, 15.2)))
    main = tmp_path / "main_rounds.jsonl"
    main.write_text(
        "\n".join(json.dumps(x) for x in rounds_for(19.7, q0=1) + rounds_for(25.0, n_batches=1, q0=9))
    )  # quartet 9 is not in the stub_long cell
    g1 = tmp_path / "g1.jsonl"
    g1.write_text(json.dumps(dict(ev="width", width=8, launch_read=dict(median=16.0))) + "\n")
    cells, att = ab.report(str(tmp_path), "S", g1_path=str(g1), main_path=str(main))
    assert (
        set(cells) == {"stub_short", "stub_long"}
        and att["g1_launch_read"] == 16.0
        and att["main_same_quartets"] == pytest.approx(19.7)
    )
    assert att["terms"]["drafter presence, long depth, vs K-E main (other window): main - stub_long"] == pytest.approx(
        3.2
    )
    out = subprocess.run(
        [
            "python3",
            str(WIDE / "g2_ab_run_v1.py"),
            "report",
            "--dir",
            str(tmp_path),
            "--stamp",
            "S",
            "--g1",
            str(g1),
            "--main-rounds",
            str(main),
        ],
        capture_output=True,
        text=True,
    )
    assert out.returncode == 0 and "stub_long" in out.stdout and "LARGEST TERM" in out.stdout
    med = subprocess.run(
        ["python3", str(WIDE / "g2_ab_run_v1.py"), "median", str(tmp_path / "g2ab1_S_stub_short_rounds.jsonl")],
        capture_output=True,
        text=True,
    )
    assert med.stdout.strip() == "16.1"


def test_the_g1_reference_is_the_v6_launch_read_median():
    real = Path(ab.G1_REF)
    if real.exists():
        assert ab.g1_launch_read() == pytest.approx(16.058, abs=0.01)
    assert ab.g1_launch_read("/nonexistent") == ab.G1_LAUNCH_READ_MS


# ---- the loop on the fake device ------------------------------------------------------------------------------------------------------------------------------
class FakeDrafter:
    """The ``Drafter`` contract of ``DraftInLoop`` (a good chain of the toy LM is not needed: the replay / zero tests count the calls, the real-mode test just needs a valid shape)."""

    def __init__(self, B):
        self.B, self.steps, self.starts = B, 0, []

    def reset_lane(self, u):
        pass

    def start_lane(self, u, p0, record=None):
        self.starts.append((u, int(p0)))

    def step(self, taps, rnd, k):
        self.steps += 1
        d = np.zeros((self.B, k), np.int32)
        return SimpleNamespace(read=lambda: (d, np.full(self.B, k, np.int32)))


def loop_for(mode, tmp_path, tables=None, index=None, B=4, W=8, dr=None):
    G2 = _load("g2_run_t", g2dir / "g2_run.py")
    m = make_model(B, W)
    m.taps = SimpleNamespace(slots=["s0", "s1", "s2", "s3", "s4"])
    m.phase_s = {}
    probe = tmp_path / "probe.jsonl"
    cls = ab.probe_loop_class(
        G2, mode, tables, index, str(probe), sched=lambda: {"1": ("python", 1_000_000, 0, 1, 0, "0")}
    )
    dr = dr or (ab.StubDrafter() if mode != "none" else FakeDrafter(B))
    return m, dr, cls(m, dr, W - 1, B, ring="prefill").install(), probe


@needs_g2
def test_zero_stub_advances_one_enqueues_no_draft_and_writes_one_probe_line_per_decode_round(tmp_path):
    m, dr, loop, probe = loop_for("zero", tmp_path)
    prompts = prompts_of(4, 19, seed=1)
    res = m.generate_wide(prompts, 24, draft_hook=loop.hook, on_round=loop.on_round)
    assert res.tokens == [greedy(p, 24) for p in prompts]
    assert all(r["adv"] == [1] * 4 for r in res.rounds)  # the zero-draft loop: the G1 loop
    assert all(r["draft_ms"] == 0.0 and r["commit_ms"] >= 0 for r in loop.rec) and loop.prefill_rounds == -(-19 // 8)
    lines = [json.loads(x) for x in probe.read_text().splitlines()]
    assert len(lines) == len(res.rounds) == len(loop.rec)
    assert {"ids", "lane_pos", "ple_rows", "read_wait", "accept_masks"} <= set(lines[3]["ph"])
    assert [x["ridx"] for x in lines] == list(range(len(lines)))
    assert (
        "sched" in lines[0]
        and "sched" not in lines[1]
        and "sched" in lines[ab.SCHED_EVERY]
        and lines[0]["sched"]["by_comm"] == {"python": [1.0, 0.0, 0]}
    )
    loop.uninstall()


@needs_g2
def test_replay_reproduces_the_accept_pattern_and_the_ids_of_the_reference_run(tmp_path):
    B, P, n = 4, 19, 40
    prompts = prompts_of(B, P, seed=3)
    rng = np.random.default_rng(0)
    acc_tab = [[int(x) for x in rng.integers(0, 8, B)] for _ in range(60)]
    ids = {4 * 2 + u: greedy(prompts[u], n + 24) for u in range(B)}  # quartet 2 = prompts 8 .. 11
    index = {tuple(p): 4 * 2 + u for u, p in enumerate(prompts)}
    m, dr, loop, probe = loop_for("replay", tmp_path, tables=(ids, {2: acc_tab}), index=index)
    res = m.generate_wide(
        prompts, n, draft_hook=loop.hook, on_round=loop.on_round
    )  # the instance method is the replay wrapper
    assert res.tokens == [greedy(p, n) for p in prompts]
    assert loop.beyond == 0 and len(res.rounds) <= len(acc_tab)
    for r, want in zip(res.rounds[:-1], acc_tab):  # every round but the last (cut by new_tokens): accepted == the table
        assert r["acc"] == want and r["adv"] == [a + 1 for a in want]
    loop.uninstall()
    assert "generate_wide" not in vars(m)  # the class method is back


@needs_g2
def test_replay_refuses_a_quartet_the_reference_run_did_not_have(tmp_path, expect_error):
    prompts = prompts_of(4, 19, seed=4)
    index = {tuple(p): 100 + u for u, p in enumerate(prompts)}
    m, dr, loop, _ = loop_for("replay", tmp_path, tables=({}, {}), index=index)
    with expect_error(KeyError, match="not in the reference"):
        m.generate_wide(prompts, 8, draft_hook=loop.hook, on_round=loop.on_round)


@needs_g2
def test_mode_none_is_the_real_loop_plus_probes_the_drafter_is_stepped_every_round(tmp_path):
    pytest.importorskip(
        "models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.drafter"
    )  # K-E's RoundIn: the real mode of g2_run needs the draft package (the K-E line)
    m, dr, loop, probe = loop_for("none", tmp_path)
    prompts = prompts_of(4, 19, seed=5)
    res = m.generate_wide(prompts, 16, draft_hook=loop.hook, on_round=loop.on_round)
    assert dr.steps == loop.prefill_rounds + len(res.rounds)  # one step per round (prefill included), as g2_run
    assert all(r["draft_ms"] >= 0 for r in loop.rec) and len(probe.read_text().splitlines()) == len(res.rounds)
    loop.uninstall()


@needs_g2
def test_the_g2_hooks_the_runner_patches_exist():
    out = subprocess.run(
        ["python3", str(WIDE / "g2_ab_run_v1.py"), "selfcheck", str(g2dir)], capture_output=True, text=True
    )
    assert out.stdout.strip() == "ok", out.stdout + out.stderr


# ---- the window + queue scripts --------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", ["g2_ab_v1.sh", "queue_g2ab_v1.sh"])
def test_scripts_are_executable_and_parse(name):
    p = WIDE / name
    assert p.stat().st_mode & 0o111
    assert subprocess.run(["bash", "-n", str(p)], capture_output=True).returncode == 0


def test_window_cells_claim_gates_and_the_plan_env():
    s = (WIDE / "g2_ab_v1.sh").read_text()
    for cell in ("stub_short", "stub_g1cfg", "real_short", "stub_long"):
        assert f"{cell})" in s
    for needle in (
        "TASK=kh-g2ab1",
        "QWEN4_WIDE_PLE_BATCH=1",
        "QWEN4_WIDE_COMMIT_BATCH=1",
        "QWEN4_DFL_TAPS=1",
        "QWEN4_WIDE_FEED=dev",
        "QWEN4_V2_READ0=$READ0",
        "--stub replay",
        "--stub zero",
        "--stub none",
        "--probe-out",
        "exit 3",
        "selfcheck",
        "report --dir",
    ):
        assert needle in s
    assert "OMP_NUM_THREADS=4" in s and "--context 8192" in s  # the G1-config cell
    assert "RUNNER=$HERE/g2_ab_run_v1.py" in s  # the runner is this branch's, g2_run.py is the K-E line's (TREE)
    q = (WIDE / "queue_g2ab_v1.sh").read_text()
    assert "[ $rc = 3 ] || exit $rc" in q and "MAXWAIT" in q and "g2_ab_v1.sh" in q
