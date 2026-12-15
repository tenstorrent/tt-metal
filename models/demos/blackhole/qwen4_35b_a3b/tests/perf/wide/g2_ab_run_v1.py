# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-H (D-740) G2 verify-offset A/B: ``g2_run.py`` (K-E, read only: imported, never edited) with the drafter REPLACED by a stub, plus per-round host phases and scheduler probes.

WHY.  D-739 (first in-loop silicon cell, dfl_kh/g2/g2v3_1215_1837Z_main_rounds.jsonl): the verify interval of the G2 loop is 19.70 ms, the same code path G1 v6 times as ``launch_read`` is 16.06 ms (W = 8, chunk kernel,
PLE_BATCH = 1, COMMIT_BATCH = 1, dev feed, READ0 = 8, DFL_TAPS = 1 in BOTH).  ``verify_ms`` = ``WideRound.wall_s`` = launch_wide entry (after the draft hook returned) .. the verdict read finished: ids pack + upload, lane positions,
PLE rows, tap masks, the stage trace launches, the device-0 verdict read.  It contains no drafter code and no commit; the drafter's work is finished before it starts (``pending.read()`` blocks).  The +3.6 ms is flat in position
(0.25 ms / 1000 tokens), the same in the REF cell (both batches off), independent of the accept pattern (G1's commit-table pins n0 / n1 / nW agree within 0.2 ms), the whole distribution is shifted (p1 18.1 vs G1's minimum
15.8) and wider (IQR 1.21 vs 0.21), and it grows ~1 ms over the first ~20 decode rounds of every batch.  What differs between the two runs: the drafter's presence (device state / clocks, its eager dispatch on the host threads, its
allocations), the real long prompts (depth, text), and the harness (OMP_NUM_THREADS = 1, trace region, context 2304 vs 8192).  This runner separates them.

MODES (``--stub``; every g2_run option goes through unchanged, ``--drafter mesh`` is implied):
    none     the real mesh drafter, exactly g2_run (+ the probes below): the same-window control.
    zero     NO drafter at all: ``build_mesh`` is replaced by a stub, ``commit_wide`` does not enqueue a draft step, the hook returns zero drafts (every round advances 1: the G1 zero-draft loop, through g2_run's harness).
    replay   NO drafter, but the drafts reproduce an earlier G2 run's accept pattern exactly: the committed ids of ``--ids-ref`` (g2_run ``--tokens-out`` of that run) are the references, round r of quartet q gets
             ``acc[q][r][u]`` correct drafts then one wrong one (``--acc-ref`` = that run's ``--rounds-out``).  Same prompts, same positions, same advances as the real run, no draft work between the rounds.
PROBES (``--probe-out F``, one json line per decode round, in the order of ``--rounds-out``): ``ph`` = the model's host phases of the round in ms (ids, lane_pos, ple_rows, ple_taps, stages_launch, read_wait = the verdict wait =
device time seen from the host, accept_masks, commit_launch), every 8th round ``sched`` = this process's scheduler totals by thread name (on-cpu ms, run-queue delay ms, involuntary switches; cumulative).

``report`` (``g2_ab_run_v1.py report --dir D --stamp S``): per cell the verify median / IQR / percentiles, by round index in the batch, by depth, the host phases, the run-queue delay per round, and the ATTRIBUTION of the offset
(real long run - G1) into: harness (stub_short - G1), depth + real text + accept pattern (stub_long - stub_short), the drafter's presence at the same depth in the same window (real_short - stub_short) and across windows (K-E main
of the same quartets - stub_long).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROG = "/home/ttuser/ssinghal/qwen4_program"
G1_REF = f"{PROG}/dfl_kh/g1/feed_chunk_dev_c1_v6.jsonl"  # G1 v6 (D-736): dev feed, COMMIT_BATCH = 1, W = 8, prompt 64, 96 new tokens
G1_LAUNCH_READ_MS = 16.058  # its W = 8 ``launch_read`` median (used when G1_REF is not readable)
MAIN_ROUNDS = f"{PROG}/dfl_kh/g2/g2v3_1215_1837Z_main_rounds.jsonl"  # D-739
MAIN_IDS = f"{PROG}/dfl_kh/g2/g2v3_1215_1837Z_ids.json"
SKIP = 4  # first decode rounds of a batch: left out (g2_run.SKIP)
SCHED_EVERY = 8  # a scheduler snapshot every N-th decode round (it costs ~1 ms of host time, between the rounds)
PH_FEED = ("ids", "lane_pos", "ple_rows", "ple_taps", "stages_launch")
LABELS = ("stub_short", "stub_g1cfg", "real_short", "stub_long")
ROUND_BUCKETS = ((4, 8), (8, 16), (16, 32), (32, 10**6))
DEPTH_BUCKETS = ((0, 300), (300, 1000), (1000, 2000), (2000, 10**6))


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def default_g2_dir() -> Path:
    """g2_run.py lives next to this file once the K-E line is merged into this one; before that it is in wt/qwen4_wide_g2b."""
    if (HERE / "g2_run.py").exists():
        return HERE
    return Path("/home/ttuser/ssinghal/wt/qwen4_wide_g2b/models/demos/blackhole/qwen4_35b_a3b/tests/perf/wide")


# ---- pure helpers (host tested) ------------------------------------------------------------------------------------------------------------------------------
def replay_tables(ids_path: str, rounds_path: str) -> tuple:
    """(ids {prompt index: committed ids}, acc {quartet: [[accepted drafts per user] per decode round index]}) of an earlier g2_run: ``--tokens-out`` file and ``--rounds-out`` file."""
    ids = {int(k): [int(t) for t in v] for k, v in json.load(open(ids_path)).items()}
    acc: dict = {}
    for line in open(rounds_path):
        r = json.loads(line)
        rows = acc.setdefault(int(r["q"]), {})
        rows[int(r["round"])] = [int(x) for x in r["acc"]]
    return ids, {q: [rows[i] for i in sorted(rows)] for q, rows in acc.items()}


def prompt_index(prompts: list) -> dict:
    """tuple(prompt ids) -> index into the prompt list (quartet q = prompts 4q .. 4q + 3)."""
    return {tuple(int(t) for t in p): i for i, p in enumerate(prompts)}


def replay_drafts(ref: list, emitted: list, acc_round: list | None, k: int) -> np.ndarray:
    """[B, k] drafts of one round: the next k reference ids after each user's last emitted id, the ``acc_round[u]``-th one made wrong (so exactly ``acc_round[u]`` are accepted); ``acc_round`` None = reject all (accepted 0).
    Past the end of a reference the draft is 0 (never the true id unless the stream is over)."""
    B = len(ref)
    out = np.zeros((B, k), dtype=np.int64)
    for u in range(B):
        n = len(emitted[u])
        for j in range(k):
            out[u, j] = ref[u][n + j] if n + j < len(ref[u]) else 0
        a = 0 if acc_round is None else int(acc_round[u])
        if a < k:
            out[u, a] = int(out[u, a]) ^ 1  # never equal to the reference id
    return out


def last_phases(model) -> dict:
    """The model's host phases of the round that just ended (``model.phase_s[name][-1]``, ms)."""
    ps = getattr(model, "phase_s", None) or {}
    return {k: round(v[-1] * 1e3, 3) for k, v in ps.items() if v}


def sched_compact(snapshot: dict) -> dict:
    """``g1_run_v4.sched_snapshot()`` -> cumulative totals (this process's threads alive now): on-cpu ms, run-queue delay ms, involuntary switches, and the same by thread name."""
    by: dict = {}
    for _comm, run, delay, _slices, nonvol, _cpus in snapshot.values():
        g = by.setdefault(_comm, [0.0, 0.0, 0])
        g[0] += run / 1e6
        g[1] += delay / 1e6
        g[2] += nonvol
    return dict(
        run_ms=round(sum(g[0] for g in by.values()), 1),
        delay_ms=round(sum(g[1] for g in by.values()), 1),
        nonvol=sum(g[2] for g in by.values()),
        by_comm={c: [round(g[0], 1), round(g[1], 1), g[2]] for c, g in by.items()},
    )


class StubDrafter:
    """What ``g2_run`` touches of a drafter in the loop when nothing proposes: the lane hooks (no-ops) and the attributes the run reads with ``getattr`` defaults."""

    trace_error = None
    warm = 0

    def reset_lane(self, u):
        pass

    def start_lane(self, u, p0, record=None):
        pass


def probe_loop_class(G2, mode: str, tables=None, index=None, probe_path: str | None = None, sched=None):
    """``DraftInLoop`` of the g2_run module ``G2`` with the stub modes and the probes (a class factory: the base class lives in the K-E module)."""
    base = G2.DraftInLoop

    class ProbeLoop(base):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.mode, self.tables, self.index = mode, tables, index
            self.seq, self.ref, self.acc, self.beyond = 0, None, None, 0
            self._pf = open(probe_path, "a", buffering=1) if probe_path else None

        # -- generation hook (replay: which quartet is running) --
        def install(self):
            super().install()
            if self.mode == "replay":
                self._gw = self.m.generate_wide
                self.m.generate_wide = self._begin
            return self

        def uninstall(self):
            if self.mode == "replay" and "generate_wide" in vars(self.m):
                del self.m.generate_wide
            super().uninstall()
            if self._pf:
                self._pf.close()
                self._pf = None

        def _begin(self, prompts, n, **kw):
            gis = [self.index[tuple(int(t) for t in p)] for p in prompts]
            q = gis[0] // self.B
            ids, acc = self.tables
            if q not in acc or any(g not in ids for g in gis):
                raise KeyError(f"replay: quartet {q} (prompts {gis}) is not in the reference run's ids / rounds")
            self.ref, self.acc = [ids[g] for g in gis], acc[q]
            return self._gw(prompts, n, **kw)

        # -- the stub loop --
        def _commit(self, pos, adv, live=None):
            if self.mode == "none":
                return super()._commit(pos, adv, live)
            t0 = self.clock()
            r = self._orig["commit_wide"](pos, adv) if live is None else self._orig["commit_wide"](pos, adv, live)
            self.commit_s = self.clock() - t0
            self.pos_next = np.asarray(pos, np.int64) + np.asarray(adv, np.int64)
            self.rounds_total += 1
            self.step_s = 0.0
            if self.hook_calls == 0:
                self.prefill_rounds += 1
            return r

        def hook(self, rnd, emitted, d):
            if self.mode == "none":
                return super().hook(rnd, emitted, d)
            self.hook_calls += 1
            self.read_s = 0.0
            if self.mode == "zero":
                return np.zeros((self.B, self.k), np.int64)
            acc_round = self.acc[rnd] if rnd < len(self.acc) else None
            self.beyond += acc_round is None
            return replay_drafts(self.ref, emitted, acc_round, self.k)

        # -- the probes --
        def on_round(self, r, ro):
            super().on_round(r, ro)
            ridx = len(self.rec) - 1
            line = dict(seq=self.seq, ridx=ridx, verify_ms=round(float(ro.wall_s) * 1e3, 3), ph=last_phases(self.m))
            if sched is not None and ridx % SCHED_EVERY == 0:
                line["sched"] = sched_compact(sched())
            self.seq += 1
            if self._pf:
                self._pf.write(json.dumps(line) + "\n")

    return ProbeLoop


# ---- report ----------------------------------------------------------------------------------------------------------------------------------------------------
def _med(x):
    return None if not len(x) else round(float(np.median(x)), 3)


def read_jsonl(path) -> list:
    p = Path(path)
    return [json.loads(line) for line in open(p)] if p.exists() else []


def cell_stats(rounds: list, probe: list, skip: int = SKIP) -> dict:
    """One cell: ``rounds`` = the ``--rounds-out`` lines, ``probe`` = the ``--probe-out`` lines (same order)."""
    st = [i for i, r in enumerate(rounds) if r["round"] >= skip]
    if not st:
        return dict(n=0)
    v = np.array([rounds[i]["verify_ms"] for i in st])
    ri = np.array([rounds[i]["round"] for i in st])
    depth = np.array([max(rounds[i]["pos"]) for i in st])
    out = dict(
        n=len(st),
        verify_med=_med(v),
        verify_iqr=round(float(np.percentile(v, 75) - np.percentile(v, 25)), 3),
        verify_p1=round(float(np.percentile(v, 1)), 3),
        verify_p10=round(float(np.percentile(v, 10)), 3),
        verify_p90=round(float(np.percentile(v, 90)), 3),
        verify_min=round(float(v.min()), 3),
        al=round(float(np.mean([np.mean(rounds[i]["adv"]) for i in st])), 3),
        by_round={f"{lo}-{hi if hi < 10**6 else ''}": _med(v[(ri >= lo) & (ri < hi)]) for lo, hi in ROUND_BUCKETS if ((ri >= lo) & (ri < hi)).sum() >= 3},
        by_depth={f"{lo}-{hi if hi < 10**6 else ''}": _med(v[(depth >= lo) & (depth < hi)]) for lo, hi in DEPTH_BUCKETS if ((depth >= lo) & (depth < hi)).sum() >= 3},
        commit_med=_med([rounds[i]["commit_ms"] for i in st]),
        draft_med=_med([rounds[i]["draft_ms"] for i in st]),
    )  # fmt: skip
    if len(probe) == len(rounds):
        ph = [probe[i]["ph"] for i in st]
        names = sorted({k for p in ph for k in p})
        out["phases"] = {k: _med([p[k] for p in ph if k in p]) for k in names}
        feed = [sum(p.get(k, 0.0) for k in PH_FEED) for p in ph]
        out["feed_ms"], out["read_wait_ms"] = _med(feed), _med([p.get("read_wait", float("nan")) for p in ph])
        out["sched"] = sched_rates(rounds, probe, skip)
    return out


def sched_rates(rounds: list, probe: list, skip: int = SKIP) -> dict:
    """Run-queue delay / on-cpu time per decode round, from the cumulative snapshots of consecutive sampled rounds of the same batch (ridx >= SCHED_EVERY), total and by thread name."""
    snaps = [(i, p) for i, p in enumerate(probe) if "sched" in p and p["ridx"] >= SCHED_EVERY]
    rn = dl = nv = n = 0.0
    by: dict = {}
    for (i0, p0), (i1, p1) in zip(snaps, snaps[1:]):
        if p1["ridx"] <= p0["ridx"] or rounds[i1]["batch"] != rounds[i0]["batch"]:
            continue
        dr = p1["ridx"] - p0["ridx"]
        a, b = p0["sched"], p1["sched"]
        rn, dl, nv, n = (
            rn + b["run_ms"] - a["run_ms"],
            dl + b["delay_ms"] - a["delay_ms"],
            nv + b["nonvol"] - a["nonvol"],
            n + dr,
        )
        for c, g in b["by_comm"].items():
            g0 = a["by_comm"].get(c, [0.0, 0.0, 0])
            t = by.setdefault(c, [0.0, 0.0])
            t[0] += g[0] - g0[0]
            t[1] += g[1] - g0[1]
    if not n:
        return {}
    top = sorted(by.items(), key=lambda kv: -kv[1][0])[:4]
    return dict(
        rounds=int(n),
        run_ms_round=round(rn / n, 2),
        delay_ms_round=round(dl / n, 2),
        nonvol_round=round(nv / n, 1),
        top_run_ms_round={c: round(g[0] / n, 2) for c, g in top},
    )


def g1_launch_read(path: str = G1_REF) -> float:
    for r in read_jsonl(path):
        if r.get("ev") == "width" and r.get("width") == 8:
            return float(r["launch_read"]["median"])
    return G1_LAUNCH_READ_MS


def main_verify_for(quartets: set, rounds_path: str = MAIN_ROUNDS, skip: int = SKIP) -> float | None:
    """K-E's main cell (D-739): the verify median of the same quartets."""
    v = [r["verify_ms"] for r in read_jsonl(rounds_path) if r.get("q") in quartets and r["round"] >= skip]
    return _med(v)


def attribute(cells: dict, g1: float, main_same_q: float | None) -> dict:
    """The offset of the real long run (``main_same_q``) over G1 split into the terms the cells measure; ``cells`` = {label: cell_stats}."""
    med = {k: c.get("verify_med") for k, c in cells.items() if c.get("n")}
    terms = {}
    if "stub_short" in med:
        terms["harness (G2 build + stub, G1 depth) - G1"] = med["stub_short"] - g1
    if "stub_g1cfg" in med and "stub_short" in med:
        terms["  of which the G1 config (OMP / context / trace region): stub_short - stub_g1cfg"] = (
            med["stub_short"] - med["stub_g1cfg"]
        )
    if "stub_long" in med and "stub_short" in med:
        terms["depth + real text + accept pattern: stub_long - stub_short"] = med["stub_long"] - med["stub_short"]
    if "real_short" in med and "stub_short" in med:
        terms["drafter presence, short depth, same window: real_short - stub_short"] = (
            med["real_short"] - med["stub_short"]
        )
    if main_same_q is not None and "stub_long" in med:
        terms["drafter presence, long depth, vs K-E main (other window): main - stub_long"] = (
            main_same_q - med["stub_long"]
        )
    total = None if main_same_q is None else main_same_q - g1
    return dict(
        g1_launch_read=g1,
        main_same_quartets=main_same_q,
        offset=total,
        terms={k: round(v, 3) for k, v in terms.items()},
    )


def render(cells: dict, att: dict) -> str:
    L = ["G2 verify-offset A/B (verify_ms = WideRound.wall_s, medians after the first %d rounds of each batch)" % SKIP]
    for lab, c in cells.items():
        if not c.get("n"):
            L.append(f"  {lab:<11} no rounds")
            continue
        L.append(
            f"  {lab:<11} n={c['n']:<4d} verify {c['verify_med']:.3f} (IQR {c['verify_iqr']:.2f}, p1 {c['verify_p1']:.2f}, p90 {c['verify_p90']:.2f}, min {c['verify_min']:.2f})  AL {c['al']}  "
            f"feed {c.get('feed_ms')} + read_wait {c.get('read_wait_ms')}  commit {c['commit_med']} draft {c['draft_med']}"
        )
        L.append(f"      by round idx {c['by_round']}   by depth {c['by_depth']}")
        if c.get("phases"):
            L.append(f"      phases {c['phases']}")
        if c.get("sched"):
            L.append(f"      sched/round {c['sched']}")
    L.append(
        f"  G1 v6 launch_read (W=8, dev, c1) {att['g1_launch_read']:.3f}; K-E main, same quartets: {att['main_same_quartets']}; offset {None if att['offset'] is None else round(att['offset'], 3)}"
    )
    for k, v in sorted(att["terms"].items(), key=lambda kv: -abs(kv[1])):
        L.append(f"    {v:+8.3f} ms  {k}")
    big = [(k, v) for k, v in att["terms"].items() if not k.startswith("  ")]
    if big:
        k, v = max(big, key=lambda kv: abs(kv[1]))
        L.append(f"  LARGEST TERM: {k} ({v:+.2f} ms)")
    return "\n".join(L)


def report(d: str, stamp: str, labels=LABELS, g1_path: str = G1_REF, main_path: str = MAIN_ROUNDS) -> tuple:
    cells, quartets = {}, set()
    for lab in labels:
        rounds = read_jsonl(f"{d}/g2ab1_{stamp}_{lab}_rounds.jsonl")
        if not rounds:
            continue
        cells[lab] = cell_stats(rounds, read_jsonl(f"{d}/g2ab1_{stamp}_{lab}_probe.jsonl"))
        if lab == "stub_long":
            quartets = {r["q"] for r in rounds}
    att = attribute(cells, g1_launch_read(g1_path), main_verify_for(quartets, main_path) if quartets else None)
    return cells, att


# ---- the device run --------------------------------------------------------------------------------------------------------------------------------------------
def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], allow_abbrev=False)
    ap.add_argument("--stub", choices=("none", "zero", "replay"), default="none")
    ap.add_argument(
        "--g2-dir", default=None, help="directory of g2_run.py (default: next to this file, else wt/qwen4_wide_g2b)"
    )
    ap.add_argument("--ids-ref", default=MAIN_IDS, help="replay: g2_run --tokens-out of the run to replay")
    ap.add_argument("--acc-ref", default=MAIN_ROUNDS, help="replay: g2_run --rounds-out of the run to replay")
    ap.add_argument("--probe-out", default=None)
    return ap.parse_known_args(argv)


def run(mine, rest) -> int:
    g2dir = Path(mine.g2_dir) if mine.g2_dir else default_g2_dir()
    G2 = _load("g2_run_ab", g2dir / "g2_run.py")
    for name in ("DraftInLoop", "build_mesh", "draft_warm", "run", "parse", "run_batches"):
        if not hasattr(G2, name):
            raise SystemExit(
                f"{g2dir}/g2_run.py has no {name}: not the K-E line this probe was written against (D-738)"
            )
    if "--drafter" not in rest:
        rest = [*rest, "--drafter", "mesh"]
    a = G2.parse(rest)
    if a.drafter != "mesh":
        raise SystemExit("g2_ab_run_v1: --drafter mesh only (the lockstep drafter is not part of this A/B)")
    g1dir = g2dir if (g2dir / "g1_run_v4.py").exists() else HERE
    sched = _load("g1_run_v4_ab", g1dir / "g1_run_v4.py").sched_snapshot
    tables = index = None
    if mine.stub == "replay":
        tables = replay_tables(mine.ids_ref, mine.acc_ref)
        index = prompt_index(json.load(open(a.prompts_file)))
        if a.prompt_len:
            raise SystemExit("--stub replay replays AgentX quartets verbatim: no --prompt-len")
    if mine.stub != "none":
        G2.build_mesh = lambda model, mesh, args, K, say: (StubDrafter(), mesh, None)
        print(f"g2_ab_run_v1: STUB '{mine.stub}': no drafter is built, no draft step is enqueued", flush=True)
    G2.DraftInLoop = probe_loop_class(G2, mine.stub, tables, index, mine.probe_out, sched)
    if mine.probe_out:
        Path(mine.probe_out).unlink(missing_ok=True)
    return G2.run(a)


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "report":
        ap = argparse.ArgumentParser()
        ap.add_argument("--dir", required=True)
        ap.add_argument("--stamp", required=True)
        ap.add_argument("--g1", default=G1_REF)
        ap.add_argument("--main-rounds", default=MAIN_ROUNDS)
        ap.add_argument("--json", default=None)
        a = ap.parse_args(argv[1:])
        cells, att = report(a.dir, a.stamp, g1_path=a.g1, main_path=a.main_rounds)
        print(render(cells, att))
        if a.json:
            json.dump(dict(cells=cells, attribution=att), open(a.json, "w"), indent=1)
        return 0 if cells else 2
    if argv and argv[0] == "median":  # median <rounds jsonl>: the verify median of a cell, for the window's go / no-go
        v = [r["verify_ms"] for r in read_jsonl(argv[1]) if r["round"] >= SKIP]
        print(_med(v) if v else "nan")
        return 0 if v else 2
    if argv and argv[0] == "selfcheck":  # selfcheck <g2 dir>: the hooks of g2_run this runner patches exist
        G2 = _load("g2_run_ab", Path(argv[1]) / "g2_run.py")
        miss = [
            n for n in ("DraftInLoop", "build_mesh", "draft_warm", "run", "parse", "run_batches") if not hasattr(G2, n)
        ]
        print("missing: " + ",".join(miss) if miss else "ok")
        return 1 if miss else 0
    mine, rest = parse(argv)
    return run(mine, rest)


if __name__ == "__main__":
    sys.exit(main())
