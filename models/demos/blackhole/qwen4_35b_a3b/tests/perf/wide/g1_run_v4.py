# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-H (D-727) G1 v4: ``g1_run_v2.py`` / ``g1_run_v3.py`` (frozen) with the gates a REAL chunked kernel can meet, and the diagnostics the v3 chunk window asked for.

Why: with ``QWEN4_WIDE_GDN=chunk`` (K-A's real kernel) the ids of different widths are NOT bit-equal by design (tf32 WY numerics differ per chunk width; random-id prompts have near-flat logits, so a 1e-3 flips the argmax):
v3's in-process cross-width gate stopped the window at the first cell (rc 4, 14:58Z), so host / dev never ran.  v4:
  * GDN=chunk: the cross-width ids (every width's zero-draft and oracle-corrupted run vs the narrowest width's zero-draft ids) are INFORMATIONAL (``xwidth``: agreement fraction + first mismatch per user); the STRICT gates are what must
    be deterministic: (a) the same width, same kernel, same drafts REPEAT emits the same ids (``repeat_ok``, a second zero-draft run per width; the narrowest width's own run vs the reference pass is the same check), (b) the
    CROSS-FEED ids: feed host / dev == feed off at EVERY width, zero-draft and oracle-corrupted (``--tokens-out`` of the off cell, ``--tokens-ref`` of the others).
  * GDN=serial (the stand-in): the v2 gate, unchanged (every width == the narrowest width's ids, zero and mixed) + the cross-feed gate.
  * ``--prompts-file`` with real text (the window defaults to the first quartet of ``g0/ti_prompts_v1.json``): the logits are not flat.
Diagnostics (every width cell): ``load`` (load1 sampled every 5 s, ``contaminated`` > ``--load-max``), ``grid`` (is the round wall quantized to 1 ms? ``frac`` of the walls within 0.1 ms of the median + k ms, chance 0.2; ``R`` the
phase concentration of the stamps mod 1 ms, chance ~ 1 / sqrt(n)), ``sched`` (this process's threads: time spent runnable but not running = run-queue delay, involuntary context switches, the worst threads: a spinning
``event_synchronize`` / completion-queue reader on a core another of our threads needs loses it until the next 1 kHz tick), ``replay_pin`` (the replay-only time with the commit table pinned to n = 1 pending record per lane
(the state of the timed zero-draft loop) and to n = w (full accept); the real kernel replays min(word, 8) records per lane, so the v2 / v3 ``replay_*`` (the table as the mixed run left it) depended on the last advance).
In chunk mode ``replay_*`` and ``host_ms`` are the n = 1 numbers (``replay_*_left`` = as left).

    python g1_run_v4.py <v2 args> [--tokens-out F | --tokens-ref F] [--repeat 0|1] [--load-max 4.5] [--no-pin] --out cells.jsonl
    python g1_run_v4.py --feed-compare off=<jsonl> host=<jsonl> dev=<jsonl>      host only: the per-phase table + gates (exit 0 | 1 a feed slower | 4 a strict gate failed | 5 timing contaminated)

Exit: 0 | 4 a strict gate failed | (the window adds 3 preflight / no claim, 5 contaminated, 124 timeout).  Pure helpers first (host tested: tests/test_g1_run_v4_no_device.py); the device part is ``run`` (cells in ``run_cells``).
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
LOAD_MAX, LOAD_EVERY_S = 4.5, 5.0


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


v2 = _load("g1_run_v2_frozen4", "g1_run_v2.py")
v3 = _load("g1_run_v3_frozen4", "g1_run_v3.py")
g1 = v2.g1
np = g1.np


# ---- pure helpers -------------------------------------------------------------------------------------------------------------------------------------------
def agreement(got: list, ref: list, n: int) -> dict:
    """INFORMATIONAL: position-wise agreement of the first ``n`` ids per user: ``frac`` over all users, ``first`` = first mismatch index per user (None = equal)."""
    eq = tot = 0
    first = []
    for g, r in zip(got, ref):
        m = min(len(g), len(r), n)
        bad = next((i for i in range(m) if g[i] != r[i]), None)
        first.append(m if bad is None and m < n else bad)
        eq += sum(1 for i in range(m) if g[i] == r[i])
        tot += n
    return dict(frac=round(eq / tot, 4) if tot else None, first=first)


def grid_stats(stamps_s: list, period_s: float = 1e-3, tol_ms: float = 0.1) -> dict | None:
    """Is the round wall quantized to ``period_s``?  ``frac``: share of the consecutive-stamp walls within ``tol_ms`` of (median + k period) (uniform walls: ``2 tol / period``); ``R``: concentration of the stamps mod
    ``period`` on one phase (0 .. 1; uniform: ~ 1 / sqrt(n)); ``phase_ms`` its modal phase.  None with fewer than 8 walls.
    """
    walls = [b - a for a, b in zip(stamps_s, stamps_s[1:])]
    if len(walls) < 8:
        return None
    med = statistics.median(walls)
    frac = sum(1 for x in walls if abs((x - med) / period_s - round((x - med) / period_s)) <= tol_ms * 1e-3 / period_s)
    ang = [2 * math.pi * (math.fmod(t, period_s) / period_s) for t in stamps_s]
    c, s = sum(map(math.cos, ang)), sum(map(math.sin, ang))
    return dict(
        frac=round(frac / len(walls), 3),
        R=round(math.hypot(c, s) / len(ang), 3),
        phase_ms=round((math.atan2(s, c) % (2 * math.pi)) / (2 * math.pi) * period_s * 1e3, 3),
        n=len(walls),
    )


def sched_snapshot(root: str = "/proc/self/task") -> dict:
    """tid -> (comm, run_ns, run_delay_ns, timeslices, involuntary switches, allowed cpus) of every thread of this process (``schedstat``: on-cpu time, time runnable on a run queue, slices).  The tt-metal threads are all
    called ``python``; their allowed-cpu list tells the pool workers (pinned to ONE cpu) from the floating ones (main, completion reader, torch / OMP).
    """
    out = {}
    for tid in os.listdir(root):
        try:
            run, delay, slices = (int(x) for x in Path(f"{root}/{tid}/schedstat").read_text().split()[:3])
            comm = Path(f"{root}/{tid}/comm").read_text().strip()
            st = {
                ln.split(":")[0]: ln.split(":", 1)[1].split()
                for ln in Path(f"{root}/{tid}/status").read_text().splitlines()
                if ":" in ln
            }
            nonvol = int(st.get("nonvoluntary_ctxt_switches", ["0"])[0])
            cpus = (st.get("Cpus_allowed_list") or ["?"])[0]
        except (OSError, ValueError):  # a thread that exited between the listing and the read
            continue
        out[tid] = (comm, run, delay, slices, nonvol, cpus)
    return out


def sched_delta(a: dict, b: dict, top: int = 5) -> dict:
    """Threads of ``b`` against ``a``: totals, per allowed-cpu list (``by_cpus``: one cpu = a pinned pool worker) and the ``top`` threads by run-queue delay (ms)."""
    rows = []
    for tid, (comm, run, delay, slices, nonvol, cpus) in b.items():
        _, run0, delay0, slices0, nonvol0, _ = a.get(tid, (comm, 0, 0, 0, 0, cpus))
        rows.append(dict(comm=comm, tid=tid, cpus=cpus, run_ms=(run - run0) / 1e6, delay_ms=(delay - delay0) / 1e6, slices=slices - slices0, nonvol=nonvol - nonvol0))  # fmt: skip
    rows.sort(key=lambda r: -r["delay_ms"])
    by = {}
    for r in rows:
        g = by.setdefault(r["cpus"], dict(n=0, run_ms=0.0, delay_ms=0.0, nonvol=0))
        g["n"] += 1
        g["run_ms"] += r["run_ms"]
        g["delay_ms"] += r["delay_ms"]
        g["nonvol"] += r["nonvol"]
    return dict(
        threads=len(rows),
        run_ms=round(sum(r["run_ms"] for r in rows), 1),
        delay_ms=round(sum(r["delay_ms"] for r in rows), 1),
        nonvol=sum(r["nonvol"] for r in rows),
        by_cpus={k: {m: (round(v, 1) if isinstance(v, float) else v) for m, v in g.items()} for k, g in by.items()},
        top=[{k: (round(v, 1) if isinstance(v, float) else v) for k, v in r.items()} for r in rows[:top]],
    )


class LoadProbe:
    """load1 sampled at most every ``every`` s (``tick`` from the round callback: no thread); ``contaminated`` when any sample > ``limit`` (the rule: load1 > 4 contaminates a timing cell; 4.5 = with our own process)."""

    def __init__(
        self, limit: float = LOAD_MAX, every: float = LOAD_EVERY_S, path: str = "/proc/loadavg", clock=time.perf_counter
    ):
        self.limit, self.every, self.path, self.clock, self.samples, self.t = limit, every, path, clock, [], None  # fmt: skip

    def tick(self, force: bool = False):
        now = self.clock()
        if force or self.t is None or now - self.t >= self.every:
            self.t = now
            try:
                self.samples.append(float(Path(self.path).read_text().split()[0]))
            except (OSError, ValueError, IndexError):
                pass

    def summary(self) -> dict:
        mx = max(self.samples, default=None)
        return dict(n=len(self.samples), max=mx, last=self.samples[-1] if self.samples else None, contaminated=mx is not None and mx > self.limit)  # fmt: skip


def prompts_sha(prompts: list) -> str:
    return hashlib.sha1(json.dumps([list(map(int, p)) for p in prompts]).encode()).hexdigest()[:12]


def tokens_doc(prompts, ref_w: int, gdn: str, n: int, ref: list, zero: dict, mixed: dict) -> dict:
    """The ids of this run for the cross-feed gate: the reference pass and, per width, the zero-draft and the oracle-corrupted run."""
    ids = lambda t: [list(map(int, x)) for x in t]  # noqa: E731
    return dict(v=4, gdn=gdn, ref_w=ref_w, n=n, prompts=prompts_sha(prompts), ref=ids(ref), zero={str(w): ids(t) for w, t in zero.items()}, mixed={str(w): ids(t) for w, t in mixed.items()})  # fmt: skip


def feed_gate_v4(now: dict, saved, n: int) -> dict:
    """STRICT: the ids of this run == the ids of the saved (feed off) run: the reference pass, and every width's zero-draft / oracle-corrupted run present in BOTH (a v3 file = a bare list of the reference ids).  A different
    prompt set is not a token mismatch but a setup error (``reason``)."""
    if isinstance(saved, list):
        saved = dict(ref=saved, zero={}, mixed={}, prompts=now["prompts"])
    if saved.get("prompts") != now["prompts"]:
        return dict(
            ok=False, n=n, reason=f"different prompt sets ({saved.get('prompts')} vs {now['prompts']})", parts={}
        )
    pairs = {"ref": (now["ref"], saved["ref"])}
    for kind in ("zero", "mixed"):
        for w in sorted(set(now[kind]) & set(saved[kind]), key=int, reverse=True):
            pairs[f"{kind}{w}"] = (now[kind][w], saved[kind][w])
    parts = {k: g1.compare_tokens(got, want, n) for k, (got, want) in pairs.items()}
    return dict(
        ok=all(p["ok"] for p in parts.values()),
        n=n,
        parts={k: dict(ok=p["ok"], mismatches=[dict(user=m["user"], first=m["first"]) for m in p["mismatches"]]) for k, p in parts.items()},
        compared=sorted(parts),
    )  # fmt: skip


def strict_failed(cells: dict, gdn: str, no_mixed: bool, repeat: bool) -> list:
    """The STRICT in-process gates that failed.  chunk: the repeat (same width, same kernel, same drafts) of every width, and the narrowest width's own run vs the reference pass (``ref_ok`` = ``tokens_zero_ok`` there); serial: v2's
    (every width's zero-draft and mixed run == the reference ids)."""
    bad = []
    for w, c in sorted(cells.items()):
        if gdn == "chunk":
            if repeat and c.get("repeat_ok") is not True:
                bad.append(f"W={w} repeat run differs")
            if c.get("is_ref") and c.get("tokens_zero_ok") is not True:
                bad.append(f"W={w} zero-draft run != the reference pass (same width)")
        else:
            if c.get("tokens_zero_ok") is not True:
                bad.append(f"W={w} zero-draft ids != the reference")
            if not no_mixed and c.get("tokens_mixed_ok") is not True:
                bad.append(f"W={w} mixed ids != the reference")
    return bad


def verdict_lines_v4(cells: dict, ref_w: int, gdn: str, slope: dict | None, info: list, failed: list) -> list:
    """serial: v2's lines (+ the strict failures that v2 cannot see, the cross-feed gate); chunk: the bands + the strict gates, the cross-width agreement as information."""
    cut = {w: {k: c.get(k) for k in ("loop_ms", "tokens_zero_ok", "tokens_mixed_ok")} for w, c in cells.items()}
    if gdn != "chunk":
        lines = v2.verdict_lines_v2(cut, ref_w, gdn, slope, info)
        extra = [f for f in failed if not f.startswith("W=")]
        return (
            lines[:-1]
            + [f"STRICT FAIL: {f}" for f in extra]
            + [lines[-1] + (" (a strict gate failed)" if extra else "")]
        )
    lines = [
        "GDN path: chunk (the REAL chunked kernel: ids of different widths are NOT bit-equal by design, the cross-width agreement is information; the strict gates are the same-width repeat and the cross-feed ids)"
    ]
    bands_ok = True
    for w in sorted(cells, reverse=True):
        c = cells[w]
        b = g1.band(w, c.get("loop_ms"))
        gate = g1.GATES_MS.get(w)
        ld, gr = c.get("load") or {}, c.get("grid") or {}
        xw, xm = (c.get("xwidth") or {}).get("zero") or {}, (c.get("xwidth") or {}).get("mixed") or {}
        lines.append(
            f"W={w} loop wall {c.get('loop_ms')} ms: {b}"
            + (f" (<= {gate[0]}" + (f", conditional <= {gate[1]}" if gate[1] else "") + (f", stop > {gate[2]}" if gate[2] else "") + ")" if gate else "")
            + f"; repeat ids equal {c.get('repeat_ok')}; vs the W={ref_w} reference (info): zero agree {xw.get('frac')} first {xw.get('first')}, mixed agree {xm.get('frac')} first {xm.get('first')}"
            + (f"; LOAD1 max {ld.get('max')} CONTAMINATED" if ld.get("contaminated") else "")
            + (f"; 1 ms grid frac {gr.get('frac')} R {gr.get('R')}" if gr and gr.get("frac", 0) >= 0.6 else "")
        )  # fmt: skip
        bands_ok &= b in ("PASS", "NA")
    for i in info or []:
        lines.append(f"info (not a gate) vs {i['label']}: first token equal for {i['first_token_equal']}/{i['users']} users, first mismatch index per user {i['first_mismatch']}")  # fmt: skip
    if slope and slope.get("total") is not None:
        lines.append(f"width slope c = {slope['total']:.3f} ms per extra row (loop wall); budget 0.84 (section 9, [E])")
    lines += [f"STRICT FAIL: {f}" for f in failed]
    lines.append("G1 " + ("PASS" if not failed and bands_ok else "NOT PASS (see the lines above)"))
    return lines


# ---- the device part ----------------------------------------------------------------------------------------------------------------------------------------
def replay_pins(model, w: int, B: int) -> dict | None:
    """Chunk only: replay-only times with the commit table pinned to n = 0 (every lane idle: no pending record; the fixed cost of the real round: table read, conv gather, ring writes), n = 1 (the state of the zero-draft
    loop: every lane's previous advance 1) and n = w (full accept).  The real round replays min(word, 8) pending records per lane (17 small NoC reads each); the v2 / v3 numbers were taken at whatever the mixed run's last
    commit left.  ``left`` = the table words as the run left them.  n1 - n0 = one record, (nW - n1) / (w - 1) = each further record.
    """
    committer = getattr(model, "committer", None)
    if committer is None or not getattr(model, "chunk", False):
        return None
    host = getattr(committer, "_host", None)
    out = dict(left=None if host is None else [int(x) for x in host[:B]])
    for key, n, live in (("n0", 1, False), ("n1", 1, True), ("nW", w, True)):
        adv = np.full(B, n, dtype=np.int64)
        model.vk.set_adv(adv)
        committer.set_adv(adv, live=np.full(B, live, dtype=bool))  # an idle lane's word is 0
        r, c, rmin, cmin = model.round_us(w, with_min=True)
        out[key] = dict(round_us=round(r, 1), commit_us=round(c, 1), total_ms=round((r + c) / 1e3, 3), total_ms_min=round((rmin + cmin) / 1e3, 3), stage_us=model.stage_us(w))  # fmt: skip
    return out


def timed_run(model, prompts, a, w, load_max):
    """One ``generate_wide`` with the round stamps, the load probe and the scheduler snapshots of the steady rounds."""
    stamps, launch, probe, snaps = [], [], LoadProbe(load_max), {}
    probe.tick(True)
    snaps["a"] = sched_snapshot()

    def on_round(r, ro):
        stamps.append(time.perf_counter())
        launch.append(ro.wall_s)
        probe.tick()
        if len(stamps) == g1.SKIP_ROUNDS:
            snaps["a"] = sched_snapshot()

    res = model.generate_wide(prompts, a.new_tokens, width=w, on_round=on_round)
    snaps["b"] = sched_snapshot()
    probe.tick(True)
    walls = g1.steady(stamps)
    return res, dict(
        loop=g1.summarize_ms(walls),
        launch_read=g1.summarize_ms(launch[g1.SKIP_ROUNDS :]),
        grid=grid_stats(stamps[g1.SKIP_ROUNDS :]),
        sched=sched_delta(snaps["a"], snaps["b"]),
        load=probe.summary(),
    )


def run_cells(model, prompts, a, ex, rec, *, ref, widths, ref_w, B, vocab, gdn) -> tuple:
    """The per-width cells (v2's loop + the v4 gates / diagnostics).  Returns (cells, zero ids, mixed ids)."""
    chunk, cells, zero_ids, mixed_ids = gdn == "chunk", {}, {}, {}
    for w in widths:
        cell = dict(width=w, is_ref=w == ref_w)
        model.phase_s.clear()
        res, d = timed_run(model, prompts, a, w, ex.load_max)
        loop = d["loop"]
        cell.update(loop=loop, loop_ms=loop.get("median"), launch_read=d["launch_read"], grid=d["grid"], sched=d["sched"], load=d["load"], rounds=len(res.rounds), prefill_s=round(res.prefill_s, 2),
                    adv_hist=g1.advance_histogram(res.rounds, w), host_phase_ms={k: round(statistics.median(v) * 1e3, 3) for k, v in model.phase_s.items() if len(v) > g1.SKIP_ROUNDS})  # fmt: skip
        if not a.ablate:
            zero_ids[w] = res.tokens
            zero = g1.compare_tokens(res.tokens, ref, a.new_tokens)
            cell.update(tokens_zero_ok=zero["ok"], **({} if zero["ok"] or chunk else dict(tokens_zero=zero)))
            xw = dict(zero=agreement(res.tokens, ref, a.new_tokens))
            if ex.repeat:  # the same width, kernel and drafts again: the ids must repeat (a second timing sample too)
                res2, d2 = timed_run(model, prompts, a, w, ex.load_max)
                rep = g1.compare_tokens(res2.tokens, res.tokens, a.new_tokens)
                cell.update(repeat_ok=rep["ok"], loop_ms_rep=d2["loop"].get("median"), loop_rep=d2["loop"], load_rep=d2["load"], **({} if rep["ok"] else dict(repeat=rep)))  # fmt: skip
            if not a.no_mixed:
                # chunk: the oracle drafts come from THIS width's own zero-draft ids (the reference ids of another width diverge from the first tokens on: the drafts would all be rejected and the n > 1 replays never run)
                resm = model.generate_wide(
                    prompts,
                    a.new_tokens,
                    width=w,
                    draft_hook=g1.oracle_hook(res.tokens if chunk else ref, B, w - 1, vocab),
                )
                mixed_ids[w] = resm.tokens
                mixed = g1.compare_tokens(resm.tokens, ref, a.new_tokens)
                hist = g1.advance_histogram(resm.rounds, w)
                xw.update(
                    mixed=agreement(resm.tokens, ref, a.new_tokens),
                    mixed_vs_zero=agreement(resm.tokens, res.tokens, a.new_tokens),
                )
                cell.update(tokens_mixed_ok=mixed["ok"] and all(hist), mixed_adv_hist=hist, mixed_rounds=len(resm.rounds), **({} if mixed["ok"] or chunk else dict(tokens_mixed=mixed)))  # fmt: skip
            cell["xwidth"] = xw
        rnd, com, rnd_min, com_min = model.round_us(w, with_min=True)
        cell.update(replay_round_us=round(rnd, 1), replay_commit_us=round(com, 1), replay_total_ms=round((rnd + com) / 1e3, 3), replay_total_ms_min=round((rnd_min + com_min) / 1e3, 3), stage_us=model.stage_us(w))  # fmt: skip
        if chunk and not ex.no_pin:
            try:
                pins = replay_pins(model, w, B)
            except Exception as e:  # noqa: BLE001 - a diagnostic must not cost the cell
                pins, cell["replay_pin_error"] = None, f"{type(e).__name__}: {e}"
            if pins:
                n1 = pins["n1"]
                cell.update(replay_pin=pins, replay_round_us_left=cell["replay_round_us"], replay_commit_us_left=cell["replay_commit_us"], replay_total_ms_left=cell["replay_total_ms"],
                            replay_round_us=n1["round_us"], replay_commit_us=n1["commit_us"], replay_total_ms=n1["total_ms"], replay_total_ms_min=n1["total_ms_min"], stage_us=n1["stage_us"],
                            replay_round_us_nW=pins["nW"]["round_us"], replay_total_ms_nW=pins["nW"]["total_ms"], replay_round_us_n0=pins["n0"]["round_us"], replay_total_ms_n0=pins["n0"]["total_ms"])  # fmt: skip
        cell["host_ms"] = (
            round(cell["loop_ms"] - cell["replay_total_ms"], 3) if cell.get("loop_ms") is not None else None
        )
        cells[w] = cell
        rec(ev="width", **cell)
    return cells, zero_ids, mixed_ids


def run(a, ex):
    import torch

    import ttnn
    from models.demos.blackhole.qwen4_35b_a3b.demo import decode_demo as dd
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import mesh_slices as msl
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import model as M
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.dfl import wide_plan as WP
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.mtp_wide import MtpWideModel

    if a.ablate:
        os.environ["QWEN4_WIDE_ABLATE"], os.environ["QWEN4_WIDE_TIMING_ONLY"] = a.ablate, "1"
    torch.set_num_threads(a.torch_threads)
    widths = [int(x) for x in a.widths.split(",")]
    W = WP.width_from_env()
    if W is None:
        raise SystemExit("QWEN4_WIDE=<W> (or QWEN4_DFL_K) must be set: the compile width")
    compiled = WP.widths_from_env(W)
    if any(w not in compiled for w in widths):
        raise SystemExit(f"--widths {widths} not inside the compiled widths {list(compiled)} (QWEN4_WIDE_WIDTHS)")
    ref_w, B, gdn = min(compiled), a.users, os.environ.get("QWEN4_WIDE_GDN", "serial")
    feed = os.environ.get("QWEN4_WIDE_FEED", "") or "off"

    def rec(**k):
        print(json.dumps(k), flush=True)
        if a.out:
            with open(a.out, "a") as f:
                f.write(json.dumps(k) + "\n")

    prompts = [p[: a.prompt_len] for p in dd.load_prompts(a)[:B]]
    if len(prompts) != B or {len(p) for p in prompts} != {a.prompt_len}:
        raise SystemExit(f"need {B} prompts of exactly {a.prompt_len} ids (--prompt-len / --prompts-file)")
    files = {Path(p).name: json.load(open(p)) for p in a.ref_tokens}
    M.apply_lever_defaults(B, v2=True, ring=True)
    mesh, ms, hooks = dd.open_ring(a)
    model = None
    try:
        opts = M.ModelOptions(
            live=B, context=a.context, split_trace=not a.fused_trace, use_trace=True, share_qsa_inputs=True,
            ple_mode=os.environ.get("QWEN4_PLE_MODE", "mmap"), ple_warm=os.environ.get("QWEN4_PLE_WARM", "1") == "1",
            mtp_lanes=True, ring_devices=len(dd.RING_CHIPS), mesh_chips=dd.RING_CHIPS,
        )  # fmt: skip
        kw = dict(
            chip=dd.RING_CHIPS[0],
            layer_ids=list(range(a.layers)),
            options=opts,
            hooks=hooks,
            log=lambda s: print("  " + s, flush=True),
        )
        kw.update(msl.ring_factories(ms, draft=False))
        ms.install()
        try:
            model = MtpWideModel(mesh, dd.CFG, a.root, **kw)
        finally:
            ms.uninstall()
        model.phase_s = {}
        ple_tab = getattr(getattr(model.parts, "ple_host", None), "table", None)
        rec(ev="built", v=4, build_s=round(model.build_s, 1), B=B, W=W, widths=list(compiled), ref_w=ref_w, gdn=gdn, feed=feed, ablate=a.ablate, layers=a.layers, new_tokens=a.new_tokens, prompt_len=a.prompt_len,
            prompts=prompts_sha(prompts), repeat=ex.repeat, ple_warm=getattr(model.parts, "ple_warm_info", None), ple_resident=None if ple_tab is None else round(ple_tab.resident_fraction(), 4))  # fmt: skip
        t0 = time.perf_counter()
        ref = model.generate_wide(prompts, a.new_tokens, width=ref_w).tokens  # the reference ids AND the warm pass
        rec(ev="reference", width=ref_w, secs=round(time.perf_counter() - t0, 2), first_ids=[t[:4] for t in ref])
        info = v2.info_compare(ref, files, a.new_tokens)
        for i in info:
            rec(ev="info", **i)
        cells, zero_ids, mixed_ids = run_cells(
            model, prompts, a, ex, rec, ref=ref, widths=widths, ref_w=ref_w, B=B, vocab=dd.CFG.vocab_size, gdn=gdn
        )
        ws, fits = sorted(cells), {}
        for w, c in v2.cold_check(cells).items():
            if c["suspect"]:
                rec(ev="cold_suspect", width=w, **c, expected_loop_ms=v2.expected_loop_ms(cells, w))
        rec(ev="expected", expected_loop_ms={w: v2.expected_loop_ms(cells, w) for w in ws})
        for name, key in (
            ("total", "loop_ms"),
            ("round", "replay_round_us"),
            ("round_nW", "replay_round_us_nW"),
            ("commit", "replay_commit_us"),
            ("host", "host_ms"),
        ):
            if all(cells[w].get(key) is not None for w in ws) and len(ws) > 1:
                fits[name] = round(g1.fit_line(ws, [cells[w][key] / (1e3 if "_us" in key else 1.0) for w in ws])[0], 4)
        rec(
            ev="slope",
            ms_per_extra_row=fits,
            ablate=a.ablate,
            gdn=gdn,
            replay_basis="n1" if any("replay_pin" in c for c in cells.values()) else "as_left",
        )
        if a.ablate:  # timing only (garbage tokens): no verdict
            return 0
        failed = strict_failed(cells, gdn, a.no_mixed, ex.repeat)
        doc = tokens_doc(prompts, ref_w, gdn, a.new_tokens, ref, zero_ids, mixed_ids)
        if ex.tokens_out:
            Path(ex.tokens_out).write_text(json.dumps(doc))
            rec(ev="feed_ref", feed=feed, file=ex.tokens_out, users=len(ref), widths=sorted(zero_ids))
        if ex.tokens_ref:
            gate = feed_gate_v4(doc, json.load(open(ex.tokens_ref)), a.new_tokens)
            rec(ev="feed_gate", feed=feed, ref_file=ex.tokens_ref, **gate)
            if not gate["ok"]:
                failed.append(
                    "cross-feed ids differ from feed off" + (f" ({gate['reason']})" if gate.get("reason") else "")
                )
        rec(ev="strict", ok=not failed, failed=failed, cross_width="informational" if gdn == "chunk" else "strict")
        for line in verdict_lines_v4(cells, ref_w, gdn, fits, info, failed):
            rec(ev="verdict", line=line)
        return 4 if failed else 0
    finally:
        if model is not None:
            model.close()
        msl.MeshSlices.reset_programs()
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


# ---- the comparison (host only) -----------------------------------------------------------------------------------------------------------------------------
def load_feed(path: str) -> dict:
    out = dict(cells={}, gates=[], strict=None, contamination=None)
    for line in open(path):
        r = json.loads(line)
        ev = r.get("ev")
        if ev == "width":
            out["cells"][r["width"]] = r
        elif ev == "feed_gate":
            out["gates"].append(r)
        elif ev == "strict":
            out["strict"] = r
        elif ev == "contamination":
            out["contamination"] = r  # the LAST one: the window's rerun replaces the first
    return out


def compare(files: dict, target_ms: float = 0.8, target_slope: float = 0.05, slower_ms: float = 0.2) -> dict:
    """``files`` = {feed: jsonl}.  The gate per feed = the ``strict`` event (v3 files without one: tokens_zero_ok / tokens_mixed_ok); a feed is SLOWER when its host phases (not the loop wall: that is quantized to ~1 ms and the
    wait is in it) exceed off's by > ``slower_ms`` at some width.  Exit: 4 a strict gate failed | 1 slower | 5 a final cell contaminated | 0.
    """
    data = {f: load_feed(p) for f, p in files.items()}
    widths = sorted(set.intersection(*[set(d["cells"]) for d in data.values()]), reverse=True)
    lines, rc, contaminated = [], 0, []
    for f, d in data.items():
        if d["strict"] is not None:
            bad = list(d["strict"].get("failed") or [])
        else:
            bad = [
                f"W={w} tokens"
                for w, c in d["cells"].items()
                if c.get("tokens_zero_ok") is not True or c.get("tokens_mixed_ok") is not True
            ]
            bad += ["cross-feed ids differ" for g in d["gates"] if not g.get("ok")]
        if bad:
            lines.append(f"{f}: STRICT GATE FAILED ({'; '.join(bad)})")
            rc = 4
        ct = d["contamination"]
        if ct and ct.get("contaminated"):
            contaminated.append(f)
            lines.append(
                f"{f}: TIMING CONTAMINATED (load1 max {ct.get('max_load1')} > {ct.get('limit')}, {'after the rerun' if ct.get('rerun') else 'no rerun'})"
            )
    lines.append(
        "W  feed   "
        + " ".join(f"{p:>13}" for p in v3.SHOW)
        + "  host_sum  loop_ms  rep_ms  replay  host_ms  grid   delay_ms"
    )
    sums = {f: {} for f in data}
    for w in widths:
        for f, d in data.items():
            c = d["cells"][w]
            ph = c.get("host_phase_ms") or {}
            sums[f][w] = v3.host_sum(c)
            cols = " ".join(f"{ph.get(p, float('nan')):13.3f}" for p in v3.SHOW)
            nan = float("nan")
            lines.append(
                f"{w:<2} {f:<6} {cols}  {sums[f][w] if sums[f][w] is not None else nan:8.3f}  {c.get('loop_ms') or nan:7.3f}  {c.get('loop_ms_rep') or nan:6.3f}  {c.get('replay_total_ms') or nan:6.3f}  {c.get('host_ms') or nan:7.3f}  {(c.get('grid') or {}).get('frac', nan):5.2f}  {(c.get('sched') or {}).get('delay_ms', nan):8.1f}"
            )  # fmt: skip
    for f in data:
        xs = [w for w in widths if sums[f][w] is not None]
        sl = v3.fit_slope(xs, [sums[f][w] for w in xs])
        top = sums[f].get(max(widths)) if widths else None
        lines.append(
            f"{f}: host phases W={max(widths) if widths else '-'} {top} ms (target <= {target_ms}: {'MET' if top is not None and top <= target_ms else 'MISSED'}), slope {sl} ms/row (target <= {target_slope}: {'MET' if sl is not None and sl <= target_slope else 'MISSED'})"
        )
    if "off" in data:
        for f in data:
            if f == "off":
                continue
            slower = [w for w in widths if (sums[f][w] or 0) > (sums["off"][w] or 0) + slower_ms]
            gain = {w: round((sums["off"][w] or 0) - (sums[f][w] or 0), 3) for w in widths}
            best = lambda feed, w: min(
                (
                    x
                    for x in (data[feed]["cells"][w].get("loop_ms"), data[feed]["cells"][w].get("loop_ms_rep"))
                    if x is not None
                ),
                default=0.0,
            )  # noqa: E731
            lgain = {w: round(best("off", w) - best(f, w), 3) for w in widths}
            lines.append(
                f"{f} vs off: host-phase gain per width (ms) {gain}; loop wall gain, best of the two runs (ms, 1 ms quantum) {lgain}"
                + (f"  SLOWER at {slower}" if slower else "")
            )
            if slower and rc == 0:
                rc = 1
    if contaminated and rc == 0:
        rc = 5
    return dict(lines=lines, rc=rc, widths=widths, host_sums=sums, contaminated=contaminated)


def compare_main(argv: list) -> int:
    argv = list(argv)
    argv.remove("--feed-compare")
    tm, ts = v3._pop(argv, "--target-ms"), v3._pop(argv, "--target-slope")
    files = dict(a.split("=", 1) for a in argv)
    res = compare(files, float(tm) if tm else 0.8, float(ts) if ts else 0.05)
    for line in res["lines"]:
        print(line)
    print(
        json.dumps(dict(ev="feed_compare", rc=res["rc"], host_sums=res["host_sums"], contaminated=res["contaminated"]))
    )
    return res["rc"]


def ab_compare(files: list, widths=(8, 4)) -> dict:
    """The one-cell A/B table (``g1_ab_v4.sh``): ``files`` = [(label, jsonl)] in run order, the FIRST is the baseline (a second ``base`` later in the list shows the drift between cells).  Per width: the loop wall of both runs of the
    cell (median of ~90 steady rounds each; their mean is the cell's figure, ``d`` = the mean minus the first cell's), host_ms = loop - replay (the host share, device time unchanged by a host knob), the verdict wait and the host
    phases before it, the 1 ms grid fraction, the run-queue delay of all our threads (ms; ``pin`` = of the pinned pool workers), involuntary switches, max load1.  Exit 4 when a cell's strict gate failed (the ids differ from the
    reference: a knob must never change them), 5 when a cell is contaminated, else 0."""
    data = [(lab, load_feed(path)) for lab, path in files]
    nan = float("nan")
    lines = [
        "cell            W  loop_ms   rep_ms    mean       d  host_ms  read_wait  pre_wait   grid  delay_ms     pin  nonvol_k  load"
    ]
    base, rc, bad = {}, 0, []
    for lab, d in data:
        st, ct = d["strict"], d["contamination"]
        if st is not None and not st.get("ok", True):
            rc, bad = 4, bad + [f"{lab}: STRICT GATE FAILED ({'; '.join(st.get('failed') or [])})"]
        for w in widths:
            c = d["cells"].get(w)
            if c is None:
                continue
            xs = [x for x in (c.get("loop_ms"), c.get("loop_ms_rep")) if x is not None]
            mean = sum(xs) / len(xs) if xs else nan
            base.setdefault(w, mean)
            ph = c.get("host_phase_ms") or {}
            rw = ph.get("read_wait", nan)
            pre = sum(v for k, v in ph.items() if k != "read_wait")
            sc = c.get("sched") or {}
            pin = sum(g["delay_ms"] for k, g in (sc.get("by_cpus") or {}).items() if k.isdigit())
            ld = max(
                x for x in ((c.get("load") or {}).get("max"), (c.get("load_rep") or {}).get("max"), 0) if x is not None
            )
            lines.append(
                f"{lab:<14} {w:>2} {c.get('loop_ms') or nan:8.3f} {c.get('loop_ms_rep') or nan:8.3f} {mean:8.3f} {mean - base[w]:+7.3f} {c.get('host_ms') or nan:8.3f} {rw:9.3f} {pre:9.3f} {(c.get('grid') or {}).get('frac', nan):6.2f} {sc.get('delay_ms', nan):9.1f} {pin:7.1f} {sc.get('nonvol', 0) / 1e3:9.1f}  {ld:.2f}"
            )  # fmt: skip
        if ct and ct.get("contaminated"):
            bad.append(f"{lab}: TIMING CONTAMINATED (load1 max {ct.get('max_load1')} > {ct.get('limit')})")
            rc = rc or 5
    return dict(lines=lines + bad, rc=rc)


def ab_main(argv: list) -> int:
    argv = list(argv)
    argv.remove("--ab-compare")
    res = ab_compare([tuple(a.split("=", 1)) for a in argv])
    print("\n".join(res["lines"]))
    return res["rc"]


def parse_extra(argv: list) -> tuple:
    """Pops the v4 flags (v2's parser does not know them); the rest goes to v2.parse."""
    argv = list(argv)
    tokens_out, tokens_ref = v3._pop(argv, "--tokens-out"), v3._pop(argv, "--tokens-ref")
    repeat, load_max = v3._pop(argv, "--repeat"), v3._pop(argv, "--load-max")
    no_pin = "--no-pin" in argv
    if no_pin:
        argv.remove("--no-pin")
    gdn = os.environ.get("QWEN4_WIDE_GDN", "serial")
    ex = SimpleNamespace(
        tokens_out=tokens_out, tokens_ref=tokens_ref, no_pin=no_pin,
        repeat=(gdn == "chunk") if repeat is None else repeat == "1",
        load_max=float(load_max) if load_max else LOAD_MAX,
    )  # fmt: skip
    return argv, ex


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    if "--feed-compare" in argv:
        return compare_main(argv)
    if "--ab-compare" in argv:
        return ab_main(argv)
    if "--combine" in argv:
        return g1.main(argv)
    import faulthandler
    import signal

    faulthandler.register(
        signal.SIGTERM, all_threads=True, chain=True
    )  # a window's SIGTERM timeout leaves the stacks in the log
    argv, ex = parse_extra(argv)
    return run(v2.parse(argv), ex)


if __name__ == "__main__":
    sys.exit(main())
