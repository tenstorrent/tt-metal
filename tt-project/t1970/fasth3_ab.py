#!/usr/bin/env python3
"""FastH3 A/B timing jobs: order arms as blocks, drop first clips, print the split table (#866, from #851).

Two effects make clips of alternating arms disagree with a steady service (tt-project/t851/README.md):
- a stage whose step schedule is not in the device's AdaLN tables pays a table write before its first forward
  (about 0.2 s + 0.011 s per row); arms that need more than TABLE_ROWS rows together evict each other;
- the VAE decode's device time is constant: its spread is the host-side joining of the chunks (the profile's
  `blend` phase), slow in a process's first decodes and while the host is loaded.

In a drive script (copy this file beside it):
    for clip in fasth3_ab.plan({"0": [8], "5t": [5, 3]}, seeds=range(5), done=<timed clips already recorded>):
        rec = <generate clip["arm"], clip["seed"]>   # the drive's record: wall_s, sections_s, step_end_s, k
        rec["log"] = [m for m in <log messages> if fasth3_ab.keep(m)]
        rec.update(clip, **fasth3_ab.host_state())

usage: fasth3_ab.py table <results.jsonl>
       fasth3_ab.py table <results.jsonl> --reconcile BASE ARM STAGE[,STAGE...] | fasth3-reconcile
       fasth3_ab.py rows '{"0": [8], "5t": [5, 3]}'
"""

import json
import os
import re
import statistics
import sys

TABLE_ROWS = 128  # the tables' default size; MINIMAX_H3_ADALN_PRECOMPUTE_ROWS (a multiple of 32) overrides it
# The rows of a table write, in the wording before and after writes took only the new schedule's rows.
WROTE = re.compile(r"adaLN tables: wrote (?:\d+ schedule\(s\), )?(\d+) rows")
PHASE = re.compile(r"(device \(dispatch\)|blend)\s+([\d.]+) s\s+\(")
EFFECTS = ["set-up", "decode joining"]
SLOW_JOIN_S = 0.3


def rows(arms, ref2va=False):
    """AdaLN table rows the arms need together: 9 per step (12 for ref2va). Equal schedules share rows, so at most."""
    return sum(sum(steps) for steps in arms.values()) * (12 if ref2va else 9)


def plan(arms, seeds, reps=1, done=0):
    """Run order: each arm ({name: [steps per stage]}) as a block behind one untimed clip, two at the start of the
    process (its first two decodes are slow). `done`: timed clips a preempted run already recorded."""
    out, prev = [], None
    for arm, seed in [(a, s) for a in arms for _ in range(reps) for s in seeds][done:]:
        if arm != prev:
            out += [{"arm": arm, "seed": seed, "kind": "warm"} for _ in range(1 if out else 2)]
            prev = arm
        out.append({"arm": arm, "seed": seed, "kind": "timed"})
    return out


def keep(message):
    """True for the log messages the table needs (the decode profile's phase lines carry no name of their own)."""
    return "VAE decode profile" in message or bool(WROTE.search(message) or PHASE.search(message))


def host_state():
    mem = dict(line.split(":") for line in open("/proc/meminfo"))
    return {
        "pid": os.getpid(),
        "load1": round(os.getloadavg()[0], 1),
        "mem_free_gb": round(int(mem["MemFree"].split()[0]) / 2**20, 1),
        "mem_avail_gb": round(int(mem["MemAvailable"].split()[0]) / 2**20, 1),
    }


def stage_forwards(rec):
    """Per stage: (time until its first step ends, its later forwards)."""
    se = rec["step_end_s"]
    k = int(rec.get("k") or 0)
    out, a = [], 0
    for n in rec.get("stage_steps") or ([k, len(se) - k] if k else [len(se)]):
        out.append((se[a] - (se[a - 1] if a else 0.0), [se[i] - se[i - 1] for i in range(a + 1, a + n)]))
        a += n
    return out


def split(rec):
    """One clip's wall time in parts that sum to it. A stage's set-up is its first step's end minus one steady
    forward (the median of its later ones); a one-step stage has none to subtract, so it stays in `forwards`."""
    sec, last = rec["sections_s"], rec["step_end_s"][-1]
    parts = {k: v for k, v in sec.items() if k not in ("denoising", "vae")}
    parts["set-up"] = sum(first - statistics.median(later) for first, later in stage_forwards(rec) if later)
    parts["forwards"] = last - parts["set-up"]
    parts["denoise other"] = sec["denoising"] - last
    phase = {}
    for m in filter(None, map(PHASE.search, rec.get("log", []))):
        phase[m.group(1)] = phase.get(m.group(1), 0.0) + float(m.group(2))
    parts["decode device"] = phase.get("device (dispatch)", 0.0)
    parts["decode joining"] = phase.get("blend", 0.0)
    parts["decode other"] = sec["vae"] - parts["decode device"] - parts["decode joining"]
    parts["other"] = rec["wall_s"] - sum(sec.values())
    return parts


def steady(recs):
    """The timed clips that count: not the first clip of an arm's block, not one of a process's first two."""
    out, prev, seen = [], {}, {}
    for r in recs:
        proc = (r.get("job"), r.get("pid"))
        seen[proc] = seen.get(proc, 0) + 1
        opens = prev.get(proc) != r["arm"]
        prev[proc] = r["arm"]
        if r.get("kind", "timed") == "timed" and not opens and seen[proc] > 2:
            out.append(r)
    return out


def means(recs):
    """{arm: {"clip": mean wall, <part>: mean, ...}} over the steady clips: the stages `fasth3-reconcile` takes."""
    arms = {}
    for r in steady(recs):
        arms.setdefault(r["arm"], []).append(dict(split(r), clip=r["wall_s"]))
    return {arm: {k: statistics.mean(p[k] for p in ps) for k in ps[0]} for arm, ps in arms.items()}


def table(recs):
    kept = steady(recs)
    timed = sum(r.get("kind", "timed") == "timed" for r in recs)
    by_arm, notes = {}, []
    if len(kept) < timed:
        notes.append(
            "left out: %d timed clip(s) that open an arm's block or are among a process's first two"
            % (timed - len(kept))
        )
    for r in kept:
        by_arm.setdefault(r["arm"], []).append(r)
        who = "arm %s seed %s" % (r["arm"], r.get("seed", "?"))
        log = r.get("log", [])
        for m in filter(None, map(WROTE.search, log)):
            notes.append(
                "%s: wrote %s AdaLN rows in a steady clip: the arm does not stay in the tables" % (who, m.group(1))
            )
        join = split(r)["decode joining"]
        if join > SLOW_JOIN_S:
            notes.append(
                "%s: decode joining %.2f s (load %s, %s GB free): host loaded?"
                % (who, join, r.get("load1", "?"), r.get("mem_avail_gb", "?"))
            )
        if not any(PHASE.search(m) for m in log):
            notes.append("%s: no decode phase lines in its log (fasth3_ab.keep keeps them): decode not split" % who)
    if not by_arm:
        return "\n".join(["no steady timed clip"] + notes)
    avg = means(recs)
    cols = [k for k in next(iter(avg.values())) if k != "clip"]
    out = ["| arm | clips | " + " | ".join("%s s" % c for c in cols) + " | clip s | ms per forward | load | free GB |"]
    out.append("|" + "---|" * (len(cols) + 6))
    for arm, rs in by_arm.items():
        cells = []
        for c in cols:
            cell = "%.2f" % avg[arm][c]
            if c in EFFECTS:
                vals = [split(r)[c] for r in rs]
                cell += " (%.2f-%.2f)" % (min(vals), max(vals))
            cells.append(cell)
        per_stage = zip(*[[later for _, later in stage_forwards(r)] for r in rs])
        fwd = ["%.0f" % (1000 * statistics.median(sum(ls, []))) if any(ls) else "-" for ls in per_stage]
        load = [r["load1"] for r in rs if "load1" in r]
        free = [r["mem_avail_gb"] for r in rs if "mem_avail_gb" in r]
        out.append(
            "| %s | %d | %s | %.2f | %s | %s | %s |"
            % (
                arm,
                len(rs),
                " | ".join(cells),
                avg[arm]["clip"],
                " / ".join(fwd),
                "%.0f-%.0f" % (min(load), max(load)) if load else "-",
                "%.0f-%.0f" % (min(free), max(free)) if free else "-",
            )
        )
    return "\n".join(out + notes)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "rows":
        need = rows(json.loads(sys.argv[2]))
        if need <= TABLE_ROWS:
            print(
                "%d rows together, the tables hold %d: the arms fit (still drop each arm's first clip)"
                % (need, TABLE_ROWS)
            )
        else:
            print(
                "%d rows together, the tables hold %d: run each arm as a block, or set "
                "MINIMAX_H3_ADALN_PRECOMPUTE_ROWS=%d when DRAM allows" % (need, TABLE_ROWS, -(-need // 32) * 32)
            )
    elif len(sys.argv) in (3, 7) and sys.argv[1] == "table" and sys.argv[3:4] in ([], ["--reconcile"]):
        recs = [json.loads(line) for line in open(sys.argv[2]) if line.strip()]
        if len(sys.argv) == 3:
            print(table(recs))
        else:
            avg = means(recs)
            base, arm, changed = sys.argv[4:]
            print(json.dumps({"base": avg[base], "arm": avg[arm], "changed": changed.split(","), "effects": EFFECTS}))
    else:
        sys.exit(__doc__.strip())
