"""t1833: read the measure job. Usage: read1833.py [label]  (default nr2)

A clip's kind is its change from the clip before it in the same process run: steady, voice swapped, pictures swapped,
new pictures (as served: the pictures bring their own prompt), and the clips that tell picture content from layout
(pictures changed with the prompt kept, prompt changed with the pictures kept). Prints one line per clip, the kinds
against the steady clips with the verdict rule of NOTES.md, the set-up before the first forward of each stage with
the seconds of the calls timed inside it, and the ROWS line. Rows taken with the chip clock capped are left out.
"""
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

D = Path("/home/smarton/fasth3/data/split-voice-newrefs/out1833") / (sys.argv[1] if len(sys.argv) > 1 else "nr2")
CAP = 1200  # MHz, the cap another project's run may set on this box
CLOCK = 1350  # MHz, the chips' clock with a job on them and no cap; a row with a chip below it is left out
RISE, CHANGED = 0.06, ("voice swapped", "pictures swapped", "new pictures")


def get(r, k):
    return r[k] if k in r else (r.get("stages") or {}).get(k)


def kind_of(r, prev, seen):
    if prev is None:
        return "warm-up" if r.get("warm_up_clip") else "first"
    pic, voice, prompt = r["case"] != prev["case"], r.get("voice") != prev.get("voice"), r["_q"] != prev["_q"]
    if not (pic or voice or prompt):
        return "steady"
    if voice and not pic and not prompt:
        return "voice swapped" if r.get("voice") in seen["voice"] else "new voice"
    if pic and not voice and prompt and r["_q"] == r["case"] and prev["_q"] == prev["case"]:
        return "pictures swapped" if r["case"] in seen["case"] else "new pictures"
    if pic and not voice and not prompt:
        return "pictures changed, prompt kept"
    if prompt and not voice and not pic:
        return "prompt changed, pictures kept"
    return "mixed"


def own_times(calls):
    """Seconds of each timed call without the timed calls inside it: [(name, start, own seconds)]."""
    out, stack = [], []
    for name, t, s in sorted(calls, key=lambda c: (c[1], -c[2])):
        while stack and t >= stack[-1][1] + stack[-1][2] - 1e-6:
            stack.pop()
        if stack:
            stack[-1][3] -= s
        stack.append([name, t, s, s])
        out.append(stack[-1])
    return [(c[0], c[1], max(c[3], 0.0)) for c in out]


def split(r):
    """The time between forwards of one clip, by where it lies. None when the row lacks the times."""
    calls, fs, st = get(r, "setup_calls") or [], get(r, "forward_start_t") or [], get(r, "step_t") or []
    d = sorted((c for c in calls if c[0] == "_denoise" and c[2] > 0.01), key=lambda c: c[1])  # a pass with no forward left is an empty call
    if len(d) != 2 or len(fs) != 4 or len(st) != 4:
        return None
    up = (r.get("stages") or {}).get("upscale_s") or 0.0
    out = {"setup small": fs[0] - d[0][1], "gap small": fs[1] - st[0], "tail small": d[0][1] + d[0][2] - st[1],
           "between stages": d[1][1] - d[0][1] - d[0][2] - up, "setup full": fs[2] - d[1][1], "gap full": fs[3] - st[2],
           "tail full": d[1][1] + d[1][2] - st[3]}  # fmt: skip
    named = {}
    for stage, lo, hi in (("small", d[0][1], fs[0]), ("full", d[1][1], fs[2])):
        per = defaultdict(lambda: [0.0, 0])
        for name, t, s in own_times([c for c in calls if c[0] != "_denoise" and lo - 1e-6 <= c[1] <= hi]):
            per[name][0] += s
            per[name][1] += 1
        named[stage] = {k: (round(v[0], 4), v[1]) for k, v in per.items()}
        out[f"setup {stage} not in a timed call"] = out[f"setup {stage}"] - sum(v[0] for v in per.values())
    return {k: round(v, 4) for k, v in out.items()}, named


def mean(v):
    return statistics.fmean(v) if v else float("nan")


def main():
    path = D / "results.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []
    if not rows:
        print(f"no rows in {path}")
        return 1
    by_kind, prev, seen, n, capped = defaultdict(list), {}, {}, defaultdict(int), []
    print(f"{len(rows)} rows in {path}\nclips in the order rendered (seconds; N = packed rows small/full; clock = lowest chip MHz start/end)")
    for r in rows:
        run = (r.get("job"), r["proc"])
        r["_q"] = get(r, "prompt_case") or r["case"]
        p = prev.get(run)
        s = seen.setdefault(run, {"case": set(), "voice": set()})
        r["_kind"] = kind_of(r, p, s)
        s["case"].add(r["case"])
        s["voice"].add(r.get("voice"))
        prev[run] = r
        n[r["proc"]] += 1
        r["_split"] = split(r)
        pk = [x[0] if isinstance(x, list) else x for x in (get(r, "packed") or [])]
        clk = [(get(r, k) or [None])[0] for k in ("aiclk", "aiclk_end")]
        # capped: a chip under 1350 MHz before the clip, or at or under the 1200 MHz cap after it. The lowest chip
        # reads 1231-1343 MHz right after a clip's decode (the chips' own throttle under load), which is no cap.
        r["_capped"] = (clk[0] is not None and clk[0] < CLOCK) or (clk[1] is not None and clk[1] <= CAP)
        b = (r.get("stages") or {}).get("between_forwards_s")
        sp = r["_split"][0] if r["_split"] else {}
        print(f"{r['proc']:5} {n[r['proc']]:2} {r.get('token') or r['clip']:32} {r['_kind']:30} N {'/'.join(map(str, pk)):12}"
              f" call {r.get('call_s')} between {b} setup small {sp.get('setup small')} full {sp.get('setup full')}"
              f" load {round(r.get('load1') or 0, 1)} clock {clk[0]}/{clk[1]}{'  CAPPED: left out' if r['_capped'] else ''}")
        if r["_capped"]:
            capped.append(r["clip"])
        elif b is not None:
            by_kind[(r["proc"], r["_kind"])].append(r)
    print(f"\nrows left out for a capped chip clock: {len(capped)} {capped[:6]}")
    verdicts, line = {}, {}
    for proc in sorted({k[0] for k in by_kind}):
        steady = [r["stages"]["between_forwards_s"] for r in by_kind.get((proc, "steady"), [])]
        if not steady:
            print(f"\n{proc}: no steady row")
            continue
        m0, spread = mean(steady), max(steady) - min(steady)
        print(f"\n{proc}: time between forwards by kind (steady: mean {m0:.3f} s of {len(steady)}, lowest {min(steady):.3f},"
              f" highest {max(steady):.3f}, spread {spread:.3f})")
        parts = ("setup small", "gap small", "tail small", "between stages", "setup full", "gap full", "tail full")
        for (pr, kind), rs in sorted(by_kind.items()):
            if pr != proc:
                continue
            v = [r["stages"]["between_forwards_s"] for r in rs]
            sp = [r["_split"][0] for r in rs if r["_split"]]
            where = " ".join(f"{p} {mean([s[p] for s in sp]):.3f}" for p in parts) if sp else "no split"
            ok = mean(v) - m0 >= RISE and mean(v) - m0 > spread
            if kind in CHANGED and proc == "card":
                verdicts[kind] = ok
            line[(proc, kind)] = mean(v)
            print(f"  {kind:30} n {len(v)} mean {mean(v):.3f} ({mean(v) - m0:+.3f}) rows {' '.join(f'{x:.3f}' for x in v)}"
                  f"{'  RISE by the rule' if ok and kind != 'steady' else ''}\n      where: {where}")
            for stage in ("small", "full"):
                tot = defaultdict(list)
                for r in rs:
                    if r["_split"]:
                        for name, (sec, cnt) in r["_split"][1][stage].items():
                            tot[name].append((sec, cnt))
                top = sorted(tot.items(), key=lambda kv: -sum(x[0] for x in kv[1]))[:9]
                rest = mean([s[f"setup {stage} not in a timed call"] for s in sp]) if sp else float("nan")
                print(f"      setup {stage} calls (mean s a clip x calls): "
                      + "; ".join(f"{k} {sum(x[0] for x in v2) / len(rs):.3f} x{sum(x[1] for x in v2) / len(rs):.1f}" for k, v2 in top)
                      + f"; not in a timed call {rest:.3f}")
        if proc == "card":
            allc = [r["stages"]["between_forwards_s"] for k in CHANGED for r in by_kind.get((proc, k), [])]
            if allc:
                ok = mean(allc) - m0 >= RISE and mean(allc) - m0 > spread
                verdicts["all changed"] = ok
                print(f"  all changed-reference kinds together: n {len(allc)} mean {mean(allc):.3f} ({mean(allc) - m0:+.3f})"
                      f" -> {'confirmed' if ok else 'not confirmed'} by the rule (rise of {RISE} s or more and above the steady spread {spread:.3f})")
    f = lambda k: f"{line[('card', k)]:.3f}" if ("card", k) in line else "none"  # noqa: E731
    print(f"\nverdict per kind (card): {verdicts}")
    print(f"ROWS split voice between forwards: steady {f('steady')} | voice swapped {f('voice swapped')} | pictures swapped"
          f" {f('pictures swapped')} | new pictures {f('new pictures')} | confirmed: {'yes' if verdicts.get('all changed') else 'no'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
