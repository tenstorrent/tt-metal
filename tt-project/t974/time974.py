#!/usr/bin/env python3
"""t974 speed tables from the cells' results.jsonl of test_t974_drive.py (timed clips only; the first clip of a cell,
each arm's warm clip and the split clip are left out and counted in the notes).

Per cell and arm: the clip's wall seconds (each), the time to the end of step 1, the four forwards (step end minus
forward start), the set-up before the first forward, the time between forwards, the time after the last step, and the
`reconcile:` line: forwards + set-up + between + after = whole clip, residue named.
Then the set-up split into the driver's named stages (median seconds over the arm's timed clips; a stage called more
than once in a clip is summed), the image cell beside the text cell of the same length, and the same stages on the
split clip, where the device was synchronized after every stage (queued device work shows in the stage that queued it).

  time974.py [--json]   prints the tables (post974.sh keeps them in post/time.txt); --json prints the numbers
"""
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # post974.sh runs it with python -I
import cells974 as C  # noqa: E402

med = statistics.median


def rows(path):
    out = []
    for line in path.read_text(errors="replace").splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            pass
    return out


def cut(r):
    """One clip's parts in seconds; `before` runs from the call's start to the first forward's start."""
    den = next(v for k, v in r["section_start_s"].items() if "denois" in k)
    fs, se = r["fwd_start_s"], r["step_end_s"]
    n = min(len(fs), len(se))
    steps = [se[i] - fs[i] for i in range(n)]
    between = sum(fs[i + 1] - se[i] for i in range(n - 1))
    after = r["wall_s"] - den - se[n - 1]
    return dict(wall=r["wall_s"], pre=den, preamble=fs[0], before=den + fs[0], steps=steps, between=between,
                after=after, to_step1=den + se[0], load=r.get("load1"), sections=r["sections_s"])


def stages(r, upto):
    """label -> seconds of the driver's stage timers that started before `upto` s (the first forward's start)."""
    got = {}
    for label, start, secs in r.get("parts", []):
        if start < upto:
            got[label] = got.get(label, 0.0) + secs
    return got


def cell_arms(recs):
    out = {}
    for arm in sorted({r["arm"] for r in recs}, key=lambda a: ("dense", "def", "d1", "d2").index(a) if a in ("dense", "def", "d1", "d2") else 9):
        rs = [r for r in recs if r["arm"] == arm and r["kind"] == "timed"]
        if not rs:
            continue
        cs = [cut(r) for r in rs]
        st = [stages(r, c["before"]) for r, c in zip(rs, cs)]
        labels = [k for k in dict.fromkeys(k for s in st for k in s)]
        out[arm] = dict(
            n=len(rs), seeds=[r["seed"] for r in rs], wall=[c["wall"] for c in cs], load=[c["load"] for c in cs],
            flags=rs[0]["dense_flags"], jobs=sorted({str(r.get("job")) for r in rs}),
            **{k: med([c[k] for c in cs]) for k in ("pre", "preamble", "before", "between", "after", "to_step1")},
            steps=[med([c["steps"][i] for c in cs]) for i in range(min(len(c["steps"]) for c in cs))],
            sections={k: med([c["sections"].get(k, 0.0) for c in cs]) for k in cs[0]["sections"]},
            stages={k: med([s.get(k, 0.0) for s in st]) for k in labels},
        )
    return out


def main():
    data, text = {}, []
    for d in sorted(C.OUT.glob("f*_*"), key=lambda p: p.name, reverse=True):
        if not (d / "results.jsonl").exists():
            continue
        recs = rows(d / "results.jsonl")
        arms = cell_arms(recs)
        split = [r for r in recs if r["kind"] == "split"]
        data[d.name] = dict(arms=arms, kinds={k: sum(r["kind"] == k for r in recs) for k in ("first", "warm", "timed", "split")})
        if split:
            c = cut(split[-1])
            data[d.name]["split"] = dict(before=c["before"], stages=stages(split[-1], c["before"]), wall=c["wall"])
        if not arms:
            continue
        text.append(f"{d.name}: {data[d.name]['kinds']} rows, broker job(s) {','.join(sorted({j for a in arms.values() for j in a['jobs']}))}")
        text.append("| arm | dense flags | clips | clip s (each) | host load | to end of step 1 s | set-up before forward 1 s | forwards ms | between forwards s | after last step s |")
        text.append("|---|---|---|---|---|---|---|---|---|---|")
        for arm, a in arms.items():
            text.append("| %s | %s | %d | %s | %s | %.3f | %.3f | %s | %.3f | %.3f |" % (
                arm, "".join("D" if f else "s" for f in a["flags"]), a["n"], ", ".join("%.3f" % w for w in a["wall"]),
                ", ".join("%.0f" % (x or 0) for x in a["load"]), a["to_step1"], a["before"],
                " / ".join("%.0f" % (s * 1000) for s in a["steps"]), a["between"], a["after"]))
        for arm, a in arms.items():
            total = a["before"] + sum(a["steps"]) + a["between"] + a["after"]
            text.append("reconcile: %s %s: set-up %.3f + forwards %.3f + between %.3f + after %.3f = %.3f s against clip %.3f s (median), residue %+.3f s (medians of parts)" % (
                d.name, arm, a["before"], sum(a["steps"]), a["between"], a["after"], total, med(a["wall"]), med(a["wall"]) - total))
        text.append("sections s (median, def): " + ", ".join(f"{k} {v:.3f}" for k, v in arms.get("def", next(iter(arms.values())))["sections"].items()))
        text.append("")
    # the set-up by stage: each image cell beside the text cell of its length
    for name, d in data.items():
        a = d["arms"].get("def")
        if not a:
            continue
        other = data.get(name.rsplit("_", 1)[0] + "_t2v", {}).get("arms", {}).get("def") if not name.endswith("_t2v") else None
        sp = d.get("split")
        text.append(f"{name} def: set-up before forward 1 by stage (s; nested stages overlap their parent, so the column does not add up)")
        text.append("| stage | timed clips (median) |" + (" text job, same length |" if other else "") + (" split clip (device synced after each stage) |" if sp else ""))
        text.append("|---|---|" + ("---|" if other else "") + ("---|" if sp else ""))
        labels = list(dict.fromkeys(list(a["stages"]) + list((other or {}).get("stages", {})) + list((sp or {}).get("stages", {}))))
        for k in labels:
            line = "| %s | %.3f |" % (k, a["stages"].get(k, 0.0))
            if other:
                line += " %.3f |" % other["stages"].get(k, 0.0)
            if sp:
                line += " %.3f |" % sp["stages"].get(k, 0.0)
            text.append(line)
        line = "| whole set-up | %.3f |" % a["before"]
        if other:
            line += " %.3f |" % other["before"]
        if sp:
            line += " %.3f |" % sp["before"]
        text.append(line)
        text.append("")
    if "--json" in sys.argv:
        print(json.dumps(data, indent=1))
    else:
        print("\n".join(text))
    return 0 if data else 1


if __name__ == "__main__":
    sys.exit(main())
