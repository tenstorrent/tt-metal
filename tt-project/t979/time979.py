#!/usr/bin/env python3
"""t979 speed table from the cells' results.jsonl (fasth3_ab.py's split of a clip, steady clips only).

Per cell and arm: ms a dense and a sparse step (median of each stage's later forwards over the steady clips), the
sparse step against the same cell's dense step, the clip's parts and whole-clip
seconds, with the decode's host-side joining apart (it moves with host load, #866), the clip against dense and against
its own length (4, 6 or 10 s), and the `reconcile:` line: steps x ms a step + the other parts against the measured clip.

  time979.py [--json]   prints the tables (after979.sh keeps them in post/time.txt); --json prints the numbers
  time979.py --ab DIR   writes DIR/<cell>.jsonl for `fasth3_ab.py table`: the first two rows of each process the
                        cell ran in, then the cell's rows, so fasth3_ab.steady() counts as it does over the whole job
"""
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # after979.sh runs it with python -I
import cells979 as C  # noqa: E402
import fasth3_ab as A  # noqa: E402

QUIET_JOIN_S = 0.05  # decode joining on a quiet host (the fl2v and t2v clips that were not slowed)


def arm_rows(steady, cid):
    """steady: fasth3_ab.steady() over every row of the jobs in the order they ran (a job runs its cells in one
    process, so a cell's own file would lose the process's first-two-clips count)."""
    out = {}
    for arm in C.ARMS:
        rs = [r for r in steady if r["arm"] == arm and r["cell"] == cid]
        if not rs:
            continue
        parts = [A.split(r) for r in rs]
        # A one-step stage (Sol's one sparse forward of 4) has no later forward: its only step stands for it.
        stages = [sum((later or [first] for first, later in st), []) for st in zip(*[A.stage_forwards(r) for r in rs])]
        ms = [1000 * statistics.median(s) for s in stages]
        steps = rs[0]["stage_steps"]
        mean = {k: statistics.mean(p[k] for p in parts) for k in parts[0]}
        clip = statistics.mean(r["wall_s"] for r in rs)
        model = sum(n * m for n, m in zip(steps, ms)) / 1000
        rest = {k: v for k, v in mean.items() if k != "forwards"}
        out[arm] = dict(
            clips=len(rs),
            seeds=[r["seed"] for r in rs],
            steps=steps,
            dense_ms=ms[0],
            sparse_ms=ms[1] if len(ms) > 1 else None,
            parts=mean,
            join=[p["decode joining"] for p in parts],
            clip_each=[r["wall_s"] for r in rs],
            clip=clip,
            clip_quiet=clip - mean["decode joining"] + min(mean["decode joining"], QUIET_JOIN_S),
            steps_s=model,
            residue=clip - model - sum(rest.values()),
            load=[r.get("load1") for r in rs],
            kernels=rs[0].get("kernels"),
            jobs=sorted({str(r.get("job")) for r in rs}),
        )
    return out


def text(cell, arms):
    d = arms.get(C.REF)
    out = ["%s (%s), broker job(s) %s" % (cell["id"], cell["title"], ",".join(sorted({j for a in arms.values() for j in a["jobs"]})))]
    out.append("| arm | clips | ms a dense step | ms a sparse step | sparse step against dense | set-up s | decode device s | decode joining s | clip s (each) | clip s, quiet-host joining | against dense | under the clip length |")
    out.append("|" + "---|" * 12)
    length = float(cell["length"].split()[0])
    for arm, a in arms.items():
        sp = a["sparse_ms"]
        ratio = "%.2fx" % (d["dense_ms"] / sp) if sp and d else "-"
        out.append(
            "| %s | %d | %.0f | %s | %s | %.2f | %.2f | %s | %.2f (%s) | %.2f | %s | %s |"
            % (
                arm,
                a["clips"],
                a["dense_ms"],
                "%.0f" % sp if sp else "-",
                ratio,
                a["parts"]["set-up"],
                a["parts"]["decode device"],
                ", ".join("%.2f" % j for j in a["join"]),
                a["clip"],
                ", ".join("%.2f" % c for c in a["clip_each"]),
                a["clip_quiet"],
                "%+.2f s" % (a["clip_quiet"] - d["clip_quiet"]) if d and arm != C.REF else "-",
                "yes" if a["clip_quiet"] < length else "no, %.2f s over %.0f s" % (a["clip_quiet"] - length, length),
            )
        )
    for arm, a in arms.items():
        p = a["parts"]
        steps = " + ".join("%d x %.0f ms" % (n, m) for n, m in zip(a["steps"], [a["dense_ms"], a["sparse_ms"]]) if m)
        rest = " + ".join("%s %.2f" % (k, v) for k, v in p.items() if k != "forwards")
        slow = [(s, j, ld) for s, j, ld in zip(a["seeds"], a["join"], a["load"]) if j > A.SLOW_JOIN_S]
        note = "".join("; seed %s: decode joining %.2f s at host load %s (host loaded, not the arm)" % x for x in slow)
        out.append("reconcile: %s: %s = %.2f s; + %s = %.2f s against the measured clip %.2f s, residue %+.2f s (steps taken at their median)%s" % (arm, steps, a["steps_s"], rest, a["clip"] - a["residue"], a["clip"], a["residue"], note))
    return "\n".join(out)


def ab_files(folder):
    first, mine = {}, {}
    for r in C.records():
        proc = (r.get("job"), r.get("pid"))
        head = first.setdefault(proc, [])
        if len(head) < 2:
            head.append(r)
        mine.setdefault(r["cell"], {}).setdefault(proc, []).append(r)
    Path(folder).mkdir(parents=True, exist_ok=True)
    for cid, procs in mine.items():
        rows = sum(([h for h in first[p] if h["cell"] != cid] + rs for p, rs in procs.items()), [])
        (Path(folder) / f"{cid}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


if __name__ == "__main__":
    if "--ab" in sys.argv:
        sys.exit(ab_files(sys.argv[sys.argv.index("--ab") + 1]))
    res = {}
    steady, by_id = A.steady(C.records()), {c["id"]: c for c in C.cells()}
    for cid in by_id:
        arms = arm_rows(steady, cid)
        if arms:
            res[cid] = arms
    if not res:
        sys.exit("no steady timed clip yet")
    if "--json" in sys.argv:
        print(json.dumps(res, indent=1))
    else:
        print("\n\n".join(text(by_id[c], a) for c, a in res.items()))
