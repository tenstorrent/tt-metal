"""t972: VBench of each Sol arm against dense, per cell and dimension, from the logs of vblist972.py's lines.

Per cell, arm and dimension: the mean of dense and of the arm over the seeds both have, the gap (arm minus dense,
paired by seed), dense's seed-to-seed sd and the standard error of the paired gap. The project's rule (task 707's,
as t807/vbsum807.py applies it; every dimension here: higher is better):
  within spread                   : |gap| <= dense's seed sd
  lower / higher                  : |gap| > seed sd and |gap| > 2 x gap se, by the gap's sign
  outside spread, not significant : |gap| > seed sd but |gap| <= 2 x gap se
An arm passes when all four dimensions have a verdict and none is `lower` or `outside spread, not significant` with a
negative gap; one such dimension fails it at once. A dimension with fewer than 2 seeds has no sd and gets no verdict.
Writes <root>/post/vbsum.json (root: /home/smarton/fasth3/data/t972) and prints the table.
Usage: vbsum972.py [--line]
  --line: only one line from the json of the last run (each arm's verdict), for a progress report
"""
import sys

from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cells972 as C  # noqa: E402

RULE = ("within spread: |gap| <= dense's seed sd; lower / higher: beyond it and over 2 x the gap's standard error; "
        "outside spread, not significant: beyond it but not over 2 x the standard error")


def mean(v):
    return sum(v) / len(v)


def sd(v):
    return (sum((x - mean(v)) ** 2 for x in v) / (len(v) - 1)) ** 0.5


def one_line():
    """One line from the json of the last run: per cell, each arm's verdict and the dimensions below dense's spread."""
    import json

    path = C.POST / "vbsum.json"
    cells = json.loads(path.read_text()).get("cells", {}) if path.exists() else {}
    parts = []
    for cid, cell in cells.items():
        arms = []
        for arm, r in cell["arms"].items():
            low = [f"{d} {x['verdict']} {x['gap']:+.4f}" for d, x in r["dims"].items() if x["verdict"] not in (None, "within spread") and x["gap"] < 0]
            word = "pending" if r["vbench_pass"] is None else "pass" if r["vbench_pass"] else "not within spread"
            arms.append(f"{arm} {word} ({r['scored']}/{len(C.DIMS)} scored)" + (f" [{'; '.join(low)}]" if low else ""))
        parts.append(f"{cid}: " + ", ".join(arms))
    print("VBench against dense: " + " | ".join(parts) if parts else "VBench: no table yet")


def main():
    if "--line" in sys.argv:
        return one_line()
    got = C.scores()
    seeds = C.seeds()
    out = dict(rule=RULE, dims=C.DIMS, seeds=list(seeds), cells={})
    for c in C.cells():
        val = lambda arm, s, dim: got.get(C.key(c, arm, s), {}).get(dim)
        dense, arms = {}, {}
        print(f"{c['id']} ({c['title']})")
        print(f"  {'arm':8s} {'dimension':23s} {'n':>2s} {'dense':>7s} {'arm':>7s} {'gap':>8s} {'dense sd':>8s} {'gap se':>7s}  verdict")
        for dim in C.DIMS:
            dv = [val(C.REF, s, dim) for s in seeds if val(C.REF, s, dim) is not None]
            if dv:
                dense[dim] = dict(n=len(dv), mean=mean(dv), sd=sd(dv) if len(dv) > 1 else None)
                spread = f"{dense[dim]['sd']:8.4f}" if len(dv) > 1 else f"{'':8s}"
                print(f"  {C.REF:8s} {dim:23s} {len(dv):2d} {mean(dv):7.4f} {'':7s} {'':8s} {spread}")
        for arm in C.ARMS:
            if arm == C.REF:
                continue
            rows, low = {}, False
            for dim in C.DIMS:
                both = [s for s in seeds if val(arm, s, dim) is not None and val(C.REF, s, dim) is not None]
                if not both:
                    continue
                a, b = [val(arm, s, dim) for s in both], [val(C.REF, s, dim) for s in both]
                gaps = [x - y for x, y in zip(a, b)]
                gap = mean(gaps)
                row = dict(n=len(both), seeds=both, dense=mean(b), arm=mean(a), gap=gap, per_seed=gaps, seed_sd=None, gap_se=None, verdict=None)
                if len(both) > 1 and dense[dim]["sd"] is not None:
                    spread, se = dense[dim]["sd"], sd(gaps) / len(gaps) ** 0.5
                    if abs(gap) <= spread:
                        verdict = "within spread"
                    elif abs(gap) > 2 * se:
                        verdict = "lower" if gap < 0 else "higher"
                    else:
                        verdict = "outside spread, not significant"
                    row.update(seed_sd=spread, gap_se=se, verdict=verdict)
                if row["verdict"] not in (None, "within spread") and gap < 0:
                    low = True
                rows[dim] = row
                tail = f"{row['seed_sd']:8.4f} {row['gap_se']:7.4f}  {row['verdict']}" if row["verdict"] else f"{'':8s} {'':7s}  no verdict: fewer than 2 seeds"
                print(f"  {arm:8s} {dim:23s} {len(both):2d} {mean(b):7.4f} {mean(a):7.4f} {gap:+8.4f} {tail}")
            scored = len(rows)
            whole = scored == len(C.DIMS) and all(r["verdict"] for r in rows.values())
            passed = False if low else True if whole else None  # a dimension below dense's spread settles it early
            arms[arm] = dict(dims=rows, scored=scored, vbench_pass=passed)
            if scored:
                line = "pending: not every dimension has a verdict yet" if passed is None else "pass" if passed else "not within spread"
                print(f"  {arm:8s} {scored} of {len(C.DIMS)} dimensions scored: {line}")
        out["cells"][c["id"]] = dict(dense=dense, arms=arms)
    C.save(C.POST / "vbsum.json", out)


if __name__ == "__main__":
    main()
