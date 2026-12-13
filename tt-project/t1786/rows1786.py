# t1786: the rows of one cell from the pulled records (results.jsonl of both modes, read/<mode>-s<seed>.json), judged
# by tt-project/t1786/RULE.txt L4-L6. Use: rows1786.py <pictures|video> [--md]
import json
import sys
from pathlib import Path

D = Path("/home/smarton/fasth3/data/ref-cells-erosmax/out")
CELL = sys.argv[1]
SEEDS = (42, 43, 44)


def rows(mode):
    p = D / CELL / mode / "results.jsonl"
    return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []


def read(mode, seed):
    p = D / CELL / "read" / f"{mode}-s{seed}.json"
    return json.loads(p.read_text()) if p.exists() else None


def r3(y, n):
    return y[n] - (y[0] + y[len(y) - 1]) / 2


def spread(v):
    return max(v) - min(v) if v else float("nan")


res = {m: rows(m) for m in ("ref", "fl")}
clip = {m: {r["seed"]: r for r in res[m] if r["kind"] == "clip"} for m in res}
err = {m: [r for r in res[m] if r["kind"] == "error"] for m in res}
out = []
for m in ("ref", "fl"):
    for e in err[m]:
        out.append(f"{m}: ERROR {e['where']}: {e['error'][:300]}")
    c = clip[m]
    if c:
        any_ = next(iter(c.values()))
        out.append(f"{m}: {len(c)} of 3 seeds, frames {sorted({r['frames'] for r in c.values()})}, forwards {sorted({r['forwards'] for r in c.values()})}, "
                   f"seq {any_['seq']}, {any_['lines'][:1]}, wall_s {[c[s]['wall_s'] for s in sorted(c)]}, load1 {[c[s]['load1'] for s in sorted(c)]}")
both = [s for s in SEEDS if s in clip["ref"] and s in clip["fl"]]
if both:
    out.append("R3 (stored Y of frame n less the mean of frames 0 and 242; line 6.0), cell / twin:")
    ok4 = {}
    for n in (8, 24, 120):
        tw = [r3(clip["fl"][s]["y"], n) for s in both]
        sp = spread(tw)
        cells = [r3(clip["ref"][s]["y"], n) for s in both]
        for s, a, b in zip(both, cells, tw):
            ok4[s] = ok4.get(s, True) and abs(a) <= 6.0 and a >= b - sp
        out.append(f"  f{n}: " + ", ".join(f"s{s} {a:+.2f} / {b:+.2f}" for s, a, b in zip(both, cells, tw)) + f"; twins' spread {sp:.2f}")
    out.append(f"  L4 per seed: {ok4}")
    out.append("frame 0 stored Y cell / twin: " + ", ".join(f"s{s} {clip['ref'][s]['y'][0]:.2f} / {clip['fl'][s]['y'][0]:.2f}" for s in both))
rd = {m: {s: read(m, s) for s in SEEDS} for m in ("ref", "fl")}
got = [s for s in SEEDS if rd["ref"][s] and rd["fl"][s]]
if got:
    g = lambda m, s, *k: __import__("functools").reduce(lambda a, b: a[b], k, rd[m][s])  # noqa: E731
    for key, name in (("start_luma", "luma against the start picture (full range, border out)"), ("still_luma", "luma against the start picture on still pixels (clip's range)")):
        out.append(f"{name}, cell / twin:")
        for f in ("0", "8", "24", "120"):
            out.append(f"  f{f}: " + ", ".join(f"s{s} {g('ref', s, key, f):+.2f} / {g('fl', s, key, f):+.2f}" for s in got))
    out.append("last frame against the last picture, luma (full range) and NCC, cell / twin: " + ", ".join(
        f"s{s} {g('ref', s, 'last_luma'):+.2f} ncc {g('ref', s, 'ncc_last'):.3f} / {g('fl', s, 'last_luma'):+.2f} ncc {g('fl', s, 'ncc_last'):.3f}" for s in got))
    out.append("frame 0 against the start picture, NCC, cell / twin: " + ", ".join(f"s{s} {g('ref', s, 'ncc0'):.3f} / {g('fl', s, 'ncc0'):.3f}" for s in got))
    ok5 = {s: True for s in got}
    tw = [g("fl", s, "flicker") for s in got]
    sp = spread(tw)
    for s in got:
        ok5[s] &= g("ref", s, "flicker") <= g("fl", s, "flicker") + sp
    out.append("still-pixel flicker, cell / twin: " + ", ".join(f"s{s} {g('ref', s, 'flicker'):.3f} / {g('fl', s, 'flicker'):.3f}" for s in got) + f"; twins' spread {sp:.3f}")
    out.append("detail against the start picture (1.0 = the picture), cell / twin:")
    for f in ("0", "4", "8", "24"):
        tw = [g("fl", s, "detail", f) for s in got]
        sp = spread(tw)
        for s in got:
            ok5[s] &= g("ref", s, "detail", f) >= g("fl", s, "detail", f) - sp
        out.append(f"  f{f}: " + ", ".join(f"s{s} {g('ref', s, 'detail', f):.3f} / {g('fl', s, 'detail', f):.3f}" for s in got) + f"; twins' spread {sp:.3f}")
    out.append(f"  L5 per seed: {ok5}")
    out.append(f"still share cell / twin: " + ", ".join(f"s{s} {g('ref', s, 'still'):.2f} / {g('fl', s, 'still'):.2f}" for s in got))
print("\n".join(out))
