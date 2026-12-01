#!/usr/bin/env python3
"""t1098: the speed lines of a job folder for a progress note (speed only, interim, no verdict).

  python3 -I note1098.py <job out folder> [--cells]

One line an arm: the pattern its clips ran, the clip seconds of its counted clips (the driver's device seconds of the
pipeline call, prompt reuse off), seconds per forward, the stages, the decode from kept latents at tile overlap 64
and 32. Then one line a cell (dddd32-<size>, lddd32-<size>): its clip time = the arm's rendered clip time minus the
decode seconds saved on the same latents (decode@64 - decode@32), against the 9.3 s, 7 s and 3.7 s lines; at
1344x768 also 'as a stream clip' (+0.035 s a full-size forward: a real stream clip packs into the 79872 rung).
--cells prints the cells as JSON instead.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

RUNG_S = 0.035  # a full-size forward at 1344x768, our 77824 rung against a stream clip's 79872 (task 1086)


def rows(p):
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def mean(v):
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else float("nan")


def arm_of(name):
    return "-".join(name.split("-")[:2])


def lines_of(s):
    fit = "fits 9.3 s" if s <= 9.3 else f"over 9.3 s by {s - 9.3:.2f} s"
    seven = "under 7 s" if s <= 7.0 else "about 7 s" if s <= 7.2 else f"over 7 s by {s - 7.0:.2f} s"
    return f"{fit}, {seven}, {s - 3.7:.2f} s over the 3.7 s target"


def read(out):
    last = {}
    for r in rows(out / "renders.jsonl"):
        if "render_s" in r and not r.get("warm_up") and not r["name"].startswith("warm_"):
            last[r["name"]] = r  # the last record of a name is the kept one
    arms = defaultdict(list)
    for r in last.values():
        if "error" not in r and r.get("prompt_reuse") == "off":
            arms[arm_of(r["name"])].append(r)
    dec = defaultdict(dict)
    for r in {r["name"]: r for r in rows(out / "results.jsonl")}.values():
        dec[(r["arm"], r["tile_overlap"])][r["latents_of"]] = r
    return arms, dec


def cells(arms, dec):
    out = {}
    for a, rs in arms.items():
        pattern, size = a.split("-")
        d64, d32 = dec.get((a, 64), {}), dec.get((a, 32), {})
        both = [n for n in d64 if n in d32]
        if not both:
            continue
        saved = mean([d64[n]["decode_wall_s"] - d32[n]["decode_wall_s"] for n in both])
        at64 = mean([r["render_s"] for r in rs])
        full = sum(c != "L" for c in rs[0]["pattern_ran"])
        c = {"clips": len(rs), "decoded": len(both), "at64_s": round(at64, 3), "decode64_s": round(mean([d64[n]["decode_wall_s"] for n in both]), 3),
             "decode32_s": round(mean([d32[n]["decode_wall_s"] for n in both]), 3), "overlap_saved_s": round(saved, 3),
             "clip_s": round(at64 - saved, 3), "pattern_ran": sorted({r["pattern_ran"] for r in rs}),
             "flags_ok": all(r.get("flags_ok") for r in rs),
             "dirty": sum(bool(r.get("trace_captures") or r.get("cache_misses")) for r in rs)}  # fmt: skip
        if size == "1344":
            c["as_stream_clip_s"] = round(c["clip_s"] + RUNG_S * full, 3)
        out[f"{pattern}32-{size}"] = c
    return out


CLIPS = (("ca-s6", "alley seed 6"), ("c4-s42", "hedgehog seed 42"), ("c4-s43", "hedgehog seed 43"), ("c1-s42", "owl seed 42"))  # the watched scenes first
ORDER = ("lddd32-1344", "lddd32-1024", "dddd32-1344", "dddd32-1024")


def lead(arms, dec):
    """Lddd + overlap 32 against dddd at overlap 64, a line a size: dense on every forward is what the stream boxes
    serve on Mystic stream clips since 04:41 PST 12-01 (coordinator update 05:52 PST), so dddd is the baseline."""
    out = []
    for size in ("1344", "1024"):
        d = {r["name"].split("-", 2)[2]: r for r in arms.get(f"dddd-{size}", [])}
        low = {r["name"].split("-", 2)[2]: r for r in arms.get(f"lddd-{size}", [])}
        d64, d32 = dec.get((f"lddd-{size}", 64), {}), dec.get((f"lddd-{size}", 32), {})
        per = []
        for k, word in CLIPS:
            n = low[k]["name"] if k in low else None
            if k in d and n in d64 and n in d32:
                per.append((word, low[k]["render_s"] - (d64[n]["decode_wall_s"] - d32[n]["decode_wall_s"]), d[k]["render_s"]))
        if not per:
            out.append(f"INTERIM LEAD {size}x768: no clip pair of Lddd + overlap 32 and dddd yet")
            continue
        a, b = mean([x[1] for x in per]), mean([x[2] for x in per])
        sa, sb = (a + 3 * RUNG_S, b + 4 * RUNG_S) if size == "1344" else (a, b)
        out.append(f"INTERIM LEAD {size}x768: Lddd + overlap 32 {sa:.2f} s a clip against dddd at overlap 64 (the served baseline since 04:41 PST) {sb:.2f} s"
                   + (" (both as a stream clip)" if size == "1344" else "") + f": {sb - sa:.2f} s saved; {lines_of(sa)}; "
                   + ", ".join(f"{w} {x:.2f} against {y:.2f} s" for w, x, y in per) + " (per clip as measured in the driver)")  # fmt: skip
    return out


def main(out, as_json=False):
    arms, dec = read(out)
    cs = cells(arms, dec)
    if as_json:
        print(json.dumps(cs, indent=1))
        return
    lines, arm_lines = lead(arms, dec), []
    for k in sorted(cs, key=lambda k: ORDER.index(k) if k in ORDER else 9):
        c = cs[k]
        s = c.get("as_stream_clip_s", c["clip_s"])
        lines.append(f"INTERIM cell {k}: {c['clip_s']:.2f} s a clip ({c['clips']} clips, @64 {c['at64_s']:.2f} s minus {c['overlap_saved_s']:.2f} s of decode)"
                     + (f", as a stream clip {s:.2f} s" if "as_stream_clip_s" in c else "") + f": {lines_of(s)}")  # fmt: skip
    for a, rs in arms.items():
        n = len(rs[0]["step_s"])
        steps = [mean([r["step_s"][i] for r in rs if len(r["step_s"]) == n]) for i in range(n)]
        sec = {k: mean([r["sections_s"].get(k) for r in rs]) for k in rs[0]["sections_s"]}
        line = (f"{a} ran {'/'.join(sorted({r['pattern_ran'] for r in rs}))}{'' if all(r.get('flags_ok') for r in rs) else ' (FLAGS NOT OK)'}:"
                f" {len(rs)} clips {mean([r['render_s'] for r in rs]):.2f} s"
                f" (forwards {' '.join(f'{x:.2f}' for x in steps)}; " + ", ".join(f"{k} {v:.2f}" for k, v in sec.items()) + ")")  # fmt: skip
        dirty = sum(bool(r.get("trace_captures") or r.get("cache_misses")) for r in rs)
        if dirty:
            line += f"; {dirty} clips with a trace capture or cache miss"
        for o in (64, 32):
            d = dec.get((a, o))
            if d:
                line += f"; decode@{o} {mean([r['decode_wall_s'] for r in d.values()]):.2f} s ({len(d)})"
        arm_lines.append(line)
    lines += arm_lines
    for p in sorted(out.glob("*.unreachable")):
        lines.append(f"not reached: {p.read_text().strip()[:300]}")
    errs = [r["name"] for r in rows(out / "renders.jsonl") if "error" in r]
    if errs:
        lines.append(f"errors: {', '.join(errs[:6])}")
    print(" | ".join(lines) if lines else "no counted clip yet")


if __name__ == "__main__":
    main(Path(sys.argv[1]), "--cells" in sys.argv)
