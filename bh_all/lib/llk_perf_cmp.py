# llk_perf_cmp.py <csv_dir> <mathop_regex> <title> <out.md> <out.json>
#
# tt-llk perf A/B: commit 0 (main's kernel + the new test cases, "base") against the branch HEAD ("cur").
# <csv_dir> holds the perf report CSVs as base_<run>.csv and cur_<run>.csv. Rows are keyed by op, formats, Dest
# width, rows per call / vector mode, tile count and marker; each cell is the median over runs, with each side's
# run-to-run range. TILE_LOOP rows are cycles per tile (TILE_LOOP / (tile_cnt x loop_factor)); INIT rows are raw
# cycles. A delta is marked faster / SLOWER only when the two sides' run-to-run ranges separate.
import collections
import csv
import glob
import json
import re
import statistics
import sys
from pathlib import Path

csv_dir, op_re, title, out_md, out_json = sys.argv[1:6]
op_re = re.compile(op_re)
RT = ("MATH_ISOLATE", "L1_TO_L1")
data = collections.defaultdict(lambda: collections.defaultdict(list))
runs = collections.Counter()
for side in ("base", "cur"):
    for f in sorted(glob.glob(f"{csv_dir}/{side}_*.csv")):
        runs[side] += 1
        for r in csv.DictReader(open(f)):
            op = r.get("mathop", "").split(".")[-1]
            if not op_re.fullmatch(op):
                continue
            fmt = r["formats.input_A"] + (f">{r['formats.output']}" if r.get("formats.output", r["formats.input_A"]) != r["formats.input_A"] else "")
            key = (op, fmt, r["dest_acc"].split(".")[-1], r.get("iterations", ""), r.get("vector_mode", "").split(".")[-1],
                   r["tile_cnt"], r["loop_factor"], r["marker"])
            data[key][side].append(r)


def per_tile(key, r, rt):
    n = int(key[5]) * int(key[6]) if key[7] == "TILE_LOOP" else 1
    return float(r[f"mean({rt})"]) / n


rows = {"TILE_LOOP": [], "INIT": []}
missing = []
for key in sorted(data):
    marker = key[7]
    if marker not in rows:
        continue
    sides = data[key]
    if not sides["base"] or not sides["cur"]:
        missing.append(" ".join(key))
        continue
    row = {"op": key[0], "format": key[1], "dest32": key[2], "rows": key[3], "mode": key[4], "tiles": key[5],
           "runs": [len(sides["base"]), len(sides["cur"])]}
    for rt in RT:
        v = {s: [per_tile(key, r, rt) for r in sides[s]] for s in ("base", "cur")}
        b, c = statistics.median(v["base"]), statistics.median(v["cur"])
        sep = "faster" if max(v["cur"]) < min(v["base"]) else "SLOWER" if min(v["cur"]) > max(v["base"]) else ""
        row[rt] = {"base": b, "cur": c, "pct": (c - b) / b * 100 if b else 0.0, "sep": sep,
                   "range": [min(v["base"]), max(v["base"]), min(v["cur"]), max(v["cur"])]}
    rows[marker].append(row)


def cell(x):
    r = x["range"]
    return (f"{x['base']:.1f} -> {x['cur']:.1f} ({x['pct']:+.1f}%{', ' + x['sep'] if x['sep'] else ''}) "
            f"[{r[0]:.1f}-{r[1]:.1f} / {r[2]:.1f}-{r[3]:.1f}]")


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


lines = [f"## {title}", "", f"Runs: {runs['base']} base (commit 0, main's kernel), {runs['cur']} cur (branch HEAD), interleaved.", ""]
for marker, what in (("TILE_LOOP", "cycles per tile"), ("INIT", "init cycles")):
    lines += [f"### {marker} ({what})", "",
              "| Op | Format | 32-bit Dest | Rows | Vector mode | Tiles | Math only (`MATH_ISOLATE`) | End to end (`L1_TO_L1`) | Runs base/cur |",
              "|---|---|---|---|---|---|---|---|---|"]
    for r in rows[marker]:
        lines.append(f"| {r['op']} | {r['format']} | {r['dest32']} | {r['rows']} | {r['mode']} | {r['tiles']} | "
                     f"{cell(r['MATH_ISOLATE'])} | {cell(r['L1_TO_L1'])} | {r['runs'][0]}/{r['runs'][1]} |")
    lines.append("")
tl = rows["TILE_LOOP"]
summary = {
    "title": title, "runs": dict(runs), "missing": missing,
    "tile_loop_rows": len(tl),
    "math_pct_mean": mean([r["MATH_ISOLATE"]["pct"] for r in tl]),
    "l1_pct_mean": mean([r["L1_TO_L1"]["pct"] for r in tl]),
    "init_rows": len(rows["INIT"]),
    "init_math_delta_mean": mean([r["MATH_ISOLATE"]["cur"] - r["MATH_ISOLATE"]["base"] for r in rows["INIT"]]),
    "init_math_pct_mean": mean([r["MATH_ISOLATE"]["pct"] for r in rows["INIT"]]),
    "by_op": {}, "by_format": {}, "rows": rows,
}
for field, name in (("op", "by_op"), ("format", "by_format")):
    groups = collections.defaultdict(list)
    for r in tl:
        groups[r[field]].append(r["MATH_ISOLATE"]["pct"])
    summary[name] = {k: {"n": len(v), "math_pct_mean": mean(v)} for k, v in groups.items()}
lines += ["### Means (plain means of the per-row % changes)", "",
          f"- Math only (`MATH_ISOLATE`) cycles per tile: {summary['math_pct_mean']:+.1f}% over {len(tl)} TILE_LOOP rows",
          f"- End to end (`L1_TO_L1`) cycles per tile: {summary['l1_pct_mean']:+.1f}% over {len(tl)} TILE_LOOP rows",
          f"- Init, math only: {summary['init_math_delta_mean']:+.1f} cycles ({summary['init_math_pct_mean']:+.1f}%) over {len(rows['INIT'])} INIT rows"]
if len(summary["by_op"]) > 1:
    lines.append("- Math only per op: " + ", ".join(f"{k} {v['math_pct_mean']:+.1f}% ({v['n']})" for k, v in summary["by_op"].items()))
if len(summary["by_format"]) > 1:
    lines.append("- Math only per format: " + ", ".join(f"{k} {v['math_pct_mean']:+.1f}% ({v['n']})" for k, v in summary["by_format"].items()))
if missing:
    lines += ["", f"Rows with only one side ({len(missing)}): " + "; ".join(missing)]
lines += ["", "Brackets: run-to-run range, base / cur. faster / SLOWER only where the ranges separate."]
Path(out_md).write_text("\n".join(lines) + "\n")
Path(out_json).write_text(json.dumps(summary, indent=1))
print("\n".join(lines[-8:]))
sys.exit(0 if tl else 1)
