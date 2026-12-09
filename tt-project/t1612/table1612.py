#!/usr/bin/env python3
"""Task 1612: the picture rows of the clips on tree a29b7b89691c, one line a clip and one mean line per arm and kind.

  table1612.py    reads measure/rows.json (measure1612.py measure), psnr.json (post1612.sh) and the VB lines of vb/*.log

Columns as in TABLE.txt of task 1605: still-pixel flicker text / leaves, background (the arm's swim against the 8-step
as served on the same seed, ratio_mean; line 1.10), sharp f8 (soft against the start picture), luma f24 / f120,
PSNR dB / PCC against the same-noise base arm, VBench subject / background / imaging."""
import json
import re
import statistics
from pathlib import Path

M = Path("/home/smarton/fasth3/data/t1612/measure")


def at(part, frame):
    m = re.search(r"(?:^|\s)%d:(-?[0-9.]+)" % frame, part)
    return float(m.group(1)) if m else None


def main():
    rows = json.loads((M / "rows.json").read_text())
    psnr = json.loads((M / "psnr.json").read_text()) if (M / "psnr.json").exists() else {}
    vb = {}
    for f in sorted((M / "vb").glob("*.log")) if (M / "vb").exists() else []:
        for line in f.read_text().splitlines():
            if line.startswith("VB "):
                vb[f.stem] = json.loads(line[3:])
    fmt = lambda v, p="%.2f": "-" if v is None else p % v
    groups = {}
    for key in sorted(rows):
        r = rows[key]
        parts = [p.strip() for p in r.get("first", {}).get("line", "").split("|")]
        luma = next((p for p in parts if re.match(r"1:-?[0-9.]", p)), "")
        soft = next((p for p in parts if p.startswith("soft")), "")
        bg = (r.get("bg") or [{}])[0]
        p = psnr.get(key, {})
        v = vb.get(r["stem"]) or next((x for s, x in vb.items() if r["stem"] in s or s in r["stem"]), {})
        row = dict(text=r.get("first", {}).get("text"), leaves=r.get("first", {}).get("leaves"), bg=bg.get("ratio_mean"),
                   own=bg.get("ratio_own"), sharp8=at(soft, 8), l24=at(luma, 24), l120=at(luma, 120), psnr=p.get("psnr_mean"),
                   pcc=p.get("pcc"), subj=v.get("subject_consistency"), back=v.get("background_consistency"),
                   img=v.get("imaging_quality"))
        groups.setdefault((r["arm"], r["kind"]), []).append(row)
        print("%-30s flicker %s/%s bg %s (own %s) sharp8 %s luma %s/%s psnr %s pcc %s vb %s/%s/%s" % (
            key, fmt(row["text"]), fmt(row["leaves"]), fmt(row["bg"]), fmt(row["own"]), fmt(row["sharp8"]),
            fmt(row["l24"], "%+.1f"), fmt(row["l120"], "%+.1f"), fmt(row["psnr"], "%.1f"), fmt(row["pcc"], "%.3f"),
            fmt(row["subj"], "%.3f"), fmt(row["back"], "%.3f"), fmt(row["img"], "%.3f")))
    print()
    for (arm, kind), rs in sorted(groups.items(), key=lambda g: (g[0][1], g[0][0])):
        mean = lambda k: (lambda xs: statistics.mean(xs) if xs else None)([r[k] for r in rs if r[k] is not None])
        print("MEAN %-18s %-4s n=%d flicker %s/%s bg %s sharp8 %s luma %s/%s psnr %s pcc %s vb %s/%s/%s" % (
            arm, kind, len(rs), fmt(mean("text")), fmt(mean("leaves")), fmt(mean("bg")), fmt(mean("sharp8")),
            fmt(mean("l24"), "%+.1f"), fmt(mean("l120"), "%+.1f"), fmt(mean("psnr"), "%.1f"), fmt(mean("pcc"), "%.3f"),
            fmt(mean("subj"), "%.3f"), fmt(mean("back"), "%.3f"), fmt(mean("img"), "%.3f")))


if __name__ == "__main__":
    main()
