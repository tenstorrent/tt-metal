#!/usr/bin/env python3
"""t1006: background-stability table from t990/bgstab.py rows (<root>/bg/<arm>-vs-<ref>.jsonl), by the rule of
/home/smarton/fasth3/private/background-stability/TOOL: a pair counts when both cameras move 0.5 px a frame or more
and within 3x of each other; a pairing is outside when its mean ratio_own - 1 is over twice the reference's
seed-to-seed SD/mean, or when the arm keeps under 0.7 of the reference's static_frac (the reference's 0.15 or more).
usage: bgsum1006.py <root>   (prints the table and writes <root>/bgsum.txt and bgsum.json)"""
import json
import statistics
import sys
from pathlib import Path

R = Path(sys.argv[1])
lines, summary = [], {}
for name in ("sol-vs-def", "sol-vs-full", "def-vs-full"):
    f = R / "bg" / f"{name}.jsonl"
    if not f.exists():
        continue
    arm, ref = name.split("-vs-")
    rows = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
    lines.append(f"{arm} against {ref}: swim px a frame (mean; background motion that is not the camera's), camera px a frame, static share")
    lines.append(f"  pair | {ref}: swim cam static | {arm} (own mask): swim cam static | ratio_own  ratio_mean  mask_iou | counts")
    kept = []
    for r in rows:
        if not r.get("valid"):
            lines.append(f"  {r['label']} | not valid: {r.get('why', 'the measure found no static background or no camera motion')}")
            continue
        d, a = r["dense"], r["arm"]
        own = a.get("own", {})
        cd, ca = d["cam_px"], own.get("cam_px", a["cam_px"])
        counts = min(cd, ca) >= 0.5 and max(cd, ca) <= 3 * min(cd, ca) and "ratio_own" in r
        if counts:
            kept.append(r)
        lines.append(f"  {r['label']} | {d['swim_mean']:.3f} {cd:.2f} {d['static_frac']:.2f} | {own.get('swim_mean', float('nan')):.3f} {ca:.2f} "
                     f"{a['static_frac']:.2f} | {r.get('ratio_own', float('nan')):.2f}  {r['ratio_mean']:.2f}  {a['mask_iou']:.2f} | {'yes' if counts else 'no'}")
    s = dict(pairs=len(rows), counted=len(kept))
    if kept:
        ds = [r["dense"]["swim_mean"] for r in kept]
        s.update(ref_swim=statistics.mean(ds), arm_swim=statistics.mean(r["arm"]["own"]["swim_mean"] for r in kept),
                 ratio_own=statistics.mean(r["ratio_own"] for r in kept), ratio_own_max=max(r["ratio_own"] for r in kept),
                 ratio_of_means=statistics.mean(r["arm"]["own"]["swim_mean"] for r in kept) / statistics.mean(ds),
                 ref_sd_over_mean=(statistics.stdev(ds) / statistics.mean(ds)) if len(ds) > 1 else None,
                 static_kept=min(r["arm"]["static_frac"] / r["dense"]["static_frac"] for r in kept if r["dense"]["static_frac"] >= 0.15) if any(r["dense"]["static_frac"] >= 0.15 for r in kept) else None)
        spread = s["ref_sd_over_mean"]
        s["outside"] = bool((spread is not None and s["ratio_own"] - 1 > 2 * spread) or (s["static_kept"] is not None and s["static_kept"] < 0.7))
        lines.append(f"  mean over {len(kept)} counted pairs: {ref} {s['ref_swim']:.3f}, {arm} {s['arm_swim']:.3f} px a frame; mean ratio_own {s['ratio_own']:.2f} "
                     f"(largest {s['ratio_own_max']:.2f}), ratio of the means {s['ratio_of_means']:.2f}; {ref}'s seed-to-seed SD/mean "
                     f"{'-' if spread is None else '%.2f' % spread}; least static share kept {'-' if s['static_kept'] is None else '%.2f' % s['static_kept']}"
                     f" -> {'OUTSIDE: it swims' if s['outside'] else 'inside: stable like ' + ref}")
    else:
        lines.append("  no pair counts")
    summary[name] = s
(R / "bgsum.txt").write_text("\n".join(lines) + "\n")
(R / "bgsum.json").write_text(json.dumps(summary, indent=1))
print("\n".join(lines))
