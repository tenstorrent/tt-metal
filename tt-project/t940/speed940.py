"""t940: the speed table of one length in a few lines, for `ttp note` (post940.sh posts it once the clips exist).
Run: python3 -I tt-project/t940/speed940.py <frames>     (T940_O: another out folder)
Per job kind: whole clip without and with the cache (mean over the clips that are not a job's first timed clip), the
ratio, the reused steps and the computed step's time. Same records and same left-out clips as sum940.py."""
import json
import os
import sys
from pathlib import Path

mean = lambda v: sum(v) / len(v) if v else float("nan")
frames = int(sys.argv[1])
out = Path(os.environ.get("T940_O") or f"/home/smarton/fasth3/data/t940/out/f{frames}")
rec = {f.stem[4:]: json.loads(f.read_text()) for f in sorted(out.glob("gen_*_s[0-9]_*.json"))}
rows = []
for mode, name in (("t2v", "text"), ("fl2v", "image")):
    cell = {}
    for arm in ("off", "0.06276"):
        r = [v for k, v in rec.items() if k.startswith(mode + "_") and k.endswith("_" + arm) and not v.get("first_in_job")]
        steps = len(r[0]["steps"]) if r else 0
        cell[arm] = dict(n=len(r), wall=mean([v["wall_s"] for v in r]), den=mean([v["sections"].get("denoising", float("nan")) for v in r]),
                         reused=mean([v.get("reused") or 0 for v in r]), step=mean([v.get("computed_step_s") or mean(v["steps"]) for v in r]), steps=steps)
    d, c = cell["off"], cell["0.06276"]
    rows.append(f"{name}: no cache {d['wall']:.2f} s (denoise {d['den']:.2f}, {d['step']:.3f} s/step, n={d['n']}), cache 0.06276 {c['wall']:.2f} s "
                f"(denoise {c['den']:.2f}, reused {c['reused']:.1f} of {c['steps']} steps, n={c['n']}), {d['wall'] / c['wall']:.2f}x")
left = sum(1 for v in rec.values() if v.get("first_in_job"))
print(f"t940 speed, Mystic Full (v1nm, 50 steps, 1344x768) {frames} frames, whole clip, blx04: " + "; ".join(rows)
      + f". {len(rec)} clips, {left} first-in-job clips left out. Quality verdict follows.")
