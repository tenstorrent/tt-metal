"""t927 (t774's sum774.py): one table per out folder: e2e, denoise, steps reused, step times, the host's load before
the clip, first-pass PSNR, the clip's own audio and VBench means.
Run: python3 sum927.py <out folder>... Clips are gen_<case>_<arm>.json, arm `off` the uncached one. A clip marked `first` built programs on the way:
it is listed with a `*` and left out of the speed means, and so is a speedup against a `first` dense clip."""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

mean = lambda v: sum(v) / len(v) if v else float("nan")
TIMED = {"wall_s", "denoise_s", "computed_step_s", "reused_step_s", "residue_s", "speedup", "load1"}
for out in map(Path, sys.argv[1:]):
    rec = {f.stem[4:]: json.loads(f.read_text()) for f in sorted(out.glob("gen_*_s[0-9]_*.json"))}
    first = {}
    if (out / "firstpass.txt").exists():
        for line in (out / "firstpass.txt").read_text().splitlines():
            case, arm, *kv = line.split()
            first[f"{case}_{arm}"] = dict(x.split("=") for x in kv)
    arms, vb = defaultdict(lambda: defaultdict(list)), defaultdict(lambda: defaultdict(list))
    print(f"== {out} ({len(rec)} clips)\nclip wall_s denoise_s vae_s reused computed_step_s reused_step_s residue_s speedup load1 psnr lufs peak_db noise_floor_db flat")
    for tag, r in rec.items():
        case, arm = tag.rsplit("_", 1)
        off, den, steps = rec.get(f"{case}_off"), r["sections"].get("denoising"), r["steps"]
        n = r.get("reused") or 0
        comp = r.get("computed_step_s") or mean(steps)
        res = den - comp * (len(steps) - n) - (r.get("reused_step_s") or 0) * n  # denoise time the steps do not explain
        sp = off["wall_s"] / r["wall_s"] if off else float("nan")
        f = first.get(tag, {})
        cold = bool(r.get("first"))
        print(tag + "*" * cold, r["wall_s"], den, r["sections"].get("vae"), f"{n}/{len(steps)}", round(comp, 4), r.get("reused_step_s"), round(res, 2), round(sp, 2), r.get("host", {}).get("load1"), f.get("psnr"), f.get("lufs"), f.get("peak_db"), f.get("noise_floor_db"), f.get("flat"))
        for k, v in (("wall_s", r["wall_s"]), ("denoise_s", den), ("reused_share", n / len(steps)), ("computed_step_s", comp), ("reused_step_s", r.get("reused_step_s")), ("residue_s", res), ("speedup", sp), ("psnr", f.get("psnr")), ("lufs", f.get("lufs")), ("peak_db", f.get("peak_db")), ("flat", f.get("flat")), ("load1", r.get("host", {}).get("load1"))):
            if k in TIMED and (cold or (k == "speedup" and off and off.get("first"))):
                continue
            try:
                arms[arm][k].append(float(v))
            except (TypeError, ValueError):
                pass
        log = out / "vb" / f"{tag}.log"
        m = re.search(r"^VB (\{.*\})$", log.read_text(), re.M) if log.exists() else None
        for k, v in (json.loads(m.group(1)) if m else {}).items():
            for k2, v2 in (v.items() if isinstance(v, dict) else [("", v)]):
                if isinstance(v2, (int, float)):
                    vb[arm][f"{k}{'.' + k2 if k2 else ''}"].append(v2)
    for name, table in (("speed", arms), ("vbench", vb)):
        for arm, cols in sorted(table.items()):
            print(f"{name} {arm}: " + " ".join(f"{k}={mean(v):.4f}[{min(v):.4f},{max(v):.4f}]n{len(v)}" for k, v in cols.items() if v))
