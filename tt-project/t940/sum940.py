"""t940: the tables of one length: speed per cell and arm with its reconciliation, first pass, reference fidelity,
motion, VBench means and the served-export audio.
Run: python3 -I tt-project/t940/sum940.py <frames> [...]   (T940_O: another out folder, one length only)
Clips are gen_<mode>_<case>_s<seed>_<arm>.json (mode t2v = text job, fl2v = image job; arm `off` = no cache). A job's
first full clip (first_in_job) is listed and left out of the means. Per clip:
  whole clip = computed step x computed + reused step x reused + denoise rest + other stages + unassigned
where denoise rest is the denoise stage's time its steps do not explain (set-up, the cache's bookkeeping) and
unassigned is the wall time outside every stage."""
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

mean = lambda v: sum(v) / len(v) if v else float("nan")


def kv(path):
    got = {}
    if path.exists():
        for line in path.read_text().splitlines():
            case, arm, *pairs = line.split()
            got[f"{case}_{arm}"] = dict(x.split("=") for x in pairs)
    return got


def main(frames):
    out = Path(os.environ.get("T940_O") or f"/home/smarton/fasth3/data/t940/out/f{frames}")
    rec = {f.stem[4:]: json.loads(f.read_text()) for f in sorted(out.glob("gen_*_s[0-9]_*.json"))}
    first, ref = kv(out / "firstpass.txt"), kv(out / "ref.txt")
    motion = dict(line.split()[1:3] for line in (out / "motion.txt").read_text().splitlines()) if (out / "motion.txt").exists() else {}
    audio = json.loads((out / "audio.json").read_text())["clips"] if (out / "audio.json").exists() else {}
    cols, vb = defaultdict(lambda: defaultdict(list)), defaultdict(lambda: defaultdict(list))
    print(f"== {frames} frames, {out} ({len(rec)} clips)")
    print("clip job first wall_s denoise_s reused computed_step_s reused_step_s setup_s denoise_rest_s other_stages_s unassigned_s load1 speedup psnr first_psnr last_psnr motion_ratio")
    for tag, r in rec.items():
        case, arm = tag.rsplit("_", 1)
        cell = (tag.split("_")[0], arm)
        off, sections, steps = rec.get(f"{case}_off"), r["sections"], r["steps"]
        den, n = sections.get("denoising", float("nan")), r.get("reused") or 0
        comp = r.get("computed_step_s") or mean(steps)
        reused = r.get("reused_step_s") or 0.0
        setup = steps[0] - median(steps[1:]) if arm == "off" and len(steps) > 2 else float("nan")
        rest = den - comp * (len(steps) - n) - reused * n
        other = sum(v for k, v in sections.items() if k != "denoising")
        un = r["wall_s"] - den - other
        sp = off["wall_s"] / r["wall_s"] if off else float("nan")
        f, g = first.get(tag, {}), ref.get(tag, {})
        mo = float(motion[tag]) / float(motion[f"{case}_off"]) if tag in motion and float(motion.get(f"{case}_off", 0)) > 0 else float("nan")
        load = (r.get("host") or {}).get("load1", r.get("load1"))
        print(tag, r.get("job"), int(bool(r.get("first_in_job"))), r["wall_s"], den, f"{n}/{len(steps)}", round(comp, 4), reused, round(setup, 3), round(rest, 2),
              round(other, 2), round(un, 2), load, round(sp, 3), f.get("psnr"), g.get("first_psnr"), g.get("last_psnr"), round(mo, 3))
        a = audio.get(tag, {})
        row = dict(wall_s=r["wall_s"], denoise_s=den, reused=n, computed_step_s=comp, reused_step_s=reused or None, setup_s=setup, denoise_rest_s=rest,
                   other_stages_s=other, unassigned_s=un, psnr=f.get("psnr"), first_psnr=g.get("first_psnr"), last_psnr=g.get("last_psnr"), motion_ratio=mo,
                   export_lufs=a.get("lufs"), export_peak=a.get("peak"), export_clipped=a.get("clipped"), bed_db=a.get("bed_db"), flatness=a.get("flatness"),
                   script_heard=a["hits"] / a["script_words"] if a.get("script_words") else None, wer=a.get("wer"), **{f"stage_{k}": v for k, v in sections.items()})
        if not r.get("first_in_job"):
            row["speedup"] = sp if off and not off.get("first_in_job") else None
        for k, v in row.items():
            if r.get("first_in_job") and (k.endswith("_s") or k.startswith("stage_")):
                continue  # timing of a job's first full clip stays out of the means
            try:
                v = float(v)
            except (TypeError, ValueError):
                continue
            if v == v:
                cols[cell][k].append(v)
        log = out / "vb" / f"{tag}.log"
        m = re.search(r"^VB (\{.*\})$", log.read_text(), re.M) if log.exists() else None
        for k, v in (json.loads(m.group(1)) if m else {}).items():
            for k2, v2 in v.items() if isinstance(v, dict) else [("", v)]:
                if isinstance(v2, (int, float)):
                    vb[cell][f"{k}{'.' + k2 if k2 else ''}"].append(v2)
    for name, table in (("means", cols), ("vbench", vb)):
        for (mode, arm), c in sorted(table.items()):
            print(f"{name} {mode} {arm}: " + " ".join(f"{k}={mean(v):.4f}[{min(v):.4f},{max(v):.4f}]n{len(v)}" for k, v in c.items() if v))


if __name__ == "__main__":
    for frames in sys.argv[1:]:
        main(int(frames))
