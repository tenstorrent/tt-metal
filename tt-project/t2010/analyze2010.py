"""Task 2010: the table of one job's rows. usage: analyze2010.py <rows.jsonl>...  (one file per arm's process)

Per arm (label), over the clips after the process's first: seconds per step from the pipeline's DenoiseStep ends
(a step = one forward + the sampler step), the first step apart (it holds the stage's set-up), the clip's wall time
split in stages, and the reconcile line: per-step x steps + stages = whole clip, residue named.
"""

import json
import statistics as st
import sys


def load(paths):
    arms = {}
    for p in paths:
        for line in open(p):
            r = json.loads(line)
            arms.setdefault(r.get("label"), {"load": None, "clips": []})
            if r.get("row") == "load":
                arms[r["label"]]["load"] = r
            elif r.get("row") == "clip":
                arms[r["label"]]["clips"].append(r)
    return arms


def med(x):
    return st.median(x) if x else float("nan")


def arm_rows(a):
    out = {}
    load, clips = a["load"], a["clips"]
    timed = [c for c in clips if c["n"] > 1]
    later = [se[i] - se[i - 1] for c in timed for se in [c["step_end_s"]] for i in range(1, len(se))]
    first = [c["step_end_s"][0] for c in timed]
    out["mm"] = (load or {}).get("mm")
    out["load_s"] = (load or {}).get("load_s")
    out["dropped_first_clip_s"] = [c["wall_s"] for c in clips if c["n"] == 1]
    out["timed_clips"] = len(timed)
    out["seeds"] = [c["seed"] for c in timed]
    out["steps"] = sorted({len(c["step_end_s"]) for c in timed})
    out["step_s"] = {"median": round(med(later), 3), "min": round(min(later), 3), "max": round(max(later), 3), "n": len(later)} if later else None
    out["first_step_s"] = [round(x, 3) for x in first]
    out["clip_s"] = {"median": round(med([c["wall_s"] for c in timed]), 2), "all": [round(c["wall_s"], 2) for c in timed]}
    secs = {}
    for c in timed:
        for k, v in c["sections_s"].items():
            secs.setdefault(k, []).append(v)
    out["stages_median_s"] = {k: round(med(v), 3) for k, v in secs.items()}
    out["decode_device_s"] = [c.get("decode_device_s") for c in timed]
    out["decode_join_s"] = [c.get("decode_join_s") for c in timed]
    rec = []
    for c in timed:
        se, sec = c["step_end_s"], c["sections_s"]
        steps = sum(se[i] - se[i - 1] for i in range(1, len(se)))
        other = c["wall_s"] - sum(sec.values())
        rec.append({"seed": c["seed"], "first_step": round(se[0], 2), "later_steps": round(steps, 2),
                    "denoise_other": round(sec["denoising"] - se[-1], 2),
                    "stages": {k: round(v, 2) for k, v in sec.items() if k != "denoising"}, "outside_sections": round(other, 2),
                    "sum": round(se[0] + steps + (sec["denoising"] - se[-1]) + sum(v for k, v in sec.items() if k != "denoising") + other, 2),
                    "wall": round(c["wall_s"], 2)})
    out["reconcile"] = rec
    out["aiclk"] = sorted({tuple(c["aiclk"]) for c in clips if c.get("aiclk")})
    out["load1"] = [[c["before"].get("load1"), c.get("load1")] for c in timed]
    out["misses"] = [c.get("misses") for c in timed]
    out["sha"] = {c["seed"]: c["sha"] for c in clips}
    out["breakdown"] = [l for c in timed for l in c.get("log", []) if "denoise breakdown" in l][:4]
    out["sampler"] = sorted({l[:160] for c in timed for l in c.get("log", []) if "sampler:" in l})[:3]
    return out


if __name__ == "__main__":
    arms = load(sys.argv[1:])
    res = {k: arm_rows(v) for k, v in arms.items()}
    for k, v in res.items():
        print("ARM", k, json.dumps(v))
    labs = [k for k in res if res[k]["step_s"]]
    for a in labs:
        for b in labs:
            if a < b:
                d = res[a]["step_s"]["median"] - res[b]["step_s"]["median"]
                print(f"DIFF {a} - {b}: {d:+.3f} s a step (medians), clip {res[a]['clip_s']['median'] - res[b]['clip_s']['median']:+.2f} s")
