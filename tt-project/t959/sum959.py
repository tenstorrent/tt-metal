#!/usr/bin/env python3
"""t959: the cells of the step cache's first device check, read from the jobs' out folders.

  sum959.py [--write] [--set S]   prints the cells of the out folders out_ab<S>, out_eros<S>, out_c<S> (default S: 2,
                                  the head 89376324b010); --write also saves them as cells<S>.json beside this file

Cells (task #959): e2e-unset (base H3 50-step clip and #889's 10Eros-Max batch, switch unset), bitequal-1e-12 (the
video and audio arrays of the unset clip against MINIMAX_H3_STEP_CACHE=1e-12, same seed, by sha256), reuse-0.08807
and reuse-0.13306 (reused steps against #774's 30-31 and 36 of 49, seconds per clip beside #774's, DRAM free per
bank before DBCache.release()). A clip marked `first` built programs and is no timing sample.
"""
import json
import sys
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent
R = Path("/home/smarton/fasth3/data/t959")
T889 = Path("/home/smarton/fasth3/data/t889/out_58578fbdb7b")  # #889's batch on its own head, same build
P = "t2v_ex1_s0_"
S = sys.argv[sys.argv.index("--set") + 1] if "--set" in sys.argv else "2"
T774 = {"unset": 61.41, "0.08807": 25.27, "0.13306": 18.74}  # s a clip, old engine, blx04 (#774)
EXPECT = {"0.08807": (30, 31), "0.13306": (36, 36)}


def recs(name):
    return {r["tag"]: r for r in (json.loads(f.read_text()) for f in sorted((R / f"out_{name}{S}").glob("gen_*.json")))}


def psnr(a, b):
    if not (a.exists() and b.exists()):
        return None
    x, y = np.load(a), np.load(b)
    if x.shape != y.shape:
        return f"shapes {x.shape} {y.shape}"
    if np.array_equal(x, y):
        return "equal"
    d = x.astype(np.float64) - y.astype(np.float64)
    return round(float(10 * np.log10(255.0**2 / max((d**2).mean(), 1e-12))), 2)


def reconcile(r):
    """first step + computed steps + reused steps = denoise; denoise + the other sections = wall; residue named."""
    steps, sec = r["steps"], r["sections"]
    reused = set((r.get("cache") or {}).get("cached_steps", []))
    comp = [s for i, s in enumerate(steps) if i and i not in reused]
    again = [s for i, s in enumerate(steps) if i in reused]
    den = sec.get("denoising", 0.0)
    other = {k: v for k, v in sec.items() if k != "denoising"}
    out = {
        "first_step_s": steps[0],
        "computed": [len(comp), round(float(np.mean(comp)), 4) if comp else None],
        "reused": [len(again), round(float(np.mean(again)), 4) if again else None],
        "steps_sum_s": round(sum(steps), 3),
        "denoise_s": den,
        "denoise_minus_steps_s": round(den - sum(steps), 3),
        "other_sections_s": other,
        "wall_s": r["wall_s"],
        "wall_minus_sections_s": round(r["wall_s"] - sum(sec.values()), 3),
    }
    return out


def clip(r):
    c = r.get("cache") or {}
    out = {k: r.get(k) for k in ("tag", "arm", "first", "wall_s", "reused", "computed_step_s", "reused_step_s", "log")}
    out["forwards"] = len(r["steps"])
    out["host"] = r.get("host")
    out["video_sha256"], out["audio_sha256"] = r["video"]["sha256"], r["audio"]["sha256"]
    out["dram_before_release"], out["dram_after_release"] = c.get("dram_before_release"), c.get("dram_after_release")
    out["dram_after_clip"] = r.get("dram_after_clip")
    out["largest_diff"] = max(c["diffs"].values()) if c.get("diffs") else None
    out["reconcile"] = reconcile(r)
    return out


def main():
    ab, c = recs("ab"), recs("c")
    cells = {"missing": []}
    get = lambda d, tag: d.get(P + tag) or cells["missing"].append(P + tag)

    off, eps = get(ab, "unset"), get(ab, "1e-12")
    e2e = {"base": clip(off) if off else None}
    es = R / f"out_eros{S}" / "summary.json"
    if es.exists():
        mine, base = json.loads(es.read_text()), json.loads((T889 / "summary.json").read_text())
        e2e["eros"] = {"t959": mine, "t889": base}
        e2e["eros_sub_vs_t889"] = {
            t: psnr(R / f"out_eros{S}" / f"sub_{t}.npy", T889 / f"sub_{t}.npy")
            for t in ("default_s0", "default_s1", "default_s2", "sol_s0", "sol_s1")
        }
    else:
        cells["missing"].append(f"out_eros{S}/summary.json")
    e2e["pass"] = bool(off) and es.exists()
    cells["e2e-unset"] = e2e

    if off and eps:
        same = off["video"]["sha256"] == eps["video"]["sha256"] and off["audio"]["sha256"] == eps["audio"]["sha256"]
        cells["bitequal-1e-12"] = {
            "pass": same,
            "video_equal": off["video"]["sha256"] == eps["video"]["sha256"],
            "audio_equal": off["audio"]["sha256"] == eps["audio"]["sha256"],
            "in_process": eps.get("vs_unset"),
            "reused_at_1e-12": eps.get("reused"),
            "unset": clip(off),
            "1e-12": clip(eps),
        }
    again = get(c, "unset_b")
    if off and again:  # the same clip in another process: is the device run-to-run bit-equal at all?
        cells["unset-across-jobs"] = {
            "video_equal": off["video"]["sha256"] == again["video"]["sha256"],
            "audio_equal": off["audio"]["sha256"] == again["audio"]["sha256"],
        }
    steady_off = again["wall_s"] if again and not again["first"] else None
    cells["unset-steady"] = clip(again) if again else None
    for value in ("0.08807", "0.13306"):
        runs = [r for t in (value, value + "_b") if (r := c.get(P + t))]
        if not runs:
            cells["missing"].append(P + value)
            continue
        lo, hi = EXPECT[value]
        steady = [r["wall_s"] for r in runs if not r["first"]]
        cell = {
            "reused_of_49": [r.get("reused") for r in runs],
            "expected_774": f"{lo}-{hi}" if lo != hi else str(lo),
            "matches_774": all(lo <= (r.get("reused") or -1) <= hi for r in runs),
            "steady_wall_s": steady,
            "unset_steady_wall_s": steady_off,
            "saved_s": round(steady_off - min(steady), 2) if steady and steady_off else None,
            "t774_wall_s": {"unset": T774["unset"], value: T774[value]},
            "psnr_vs_unset_db": psnr(R / f"out_c{S}" / f"sub_{P}{value}.npy", R / f"out_ab{S}" / f"sub_{P}unset.npy"),
            "clips": [clip(r) for r in runs],
        }
        cells[f"reuse-{value}"] = cell
    print(json.dumps(cells, indent=1))
    if "--write" in sys.argv:
        (D / f"cells{S}.json").write_text(json.dumps(cells, indent=1) + "\n")


if __name__ == "__main__":
    main()
