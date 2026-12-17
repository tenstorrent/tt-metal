#!/usr/bin/env python3
"""Task 2062: seconds a clip by arm from a job's clips.jsonl (timed clips only), with the stage split.
python3 secs2062.py <clips.jsonl> [arm | arm+arm ...]   (a+b: the blocks a and b as one arm)"""
import json
import statistics as st
import sys


def mean(v):
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else None


# Which of the 8 small and 3 full forwards run dense and which sparse, and the first pass's size: the text of
# drive2062.py's _forwards for this task's arms. The job's own `cell` rows of clips.jsonl replace it when they are there.
SOL = "Sol tau 1.13 every block"
FORWARDS = {
    "srv": "8 + 3 (LCM) as served: 8 small dense at 896x512 + 3 full dense",
    "small03": "8 small dense at 736x416 + 3 full dense",
    "ssmall": "8 small (1-2 dense, 3-8 %s) at 896x512 + 3 full dense" % SOL,
    "scard": "8 small (1-2 dense, 3-8 %s) at 896x512 + 3 full %s" % (SOL, SOL),
    "w73a": "7 small + 3 full, dense",
    "w63a": "6 small + 3 full, dense",
    "w82a": "8 small + 2 full, dense",
    "fast31a": "fast 3 + 1 (Euler): 3 small at 896x512 + 1 full, dense",
    "e41": "4 + 1 (Euler): 4 small at 896x512 + 1 full, dense, colour step and second-pass sound",
    "e51": "5 + 1 (Euler): 5 small at 896x512 + 1 full, dense, colour step and second-pass sound",
    "e31cs": "3 + 1 (Euler) with the colour step and the second-pass sound sent as keys",
}


def fmt(x, n=3):
    return "-" if x is None else f"{x:.{n}f}"


def main(path, arms):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    cells = {r["cell"]: r["forwards"] for r in rows if r.get("row") == "cell" and r.get("forwards")}
    rows = [r for r in rows if r.get("row") == "clip" and r.get("kind") == "timed"]
    by = {}
    join = {a: arg for arg in arms if "+" in arg for a in arg.split("+")}  # srv+srv2: both blocks as one arm
    for r in rows:
        by.setdefault(join.get(r["arm"], r["arm"]), []).append(r)
    for arm, rs in by.items():
        if arms and arm not in arms:
            continue
        small, full = rs[0]["stage_steps"]
        wall = [r["wall_s"] for r in rs]
        d = []
        for r in rs:
            e = r["step_end_s"]
            d.append([e[0]] + [b - a for a, b in zip(e, e[1:])])
        n = min(map(len, d))
        steps = [mean([x[i] for x in d]) for i in range(n)]
        sec = {k: mean([r["sections_s"].get(k) for r in rs]) for k in rs[0]["sections_s"]}
        up = mean([r.get("upscale_s") for r in rs])
        s_steady = mean(steps[1:small]) if small > 1 else None
        f_steady = mean(steps[small + 1 : small + full]) if full > 1 else None
        out = {
            "arm": arm, "forwards": cells.get(arm) or FORWARDS.get(arm.split("+")[0], "?"), "n": len(rs), "recipe": rs[0]["recipe"], "req": rs[0]["req"], "env": rs[0].get("env"),
            "wall_s": round(mean(wall), 3), "wall_sd": round(st.pstdev(wall), 3), "wall_each": wall,
            "sections_s": {k: round(v, 3) for k, v in sec.items() if v is not None},
            "sections_sum": round(sum(v for v in sec.values() if v is not None), 3),
            "steps_s": [round(x, 3) for x in steps],
            "small_steady_s": s_steady and round(s_steady, 3),
            "small_setup_s": round(steps[0] - s_steady, 3) if small and s_steady else None,
            "full_first_s": round(steps[small], 3) if n > small else None,
            "full_steady_s": f_steady and round(f_steady, 3),
            "upscale_s": up and round(up, 3),
            "decode_device_s": mean([r.get("decode_device_s") for r in rs]),
            "decode_join_s": mean([r.get("decode_join_s") for r in rs]),
            "export_s": mean([r.get("export_s") for r in rs]),
            "load1": [r.get("load1", r.get("loadavg_1m")) for r in rs],
            "aiclk": [r.get("aiclk") for r in rs][:2],
            "misses": [sum((r.get("misses") or {}).values()) for r in rs],
            "seeds": [r["seed"] for r in rs],
        }
        print(json.dumps(out))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
