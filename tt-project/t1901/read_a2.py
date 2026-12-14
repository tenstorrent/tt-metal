"""tt-project/t1901/read_a2.py [arm]: compact rows of one arm, and beside arm a1 clip by clip where the clip is the same.

No device, no model: reads out/<arm>/results.jsonl and out/a1/results.jsonl.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
arm = sys.argv[1] if len(sys.argv) > 1 else "a2"


def rows(name):
    p = HERE / "out" / name / "results.jsonl"
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()] if p.exists() else []


def fw(r):
    ends, starts = r["step_end_s"], r["fwd_start_s"]
    return [round(e - s, 2) for s, e in zip(starts, ends)]


def mem(m):
    out = []
    for key in sorted(m or {}):
        v = m[key]
        if isinstance(v, dict):
            out.append(key + ":" + "/".join(str(v.get(k)) for k in ("used_mib", "free_mib", "largest_free_mib") if k in v))
    return " ".join(out)


base = {r["n"]: r for r in rows("a1")}
print("n|kind|tag|seed|tok|rung|new rung|clip s|pre1|text enc|pic enc|forwards|audio|vae|new prog (pre/fwd/after)|loads|frees|trace rel|traces|load1|clk|d clip vs a1|same picture as a1|same sound")
for r in rows(arm):
    w, s = r["watch"], r["sections_s"]
    p = w["programs"]
    b = base.get(r["n"]) if arm != "a1" else None
    same = b is not None and b["seed"] == r["seed"] and b["inputs"] == r["inputs"]
    print(
        "|".join(
            str(x)
            for x in (
                r["n"], r["kind"], r["tag"], r["seed"], r["tokens"], r["seq"][1], r["new_rung"], r["wall_s"],
                round(r["pre1_s"], 2), s.get("encoder"), s.get("vae_encode", "-"), fw(r), s.get("audio"), s.get("vae"),
                f'{p["new"]} ({p["new_before_fwd1"]}/{p["new_per_forward"]}/{p["new_after_forwards"]}) end {p["end"]}',
                [(x.get("what"), x.get("s")) if isinstance(x, dict) else x for x in w["loads"]],
                len(w["frees"]), len(w["trace_releases"]), w["traces_live"],
                f'{r["load1"]}/{r["load1_end"]}', r["aiclk"],
                round(r["wall_s"] - b["wall_s"], 2) if same else "-",
                (r["sha"] == b["sha"]) if same else "-", (r["sound_sha"] == b["sound_sha"]) if same else "-",
            )
        )
    )
    if r["n"] in (0, 2, 12) or w["frees"] or w["trace_releases"]:
        print("   mem before:", mem(w.get("device_mem_before")), "| after:", mem(w.get("device_mem_after")))
        if w["frees"] or w["trace_releases"]:
            print("   frees:", json.dumps(w["frees"])[:400], "trace releases:", json.dumps(w["trace_releases"])[:400])
