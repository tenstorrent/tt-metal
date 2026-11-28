"""t973: read the device jobs' results.jsonl of one head and say whether every low-res default cell is proven.
  python3 -I proof973.py <out dir of the head> <proof.json to write>
Proven: a default cell has a served line, and every served line of it has the low-res log line, +0 programs and 0
trace captures; the off cell has a served line and none with a low-res line; no line carries an error. Prints one
line per model and `bad: [...]`; exit 1 when anything is bad. proof.json holds, per model, the load, base, loop and
served lines in brief, and `added_s`: per default cell the seconds of its warm-up requests (the `loop` lines of one
job), the largest over the jobs that ran them (a later job finds the kernels of an earlier one on disk)."""
import glob
import json
import sys

OUT, PROOF = sys.argv[1], sys.argv[2]
CELLS = {"eros": (["eros-b7-6s-4f"], ["eros-b7-10s-4f-off"]), "hyperflow": (["hf-6s-8f", "hf-10s-8f"], [])}
rows = [json.loads(line) for path in sorted(glob.glob(f"{OUT}/*/results.jsonl")) for line in open(path) if line.strip()]
bad = [(r["tag"], r.get("job"), r["error"][:120]) for r in rows if r.get("error")]
proof = {}


def brief(r):
    return {k: r.get(k) for k in ("tag", "job", "wall_s", "programs_added", "capture_calls", "lowres_line", "step_s")}


for model, (cells, off) in CELLS.items():
    mine = [r for r in rows if r["model"] == model]
    served = {tag: [r for r in mine if r["kind"] == "served" and r["tag"] == tag] for tag in cells + off}
    for tag in cells:
        if not served[tag]:
            bad.append((tag, "no served line"))
        bad += [
            (tag, r["job"], r["lowres_line"], r["programs_added"], r["capture_calls"])
            for r in served[tag]
            if not r["lowres_line"] or (r["programs_added"], r["capture_calls"]) != (0, 0)
        ]
    for tag in off:
        if not served[tag]:
            bad.append((tag, "no served line"))
        bad += [(tag, r["job"], "ran low-res") for r in served[tag] if r["lowres_line"]]
    loops = [r for r in mine if r["kind"] == "loop"]
    per_job = {}  # cell -> job -> [seconds, programs added, captures] of its warm-up requests
    for r in loops:
        acc = per_job.setdefault(r["tag"].split(":")[1], {}).setdefault(r["job"], [0.0, 0, 0])
        acc[0] += r["wall_s"]
        acc[1] += r["programs_added"]
        acc[2] += r["capture_calls"]
    proof[model] = {
        "jobs": sorted({r["job"] for r in mine}),
        "load": [{k: r.get(k) for k in ("job", "load_s", "weights", "trace_denoise", "trace_audio")} for r in mine if r["kind"] == "load"],
        "base": [brief(r) for r in mine if r["kind"] == "base"],
        "audio": [{k: r.get(k) for k in ("job", "warm_s", "warm_programs_added", "capture_s", "capture_calls", "programs_added")} for r in mine if r["kind"] == "audio"],
        "loop": [brief(r) for r in loops],
        "served": [brief(r) for tag in cells + off for r in served[tag]],
        "loop_by_job": per_job,
        "added_s": {tag: round(max(v[0] for v in jobs.values()), 1) for tag, jobs in per_job.items()},
    }
    print(model, "jobs", proof[model]["jobs"], "added s", proof[model]["added_s"], "loops", per_job,
          "served", {r["tag"]: (r["wall_s"], r["programs_added"], r["capture_calls"]) for r in proof[model]["served"]})
proof["bad"] = bad
json.dump(proof, open(PROOF, "w"), indent=1)
print("bad:", bad)
sys.exit(1 if bad else 0)
