"""t985: read the device job's results.jsonl of one head and say whether the four cells ran as the change says.
  python3 -I proof985.py <out dir of the head> <proof.json to write>
Proven, on the rows of the last job that served every cell: the default cell (10 s at 4 forwards, variable unset) has
the low-res log line, +0 programs and 0 trace captures on its served request; the off switch, the 6 s cell and the
8-forward cell have a served line with no low-res line; no line carries an error. Prints one line per cell with its
seconds split (prompt encode + forwards + the stages after + what is left over) and `bad: [...]`; exit 1 when
anything is bad. proof.json holds the load, base, audio, loop, warm and served lines in brief and `added_s`, the
seconds of the warm-up requests of the default cell (the `loop` lines)."""
import glob
import json
import sys

OUT, PROOF = sys.argv[1], sys.argv[2]
DEFAULT, FULL = ["eros-10s-4f-unset"], ["eros-10s-4f-off", "eros-6s-4f", "eros-10s-8f"]
rows = [json.loads(line) for path in sorted(glob.glob(f"{OUT}/*/results.jsonl")) for line in open(path) if line.strip()]
jobs = [j for j in dict.fromkeys(r.get("job") for r in rows)
        if {r["tag"] for r in rows if r.get("job") == j and r["kind"] == "served"} >= set(DEFAULT + FULL)]
mine = [r for r in rows if r.get("job") == (jobs[-1] if jobs else rows[-1].get("job") if rows else None)]
bad = [(r["tag"], r.get("job"), r["error"][:120]) for r in rows if r.get("error")]
served = {tag: [r for r in mine if r["kind"] == "served" and r["tag"] == tag] for tag in DEFAULT + FULL}


def brief(r):
    keys = ("tag", "job", "wall_s", "to_denoise_s", "step_s", "sections_s", "programs_added", "capture_calls",
            "lowres_line", "sol_schedule", "env", "load1", "mem_avail_gb")
    return {k: r.get(k) for k in keys}


for tag in DEFAULT + FULL:
    if not served[tag]:
        bad.append((tag, "no served line"))
for tag in DEFAULT:
    bad += [(tag, r["job"], r["lowres_line"], r["programs_added"], r["capture_calls"]) for r in served[tag]
            if not r["lowres_line"] or (r["programs_added"], r["capture_calls"]) != (0, 0)]
for tag in FULL:
    bad += [(tag, r["job"], "ran low-res") for r in served[tag] if r["lowres_line"]]
loops = [r for r in mine if r["kind"] == "loop"]
proof = {
    "job": jobs[-1] if jobs else None,
    "load": [{k: r.get(k) for k in ("job", "load_s", "weights", "transformer_file", "sol_preset", "sol_schedule", "trace_denoise", "trace_audio", "all_default_requests")} for r in mine if r["kind"] == "load"],
    "base": [brief(r) for r in mine if r["kind"] == "base"],
    "audio": [{k: r.get(k) for k in ("job", "warm_s", "warm_programs_added", "capture_s", "capture_calls", "programs_added")} for r in mine if r["kind"] == "audio"],
    "loop": [brief(r) for r in loops],
    "warm": [brief(r) for r in mine if r["kind"] == "warm"],
    "served": [brief(r) for tag in DEFAULT + FULL for r in served[tag]],
    "added_s": round(sum(r["wall_s"] for r in loops), 1),
    "added_programs": sum(r["programs_added"] for r in loops),
    "added_captures": sum(r["capture_calls"] for r in loops),
}
for r in proof["served"]:
    # the prompt encode ends where the denoising section starts; that section holds the forwards and their set-up
    sections = r["sections_s"] or {}
    forwards = round(sum(r["step_s"]), 3)
    stages = {n: v for n, v in sections.items() if n not in ("encoder", "denoising")}
    denoising = sections.get("denoising", forwards)
    left = round(r["wall_s"] - r["to_denoise_s"] - denoising - sum(stages.values()), 3)
    r["split_s"] = {"prompt": r["to_denoise_s"], "forwards": forwards, "after_forwards": round(denoising - forwards, 3),
                    **stages, "left_over": left}
    print(r["tag"], "job", r["job"], "wall", r["wall_s"], "steps", r["step_s"], "split", r["split_s"],
          "programs", r["programs_added"], "captures", r["capture_calls"], "low-res:", r["lowres_line"])
print("job", proof["job"], "warm-up added s", proof["added_s"], "programs", proof["added_programs"], "captures", proof["added_captures"])
proof["bad"] = bad
json.dump(proof, open(PROOF, "w"), indent=1)
print("bad:", bad)
sys.exit(1 if bad else 0)
