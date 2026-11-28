"""t941: the fixed gate on plan c's results.jsonl (drive_t941.py) before land941.sh lands the two LightX2V defaults.

Exit 0 only when the driver's verdict has no problem, each of the four cells ran Sol-Attn with no Sol variable set
(timed at 10 s, and no timed clip over 10% above task 821's time for its cell), the H3_SOL_ATTN=0 and over-limit
clips ran dense and the two-trace probe ran its Sol clip. Anything else is left to a run to judge.
"""
import json
import sys

rows = [json.loads(line) for line in open(sys.argv[1])]
kind = lambda name: [r for r in rows if r["kind"] == name]
gens = [r for r in kind("gen") if not r["cell"].startswith("probe")]
bad, walls = [], []
verdict, default, probe, l1 = kind("verdict"), kind("default"), kind("probe"), kind("l1")
if not verdict or verdict[-1].get("problems"):
    bad.append(f"verdict: {verdict[-1:]}")
if not default or default[-1].get("limit_frames") != 243:
    bad.append("the default's limit is not 243 frames")
BOUND = {(6, True): 6.05, (6, False): 7.03, (10, True): 10.89, (10, False): 12.34}  # task 821's Sol clip times + 10%
for (seconds, text), bound in BOUND.items():
    name = f"{seconds} s {'text' if text else 'image'}"
    cell = [
        r
        for r in gens
        if r["seconds"] == seconds and ("t2v" in r["cell"]) == text and r.get("sol_env") is None
        and not all(r["dense_flags"])
    ]
    timed = [r["wall_s"] for r in cell if r["timed"]]
    print(name, "default clips:", [(r["cell"], r["timed"], r["wall_s"], r["step_ms"]) for r in cell])
    walls.append(f"{name} {min(timed) if timed else 'untimed'}")
    if not cell:
        bad.append(f"{name}: no clip ran Sol-Attn by default")
    elif seconds == 10 and not timed:
        bad.append(f"{name}: no timed clip")
    elif timed and min(timed) > bound:
        bad.append(f"{name}: {min(timed)} s is over {bound} s")
# With H3_SOL_ATTN=0 no Sol-Attn request is in force, so the per-step dense flag stays False (drive_t941.py expects
# flags=OFF, sol=False there): dense means no request and sparse-position steps at the dense step time.
off = [r for r in gens if r.get("sol_env") == "0"]
speed = kind("speed")
if not off or not all(r["sol_key"] == "None" and r["sol_schedule"] == "None" for r in off):
    bad.append("no H3_SOL_ATTN=0 clip without a Sol-Attn request")
elif not speed or speed[-1]["off_sparse_ms"] < 1.2 * speed[-1]["sol_sparse_ms"]:
    bad.append(f"the H3_SOL_ATTN=0 clip's steps are not at the dense step time: {speed[-1:]}")
over = [r for r in gens if r["frames"] > 243 and r.get("sol_env") is None]
if not over or not all(all(r["dense_flags"]) for r in over):
    bad.append("no dense clip over the limit")
if not probe or probe[-1].get("sol_ok") is not True or probe[-1].get("stopped"):
    bad.append(f"probe: {probe[-1:]}")
print("off clips:", [(r["cell"], r["timed"], r["wall_s"]) for r in off])
print("probe:", probe[-1:])
floor = min((r["largest_contiguous_bytes_free_per_bank"] for r in l1), default=None)
job = (kind("load") or [{}])[-1].get("job")
print(f"SUMMARY job {job}: clip s {', '.join(walls)}; L1 free floor {floor} B over {len(l1)} rows; two-trace probe ran")
print("GATE", "refused: " + "; ".join(bad) if bad else "passed")
sys.exit(1 if bad else 0)
