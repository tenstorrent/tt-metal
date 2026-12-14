"""t1824: read the measure job. Usage: read1824.py [label]  (default nr1)

Prints one line per clip in the order rendered: seconds of the call, the stage split, the time between the forwards
(span - forwards - upscale), program compiles and the 1-minute host load. Exit 0 when every clip of the plan is there.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
D = Path("/home/smarton/fasth3/data/split-voice-newrefs/out1824") / (sys.argv[1] if len(sys.argv) > 1 else "nr1")
PARTS = ("prompt_encode_s", "picture_encode_s", "denoise_span_s", "forward_s", "upscale_s", "audio_decode_s",
         "vae_decode_s", "rest_s")  # fmt: skip


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


want = []
for line in (HERE / "job.procs").read_text().splitlines():
    if line.strip() and not line.startswith("#"):
        _, _, model, plan = line.split()
        want += [("ec-" if model == "card" else "em-") + t for t in plan.split(",")]
for r in rows(D / "setup.jsonl"):
    if r.get("kind") == "warm_split_voice":
        print(f"warm_split_voice: {r['seconds']} s after a load of {r['after_load_s']} s on {r.get('host')}")
got = {}
for i, r in enumerate(rows(D / "results.jsonl"), 1):
    got[r["clip"]] = r
    s = r.get("stages") or {}
    try:
        between = round(s["denoise_span_s"] - s["forward_s"] - (s.get("upscale_s") or 0), 3)
    except (KeyError, TypeError):
        between = None
    other = {k: v for k, v in s.items() if k not in PARTS and isinstance(v, (int, float))}
    print(f"{i:2d} {r['clip']}: {r.get('call_s')} s, " + ", ".join(f"{k[:-2]} {s.get(k)}" for k in PARTS)
          + f", between {between}, compiles {r.get('program_cache_misses')}, load {r.get('load1')}, "
          f"first {r.get('first_clip_of_process')}" + (f", other {other}" if other else ""))  # fmt: skip
missing = [c for c in want if c not in got]
print(f"rows {len(got)} of {len(want)}; missing {missing or 'none'}")
sys.exit(0 if not missing else 1)
