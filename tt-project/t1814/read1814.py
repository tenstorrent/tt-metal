"""t1814: read the device check. Usage: read1814.py [label]  (default wu1)

Prints the warm-up's seconds, each clip's seconds with its stage split and program compiles, and whether its frames and
sound hashes equal the rows of task 1803's measured job (same clip name). Exit 0 only when every clip of the plan is
there and every hash is equal.
"""
import json
import sys
from pathlib import Path

D = Path("/home/smarton/fasth3/data/split-voice-warmup/out1814") / (sys.argv[1] if len(sys.argv) > 1 else "wu1")
REF = Path("/home/smarton/fasth3/data/split-voice/out1803/lh2/results.jsonl")
WANT = [f"ec-manfl-10-f2r2-2p-va-s{s}" for s in (44, 42, 43)] + ["em-manfl-10-f4-eu-s44-w", "em-manfl-10-f4-eu-s44"]
PARTS = (
    "prompt_encode_s",
    "picture_encode_s",
    "denoise_span_s",
    "upscale_s",
    "audio_decode_s",
    "vae_decode_s",
    "rest_s",
)


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


ref = {r["clip"]: r for r in rows(REF)}
for r in rows(D / "setup.jsonl"):
    if r.get("kind") == "warm_split_voice":
        print(f"warm_split_voice: {r['seconds']} s after a load of {r['after_load_s']} s on {r.get('host')}")
got, equal = {}, 0
for r in rows(D / "results.jsonl"):
    got[r["clip"]] = r
    b = ref.get(r["clip"]) or {}
    same = [r.get(k) == b.get(k) and r.get(k) is not None for k in ("frames_sha256", "audio_sha256")]
    equal += all(same)
    s = r.get("sections_s") or {}
    print(f"{r['clip']}: {r['call_s']} s (1803: {b.get('call_s')}), first of process {r.get('first_clip_of_process')}, "
          f"compiles {r.get('program_cache_misses')}, rungs {r.get('buckets_seen')}, load {r.get('load1')}, "
          f"frames {'equal' if same[0] else 'DIFFER'}, sound {'equal' if same[1] else 'DIFFER'}")  # fmt: skip
    print("   " + ", ".join(f"{k[:-2]} {s.get(k)} ({(b.get('sections_s') or {}).get(k)})" for k in PARTS)
          + f", forwards {s.get('forward_s')}")  # fmt: skip
missing = [c for c in WANT if c not in got]
print(f"hashes equal {equal} of {len(got)}; missing {missing or 'none'}")
sys.exit(0 if not missing and equal == len(got) else 1)
