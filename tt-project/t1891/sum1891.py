"""t1891: one short summary of the fix's device jobs (no device). sum1891.py <tag> [<tag> ...]

Per tag and arm: the rc file, the pipeline row, clips run, frames and sound sha per (voice, seed), the voice encode
seconds of new-voice and kept-row clips, the steady clip's sections, host load. Last line: per place in the sequence whether
every arm of every tag gave the same frames and sound, and per voice whether the direct voice rows (try rows) agree.
"""

import collections
import json
import statistics as st
import sys
from pathlib import Path

Q = Path("/mnt/raid/smarton/fasth3-d30u08/t1891")
frames, sound, tries = collections.defaultdict(dict), collections.defaultdict(dict), collections.defaultdict(dict)


def med(v):
    return round(st.median(v), 3) if v else None


for tag in sys.argv[1:]:
    rc = (Q / "rc" / tag).read_text().strip() if (Q / "rc" / tag).is_file() else "no rc file"
    rows = [json.loads(x) for x in (Q / "out" / tag / "rows.jsonl").read_text().splitlines() if x.strip()]
    arms = []
    for r in rows:
        if r.get("arm") not in arms:
            arms.append(r.get("arm"))
    for arm in arms:
        mine = [r for r in rows if r.get("arm") == arm]
        pipe = next((r for r in mine if r["kind"] == "pipeline"), {})
        clips = [r for r in mine if r["kind"] == "clip" and "sha" in r]
        for c in clips:
            key = f"{c['n']:02d}:{c['voice']}/{c['seed']}"  # by place in the sequence: a clip depends on its place
            frames[key].setdefault(c["sha"], []).append(f"{tag}:{arm}")
            sound[key].setdefault(c["sound_sha"], []).append(f"{tag}:{arm}")
        for t in (r for r in mine if r["kind"] == "try" and "sha" in r):
            tries[t["voice"]].setdefault(t["sha"], []).append(f"{tag}:{arm}")
        timed = [c for c in clips if c.get("timed")]
        new = [c["sections_s"]["vae_encode"] for c in timed if c.get("new")]
        kept = [c["sections_s"]["vae_encode"] for c in timed if not c.get("new")]
        out = {
            "tag": tag,
            "arm": arm,
            "rc": rc,
            "split": pipe.get("audio_t_shard"),
            "mesh": pipe.get("mesh_params"),
            "payload": pipe.get("payload_bytes"),
            "clips": len(clips),
            "timed": len(timed),
            "bad": [r["kind"] for r in mine if r["kind"] in ("hang", "error", "fail", "soft")],
            "new_voice_encode_s": [min(new), med(new), max(new), len(new)] if new else None,
            "kept_row_encode_s": med(kept),
            "wall_s": [min(c["wall_s"] for c in timed), med([c["wall_s"] for c in timed])] if timed else None,
            "sections_median_s": (
                {k: med([c["sections_s"][k] for c in timed if k in c["sections_s"]]) for k in timed[0]["sections_s"]}
                if timed
                else None
            ),
            "load1": [min(c["load1"] for c in clips), max(c["load1"] for c in clips)] if clips else None,
            "tries": [
                sum(1 for r in mine if r["kind"] == "try" and "sha" in r),
                med([r["encode_s"] for r in mine if r["kind"] == "try" and "encode_s" in r]),
            ],
            "end": next((r.get("sums") for r in mine if r["kind"] == "end"), "no end row"),
        }
        print("SUM", json.dumps(out))


def diff(d):
    return {k: {x: sorted(set(w)) for x, w in v.items()} for k, v in sorted(d.items()) if len(v) > 1}


same = {
    "places": len(frames),
    "clips": sum(len(w) for v in frames.values() for w in v.values()),
    "frames_unequal": diff(frames),
    "sound_unequal": diff(sound),
    "voice_rows": {k: (next(iter(v)) if len(v) == 1 else diff({k: v})[k]) for k, v in sorted(tries.items())},
}
print("SAME", json.dumps(same)[:1800])
