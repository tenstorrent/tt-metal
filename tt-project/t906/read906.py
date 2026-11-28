# t906 reader: python3 -I read906.py [out dir]. Per clip length: set-up old against new over the timed clips, the
# refiner's parts from the synchronized clip, identical outputs old against new per prompt, programs added.
import json
import statistics
import sys
from pathlib import Path

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/smarton/fasth3/data/t906/out")
for frames in (158, 243):
    f = OUT / f"P_{frames}.json"
    if not f.is_file():
        print(f"{frames}: not run")
        continue
    clips = json.loads(f.read_text())["clips"]
    by = lambda arm, kind: [c for c in clips if c["arm"] == arm and c["kind"] == kind]  # noqa: E731
    for arm in ("old", "new"):
        t = by(arm, "timed")
        s = [c["setup_s"] for c in t]
        r = [c["parts"]["token_refiner"][0] for c in t]
        p = [c["parts"]["prepare_static_sources"][0] for c in t]
        step = statistics.median(x for c in t for x in c["steps"][1:])
        print(
            f"{frames} {arm}: set-up {statistics.median(s):.3f} s ({min(s):.3f}-{max(s):.3f}), refiner call "
            f"{statistics.median(r):.3f}, prepare_static_sources {statistics.median(p):.3f}, later step {step:.3f}, "
            f"wall {statistics.median(c['wall_s'] for c in t):.2f}, windows {t[0]['bounds']}, "
            f"programs added timed {[c['programs_added'] for c in t]} other {[c['programs_added'] for c in by(arm, 'other')]}, "
            f"load1 {max(c['host']['load1'] for c in t):.0f}"
        )
        for c in by(arm, "parts"):
            print(f"   parts [call, device wait]: {json.dumps(c['parts'])}")
    for prompt in "AB":
        sha = {arm: {(c["video_sha256"], c["audio_sha256"]) for c in clips if c["arm"] == arm and c["prompt"] == prompt} for arm in ("old", "new")}
        same = len(sha["old"]) == 1 and sha["old"] == sha["new"]
        print(f"{frames} prompt {prompt}: identical old against new {same} (distinct outputs old {len(sha['old'])}, new {len(sha['new'])})")
