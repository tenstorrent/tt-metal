# t966 reader: python3 -I read966.py [out dir] [#906's out dir]. Per clip length: set-up old (the padding as one
# window) against new (the head's 64 windows) over the timed clips, the refiner's call time, programs added, full
# frames, identical outputs old against new per prompt, and the outputs against task #906's clips of the same inputs.
# Last line: `verdict: land` (exit 0) or `verdict: do not land: <why>` (exit 1). A difference from #906's clips alone
# does not fail it (the base moved since #906's job): the in-job old arm is the control.
import json
import statistics
import sys
from pathlib import Path

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/smarton/fasth3/data/t966/out")
REF = Path(sys.argv[2] if len(sys.argv) > 2 else "/home/smarton/fasth3/data/t906/out")
bad = []


def med(xs):
    return statistics.median(xs) if xs else float("nan")


def shas(clips, arm, prompt):
    return {(c["video_sha256"], c["audio_sha256"]) for c in clips if c["arm"] == arm and c["prompt"] == prompt}


if not (OUT / "complete").is_file():
    bad.append("no out/complete: a length did not finish")
for frames in (158, 243):
    f = OUT / f"P_{frames}.json"
    if not f.is_file():
        print(f"{frames}: not run")
        bad.append(f"{frames}: not run")
        continue
    doc = json.loads(f.read_text())
    clips = doc["clips"]
    if not doc.get("done"):
        bad.append(f"{frames}: not finished ({len(clips)} clips)")
    setup = {}
    for arm in ("old", "new"):
        t = [c for c in clips if c["arm"] == arm and c["kind"] == "timed"]
        other = [c for c in clips if c["arm"] == arm and c["kind"] == "other"]
        if not t:
            print(f"{frames} {arm}: no timed clip")
            bad.append(f"{frames} {arm}: no timed clip")
            continue
        s = [c["setup_s"] for c in t]
        setup[arm] = med(s)
        step = med([x for c in t for x in c["steps"][1:]])
        wall = med([c["wall_s"] for c in t])
        print(
            f"{frames} {arm}: set-up {med(s):.3f} s ({min(s):.3f}-{max(s):.3f}, {len(s)} clips), refiner call "
            f"{med([c['parts'].get('token_refiner', float('nan')) for c in t]):.3f}, prepare_static_sources "
            f"{med([c['parts'].get('prepare_static_sources', float('nan')) for c in t]):.3f}, later step {step:.3f}, "
            f"wall {wall:.2f} (set-up + {len(t[0]['steps'])} x step + rest {wall - med(s) - len(t[0]['steps']) * step:.2f}), "
            f"windows {t[0]['bounds']}, programs added timed {[c['programs_added'] for c in t]} "
            f"other {[c['programs_added'] for c in other]}, load1 {max(c['host']['load1'] for c in t):.0f}"
        )
        if arm == "new" and any(c["programs_added"] for c in t):
            bad.append(f"{frames} new: a timed clip built programs")
    shapes = {tuple(c["video_shape"]) for c in clips}
    full = shapes == {(frames, 768 * 3 // 2, 1344)}  # yuv420 planes of 1344x768
    print(f"{frames}: video shapes {sorted(shapes)}, full frames {full}")
    if not full:
        bad.append(f"{frames}: video shape {sorted(shapes)}")
    if "old" in setup and "new" in setup:
        print(f"{frames}: set-up {setup['old']:.3f} -> {setup['new']:.3f} s (saves {setup['old'] - setup['new']:.3f} s)")
        if not setup["new"] < setup["old"]:
            bad.append(f"{frames}: set-up is not lower")
    ref = REF / f"P_{frames}.json"
    ref_clips = json.loads(ref.read_text())["clips"] if ref.is_file() else []
    for prompt in "AB":
        old, new = shas(clips, "old", prompt), shas(clips, "new", prompt)
        same = len(new) == 1 and old == new
        was = shas(ref_clips, "new", prompt)
        print(
            f"{frames} prompt {prompt}: identical old against new {same} (distinct outputs old {len(old)}, new {len(new)}); "
            f"equal to #906's clip {(new == was) if was else 'no #906 record'}"
            f" (video {sorted(v[:12] for v, _ in new)} audio {sorted(a[:12] for _, a in new)})"
        )
        if not same:
            bad.append(f"{frames} prompt {prompt}: old and new outputs differ")
print("verdict: " + ("do not land: " + "; ".join(bad) if bad else "land"))
sys.exit(1 if bad else 0)
