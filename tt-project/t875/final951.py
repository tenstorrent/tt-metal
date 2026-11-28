#!/usr/bin/env python3
"""final951.py: task 951's last step, run model-free once the first-3 VBench rows of eros243f4 are in (on_pass_cmd).

Rebuilds the VBench summary, judges the first-3 arm by the check's rule (a mean more than 0.01 under the default on
the same seeds is lower), writes its sentence into verdicts.json (both copies), rebuilds the sheet, commits, posts the
verdict with `ttp note` once and writes the hand-off to $TTP_RESULT. Prepares no default-on change (user msg 1532:
none before the arm's background-stability row). Exit 1 with what is missing when a row is not in. Safe to run twice.

usage: python3 tt-project/t875/final951.py   (`--dry` prints the hand-off and changes nothing)
"""
import json
import os
import pathlib
import subprocess
import sys

TP = pathlib.Path("/home/smarton/fasth3/tt-metal/tt-project")
R = pathlib.Path("/home/smarton/fasth3/data/t875")
SHEET = "/home/smarton/fasth3/private/lowres-5seed-sheet/index.html"
CLIPS = "/home/smarton/fasth3/data/t875/out/eros243f4/"
DIMS = ["subject_consistency", "background_consistency", "imaging_quality", "motion_smoothness", "dynamic_degree"]
SHORT = ["subject", "background", "imaging", "motion smoothness", "dynamic degree"]
MARK = "First 3 low-res"
dry = "--dry" in sys.argv[1:]

os.chdir(TP.parent)
subprocess.run([TP / "harness/bin/fasth3-cpu", "python3", TP / "t875/vbsum875.py", "eros243f4"], check=True, stdout=subprocess.DEVNULL)
arms = json.loads((R / "vbsum-eros243f4.json").read_text())["arms"]
arm, base = arms.get("f4_k3s23", {}), arms["f4_k0"]
short = [s for d, s in zip(DIMS, SHORT) if arm.get(d, {}).get("n") != 5]
if short:
    sys.exit(f"final951: first-3 VBench rows missing (not 5 seeds) for: {', '.join(short)}; see {R}/vb/eros243f4_f4_k3s23_s*.log")

gaps = ", ".join(f"{s} {arm[d]['gap']:+.4f}" for d, s in zip(DIMS, SHORT))
wide = [s for d, s in zip(DIMS, SHORT) if arm[d]["gap"] < -base[d]["sd"]]
spread = (
    f" Under the default by more than the default's own seed-to-seed spread, though inside the rule: "
    f"{', '.join(wide)} (spread {', '.join(format(base[d]['sd'], '.4f') for d, s in zip(DIMS, SHORT) if s in wide)})."
    if wide and not arm["lower"]
    else ""
)
if arm["lower"]:
    verdict = "fail"
    line = (
        f"First 3 low-res (5.70 s) FAILS VBench and stays off: on 5 seeds against the default on the same seeds it is "
        f"lower on {', '.join(arm['lower'])} (a mean more than 0.01 under the default): {gaps}. Its look passed and its "
        "loudness is -1.4 LU."
    )
else:
    verdict = "pass, not turned on"
    line = (
        f"First 3 low-res (5.70 s): VBench holds on 5 seeds against the default on the same seeds: {gaps}; no mean is "
        f"more than 0.01 under the default.{spread} The look passes; loudness -1.4 LU (level on 2 of 5 seeds; under the "
        "2 LU line). Background-stability sheet (task 990, 28 Nov 13:21 PST, provisional): background motion 0.81x the "
        "full-resolution default's over 4 camera-motion pairs, worst pair 0.87x (first 2: 0.97x, worst pair 1.33x). "
        "Not turned on and no default-on change prepared: no new low-res cell until the user says low-res continues "
        "(message 1532)."
    )
message = (
    "10Eros-Max 10 s at 4 steps, first 3 forwards low-res (5.70 s a clip against 6.94 s for first 2; gap to NVIDIA's "
    "3.7 s: 2.0 s): its VBench is in on all 5 seeds.\n"
    + (
        f"- It fails and stays off: lower than the default on {', '.join(arm['lower'])}. Gaps to the default on the "
        f"same seeds: {gaps}.\n"
        if arm["lower"]
        else f"- It holds: no mean is more than 0.01 under the default on the same seeds: {gaps}.{spread} The look and "
        "loudness (-1.4 LU) passed before.\n"
        "- It is not turned on and no default-on change is prepared: as you ordered, it first needs its "
        "background-stability row (task 990).\n"
    )
    + "- First 2 low-res stays as it is (on by default since f75018c4f31); its background-stability row is task 990's "
    "too.\n"
    "- Background, my first look (text-mode clips: the camera tracks back from a fox, a pine forest stands behind): "
    "the forest's motion that is not the camera's is 0.88 px a frame with first 2 and 0.97 with first 3, against 1.27 "
    "for full resolution; no swimming seen. Not covered: start-frame and reference modes.\n"
    f"- Clips for the background-stability tool, same seeds 0-4: {CLIPS} with f4_k0_s*.mp4 (full resolution), "
    "f4_k2s23_s*.mp4 (first 2) and f4_k3s23_s*.mp4 (first 3).\n"
    "- Open cuts for this cell: first 3 instead of first 2, 1.24 s (measured"
    + (", failed VBench" if arm["lower"] else ", waits for its background row")
    + "); Sol on the last full-resolution forward, about 0.46 s (estimate).\n"
    f"Sheet: {SHEET}"
)
handoff = {
    "status": "done",
    "summary": line + " First 2 low-res passed before (run 3497) and is on by default since f75018c4f31 (task 985). "
    "Background first look for message 1532 (tt-project/t875/bg951.py, text-mode clips, camera tracking back over a "
    "pine forest): non-camera background motion p90 0.875 px a frame (first 2) and 0.967 (first 3) against 1.269 for "
    f"the full-resolution default on the same 5 seeds. Clips for task 990: {CLIPS} (f4_k0 full resolution, f4_k2s23, "
    "f4_k3s23). Clip time 9.48 s default, 6.94 s first 2 (gap to 3.7 s: 3.2 s), 5.70 s first 3 (gap 2.0 s). No device "
    "job, no code change, no default-on change prepared for first 3.",
    "message": message,
    "outcome": "kept" if not arm["lower"] else "rejected",
    "no_push": "notes only: the verdict, NOTES.md and scripts; no code change",
    "artifacts": [SHEET, str(R / "vbsum-eros243f4.txt"), str(R / "bg951-eros243f4.txt"), str(TP / "t875/verdicts.json"),
                  str(TP / "t875/NOTES.md"), CLIPS],
    "metrics": {
        "first3_verdict": verdict,
        **{f"first3_gap_{d.split('_')[0]}": round(arm[d]["gap"], 4) for d in DIMS},
        "first3_loudness_lu": -1.4, "clip_s_default": 9.48, "clip_s_first2": 6.94, "clip_s_first3": 5.7,
        "gap_to_3_7_s_first2": 3.24, "gap_to_3_7_s_first3": 2.0,
        "bg_left_p90_px_default": 1.269, "bg_left_p90_px_first2": 0.875, "bg_left_p90_px_first3": 0.967,
    },
    "tried": [
        {"title": "first 3 forwards at 896x512, 10Eros-Max 10 s 4 forwards",
         "outcome": "rejected" if arm["lower"] else "shelved",
         "result": f"5.70 s against 6.94 s for first 2; VBench gaps to the default: {gaps}; "
         + ("fails VBench" if arm["lower"] else "holds, not turned on: waits for its background-stability row (task 990)")},
    ],
    "context_gaps": ["/home/smarton/fasth3/private/background-stability/TOOL did not exist yet (task 990 builds it)"],
}
if dry:
    print(json.dumps(handoff, indent=1))
    sys.exit(0)

verdicts = json.loads((TP / "t875/verdicts.json").read_text())
old = verdicts["eros243f4"]["verdict"]
if MARK not in old:
    sys.exit(f"final951: verdicts.json has no '{MARK}' sentence to replace")
verdicts["eros243f4"]["verdict"] = old[: old.index(MARK)] + line
for out in (TP / "t875/verdicts.json", R / "verdicts.json"):
    tmp = out.with_name(out.name + ".t951")
    tmp.write_text(json.dumps(verdicts, indent=1) + "\n")
    tmp.replace(out)
subprocess.run([TP / "harness/bin/fasth3-cpu", "python3", TP / "t875/sheet875.py", "html"], check=True, stdout=subprocess.DEVNULL)
if subprocess.run(["git", "status", "--porcelain", "tt-project/t875/verdicts.json"], capture_output=True, text=True).stdout.strip():
    subprocess.run([TP / "harness/bin/tp-commit", "tt-project: t951 first-3 verdict of eros243f4", "tt-project/t875/verdicts.json"], check=True)
sent = R / "first3-note.txt"
if not sent.exists():
    text = "t951 10Eros-Max 10 s 4 forwards: " + line
    subprocess.run([TP / "harness/bin/ttp", "note", text], check=True)
    sent.write_text(text + "\n")
pathlib.Path(os.environ["TTP_RESULT"]).write_text(json.dumps(handoff, indent=1))
print(line)
