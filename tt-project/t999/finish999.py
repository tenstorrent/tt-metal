"""t999: the texts after the landing, from the device proof (proof999.py) and the landing's records.
  python3 -I finish999.py under <proof.json>                    exit 0 when all 3 timed 10 s first-and-last-frame clips of the head are under 10 s
  python3 -I finish999.py note <proof.json> <landed sha>        the note to sulphur
  python3 -I finish999.py final <evidence dir> <data folder>    the task's last hand-off (result.json)"""
import json
import os
import sys

mode, src = sys.argv[1:3]
proof = json.load(open(src if mode != "final" else f"{src}/proof.json"))
cells, head, job = proof["cells"], proof["sha"][:12], proof.get("job", "?")
NAMES = {"lx-fl2v-10s": "10 s first-and-last-frame", "lx-i2v-10s": "10 s start-frame", "lx-fl2v-6s": "6 s first-and-last-frame"}
fl = cells["lx-fl2v-10s"]
walls = fl["head"]["walls"]
under_all, under_med = max(walls) < 10.0, fl["head"]["wall"] < 10.0


def line(name):
    b, h = cells[name]["base"], cells[name]["head"]
    return (f"{NAMES[name]}: {b['wall']:.2f} -> {h['wall']:.2f} s (set-up before the first forward {b['before']:.3f} -> "
            f"{h['before']:.3f} s; position embeddings {b['pos'] * 1e3:.0f} -> {h['pos'] * 1e3:.0f} ms)")


if mode == "under":
    sys.exit(0 if under_all else 1)
if mode == "note":
    s = sys.argv[3][:12]
    print(f"Please take {s} (ltx-rt) with your next H3 deploy: nothing to set, no switch. The H3 vision tower now keeps "
          f"its interpolated position embeddings per image grid (the 8 latest grids, 300 MB of host memory at most), so "
          f"an image job stops redoing them on every request. Output is byte-identical (blx04 job {job}, LightX2V 4 "
          f"steps, 1344x768, Sol default: same video and audio with and without the cut, 3 cells x 3 seeds). Clip "
          f"seconds before -> after, median of 3 warm clips: " + "; ".join(line(n) for n in NAMES) + ". The 10 s "
          f"first-and-last-frame clip is {'under' if under_all else 'not yet under'} 10 s with this alone. "
          f"[Authored by AI]")
    sys.exit(0)

ev, kept = src, sys.argv[3]
landed, now = open(f"{ev}/land999.sha").read().strip().split(None, 1)
s, posted = landed[:12], open(f"{ev}/land999.posted").read() if os.path.exists(f"{ev}/land999.posted") else ""
told = "note to sulphur sent" in posted
h, b = fl["head"], fl["base"]
clips = ", ".join(f"{w:.2f}" for w in walls)
if under_all:
    verdict10 = f"The 10 s first-and-last-frame clip is now under 10 s: {h['wall']:.2f} s (clips {clips})."
elif under_med:
    verdict10 = (f"The 10 s first-and-last-frame clip is at the line, not safely under it: median {h['wall']:.2f} s, "
                 f"clips {clips}.")
else:
    verdict10 = f"The 10 s first-and-last-frame clip is still over 10 s: {h['wall']:.2f} s (clips {clips})."
open_cuts = ("LoFi attention matmuls for LightX2V image jobs, about 1.2 s (task 916's record: 10.21 -> 8.98 s on the 10 s "
             "start-frame clip; not landed, its default-on task is queued), the cut that takes this cell under 10 s with room; keyframe VAE encode run beside the host "
             "vision prep and prompt encode, 0.05-0.09 s (estimate, a redesign); both keyframes in one encoder call, "
             "0.01-0.025 s (estimate); request latents drawn on a thread, up to 0.04 s (estimate)")
gap = (f"gap: 10 s first-and-last-frame clip {h['wall']:.2f} s against the 3.7 s target, {h['wall'] - 3.7:.2f} s left. "
       f"Open cuts: {open_cuts}.")
sect = h["sections"]
ssum = sum(sect.values())
reconcile = (f"reconcile: lx-fl2v-10s on the landed code (medians of 3 clips): set-up before the first forward "
             f"{h['before']:.3f} s + 4 forwards {h['fwd']:.3f} s ({h['fwd'] / 4:.3f} s each) + rest {h['rest']:.3f} s "
             f"(host work between forwards, decode, audio) = {h['before'] + h['fwd'] + h['rest']:.3f} s, clip "
             f"{h['wall']:.3f} s. Sections: " + ", ".join(f"{k} {v:.3f}" for k, v in sect.items()) +
             f"; their sum {ssum:.3f} s, so {h['wall'] - ssum:+.3f} s of the clip is outside any timed section.")
conclusion = ("conclusion: clip seconds before -> after, " + "; ".join(line(n) for n in NAMES) + f". {verdict10} "
              f"On ltx-rt as {s}.")
message = (
    f"Landed: {s} is on ltx-rt since {now} (task 999). The vision tower keeps its interpolated position embeddings "
    f"per image grid, so a LightX2V image job no longer redoes them on every request. Same output, byte for byte "
    f"(blx04 job {job} on {head}: same video and audio with and without the cut, 3 cells x 3 seeds), so it is on by "
    f"default with no switch.\n\n"
    f"Clip seconds before -> after (median of 3 warm clips, one model load, every switch unset):\n"
    + "".join(f"- {line(n)}\n" for n in NAMES) +
    f"\n{verdict10}\n\n"
    f"Why the cut is this small: of the extra image set-up (0.60-0.73 s against 0.36 s for a text job), only the "
    f"position embeddings were plain host waste (0.03-0.07 s). The rest is device work (vision tower 0.08 s, keyframe VAE encode 0.12 s) or needs a "
    f"redesign, which this task was told not to start.\n\n"
    f"{gap}\n\n"
    f"Sulphur {'has the commit and the clip times' if told else 'does NOT have the note yet (a follow-up sends it)'}."
)
self_check = (
    "1 find where the time goes: done (prepare_pos_embeds interpolated the position table on every request; task 974's "
    "timers put it at 0.065 s for two keyframes, 0.034 s for one). 2 the cut: done, 59 added lines; the unit test fails "
    "with ltx-rt's vision_qwen3vl.py and passed 5 of 5 on the head. 3 device job: done, blx04 job " + str(job) + " on " +
    head + " through the broker, 600 s limit, one load, both arms, 3 cells, 3 timed clips an arm; the driver fails the job "
    "on any digest difference and on a head clip that interpolates. 4 ttp checks --target origin/ltx-rt passed on " + head +
    " (its rerun of the added test was skipped by the collector, so I ran it by hand); lean review: pass, one note (the "
    "eviction test checks that 8 grids are kept, not that the oldest goes). 5 landed and posted by land999.sh: " +
    "; ".join(posted.split("\n")).strip("; ") + ". Not checked: the commit on sulphur's deployed worker; a served mix of "
    "more than 8 image sizes (the 9th drops the oldest, which then interpolates again as before). Earlier job 240 "
    "failed in 0.4 s on my own script's guard ('no tree snapshot of 31716b321cf': the spec passed an 11-character sha); "
    "no clip ran and the device stayed healthy."
)
follow = [{"title": "FastH3: LightX2V image jobs: run the keyframe VAE encode beside the host vision prep (0.05-0.09 s estimated)",
           "spec": f"Task 999 landed {s} (position embeddings kept; clip times in tt-project/t999/evidence/proof.json). "
                   "Left of the image set-up: the keyframe VAE encode (0.12 s on device) runs after the host vision prep "
                   "and prompt encode instead of beside them; overlapping them is a redesign of the request set-up, "
                   "estimated 0.05-0.09 s a clip, plus 0.01-0.025 s for both keyframes in one encoder call. Small "
                   "against the LoFi matmuls cut for the same cells (about 1.2 s): do it only if that lands and the "
                   "cell still needs it. Same output required; one blx04 broker job as tt-project/t999/run999.sh."}]
if not kept.startswith("removed"):
    follow.append({"title": "FastH3: remove /home/smarton/fasth3/data/t999 and close blx04 ledger entry 6605",
                   "spec": f"Task 999 landed {s}; its data folder was left: {kept}. Remove it and run "
                           "`ttp machines change close 6605`. No device job."})
if not told:
    follow.append({"title": f"FastH3: tell sulphur that {s} (kept position embeddings) is on ltx-rt",
                   "spec": f"Send what `python3 -I tt-project/t999/finish999.py note {ev}/proof.json {landed}` prints "
                           "with `ttp note --to sulphur`."})
print(json.dumps({
    "status": "done", "outcome": "landed", "message": message,
    "summary": f"Landed {s} on ltx-rt at {now}: the Qwen3-VL vision tower keeps its interpolated position embeddings per "
               f"image grid (+59 -7 in 2 files, on by default, no switch). blx04 job {job} on {head}: byte-identical "
               f"output in both arms, 3 cells x 3 seeds.\n{conclusion}\n{reconcile}\n{gap}\n"
               f"background: byte-identical output keeps the cell's existing row: 1.06x over 9 camera-motion pairs.\n"
               f"verdict: same output, landed; {verdict10}\ncells: lx-fl2v-10s, lx-i2v-10s, lx-fl2v-6s\n"
               f"Data folder: {kept}. No gap-table row fits this cut (none recorded). Order o93: "
               + ("receipt filed." if "o93 receipt filed" in posted else "no receipt, the cell is not under 10 s on every clip; progress recorded."),
    "self_check": self_check,
    "cells": list(NAMES),
    "metrics": {"landed": landed, "tested_head": proof["sha"], "job": job,
                "clip_s": {n: {"before": cells[n]["base"]["wall"], "after": cells[n]["head"]["wall"],
                               "setup_before": cells[n]["base"]["before"], "setup_after": cells[n]["head"]["before"],
                               "after_clips": cells[n]["head"]["walls"]} for n in NAMES},
                "fl2v_10s_under_10s": under_all},
    "artifacts": [ev, f"{ev}/proof.json", f"https://github.com/tenstorrent/tt-metal/commit/{landed}"],
    "tried": [{"title": "vision tower keeps its interpolated position embeddings per image grid", "outcome": "kept",
               "result": f"landed {s}; 10 s first-and-last-frame {b['wall']:.2f} -> {h['wall']:.2f} s"},
              {"title": "keyframe VAE encode beside the host vision prep and prompt encode", "outcome": "shelved",
               "result": "0.05-0.09 s estimated; a redesign, not plain waste"},
              {"title": "both keyframes in one encoder call; request latents on a thread; padded position tensors kept",
               "outcome": "shelved", "result": "0.01-0.04 s each, estimated; not plain or below the clip spread"}],
    "followups": follow,
}, indent=1))
