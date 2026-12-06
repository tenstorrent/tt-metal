"""Task 1409: the model-free end of the hand-off. Reads rows/motion.txt's numbers from rows/look.json ("O8"), posts the
note `ROWS mystic-h4x motion` once (marker rows/motion.posted) and writes the final hand-off to $TTP_RESULT.
Run by finish1409.sh after motion1409.sh; safe to run twice."""
import datetime
import json
import os
import subprocess
import sys
import zoneinfo
from pathlib import Path

P = Path("/home/smarton/fasth3/private/mystic-h4x")
TP = Path("/home/smarton/fasth3/tt-metal/tt-project")
TTP = str(TP / "harness/bin/ttp")
PST = zoneinfo.ZoneInfo("America/Los_Angeles")

DRY = os.environ.get("T1409_DRY")  # "1,1,1": a dry run with these values: no note, no receipt, no look at the judge's line
look = json.loads((P / "rows/look.json").read_text())
dd = [float(v) for v in DRY.split(",")] if DRY else look["O8"]
assert len(dd) == 3, dd
mean = sum(dd) / 3
o8_holds = mean >= 1.00 - 0.10
o8_word = "holds" if o8_holds else "MISS"
miss = "O1, O3, O4" + ("" if o8_holds else ", O8")
verdict = f"MISS: {miss}; cannot be decided: O2 at frame 120 and O1's tracked-window cell"
judge = [l for l in (P / "rows/orbit.txt").read_text().splitlines() if l.startswith("VERDICT")]
assert DRY or (judge and ("O8" in judge[-1]) == (not o8_holds)), judge  # the judge's own verdict line agrees on O8
dds = ", ".join(f"{v:g}" for v in dd)
end = max((P / f"vb/mys-ex6-10-H4x-s{s}.dd.log").stat().st_mtime for s in (42, 43, 44))
end_pst = datetime.datetime.fromtimestamp(end, PST).strftime("%H:%M PST")
exa = (f"exabox Slurm job 259813 on node bh-glx-110-a08u14 (CPU only, 30-minute batch through fasth3-score --exabox --list), "
       f"started 07:25 PST, results back {end_pst} 12-06, purpose dynamic_degree of H4x's 3 orbit clips; the batch ends itself")
o8_row = (f"O8 dynamic_degree (VBench, raw export) of H4x's 3 orbit clips, seeds 42/43/44: {dds}; mean {mean:.2f}; "
          f"the served request's (task #1405's row): 1, 1, 1; mean 1.00; bar: not lower by more than 0.10: {o8_word}")

note = (f"ROWS mystic-h4x motion: O8 {o8_word}. {o8_row}. The whole verdict by RULE-H4X: {verdict}. "
        f"Record: {exa}. Row file: /home/smarton/fasth3/private/mystic-h4x/rows/motion.txt.")
posted = P / "rows/motion.posted"
if not DRY and not posted.exists():
    subprocess.run([TTP, "note", note], check=True, cwd=TP)
    posted.write_text(note + "\n")
if not DRY and not (P / "rows/receipt.filed").exists():
    r = subprocess.run([TTP, "obligation", "--task", "1409", "receipt", "o497",
                        "task #1409 rows posted and checked: notes ROWS mystic-h4x orbit (" + verdict + "), faces and motion; rows in "
                        "/home/smarton/fasth3/private/mystic-h4x/rows/{orbit.txt,faces.txt,faces-look.txt,motion.txt}, pairs in pairs/orbit-s42.mp4, "
                        "-s43.mp4, -s44.mp4; nothing sent to sulphur and nothing landed, as the spec orders on a MISS"],
                       cwd=TP, capture_output=True, text=True)
    print("receipt rc", r.returncode, (r.stdout + r.stderr).strip()[-300:])
    if r.returncode != 0:
        sys.exit(4)  # no hand-off without the receipt: the wake files it
    (P / "rows/receipt.filed").write_text("filed\n")

D = "/home/smarton/fasth3/private/mystic-h4x"
message = f"""Task #1409: Mystic 4-step start-picture job, two passes (4 small + 3 full Euler, prompt as text alone, arm H4x) against one pass of 4 as served, on a motion scene (orbit around the woman and the yak, 10 s 1344x768, seeds 42/43/44, same noise per seed, ltx-rt https://github.com/tenstorrent/tt-metal/commit/71afe9c2c8b1, blx04 job 306).

Answer: H4x does not hold on the motion scene by the rule written before the clips (RULE-H4X, sha256 634ae0b2ba2f...). {verdict}. So nothing went to sulphur and nothing landed on ltx-rt: the tip stays 71afe9c2c8b1 and serving keeps one pass of 4 for this request. What follows is the coordinator's decision.

Per line, H4x / served, means of the three seeds:
- O1 brightness at frame 120 against the start picture (perframe.py luma, MARGIN=16): whole frame -1.27 / +1.17, so 2.44 lower with the bar at 2.0: MISS (seed 43 alone: -4.6 / +3.9). In the tracked fur window (BOX 780,240,220,300) -12.61 / -35.04, not decidable: by frame 120 the window is no longer on the fur.
- O2 fur detail in that window, as a share of the picture's: frame 8 0.875 / 0.654, frame 24 0.817 / 0.608, both hold and H4x is sharper; frame 120 0.599 / 0.581, not decidable for the same reason.
- O3 flicker (perframe.py): fur window 15.53 / 14.84 (x1.05), whole frame 10.58 / 9.03 (x1.17), bar under x1.03: MISS.
- O4 background kept (bgkept.py kept_min): 0.236 / 0.279, 0.042 lower with the bar at 0.02: MISS. It comes from seed 42 (0.237 / 0.356); seeds 43 and 44 are level (0.229 / 0.243, 0.243 / 0.237). No swimming cell seen.
- O5 motion: x1.11 and x1.08 of served (bar x0.8): holds.
- O6 faces at frames 120, 150, 152, 154, 180: whole in both arms: holds.
- O7 near-copy frames (lossless frames): 0.41% in one H4x clip, 0 in all others: holds.
- {o8_row}.

How firm the misses are: perframe.py's brightness and flicker count only pixels that stay still between frames 8 and 24. On this moving camera that is 14-20% of the frame, and not the same pixels in both arms. Over all pixels H4x is 0.57 grey levels brighter than served at frame 120 (-11.54 / -12.11). H4x moves 11% more, and its flicker per unit of motion is still about 5% higher. So the misses are small and the rule's measures suit a still scene better than an orbit, but the rule was fixed first, so this is a MISS and I landed nothing. On the still hedgehog scene (task #1407) H4x held by wide margins: background kept 0.430 / 0.229, brightness at frame 120 -1.33 / -8.40, fur flicker 1.96 / 2.93.

Seconds a clip (job 306's log): served 9.52 s, H4x 10.57 s, +1.05 s. Served, seed 44: 9.58 = 0.51 before the first forward + 4 forwards 7.49 (2.00, 1.83, 1.83, 1.83) + 1.58 after; H4x: 10.55 = 0.44 + 7 forwards 8.60 (0.81, 0.60, 0.60, 0.60 small; 2.37, 1.81, 1.81 full) + 1.51; 0.07 s unnamed in each. There is no time target for start-picture jobs.

Pairs to look at (served left, H4x right, raw x264 crf 17, frame-difference video under each colour video): {D}/pairs/orbit-s42.mp4, orbit-s43.mp4, orbit-s44.mp4. Every look in this answer is an AI look (mine); no person has looked yet.

Closer-face text job (rows only, market scene, seeds 6/7/8): two passes keep the face in 2 of 3 seeds where one pass garbles the eyes. Seed 8: one pass has both eyes garbled at frame 120 and one at 180; both two-pass arms (4+3 LCM, 4+3 Euler) are whole. Seed 6: one pass garbles both eyes at frame 180; both two-pass arms are whole. Seed 7: all three arms whole, so no case. Mouths are whole everywhere. Faces are about 120-180 px wide (read by eye). Two passes cost about +1.0 s (Euler) to +1.9 s (LCM) a clip. In the alley clips the face is far under 100 px, so they give no row. Crops: {D}/crops/faces-market-s6-6x.png, -s7-6x.png, -s8-6x.png.

Beside it: the Mystic author's own setup (page https://civitai.com/models/2856467?modelVersionId=3416478, as this project's records give it; I did not read the page again in this run) is base H3 pruned int8 + LightX2V v0.1 at 0.75 + Mystic V5 LoRA at 1.0, 12 forwards in one full-size pass, res_multistep, shifts 12 / 3, no start picture. We run the fused v1tm025 file: 4 Euler forwards in one pass as served, or 4 + 3 Euler with text alone in this arm; each of those differences is a served shape or this arm. No TT Console clip of the orbit scene exists (the Console row exists only for the hedgehog head window: 2.39 / 2.45 / 2.31).

Files: rule {D}/RULE-H4X.txt; rows {D}/rows/orbit.txt, faces.txt, faces-look.txt, motion.txt; raw clips {D}/clips/. The tree change is drafted but not committed: tt-project/t1409/draft-prompt-default.patch."""

summary = (f"H4x (Mystic v1tm025, 4 small + 3 full Euler, text alone) was rendered beside one pass of 4 as served on the orbit scene, 3 seeds, same noise, "
           f"in one blx04 job (306, ltx-rt 71afe9c2c8b1). By RULE-H4X (sha256 634ae0b2..., posted before any clip): {verdict}; O5, O6, O7 hold"
           f"{', O8 holds' if o8_holds else ''} (dynamic_degree {dds}). Numbers H4x / served: whole-frame luma at 120 -1.27 / +1.17, flicker x1.047 fur and x1.172 whole frame, "
           f"kept_min 0.236 / 0.279; 10.57 s against 9.52 s a clip (+1.05 s). As the spec orders on a miss: no sulphur note, no commit, no push; the drafted policy row "
           f"is kept as tt-project/t1409/draft-prompt-default.patch. Part F (AI look): two passes keep the eyes on market seeds 8 and 6 where one pass garbles them; seed 7 gives no case.")

res = {
    "status": "done",
    "outcome": "shelved",
    "summary": summary,
    "message": message,
    "no_push": "Part O misses (O1, O3, O4), and the spec orders no note and no commit then; the task branch equals origin/ltx-rt 71afe9c2c8b1",
    "cells": {
        "followups-dropped": "follow-ups 12969 and 12970 dropped at the start of the run",
        "served-shape": "note ROWS mystic-h4x served-shape 07:03 PST: serving github/main ba2d18afce02, Mystic 4-step start picture = one pass of 4 Euler, picture in the prompt",
        "rule-first": "RULE-H4X.txt sha256 634ae0b2ba2f82d381ca872e9ec953231dd86e30b33f3cfc23d83192c02f12e9 in note ROWS mystic-h4x rule before blx04 job 306 was submitted",
        "job": "blx04 job 306, one load of v1tm025, completed exit 0 at 07:22 PST, 17 clips, noise equal per seed",
        "orbit-rows": f"note ROWS mystic-h4x orbit 07:35 PST: {verdict}; rows/orbit.txt",
        "orbit-motion": f"note ROWS mystic-h4x motion: dynamic_degree {dds}, mean {mean:.2f} against 1.00: {o8_word}",
        "faces-rows": "note ROWS mystic-h4x faces 07:37 PST: two passes keep the eyes on seeds 8 and 6 where one pass garbles them; seed 7 no case; rows/faces.txt, rows/faces-look.txt",
        "pairs": "pairs/orbit-s42.mp4, orbit-s43.mp4, orbit-s44.mp4: served left, H4x right, labelled, raw, 1280 px wide",
        "diff-video": "frame minus previous x8 under each colour video in all three pairs (the spec asks for one seed)",
        "hand-off": "this hand-off; outcome in plain words in message",
    },
    "cells_unrunnable": {
        "sulphur-note": "the spec orders no note when a Part O line misses (O1, O3, O4 miss); the coordinator decides",
        "tree-default-commit": "the spec orders no commit when a Part O line misses; the drafted row is tt-project/t1409/draft-prompt-default.patch",
        "cpu-tests": "no commit to test; on the draft the new test row failed on the base policy (1 failed, 57 passed) and 58 passed with the row",
        "head-test": "no head to test: nothing is committed on a miss",
        "landed": "nothing lands on a miss",
    },
    "self_check": ("Rule and its sha256 were posted before the job was submitted; noise digests equal per seed in both arms; every number in the notes was read from rows/orbit.txt, "
                   "rows/faces.txt, meas/track-A.json and meas/bg/*.json; the judge (measure1409.py) prints the verdict line and the finish script asserts it agrees on O8; "
                   "looks are AI looks and are named so; the tracked window was checked by eye and found off the fur at frame 120, so those cells are given as not decidable rather than as holding. "
                   "Draft test: pytest models/tt_dit/tests/models/minimax_h3/test_lowres_steps_minimax_h3.py -k test_only_the_listed_frame_jobs_send_their_prompt_as_text_alone_by_default "
                   "gave 1 failed (job52-True), 57 passed on the base policy and 58 passed with the row; the draft was then reverted (git status clean, HEAD = origin/ltx-rt 71afe9c2c8b1). "
                   "tp-commit --check lists none of mine. Not checked: no person has looked at the pairs; face widths are by-eye estimates."),
    "artifacts": [
        f"{D}/RULE-H4X.txt", f"{D}/rows/orbit.txt", f"{D}/rows/faces.txt", f"{D}/rows/faces-look.txt", f"{D}/rows/look.json", f"{D}/rows/motion.txt",
        f"{D}/pairs/orbit-s42.mp4", f"{D}/pairs/orbit-s43.mp4", f"{D}/pairs/orbit-s44.mp4", f"{D}/crops/", f"{D}/clips/",
        "/home/smarton/fasth3/data/t1409/out/mys/ (lossless clips; machine change ledger entry #7568)",
        "/home/smarton/fasth3/tt-metal/tt-project/t1409/ (drivers, measure1409.py, draft-prompt-default.patch; tt-project commits e07f2ed5f682, 56f9e8131a93 and the last one on fasth3-opt)",
    ],
    "metrics": {
        "verdict": verdict,
        "O1_whole_luma120_h4x_vs_served": "-1.27 / 1.17",
        "O3_flicker_ratio_fur_whole": "1.047 / 1.172",
        "O4_kept_min_h4x_vs_served": "0.2363 / 0.2787",
        "O5_motion_ratio_M2w_M2s": "1.11 / 1.08",
        "O8_dynamic_degree_h4x": dds,
        "seconds_a_clip_served": 9.52, "seconds_a_clip_h4x": 10.57, "seconds_difference": 1.05,
        "exabox_job": exa,
        "blx04_jobs": 1,
    },
    "tried": [
        {"title": "H4x (4 small + 3 full Euler, text alone) on the orbit scene against one pass of 4 as served", "outcome": "shelved",
         "result": f"{verdict}; +1.05 s a clip"},
        {"title": "Part F: two passes on the Mystic closer-face text job", "outcome": "kept",
         "result": "rows only: eyes whole with 4+3 (LCM and Euler) on seeds 8 and 6 where one pass garbles them; +1.0 to +1.9 s a clip"},
    ],
    "context_gaps": [
        "RULE-H4X's brightness and flicker lines use perframe.py, which counts only pixels still between frames 8 and 24: on a moving camera that is 14-20% of the frame, so the spec's measures and its fixed-then-tracked fur window fit a still scene better than the orbit it asked for",
    ],
    "followups": [
        {"title": "Mystic H4x on moving cameras: a rule that fits them, then one more motion scene",
         "kind": "code",
         "spec": ("Task #1409 found H4x (Mystic v1tm025 start-picture job, MINIMAX_H3_LOWRES_STEPS=4, LOWRES_SCALE=2/3, LOWRES_UPSCALE=learned, REFINE_STEPS=3, SAMPLER=euler, PROMPT_KEYFRAMES=0, PROMPT_REUSE=0) "
                  "a MISS on the orbit scene by RULE-H4X (O1 whole-frame luma at 120 -1.27 against +1.17, O3 flicker x1.047 and x1.172, O4 kept_min 0.236 against 0.279), but the rule's luma and flicker count only still pixels "
                  "(14-20% of the frame there) and its fur window left the fur by frame 120. Write a rule for moving-camera scenes before any new clip (all-pixel luma against the start picture inside MARGIN, flicker per unit of motion, "
                  "a subject window tracked with a look at every judged frame, kept_min against the served arm per seed), post its sha256, then render H4x and one pass of 4 as served on a second motion scene, 3 seeds, same noise, one blx04 job "
                  "(drivers: tt-project/t1409/, tree origin/ltx-rt). If every line holds on it: apply tt-project/t1409/draft-prompt-default.patch (rewrite its comment to the true rows), CPU tests, head test, push, and the note to sulphur with the keys. "
                  "If it misses again: close H4x for motion scenes and say so to sulphur. Rows of task #1409: /home/smarton/fasth3/private/mystic-h4x/rows/orbit.txt.")},
        {"title": "Mystic text job: judge two passes as the default where a face is close",
         "kind": "code",
         "spec": ("Task #1409 Part F (rows only, AI look): on the market closer-face text job (10 s 1344x768, seeds 6/7/8) one pass of 4 as served garbles the eyes on seeds 8 (frames 120, 180) and 6 (frame 180); 4 small + 3 full (LCM and Euler) keep them whole; "
                  "cost +1.0 s (Euler) to +1.9 s (LCM) a clip. Write a rule first (face lines on more seeds and a second face scene, a person's or a second model's look, plus the flicker, background, motion and near-copy lines against one pass), "
                  "render through the blx04 broker, and if it holds hand the keys to sulphur and land the tree default. Crops: /home/smarton/fasth3/private/mystic-h4x/crops/faces-market-s*-6x.png; rows: rows/faces.txt, rows/faces-look.txt.")},
    ],
}
out = Path(os.environ["TTP_RESULT"])
tmp = out.with_suffix(".json.new")
tmp.write_text(json.dumps(res, indent=1) + "\n")
tmp.rename(out)
print("T1409_FINISH wrote", out, "verdict:", verdict, "| O8", o8_word, dds)
