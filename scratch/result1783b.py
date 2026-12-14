"""Hand-off of task #1783, run 7087 (state at 16:25 PST 12-13): python -I result1783b.py <out.json>."""
import json
import sys

ROWS = "/home/smarton/fasth3/data/split-voice/rows"
PAIRS = "/home/smarton/fasth3/private/split-voice"
RUN = "/home/smarton/fasth3/tt-metal/tt-project/state/runs/7087"
BRANCH = "ttp/t1783-erosmax-stream-split-recipe-2-small-2-fu"

msg = (
    "task #1783 (ErosMax split recipe with a voice reference): final rows, 16:25 PST 12-13. "
    "10 s clips, 1344x768, seeds 42 / 43 / 44, on yyz2-d30u08.\n\n"
    "Does the voice hold on the split recipe? Not on the file users get today (v1t), in any setting I read. "
    "With the sound taken from the full forwards (the new lever) its likeness is 0.31 / 0.56 / 0.38 on the man scene "
    "and 0.53 / 0.50 / 0.44 on the second scene, against the 0.68 line. More forwards do not fix it: in one pass the "
    "served file reads 0.72 / 0.53 / 0.62 at 6 forwards (13.56 s) and 0.63 / 0.51 / 0.64 at 8 forwards (17.49 s). "
    "It is the file, not the number of forwards.\n\n"
    "Fastest setting that holds the voice: the card file (10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix) at 2 small + 2 "
    "full with the sound taken from the full forwards: 8.14 s for the 10 s clip, 0.14 s over the 8.0 s target. "
    "Likeness 0.77 / 0.78 / 0.78 on the man scene (3 of 3) and 0.75 / 0.72 / 0.665 on the second scene (2 of 3, seed "
    "44 under the line by 0.015). Before this lever the fastest was the card file at 3 + 2, 8.81 s. Card 3 + 2 with "
    "the lever: 8.87 s, 0.78 / 0.81 / 0.78 and 0.69 / 0.70 / 0.67 (seed 44 under by 0.010).\n\n"
    "Sound quality: every clip speaks the whole line. On the man scene, where the line ends at about 4.5 s, the sound "
    "from the full forwards goes on speaking made-up words to about 9.5 s. One-pass clips do the same on 2 of 3 "
    "seeds; the first pass's sound stops at the line. The new sound is 0.7-5.1 LU quieter than the first pass's sound "
    "and never clips (peak 0.63-0.91 against about 1.0).\n\n"
    "Picture: the lever does not change it (9 of 9 clips are frame for frame the clips of the earlier jobs).\n\n"
    "Nothing is pushed: my rule's voice line misses on the served file. The change (commit 3eac3ce13fc9 on the task "
    "branch, not pushed; 183 CPU tests pass) is a proposal, with pairs and wavs in " + PAIRS + "/sv5 and sv6. "
    "Using it means serving the card file on voice clips, which is the serving project's and your call.\n\n"
    "Not read: the served file's 2 + 2 seconds with the lever on a calm host (8.40-8.70 s at host load 54-60; its "
    "forwards differ by 0.08 s from the clip without the lever, 8.04 s); the loudness of the one-pass 6 and 8 clips "
    "(the scoring host is on hold until 23:30 PST); a one-pass clip on the second scene."
)

summary = (
    "The 15:10 PST order is finished: the full-sound lever (commit 3eac3ce13fc9: on a job with a voice reference the "
    "split recipe's full forwards return their own sound rows as the clip's sound; picture unchanged) with its CPU "
    "test (183 passed), job 5 (the lever on the served and the card file at 2 + 2 and card 3 + 2, two scenes) and "
    "job 6 (the served file in one pass at 6 and 8 forwards). "
    "Voice likeness (line 0.68 on 3 of 3): served 2 + 2 with the lever 0 of 3 on both scenes (0.312 / 0.563 / 0.376 "
    "and 0.529 / 0.497 / 0.442); served one pass 6 and 8: 1 of 3 and 0 of 3 at 13.56 s and 17.49 s; card 2 + 2 with "
    "the lever 3 of 3 on the man scene (0.769 / 0.781 / 0.784) at 8.14 s and 2 of 3 on the second scene (0.748 / "
    "0.722 / 0.665) at 8.25 s; card 3 + 2 with the lever 3 of 3 and 2 of 3 at 8.87 s. The lever itself costs at most "
    "0.06-0.09 s. "
    "verdict: by RULE-1783-fullsound.txt line 9 (voice) misses on the served file, so nothing is pushed and the rows, "
    "pairs and wavs are a proposal; by the letter line 11 (speech after the line: made-up words to about 9.5 s on "
    "the man scene, as one pass does on 2 of 3 seeds) and line 12 (0.7-5.1 LU quieter than the first pass's sound, "
    "toward one pass) miss too; line 10 (seconds) is unreadable on the served file (host load 54-60); line 13 "
    "(picture twin) holds on 9 of 9. "
    "background: the picture is the bit-exact twin of jobs 3 and 4 (same frames hash on 9 of 9 man-scene clips), so "
    "their read stands: against dense full-resolution steps (one pass) on the same seeds, still camera on both "
    "(0.009-0.010 px a frame), the split better on every line, no cell swims; the second scene has no one-pass clip, "
    "so no such read. "
    "gap: 10 s clip against 8.0 s: card 2 + 2 with a voice and the lever 8.14 s, +0.14 s; open cut: the voice's own "
    "cost on the split, 0.33-0.43 s against plain 2 + 2 (7.71 s), measured; the gap left with it closed: none. "
    "reconcile: card 2 + 2: forwards 5.29 (2 x 0.74 small + 2 x 1.91 full) + prompt 0.36 + pictures and reference "
    "0.02 + upscale 0.29 + between 0.54 + decodes 1.55 + rest 0.09 = 8.15 s against 8.14 s, residue 0.01 s. "
    "Notes sent: ROWS split + voice full-sound, FASTEST voice-holding, LOAD d30u08 (rows above load 48 marked: the "
    "served 2 + 2 with the lever, 8.70 and 8.40 s at load 60 and 54; not taken again, both job counts were used), "
    "the reply to sulphur's note 60850f3720b69997 (our note 87b1123a82214691) and SENT sulphur scorer paths. "
    "The updates for orders o879 and o885 are for tasks 1791-1795 and changed nothing here. No ttp notify was sent. "
    "ttp checks passed on 6ee80e593523 and the ponytail lane passed on it with two notes to handle before a landing. "
    "Ledger entries #10016 and #10068 on yyz2-d30u08 (the staged trees) stay open with their end dates: a follow-up "
    "job reuses #10068. Progress recorded on o874. Luma lines are read on raw clips; the serving host corrects them "
    "for users."
)

res = {
    "status": "done",
    "summary": summary,
    "message": msg,
    "no_push": "rule line 9 (voice likeness 0.68 on 3 of 3) misses on the served file with the full-sound lever: by "
    "the order a miss comes as a proposal and nothing is pushed; the branch also holds notes and drivers",
    "outcome": "shelved",
    "artifacts": [
        ROWS + "/SECONDS-sv5.md",
        ROWS + "/LIKENESS-sv5.md",
        ROWS + "/sound5.json",
        PAIRS + "/sv5",
        PAIRS + "/sv6",
        "/home/smarton/fasth3/data/split-voice/RULE-1783-fullsound.txt",
        RUN + "/checks.log",
        RUN + "/ponytail.json",
        "branch "
        + BRANCH
        + ": code af29dda7adec, 264031bf5552, 6555128dbd4f, 3eac3ce13fc9; notes and drivers on the same branch",
    ],
    "metrics": {
        "seconds_served_2p2_voice_first_pass_sound": 8.04,
        "seconds_served_2p2_voice_fullsound_man_load60": 8.70,
        "seconds_served_2p2_voice_fullsound_woman_load54": 8.40,
        "seconds_card_2p2_voice_fullsound_man": 8.14,
        "seconds_card_2p2_voice_fullsound_woman": 8.25,
        "seconds_card_3p2_voice_fullsound": "8.87 man, 8.86 woman",
        "seconds_served_onepass_6": 13.56,
        "seconds_served_onepass_8": 17.49,
        "seconds_served_onepass_4": 9.83,
        "seconds_split_plain": 7.71,
        "likeness_served_2p2_fullsound": "man 0.312 / 0.563 / 0.376; woman 0.529 / 0.497 / 0.442 (0 of 3)",
        "likeness_card_2p2_fullsound": "man 0.769 / 0.781 / 0.784 (3 of 3); woman 0.748 / 0.722 / 0.665 (2 of 3)",
        "likeness_card_3p2_fullsound": "man 0.784 / 0.810 / 0.775 (3 of 3); woman 0.692 / 0.702 / 0.670 (2 of 3)",
        "likeness_served_onepass_6": "0.723 / 0.532 / 0.620 (1 of 3)",
        "likeness_served_onepass_8": "0.630 / 0.508 / 0.638 (0 of 3)",
        "lever_cost_s": "0.06-0.09",
        "gap_to_8_0_s_fastest_voice_holding": 0.14,
        "cpu_tests": "183 passed",
        "added_lines_models_vs_ltx_rt": 273,
        "device_jobs_this_run": 2,
    },
    "cells": {
        "first-note": "sent about 13:00 PST: lifting the check alone is not enough; one change of about 60 code "
        "lines plus a CPU test",
        "cpu-test": "183 passed (test_lowres_steps_minimax_h3.py and test_decode_order_minimax_h3.py), the "
        "full-sound test among them",
        "seconds-split-voice": "served file: 8.04 s with the first pass's sound; with full-sound 8.70 s man and "
        "8.40 s woman at host load 60 and 54 (marked); card file with full-sound 8.14 s man, 8.25 s woman",
        "seconds-split-plain": "7.72 / 7.73 / 7.69 s (mean 7.71)",
        "seconds-onepass-voice": "served: 4 forwards 9.83 s, 6 forwards 13.56 s, 8 forwards 17.49 s; card 6 "
        "forwards 13.63 s",
        "likeness": "line 0.68, seeds 42 / 43 / 44. Served 2 + 2: first pass's sound 0.294 / 0.428 / 0.365, "
        "full-sound man 0.312 / 0.563 / 0.376, woman 0.529 / 0.497 / 0.442. Served one pass 4: 0.709 / 0.627 / "
        "0.621; 6: 0.723 / 0.532 / 0.620; 8: 0.630 / 0.508 / 0.638. Card 2 + 2 full-sound: man 0.769 / 0.781 / "
        "0.784, woman 0.748 / 0.722 / 0.665",
        "picture-lines": "holds: the split inside plain 2 + 2's spread on every line, better than one pass; "
        "full-sound leaves the picture bit-exact (9 of 9)",
        "verdict": "proposal, not pushed: the voice line misses on the served file in every setting read; on the "
        "card file 2 + 2 with full-sound it holds on 3 of 3 (man) and 2 of 3 (second scene)",
        "card-split-2p2": "first pass's sound 8.05 s, 0.527 / 0.555 / 0.578 (0 of 3); with full-sound 8.14 s, "
        "0.769 / 0.781 / 0.784 (3 of 3) on the man scene, 8.25 s, 0.748 / 0.722 / 0.665 (2 of 3) on the second",
        "card-split-next": "3 + 2: 8.81 s, 0.680 / 0.739 / 0.714 (3 of 3); with full-sound 8.87 s, 0.784 / 0.810 / "
        "0.775 man, 0.692 / 0.702 / 0.670 woman; 4 + 2: 9.56 s, 0.741 / 0.791 / 0.734 (3 of 3)",
        "card-onepass": "6 Euler forwards: 13.63 s, 0.807 / 0.817 / 0.774 (3 of 3)",
        "sound-quality": "every clip speaks the line; full-sound tracks go on with made-up words after it on the "
        "man scene (to about 9.5 s), as one pass does on 2 of 3 seeds; 0.7-5.1 LU quieter than the first pass's "
        "sound, peak 0.63-0.91, nothing clipped; loudness of the one-pass 6 and 8 clips unread (scoring host on hold)",
        "fastest-voice-setting": "the card file, 2 small + 2 full with full-sound, 8.14 s, +0.14 s to 8.0 s (3 of "
        "3 on the man scene, 2 of 3 on the second); without the lever card 3 + 2 at 8.81 s; no setting of the "
        "served file holds the line",
    },
    "self_check": (
        "New tests on the base commit, run 16:40 PST 12-13: models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3.py "
        "checked out at the base commit 46dfa072d6a5 under the head's test file, then restored.\n"
        "Command: python -m pytest models/tt_dit/tests/models/minimax_h3/test_lowres_steps_minimax_h3.py -q "
        "-p no:cacheprovider -k 'reference_job_runs_the_stage_on_the_layout or voice_request_with_anchored_pictures "
        "or voice_request_with_a_free_picture_or_no_stage or refine_pass_of_a_request_with_a_reference_soundtrack'\n"
        "Result on the base commit 46dfa072d6a5: 5 failed, 2 passed, 166 deselected (log "
        + RUN
        + "/base-newtests.log).\n"
        "test_a_reference_job_runs_the_stage_on_the_layout_and_blocks_of_its_lowres_job [anchors0] and [anchors1]: "
        "fail on the base commit, TypeError: MiniMaxH3Pipeline._first_pass() takes 7 positional arguments but 8 were given.\n"
        "test_a_voice_request_with_anchored_pictures_runs_the_recipes_first_pass_at_the_low_size [pictures0] and "
        "[pictures1]: fail on the base commit, ValueError: not enough values to unpack (expected 3, got 1).\n"
        "test_the_refine_pass_of_a_request_with_a_reference_soundtrack_returns_its_own_sound: fails on the base "
        "commit, ValueError: too many values to unpack (expected 2).\n"
        "test_a_voice_request_with_a_free_picture_or_no_stage_asked_runs_one_pass_as_before (2 ids): passes on the "
        "base commit as on the head. It guards that these requests still run one pass as before, so it does not "
        "prove the change; the other three tests do.\n"
        "On the head all 183 tests of the two files pass."
    ),
    "tried": [
        {
            "title": "full-sound lever on the served file (v1t) at 2 small + 2 full",
            "outcome": "rejected",
            "result": "voice 0 of 3 on both scenes (best 0.563 against 0.68); 8.40-8.70 s at host load 54-60",
        },
        {
            "title": "full-sound lever on the card file at 2 small + 2 full",
            "outcome": "shelved",
            "result": "8.14 s, voice 3 of 3 on the man scene, 2 of 3 on the second scene (0.665): a proposal, needs "
            "the card file in serving",
        },
        {
            "title": "full-sound lever on the card file at 3 small + 2 full",
            "outcome": "shelved",
            "result": "8.87 s, voice 3 of 3 and 2 of 3 (0.670): no gain on the second scene for 0.7 s more",
        },
        {
            "title": "served file in one pass at 6 and 8 forwards with a voice",
            "outcome": "rejected",
            "result": "13.56 s and 17.49 s, voice 1 of 3 and 0 of 3: more forwards do not bring the voice",
        },
    ],
    "context_gaps": [
        "Whether serving may send voice clips to the card file (10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix): the "
        "landing of the lever depends on it.",
        "The bar for speech after the line: one pass also goes on with made-up words on 2 of 3 seeds, so rule line "
        "11 as written fails every setting that updates the sound in the full forwards.",
    ],
    "followups": [
        {
            "title": "continue: land full-sound on the split recipe once the card file is to serve voice clips",
            "kind": "code",
            "spec": "Only on the owner's or the serving project's word that voice clips run the card file "
            "(10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix) on the split recipe. Branch " + BRANCH + ", code commits "
            "af29dda7adec, 264031bf5552, 6555128dbd4f, 3eac3ce13fc9 (273 added lines in models/ against "
            "origin/ltx-rt; 183 CPU tests pass; checks and the ponytail lane passed on 6ee80e593523). Before the "
            "landing: (1) in models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3.py return the refine pass's own "
            "sound only when the first stage was a low-res stage (pass that fact into _denoise_refine), with a CPU "
            "test; (2) one helper for the low-res keyframe block that now stands twice. Then a land branch from "
            "origin/ltx-rt with the code commits only, ttp checks --target origin/ltx-rt, the ponytail lane on that "
            "head, ttp push, and the note to sulphur with the request keys (MINIMAX_H3_SAMPLER=lcm "
            "MINIMAX_H3_LOWRES_STEPS=2 MINIMAX_H3_LOWRES_SCALE=2/3 MINIMAX_H3_LOWRES_UPSCALE=learned "
            "MINIMAX_H3_REFINE_STEPS=2) and the rows of task #1783 (" + ROWS + "/SECONDS-sv5.md, LIKENESS-sv5.md). "
            "why this size: the head holds the voice rows on the low-res first stage and the full-sound return, "
            "both under the exception of message id 5116.",
        },
        {
            "title": "one job: card file one pass 6 on the second scene and the served 2 + 2 seconds on a calm host",
            "spec": "One device job of at most 600 s on yyz2-d30u08 under ttp lock yyz2-d30u08, tree "
            "/mnt/raid/smarton/fasth3-d30u08/tree-3eac3ce13fc9 (ledger #10068), drivers in tt-project/t1783 on "
            "branch " + BRANCH + " (drive1783.py, go5-1783.sh as the pattern). Arms, seeds 42-44, 10 s 1344x768, "
            "first + last pictures with the voice: (a) the card file in one pass at 6 forwards on the second scene "
            "(voice B): the ceiling beside 0.665-0.670 of seed 44 on the split; (b) the served file at 2 small + 2 "
            "full with full-sound on the man scene, only for its seconds at a 1-minute host load under 48 (8.70 s "
            "was read at load 60). Likeness with tt-project/t1735/measure1735.py on yyz2-c31u02 after its hold ends "
            "(23:30 PST 12-13), and in the same step the loudness of the one-pass 6 and 8 clips of job 6 "
            "(tt-project/t1783/snd5-1783.sh, the lufs step). Rows beside " + ROWS + "/SECONDS-sv5.md and "
            "LIKENESS-sv5.md. gap: clip time against the target (8.0 s for the 10 s clip); each open cut with "
            "seconds per clip, measured or estimated; the gap left. No push.",
        },
    ],
}

out = sys.argv[1]
with open(out, "w") as f:
    json.dump(res, f, indent=1)
print(len(msg), len(summary))
