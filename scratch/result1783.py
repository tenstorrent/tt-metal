import json, sys

out, d2pic = sys.argv[1], open(sys.argv[2]).read().strip()
D = "/home/smarton/fasth3/data/split-voice"
T = "https://github.com/tenstorrent/tt-metal/commit/"
msg = f"""What a voice clip runs today on ErosMax: one pass of 4 Euler forwards, with a log line. Measured here: 9.79-9.83 s on the device for the 10 s clip (1344x768, first + last pictures + a voice), not the split's 7.7 s.

After my change (on the task branch, not landed) the split recipe (2 small + 2 full) runs on first + last + voice jobs. 10 s clips, seeds 42 / 43 / 44, one device (yyz2-d30u08, host load 7-16):
- seconds: split with a voice 8.04-8.15 s; split plain 7.71 s; one pass with a voice 9.79-9.83 s. So 1.6-1.8 s faster than today, 0.44 s slower than plain (0.27 s forwards on the extra voice rows, 0.16 s set-up).
- picture (raw clips): as good as plain 2 + 2 on every line, and better than today's one pass (text flicker 0.37-0.39 against 0.51-0.53, last frame 28.4-28.6 dB against 27.5-27.6 dB). Still camera in both.
- voice: it does not hold on the served file. Likeness to the reference voice (line 0.68) on the man scene: split 0.29 / 0.43 / 0.37, today's one pass 0.71 / 0.63 / 0.62 (1 of 3). The split makes the sound in its 2 small forwards alone, and that costs about 0.29 of likeness. The words are right (the 11-word line exactly on 3 of 3), the voice is not the reference's.

Why can't we do as well as the model card? The card's numbers come from the card's own file (10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix), which is merged on the reference base model. The file we serve (..._v1.0_hybrid) has no reference base in its merge record. The card also says sound on turbo files is always worse than on full-step files, and recommends 8-12 forwards; we run 4. That the missing reference base is the cause is my assumption: no job here separates the file from the number of forwards.

The card's file on the same split recipe, man scene, likeness per seed 42 / 43 / 44:
- 2 small + 2 full: 8.05 s, 0.53 / 0.56 / 0.58 (0 of 3)
- 3 small + 2 full: 8.81 s, 0.68 / 0.74 / 0.71 (3 of 3; seed 42 is 0.6802, on the line)
- 4 small + 2 full: 9.56 s, 0.74 / 0.79 / 0.73 (3 of 3)
- one pass of 6: 13.63 s, 0.81 / 0.82 / 0.77 (3 of 3; the card's level)

Fastest setting that holds the voice: the card's file at 3 small + 2 full, 8.81 s, 0.81 s over the 8.0 s target. The card's level costs 13.6 s. Under 8.0 s nothing holds it, and no setting of the served file holds it. {d2pic} Its speech goes on with made-up words after the line on 3 of 3 clips, and it was judged on one scene only.

By the rule I wrote before the clips: voice misses (the split's own, on the served file), seconds miss by 0.04 s (0.44 against 0.4 s over plain), VBench on CPU misses by at most 0.0010 (the size of plain's own seed range); picture and sound quality hold. So nothing is pushed: the change (commits af29dda7adec and 264031bf5552 on the task branch in /home/smarton/fasth3/tt-metal/tt-project/worktrees/t1783, not on GitHub) is a proposal. Which file and recipe users get is the serving project's and your call.

Not run: the served file at 3 + 2 (my driver refused it) and at 6-8 forwards with a voice, and a split that also updates the sound in its full forwards: one job each, about 6-7 box-minutes. On the hedgehog scene no arm takes the voice at all, one pass included, so only the man scene judges it.

For orders o874 and o879 I added the man scene (jobs 3 and 4), the note WHY voice and the served-path answer in the note FASTEST voice-holding. Tables: {D}/rows/ (SECONDS.md, LIKENESS-sv3.md, LIKENESS-sv4.md, SOUND.md); pairs: /home/smarton/fasth3/private/split-voice/."""
summary = (
    "After the change (code af29dda7adec, tests 264031bf5552; 172 + 10 CPU tests pass) the ErosMax split recipe (2 small + 2 full) runs on first + last + voice jobs: 8.04-8.15 s against 7.71 s plain 2 + 2 and 9.79-9.83 s for today's one pass of 4 Euler forwards with a voice (10 s, 1344x768, seeds 42-44, yyz2-d30u08, host load 7-16). "
    "Voice likeness per seed 42 / 43 / 44 on the man scene (line 0.68): served split 0.294 / 0.428 / 0.365, served one pass 0.709 / 0.627 / 0.621; card file 2 + 2 0.527 / 0.555 / 0.578, 3 + 2 0.680 / 0.739 / 0.714 (8.81 s), 4 + 2 0.741 / 0.791 / 0.734 (9.56 s), one pass 6 0.807 / 0.817 / 0.774 (13.63 s). "
    "Rule lines: 1 voice misses (the split's own on the served file), 2 seconds misses by 0.04 s, 4 VBench on CPU misses by at most 0.0010; 3 picture and 5 sound hold. So nothing was pushed (no_push): rows and pairs are a proposal; the FIRST note said lifting the check alone was not enough and one change of about 60 code lines was. "
    "verdict: first pass by the picture lines of RULE-1777 on raw clips (A inside B's spread, last frame 28.3-28.6 dB), VBench on CPU under B's range by at most 0.0010 on subject and 0.0008 on background, pairs made for a side-by-side look, sound by its own lines (loudness, clipping, noise floor, all words recognised). "
    "background: A against dense full-resolution steps (C, one pass) on the same seeds: still camera on both (0.009-0.010 px a frame), A better on every line; no cell swims. "
    "gap: against 8.0 s A is +0.04 to +0.15 s, B -0.29 s, card 3 + 2 +0.81 s, card 4 + 2 +1.56 s, card one pass +5.63 s; open cut: the set-up stages of voice jobs, 0.16 s measured; gap left for the fastest voice-holding setting +0.81 s. "
    "reconcile: A's forwards 0.73 + 0.64 + 2.04 + 1.92 s plus prompt 0.34, pictures 0.02, upscale 0.30, between 0.54, decodes 1.55 and rest 0.10 give 8.16 s against 8.15 s measured; residue 0.01-0.02 s on every arm. "
    "Fastest voice-holding setting: the card file at 3 small + 2 full, 8.81 s. Notes sent: FIRST, ROWS, PATHS, WHY voice, ROWS card, FASTEST voice-holding, line 4 on CPU with the sized line. "
    "For orders o874 and o879 I added jobs 3 and 4 (the man scene), the WHY voice note and the served-path answer; order o877 and the two exceptions of 14:54 PST are other tasks' and were skipped. "
    "Ledger entry #10016 on yyz2-d30u08 (the staged tree and inputs) stays open to its end date 2026-12-16 13:59 PST: the follow-up jobs reuse it. "
    + d2pic
)
res = {
    "status": "done",
    "summary": summary,
    "message": msg,
    "no_push": "rule lines 1 (voice), 2 (seconds, by 0.04 s) and 4 (VBench, by at most 0.0010) miss: by the spec the rows and pairs are a proposal and nothing is pushed; the branch also holds notes and drivers",
    "outcome": "shelved",
    "artifacts": [
        "commit af29dda7adec (code) on branch ttp/t1783-erosmax-stream-split-recipe-2-small-2-fu, worktree /home/smarton/fasth3/tt-metal/tt-project/worktrees/t1783 (not on GitHub)",
        "commit 264031bf5552 (tests) on the same branch (not on GitHub)",
        D + "/RULE-1783.txt",
        D + "/rows/SECONDS.md",
        D + "/rows/LIKENESS-sv3.md",
        D + "/rows/LIKENESS-sv4.md",
        D + "/rows/SOUND.md",
        D + "/measures/em-sv1783/TABLE.md",
        D + "/measures/em-svc1783/TABLE.md",
        D + "/measures/em-svd1783/TABLE.md",
        D + "/measures/em-sve1783/TABLE.md",
        D + "/measures/cpu/CPU.md",
        "/home/smarton/fasth3/private/split-voice/",
        "/home/smarton/fasth3/tt-metal/tt-project/worktrees/t1783/NOTES.md",
    ],
    "metrics": {
        "seconds_split_voice_served": "8.15 hedgehog, 8.04 man",
        "seconds_split_plain": "7.71",
        "seconds_onepass_voice_served": "9.79 hedgehog, 9.83 man",
        "seconds_card_2p2": "8.02, 8.05",
        "seconds_card_3p2": "8.75, 8.81",
        "seconds_card_4p2": "9.63, 9.56",
        "seconds_card_onepass6": "13.64, 13.63",
        "likeness_served_split_s42_43_44": "0.294 / 0.428 / 0.365",
        "likeness_served_onepass": "0.709 / 0.627 / 0.621",
        "likeness_card_2p2": "0.527 / 0.555 / 0.578",
        "likeness_card_3p2": "0.680 / 0.739 / 0.714",
        "likeness_card_4p2": "0.741 / 0.791 / 0.734",
        "likeness_card_onepass6": "0.807 / 0.817 / 0.774",
        "cpu_tests": "172 + 10 passed",
        "vbench_cpu_A_under_B_range": "subject 0.0010, background 0.0008, imaging holds",
    },
    "cells": {
        "first-note": "sent about 13:00 PST: lifting the check alone is not enough; one change of about 60 code lines plus a CPU test",
        "cpu-test": "172 passed in test_lowres_steps_minimax_h3.py, 10 in test_decode_order_minimax_h3.py",
        "seconds-split-voice": "8.19 / 8.16 / 8.11 s hedgehog (mean 8.15), 8.05 / 8.01 / 8.06 s man (8.04)",
        "seconds-split-plain": "7.72 / 7.73 / 7.69 s (mean 7.71)",
        "seconds-onepass-voice": "9.78 / 9.81 / 9.77 s hedgehog (9.79), 9.79 / 9.83 / 9.87 s man (9.83)",
        "likeness": "man scene, seeds 42 / 43 / 44: split 0.294 / 0.428 / 0.365, one pass 0.709 / 0.627 / 0.621 (line 0.68); hedgehog scene takes no voice in any arm",
        "picture-lines": "holds: A inside B's spread on every line; better than one pass",
        "verdict": "proposal, not pushed: voice misses (the split's), seconds miss by 0.04 s, VBench on CPU misses by at most 0.0010; picture and sound hold",
        "card-split-2p2": "D1: 8.02-8.05 s, likeness 0.527 / 0.555 / 0.578 (0 of 3)",
        "card-split-next": "needed and run: D2 3 + 2 8.81 s, 0.680 / 0.739 / 0.714 (3 of 3); D3 4 + 2 9.56 s, 0.741 / 0.791 / 0.734 (3 of 3)",
        "card-onepass": "D0 6 Euler: 13.63 s, 0.807 / 0.817 / 0.774 (3 of 3)",
        "sound-quality": "holds: loudness within 2 LU of one pass, noise floor lower, all words recognised; 1 clipped sample in 100,000 on one A clip",
        "fastest-voice-setting": "the card file, 3 small + 2 full, 8.81 s, +0.81 s to 8.0 s; no setting of the served file holds the line",
    },
    "tried": [
        {
            "title": "served file, 2 small + 2 full with a voice (the change)",
            "outcome": "shelved",
            "result": "8.04-8.15 s; likeness 0.29-0.43 against the 0.68 line; picture holds",
        },
        {
            "title": "card file, 2 small + 2 full with a voice",
            "outcome": "shelved",
            "result": "8.05 s; likeness 0.53-0.58, 0 of 3",
        },
        {
            "title": "card file, 3 small + 2 full with a voice",
            "outcome": "kept",
            "result": "8.81 s; likeness 0.68-0.74, 3 of 3; the fastest setting that holds the voice line",
        },
        {
            "title": "card file, 4 small + 2 full with a voice",
            "outcome": "shelved",
            "result": "9.56 s; likeness 0.73-0.79, 3 of 3; over 9.25 s",
        },
        {
            "title": "served file, 3 small + 2 full with a voice",
            "outcome": "rejected",
            "result": "not run: my driver's recipe table refused it (rc 6); not rerun",
        },
    ],
    "context_gaps": [
        "The hedgehog scene of the spec cannot judge the voice line: no arm takes the voice there, one pass included. The man scene of task 1756 was needed.",
        "No record says why the served file holds a voice poorly; the missing reference base is an assumption.",
    ],
    "followups": [
        {
            "title": "Land the split + voice change on ltx-rt (on the owner's yes)",
            "kind": "code",
            "spec": "Branch ttp/t1783-erosmax-stream-split-recipe-2-small-2-fu, code commit af29dda7adec and tests 264031bf5552 (pipeline_minimax_h3.py, 92 added lines; tests 138 lines). It lets the ErosMax split recipe run on first + last + voice jobs (ref2va); free reference pictures keep one pass with the log line. Task 1783's rule lines 1 (voice, served file 0.29-0.43 against 0.68), 2 (seconds, +0.44 s against 0.4 s over plain) and 4 (VBench on CPU, under plain's range by at most 0.0010) missed, so it was not pushed. Land only on the owner's yes: a -land branch from origin/ltx-rt with the two commits cherry-picked, CPU tests, an independent review, ttp push. Default-on change it brings: cells: ErosMax first + last + voice jobs sent with the split recipe's keys (MINIMAX_H3_LOWRES_STEPS, MINIMAX_H3_LOWRES_SCALE=2/3, MINIMAX_H3_LOWRES_UPSCALE=learned, MINIMAX_H3_REFINE_STEPS) run the split instead of one pass; off switch: send such jobs without the recipe keys (one pass as today), or revert the one commit. No change on a serving box.",
        },
        {
            "title": "Card file at 3 small + 2 full for voice clips: two more scenes, CPU VBench, the speech that runs on",
            "kind": "code",
            "spec": "Task 1783 found the fastest setting that holds the voice line: file 10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix, 3 small + 2 full forwards (LCM), 8.81 s for the 10 s 1344x768 clip, likeness 0.680 / 0.739 / 0.714 on the man scene of task 1756 (seed 42 on the line). Open before it can be proposed for serving: two more scenes with a person who speaks, seeds 42-44; CPU VBench against plain 2 + 2; the speech goes on with made-up words after the line on 3 of 3 clips (compare with one pass, 5 of 6). Drivers: tt-project/t1783/ on the task branch (job4.procs, go4-1783.sh, snd4-1783.sh, fin1783.sh); rule file /home/smarton/fasth3/data/split-voice/RULE-1783.txt; staged tree on yyz2-d30u08 under ledger entry #10016. One job of about 6-7 box-minutes a scene, at most 600 s a job, under ttp lock yyz2-d30u08. Needs the code of commit af29dda7adec.",
        },
        {
            "title": "Separate file from forwards on the ErosMax voice line: served file at 6 and 8 forwards with a voice; sound rows also updated in the split's full forwards",
            "kind": "code",
            "spec": "Task 1783: the served file (10Eros_Max_8stepTurbo_v1.0_hybrid) holds the voice line (0.68) on 1 of 3 seeds in one pass of 4 Euler forwards and on 0 of 3 at 2 + 2; the card's file holds it from 3 sound forwards up. Not tested: (a) the served file in one pass of 6 and of 8 forwards with the man's voice (man scene of task 1756, seeds 42-44): does it reach 0.68, with seconds; (b) the split with the sound rows also updated in the 2 full forwards (today the sound comes from the small forwards alone, as in the card's workflow): a small code change in _call_ref2va / the refine pass of pipeline_minimax_h3.py, then served and card file at 2 + 2. One job each of about 6-7 box-minutes on yyz2-d30u08; drivers in tt-project/t1783/ on branch ttp/t1783-erosmax-stream-split-recipe-2-small-2-fu. Also add served 3 + 2 to drive1783.py's recipe table (lines 95-100), which refused that arm in job 4.",
        },
    ],
}
json.dump(res, open(out, "w"), indent=1)
print(len(msg), "chars in message;", len(summary), "in summary")
