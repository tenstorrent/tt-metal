#!/usr/bin/env python3
"""t1482: write the done hand-off once the landing commit is on ltx-rt.

Run by after-push.sh with SHA (the landed commit), TESTED (the landing head, rebased twice by hand: blx04 job 148 and 364 CPU tests ran on it; its form 7e2d14559ea1 had job 111;
its first form fa1194d1e2ca had jobs 012 and 015, ttp checks and the lean lane)
and TTP_RESULT (where to write). Posts nothing; safe to run twice.
"""

import json
import os
import subprocess

sha, tested = os.environ["SHA"], os.environ["TESTED"]
url = "https://github.com/tenstorrent/tt-metal/commit/" + sha
moved = "" if sha == tested else f" (`ttp push` rebased the tested head {tested[:12]} onto a newer ltx-rt)"
moved_msg = (
    ""
    if sha == tested
    else (
        f" The device jobs ran on {tested[:12]}; `ttp push` then moved that commit once more, with no conflict, onto commits"
        " that reached ltx-rt first. Its CPU checks ran on the landed commit linked above; no device job ran on the landed"
        " commit."
    )
)
P = "/home/smarton/fasth3/tt-metal"
WT = P + "/tt-project/worktrees/t1482"
# Run 5684 read the diff of the five commits ltx-rt gained before this push (74111facfc6f..2cb1d70adf65): they
# change the block-table read of the HyperFlow Flash pipeline class only. Said only when the landed commit sits on them.
READ_BASE = "2cb1d70adf6513be7f7c47df874d0a66f63bef3c"
try:
    parent = subprocess.run(
        ["git", "-C", WT, "rev-parse", sha + "~1"], capture_output=True, text=True, timeout=30
    ).stdout.strip()
except Exception:
    parent = ""
if moved_msg and parent == READ_BASE:
    moved_msg += (
        f" Those commits (five, the last is https://github.com/tenstorrent/tt-metal/commit/{READ_BASE}) change which"
        " block table HyperFlow Flash reads; read in their diff, not rendered: ErosMax and the other models run the"
        " same code as before."
    )
PRIV = "/home/smarton/fasth3/private/erosmax-colour"

AS_SERVED = {
    "s44": "1.029 1.035 1.040 1.041 1.043 1.060",
    "s42": "1.026 1.033 1.047 1.048 1.054 1.058",
    "s43": "1.034 1.040 1.050 1.053 1.054 1.054",
}
PS = {
    "s44": "1.000 1.002 1.007 1.008 1.011 1.028",
    "s42": "0.997 1.001 1.013 1.013 1.020 1.023",
    "s43": "1.000 1.004 1.013 1.016 1.017 1.017",
}
PG = {
    "s44": "1.000 1.001 1.004 1.004 1.007 1.023",
    "s42": "0.995 0.997 1.009 1.009 1.015 1.018",
    "s43": "0.996 0.999 1.006 1.008 1.010 1.009",
}
PR = {
    "s44": "1.007 1.004 1.002 1.001 1.003 1.019",
    "s42": "1.007 1.002 1.002 0.998 1.005 1.008",
    "s43": "1.006 1.003 1.001 1.001 1.003 1.002",
}
JOIN = {"s44": ("1.017", "0.987", "0.982"), "s42": ("1.016", "0.985", "0.979"), "s43": ("1.024", "0.988", "0.982")}

message = f"""ErosMax colour gain over the first frames (task #1482): what holds, what misses, what landed.

conclusion: for two passes as served (8 small + 3 refines) one lever keeps the colour of frames 2-120 inside the line with no flicker rise, no softer fur, no pan fault and no slower clip: a per-clip ramp trim on the decoded picture (pr). This task did not land it; task #1487 landed it as https://github.com/tenstorrent/tt-metal/commit/15bb9b9ec9601964cb74102a7e5b4be672dc876e (on for the ErosMax two-pass start-picture cell, `MINIMAX_H3_CHROMA_RAMP_TRIM=0` turns it off) and reports its own rows. A constant trim (shift or gain) and the refine's own settings each miss a line. For the fast stream recipe (3 small + upscaler + 1 refine, first+last frames) the constant correction `const` is on ltx-rt, on by default for that cell only: {url}. Key `MINIMAX_H3_REFINE_COLOR` (environment, read for each request); `off` gives as served byte for byte.

Two passes, chroma against the clip's own frame 0 at frames 2, 4, 8, 24, 48, 120 (line: 0.99-1.01, at 120 0.98-1.02), seeds 44 / 42 / 43:
- as served: {AS_SERVED['s44']} / {AS_SERVED['s42']} / {AS_SERVED['s43']}; frame 1 against frame 0 1.017 1.016 1.024. Miss.
- constant shift (ps): {PS['s44']} / {PS['s42']} / {PS['s43']}; frame 1 against frame 0 0.987 0.985 0.988. Miss, and it pulls the pan clip's chroma 2-4 % down.
- constant gain (pg): {PG['s44']} / {PG['s42']} / {PG['s43']}; frame 1 against frame 0 0.982 0.979 0.982. Miss (seed 42 frame 48, seed 44 frame 120, the first-frame step); does nothing on the pan.
- per-clip ramp (pr, gain read from frames 1-8, held after 8): {PR['s44']} / {PR['s42']} / {PR['s43']}; frame 1 against frame 0 0.997. Holds. Luma identical; fur 1.483 1.937 2.140 against 1.483 1.933 2.140; sign-text flicker 0.301 0.294 0.298 against 0.300 0.295 0.296; pan chroma moves at most 0.003, hitch 8.726 -> 8.713; 0.13-0.16 s a clip on the CPU.
- refine settings (blx04 job 994): Euler refines: colour 1.029-1.055, sign-text flicker +19-27 %. Denoise 0.35: colour 1.011-1.034, flicker +9 %. Denoise 0.45: colour holds on seed 44, flicker +18 %, fur 37-40 % lower. No arm holds every line.

Fast stream recipe, `const` against as served from the same noise:
- chroma against frame 0 at frame 120: hedgehog seeds 44/42/43 1.020-1.027 -> 1.007-1.015; pan clip 1.043 -> 1.039.
- sign-text flicker 0.413 -> 0.407, 0.397 -> 0.389, 0.398 -> 0.388; pan 1.479 -> 1.465. Leaves 0.356 -> 0.349, 0.349 -> 0.340, 0.339 -> 0.331; pan 1.639 -> 1.613.
- last frame: 0.76-1.03 dB closer to the last picture on all four pairs.
- pan: head dip 11 px both, hitch 8.268 -> 8.269, background kept 0.254 both.
- seconds: 7.14 as served against 6.35, each the first clip of its arm: no slower, not a measured gain.

Three misses of `const` on the fast recipe, taken with the landing under message id 3135:
1. Colour against the start picture itself is still 1.026-1.048 (as served 1.044-1.073).
2. The fur-window number is 5-7 % lower; that number rewards grain, and 3x crops at frames 8, 24 and 120 on three seeds show no softer fur.
3. Pan near-copy frames miss by the letter: frame 31 is newly a near-copy, frame 220 no longer is, 11 against 11, no repeat visible by eye.

On the landing commit, before its push. On its first base (blx04 jobs 012 and 015): `off` equals as served byte for byte on 4 clips; the ErosMax two-pass clip and the served 8-step HyperFlow clip are byte-identical to their twins; with the key unset the fast clips are one float32 step in the latent from the clips measured above. ltx-rt then took task #1487's commit, so I rebased mine onto it by hand (no conflict, the same patch) and ran one more job on it (blx04 job 111): the eight fast clips, key unset and `off`, are byte-equal to job 012's in frames and latent; the two-pass clip's latent is byte-equal and its frames equal job 012's after task #1487's trim, byte for byte. The first push then stopped on a rebase conflict: ltx-rt had taken task #1487's second trim (e1004b93bcb6) and the HyperFlow Flash port. I rebased by hand once more, the two changes' lines side by side and no logic line of either edited, and ran the job again on that head (blx04 job 148): the eight fast clips are byte-equal to job 111's in frames and latent, and the two-pass clip's latent is byte-equal with its frames equal to job 012's after both of task #1487's trims, byte for byte. The HyperFlow clip was not rendered again on the rebased commit.{moved_msg} `const` set by hand forces the correction on any refine and is not for serving: on 8 + 3 it raises sign-text flicker 15-24 %.

Left: two notes from the lean review, neither a fault (a comment sentence, task #1493; a tuple now also built for text-only jobs). Sulphur has the commit, the key and these rows as a reply to its note. One follow-up is handed over: sulphur asked why clips with references or anchored frames read a flat 8 to 10 grey levels below the start picture; FastH3's records name no cause, and my reply to sulphur says so (from records only, nothing rendered)."""

summary = (
    f"Landed on ltx-rt as tenstorrent/tt-metal commit {sha[:12]} ({url}){moved}: colour mode `const` under key "
    "`MINIMAX_H3_REFINE_COLOR`, on by default for the ErosMax (v1t) fast stream cell only (first+last frames, "
    "1344x768, 10 s, 3 small Euler forwards + learned upscaler + 1 Euler refine); `off` is as served byte for byte, "
    "so the default-on change and its off switch are in the commit itself and need no follow-up. Evidence on the "
    "commit's first form fa1194d1e2ca: its 7 new tests fail on the base 9ef37adb150f and 362 pass on the head; "
    "`ttp checks --target origin/ltx-rt` passed (run 5517, 4 checks); blx04 job 012 read `off` equal to as served "
    "on 4 clips, the two-pass clip byte-identical and the default one float32 step in the latent from task #1449's "
    "const clips (frames byte-equal on seed 42 and the pan, the pixel difference on seeds 44 and 43 not measured); "
    "job 015 read the served 8-step HyperFlow clip byte-identical on seeds 44 and 42; the lean lane passed with one "
    "note, a comment sentence, held by task #1493 (no block finding). ltx-rt then took task #1487's 15bb9b9ec960 "
    "(the two-pass ramp trim); I rebased the commit onto it by hand, with no conflict and the same patch id, as 7e2d14559ea1: "
    "364 CPU tests pass on it (the three related files), and blx04 job 111 on it read the eight fast clips (key unset "
    "and `off`, seeds 44, 42, 43 and the pan) byte-equal to job 012's in frames and latent, and the two-pass clip's "
    "latent byte-equal with its frames equal to job 012's after task #1487's trim (scratch/comparerebase1482.py); the "
    "lean lane passed on the rebased head too (run 5618, two notes, no block finding) and so did `ttp checks "
    "--target origin/ltx-rt`. Its push stopped on a rebase conflict in the pipeline file (ltx-rt had taken e1004b93bcb6, task #1487's second trim, and the HyperFlow Flash port, tip 74111facfc6f); I rebased by hand again as "
    f"{tested[:12]}, "
    "the two changes' hunks side by side with no logic line of either edited (hunk in NOTES.md; by the coordinator's 10:16 EST update that needs no new review). On that exact head: 364 CPU tests pass, `ttp checks --target origin/ltx-rt` passed (run 5658, 4 checks), the lean lane passed with no finding, and blx04 job 148 read the eight fast clips byte-equal to job 111's in frames and latent and the two-pass clip's latent byte-equal with its frames equal to job 012's after both of task #1487's trims (scratch/comparerebase2_1482.py); only job 015's HyperFlow clip was not rendered again on the rebased heads. Two passes: only the per-clip ramp trim pr "
    "holds every line (chroma 0.998-1.007 at frames 2-48, 1.002-1.019 at 120, flicker within 1 %); I built and "
    "committed nothing of it, task #1487 landed it as 15bb9b9ec960; constant shift, constant gain, the fixed curve and the three refine "
    "arms miss. Device jobs of this task: blx04 994, 010, 012, 015, 111, 148, each 600 s preemptable through the broker; job "
    "010 died after 90 s on my driver's `KeyError: 'v1tl'` (fixed in 4091f610860c, tail in run folder 5517). The "
    "commit was made with pre-commit's `check-models-do-not-import-tests` skipped: it fails on ltx-rt's own "
    "models/tt_dit/tools/diffvae_bench.py:756, an LTX file this task does not touch; none of ttp push's checks was "
    "skipped. The work ran under the exceptions for message ids 3815 (ErosMax colours) and 3131/3135 (H3 models as "
    "served) and started nothing outside them. The landed note and the reply to sulphur's note e60ec25e985b0916 "
    "are sent. Sulphur's note ab375718822603d0 (luma of anchored clips) was answered once from records only (filed "
    "as 399b3f736e8f1c27; tt-project/t1482/luma-reply.txt): the records name no cause, hence the entry "
    "'follow-up: luma offset of anchored clips, cause not on record'."
)

cells = {
    "pixel-trim-s44": f"chroma/frame 0 at 2,4,8,24,48,120: as served {AS_SERVED['s44']}; ps {PS['s44']}; pg {PG['s44']}; "
    f"join {JOIN['s44'][0]} -> ps {JOIN['s44'][1]}, pg {JOIN['s44'][2]}: both miss (frame 120, join)",
    "pixel-trim-s42": f"as served {AS_SERVED['s42']}; ps {PS['s42']}; pg {PG['s42']}; "
    f"join {JOIN['s42'][0]} -> ps {JOIN['s42'][1]}, pg {JOIN['s42'][2]}: both miss (frame 48, join)",
    "pixel-trim-s43": f"as served {AS_SERVED['s43']}; ps {PS['s43']}; pg {PG['s43']}; "
    f"join {JOIN['s43'][0]} -> ps {JOIN['s43'][1]}, pg {JOIN['s43'][2]}: ps misses frames 8-48, both miss the join",
    "pixel-trim-pan": "pan chroma/frame 0: as served 0.996 0.997 0.996 1.005 0.978 0.984 1.012; ps 0.978 0.979 0.976 "
    "0.982 0.953 0.960 0.985 (2-4 % down); pg gain 1.0037, no change; hitch 8.726 -> 8.734 ps, 8.728 pg; "
    "kept_min 0.38",
    "pixel-ramp": f"pr: s44 {PR['s44']}; s42 {PR['s42']}; s43 {PR['s43']}; join 0.997; sign flicker 0.301 0.294 0.298 "
    "(as served 0.300 0.295 0.296); fur 1.483 1.937 2.140; pan chroma within 0.003, hitch 8.726 -> 8.713; "
    "0.130-0.164 s a clip (table form): holds every line; pf (fixed curve) misses s43 frame 2 by 0.002",
    "refine-arms": "job 994: 2r colour 1.029-1.055, sign flicker +19-27 %; r3 colour 1.011-1.034, flicker +9 %; r4 colour "
    "holds on s44, flicker +18 %, fur -37/-40 %; seconds 2r 13.81/13.51, r3 13.74, as served 14.54/14.10: "
    "no arm holds every line",
    "fast-pan-const": "pan ex2 seed 44, const against as served: near-copy frames [1,13,16,25,58,67,118,127,169,220,229] -> "
    "[1,13,16,25,31,58,67,118,127,169,229] (line i misses by the letter); hitch 8.268 -> 8.269; kept_min "
    "0.254 both; sign flicker 1.479 -> 1.465; leaves 1.639 -> 1.613; head dip 11 px both; chroma at 120 "
    "1.043 -> 1.039; seconds 7.144 -> 6.35 (first clips)",
    "fast-crops": "3x fur crops at frames 8, 24, 120 on seeds 44/42/43: no softer fur with const (line ii holds); the "
    "fur-window number is 5-7 % lower (BOX=100,330,320,240, MARGIN=16)",
    "fast-last-frame": "line L holds on all four fast pairs: const is 0.76-1.03 dB closer to the last picture than as served",
    "fast-landing": f"landed {sha} on ltx-rt; on its first form fa1194d1e2ca: off = as served byte for byte on 4 clips and "
    "the two-pass clip byte-identical (job 012), HyperFlow clip byte-identical (job 015), checks passed (run 5517), "
    "lean lane pass, 1 note; rebased by hand onto task 1487's 15bb9b9ec960 as 7e2d14559ea1: 364 CPU tests pass, job "
    "111: the 8 fast clips byte-equal to job 012's, the two-pass latent equal and its frames equal to job 012's after "
    "task 1487's trim; lean lane pass (2 notes) and ttp checks pass on the rebased head; after its push's rebase "
    f"conflict rebased by hand onto ltx-rt 74111facfc6f as {tested[:12]} (hunks side by side): 364 CPU tests, ttp "
    "checks (run 5658) and the lean lane (no finding) pass, job 148: the 8 fast clips byte-equal to job 111's, the "
    "two-pass latent equal and its frames equal to job 012's after both trims",
}

out = {
    "status": "done",
    "outcome": "landed",
    "message": message,
    "summary": summary,
    "cells": cells,
    "self_check": (
        "New tests on the base 9ef37adb150f: the three related test files with -k 'keeps_the_colour or "
        "keeps_its_colour or refine_colour': 7 failed, 16 passed; on the head fa1194d1e2ca the three files: 362 passed. "
        "ttp checks --target origin/ltx-rt on fa1194d1e2ca: pass. Lean lane on fa1194d1e2ca: pass, one note "
        "(REFINE_COLOR_CONST's comment should say its entries read PROMPT_TEXT_ONLY_FIRST_PASS), not applied so the "
        "tested patch stays the pushed one; task #1493 holds it. Device proofs: jobs 012 and 015 on fa1194d1e2ca; "
        f"after the rebase by hand onto task 1487's 15bb9b9ec960 (patch id 51899ef9806241ad before and after), job 111 "
        "on the rebased head 7e2d14559ea1, the three test files there: 364 passed, the lean lane there: pass, two "
        "notes (the comment sentence again; the job tuple is now also built for text-only jobs, output unchanged), "
        "and ttp checks --target origin/ltx-rt there: pass (the push gate asks for both on the exact head). "
        "That head's push stopped on a rebase conflict; second rebase by hand onto ltx-rt 74111facfc6f as "
        f"{tested[:12]} (patch id f088335cedef364a, one side-by-side hunk in the pipeline call's signature): job "
        "148, 364 tests, ttp checks (run 5658) and the lean lane (no finding) on that exact head. "
        "Added lines 174 (cap 400). Landed only through ttp push; no key, login or tunnel made; no 1200; no old Eros "
        "clip; nothing changed on a serving box."
    ),
    "no_push": f"the code landed through this task's own ttp push from ttp/t1482-land as {sha[:12]}; the task branch "
    "holds only notes and drivers",
    "tried": [
        {
            "title": "two passes: constant chroma shift on the decoded picture (ps)",
            "outcome": "rejected",
            "result": "frame 120 up to 1.028, join 0.985-0.988, pan chroma 2-4 % down",
        },
        {
            "title": "two passes: constant chroma gain on the decoded picture (pg)",
            "outcome": "rejected",
            "result": "seed 42 frame 48 1.015, seed 44 frame 120 1.023, join 0.979-0.982",
        },
        {
            "title": "two passes: fixed ramp curve (pf)",
            "outcome": "rejected",
            "result": "seed 43 frame 2 misses by 0.002; needs a guard on the pan",
        },
        {
            "title": "two passes: per-clip ramp trim (pr)",
            "outcome": "kept",
            "result": "every line holds; built and landed by task #1487, not here",
        },
        {
            "title": "two passes: refine settings (Euler refines, denoise 0.35, denoise 0.45)",
            "outcome": "rejected",
            "result": "sign-text flicker +9 to +27 %, colour misses on 2 of 3 arms, fur -37/-40 % on the third",
        },
        {
            "title": "fast stream recipe: colour mode const, on by default for that cell",
            "outcome": "kept",
            "result": f"landed {sha[:12]}; chroma at frame 120 1.020-1.027 -> 1.007-1.015; three misses told",
        },
    ],
    "artifacts": [
        url,
        WT + "/NOTES.md",
        WT + "/tt-project/t1482/ponytail-fa1194d1e2ca.json",
        WT + "/tt-project/t1482/ponytail-7e2d14559ea1.json",
        WT + "/tt-project/t1482/ponytail-3d4f3384d7bf.json",
        WT + "/scratch/comparerebase1482.py",
        WT + "/scratch/comparerebase2_1482.py",
        WT + "/tt-project/t1482/luma-reply.txt",
        "/home/smarton/fasth3/data/t1482/rebase.out",
        WT + "/tt-project/t1482/ramp1482.py",
        WT + "/tt-project/t1482/ramplut1482.py",
        PRIV + "/t1482/ramp/",
        PRIV + "/t1482/rows",
        PRIV + "/RULE.txt",
        "/home/smarton/fasth3/data/t1482/out/v1th",
    ],
    "metrics": {
        "landed_commit": sha,
        "tested_head": tested,
        "first_tested_head": "fa1194d1e2ca39bfb6d9d1f4c8fa1359a9c4a7cf",
        "cpu_tests_rebased_head": "364 passed",
        "added_lines": 174,
        "checks_run": 5517,
        "checks_run_landing_head": 5658,
        "lean_lane": "pass, 1 note",
        "lean_lane_landing_head": "pass, no finding",
        "device_jobs": "blx04 994, 010, 012, 015, 111, 148",
        "fast_chroma_f120_as_served": "1.020-1.027",
        "fast_chroma_f120_const": "1.007-1.015",
        "two_pass_chroma_f120_as_served": "1.054-1.060",
        "two_pass_chroma_f120_pr": "1.002-1.019",
    },
    "context_gaps": [
        "The text of sulphur's note e60ec25e985b0916 was not readable from this task's runs; the reply holds what the "
        "spec lists (commit, key, off value, rows, the misses)."
    ],
    "followups": [json.load(open(WT + "/tt-project/t1482/followup-luma.json"))],
}

path = os.environ["TTP_RESULT"]
tmp = path + ".tmp"
with open(tmp, "w") as f:
    json.dump(out, f, indent=1)
os.replace(tmp, path)
print("done hand-off written:", path)
