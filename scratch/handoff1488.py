"""Writes $TTP_RUN_DIR/result.json for task 1488. argv[1]: 'chain' (chain still running) or 'land' (chain read, waits on the
Flash port); argv[2]: the unchanged-cells sentence."""
import json, os, sys

mode = sys.argv[1]
unchanged = sys.argv[2]
RUN = os.environ["TTP_RUN_DIR"]
ROOT = "/home/smarton/fasth3/tt-metal"
PROBE_CHAIN = f"{ROOT}/tt-project/harness/bin/ttp detach --check {ROOT}/tt-project/state/runs/5521/chain1488.rc"
PROBE_LAND = f"git -C {ROOT} cat-file -e origin/ltx-rt:models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3_flash.py"
WT = f"{ROOT}/tt-project/worktrees/t1488"

onoff = (
    "blx04, exact head 98a330c029b2, 10 s first + last Flash (243 frames, 1344x768, 6 forwards, served keys), 1 warm + 3 timed "
    "clips per arm, seeds 42 / 43 / 44, seconds per call: floor on at rung 77824 (job 020) 15.06 / 15.02 / 15.39, mean 15.16, "
    "host load 52-58; off key MINIMAX_H3_AGMM_TABLE_FLOOR=0, rung 82688 (job 021) 16.41 / 16.39 / 16.74, mean 16.51, host load "
    "31-37. Gain 1.36 s a call (the rule's line is 0.2 s)."
)
recon = (
    "Reconcile (seed 42, on): forwards 2.28 + 5 x 2.23 = 13.43, set-up 0.02, so denoise 13.45; text encode 0.02 (cached), "
    "picture encode 0.16, audio 0.06, decode 1.29, rest 0.08: 15.06 s, no residue. Off: forwards 2.52 + 5 x 2.45, denoise 14.77, "
    "the other stages the same: 16.41 s."
)
gap = (
    "Gap: the author's table has 15.22 s for this clip; ours is 15.06 s with the prompt's encode cached and 15.39 s on the clip "
    "that encodes its prompt (0.43 s), against 16.41 / 16.74 as served. Against 8.0 s the gap left is 7.1 s. Open cuts, both "
    "estimates of task #1474 and not built: LoFi for the ring attention matmuls 1.7 to 2.1 s, LoFi for to_qkv and ff1 0.4 to 1.0 s."
)
bytes_ = (
    "Bytes (sha256 of the lossless yuv420p frames, audio and final latents): the off arm equals the as-served Flash clips of "
    "task #1474 (job 756) on 3 of 3 seeds, so the off key gives the base; the on arm equals task #1474's floor arm (job 993) on "
    "3 of 3, so its picture rows stand for this head."
)
picture = (
    "Picture rows, 3-seed means, floor on against as served (task #1474's tables, raw export of the lossless frames): flicker "
    "text 0.166 / 0.162 holds; flicker leaves 0.164 / 0.158 misses the 3 % line by 0.001, inside the 0.004 that two dense runs "
    "differ by (tolerated by the addendum); still-area pulse 0.0356 / 0.0363; held frames 9.7 / 11.3 %; fur detail at frames 8, "
    "24, 120: 1.97 / 2.01, 1.91 / 1.89, 2.44 / 2.41; luma at frame 120 120.8 / 120.7; last frame against the last picture "
    "34.24 / 34.23 dB; background kept 0.759 / 0.759 (against dense at the same rung). By eye the same clip (task #1474's read "
    "of the crops and difference videos). VBench is not run: both scoring hosts did not answer at 01:12 PST."
)
others = (
    "Other cells, by the rows on record and the addendum: 5 s first keyframe (rung 41984) stays off, its pulse 0.043 against "
    "0.038 misses beyond the tolerance; 15 s text and 15 s first keyframe share rung 111616 and stay off, because first keyframe "
    "misses flicker (text 0.593 / 0.566, leaves 0.788 / 0.741) though text holds; 15 s first + last (rung 113664) has no clips yet."
)
commits = (
    f"Commits, on branch ttp/t1488-flash-dense-matmul-block-table-floor-on- in {WT}, on top of the reviewed Flash head "
    "297e7379abb5, not pushed: f0f2d48955fe and c7938e213166 (task #1474's floor, cherry-picked), 5bf7020359ab (the floor is "
    "Flash's own, by ladder rung; MINIMAX_H3_AGMM_TABLE_FLOOR=0 turns it off; other models read the table as before), "
    "98a330c029b2 (Flash serves 10 s first + last at rung 77824). 186 added lines."
)
not_known = (
    "Not known yet: "
    + unchanged
    + " Whether one more ladder rung fits in memory on a pipeline that adopted Flash after "
    "warm-up (by the code its first request at 77824 runs cold and drops the warm denoise traces once). VBench. Nothing is "
    "landed: the Flash port is not on origin/ltx-rt, so there is no land branch, checks, review, push or note to sulphur yet."
)
message = "\n\n".join(
    [
        "Task #1488, Flash 10 s first + last with the matmul block-table floor: built and measured on the device, not landed yet "
        "(the Flash port itself is not on ltx-rt).",
        "Device: " + onoff,
        recon,
        gap,
        bytes_,
        picture,
        others,
        commits,
        not_known,
        "Files: /home/smarton/fasth3/data/t1488/RESULT.txt (rows and byte compares), "
        "/home/smarton/fasth3/private/flash/RULE-port-add-1488.txt (the rule addendum, written 00:29 PST before any clip), "
        f"{ROOT}/tt-project/t1488/ (job scripts and logs).",
    ]
)

summary = (
    "The floor commits for HyperFlow Flash are built on the reviewed Flash head 297e7379abb5 (four code commits, head "
    "98a330c029b2) and the 10 s first + last cell is measured on blx04 on that exact head: floor on 15.16 s a call (mean of 3), "
    "off key 16.51 s, gain 1.36 s; off is byte-identical to the as-served Flash clips, on to task #1474's floor arm, whose "
    "picture rows hold with one tolerated miss (leaves flicker 0.164 / 0.158). "
    + unchanged
    + " Nothing is pushed: the Flash "
    "port is not on origin/ltx-rt (Update 1 bars the push until it is). CPU tests on the head: 324 passed, 3 skipped; the "
    "pre-commit hook check-models-do-not-import-tests fails on the base (models/tt_dit/tools/diffvae_bench.py:756, not mine) "
    "and was skipped for the commits.\nwhy this size: the head carries task 1456's unlanded Flash commits under its own; the "
    "own change is 186 added lines in four small commits.\n"
    + gap
    + " "
    + recon
    + " Conclusion: no Flash cell runs with the "
    "floor on ltx-rt yet; ready to land is 10 s first + last (15.06 s against the author's 15.22 s and 8.0 s). Export: rows "
    "from the raw export of lossless yuv420p frames. Disk: /home/smarton/fasth3/data/t1488 holds an 18 GB jit copy and three "
    "tree builds. CPU: tests and the post step ran through fasth3-cpu on blx04 (each under 2 min); no scoring on blx04."
)
cells = {
    "cell-list": "done: two notes at 00:40 PST (cells, served path: bucketed, traced, 4x8 ladder, MINIMAX_H3_DYNAMIC_LENGTH=0; "
    "the three 10 s first + last figures reconciled: 16.81 whole clip with encode, 16.45 the call as served, 16.15 "
    "the call at rung 77824 floor off)",
    "rule-addendum": "done: /home/smarton/fasth3/private/flash/RULE-port-add-1488.txt, 00:29 PST, before any clip",
    "floor-10s-first-last": "built and device-tested on head 98a330c029b2: on 15.16, off 16.51 s a call; bytes and picture "
    "rows as in the message; not landed (waits on the Flash port)",
    "floor-15s-text": "not on: shares rung 111616 with 15 s first keyframe, which misses flicker; needs a second dense run at 15 s",
    "floor-5s-first-keyframe": "not on: pulse 0.043 / 0.038 misses beyond the tolerance (rung 41984)",
    "floor-15s": "not on: first keyframe misses flicker (text 0.593 / 0.566, leaves 0.788 / 0.741); first + last (113664) has no clips",
    "unchanged-cells": unchanged,
    "checks": "not run: waits on the land branch (Flash port not on origin/ltx-rt)",
    "push": "not done: Update 1 bars it until the Flash pipeline file is on origin/ltx-rt",
    "sulphur-note": "not sent: goes with the landing",
}
self_check = {
    "tests_fail_on_base": "c3's tests on base c7938e213166: TypeError agmm_block_size() got an unexpected keyword argument "
    "'floor'; AssertionError (4, 6, 16) == (2, 7, 16); TypeError agmm_kwargs() takes 5 positional arguments but 6 were given; "
    "AttributeError no attribute '_table_floor_rungs'. c4's tests on base 5bf7020359ab (W=/home/smarton/fasth3/data/t1488/wt-base "
    "tmp/pt.sh models/tt_dit/tests/models/minimax_h3/test_flash_minimax_h3.py): 5 failed, 24 passed (assert 82688 == 77824; "
    "AttributeError no attribute '_ladder_with_floor_rungs' x 4). Head: 324 passed, 3 skipped over the five test files.",
    "device_on_exact_head": "jobs 020 (on) and 021 (off) ran tree-98a330c029b2; the log shows 'packed sequence 77690 -> bucket "
    "77824, 9728 rows/device' on and '-> bucket 82688, 10336 rows/device' off",
    "slop": "ttp slop --diff 297e7379abb5..HEAD: the change adds none of what the scan counts",
    "checks": "not run yet (no land branch)",
    "review": "not run yet: no review of a Flash change on a head with another task's unlanded commits (sa3)",
}
res = {
    "status": "waiting",
    "summary": summary,
    "message": message,
    "cells": cells,
    "self_check": self_check,
    "metrics": {
        "on_call_mean_s": 15.16,
        "off_call_mean_s": 16.51,
        "gain_s": 1.36,
        "on_call_median_s": 15.06,
        "off_call_median_s": 16.41,
        "author_s": 15.22,
        "gap_to_8s": 7.06,
        "added_lines": 186,
        "cpu_tests_passed": 324,
    },
    "artifacts": [
        "/home/smarton/fasth3/data/t1488/RESULT.txt",
        f"{ROOT}/tt-project/t1488/",
        "/home/smarton/fasth3/private/flash/RULE-port-add-1488.txt",
        f"{WT}/NOTES.md",
        "/var/log/tt-device-broker/2026-12-08_090613_020.log",
        "/var/log/tt-device-broker/2026-12-08_090926_021.log",
    ],
    "tried": [
        {
            "title": "matmul block-table floor at Flash's rung 77824 (10 s first + last)",
            "outcome": "kept",
            "result": "16.51 -> 15.16 s a call on the exact head; picture rows hold with one tolerated miss",
        },
        {
            "title": "floor at rung 41984 (5 s first keyframe)",
            "outcome": "shelved",
            "result": "6.28 -> 6.02 s but pulse misses",
        },
        {
            "title": "floor at rung 111616 (15 s text, 15 s first keyframe)",
            "outcome": "shelved",
            "result": "28.08 -> 26.63 and 28.43 -> 27.48 s; first keyframe misses flicker",
        },
    ],
    "context_gaps": [
        "Whether sulphur builds Flash fresh or adopts it on a warmed pipeline: decides whether the extra rung's "
        "memory fit needs a device check before the landing."
    ],
    "followups": [
        {
            "title": "Flash floor: 15 s first + last at rung 113664 (ladder + floor clips and rows)",
            "spec": "After task #1488's 10 s first + last landing: render 15 s first + last Flash on blx04 with the floor on at a "
            "padded rung 113664 against as served, seeds 44/42/43 from the same noise, rows by RULE-port-add-1488.txt; if "
            "they pass, add the rung to FLASH_TABLE_FLOOR_RUNGS in its own commit with a device test on the exact head.",
            "kind": "code",
        },
        {
            "title": "Flash floor: second dense run at 15 s to judge the rung 111616 flicker misses",
            "spec": "One more dense as-served arm of 15 s first keyframe Flash on blx04, seeds 44/42/43; the spread of the two dense "
            "runs sets the tolerance in a dated addendum 2; if 15 s first keyframe then passes, rung 111616 goes on in its "
            "own commit (covers 15 s text too).",
            "kind": "code",
        },
    ],
}
if mode == "both":
    res.update(
        {
            "waiting_for": "the device chain's unchanged-cell jobs on blx04 (job 023 and the base job, behind another task's jobs), "
            "then the Flash port on origin/ltx-rt (task 1457's push)",
            "retry_when": f"{ROOT}/tt-project/t1488/wake1488.sh",
            "retry_after_s": 900,
            "wake_tier": "light",
            "next_step": "This wake has work that needs the standard tier: a light wake hands off waiting with wake_tier standard "
            f"and retry_after_s 0, keeping this retry_when. Standard: read {WT}/NOTES.md's last sections, then tail -12 "
            "/home/smarton/fasth3/data/t1488/RESULT.txt. If HEAD vs BASE is not 2 of 2 byte-identical: quote the job "
            "log, fix the driver (tt-project/t1488, tp-commit) and rerun that arm. If it is and the Flash port is on "
            "origin/ltx-rt: land branch with f0f2d48955fe, c7938e213166, 5bf7020359ab, 98a330c029b2 only; rerun the "
            "cell's job if a file under it changed; ttp checks --target origin/ltx-rt; ponytail lane; ttp push; landed "
            "note; fasth3-gap-row; the sulphur note drafted in NOTES.md.",
        }
    )
elif mode == "chain":
    res.update(
        {
            "waiting_for": "the device chain's unchanged-cell jobs on blx04 (head job 023 queued behind another task's job, then the base job)",
            "retry_when": PROBE_CHAIN,
            "retry_after_s": 600,
            "wake_tier": "standard",
            "next_step": f"Read {WT}/NOTES.md's last section. tail -12 /home/smarton/fasth3/data/t1488/RESULT.txt: judge HEAD vs BASE "
            "(8-step HyperFlow and LightX2V clips byte-identical); a failed job: quote its log. Then wait on: "
            + PROBE_LAND,
        }
    )
else:
    res.update(
        {
            "waiting_for": "the Flash port on origin/ltx-rt (task 1457's push); then the land branch, checks, review and push",
            "retry_when": PROBE_LAND,
            "retry_after_s": 1800,
            "wake_tier": "light",
            "next_step": f"Read {WT}/NOTES.md's last section. Land branch off origin/ltx-rt with f0f2d48955fe, c7938e213166, "
            "5bf7020359ab, 98a330c029b2 only; rerun the cell's job if a file under it changed; ttp checks --target "
            "origin/ltx-rt; ponytail lane; ttp push; landed note; fasth3-gap-row; sulphur note. Needs a standard wake.",
        }
    )
json.dump(res, open(os.path.join(RUN, "result.json"), "w"), indent=1)
print("wrote", mode, len(message), len(summary))
