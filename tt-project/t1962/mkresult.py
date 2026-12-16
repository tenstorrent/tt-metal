#!/usr/bin/env python3
"""Build task 1962's result.json: mkresult.py <status> <landed sha or -> [retry_when]"""
import json, os, sys

status, sha = sys.argv[1], sys.argv[2]
retry_when = sys.argv[3] if len(sys.argv) > 3 else None
landed = sha != "-"
C = "https://github.com/tenstorrent/tt-metal/commit/"
link = "[%s](%s%s)" % (sha[:12], C, sha[:12]) if landed else "land head a4828ebf596f (not on ltx-rt yet)"
cutA = "[30858a50f7c5](%s30858a50f7c5)" % C

head = (
    "The start-noise cut is on ltx-rt as %s: " % link
    if landed
    else "The start-noise cut passed its device job and is being pushed to ltx-rt (%s): " % link
)
message = (
    head
    + "the request's start noise and the low-res stage's start rows are now made on a host thread while the device encodes the prompt. "
    "No switch, nothing for serving to set.\n\n"
    "Device job (blx04 through its broker, job 030, 05:18-05:22 PST 12-16, both arms in one process on the same pictures and noise, "
    "ErosMax fast first + last, 10 s 1344x768, 3 small + learned upscale + 2 full forwards, LCM, seeds 42-44, 6 timed clips an arm, host load 25-28):\n\n"
    "| | before (in line) | with the thread | saved |\n|---|---|---|---|\n"
    "| whole clip, all 6 pairs | 8.711 s | 8.574 s | 0.137 s |\n"
    "| whole clip, new pictures | 8.822 s | 8.648 s | 0.174 s |\n"
    "| whole clip, pictures seen before | 8.600 s | 8.501 s | 0.099 s |\n"
    "| the part the cut moves (host work before the first forward, plus the first small step) | 1.003 s | 0.905 s | 0.098 s |\n"
    "| picture and sound | | | byte-identical in 6 of 6 pairs |\n\n"
    "Pass line (0.05 s a clip or more, byte-identical): passed. I count the cut as 0.10 s a clip: that is the part it moves, it is positive in all six pairs "
    "(0.043 to 0.151 s) and it equals the profile's 0.032 + 0.066 s from task #1954. The other 0.04 s of the whole-clip difference sits in the first full forward "
    "(2.488 against 2.451 s), inside that step's own spread (2.42 to 2.52 s), so I do not claim it.\n\n"
    "One thing to know when reading the rows: the second block of a round gets the same pictures as the first, and the tree then reuses their encode "
    "(0.04 s against 0.29 s). The mirrored block order cancels this over the two rounds, but one round alone shows +0.32 s and the other -0.05 s; the table above splits by it.\n\n"
    "Reconcile (thread arm): encoder 0.41 + picture encode 0.17 + audio 0.06 + set-ups 0.68 + forwards 6.01 (3 x 0.713 + 2 x 1.930) + decode 1.22 + other 0.03 = 8.58 s "
    "against 8.574 s measured; residue under 0.01 s (rounding). Earlier A/B of the same stage: none on record; the profile bucket (0.098 s) and this A/B (0.098 s) agree.\n\n"
    "Gap: the base was 8.45 s after cut A (%s, measured on yyz2-c21u08). With this cut about 8.35 s there (not measured there again: the ErosMax staging on that box was removed, "
    "and blx04 at host load 25-28 reads the same clip with new pictures at 8.82 s before the cut and 8.65 s with it). Left to 8.0 s: about 0.35 s; to the older 3.7 s: about 4.65 s. "
    "Open cut: the LCM step on the device for the 3 non-last steps, estimated 0.2-0.3 s, not byte-identical, so it needs its verdict and background lines; "
    "it runs as its own task since 05:09 PST. After it about 0.05-0.15 s would be left to 8.0 s, with no further host cut on my list "
    "(the learned upscale is open: not yet known whether the host or the device bounds it).\n\n"
    "Not covered: text requests and reference-picture requests still make their low-res start rows on the main thread (about 0.066 s); a follow-up names it.\n\n"
    "Checks: the new CPU test fails on the tree before the cut and passes on the head; the four check suites pass on the exact head a4828ebf596f that the device job ran; "
    "independent review: ship, no blocking finding. Rows: /home/smarton/fasth3/data/t1962/out/g1-1/rows.jsonl (copy on the task branch, tt-project/t1962/g1-rows.jsonl). "
    "The voice-bug order (o954) changed nothing in this work beyond the queue order on blx04."
) % cutA

summary = (
    ("Landed %s on ltx-rt" % sha[:12] if landed else "Push of a4828ebf596f to ltx-rt started (ttp push --detach)")
    + ": the request's start noise (draw_request_latents) and a frame job's low-res start rows (lowres_noise_rows) run on a one-thread host pool beside the prompt encode. "
    "blx04 broker job 030 (both arms in one process, blocks main/thread/thread/main, seeds 42-44): 8.711 s in line against 8.574 s with the thread (0.137 s); "
    "the part the cut moves 0.098 s (all six pairs positive), equal to the profile's 0.098 s; picture and sound byte-identical in 6 of 6 pairs. "
    "ttp checks passed on a4828ebf596f, ponytail lane pass (one nit). Order o954 (the voice bug) touched only the queue order on blx04; nothing changed for it. "
    "The gap row beyond-list now holds 0.13 s (0.03 of cut A + 0.10 of this cut), because the row keeps one number."
)

r = {
    "status": status,
    "summary": summary,
    "message": message,
    "outcome": "landed" if landed else "kept",
    "artifacts": [
        "/home/smarton/fasth3/data/t1962/out/g1-1/rows.jsonl",
        "/home/smarton/fasth3/data/t1962/out/g1-1/run-1216-051815.log",
        "tt-project/t1962/ on branch ttp/t1962-continue-erosmax-plain-fast-first-last-1 (kit, g1-rows.jsonl), NOTES.md",
        os.path.join(os.environ["TTP_RUN_DIR"], "ponytail.json"),
        os.path.join(os.environ["TTP_RUN_DIR"], "checks.log"),
    ]
    + ([C + sha[:12]] if landed else []),
    "metrics": {
        "clip_s_in_line": 8.711,
        "clip_s_thread": 8.574,
        "saved_s_whole_clip": 0.137,
        "saved_s_changed_parts": 0.098,
        "byte_identical_pairs": "6 of 6 (picture and sound)",
        "host_load": "25-28",
        "device_job_s": 271,
        "gap_to_8.0_s": 0.35,
        "gap_to_3.7_s": 4.65,
    },
    "tried": [
        {
            "title": "start noise and low-res start rows on a host thread beside the prompt encode (cut G)",
            "outcome": "kept",
            "result": "0.098 s a clip in the part it moves, 0.137 s whole clip, byte-identical 6 of 6",
        }
    ],
    "self_check": {
        "spec_steps": {
            "thread started before the text encode, joined at first use, draw order kept, no switch": "done (pipeline_minimax_h3.py, pool h3_request_noise)",
            "CPU test that the threaded path gives the same bytes": "done: test_the_request_noise_is_drawn_on_the_host_while_the_prompt_is_encoded (2 cases)",
            "one blx04 broker job, baseline and arm in one job, seeds 42-44, sha per pair": "done: job 030, 271 s, timeout 600, device-lint first, reason line set; block order main/thread then thread/main",
            "pass line 0.05 s, byte-identical": "passed: 0.098 s (parts), 0.137 s (clip), 6 of 6 pairs",
            "checks, device test on the exact head, ponytail, ttp push, landed note": "checks and device job on a4828ebf596f; ponytail pass; "
            + ("landed %s, landed note sent" % sha[:12] if landed else "push running"),
            "reconcile / gap / ab-check lines": "in the message; fasth3-reconcile exit 0 for the table and for the bucket",
        },
        "new_test_fails_on_base": "/tmp/t1962-base-proof.sh (the new test against origin/ltx-rt's pipeline file): '2 failed, 192 deselected in 122.71s', assert [False] == [True]; on the head: 439 passed, 2 skipped over test_lowres_steps, test_decode_order, test_conditioning, test_policy, test_prompt_reuse",
        "ponytail": "verdict pass on a4828ebf596f (opus, fresh context): one nit (the new test waits 60 s a case before it fails on the base), no block",
        "slop": "ttp slop --diff clean",
        "new_decision_functions": "none added: the change reuses draw_request_latents and lowres_noise_rows as they are and the executor pattern of the refine noise (h3_refine_noise)",
        "o954": "the voice-bug order touched this task only in the queue order on blx04 (one FastH3 job at a time); nothing changed in the code or plan for it",
    },
    "context_gaps": [
        "the driver's picture shifts repeat a picture across the blocks of a round, so the tree's picture-encode reuse (0.25 s) rides on one arm per round; the mirrored order cancels it, but a per-round read misleads. The next A/B kit should give each block its own pictures or warm both."
    ],
    "followups": [
        {
            "title": "H3: low-res start rows on the host thread for text and reference-picture requests too (estimated 0.066 s a clip, byte-identical)",
            "kind": "code",
            "spec": "After task #1962 (the request's start noise on a host thread beside the prompt encode, pool h3_request_noise in models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3.py) only a frame job that asked for the low-res stage gets its low-res start rows (lowres_noise_rows, 0.066 s in task #1954's profile) from the thread; text requests and ref2va still cut them on the main thread in _denoise_lowres. Do: submit the cut for those requests too where the stage's size is known before the prompt encode, keep the draw order so picture and sound stay byte-identical, no switch; extend the CPU test test_the_request_noise_is_drawn_on_the_host_while_the_prompt_is_encoded to a text request. One blx04 broker job with the kit of tt-project/t1962/ (drive1962.py, run1962.sh, blx04-submit.sh, chain1962.sh on branch ttp/t1962-continue-erosmax-plain-fast-first-last-1), a text clip instead of first + last, each block with its own pictures or seeds so no encode reuse rides on one arm. Pass line 0.05 s a clip, byte-identical. gap: clip time against the target (8.0 s for the 10 s clip, message id 3131; 3.7 s of the older order); each open cut with seconds per clip, measured or estimated; the gap left. ab-check: each bucket beside the earlier A/B of the same stage (task #1962: 0.098 s a clip for both draws on first + last); profiler overhead a bucket; a gap is reconciled or named. blx04 reason: the ErosMax staging on yyz2-c21u08 was removed (message id 6511).",
        }
    ],
}
if landed:
    r["no_push"] = (
        "the code reached ltx-rt through this task's own ttp push from the land branch ttp/t1962-land: %s; the task branch holds only notes and the A/B kit on top of the same change"
        % sha[:12]
    )
if status == "waiting":
    r.update(
        waiting_for="the detached ttp push of a4828ebf596f to ltx-rt",
        retry_when=retry_when,
        retry_after_s=900,
        wake_tier="light",
        next_step="report the push: ttp push --result <marker>; then the landed note, fasth3-gap-row beyond-list 0.13 <sha> 1962, the note to sulphur, result.json (python3 /tmp/t1962-mkresult.py done <sha>; a copy is tt-project/t1962/mkresult.py)",
    )
p = os.path.join(os.environ["TTP_RUN_DIR"], "result.json")
with open(p + ".tmp", "w") as f:
    json.dump(r, f, indent=1)
os.replace(p + ".tmp", p)
print(p, status, len(message))
