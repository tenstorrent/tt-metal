#!/usr/bin/env python3
"""t1482, cell fast-landing: the waiting hand-off of a worker run, written to $TTP_RUN_DIR/result.json.
`wait_handoff.py checks <run dir of the detached ttp checks>`: the wait on `ttp checks` of the landing head.
`wait_handoff.py push`: the wait on the detached `ttp push` (push.marker), with after-push.sh as on_pass_cmd.
Posts nothing; safe to run twice."""

import json, os, pathlib, sys

W = "/home/smarton/fasth3/tt-metal/tt-project/worktrees/t1482"
D = W + "/tt-project/t1482"
HEAD = (pathlib.Path(D) / "LAND.sha").read_text()[:40]
kind = sys.argv[1]
CELLS = "pixel-trim-s44 pixel-trim-s42 pixel-trim-s43 pixel-trim-pan pixel-ramp refine-arms fast-pan-const fast-crops fast-last-frame"
what = (
    f"the landing commit {HEAD[:12]} (colour mode const for the ErosMax fast stream cell, key MINIMAX_H3_REFINE_COLOR, "
    "off = as served byte for byte; rebased by hand onto ltx-rt 74111facfc6f after the push of its form 7e2d14559ea1 "
    "stopped on a rebase conflict: one hunk, task #1487's parameter and mine side by side, no logic line of either "
    "edited, so no new review by the coordinator's 10:16 EST update; 364 CPU tests pass on it and the lean lane "
    "passed on it with no finding)"
)
out = {
    "status": "waiting",
    "wait_kind": "self",
    "retry_after_s": 900,
    "wake_tier": "light",
    "cells": CELLS.split(),
    "artifacts": [
        W + "/NOTES.md",
        D + "/step1482.sh",
        D + "/push.sh",
        D + "/after-push.sh",
        "/home/smarton/fasth3/data/t1482/rebase.out",
        W + "/scratch/comparerebase2_1482.py",
        D + "/ponytail-3d4f3384d7bf.json",
        D + "/luma-reply.txt",
    ],
    "followups": [json.load(open(D + "/followup-luma.json"))],
    "metrics": {
        "landing_head": HEAD,
        "added_lines": 174,
        "device_job_on_head": "blx04 148 (chain jo)",
        "device_job_on_earlier_form_7e2d14559ea1": "blx04 111",
        "lean_lane": "pass, no finding",
        "cpu_tests_on_head": "364 passed",
    },
}
if kind == "checks":
    run = sys.argv[2]
    rc = pathlib.Path(run, "checks.rc")
    checks = (
        "passed, 4 checks"
        if rc.exists() and rc.read_text().strip() == "0"
        else "running detached or ended without a pass"
    )
    out.update(
        summary=f"Task #1482, cell fast-landing: nothing is pushed yet. This is {what}. `ttp checks --target "
        f"origin/ltx-rt` on it: {checks} ({run}). The spec's device test on the exact head, blx04 job 148 (chain jo, "
        "600 s preemptable through the broker, submitted 07:27 PST 12-08), has not ended; when it has, step1482.sh "
        "compares its clips with job 111's and the two-pass clip with job 012's frames through the new trim "
        "(scratch/comparerebase2_1482.py) and starts `ttp push` only on that pass. Sulphur's note ab375718822603d0 "
        "(luma of anchored clips) was answered once from records only (to be filed as 399b3f736e8f1c27): the records "
        "name no cause, hence the entry 'follow-up: luma offset of anchored clips, cause not on record'. The work ran "
        "under the exceptions for message ids 3815 and 3131/3135 and started nothing outside them. The other nine "
        "cells are finished with rows (NOTES.md).",
        waiting_for=f"blx04 job 148 (chain jo) on {HEAD[:12]} in the blx04 broker, and the detached ttp checks of it where they still run",
        retry_when=f"bash {D}/checks-probe.sh {run}/checks.rc",
        next_step=f"In the worktree {W}: `bash tt-project/t1482/step1482.sh` (one command: it reads the checks, starts "
        "the compare and the push when they passed and chain jo ended, or starts them again when they were stopped, and writes this run's waiting "
        "result.json itself; its last line says HANDOFF written, or JUDGE with what to read: then ask for wake tier "
        "standard with retry_after_s 0).",
    )
else:
    out.update(
        summary=f"Task #1482, cell fast-landing: `ttp checks` passed on {what}, blx04 job 148 on that exact head passed its "
        "compare (the 8 fast clips byte-equal to job 111's, the two-pass clip equal to job 012's frames through the new "
        "trim; /home/smarton/fasth3/data/t1482/rebase.out), and push.sh started `ttp push --detach` of "
        "it to ltx-rt. When the push ends, after-push.sh posts the landed note and the reply to sulphur's note "
        "e60ec25e985b0916, files the receipt of o569 and writes the done hand-off with all ten cells. The work ran under "
        "the exceptions for message ids 3815 and 3131/3135. The other nine cells are finished with rows (NOTES.md).",
        waiting_for=f"the detached ttp push of {HEAD[:12]} to ltx-rt (rebase and checks)",
        retry_when=f"bash {D}/push-probe.sh",
        on_pass_cmd=f"bash {D}/after-push.sh",
        next_step="Only if after-push.sh exits non-zero: run push-probe.sh and read its line. `not pushed` with exit 4 "
        "(a check failed): change no code, note the failing test ids, `ttp notify` at normal, hand off failed with the "
        "output. Exit 3 (rebase conflict) or 5 (the branch kept moving): ask for wake tier standard with "
        "retry_after_s 0. Killed (no outcome): bash tt-project/t1482/push.sh once more. A refused note: post it by "
        "hand from tt-project/t1482/sulphur-reply.txt (ttp note --reply e60ec25e985b0916). A push whose log says "
        "'running it here' and waits at the host's load over 3 min (coordinator, 10:08 EST 12-08): stop it (its own "
        "pid) and run push.sh again once `timeout 14 ssh -o BatchMode=yes -o ConnectTimeout=8 yyz2-d26u02 true` answers; "
        "checks.load_guard is never changed.",
    )
path = pathlib.Path(os.environ["TTP_RUN_DIR"]) / "result.json"
tmp = path.with_suffix(".json.new")
tmp.write_text(json.dumps(out, indent=1) + "\n")
os.replace(tmp, path)
print(f"waiting hand-off ({kind}) written: {path}")
