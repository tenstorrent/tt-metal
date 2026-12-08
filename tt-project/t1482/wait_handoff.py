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
    "off = as served byte for byte; on task #1487's 15bb9b9ec960; blx04 job 111 on this exact head passed its compare "
    "with job 012, the lean lane passed on it with two notes)"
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
    ],
    "metrics": {
        "landing_head": HEAD,
        "added_lines": 174,
        "device_job_on_head": "blx04 111",
        "lean_lane": "pass, 2 notes",
    },
}
if kind == "checks":
    run = sys.argv[2]
    out.update(
        summary=f"Task #1482, cell fast-landing: nothing is pushed yet. `ttp push` asks for `ttp checks` on {what}; "
        f"those checks run detached ({run}) and were parked at blx04's host load gate (load 60-88 on 32 cores from other "
        "tasks' work, none of it mine). The work ran under the exceptions for message ids 3815 and 3131/3135 and "
        "started nothing outside them; no device job is left to run. The other nine cells are finished with rows (NOTES.md).",
        waiting_for=f"the detached ttp checks of {HEAD[:12]} (a host test slot on blx04, or the spill host once task #1476 proved it)",
        retry_when=f"bash {D}/checks-probe.sh {run}/checks.rc",
        next_step=f"In the worktree {W}: `bash tt-project/t1482/step1482.sh` (one command: it reads the checks, starts "
        "the push when they passed or starts them again when they were stopped, and writes this run's waiting "
        "result.json itself; its last line says HANDOFF written, or JUDGE with what to read: then ask for wake tier "
        "standard with retry_after_s 0).",
    )
else:
    out.update(
        summary=f"Task #1482, cell fast-landing: `ttp checks` passed on {what} and push.sh started `ttp push --detach` of "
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
        "hand from tt-project/t1482/sulphur-reply.txt (ttp note --reply e60ec25e985b0916).",
    )
path = pathlib.Path(os.environ["TTP_RUN_DIR"]) / "result.json"
tmp = path.with_suffix(".json.new")
tmp.write_text(json.dumps(out, indent=1) + "\n")
os.replace(tmp, path)
print(f"waiting hand-off ({kind}) written: {path}")
