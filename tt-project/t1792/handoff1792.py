#!/usr/bin/env python3
"""handoff1792.py OUT.json [extra.json]  (task 1792): write the waiting hand-off of run 7104.
extra.json, if given, holds keys that replace or add to the ones below (message, summary, metrics...)."""
import json, sys

R = "/home/smarton/fasth3/tt-metal"
D = "/home/smarton/fasth3/data/flash-authors-ref"
out = {
    "status": "waiting",
    "summary": (
        "All four device dumps of our Flash port are done on yyz2-c21u08 with per-forward outputs saved, before 21:00 PST: "
        "6-step grid text and first + last (dense, sparse on forwards 2-4, sparse on forwards 3-6, plain), 4-step grid text "
        "and first + last (dense, sparse 2-3, sparse 2-4, plain); every arm ok, plain and dense give the same latent and frames. "
        "First row against the authors' fp32 CPU code (text, seed 42, 4 s 1344x768, same start noise, forward 1 of 6): "
        "video velocity PCC 0.9977 (relative error 6.8 %), latent after the forward PCC 1.0000 (0.32 %), audio velocity PCC 0.9996. "
        "Our sparse arms against our own dense arm (text, 6 forwards): sparse 2-4 final latent PCC 0.847, sparse 3-6 0.955. "
        "The authors' CPU renders run on (about 26 min a forward): 6-step text about 19:10 PST, first + last about 22:10 PST, "
        "4-step text about 00:10 PST, first + last about 02:15 PST. A detached watcher (watch1792) makes the rows of each case "
        "when its reference is DONE and reports progress; the wake only reads them. "
        "model card: Flash's card and the authors' code run dense attention on every forward at 4, 6 or 8 steps; no sparse scheme. "
        "verdict: open until the rows are in. gap: served Flash (dense, 6 forwards) 13.76-14.05 s text (prompt padded to 73728) and "
        "14.77-15.11 s first + last (77824) against 8.0 s for the 10 s clip; open cut on record: sparse on forwards 2-4, 11.43-11.78 s "
        "text (about 2.3 s saved, about 3.4-3.8 s left); this task measures no seconds. reconcile: open until the rows are in. "
        "sources: authors' repo Video-Rebirth/hyperflow-h3-flash dc67ea77de77 (schedule.py:24-29, pipeline.py:50, 165-175), "
        "ltx-rt 46dfa072d6a5 pipeline_minimax_h3_flash.py:76-80. conclusion: open."
    ),
    "message": "",
    "waiting_for": "the authors' CPU render of the text case (6-step grid) on yyz2-c21u08's host CPUs; the watcher watch1792 then makes its rows",
    "retry_when": f"bash {R}/tt-project/t1792/probe1792.sh {R}/tt-project/state/runs/7104/watch1792.rc",
    "retry_after_s": 7800,
    "wake_tier": "standard",
    "wait_kind": "detached job",
    "eta": "19:20 PST",
    "next_step": (
        "Read tt-project/t1792/NOTES.md (last section). For the case the probe names: read "
        f"{D}/rows/<case>-forwards.txt and {D}/rows/<case>-clip-<arm>.txt, look at the sheets in {D}/rows/<case>-clip-<arm>/ "
        "(frames 8, 24, 60, last) before any number, post the ROWS note, `ttp obligation progress` for o879 and o885, "
        f"`touch {D}/rows/<case>.read`, and hand off waiting on the same probe for the next case."
    ),
    "no_push": "measurement, tables and notes only: nothing of this task goes to ltx-rt",
    "cells": ["card-statement", "records", "ours-latents"],
    "artifacts": [
        f"{R}/tt-project/t1792/NOTES.md",
        f"{R}/tt-project/t1792/ (drive1792.py, devjob1792.sh, devsend1792.sh, cmp1792.py, clipcmp1792.py, rows1792.sh, watch1792.sh, probe1792.sh)",
        f"{D}/rows/ (rows as they are made)",
        "yyz2-c21u08:/mnt/raid/smarton/fasth3-t1792/dev-out/{text,fl,text4,fl4}/ (per-forward dumps), cmp/text-forwards.txt",
        f"{R}/tt-project/state/runs/7104/ (devtext4.log, devfl4.log, rows1.log, own3.log, watch1792.log)",
    ],
    "metrics": {
        "text6_forward1_velocity_pcc_dense_vs_authors": 0.9977,
        "text6_forward1_velocity_rel_err_pct": 6.83,
        "text6_forward1_latent_pcc": 1.0000,
        "text6_forward1_latent_rel_err_pct": 0.32,
        "text6_forward1_audio_velocity_pcc": 0.9996,
        "text6_t2_vs_own_dense_final_latent_pcc": 0.8473,
        "text6_nv_vs_own_dense_final_latent_pcc": 0.9547,
        "device_job_seconds": {"text6": 133, "fl6": 125, "text4": 107, "fl4": 113},
        "minutes_a_forward_cpu": 26,
        "due_text_6": "about 19:10 PST",
        "due_first_last_6": "about 22:10 PST",
        "due_text_4": "about 00:10 PST",
        "due_first_last_4": "about 02:15 PST",
    },
    "tried": [
        {"title": "per-forward compare on the box instead of fetching the dumps", "outcome": "kept",
         "result": "0.5 GB of dumps a case stay on the box; cmp1792.py ran there rc 0 in under a minute"},
        {"title": "exabox CPU batch as a second render host", "outcome": "shelved",
         "result": "weights are staged there, but the venv, the authors' code and the stage are not; the budget left does not carry the set-up"},
    ],
    "context_gaps": [
        "Task 1801's `FLASH4 tree:` note was not out when the 4-forward dumps had to run: the 4-forward mode was built from its branch's driver (drive1801.py)",
        "devsend1792.sh run returns rc 255 when its ssh drops while the box job runs on: the lock is then free about 45 s early (happened once, 17:00:35 PST)",
    ],
    "followups": [],
}
if len(sys.argv) > 2:
    out.update(json.load(open(sys.argv[2])))
assert out["message"], "no message for the chat"
tmp = sys.argv[1] + ".tmp"
json.dump(out, open(tmp, "w"), indent=1)
import os
os.rename(tmp, sys.argv[1])
print("written", sys.argv[1], len(out["message"]), "chars of message")
