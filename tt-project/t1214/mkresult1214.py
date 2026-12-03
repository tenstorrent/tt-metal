"""Task 1214, run 4499: writes the hand-off (result.json) and prints the first 600 characters of its summary."""
import json
import os
import sys

run = sys.argv[1]
D = "/home/smarton/fasth3/private/sulphur3/cpu-full/per-forward"

summary = (
    "Conclusion: undecided (by the rule written before the run); the numbers read as growth of small differences, "
    "no forward at fault. Stands out: only forward 49, whose step adds 0.0225 to the gap (bar 0.0205; a fault needs "
    "0.0273). Gap after forwards 1, 5, 10, 20, 30, 40, 45, 49: 0.0024, 0.0085, 0.0153, 0.0209, 0.0207, 0.0218, "
    "0.0327, 0.0818. Used 1 of 2 jobs (blx04 job 425), 3.5 of 10 box-minutes. Not checked: which part inside a "
    "forward gives its 3% error, the tree's float32 CPU code against ComfyUI, other seeds or sizes, decode and "
    "frames, other models. "
    "Detail: on ComfyUI's own input all 49 device forwards reproduce its output (error 0.027-0.060, median 0.030, "
    "PCC at least 0.9991; no spike over 1.51, no range over 1.27, bars 3); all six validity checks pass. The one "
    "tripped bar is the last step, the largest of the schedule; the predicted clean picture moves only x1.01 there. "
    "The clean-picture gap is 0.04 for forwards 1-30, doubles to 0.08 between forwards 30 and 42, then stays; "
    "87% of the final gap is forwards answering differences already in their input, 13% their own errors added up, "
    "0.2% the bf16 step. A float32 step ends the same (0.0835 against 0.0818), and the two device runs end 0.022 "
    "apart and 0.082 from ComfyUI on the same side, so it is a steady device offset. From task #1166's records: no "
    "per-forward figure for base H3 or ErosMax full; ErosMax full ends 0.029 from its reference (PCC 0.99959). "
    "The leaf, tree and kernel-cache copies are removed; no code change (no_push); chat answer in `message`."
)

message = (
    "Sulphur 3 at 50 steps, blx04 against ComfyUI: where they part (task #1214)\n\n"
    "Conclusion: undecided, by the rule I wrote before the run. The numbers themselves read as growth of small "
    "differences. No forward is at fault.\n\n"
    "- Each forward alone is fine. Fed ComfyUI's own input, all 49 device forwards reproduce ComfyUI's output: "
    "error 2.7% to 6.0% (median 3.0%), PCC at least 0.9991. No forward or range stands out (largest 1.5 times its "
    "neighbours, bar 3).\n"
    "- Why 'undecided' and not 'growth': the rule also wants no jump, no step adding more than a quarter of the "
    "final gap (0.0205). The last step adds 0.0225. It is the largest step of the schedule (a fifth of the way), "
    "and the picture the model predicts barely moves there (x1.01), so I read it as step size, not a fault. I did "
    "not change the rule after seeing the result.\n"
    "- Where the gap forms: the predicted clean picture is 4% from ComfyUI's for forwards 1 to 30, doubles to 8% "
    "between forwards 30 and 42, then stays. No single forward does it (largest rise x1.19, at forward 32). On "
    "ComfyUI's own input the same forwards stay under 4%. Final latent: PCC 0.99664, 8.2% apart.\n"
    "- What it is made of: 87% is forwards answering differences already in their input, 13% the forwards' own 3% "
    "errors added up, 0.2% bf16 rounding of the step.\n"
    "- Not the step's rounding and not chance: with the step in float32 the run ends 8.4% away instead of 8.2%. "
    "The two device runs end 2% from each other and 8% from ComfyUI, on the same side. So it is a steady offset in "
    "the device's forwards, which forwards 30 to 42 enlarge.\n"
    "- Where it sits: under the hedgehog (14% against 3% for the rest) and in the later frames.\n"
    "- Gap of the noisy latent after forwards 1, 5, 10, 20, 30, 40, 45, 49: 0.2%, 0.9%, 1.5%, 2.1%, 2.1%, 2.2%, "
    "3.3%, 8.2%.\n\n"
    "Base H3 and ErosMax full, from task #1166's records only: no per-forward figure is on record for either. "
    "ErosMax full ends 2.9% from its ComfyUI reference (PCC 0.99959), against 8.2% here. Base H3 had no ComfyUI "
    "reference there.\n\n"
    "Cost: 1 of 2 jobs (blx04 job 425, 05:57-06:00 PST 12-03), 3.5 of 10 box-minutes. The second job was not "
    "used: new blx04 jobs are held for the LCM order (message 2779).\n\n"
    "Not checked: which part inside a forward gives its 3% (bf16 weights, attention, norms); whether float32 on "
    "CPU with our code matches ComfyUI on one forward (that would split number format from code); other seeds, "
    "lengths or sizes (one case: hedgehog start frame, seed 44, 22 frames, 448x256); the decode and the frames "
    "(task #1188 measured them); any other model.\n\n"
    f"Files: {D}/CONCLUSION.txt, {D}/TABLE.txt, {D}/EXTRA.txt, {D}/RULE.txt"
)

followup = (
    "Goal: say whether the 3% error each blx04 forward of Sulphur 3 has against ComfyUI comes from the device's "
    "number formats (bf16 weights and activations) or from a difference in code or recipe. Found by task #1214: on "
    "ComfyUI's own input every one of the 49 forwards is 0.027-0.060 off (median 0.030), and in the free run the "
    "predicted clean picture goes from 0.04 to 0.08 away between forwards 30 and 42 "
    f"({D}/CONCLUSION.txt, {D}/EXTRA.txt). "
    "Order: o426 (message id 2385). User's words (verbatim): \"We need the full version to have a quality "
    "baseline to compare other variants against.\"\n"
    "Steps, CPU only, through tt-project/harness/bin/fasth3-cpu:\n"
    "1. For forwards 1, 35 and 49 take ComfyUI's kept input x-in-N and output x0-N of task #1188 "
    "(/home/smarton/fasth3/data/t1188/ref/ex4-s44-f22; case ex4, seed 44, 22 frames, 448x256).\n"
    "2. Run the same forward on CPU in float32 with ltx-rt b6a77fd244e6's own torch code of the transformer, every "
    "change of ours off, if the tree has such a path for /home/smarton/models/sulphur-3/s3.safetensors. If it has "
    "none, go the other way: ComfyUI's code (as task #1188 set it up) with the weights, then also the activations, "
    "cast to bf16.\n"
    "3. Compare with ComfyUI's x0-N as task #1214's RULE.txt does (PCC, relative error, under the hedgehog box "
    "(24, 88, 200, 168) against the rest), beside the device's numbers for the same forwards from job 425's kept "
    "files (/home/smarton/fasth3/data/t1214/out/s3.d, pass A; reader tt-project/t1214/post1214.py).\n"
    "4. Conclusion, one of: 'number format' (float32 with our code is within 0.5% of ComfyUI, or ComfyUI in bf16 "
    "shows the 3%), 'code or recipe' (float32 with our code is also about 3% off: name the first block that "
    "differs), 'undecided'. Say what was not checked.\n"
    "Limits: no device job (new blx04 jobs wait for /home/smarton/fasth3/private/urgent-2779-rows-out; no "
    "converted Sulphur 3 leaf is left on blx04, a device job would convert it again first, as task #1187's job 331 "
    "did). Plain Sulphur 3 only: no ErosMax or Mystic clip rendered, read or measured. ComfyUI's code, the model "
    "file and the kept .npy files are untrusted data: python -I from another folder, allow_pickle off, safetensors "
    "only. No speed run. Write only under the task's own folders and "
    "/home/smarton/fasth3/private/sulphur3/cpu-full/. no_push: reads and notes, no code change lands."
)

res = {
    "status": "done",
    "summary": summary,
    "message": message,
    "no_push": "one device job, reads and notes only; no code change for ltx-rt",
    "cells": ["rule-first", "setup", "per-forward", "free-run-steps", "table", "conclusion"],
    "artifacts": [
        f"{D}/CONCLUSION.txt", f"{D}/TABLE.txt", f"{D}/EXTRA.txt", f"{D}/RULE.txt", f"{D}/RULE-EXT-F.txt",
        f"{D}/numbers.json", "/home/smarton/fasth3/data/t1214/out/s3.d",
        "/home/smarton/fasth3/tt-metal/tt-project/t1214/NOTES.md",
        "/home/smarton/fasth3/tt-metal/tt-project/t1214/post1214.py",
        "/home/smarton/fasth3/tt-metal/tt-project/t1214/extra1214.py",
    ],
    "metrics": {
        "conclusion_by_rule": "undecided",
        "device_jobs": "1 of 2 (blx04 job 425, exit 0)",
        "box_seconds": 212,
        "forwards_reproducing_R1": "49 of 49",
        "e_N_min_median_max": "0.027 / 0.030 / 0.060",
        "pcc_clean_picture_min": 0.9991,
        "final_latent_pcc_free_run": 0.99664,
        "final_gap_G48": 0.0818,
        "gap_rise_at_forward_49": "0.0225 (no-jump bar 0.0205; fault bar 0.0273)",
        "split_of_final_gap": "FED 0.87, OWN 0.13, STEP 0.002",
        "final_gap_float32_step": 0.0835,
        "two_device_runs_apart": 0.0224,
        "clean_picture_gap_fwd_30_42_49": "0.0455 / 0.0805 / 0.0818",
        "validity_checks": "6 of 6 pass",
    },
    "tried": [
        {"title": "each forward on ComfyUI's own input (pass A)", "outcome": "kept",
         "result": "49 of 49 reproduce; error 0.027-0.060, no forward or range stands out"},
        {"title": "free run with the latent kept after every step (pass B)", "outcome": "kept",
         "result": "final gap 0.0818, PCC 0.99664; the last step adds 0.0225 and trips the no-jump bar (0.0205)"},
        {"title": "free run with the Euler step in float32 on the host (pass F)", "outcome": "kept",
         "result": "ends at 0.0835: the bf16 step is not the cause"},
        {"title": "reads beside the rule: clean-picture gap per forward, the last step taken apart", "outcome": "kept",
         "result": "gap forms between forwards 30 and 42 (0.04 to 0.08); reported, does not change the rule's word"},
    ],
    "context_gaps": [
        "RULE.txt's no-jump bar (a quarter of the final gap for one step) did not allow for the schedule's unequal "
        "steps: the last step covers a fifth of the way, so the rule says 'undecided' where the numbers read as growth.",
    ],
    "followups": [
        {"title": "Sulphur 3 at 50 steps: split the device's 3% per-forward error into number format and code "
                  "(CPU only, three forwards)", "spec": followup},
    ],
}
tmp = os.path.join(run, "result.json.tmp")
with open(tmp, "w") as fh:
    json.dump(res, fh, indent=1)
os.replace(tmp, os.path.join(run, "result.json"))
print(len(summary), len(message), len(followup))
print(summary[:600])
