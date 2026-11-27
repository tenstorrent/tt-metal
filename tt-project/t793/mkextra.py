#!/usr/bin/env python3
"""t793: the per-run part of the hand-off (rows added since mkresult.py's fixed ones, what is left, result fields)."""
import json, sys, time
out, eta_epoch = sys.argv[1], int(sys.argv[2])
left = ("Still unmeasured: 10Eros-Max 5 s (124 frames; NVIDIA 1.65 s), 10Eros-Max fl2v 6 s, and the 10 s arm with all 4 forwards sparse. "
        "They are in one blx04 chain of 10-minute broker jobs (job 811 is the first; the 6 s row above came from it) and run in the gaps between users' jobs. "
        "They were planned for exabox, but a 6 s cell cannot finish in a 10-minute job there: each untimed warm-up generation takes 135-169 s on that node against about 30 s on blx04. "
        "The exabox run gave the paired 10 s row and was then ended (4 device jobs, 40 node-minutes).")
e = {"rows": [], "recon": [], "dist": [], "left": left, "result": {
 "summary": "New measured rows this run: standard H3 50 steps 6 s (blx04 job 797: dense 60.25 s, Sol 43.67 s, step 1203 -> 850 ms = 1.42x), 10Eros-Max 10 s with both arms in one exabox job (Slurm 240611 on bh-glx-120-a07u08: dense 10.51 s, Sol 8.56 s, step 2161 -> 1513 ms = 1.43x) and 10Eros-Max 6 s with stage lines (blx04 job 811: dense 5.47 s, Sol 4.62 s, 1053 -> 774 ms = 1.36x). All three reconcile to a residue of 0.000 s. The exabox run was ended: its 10-minute jobs cannot finish a 6 s cell (warm-ups of 135-169 s), the wrapper still refuses --time above 10 and the harness caps device jobs at 600 s, so the last cells (5 s, fl2v 6 s, 10 s all-sparse) run on blx04 through the broker in chain chain793alt2. Notes committed (ff7a250c90c4); o93 progress recorded, no receipt yet. Per-arm progress was not added to the driver: on blx04 a cell runs whole in one process, and a row from arms of two jobs would break the one-job rule.",
 "waiting_for": "blx04 broker chain chain793alt2 (plan alt2.plan): the 10Eros-Max cells left, in 10-minute preemptable jobs behind users' jobs",
 "retry_when": "bash tt-project/t793/probe793.sh",
 "retry_after_s": 900,
 "wake_tier": "standard",
 "wait_kind": "self",
 "eta": time.strftime("%Y-%m-%d %H:%M PST", time.gmtime(eta_epoch - 8 * 3600)),
 "artifacts": ["tt-project/t793/NOTES.md", "tt-project/t775/NOTES.md", "tt-project/t793/alt2.plan", "tt-project/t793/exafetch.sh", "tt-project/t793/probe793.sh", "tt-project/t793/mkresult.py",
               "/home/smarton/fasth3/data/t793/out_alt", "/home/smarton/fasth3/data/t793/out_exa", "commit ff7a250c90c4 (fasth3-opt, tt-project notes)"],
 "metrics": {"eros_10s_dense_s_exabox": 10.51, "eros_10s_sol_s_exabox": 8.56, "eros_10s_step_ratio_exabox": 1.43,
             "eros_6s_dense_s": 5.47, "eros_6s_sol_s": 4.62, "eros_6s_step_ratio": 1.36,
             "h3_50step_6s_dense_s": 60.25, "h3_50step_6s_sol_s": 43.67, "h3_50step_step_ratio": 1.42,
             "lightx2v_10s_dense_s": 12.21, "lightx2v_10s_sol_s": 9.85, "lightx2v_6s_dense_s": 6.17, "lightx2v_6s_sol_s": 5.02, "lightx2v_step_ratio": 1.43,
             "blx04_jobs_batched": 4, "exabox_device_jobs": 4, "exabox_node_minutes": 40},
 "tried": [
  {"title": "Sol default against dense, 10Eros-Max 10 s, paired in one exabox job", "outcome": "kept", "result": "10.51 -> 8.56 s; step 1.43x; residue 0.000 s"},
  {"title": "Sol default against dense, 10Eros-Max 6 s, blx04 job 811", "outcome": "kept", "result": "5.47 -> 4.62 s; step 1.36x; residue 0.000 s"},
  {"title": "Sol default against dense, standard H3 50 steps 6 s, blx04 job 797", "outcome": "kept", "result": "60.25 -> 43.67 s; step 1.42x; residue 0.000 s"},
  {"title": "6 s cells on exabox in 10-minute jobs", "outcome": "rejected", "result": "1 of 5 cells in 4 device jobs; a 6 s cell needs about 700 s there (warm-ups 135-169 s each)"}],
 "context_gaps": [
  "The 04:57 PST update allows exabox jobs up to 30 minutes, but the worker rules cap every device job at 600 s on every path, the 03:28 PST chat line says exabox jobs stay at 10 minutes, and tt-project/exabox/submit.sh:96 still refuses --time above 10. I did not queue a longer job; the cells left run on blx04 instead.",
  "Item 3 of that update (progress per arm) conflicts with the rule that both arms of a row come from ONE job; not added, since on blx04 a cell never spans jobs."],
 "followups": []}}
e["result"]["retry_after_s"] = 900
json.dump(e, open(out, "w"), indent=1)
