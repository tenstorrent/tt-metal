#!/usr/bin/env python3
"""t793: the per-run part of the hand-off for mkresult.py (what is not measured, result fields). Final state, run 3085."""
import json, sys
out = sys.argv[1]
left = ("Not measured here: HyperFlow with stage lines (its rows are #772's) and the all-sparse arm at 6 s (still derived: 4.3 s). "
        "The 6 s, 5 s, fl2v and all-sparse cells were planned for exabox but ran on blx04 (one 10-minute broker job, 811, 451 s): "
        "a 6 s cell cannot finish in a 10-minute job on exabox, where each untimed warm-up generation takes 135-169 s against about 30 s on blx04. "
        "The exabox run gave the paired 10 s row (4 device jobs of at most 10 minutes, 28.5 node-minutes used) and was then ended. "
        "Clip times on blx04 carry a VAE decode swing of up to 1 s or more per rep while the host is busy (load average about 115); the per-step figures are steady to a few ms.")
e = {"rows": [], "recon": [], "dist": [], "left": left, "result": {
 "summary": "The scoreboard is complete: all seven cells of the spec are measured with stage lines (10Eros-Max 10 s, 6 s, 5 s and fl2v 6 s; LightX2V 10 s and 6 s; standard H3 50 steps 6 s), plus the 10 s arm with all four forwards sparse, and every paired row reconciles to a residue of 0.000 s. New in this run: standard H3 (blx04 job 797: 60.25 s dense, 43.67 s Sol, 1.42x per step), the paired 10Eros-Max 10 s row from exabox (Slurm 240611: 10.51 -> 8.56 s, 1.43x), and blx04 job 811 with four cells in one model load (6 s 5.47 -> 4.62 s, 1.36x; 5 s 4.63 -> 3.70 s, 1.26x; fl2v 6 s 6.17 -> 6.52 s, 1.21x, Sol clip slower because of a busy-host VAE decode; 10 s all-sparse 8.09 s against 8.66 s default Sol). No row meets either line: the closest to NVIDIA's 3.73 s is 8.00 s (2.14x), and the best sparse-step ratio is 1.43x against the 1.55x line. The exabox run was ended because its 10-minute jobs cannot finish a 6 s cell; no job over 10 minutes was queued. Notes and the plan rows in t775 are committed; o93 progress and receipt recorded. Per-arm progress was not added to the driver (a blx04 cell runs whole in one process, and a row from arms of two jobs would break the one-job rule).",
 "artifacts": ["tt-project/t793/NOTES.md", "tt-project/t775/NOTES.md", "tt-project/t793/alt2.plan", "tt-project/t793/alt2.results", "tt-project/t793/exafetch.sh", "tt-project/t793/mkresult.py", "tt-project/t793/table793alt.py",
               "/home/smarton/fasth3/data/t793/out_alt", "/home/smarton/fasth3/data/t793/out_exa"],
 "metrics": {"eros_10s_dense_s_exabox": 10.51, "eros_10s_sol_s_exabox": 8.56, "eros_10s_step_ratio_exabox": 1.43,
             "eros_10s_sol_s_blx04": 8.66, "eros_10s_solall_s_blx04": 8.09, "eros_10s_first_forward_sparse_saving_s": 0.44,
             "eros_6s_dense_s": 5.47, "eros_6s_sol_s": 4.62, "eros_6s_step_ratio": 1.36,
             "eros_5s_dense_s": 4.63, "eros_5s_sol_s": 3.70, "eros_5s_step_ratio": 1.26,
             "eros_fl2v_6s_dense_s": 6.17, "eros_fl2v_6s_sol_s": 6.52, "eros_fl2v_6s_step_ratio": 1.21,
             "h3_50step_6s_dense_s": 60.25, "h3_50step_6s_sol_s": 43.67, "h3_50step_step_ratio": 1.42,
             "lightx2v_10s_dense_s": 12.21, "lightx2v_10s_sol_s": 9.85, "lightx2v_6s_dense_s": 6.17, "lightx2v_6s_sol_s": 5.02, "lightx2v_step_ratio": 1.43,
             "closest_to_nvidia_10s_x": 2.14, "blx04_jobs_batched": 4, "blx04_box_minutes_batched": 23.7, "exabox_device_jobs": 4, "exabox_node_minutes": 28.5},
 "tried": [
  {"title": "Sol default against dense, 10Eros-Max 10 s, paired in one exabox job (240611)", "outcome": "kept", "result": "10.51 -> 8.56 s; step 1.43x; residue 0.000 s"},
  {"title": "Sol with all 4 forwards sparse against default Sol, 10Eros-Max 10 s, blx04 job 811", "outcome": "kept", "result": "8.66 -> 8.09 s; first forward 1.88 -> 1.44 s; residue 0.000 s"},
  {"title": "Sol default against dense, 10Eros-Max 6 s and 5 s, blx04 job 811", "outcome": "kept", "result": "6 s 5.47 -> 4.62 s (1.36x); 5 s 4.63 -> 3.70 s (1.26x); residue 0.000 s"},
  {"title": "Sol default against dense, 10Eros-Max fl2v 6 s, blx04 job 811", "outcome": "kept", "result": "6.17 -> 6.52 s (step 1.21x, saving 0.58 s hidden by +0.77 s VAE decode on a busy host)"},
  {"title": "Sol default against dense, standard H3 50 steps 6 s, blx04 job 797", "outcome": "kept", "result": "60.25 -> 43.67 s; step 1.42x; residue 0.000 s"},
  {"title": "6 s cells on exabox in 10-minute jobs", "outcome": "rejected", "result": "1 of 5 cells in 4 device jobs; a 6 s cell needs about 700 s there (warm-ups 135-169 s each)"}],
 "context_gaps": [
  "The 04:57 PST update allows exabox jobs up to 30 minutes, but the worker rules cap every device job at 600 s on every path, the 03:28 PST chat line says exabox jobs stay at 10 minutes, and tt-project/exabox/submit.sh:96 still refused --time above 10. I queued no longer job; the cells left ran on blx04 in one 10-minute broker job.",
  "Item 3 of that update (progress per arm) conflicts with the rule that both arms of a row come from ONE job; not added, since on blx04 a cell never spans jobs."],
 "outcome": "kept",
 "followups": []}}
json.dump(e, open(out, "w"), indent=1)
