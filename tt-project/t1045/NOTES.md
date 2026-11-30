# t1045: same-resolution refine pass, 10Eros-Max v1.0 Turbo (order o278, no_push)

All times PST, 2026-11-30.

## What runs
- Tree: tt-metal commit 4dd5215c522ca005507889234727e1adc3a0d9cb (the served tree's commit), model file
  /home/sulphur/models/v1/v1t.safetensors (read only). Dense: `H3_SOL_ATTN=0`, `MINIMAX_H3_LOWRES_STEPS=0`.
- `drive_t1045.py` (device driver), `run1045.sh` (job script), `blx04-submit.sh` (my copy of the submit script),
  `chain1045.sh` (one label a chain: `dense`, `served`), `cases.json` (c4, c1: seed 42, refine seed 1042; alley:
  seed 6, refine seed 1006), `post1045.py` (CPU: numbers, stills, pairs, judge, page), `shim/ffmpeg` (one decode
  thread for every ffmpeg the measuring starts).
- Raw data: /home/smarton/fasth3/data/t1045/out/4dd5215c522c/ (results.jsonl, progress.jsonl, clips, latents).
- Result folder: /home/smarton/fasth3/private/dense-parity-v1t/refine-same-res/ (RULES.txt written 04:14-04:16
  before any clip, sha256 615f861deb404eec3907d14d0505cb2246eb9eb7be9cf3071d0b356ac55bdcd7: never rewritten).
- Card workflow: /home/smarton/fasth3/data/t1045/dl-workflow/wf.json (sha256 45f82f55...; untrusted data, read
  with `python -I` only).

## State
- 04:22 chain `chain1045` launched with `ttp detach` (pid 1129165; rc file
  tt-project/state/runs/3784/chain1045.rc; its own files chain1045.{state,log,results,done} here).
- 04:22 blx04 job 608 submitted (dense.1, 600 s, preemptable), queued behind 606 (quad) and 607 (#1039).
- 04:38 the 10 reference clips are measured (shimmer.jsonl); they match the chat agent's values.
- 04:40 `post1045.py numbers` extended: the chain calls it after the job(s); it measures our clips a group (case,
  forwards) at a time, sends a `ttp note "result: ..."` per group, writes
  /home/smarton/fasth3/data/t1045/first.done once c4's 8-forward group is measured, then the look sheets
  (numbers.done), the side-by-side pairs, bgstab, judge.json and a first page (post.done).
- 04:44 job 607 (#1039, 10 min) runs since 04:42; 608 (mine) is next, expected 04:52-05:02; 609 (sulphur) behind it.
  Hand-off `waiting` on first.done or chain1045.done (run 3784). The post step's whole path (numbers, notes,
  stills, pairs, bgstab, judge, page) was dry-run tested in a scratch folder with stand-in clips.
- Like-for-like: every clip is 1344x768, 24 fps, 243 frames, but the Chili reference clips carry another encode
  (H.264 High, crf 17, deblock on) than our pipeline's clips (Constrained Baseline, crf 20, no deblock): name it
  in looks.json `encode_note`; do not repeat the export-encode comparison.
- Ranks entry `"1045": 2` in harness/bin/fasth3-blx04-ranks.json (harness commit a8f5eafd): remove at the hand-off.

## Next steps
1. When first.done exists: read chain1045.results and results.jsonl (a failed job: its last 20 log lines and first
   error line first). Controls check: c4 8-forward Euler control's worst tenth against 0.040 (turbo8e-c4); over
   15% apart and the dense chain used one job: launch the served cross-check after `ttp occupancy blx04 --step test`:
   `ttp detach chain1045-served --idle-ok "waits on the blx04 broker" -- bash tt-project/t1045/chain1045.sh
   4dd5215c522ca005507889234727e1adc3a0d9cb served 1`. Else say why not.
2. When post.done exists: the AI look on the sheets in stills/ (RULES.txt questions), write looks.json, run
   `harness/bin/fasth3-cpu python_env/bin/python t1045/post1045.py page`, check REFINE.txt line 1 against RULES.txt.
3. Hand-off: ranks line out, tp-commit, result.json with the table as `message`, `no_push`, `cells`.
