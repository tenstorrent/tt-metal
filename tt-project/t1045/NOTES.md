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

- 04:52 job 608 ended clean (390 s, all 24 clips, results.jsonl 26 records with the two warm-ups). No second job:
  every clip fit, and the c4 8-forward Euler control's worst tenth is 0.039 against the served clip's 0.040 (-2.5%).
- 04:54-04:57 c4 measured and sent as two `result:` notes: 8+3 Euler miss (spike height -8.7%, worst tenth -10.3%),
  8+3 LCM pass (-22.2%, -23.3%), 6+3 Euler pass (-20.3%, -21.2%), 6+3 LCM pass (-32.5%, -33.3%); detail up 2-7%;
  Chili c4: 0.017 / 0.032 / 0.0300; the LCM arms land at 0.032-0.033 worst tenth, 0.031-0.032 spike height.
- 04:59 run 3792: the measuring step (pid 2756817, nice 19, 4 threads) goes on with c1 and alley, a group in about
  3 min; then the look sheets (numbers.done), pairs, bgstab, judge.json, first page (post.done). The CPU rule update
  of 04:25 is acked; this run starts no CPU job beside it. Hand-off `waiting` on numbers.done.
- 05:08 all 12 cells measured and sent as `result:` notes: 9 of 12 pass RULES.txt; 8+3 LCM, 6+3 Euler and 6+3 LCM
  pass in c4, c1 and alley; 8+3 Euler misses in all three. The refine pass adds 5.5-6.8 s of render time.
- 05:14 run 3795: the 04:55 update is acked (job 608 is the only device job, no further arms, line 1 says a refine
  pass is not part of Chili's recipe, CPU steps at nice 19 with at most 4 threads). AI look on the 24 sheets done:
  `looks.json` written (no arm softer; the drop is small on stills, never larger). Ranks entry removed (harness
  commit 46293d55). Ledger entries #6736 (data folder) and #6737 (deliverable folder) exist.

- 05:21 post.done; the page stage rerun with looks.json (nice 19, fasth3-cpu). REFINE.txt (148 lines) line 1: "same-
  resolution refine lowers the spike height: yes (9 of 12 cells pass the rule ...)" and it says a refine pass is NOT
  part of Chili's recipe; it agrees with RULES.txt (sha256 615f861d..., unchanged). index.html: 46 video tags, 24
  stills, no missing link; every background row inside the limit; the arm carries the first pass's sound.
- 05:25 `result:` note sent, receipt on o278 recorded. c1 6+3 Euler's refine forwards ran at 2.41 s each against
  1.77-1.90 s in the other 11 cells: its +6.8 s is the outlier, the others add 5.5-5.9 s. Cause not known: the host
  load was 59-75 for every clip of the job (60.8 for this one), so load alone does not explain it.
- 05:36 correction note sent: 8+3 Euler's misses are c4 by spike height (-8.7%), c1 by both, alley by worst tenth (-6.0%).
- 05:27 hand-off `done`, outcome shelved, no_push: nothing lands; no second device job and no further arms.

## Next steps
None: the task is handed off `done` (run 3795). The table is REFINE.txt in
/home/smarton/fasth3/private/dense-parity-v1t/refine-same-res/, the page index.html beside it.
