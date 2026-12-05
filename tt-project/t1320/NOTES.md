# Task 1320: ErosMax sign-text wobble and the chunk joins (order o497, message id 3131)

State at the hand-off of run 4806 (04:35 PST 2026-12-05). No tree change; measurement and notes only.

## Done
- Rule first: `/home/smarton/fasth3/private/erosmax-wobble-joins/RULE-WOBBLE.txt` (read-only; copy here; whole-file
  sha256 acc9b8c3...; additions only below dated lines, each with a hash line in `RULE-WOBBLE.sha256`).
- Saved lossless frames read on both scales (first.py's grey decode and the stored Y plane): `rows-saved*.json/.txt`,
  `rows-stream*.json/.txt`, `rows-l73*.json/.txt`. Tool `wobble1320.py`; inputs with sha256 in `clips.sha256` and
  `clips-stream.sha256`.
- Stream-shape pair old join against new join from the same latents (blx04 job 553 of task 1280 and job 720 of
  task 1316): `cmp-stream.txt` (CLEAN: frames outside phases 1..4 byte-equal), rows in `rows-stream*.txt`,
  PSNR/PCC in `psnr-stream.txt`.
- Exports (CPU, serving's x264 arguments, raw and with unsharp 0.5): `/home/smarton/fasth3/data/t1320/export/`
  (ledger changes 7350 and 7351, expire 2026-12-12).
- Page: `/home/smarton/fasth3/private/erosmax-wobble-joins/index.html` with `clips/` (10 clips, each colour window
  over its x8 difference video, all x264 veryfast crf 10 bframes=0 mbtree=0) and `stills/`. An AI looked; no person.
- Answer: `ANSWER.txt`.
- VBench quick dimensions of the stream pair's served exports: `vb.list`, logs in
  `/home/smarton/fasth3/data/t1320/vb/`.

## Not done, and why
- The device cells (old, new and float join of the start-picture clips from the same latents). Spec line 34 stops
  the task when `/home/smarton/fasth3/data` reads 1080 G or more: it read 1082, 1092, 1108, 1108 G (see ANSWER.txt for
  the times and `$TTP_RUN_DIR/du*.txt`). No device job was submitted and none is queued.

## Next step (one blx04 job, at most 600 s, preemptable; 2 if the saves do not fit)
- Driver: start from `tt-project/t1317/drive_t1317.py` and `run1317.sh` (as-served ErosMax switch set, clip json
  with `latent_sha256`) and `tt-project/t1299/{run1299.sh,chain1299.sh,blx04-submit.sh}`; hook
  `pipeline._decode_video` as `tt-project/t1236/drive_t1236.py` lines 234-272 does, to keep the final latents and
  each chunk's decode (`.npy` under `/home/smarton/fasth3/data/t1320/out/`).
- Arms in one model load: hedgehog ex4 start picture, seed 44, 10 s, 1344x768, v1t as served: one pass 6 Euler,
  one pass 4 Euler, two passes 8+3 LCM. Tree: ltx-rt tip (new join).
- Old join against new join needs no hook: the old-join decode is task 1236's saved `.yuv` (paths and sha256 in
  `clips.sha256`), the new-join decode is the tip's own clip. Latents and frames reproduce bit for bit across jobs
  and trees (task 1317's job 723 gave a two-pass clip byte-equal to task 1236's). Check each clip json's
  `latent_sha256` against task 1236's (two passes: 7c84733e30954915); then `cmp1320.py OLD.yuv NEW.yuv` must end
  with CLEAN (no frame outside phases 0..4 differs). Only the float join needs the kept latents or chunk decodes.
- Tree for the job: a copy of the ltx-rt tip's `models` as `tt-project/t1316/prep1316.sh` stages it (it ran job 720
  on 1f60777b73a1 with the t1140-land build); `tt-project/t1316/run1316.sh` lines 24-33 show the checks and the env.
- Before the submit: `du -s --block-size=1G /home/smarton/fasth3/data` (the spec's line is 1080 G; this run stopped
  on it), `tt-project/harness/bin/fasth3-box-health blx04`, `ttp occupancy blx04 --step test`, device-lint through
  this task's own `blx04-submit.sh`; 600 s, preemptable, never 1200. A `LINE:` note within 5 minutes of the submit.
- CPU: float join and old join from the kept chunk decodes with `tt-project/t1254/read1254.py` (`join_float`,
  `join_device`) and `tt-project/t1299/join1299.py`; exports and rows with `wobble1320.py` (see `stream1320.sh`).
- Verdict by RULE-WOBBLE.txt: dF = F(old) - F(new) over F(old) on lossless, raw and sharp; floor F(new) - F(float).
