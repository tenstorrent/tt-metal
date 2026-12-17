# Task 2056 notes (decode tile overlap 32 on Flash voice + picture, LightX2V h3-fast, HyperFlow)

## State 2026-12-17 01:47 PST (run 8349, after its 3rd compaction; read this first)

Done in run 8349
- Private pair folders complete for all three models (both arms' clips, seam, worst, hair f0/f8 2x crops, side by
  side): /home/smarton/fasth3/private/t2056/{flash,hf,lx}/. ROWS 'folder complete' notes sent for hf and lx.
- HANDOVER.md written (working file, NOT sent: no note to sulphur from this task; all three wait for ltx-rt-mac's
  look, message ids 7077 / 7080). HF_STATUS and LX_STATUS placeholders still to fill.
- Orders 7079 / 7080 / 7083 / 7085 acked: no model ended or called failed; motion named beside lines 5 / 6; rows go
  in the result's message (one line per arm: seeds, baseline clip, arm clip, seconds); Console line per model; the
  Sol-Attn stack job of 7085 is not this task's and is not started here.
- Lane yyz2-c21u08 fell out at 01:35 PST: broker status 'device HELD, refused to tenants: device recovery: chip(s)
  left PCIe bus'; from 01:36 PST no ssh banner through the forward (rc 255). `lane2056c` ended rc 75, hf-b10 and
  lx-b10 not sent there. No reset, reboot or tunnel by us.
- So both 10-at-once jobs go to blx04's broker with a reason line: body `job2056-b10m.sh <lx|hf> 570`, chain
  `chain2056-b10m.sh lx hf` (state /home/smarton/fasth3/data/t2056/<m>-b10.state, steps in chain-steps.log there,
  rows in out/<m>-b10/rows.jsonl). drive2056.py `_run_batch` now skips an arm whose `batch` row the root already
  has: hf (22 clips x 20.3 s) does not fit one 600 s job, so its first job runs arm srv and is cut before ov32
  (exit 7), the chain sends again and the second job runs ov32. lx fits one job (about 400 s).

Running (detached from run 8349)
- `b10m2056`: rc file tt-project/state/runs/8349/b10m2056.rc, log .../b10m2056.log. lx-b10 try 1 = blx04 broker
  job 349, submitted 01:43:49 PST (first submit refused at 01:43:11: 2 jobs of another owner waited).
- `vbcpu2`: CPU VBench of hf and lx on yyz2-d26u08, rc file tt-project/state/runs/8349/vbcpu2.rc; 16 of 24 parts
  done at 01:45 PST (hf motion_smoothness parts take about 730 s each).

Since then (01:55 PST)
- Line 8 on CPU HOLDS for hf and lx (vbcpu2 rc 0; judge output read/<m>/judge-vbcpu.txt): hf subject 0.96939 against
  bar 0.96588, background 0.95477 / 0.95068, motion smoothness 0.99220 / 0.99204; lx subject 0.96664 / 0.96620,
  background 0.95243 / 0.94958, motion smoothness 0.99106 / 0.99092. Both: VERDICT pass-so-far, no miss; lines 3
  and 10 are looks (done, no seam, halves alike).
- Coordinator 01:46 PST: hf-b10 both arms in the same job. drive2056.py got `T2056_BATCH_FIT=1` (job2056-b10m.sh
  sets it): where 10 an arm does not fit the job, both arms take the largest equal count that fits (row `fit`).
  New driver and body are in /home/smarton/fasth3/data/t2056/job/ (the running chain sends hf with them).
- Result message parts: /home/smarton/fasth3/data/t2056/result/lines-<m>.txt (one text line per pass line, made by
  result/lines.py from the judge tables).

Next steps (step 1 is done)
1. vbcpu2.rc exists: `cd /home/smarton/fasth3/data/t2056/read/<m> && cat vb/*.log vbcpu/*.log > vb.all` (CPU last)
   for hf and lx, then `tt-project/harness/bin/fasth3-cpu python_env/bin/python tt-project/t2056/judge2056.py
   <m> --vbench /home/smarton/fasth3/data/t2056/read/<m>/vb.all` -> line 8 on CPU, verdict (a miss is a miss with
   numbers; nothing is ended).
2. b10m2056.rc exists: `python3 /tmp/b10sum_2056.py lx|hf` (or read out/<m>-b10/rows.jsonl: `batch` rows per arm),
   chain-steps.log; a failed job: last 20 log lines and first error line. Book seconds:
   `tt-project/harness/bin/fasth3-box-hours add blx04 2056 <s> <what>` per job (Flash job 341, about 510 s, too
   if not booked).
3. Fill HF_STATUS / LX_STATUS in HANDOVER.md; fix its line 14 (lane pair jobs ran task 2054's export
   tree-d6bd9cd803a3 with build-91b739f8f40b; blx04 jobs ran tree-0f426385c2fe).
4. PASSLINE.md: append line 8 on CPU, the lane's fall-out and blx04 route (hf one arm per job), b10 outcomes.
5. result.json in the run dir of the run that finishes: `message` with rows per model, clip paths one line per
   arm, motion named, Console line, Flash line-4 miss as a miss, folders, HANDOVER.md path, no note sent; cells;
   no_push. Commit with tp-commit; `tp-commit --check` lists none of ours.

## State 2026-12-17 01:13 PST (run 8344, hand-off `waiting`; read this first)
Done in this run after the section below:
- Flash (a) CPU rescore done (yyz2-d26u08): subject 0.91290 (bar 0.90960), background 0.94084 (bar 0.94015), motion
  smoothness 0.99466 (bar 0.99451): all hold. With (b) and (c): go ahead under rule 3135, line 4 stays a MISS in every
  table. ROWS note for Flash sent 01:09 PST.
- Flash 10-at-once: `job2056-b10.sh`, `chain2056-b10.sh` (copies of the pair kit; out/flash-b10, state flash-b10.state,
  done file chain-flash-b10.done), detached as `flashb10` 01:09 PST. Its first submits were refused by the lint while
  another owner's job waited on blx04 (the log's `submit refused (try N)` lines). Rows: out/flash-b10/rows.jsonl,
  `batch` row per arm (dev_per_clip_s, ready_per_clip_s). If the chain ended without a job: start it again when
  blx04 has no other owner's job waiting (same detach line, another name).
- lx pair (lane job of send lx-2, complete 01:07:32 PST, chain rc 0): decode 1.399 s at 64, 1.193 s at 32 (0.206 s);
  clip 11.145 against 10.946 s (0.199 s); 4 forwards, per forward 2.294 / 2.298 s. Readers, judge and device VBench
  run detached as `afterlx` (`after2056.sh lx`: read/lx/judge.txt, then judge-vb.txt).
- hf: every line but 8 holds; `vbhf` (device VBench) still out at 01:10 PST.
Exact next steps:
1. hf: when vbhf.rc is 0: `cat read/hf/vb/*.log > read/hf/vb.all` (under /home/smarton/fasth3/data/t2056),
   `fasth3-cpu python_env/bin/python tt-project/t2056/judge2056.py hf --vbench .../vb.all | grep -E '^\| *8 \||VERDICT'`;
   a line within 0.002 of its bar: CPU rescore (`FASTH3_SCORE_BEAN_HOST=yyz2-d26u08 fasth3-score --bean --list`, list
   like read/flash/vbcpu.list). ROWS note for hf. On a pass: `ttp detach lane2056c --step none --idle-ok "waits on the
   yyz2-c21u08 broker" -- bash tt-project/t2056/chain2056-box.sh hf-b10` (about 502 s of 540: tight; exit 7 = cut,
   the chain sends again).
2. lx: read read/lx/judge.txt and judge-vb.txt (afterlx.log has the verdict lines); looks: private/t2056/lx/seam-s*-*.png
   (line 3) and worst-s*.png (line 10); hair pairs (hair2056.py) only if line 4 misses; ROWS note; on a pass
   `chain2056-box.sh lx-b10` (after hf-b10, one lane job at a time).
3. Flash b10 rows when flashb10.rc exists (check the job: exit 0, both arms' `batch` rows, 0 cache misses).
4. HANDOVER.md in tt-project/t2056 (not sent): per passing model the key `H3_VAE_TILE_OVERLAP=32` per worker type,
   lowest ltx-rt commit 86f0e94e2667 (+ a40c38868afc, db64696263a9, a55b182e028f, 91179de6a19a), `git merge-base
   --is-ancestor 86f0e94e2667 <commit of the tree serving runs>` (still to read), serving pins nothing off for these
   workers (h3.py:273 EROS_V1_VAE_ENV only for ErosMax V1; hotswap.py:437,520-530 sets, worker.py:8072-8090 unsets on
   a switch), warm one decode at 32 (first decode: Flash 2.5 s against 1.2 s, hf 1.33 against 1.20 s). Flash: the
   line-4 miss and its numbers in the first lines.
5. PASSLINE.md "After the clips": add lx and hf outcomes with their times. Box-hours rows for the lane jobs and
   blx04 jobs. Machine ledger entry #11409 (lane folder) stays open while the lane folder is needed.

## State 2026-12-17 01:09 PST (run 8344, after its 7th compaction)
- hf pair (lane job 435, 275 s): judge says pass-so-far, no deciding miss. Lines 1, 2 hold (own luma x srv: columns
  1.007 / 1.009 / 1.021, rows 1.010 / 1.009 / 1.003; d widest step columns 1.224 / 1.339 / 1.481, rows 1.633 / 1.730 /
  1.500, bar 2.48). Line 3 look HOLDS (nine seam pictures read, 2x and 8x contrast: no visible seam at the marked edge,
  arms look the same). Line 10 look HOLDS (worst-s42/43/44.png at frames 175 / 108 / 180: no visible difference).
  Lines 4-7 and 9 hold (numbers in the section below). Line 8 waits on `vbhf` (device VBench, detached; no rc at 01:07).
  Seconds: decode 1.394 s at 64, 1.201 s at 32 (0.193 s); clip 20.314 against 20.138 s.
- lx pair: chain `lane2056b` (tag lx-2) at its pre line since 01:01:54 PST, no rc at 01:07 (the lane broker runs it and
  the vbhf job one after the other).
- Flash CPU rescore `vbflashcpu`: SCORE_DONE 6 of 6 about 01:07 PST. Next: `cat read/flash/vb/*.log
  read/flash/vbcpu/*.log > read/flash/vb.all`, `judge2056.py flash --vbench .../vb.all`, then the Flash decision of the
  00:38 PST update ((a) VBench, (b) and (c) hold already).
- Next after that: hf line 8 when vbhf.rc is 0 (cat read/hf/vb/*.log > vb.all; judge hf --vbench), ROWS notes,
  lx readers when lane2056b.rc exists, b10 jobs for the models that pass, HANDOVER.md, result.json.

## State 2026-12-17 01:08 PST (run 8344, after its 5th compaction)

- hf pair DONE on the lane: broker job 435 (yyz2-c21u08), exit 0, 275 s, 00:51-00:56 PST, 8 forwards, each arm a block,
  0 cache misses on timed clips, warm twins bit-equal. Decode 1.394 s (64: 1.401 / 1.393 / 1.389) against 1.201 s
  (32: 1.195 / 1.212 / 1.197): saving 0.193 s. Clip 20.314 against 20.138 s. FIRST note written. Readers started
  (`readhf`, detached); then judge2056.py hf, the looks, vblist2056.sh hf + fasth3-score --device.
- lx send 1 failed by the driver's guard (49 forwards); `broker/lx-1.skip` written, `failed` removed on the lane and
  here, driver fixed (num_inference_steps = 5 for lx), files staged again (no cpu lock: Quad held it; note written),
  chain `lane2056b` (models: lx) launched 01:06 PST: rc file tt-project/state/runs/8344/lane2056b.rc.
- 10 at once WRITTEN (not run yet): drive2056.py `T2056_BATCH=10` (`_run_batch`: per arm one untimed clip, then seeds
  42-51 back to back, arm order srv then ov32, `ready` rows from one host thread, one `batch` row per arm, `complete`
  only with both arms); run2056-box.sh takes `lx-b10` / `hf-b10` (out/<model>-b10, rows only); chain2056-box.sh takes
  them too: `ttp detach <name> --step none --idle-ok "waits on the yyz2-c21u08 broker" -- bash
  tt-project/t2056/chain2056-box.sh hf-b10`. Flash b10 on blx04 still needs job2056.sh / chain2056.sh variants.
- Flash (a): device VBench: subject consistency holds; background consistency (0.94213 against bar 0.94111) and motion
  smoothness (0.99466 against 0.99451) are within 0.002 of their bars: CPU rescore `vbflashcpu` on yyz2-d26u08 out
  (rc file tt-project/state/runs/8344/vbflashcpu.rc; logs read/flash/vbcpu/*.log). When 0: cat vb/*.log vbcpu/*.log
  > vb.all (CPU last), judge2056.py flash --vbench vb.all. (b), (c) hold. All three hold -> Flash b10 on blx04 and
  the hand-over file with the line-4 miss in its first lines; else Flash closed.
- Next: judge hf; lx reads when lane2056b ends; b10 jobs for the models that pass; hand-over file; result.json.

## State 2026-12-17 00:56 PST (run 8344, after its 4th compaction)

- lx send 1 (lane broker job 428, 00:44:50-00:47:58 PST, exit 6, 182 s) FAILED by the driver's own guard, no device
  error: `RuntimeError: srv s41: overlap {'tile_overlap': 64, ...} (want 64), 49 forwards`. drive2056.py passed no step
  count and a plain LightX2V adapter then runs the base default of 50 steps. Serving passes NFE + 1 = 5
  (ltx-server h3.py TURBO_ADAPTERS, turbo_steps). Fix: `num_inference_steps=FORWARDS + 1` for lx in `_build`
  (HyperFlow keeps None: its own grid of 8 forwards). Then: `broker/lx-1.skip`, remove `out/lx/failed` on the lane
  and locally, stage again (only after chain `lane2056` has ended: its pre-check compares the staged hashes), then
  `ttp detach lane2056b --step none --idle-ok "waits on the yyz2-c21u08 broker" -- bash tt-project/t2056/chain2056-box.sh lx`.
- hf send 1 went out 00:48 PST in chain `lane2056` (rc file tt-project/state/runs/8344/lane2056.rc when it ends; the
  chain ends with 6 because lx failed, even when hf completes).
- Flash (a): `vbflash` ended rc 0 at about 00:53 PST; logs read/flash/vb/*.log. Next: judge with --vbench.
- 10 at once (the meaning of task 2055, tt-project/t2055/b10_2055.py): `T2056_BATCH=10` mode of drive2056.py with
  its own root out/<m>-b10: per arm one untimed clip (seed 41), then 10 timed clips (seeds 42-51) back to back with
  the kept encodes cleared, dev_end_s per clip since the arm's t0, sha and YUV export on one host thread behind it,
  one `batch` row an arm (dev_per_clip_s, ready_per_clip_s); an arm is cut before it starts, never inside. Body
  variants: run2056-box.sh <m> <budget> b10 (lane), job2056.sh 570 b10 and chain2056.sh b10 (blx04, Flash).
  Estimate Flash: load 63 + first clip 43 + 10 x 16.3 + 17 + 10 x 16.1 = about 450 s of 570.

## State 2026-12-17 00:50 PST (run 8344)

- Lane staged 00:40 PST without the cpu lock (coordinator's 00:38 PST update; nice 19, noted). Ledger entry of the
  lane folder: `ttp machines change` #11409 (undo `ssh yyz2-c21u08 rm -rf /mnt/raid/smarton/fasth3-c21u08/t2056`,
  expires 12-20 00:40 PST).
- Chain `lane2056` (lx then hf) detached 00:40 PST: log and rc in tt-project/state/runs/8344/lane2056.{log,rc};
  steps in /home/smarton/fasth3/data/t2056/lane-chain.state; clips land in /home/smarton/fasth3/data/t2056/out/<lx|hf>.
  A later run that finds the rc file of a dead run: relaunch the same chain (it adopts the broker job from its state).
- Flash follow-up (coordinator 00:38 PST; the line-4 miss stays a miss): (c) hair crop pairs hold, (b) both looks hold
  (PASSLINE.md "After the clips"). (a) VBench device scoring detached as `vbflash` 00:47 PST
  (`fasth3-score --device --list /home/smarton/fasth3/data/t2056/read/flash/vb.list`; logs read/flash/vb/*.log).
  Next: `cat read/flash/vb/*.log > read/flash/vb.all; judge2056.py flash --vbench read/flash/vb.all`; a line within
  0.002 of its bar gets a CPU rescore (`fasth3-score --list`, never yyz2-c31u02 01:00-06:00 PST). All three hold ->
  Flash 10 at once on blx04's broker (both arms in one job, each arm a block) and the hand-over file with the missed
  line in its first lines; any fails -> Flash closed.
- Per lane model once its job is complete: check the log (overlap 64/32 seen, forwards, 0 cache misses, first clip
  against its twin), `bash tt-project/t2056/read2056.sh <m>`, `secs2056.py <m>`, `judge2056.py <m>`, the looks of
  lines 3 and 10, hair pairs on a line-4 miss (`hair2056.py <m> <seed> x,y`, window from hair-find-s<seed>.jpg),
  `vblist2056.sh <m>` + device scoring, ROWS note, on a pass the 10 at once on the lane's broker and the hand-over.

## State 2026-12-17 00:35 PST (end of run 8338; hand-off `waiting` on the cpu lock of yyz2-c21u08)

### Flash voice + picture (cell flash-voice-pair): DONE, verdict MISS on line 4, no 10 at once, no hand-over
- blx04 broker job 325 (23:56:35-00:01:36 PST, exit 0, 301 s booked), one process, tree 0f426385c2fe (ltx-rt tip),
  build 91b739f8f40b. Plan was alternated per seed (srv42 ov32-42 ov32-43 srv43 srv44 ov32-44) after 2 warm rounds
  per overlap. Kept encodes forgotten before every clip. Every timed clip: 0 program cache misses, overlap seen
  64 / 32, 6 forwards, 243 frames, sound bit-equal, no trace release line.
- Arm switch check (coordinator 00:20 PST): first forward 2.549-2.561 s on every timed clip, after a switch or not
  (the arms share the denoise), so no clip is left out of the steady rows.
- Seconds (secs2056.py flash; host load 25-30): decode section srv 1.413 s, ov32 1.210 s, saving 0.203 s
  (per seed 0.197 / 0.207 / 0.205); decode device part 0.67-0.69 s against 0.55-0.58 s; joining 0.01 s both.
  Clip 16.308 against 16.095 s (encodes paid every clip: that is why it is above the 15.40 s on record);
  per forward 2.37 s both arms. Gap to 8.0 s: 8.3 s at 64, 8.1 s at 32 with encodes paid.
- Lines (judge2056.py flash, table in /home/smarton/fasth3/data/t2056/tmp/judge-flash.md; rerun to rebuild):
  PSNR 43.72 / 43.46 / 43.78 dB; line 1 own-luma seam ratio at 32's column borders 1.087 / 1.014 / 1.018 (bar 1.10),
  row borders 1.000 / 0.983 / 1.004; line 2 widest step of the difference 0.946 / 0.577 / 0.705 at 32's columns and
  0.839 / 0.868 / 0.700 at rows (bar 2.48); line 6 background swim ratio 0.990 / 1.017 / 1.000 (bar 1.10);
  motion row +0.73 / +0.35 / +0.23 %; loudness equal.
  **MISS line 4**: hair band at frame 0 (share of the start picture) srv 0.9235 / 0.9208 / 0.9091, ov32 0.9125 /
  0.9149 / 0.9019: seed 42 is 0.0110 lower, bar is 64's seed SD 0.0077; seeds 43 and 44 are lower too (0.0059,
  0.0072) but inside. By PASSLINE a numeric miss with a clean look is still a miss.
- NOT done for Flash: the looks of lines 3 and 10 (files under /home/smarton/fasth3/private/t2056/flash/, nobody has
  looked yet), VBench (line 8 pending; list written by `vblist2056.sh flash` at
  /home/smarton/fasth3/data/t2056/read/flash/vb.list, nothing scored; no CPU work on yyz2-c31u02 01:00-06:00 PST).

### LightX2V and HyperFlow on the lane: kit written, NOT staged, no job sent
- run2056-box.sh <lx|hf> <budget>, stage2056-box.sh, chain2056-box.sh (written by a subagent from 2054's kit; bash -n
  and killscan pass; I have not read them line by line: read run2056-box.sh's env block against the list in the
  task summary before the first send). The stage run got exit 75: the box lock was held by Quad (task 16306).
- drive2056.py now runs each arm as a block (warm srv, warm ov32, then per arm one untimed clip + seeds 42-44;
  coordinator 00:20 PST, rule of task 866); `T2056_PLAN=alternate` gives the plan the Flash job ran.
- Next: `tt-project/harness/bin/ttp lock --cpu yyz2-c21u08 -- bash tt-project/t2056/stage2056-box.sh`; then
  `ttp machines change add yyz2-c21u08 "task 2056 data folder /mnt/raid/smarton/fasth3-c21u08/t2056 ..." --undo
  "rm -rf /mnt/raid/smarton/fasth3-c21u08/t2056" --expires <t>`; a `scale: <t> vs <t> | ... | ...` note; then
  `tt-project/harness/bin/ttp detach lane2056 --step none --idle-ok "waits on the yyz2-c21u08 broker" -- bash tt-project/t2056/chain2056-box.sh`.
- Coordinator 00:02 PST: chip 6 of yyz2-c21u08 showed a device failure signature at 23:57 PST; the broker's check
  passed. A job of ours there that fails with a device error, or whose first clip does not match its twin, gives no
  rows: write its true code and send that job to blx04's broker with a reason line. No reset by us.
- After each model: `read2056.sh <model>` (115 s for Flash), `secs2056.py <model>`, `judge2056.py <model>`; the looks;
  VBench through fasth3-score only when no deciding line missed; ROWS note per model; on a pass the 10 at once job
  (tt-project/t2055's kit, both arms, encodes forgotten) and the hand-over file (key per worker type and the
  hotswap path, lowest commit 86f0e94e2667, `git merge-base --is-ancestor` against the tree serving runs, what must
  be warmed).

### Readers (written by a subagent, run on all six Flash clips)
lib2056.py, pic2056.py, seam2056.py, crop2056.py, read2056.sh, secs2056.py, judge2056.py, vblist2056.sh; all on blx04
through fasth3-cpu. Results /home/smarton/fasth3/data/t2056/read/<model>/, pictures
/home/smarton/fasth3/private/t2056/<model>/. Untested: lx and hf, `--vbench` with real fasth3-score logs.

### Kept from before
Coordinator 23:51 PST: forget the kept encodes before every timed clip (done); judge by decode-stage seconds,
whole-clip saving only with each arm's encode rows; stop device scoring after a deciding miss; a reader that cannot
read a clip is an error row; yyz2-d26u08 cpu lock: wait at most 5 min, then nice 19 with a note.
Found while staging: the tree export needs `tt_py_test_utils_common` beside models, tests, conftest.py, pytest.ini;
the driver must sit outside the project root for `-p conftest --rootdir` (else `--tt-arch already added`);
`ttp detach` needs a note of the form `scale: 10m vs 60m | ... | ...` first.
Links: commits as https://github.com/tenstorrent/tt-metal/commit/<sha>.

Facts read (read only):
- ltx-rt tip 0f426385c2fe: `policy.vae_tile_overlap` returns int(H3_VAE_TILE_OVERLAP) for every job when the key is
  set; unset, 32 only for first+last jobs on listed ErosMax files, else None (the VAE's 64). A job with references
  passes weights None (Flash voice runs 64 unless the key is set). Denoise traces are released only when the key is
  UNSET and a listed 32 job is built first time: neither arm here does that (confirm from the log).
- Lowest ltx-rt commit with the key: 86f0e94e2667 (11-27). Later: a40c38868afc, db64696263a9, a55b182e028f,
  91179de6a19a (12-05, listed 32 for ErosMax).
- Serving (ltx-server head 0bb90e63eec): `h3.py:273 EROS_V1_VAE_ENV = {"H3_VAE_TILE_OVERLAP": "32"}`, applied in
  `config.py:2488` only for ErosMax V1 files; nothing pins the key off for other modes; `hotswap.py:437,520-530`
  sets it on the live VAE at a swap and `worker.py:8072-8090` unsets it on a switch away. A hand-over names both.
- Tile borders at 1344x768: 32: columns 208-256, 416-464, 640-672, 864-896, 1088-1120; 64: columns 176-256, 352-432,
  528-608, 704-784, 896-960, 1088-1152; rows shared 160-256, 336-416, 512-592 (tt-project/t1066/seamcols.py).
- Task 2054 (ErosMax web default, lane job 408): decode 1.397 s at 64, 1.198 s at 32 (0.199 s); match 43.3-43.6 dB.

Boxes: Flash voice needs `flash/ref2va_bf16` and cache `t2003/dit_cache_ref`, only on blx04 -> blx04's broker.
blx04 reason: a model whose weights and warm caches are staged only on blx04 runs there, since no weights are copied
to the lane; one FastH3 job at a time, users first. LightX2V and HyperFlow: yyz2-c21u08's broker (adapters and
leaves staged under /mnt/raid/smarton/fasth3-c21u08).

Kits to copy from (never edit there): tt-project/worktrees/t2054/tt-project/t2054 (driver, lane scripts, readers),
tt-project/worktrees/t2052/tt-project/t2052 (blx04 Flash voice job), tt-project/t2010 (HyperFlow on the lane),
tt-project/t2055 (10 at once).


## Since then (01:59 PST 12-17)

- Flash note SENT to sulphur at 01:54 PST, note id d17e77e39ec8e072 (text: /home/smarton/fasth3/data/t2056/result/note-flash.txt),
  on the coordinator's 01:53 PST word (message id 7089) that ltx-rt-mac's look at Flash is clean on seeds 42-44. ROWS note written.
  The HyperFlow and LightX2V notes stay UNSENT until the coordinator passes ltx-rt-mac's look for each.
- lx-b10 done: blx04 broker job 349, exit 0, 10 and 10 timed clips, decode 1.438 -> 1.232 s (0.206 s less).
- hf-b10: blx04 broker job 352 started 01:55:32 PST with `T2056_BATCH_FIT=1` (the committed script): both arms in one job, 8 timed
  clips an arm (row `fit`: requests 8, asked 10). The word to keep 10 an arm came after it was sent; per that word it runs to its
  end, its row is labelled "8 at once", no second job. The kit script was set to `T2056_BATCH_FIT=0` 3 s after the start (no effect
  on job 352); it only matters if the chain sends a second try for a cut arm.
- Result message: `python3 /home/smarton/fasth3/data/t2056/result/mkmsg.py` (imports mkrows.py, reads lines-<m>.txt) prints the table
  and each model's rows and lines.
- Next: read job 352's rows (`python3 /home/smarton/fasth3/data/t2056/result/mkrows.py hf`), fill HF_STATUS in HANDOVER.md, append the
  hf outcome to PASSLINE.md, commit with tp-commit, `tp-commit --check`, write result.json (`done`).

## State at 02:06 PST 12-17: all six cells have rows

- hf-b10: blx04 broker job 352 exit 0, 8 and 8 timed clips ("8 at once"), decode 1.440 -> 1.241 s (0.198 s less), 0 cache misses.
- HANDOVER.md has all three models; note texts for HyperFlow and LightX2V are in /home/smarton/fasth3/data/t2056/result/
  (note-hf.txt, note-lx.txt, each with a LOOK_LINE place); NOT sent. Flash note sent (id d17e77e39ec8e072, 01:54 PST).
- result.json is written by `python3 /home/smarton/fasth3/data/t2056/result/mkresult.py <run dir> <head commit>`.
- Left for a follow-up: send the two notes once ltx-rt-mac's look is passed; undo machine ledger entry 11409 once yyz2-c21u08 is back.
