# Task 1876 notes

## State at 04:10 PST 12-14 (run 7342) — read this first

Done:
- Device jobs on yyz2-d30u08 through the broker: 147 (`dev-f1`, own prompt rows, rc 0) and 152 (`dev-f1-ptext`, the
  authors' noise, prompt rows and picture rows, rc 0). Use 152. Box hours recorded for both.
- Velocity level (blx04 `/home/smarton/fasth3/data/lightx2v-block-read/velocity-first.json`): ours vs the authors' fp32
  video 40.16 %, audio 11.56 %; by latent frame 2.7 % (frame 0) rising to 60 % (frame 31). FIRST and DUE notes 03:45 PST.
- Device row subset (`sub1876.py --layout text:0:1272,audio:2280:2636,video:1272:2280+2636:34892`) at
  `yyz2-d30u08:/mnt/raid/smarton/fasth3-t1876/out/dev-f1-ptext/sub` (73 points). Round 1 of `hop1876.sh` (blocks 0-5 and
  the head) is on blx04 `sub/dev-f1-ptext/` and on `yyz2-d26u08:/home/smarton/fasth3-t1876/sub-dev-f1-ptext/` (04:01 PST);
  round 2 (the rest, about 220 MB, 0.15 MB/s) runs detached as `hop-ptext` of run 7342.
- Block 0-5 rows (same noise, not the fed arm; `tables/T-blocks0-5.md` in the data folder; note posted 04:04 PST):
  video block 0 ours 5.79 % | bf16 0.58 % | ours vs bf16 5.76 % | ratio 10.0; blocks 1-5 ours 2.81-3.36 % | bf16
  0.54-0.63 % | ratio 5.2-5.6; block 0 input ours 0.46 % | bf16 0.17 %. By frame at block 0: picture rows 1.7 %, frame 0
  8.5 %, frames 1-31 14.5-15.8 % (flat over frames; the velocity's frame slope is not there yet at blocks 0-5).
- Position tables (tmp/ropecmp1876.py, tmp/ropecmp2.py; log `logs/ropecmp.log` on yyz2-d26u08): device 128 columns of
  which 32 are padding, authors 96; with each row's cos values sorted the two agree to the bit on all kept rows of the
  three streams (a column reorder only). Sin part and the pairing of columns not checked.
- Authors' block 0 inputs: `pkg-b0` built on yyz2-d26u08 (fit 1.8e-07); `pkghop1876.sh` (detached `pkghop`) carries it to
  `yyz2-d30u08:/mnt/raid/smarton/fasth3-t1876/in/b0-authors/` and runs mkproj1876.py there (proj_in.pt).

Running (yyz2-d26u08, detached there): authors' bf16 forward 1 per block (ends about 04:13 PST, `detach/blk-bf16.rc`),
authors' fp32 (191 s a block, block 12 at 04:08 PST; block 29 about 05:02 PST, block 49 about 06:06 PST,
`detach/blk-fp32.rc`).

Next, in order:
1. When `pkghop` ends rc 0: `bash tt-project/t1876/send1876.sh dev-fed T1876_FEED_PACKED=b0-authors` (prints
   `SENT <id> dev-fed`; exit 75 = not now), note line with the job id, `bin/fasth3-box-hours add yyz2-d30u08 1876 <s> <what>`.
   Then on yyz2-d30u08 subset its dump with the same layout call into `out/dev-fed/sub`, copy block00.pt, packed.pt,
   rows.json to yyz2-d26u08 `sub-dev-fed/` (hop1876.sh dev-fed), compare with `--ours-fed sub-dev-fed`.
2. On yyz2-d26u08 refresh the subsets (`bin/sub1876.py out-fp32/blocks-f1 sub-fp32`, `bin/sub1876.py out-bf16/blocks-f1
   sub-bf16 --bf16`; both resume) and run `bin/cmpsub1876.py --ours sub-dev-f1-ptext --fp32 sub-fp32 --bf16 sub-bf16
   [--ours-fed sub-dev-fed] --out logs/T-blocks.md`. RULE.txt's "same as Flash" needs blocks 0..29 (fp32 has them about
   05:02 PST); the full 50-block table needs the fp32 run's end.
3. Tables and RESULT.md in the data folder; `ROWS lightx2v block read:` note (two lines); the note to ltx-rt-mac with
   `ttp note --reply e507442db34a726d` (at most 1000 characters, `[Authored by AI]`); `ttp obligation receipt o928`.

# Task 1876: LightX2V v1.3 forward 1 on a device, per block, against the authors' fp32 and bf16

Run 7313 started 02:31 PST 12-14. Order: message id 5771 (02:16 PST), ledger o928, due 04:15 PST.
no_push: measurement and notes only.

## State at 02:48 PST

Done:
- DUE note posted 02:36 PST.
- Read what task 1825 kept: no per-block rows, only `forwardNN.pt` per forward (25.6 MB each),
  the three noise files, `text-state.pt`, final latents. Fold arm:
  `/home/smarton/fasth3/data/fold-check/read/out-rest/`; fp32 arm: `/home/smarton/fasth3/data/t1740/lx107/`.
  So step 4b (whole forward 1 with per-block dumps, fp32 and bf16) is needed.
- Folders: `tt-project/t1876/` (kit, notes), `/home/smarton/fasth3/data/lightx2v-block-read/` (data, empty).
- Change ledger: #10314 yyz2-d26u08 `/home/smarton/fasth3-t1876`, #10315 yyz2-d30u08
  `/mnt/raid/smarton/fasth3-t1876`, both end 12-17 02:45 PST.

Box reason line: yyz2-d30u08, because the LightX2V weights and the tree of bd5ff4ccf50e are there;
yyz2-d35u02 is out while the serving project's worker runs there; yyz2-c21u08 had chip faults tonight.
Picker line (read 02:41 PST): `yyz2-c21u08`. Not used: no broker record seen of its reset and check
after the chip 6 fault, and the weights are not confirmed there.

## Case (task 1825)

hedgehog ex4 start picture, seed 44, 107 frames, 1344x768, LightX2V v1.3 adapter
`minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors` (rank 128, alpha 8.0), video shift 6.0,
audio shift 3.0, sigma of forward 1 = 1.0 (video and audio). Noise: condition [1,24,1,48,84],
video [1,24,32,48,84], audio [356,32]. Prompt: cases.json key ex4, field video_prompt.

## Findings that change the plan

- The copy lane between boxes runs about 1 MB/s. The 62 GB base transformer cannot go to
  yyz2-d26u08 by `ttp copy` (17 h): it is fetched there from the public repo with no token, as
  task 1841's `upd26-1841.sh` did, sha256 against `/home/smarton/models/minimax-h3/SHA256SUMS`.
  This replaces the spec's `ttp copy rsync` route for that one file set. Adapter (1.4 GB) and
  inputs go by `ttp copy`.
- Full per-block dumps (about 1 GB a block in fp32) cannot cross boxes: each side keeps full dumps
  locally and writes a fixed row subset per point (video row k where k % 136 == 0, audio k % 4 == 0,
  text k % 8 == 0; the velocity in full). Block rows of the table are read on that subset.
- yyz2-d26u08 runs task 1841's render on CPUs 8-31 (24 threads, for many more hours). Free cores:
  0-7 with siblings 32-39. fp32 run: `taskset -c 0-7,32-39`, 16 threads. bf16 run: `taskset -c 40-55`,
  16 threads (siblings of 1841's cores: slows that render somewhat). Both nice 19.

## Plan

1. Authors' side on yyz2-d26u08 (subagent): fetch, recorder from `t1740/fold/ref1770.py` arm r3
   without `--fold-device` (the authors' fp32, adapter unmerged), a bf16-transformer option,
   stop after forward 1, per-block dumps, subset writer, block 0 input package for the fed arm.
2. Device side (this run): `drive1876.py`, `devjob1876.sh`, `send1876.sh` from task 1843's kit and
   task 1857's LightX2V driver; stage to `/mnt/raid/smarton/fasth3-t1876`; send through the broker
   (`-t 600 --preemptable`), tree `tree-bd5ff4ccf50e`, build `build-a29b7b89691c`.
3. RULE.txt before any compare; table; RESULT.md; notes FIRST and ROWS; note to ltx-rt-mac.

## Exact next step

Launch the authors'-side subagent; write and stage the device kit; send the forward-1 dump job.

## State at 04:20 PST (run 7342, after compaction 3)

Done since 04:10 PST:
- pkghop1876.sh rc `0 0 0 0` (04:11:52 PST): the authors' fp32 block 0 inputs are on yyz2-d30u08 `in/b0-authors/`
  (proj_in.pt rebuilt there by mkproj1876.py, rel L2 1.8e-07 against the authors' own).
- Fed arm: broker job 161 on yyz2-d30u08 (`dev-fed`, sent 04:12:26 PST, rc 0 after 77 s, chip clock 1350 MHz on 32 chips
  inside the job, load1 9.12). Box seconds recorded. Row subset written there (73 points, 04:15 PST).
- `fedchain` (detached, fedchain1876.sh): back1876.sh dev-fed brought v.pt, va.pt, scalars.json, points.json, job.rc,
  job.log to blx04 `dev/dev-fed/` (04:17:57 PST); then `HOP_ROUNDS=1 hop1876.sh dev-fed` copies the subset (round 1:
  inputs, blocks 0-5, velocity) to yyz2-d26u08 `sub-dev-fed/`.
- The authors' bf16 run ended rc 0 (04:13 PST); the authors' fp32 run is at about block 16 (191 s a block: block 29
  about 05:02 PST, block 49 about 06:06 PST, then `detach/blk-fp32.rc`).
- hop-ptext round 2 (device rows of blocks 6-49 of job 152) to yyz2-d26u08 `sub-dev-f1-ptext/` still copying.

Next steps:
1. When `sub-dev-fed/` on yyz2-d26u08 has rows.json, packed.pt and block00.pt: compare with
   `--ours-fed sub-dev-fed` (out `logs/T-blocks.md`), read the fed block 0 row, copy the table to blx04 `tables/`,
   post a note line.
2. Fed arm's velocity against the authors' fp32: tmp/vfirst1876.py with the folder as argument (fasth3-cpu on blx04).
3. Wait (hand off `waiting`) for the authors' fp32 block 29 (rule's blocks 0..29), then the full compare, RULE.txt,
   tables + RESULT.md, `ROWS lightx2v block read:` lines, the reply to ltx-rt-mac (`ttp note --reply e507442db34a726d`),
   obligation o928 receipt, result.json.

## State at 04:27 PST (run 7342)

- Fed arm's velocity (job 161): ours vs the authors' fp32 video 40.02 %, audio 11.39 % (same noise arm: 40.16 % /
  11.56 %): feeding the authors' block 0 inputs changes nothing at the velocity. File: blx04
  `/home/smarton/fasth3/data/lightx2v-block-read/velocity-fed.json` (tmp/vfirst1876.py DEVFOLDER OUT.json, fasth3-cpu).
- rule1876.py TABLE.json applies RULE.txt to a cmpsub1876.py table. "Same as Flash" is final as soon as block 0 (fed
  arm) has ratio > 2.0 and 16 of the blocks 0..29 have ratio >= 2.0 (more than half of 30), so it does not need block 29.
- Detached from run 7342 (they survive the hand-off; logs and rc in tt-project/state/runs/7342/):
  - `early` (early1876.sh): waits for hop-ptext.rc and fedchain.rc (device rows on yyz2-d26u08), then
    final1876.sh T-blocks-early: tables on blx04 `tables/T-blocks-early.{md,json,rule.json}`.
  - `final50` (final1876.sh T-blocks-all detach/blk-fp32.rc): waits for the authors' fp32 run to end (about 06:06 PST),
    then `tables/T-blocks-all.{md,json,rule.json}`.
- Next: read T-blocks-early.rule.json; if the verdict is final: RESULT.md, `ROWS lightx2v block read:` lines, the reply
  to ltx-rt-mac, obligation o928 receipt. Then wait (light) for final50.rc, add the 50-block rows to RESULT.md.

## State at 04:34 PST (run 7342, after the 4th compaction)

- The 225 MB push of device rows (hop-ptext round 2) waits for a bulk turn of the copy lane shared with task 1879's
  copy. So `hopmid` (hopmid1876.sh) pushes the device rows of blocks 6-19 to yyz2-d26u08 in two small copies that skip
  the bulk turn, and `first` (first1876.sh) waits for hopmid.rc and fedchain.rc (fedchain: rc 0), then runs
  `final1876.sh T-blocks-first out-fp32/blocks-f1/block16.pt`: tables on blx04
  `tables/T-blocks-first.{md,json,rule.json}` (blocks 0-19 with the fed arm).
- `bfv` (detached): pulls the authors' bf16 v.pt and va.pt to blx04 `ctl-bf16/` for the velocity's control column
  (tmp/vfirst1876.py reads ours against fp32 only so far).
- result-head.md: the fixed head of RESULT.md (jobs 147 / 152 / 161, rc files, chip clock, loads, rule, files).
- Next: check `ttp detach --check tt-project/state/runs/7342/first.rc`; read `tables/T-blocks-first.rule.json`:
  verdict, block 0 fed row, count of blocks 0..29 with ratio >= 2.0. If final: RESULT.md = result-head.md + verdict +
  rows; `ROWS lightx2v block read:` (two lines); `ttp note --reply e507442db34a726d` (at most 1000 characters, PST
  time, `[Authored by AI]`), keep its id; `ttp obligation progress o928`, then `receipt`. Then hand off `waiting`
  (light) on final50.rc for the 50-block rows (about 06:10 PST).

## State at 04:42 PST (run 7342, after the 5th compaction): verdict delivered, 50-block table to come

Done:
- Rule's verdict (RULE.txt of 02:55 PST) on `tables/T-blocks-first` (22 blocks with all three arms, read 04:35 PST):
  **same as Flash**, final (22 of 22 blocks 0..21 at ratio 2.0 or more; 16 of 30 needed, so later blocks cannot change it).
  Block 0, video rows, the authors' fp32 inputs fed in (job 161): ours 5.90 % off the authors' fp32, their bf16 0.579 %,
  ratio 10.18 (Flash 2.75 % / 0.83 % / 3.3). Same noise arm (job 152): 5.79 %, ratio 10.0. Blocks 1-21 ratio 4.40-5.59.
- Velocity in full against the kept fp32 forward of task 1740 (`velocity-ctl.json`, script tmp/vctl1876.py): ours 40.16 %
  video / 11.56 % audio, fed arm 40.02 % / 11.39 %, the authors' bf16 14.01 % / 4.03 %; ratio 2.87 (Flash 3.5).
- `RESULT.md` on blx04 written by `mkresult1876.py T-blocks-first --time "04:35 PST"` (head from result-head.md).
- Note lines: velocity control (04:35 PST), two `ROWS lightx2v block read:` lines (04:38 PST).
- Reply to ltx-rt-mac: note id d720b4e0de921c55 (`ttp note --reply e507442db34a726d`, exit 0; text tmp/reply1.txt,
  output tmp/reply1.out). Obligation o928: progress and receipt recorded (04:40 PST).

Still running, all detached from run 7342 (rc/log in tt-project/state/runs/7342/):
- `hop-ptext`: 225 MB of device rows of blocks 6-49 to yyz2-d26u08 `sub-dev-f1-ptext/` (waits for the copy lane's bulk turn).
- `early`: after hop-ptext, a duplicate table `T-blocks-early` (harmless, not needed).
- `final50`: `final1876.sh T-blocks-all detach/blk-fp32.rc`: waits for the authors' fp32 run on yyz2-d26u08 (pid 3856855,
  about 191 s a block, block 49 about 06:06 PST), then the 50-block compare, copies `tables/T-blocks-all.*` to blx04.
- `fin` (fin1876.sh): waits for final50.rc and hop-ptext.rc; makes T-blocks-all again if it has under 50 blocks; then
  `finish1876.sh` writes RESULT.md from T-blocks-all and prints the `FINISH1876 ...` line with a few rows.

Exact next step (light wake, once `ttp detach --check .../runs/7342/fin.rc` passes):
1. `grep -v "mux_client\|ControlSocket" tt-project/state/runs/7342/fin.log | tail -25 | cut -c1-200`: the FINISH1876 line
   (verdict, blocks, block 0 ratio, ge2 count, ratio range) and rows of blocks 22-49, norm_out.
2. One `ttp note` line with the 50-block rows; a short `ttp note --reply e507442db34a726d` pointer (at most 1000
   characters, PST, `[Authored by AI]`) with the rows of blocks 22-49 and the last norm, since ltx-rt-mac has only 0-21.
3. NOTES.md, tp-commit (file paths), `tp-commit --check`, result.json `done` with all five cells finished.
If fin.log says "no tables/T-blocks-all.rule.json yet": look at final50.log's last lines; rerun
`bash final1876.sh T-blocks-all detach/blk-fp32.rc` detached, then `bash finish1876.sh`.
No further device job: jobs 147, 152 and 161 are the whole read. No fix is proposed (ltx-rt-mac owns it).

## Final state at 05:58 PST 12-14 (run 7382): done

- `fin` ended rc 0 at 05:50 PST. `tables/T-blocks-all.*` on blx04 has all 50 blocks with the three arms; `RESULT.md` was
  written again from it (rule applied 05:50 PST): **same as Flash, final**. 30 of 30 blocks 0-29 at ratio 2.0 or more on
  video rows; ratio over the 50 blocks 2.99 (block 49) to 10.0 (block 0); block 0 fed arm 5.90 % / 0.58 % / 10.2.
- Later blocks, video rows, ours % / the authors' bf16 % / ratio: block 22 4.81/1.10/4.4; 27 8.25/1.43/5.8;
  31 18.98/3.33/5.7; 35 34.60/8.75/4.0; 36 18.29/4.67/3.9; 42 35.01/11.34/3.1; 43 61.63/18.92/3.3; 49 53.96/18.02/3.0;
  last norm 67.81/27.38/2.5; velocity 40.16/13.92/2.9.
- Audio rows: ratio 2.78-8.95 over the 50 blocks. Text rows: 0.72-3.21; at the control in blocks 17-27 (1.05-1.28),
  above 2 only in blocks 0-3 and 30-37. The rule reads video rows only.
- Sent: `ROWS` note line (50 blocks); reply to ltx-rt-mac note id 95f276c3c84cbfe4 (text tmp/reply2.txt, output
  tmp/reply2.out, exit 0); obligation o928 progress (receipt was recorded 04:40 PST).
- Nothing of this task runs: detached jobs of run 7342 all rc 0; no process of ours on yyz2-d26u08.
- Folders kept until their ledger end 2026-12-17 02:45 PST: yyz2-d26u08 `/home/smarton/fasth3-t1876` (131 GB, entry
  10314; 370 GB free on the box), yyz2-d30u08 `/mnt/raid/smarton/fasth3-t1876` (entry 10315).
- No device job beyond 147, 152 and 161; no code change; no fix proposed.
