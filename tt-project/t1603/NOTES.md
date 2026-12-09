# Task 1603: Flash text rung 109568, seeds 42 and 43 of four shapes, three-seed means

Times EST (America/Toronto). Run 6055 started 01:40 EST 2026-12-09.

## What it is
Seeds 42 and 43 of 14 s 1344x768, 14 s 768x1344, 15 s 768x1344, 15 s 1536x672 (prompt mo, 89 tokens, 6 forwards),
rung on (served keys) and off (`MINIMAX_H3_AGMM_TABLE_FLOOR=0` at load), same start noise per seed in both arms, on
ltx-rt 632e733c6260. Seed 44 is task 1584's (blx04). Verdict per shape by the first-written lines on three-seed means.

## Done
- 01:47 step 6: four commit lines added to `/home/smarton/fasth3/private/serve/LTX-RT-SERVE.txt`.
- Drivers: copies of task 1584's with only seeds, names and the lane read changed (`tmp/mkchain.py` holds the edits).
- No lane had its READY file (read 01:44 and by the chain before each pair), so the renders go to blx04 through
  `blx04-submit.sh` (my copy of the template) with `FASTH3_BLX04_REASON`. blx04 change ledger #8490 (the out folders).
- Chain launched detached 01:46: `ttp detach chain1603 --idle-ok ... -- bash tt-project/t1603/chain1603.sh 632e733c6260`.
  rc file: `tt-project/state/runs/6055/chain1603.rc`. First job (on15) is broker job 378, submitted 01:49.
- Updates of 01:50 acked (order o639 changes nothing here; o569 progress and receipt are owed from this task).

## Chain
- Arms: on15/off15 (labels flashon-t1603-15 / flashoff-t1603-15: 15 s 768x1344 and 15 s 1536x672), then on14/off14
  (flashon-t1603-14 / flashoff-t1603-14: 14 s 1344x768 and 14 s 768x1344). One load a job, 1 warm-up + 2 row clips a
  shape, 600 s jobs. Before each on/off pair it reads the lanes' READY files; when one is there it submits nothing
  more on blx04 and writes `chain1603.lane` (summary `...=lane-ready`).
- Outputs: `/home/smarton/fasth3/data/t1526/out/<label>/`; result `/home/smarton/fasth3/data/t1526/RESULT-1603.txt`
  (last line `CHAIN1603 DONE`); state and log `tt-project/t1603/chain1603.{state,log,results}`.

## CPU route (not blx04): yyz2-c31u02
- Tools there: `/mnt/raid/smarton/fasth3-checks/venv/bin/python` (numpy 1.26.4, PIL 12.3.0, cv2 4.8.1, as blx04's
  python_env), `/mnt/raid/smarton/ttproject-cache/ffmpeg/bin/{ffmpeg,ffprobe}` (blx04's own 4.4.2 build), DejaVu font.
- `look1603.sh` and `pair1603.sh` take their paths from the environment (LOOK_T, LOOK_PY, LOOK_CPU, LOOK_CHAT,
  LOOK_FR, LOOK_OUT, LOOK_DST; T1603_T, T1603_PY, T1603_CPU, T1603_ROOT).
- `cpu1603.sh` (local driver) stages tools and clips to `/mnt/raid/smarton/fasth3-t1603`, runs the remote job at
  nice 19 on 8 CPUs, copies results back to `/home/smarton/fasth3/private/flash/text-rung-shapes/` (my log in
  `look/log-1603/`, never over task 1584's files).
- Parity: one seed-44 pair of task 1584 measured again there against its blx04-made `look-<tok>.txt`.

## State 02:00 EST
- on15 (broker job 378) completed exit 0 at 01:57. off15 waits on blx04's broker (held by another job).
- CPU route files written: `cpu/cpu19`, `cpu/job1603.sh` (runs on the host), `eye1603.py` (by-eye sheets), `cpu1603.sh`
  (local driver: `ttp detach cpu1603-<name> --idle-ok "waits on the CPU host" -- bash tt-project/t1603/cpu1603.sh
  <ON label> <OFF label> <tok>...`; env CPU1603_RES, CPU1603_DST, CPU1603_KEEP). Every batch under
  `ttp lock --shared yyz2-c31u02`.
- Parity run planned first: `CPU1603_RES=res-parity CPU1603_DST=tt-project/t1603/tmp/parity` on
  flashon-t1584-14 / flashoff-t1584-14, token mos-n345-f6-t-s44, compared with blx04's look-mos-n345-f6-t-s44.txt.

## Next step
1. When the chain ends (`ttp detach --check tt-project/state/runs/6055/chain1603.rc`): `rows1603.py` for 15 and 14
   (seconds, load, noise sha on = off per seed).
2. `cpu1603.sh` for the four tokens x seeds 42, 43: look rows, pairs, stills; line 9 by eye on every pair.
3. Three-seed means with seed 44 (`/home/smarton/fasth3/private/flash/text-rung-shapes/look-*.txt`), verdict per
   shape, new section in TABLE.txt, `ttp note "ROWS ..."` per shape, note to sulphur, obligation receipt o569.
4. If `chain1603.lane` exists: the remaining pair goes to that lane (driver staged there, `ttp lock <lock name>`,
   600 s, seed 44 again there unless the lane's proof clip matched blx04 byte for byte).

## State 02:04 EST (after the 5th compaction)
- Lock syntax fixed in `cpu1603.sh`: `ttp lock --shared yyz2-c31u02 -- <cmd>` (options before the resource). The first
  parity job failed on that (rc 127) and was stopped by its own pids; `cpu1603-parity2` runs (log and rc in
  `tt-project/state/runs/6055/cpu1603-parity2.{log,rc}`, results to `tt-project/t1603/tmp/parity/`).
- `means1603.py [<folder>] [--json]`: three-seed means and HOLD/MISS per line from the `look-<tok>.txt` tables of
  seeds 42, 43, 44 (tested on seed 44 alone).
- on15 seconds read with `rows1603.py flashon-t1603-15 flashoff-t1584-15` (on arm only so far): 15 s 1536x672
  26.440 / 26.416 s (6 x 3.992 / 3.993), 15 s 768x1344 27.622 / 27.378 s (6 x 3.984 / 3.982), host load1 34-42.
- off15 still waits on blx04's broker (held by another job since 01:57).
- yyz2-c31u02 change ledger #8494 (own folder `/mnt/raid/smarton/fasth3-t1603`, 7 d).
- Order: parity compare -> when off15 ends `rows1603.py flashon-t1603-15 flashoff-t1603-15` and
  `ttp detach cpu1603-15 --idle-ok "waits on the CPU host" -- bash tt-project/t1603/cpu1603.sh flashon-t1603-15
  flashoff-t1603-15 mos-z768x1344-n362-f6-t-s42 mos-z768x1344-n362-f6-t-s43 mos-z1536x672-n362-f6-t-s42
  mos-z1536x672-n362-f6-t-s43`; the same for 14 (`mos-n345-f6-t-s42 mos-n345-f6-t-s43 mos-z768x1344-n345-f6-t-s42
  mos-z768x1344-n345-f6-t-s43`) -> eye read of `look/eye-1603` -> `means1603.py` -> TABLE.txt section, ROWS notes,
  sulphur note, o569 receipt.

## State 02:13 EST (after the 6th compaction)
- Link read 02:06-02:10: blx04 -> yyz2-c31u02 is a port-forward tunnel that passes about 0.57 MB/s (8 MB in 16 s; 100 MB
  not done in 60 s). The frames before the encode are 534-560 MB a clip: 16 clips would take about 4 h. Not usable.
- No lane READY at 01:44, 01:57, 02:09 (yyz2-d30u08, yyz2-c21u08, yyz2-d26u08).
- Decision (mp4 basis): CPU work stays off blx04 (spec). Each clip's own driver mp4 (14-17 MB) goes to yyz2-c31u02,
  is decoded there to yuv420p frames (`dec()` in `cpu/job1603.sh`, size checked) and the unchanged look, pair and eye
  steps run on them. All three seeds (42, 43, 44) are measured on that one basis; seed 44's rows on the frames before
  the encode (task 1584) are set beside its mp4-basis rows as the cross-check. Results: `/home/smarton/fasth3/private/
  flash/text-rung-shapes/t1603-mp4/` (nothing of task 1584 overwritten).
- Run: `CPU1603_SRC=mp4 CPU1603_RES=res-mp4 CPU1603_DST=/home/smarton/fasth3/private/flash/text-rung-shapes/t1603-mp4
  ttp detach cpu1603-m<name> --idle-ok "waits on the CPU host" -- bash tt-project/t1603/cpu1603.sh <ON> <OFF> <tok>...`
  then `means1603.py /home/smarton/fasth3/private/flash/text-rung-shapes/t1603-mp4`.
- `cpu1603-parity2` (frames before the encode of one seed-44 pair, about 31 min of transfer) still runs as the proof that
  the tools on yyz2-c31u02 give blx04's rows; stop it by its own pids if it starves the mp4 transfers.
- Chain: on15 done (job 378), off15 waits on blx04's broker since 01:57.
- Follow-up if a verdict row sits inside the basis shift: the same rows on the frames before the encode, on a lane box.

## State 02:19 EST
- blx04 is PAUSED for FastH3 since about 01:57 (`ttp lock --probe blx04`: safety, users first; the serving project's
  ask of 01:35, note e7ea897db0b48140). The chain (pid in `chain1603.pid`) sits in `hold_wait` before off15 and submits
  when the pause ends. No lane READY at 02:14. Exabox has no Flash set-up on record (not tried).
- `after1603.sh` rewritten and launched detached (rc `tt-project/state/runs/6055/after1603.rc`): waits for the chain's
  end, then per label pair `rows1603.py` -> `t1603-mp4/rows-<15|14>.txt`, `cpu1603.sh` in mp4 mode for seeds 42, 43,
  then `means1603.py` -> `t1603-mp4/means.txt`. Never writes task 1584's files.
- `wake1603.sh`: the hand-off's `retry_when` (0 when after1603 ended, or a lane is READY while the chain has not ended).
- `tmp/m44.sh` launched detached 02:13 (`cpu1603-m44`): seed 44's eight clips on the mp4 basis (15 pair, then 14 pair).
- If a lane is READY before the chain's end: stop the chain and after1603 by their own pids (`chain1603.pid`, the
  detach pid), render all four jobs on the lane under `ttp lock <lock name>` (600 s each; on15 again there, so on and
  off share a box; seed 44 again there unless the lane's proof clip matched blx04 byte for byte), and measure on the
  lane host's CPUs from the frames before the encode (cpu1603.sh with CPU1603_HOST=<lane>, default yuv mode, needs the
  venv and ffmpeg paths of that host in `cpu/job1603.sh`).
- Seconds rows: blx04's host load was 34-68 on every row (over 16). Forwards are device time and repeat to 0.01 s over
  seeds; a retake at load under 16 needs a lane box.

## State 02:21 EST (after the 7th compaction)
- blx04's pause for FastH3 ended: the chain submitted off15 as broker job 389 at 02:17:40. on14 and off14 follow
  (about 9 min a job when the broker is free); then `after1603` measures seeds 42, 43 on yyz2-c31u02 (mp4 basis).
- `wake1603.sh` now wakes on a READY lane only while blx04 is paused and the chain has not ended; else on after1603's end.
- m44 (seed 44 on the mp4 basis): 3 of the 4 clips of the 15 s pair staged at 02:17:38; its remote job is the first
  full run of `cpu/job1603.sh` (remote log `/mnt/raid/smarton/fasth3-t1603/log/res-mp4-<ON label>-*.log`).
- parity2: one rsync try timed out (rc 124) while m44 shared the link; it retries (12 tries).
- Next run (wake): read `t1603-mp4/rows-15.txt`, `rows-14.txt`, `means.txt`; eye sheets (`t1603-mp4/look/eye-1603`)
  through a subagent for line 9; seed 44 mp4-basis rows beside task 1584's rows; TABLE.txt section; `ttp note "ROWS
  ..."` per shape; note to sulphur; `ttp obligation receipt o569`; remove the staged frames on yyz2-c31u02.

## State 02:22 EST (the section above was written at 02:19, not 02:21)
- m44's first remote job (seed 44, 15 s pair, mp4 basis) decoded all four clips with the right sizes, but
  `look1603.sh` skipped both tokens: its guard refuses a label with a file under 60 s old, and the decoded frames were
  2 s old. Fixed in `cpu/job1603.sh` (files under 3 min old in the two label folders get a time 10 min back before the
  look step; the clips there are whole). The pair step ran (numbers in 13 s).
- `cpu1603.sh` in mp4 mode now takes `tmp/cpu1603-mp4.flock`, so m44, m44b and after1603 never run two jobs at once.
- `tmp/m44b.sh` launched detached (`cpu1603-m44b`): waits for m44's rc, runs the 15 s pair of seed 44 again, writes
  `t1603-mp4/means-s44.txt`. m44's own second call (14 s pair) stages the fixed job script.

## State 02:52 EST 12-09 (run 6096, after the 3rd compaction)
- Main chain done on blx04: jobs 378 (on15), 389 (off15), 393 (on14), 395 (off14), all exit 0; chain1603.rc = 0 at 02:48 EST.
  No lane was READY while they ran; seconds rows carry blx04 load 34-68 (over 16).
- after1603 (run 6055, detached) is measuring seeds 42/43 on yyz2-c31u02 from the mp4s (about 3 min a token, 8 tokens);
  ends with `AFTER1603 DONE rc=<n>` in tt-project/state/runs/6055/after1603.log and writes
  /home/smarton/fasth3/private/flash/text-rung-shapes/t1603-mp4/{rows-15.txt,rows-14.txt,means.txt}.
- Seed 44 on the mp4 basis: t1603-mp4/means-s44.txt (m44c rc 0). Basis shift against task 1584's frames basis:
  flicker windows agree to 0.03; bgstab ratio_own shifts (14 s 1344x768 1.114 mp4 against 1.074 frames; 14 s 768x1344
  0.993 against 0.806), kept_min shifts (14 s 1344x768 0.030/0.110 against 0.062/0.265). A verdict row inside this
  shift is named as such, with the frames-basis value of seed 44 beside it.
- Update's 10 s 768x1344 pair: chain1603p found lane yyz2-c21u08 READY at 02:48 EST (READY file of task 1593, proof
  clip equal to blx04 byte for byte), so it submitted nothing on blx04 (RESULT-1603p.txt: p10=lane-ready) and
  after1603p ended rc 1 (no clip). NEXT: render the pair on the lane:
  `ttp lock yyz2-c21u08 -- ssh yyz2-c21u08 /mnt/raid/smarton/fasth3-c21u08/bin/job1593.sh flash <tag> <budget> <label> <plan> [<env file>]`
  (tree of commit 6922546cce57 staged with tt-project/t1593/stage1593.sh tree <commit>; off arm = env file with
  MINIMAX_H3_AGMM_TABLE_FLOOR=0), both arms in one lock hold of at most 600 s, then the look/pair/crops on
  yyz2-c31u02 (cpu1603.sh mp4 mode, CPU1603_RES=res-p10, CPU1603_CROP2X=1, DST t1603-mp4/p10).
- Then: verdict per shape on three-seed means (means1603.py), TABLE.txt new section, ROWS notes (4 + 1), note to
  sulphur, obligation o569 receipt, result.json. Wait probe: bash tt-project/t1603/wake1603.sh (needs a rewrite if
  the p10 pair runs under another name than after1603p).

## State 03:02 EST 12-09 (run 6096, after the 4th compaction)
- The Update's 10 s 768x1344 seed-44 pair runs on lane yyz2-c21u08 (READY since 02:38 EST), not blx04:
  detached job `lanep1603` (run 6096; log and rc in tt-project/state/runs/6096/lanep1603.{log,rc}) =
  `lanep1603.sh`: holds of at most 570 s under `ttp lock yyz2-c21u08` (`lanehold1603.sh`: ON then OFF, tree
  6922546cce57, env files tasks/t1603-on.env and t1603-off.env, labels flashon-t1603-p10 / flashoff-t1603-p10),
  then fetches json, mp4, rows.npy, logs and noise records to /home/smarton/fasth3/data/t1526/out/<label>/ and runs
  `after1603p.sh` (rows + look rows + pair + 2x crops on yyz2-c31u02) -> t1603-mp4/p10/. Last line `AFTER1603P DONE rc=<n>`.
- Lane files of ours (ledger entry made 03:01 EST): bin/job1603.sh (sed copy of the lane's deployed bin/job1593.sh,
  runs in/drive_flash1603.py; copy in lane/), in/drive_flash1603.py, tasks/t1603-{on,off}.env, tree-6922546cce57.
  in/drive_flash.py (t1593's, shared) is untouched: it rejects z<size> tokens.
- At 02:57 EST the lane lock was held by task 1616 with 1 waiting: the pair waits its turn.
- after1603 (run 6055) still measures seeds 42/43 on yyz2-c31u02 (at the 15 s 768x1344 seed 43 token at 02:52 EST).
- wake1603.sh now waits on 6055/after1603.rc and 6096/lanep1603.rc.
- NEXT once both ended: read t1603-mp4/{means.txt,rows-15.txt,rows-14.txt}, p10/{rows-p10.txt,look-*.txt,pair-*.txt};
  by-eye read through a subagent; verdict per shape; TABLE.txt new section; 4 + 1 `ROWS` notes; note to sulphur;
  `ttp obligation receipt o569`; result.json (message for the chat).
- 03:00 EST: run 6096 handed off `waiting` on wake1603.sh. Lane queue at 02:59 EST: task 1616 holds since 02:54, one
  ahead of lanep1603. 15 s seconds (rows-15.txt): 1536x672 on 26.440/26.416, off 28.834/28.225; 768x1344 on
  27.622/27.378, off 29.552/29.413; a forward 3.99 s on, 4.28 s off; load1 32-42 (over 16, no box under 16).
  Ledger: #8494 (yyz2-c31u02 folder), #8513 (lane files). Obligation o569 progress sent 02:59 EST (next before 04:55 EST).

## State 03:50 EST 12-09 (run 6134): the four shapes are decided and told; only the 10 s 1536x672 pair is left
- Done this run: `means1603.py` fixed (a seed with n/a bgstab is "not measurable", not "outside"; commit c3fe62ccef19),
  `t1603-mp4/means.txt` and `means.json` regenerated (always pass the `t1603-mp4` folder as the argument).
- Spread used for the rule's tolerance (task 1526, scene mo, 15 s 1344x768, OFF against DENSE2, file
  `/home/smarton/fasth3/data/t1526/post/QUAL-flashld-mo-vs-flashoff-mo.txt`): flicker text 0.118, leaves 0.100,
  hitch 0.045, kept_min 0.023. "Miss by" = the amount past the line's own allowance.
- Verdicts (three-seed means, mp4 basis): 15 s 1536x672 HOLDS; 14 s 1344x768 one tolerated miss (kept_min -0.026);
  14 s 768x1344 one miss beyond the spread within 3x (kept_min -0.069); 15 s 768x1344 one miss beyond the spread
  within 3x (flicker leaves x1.039). By eye (subagent, stills + 2x crops, seeds 42, 43 and p10): nothing new.
- 10 s 768x1344 pair (p10, lane yyz2-c21u08): no fault; 15.437 / 15.865 s a call.
- Written: `/home/smarton/fasth3/private/flash/text-rung-shapes/TABLE.txt` section 6; five `ROWS` notes; note to
  sulphur (queued, 5e243dd266ccbf25); `tt-project/t1611/table1611.py` RENDERED map + summary lines (commit
  bfea9cf3dedc) and `shapes-72/SHAPES-72.txt` regenerated; obligation o569 receipt 03:47 EST; ledger #8525 (w10 files).
- OPEN: Update 2's pair, 10 s 1536x672 seed 44. `lanew1603` (detached in run 6134, log and rc in
  `tt-project/state/runs/6134/lanew1603.{log,rc}`) waits in the yyz2-c21u08 lock queue (5-7 ahead at 03:47 EST).
  It renders ON then OFF in one hold, fetches, and runs `after1603w.sh` -> `t1603-mp4/w10/` (rows-w10.txt,
  look-mos-z1536x672-n243-f6-t-s44.txt, pair-*.mp4/.txt, stills/). Last log line `AFTER1603W DONE rc=<n>`.
- NEXT once the rc file exists: check ON bucket 73728 / OFF 76800 and equal noise in rows-w10.txt; read the look
  file; by-eye read of w10/stills (subagent); add the rows under section 6 of TABLE.txt; set
  `("text", 10, "1536x672")` and line 124 of table1611.py, regenerate SHAPES-72.txt, tp-commit; one `ROWS` note;
  a short second note to sulphur; `ttp obligation progress o569`; result.json `done` (the `message` text of run
  6134's result.json plus the w10 rows).

## State 03:52 EST 12-09 (run 6134, after its 3rd compaction)
- Miss size, two readings (found by reading tt-project/t1526/VERDICT-1526.txt lines 27-48): my labels count the part
  past each line's own allowance; task 1526 set the whole ON - OFF difference against the spread (on VBench lines,
  which have no allowance). Whole-difference reading: 15 s 768x1344 flicker leaves 0.594 > 3 x 0.300 (beyond 3 times
  the spread); 14 s 1344x768 kept_min 0.026 > 0.023 (just beyond, within 3x); 14 s 768x1344 0.069 < 0.070.
  Written into TABLE.txt section 6 ("TWO READINGS" + the verdict lines), table1611.py (commit e73ba5f9dda8,
  SHAPES-72.txt regenerated, 211 lines), one "ROWS correction" note, a second note to sulphur (248ab68a31953f07).
- result.json of run 6134: `waiting` on lanew1603 (the 10 s 1536x672 seed-44 pair, lane yyz2-c21u08), with the whole
  answer for the user in `message` (verdict per shape, both readings, the question on the two portrait shapes).
- NEXT at the wake (the rc file tt-project/state/runs/6134/lanew1603.rc exists):
  1. rc 0? `grep -c . t1603-mp4/w10/rows-w10.txt`; ON bucket 73728 / OFF 76800, same noise. If after1603w.sh did not
     run (no w10/look-*.txt), run it: `tt-project/t1603/after1603w.sh` (rows + look on yyz2-c31u02, nice 19).
  2. Read w10/look-mos-z1536x672-n243-f6-t-s44.txt; by-eye read of w10/stills through a subagent.
  3. Add the rows under section 6 of TABLE.txt; table1611.py entry ("text", 10, "1536x672") and summary line 124;
     regenerate SHAPES-72.txt; tp-commit; one ROWS note; short note to sulphur ([Authored by AI]);
     `ttp obligation progress o569 "<evidence>"`; result.json `done` (message: the w10 rows only, short).
  4. A failed lane job (rc not 0): quote its last 20 log lines and first error line; resubmit once with
     `ttp detach lanew1603b --idle-ok "waits on the yyz2-c21u08 lock, then on the CPU host" -- bash tt-project/t1603/lanew1603.sh`.

## State 04:35 EST 12-09 (run 6156): w10 seed 44 reported; seeds 42 and 43 of 10 s 1536x672 queued

DONE this run
- w10 (10 s 1536x672, seed 44, rung 73728 on / 76800 off, lane yyz2-c21u08, jobs t1603-on-090015 / t1603-off-090015):
  ON 14.681 s a call (6 x 2.031, load1 31.9), OFF 14.968 (6 x 2.102, load1 31.6), ON - OFF -0.287 s; 1.14 s over the
  author's 13.54 s. One-seed look: flicker text x1.089 and leaves x1.048 OUTSIDE 1.03, kept_min 0.182/0.222 (-0.040)
  OUTSIDE 0.02; bgstab 1.056 inside, held 0/0, hitch 1.282/1.339 inside; PSNR 17.39 dB, PCC 0.73, noise equal. By eye
  (subagent, 5 stills + 2x crops): no new artifact; shop interior and mannequin slightly softer at frame 120 with ON.
  Not decided on one seed.
- Rows are in TABLE.txt section 6 (block after the p10 one), table1611.py (commit eb69d7e1f172) and SHAPES-72.txt
  (212 lines); ROWS note sent; note to sulphur queued (5d834e409aec9b75; it carries the coordinator's decision of
  04:02 EST: rung 109568 stays on for all four shapes, no code change); obligation progress 04:33 EST.
- Step 6 chore (LTX-RT-SERVE.txt) was done in an earlier run (grep finds the four commits).
- Coordinator's decision of 04:02 EST: the rung 109568 stays on for all four shapes; the table keeps the misses.

RUNNING (detached, run 6156): chain lanex1603 = lanex1603.sh -> laneholdx1603.sh (one hold of yyz2-c21u08, plan
  wmos-z1536x672-n243-f6-t-s42,mos-..-s42,mos-..-s43, labels flashon-t1603-x10 / flashoff-t1603-x10, ON budget 300 s,
  OFF what is left of 570 s) -> fetch to /home/smarton/fasth3/data/t1526/out/<label>/ -> afterx1603.sh (rows-x10.txt,
  cpu1603.sh on yyz2-c31u02 in mp4 mode, then means1603.py on the w10 folder -> means-w10.txt).
  Log tt-project/state/runs/6156/lanex1603.log, rc file lanex1603.rc; last line AFTER1603X DONE rc=<n>.
  Ledger #8533 (lane out folders). Committed 17093cd380a8 (scripts, means1603.py takes the 10 s shape).
  At launch the lane lock had 5 waiting (holder task 1617).

NEXT (on wake, `ttp detach --check .../runs/6156/lanex1603.rc` passes)
1. rc 0: read t1603-mp4/w10/means-w10.txt (three-seed mean of 10 s 1536x672), rows-x10.txt (ON bucket 73728, OFF 76800,
   noise equal per seed), look-mos-z1536x672-n243-f6-t-s42.txt and -s43.txt; by-eye read of the new stills and 2x crops
   through a subagent. rc not 0: quote the log's last 20 lines and first error line; rc 7/75 means the lane was busy:
   relaunch the same chain (kept arms are skipped).
2. TABLE.txt: under the w10 block add the per-seed rows and the three-seed verdict (holds / which line misses, both
   readings of the miss size as for the other shapes); table1611.py entry ("text", 10, "1536x672") and the line under
   NEVER RENDERED; regenerate SHAPES-72.txt; tp-commit.
3. One ROWS note; short note to sulphur ([Authored by AI]) with the verdict; `ttp obligation progress o569` and
   `ttp obligation receipt o569`; result.json done: message = the 10 s 1536x672 three-seed verdict (short; the four
   14/15 s shapes were told in run 6134's message), cells = the four 14/15 s cells, no_push.
   A miss on the three-seed mean: report the row and the pair, change no code (spec), and name the choice (key rung
   73728 to 1344x768 and 768x1344 only, costing 0.29 s a call at 1536x672) as the one decision.

## State 04:34 EST 12-09 (run 6171): seeds 42 and 43 of 10 s 1536x672 rendered; CPU rows running

- The rebalance update (move not-started jobs to yyz2-d30u08) had nothing to move: chain lanex1603 (run 6156) took the
  yyz2-c21u08 lock at 04:27 EST, ON rc 0 after 140 s (job t1603-on-..., label flashon-t1603-x10), OFF rc 0 (job
  t1603-off-092714, label flashoff-t1603-x10), one hold of 278 s, released 04:31:52 EST. Both arms, both seeds on
  yyz2-c21u08, as seed 44. Acked with an `update:` note.
- At 04:33 EST the chain was in its fetch step (rsync from the lane to /home/smarton/fasth3/data/t1526/out/<label>/);
  after it afterx1603.sh writes rows-x10.txt, runs cpu1603.sh on yyz2-c31u02 (look rows, pairs, stills, 2x crops) and
  means1603.py -> t1603-mp4/w10/means-w10.txt. Last log line AFTER1603X DONE rc=<n>
  (tt-project/state/runs/6156/lanex1603.log, rc file lanex1603.rc).
- NEXT: unchanged, the NEXT list of 'State 04:35 EST 12-09' above (steps 1-3).

## State 05:20 EST 12-09 (run 6183): closed out, hand-off done

- Chain lanex1603 ended rc 0 (run 6156's log). 10 s 1536x672, rung 73728 on/off, seeds 42 and 43 rendered on lane
  yyz2-c21u08 (jobs t1603-on-092714 / t1603-off-092714, one hold of 278 s), rows on yyz2-c31u02.
- Three-seed means (seeds 44, 42, 43; `t1603-mp4/w10/means-w10.txt`): flicker text 19.724/19.221 x1.026, leaves
  20.202/20.365 x0.992, held 0/0, hitch 1.344/1.302 x1.032, kept_min 0.113/0.118 (-0.004): every deciding line of the
  tracking shot holds. Seconds a call ON 14.582, OFF 14.929 (-0.347 s; forward 2.037/2.104), ON 1.04 s over 13.54 s.
- Background row: posted only (the rule lets it decide on sc1). Seed 42 not measurable, seed 43 0.684 outside the
  tool's range (static share 0.116 against 0.426), seed 44 1.056. means-w10.txt prints "miss: background"; that is the
  script's sc1 wording, on the tracking shot the row decides nothing. By eye (subagent, stills): no new artifact; on
  seed 43 a possible slow stretch of what enters from the right in ON, which stills cannot settle.
- Written: TABLE.txt section 6 (three-seed block under the w10 block, NOT CHECKED line), table1611.py (commit
  2cc3e2c9f465) and SHAPES-72.txt (213 lines), one ROWS note, closing note to sulphur (queued, sha256 b817f301ea3b,
  with the decision line on rung 109568), obligation progress and receipt on o569.
- No code changed, nothing pushed. Follow-up named in result.json: an sc1 pair (three seeds, on/off) at 10 s 1536x672
  on a lane box to read the background row on the rule's deciding scene, plus a landmark track of the seed-43 pair.
- NEXT: nothing in this task.
