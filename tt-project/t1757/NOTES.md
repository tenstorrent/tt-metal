# Task 1757 notes (LightX2V adapter v1.2 against v1.3, same noise; the yuv420 read)

State 04:32 PST 12-13 (run 6934):
- Rule: t1757/RULE.txt, commit ab2e166aa7fe (never rewritten; dated lines only).
- Card read done: the card (huggingface.co/lightx2v/Minimax-h3-Turbo) gives no steps, sigmas, shift, strength or
  brightness note for v1.2 or v1.3 and no changelog; v1.2 4-step uploaded Sep 4, v1.3 Oct 20. No card difference
  gives an arm: both arms run the same settings (strength 1.0, shift 6.0, 4 forwards, sigmas 1, 0.947, 0.857, 0.667, 0).
- yuv420 code read done: MINIMAX_H3_VAE_OUTPUT and TT_VIDEO_EXPORT_PRESET are tt-inference-server keys, not tt-metal's.
  The tt-metal pipeline's default is already vae_output_type="yuv420" on main and ltx-rt (device rgb_to_yuv, BT.601
  limited range); our rows (drive1712.py:952) already run it and keep the raw yuv420p frames. Nothing to port.
  Still to send as `ROWS yuv420-code:`.
- Adapter in our tree: path from the environment (T1205_LIGHTX2V in drive1712.py; MINIMAX_H3_LORA_PATH), so the v1.2
  arm needs no tree change. As-served row (task 1712, tree 2714361fe8e8): v1.3 (job1712.sh line 267).
  Main row (ef845e9eb28a): STILL TO READ from task 1740's job scripts or logs.
- Box: yyz2-c21u08, lane /mnt/raid/smarton/fasth3-c21u08. v1.3 folded weights there (63 G); v1.2 has none anywhere, so
  job 1 is a cold fold of v1.2 (task 1712's cold v1.3 load took 451 s of a 570 s job). Disk: 34 G free at 04:20 PST;
  room is made by removing lossless frame files of finished tasks' old runs under <lane>/out (their results are on
  blx04 under /home/smarton/fasth3/data/t<N>).
- Plan: job 1 = v1.2 cold fold + one untimed clip; job 2 = both arms in one job (v1.3 then v1.2 as two processes),
  start picture and first+last, seeds 44, 42, 43. Warm load 59 s, about 11 s a clip.
- Tree: ltx-rt tip 3dba04a274bc staged as <lane>/t1757/tree-3dba04a274bc with the lane's build a29b7b89691c (the only
  build-input file that differs is cq_dispatch_subordinate.cpp, task 1741's rule). Fallback if drive1712.py does not
  run on the tip: tree-2714361fe8e8 of task 1712, said in the hand-off.
- Notes sent: update acks only. Not yet: FIRST, RATE, ROWS.
- Obligation o720: `ttp obligation progress o720 ...` not yet called.
Next step: write stage1757.sh and job1757.sh, free room, stage, send job 1.

## State 04:40 PST 12-13 (run 6934, after the 5th compaction)

Done: rule (ab2e166aa7fe), card read, yuv420 code read (note `ROWS yuv420-code:` not sent yet),
RATE note (first rows 05:25 PST, all rows 06:15 PST), one o720 progress call.

Scripts here (all pass `bash -n`):
- room1757.sh: on the lane; lists (dry) or removes (`go`) lossless frame files older than 3 h under
  <lane>/out of finished tasks. Dry run 04:37 PST: 127 files, 49.9 GB; /mnt/raid had 27 G free (26 G at 04:40).
- stage1757.sh: on blx04; tree of 3dba04a274bc to <lane>/t1757/tree-3dba04a274bc (link-dest against
  t1712/tree-2714361fe8e8), driver, job scripts, env file, v1.2 adapter at 50 MB/s, sha256 both ends.
- job1757.sh: job1712.sh with P=<lane>/t1757 and the adapter file picked by the label
  (t1757v12* = v1.2, else v1.3); prints the adapter name, sha256, fold strength, shift, sigmas.
- both1757.sh: both arms in one device job, one process an arm, total at most 570 s.

Nothing is removed, staged or submitted on the lane yet.
Holding it: the lane lock yyz2-c21u08 is held exclusively since 04:33 PST by another project
(gsplat-beanfield consumer, run 26732, detached job gsbf17). Not ours to stop.

Next step, in order:
1. prep (CPU lock): `ssh yyz2-c21u08 bash -s go < room1757.sh`, then `stage1757.sh`; ledger entries
   (`ttp machines change add yyz2-c21u08 ...`) for the removed frames and for the staged files and fold.
2. job 1 (device lock, 570 s): v1.2 cold fold, label t1757v12cold-served,
   plan wlex4s-n243-f4-a-s44,lex4s-n243-f4-a-s44, env served-3dba04a274bc-a29b7b89691c.env. Note `FIRST:`.
3. job 2: both1757.sh <tag> <task 1712's LightX2V plan> <env> 570 v13,v12. Job 3 for any rest.
4. reads on the lane's CPUs, pairs under /home/smarton/fasth3/private/adapter-v12/, notes `ROWS adapter first:`,
   `ROWS adapter:`; `bin/fasth3-box-hours add yyz2-c21u08 1757 <s> <what>` after each job.
Open: which adapter file task 1740's main row loaded (grep tt-project/t1740/*.sh for turbo_4step / LORA).

## State 05:02 PST 12-13 (run 6934, after the 6th compaction)

Done: rule (ab2e166aa7fe); card read; yuv420 code read (note `ROWS yuv420-code:` sent 04:43 PST); the adapter of the
earlier rows (main ef845e9eb28a and "as served" both v1.3, 97b775707bb5..., strength 1.0; tt-project/t1740/ROWS-lx-adapter-records.txt);
room on the lane (49.9 GB of old frames removed 04:44 PST, 73 G free then; ledger #9929).

Not done: staging, every device job, every read. Nothing was submitted to a device.

What held it:
- 04:33-04:43 PST the lane lock was held by another project's job.
- 04:47-04:53 PST the route to every box behind the Mac bridge was down; the detached prep1757 stopped with rc 1 at the
  tree copy (run 6934's prep1757.log). The route answers again since 04:53 PST.
- Since about 04:55 PST the harness guard `user_undo` refuses every command line that holds the word b-a-s-h (ledger
  entry #7386 of another project on yyz2-c31u02 has an undo that the guard reduces to that one word). Refused: the
  staging start, twice. Upstream note 8a1a5d3add7d4f23 (urgent) asks for the fix. I did not reword commands to get past
  it. Probe: `ttp upstream --fixed 8a1a5d3add7d4f23`.

Exact next steps once the guard passes them (S = the shell, the word the guard matches):
1. Staging (the room step is done, so the stage script alone; it can be run again as is):
   `ttp detach stage1757b --idle-ok "waits on the yyz2-c21u08 lock and a rate-limited copy" -- ttp lock --cpu --timeout 900 yyz2-c21u08 -- tt-project/harness/bin/fasth3-cpu S tt-project/t1757/stage1757.sh`
   Then check free space on the lane (63 G for the v1.2 fold + about 5 G of frames; another project's gsplat bench
   also writes there) and add the ledger entry for what is staged (`ttp machines change add yyz2-c21u08 ... --undo "<rm>" --expires 7d`).
2. `ttp occupancy yyz2-c21u08 --step test`, then job 1 (v1.2 cold fold, about 490 s; stops on time with rc 7 and keeps what it wrote: send again):
   `ttp detach job1757a --idle-ok "device job on the lane" -- ttp lock --timeout 900 yyz2-c21u08 -- ssh -n -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=30 -o ServerAliveCountMax=4 yyz2-c21u08 "S /mnt/raid/smarton/fasth3-c21u08/t1757/job1757.sh flash t1757-cold 570 t1757v12cold-served wlex4s-n243-f4-a-s44,lex4s-n243-f4-a-s44 served-3dba04a274bc-a29b7b89691c.env lightx2v"`
   `FIRST:` note at submit; `tt-project/harness/bin/fasth3-box-hours add yyz2-c21u08 1757 <seconds> <what>` after it.
3. Job 2, both arms from the same noise in one job (labels t1757v13-served, t1757v12-served):
   `... yyz2-c21u08 "S /mnt/raid/smarton/fasth3-c21u08/t1757/both1757.sh t1757-ab wlex4s-n243-f4-a-s44,lex4s-n243-f4-a-s44,lex4s-n243-f4-a-s42,lex4s-n243-f4-a-s43,wlex4s-n243-f4-e-s44,lex4s-n243-f4-e-s44,lex4s-n243-f4-e-s42,lex4s-n243-f4-e-s43 served-3dba04a274bc-a29b7b89691c.env 570 v13,v12"`
   A rest (rc 7) goes in a job 3 with the same line (kept clips are skipped).
4. Reads on the lane's CPUs (`ttp lock --cpu yyz2-c21u08`): crf 17 encodes of the lossless frames, then
   tt-project/t1740/dark6.py + b1any.py (bright end and means at 0, 2, 8, 24, 120, last), tt-project/t1712/ruleB1712.sh
   (`A1712_D=<work dir>`) + tmp/lines2dp.py (lines A, B1, B2), tmp/b3.py (B3), `fasth3-score --list` (D), seconds from
   results.jsonl rows with warm_up_clip false. No difference-video script and no PyAV encode script exists: write both.
   Pairs (v1.3 left, v1.2 right) and stills at 24 and 120 under /home/smarton/fasth3/private/adapter-v12/.
5. Notes `ROWS adapter first:`, `ROWS adapter:`; the verdict by RULE.txt; the note to sulphur only if v1.2 holds where
   v1.3 gains; `ttp obligation receipt o720`.

If the route to the lane is down again: the charter's fallback is blx04 through its broker with a `blx04 reason:` line
(tt-project/t1712/jobB1712.sh and specB-lx.txt are the pattern; build of the tip's key on blx04:
/home/smarton/fasth3/data/builds/7521c0d87053; `fasth3-box-health blx04` said "broker up, device not held" at 04:50 PST).
Orders o724 (message 5239) and o729 (message 5250) changed nothing here.

## State 05:32 PST 12-13 (end of run 6934; read this first)

Running detached (both survive the run; logs in tt-project/state/runs/6934/):
- `stage1757b` (stage1757.sh under the CPU lock): tree and scripts are on the lane; the adapter v1.2 copy
  (1,383,677,808 bytes) started 05:29 PST. The shared copy wrapper (tt-project/harness/bin/rsync) caps it at
  2000 KiB/s, so it needs about 12 min or more; then sha256 at both ends. rc file: stage1757b.rc.
- `chain1757` (tt-project/t1757/chain1757.sh, started 05:28 PST): waits up to 45 min for stage1757b.rc = 0, checks
  68 G free (fold 63 G + frames), then job `cold` (v1.2 alone, label t1757v12cold-served, builds the fold, about
  490 s) and job `ab` (both1757.sh, arms v13 then v12, labels t1757v13-served and t1757v12-served, 8 clips an arm),
  each under `ttp lock --timeout 900 yyz2-c21u08`, at most 570 s, sent again while rc 7 (at most 3 sends each).
  It sends the `FIRST:` note at the first send, adds box hours and `ttp progress report result` per send.
  State and logs: tt-project/t1757/chain/ (chain.log, cold-K.log, ab-K.log, cold.done, ab.done). rc file: chain1757.rc.
  Exit 3 = staging failed, timed out or under 68 G free (nothing sent): read chain.log; when the staging ended 0
  later, start the chain again the same way (it skips what is done; a send whose log exists is not repeated, so
  remove the log of a send that never reached the box).

Not done, first thing in the next run:
- The ledger entry for the files on the lane. The guard refused it twice (05:29 and 05:30 PST) as "the undo of
  user-ordered change #8453 on yyz2-c21u08" (its undo is `ttp machines add yyz2-c21u08 --unshared --no-ssh-check`;
  my command only records a change). Noted to the coordinator as `missing-entry:` (text in
  tt-project/state/runs/6934/guard-note2.txt). I did not reword it. Entry to add once it passes:
  ttp machines change add yyz2-c21u08 "task 1757 (order 5233, LightX2V adapter v1.2 against v1.3): in FastH3's own
  lane folder /mnt/raid/smarton/fasth3-c21u08 the folder t1757 (tree-3dba04a274bc, job and read scripts, clips and
  frames of labels t1757v13-served, t1757v12-served, t1757v12cold-served), the adapter file
  models/lightx2v-h3-turbo/minimax_h3_fl2v_turbo_4step_v1.2_768p_bf16.safetensors (1.38 GB, copied from blx04) and
  the v1.2 folded weights (63 G) under cache/dit/minimax-h3" --undo "ssh yyz2-c21u08 'rm -rf <lane>/t1757
  <lane>/models/lightx2v-h3-turbo/minimax_h3_fl2v_turbo_4step_v1.2_768p_bf16.safetensors
  <lane>/cache/dit/minimax-h3/transformer_resident_adaln_minimax_h3_fl2v_turbo_4step_v1.2_768p_bf16_c3d4a2cf618e_x1.0'"
  --expires 7d
- The first guard misfire (any command text with the shell's name): scripts are called by path (coordinator, 05:07
  PST). Upstream note 8a1a5d3add7d4f23 stays open; ack it only once its fix is seen.

Then, when chain1757.rc is 0 (both jobs done):
1. Check the job logs: `grep -h 'T1757 adapter arm\|both1757: arm' tt-project/t1757/chain/*.log` (file name, sha256,
   strength, shift, sigmas per arm; rc and load per arm). `ls <lane>/t1757/out/<label>/frames/` for the clip names
   (expected `<label>-lex4s-n243-f4-a-s44.yuv` and the like; the `w...` clips are warm-ups, not read).
2. Reads on the lane's CPUs (`ttp lock --cpu --timeout 300 yyz2-c21u08 -- ssh -n ... "nice -n 19 <cmd>"`), scripts in
   <lane>/t1757/rd/ (send again by rsync with tt-project/t1712/lastA1712.py, tt-project/t1712/tmp/lines2dp.py,
   tt-project/t1740/b1any.py if missing): per arm `rule1757.py --pic <lane>/in/frames/ex4-first.png --last
   <lane>/in/frames/ex4-last.png <label> <lane>/t1757/out/<label>/frames <lane>/t1757/rd/w-<arm> <clips>`;
   `dark1757.py <pic> <enc mp4s>` then b1any.py for the bright end at 2/8/24/120/last and the means;
   `b31757.py` for first+last; `pair1757.py <out.mp4> <v13.yuv> "v1.3 (ours)" <v12.yuv> "v1.2 (Console's)" --stills
   <dir>` per seed and mode. Seed 44 start picture first: note `ROWS adapter first:`.
3. Copy encodes and measures to /home/smarton/fasth3/data/adapter-v12/, pairs and stills to
   /home/smarton/fasth3/private/adapter-v12/ (small rsyncs; the wrapper caps at 2000 KiB/s: a pair is about 10 MB).
   Look at the pair video, the difference video and the stills at frames 24 and 120 before a number is quoted.
4. Line D: `fasth3-score --list` detached (never on blx04). Seconds: results.jsonl rows with warm_up_clip false.
5. Verdict by RULE.txt; note `ROWS adapter:`; the note to sulphur only if v1.2 holds where v1.3 gains;
   `ttp obligation receipt o720`; result.json `message` is the chat answer.
Times told to the chat at 05:32 PST: first rows 06:30 PST, all rows without D 06:55 PST.
