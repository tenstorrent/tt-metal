# t1713 notes (run 6684, started 13:56 PST 12-12)

## Done
- FIRST.md: the first gap table from records (note "FIRST: ..." sent about 14:08 PST).
  Stock Flash text clip 13.860 s (6 forwards 12.218 s); floor at 6 dense full-size forwards about 13.2 s.
  Byte-equal untried levers: 0.3 s likely, 0.5-0.7 s at ceilings.
  To correct in the final table: a first forward at 3/4 size is not runnable (odd latent width, falls
  back to one pass); the refine pass is refused for Flash in code (pipeline_minimax_h3.py:3207).
- Commits of new files under tt-project/t1713/ are refused by gitguard for a run with no worktree
  (tp-commit line 51 `git add -f`): files stay on disk, pinned by sha256 in notes.
- GO.md (sha256 5a82a8ac9b31...) and RULE.txt (sha256 61adebc9ac41..., written 14:17 PST before any
  clip; never rewrite, only dated addenda). Arms: stock, L4, L3, L2 (k forwards at 1/2) and M2
  (2 forwards at 2/3), learned upscaler at the hand-off. Lines S, B, P, V, A.
- f202 lane (tt-project/t1598): tree ba296b215de6, build f1d42f712847. Keys from a tasks/ file apply
  to the whole process: one process per arm. Key files: /home/smarton/fasth3/data/t1713/stage/tasks/t1713-{l4,l3,l2,m2}.env.
  Upscaler on blx04: /home/smarton/fasth3/data/t1037/dl-weights/minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors
  sha256 6e0f35692784ba2376704a48a90fb07f90aef76ef21200d5525d6627a54fe909 (not yet on f202).
- chain1713.sh written (syntax ok, killscan clean): waits for the route, stages, then stock, L4, L3,
  L2, M2 through the f202 broker, twin check of the stock job's first clip (latent 9e4ba95f7a2ecf18,
  frames 0b9816e082610250), box-hours lines, collects json + mp4 to /home/smarton/fasth3/data/t1713/out/<label>/.

## Outage (found 14:20 PST, still at 14:27 PST)
- Every tunnel port on blx04 to the other boxes has no listener (2223 f201, 2224 f202, 2244 c21u08,
  2247 c31u02, 2251 d30u08, 23125 om-f3-gbh02, 22788 exabox). fasth3-exabox-conn diagnose:
  "verdict: tunnel down: the tunnel port on blx04 refuses the connection (the user's Mac keeps the tunnel)"
  "evidence: no listener on 127.0.0.1:22788 (ss -ltn): nothing was opened". The lane said GO at 14:13 PST.
- No device job has run. Nothing is staged on f202. blx04 is not in this task's box list.

## Next step
1. Notes (GO with the repeat addendum, outage, sulphur, obligation progress), then
   `ttp detach chain1713 --idle-ok "waits on the f202 broker" --step none -- tt-project/t1713/chain1713.sh`;
   hand off waiting on it (wake standard).
2. On the wake: read chain1713.log (CHAIN_END rc: 0 all, 3 jobs used up, 7 NOTSTARTED, 8 twin differs,
   9 stage failed, 75 no route or no window). Then the reads on /home/smarton/fasth3/data/t1713/out:
   seconds from the clip json (S), bgstab ratio_own per seed (B), rule 1616 lines (P), fasth3-score
   --list detached (V), audio (A); tooling to adapt: tt-project/t1700 (post1700.sh, rows1700.sh ...).
3. ROWS notes per arm, ranked table in /home/smarton/fasth3/data/t1713/, follow-ups, o674 receipt, result.json.

## State at 14:35 PST (after the 7th compaction)
- Coordinator update 14:25 PST (acked): the route to f201/f202/om-f3/yyz2 boxes is down since about 14:16 PST, not ours
  to rebuild. Before each device job: `timeout 20 ssh -o BatchMode=yes -o ConnectTimeout=12 f202 true`; answers -> f202
  (rerun chain1713.sh, it adopts its state). While it fails: blx04 through its broker with my own copy of
  harness/templates/blx04-submit.sh (names only), FASTH3_BLX04_REASON='route to every other FastH3 box down since 14:16 PST 12-12',
  preemptable, at most 600 s, one FastH3 job at a time; audio-ref jobs (tasks 1709, 1707, 1716, 1717) go first; 1711,
  1713, 1712 one job each in turn only when no FastH3 audio-ref job runs or waits. Rows name blx04 and the 1-minute
  load (over 32: marked, taken again on f202 later); both arms in one job; first clip against its twin by bytes
  (latent 9e4ba95f7a2ecf18, frames 0b9816e082610250; twin = blx04 job 366 of t1598). Box log line per job, WAIT line
  per wait over 5 min. Serving-side row for the table: 2-3 s of a served Flash clip outside device seconds (serving
  project's note dfe54e01c2dcf86b; owner the serving project). Point (c): say whether the forward-6 low-fidelity record
  holds its full verdict; take the missing part; complete -> its default-on landing is follow-up number one.
- The f202 chain was launched detached (chain1713, pid 94617) and stopped by me at about 14:30 PST after that update.
  Nothing ran on f202, nothing is staged there.
- Records check (subagent): forward 6 alone low-fidelity was NOT measured in tasks 1700/1693 (stage fl1700c-lofi-last
  never ran). There all three verdict parts are missing; the evidence, if any, is in task 1686/1694 records
  (/home/smarton/fasth3/private/flash-cuts/t1686/, tt-project/t1686, t1694): still to read. FIRST.md's citation "1700"
  for that row is wrong.
- blx04 twin path to copy from: tt-project/t1598/job1598b4.sh (env -i block with tree W=/home/smarton/fasth3/data/t1598/stage/tree-ba296b215de6,
  build B=/home/smarton/fasth3/data/builds/f1d42f712847, T1205_* keys, pytest of the driver copy placed in
  $W/models/tt_dit/tests/models/minimax_h3/), chain1598b4.sh (chain_job + spec file), blx04-submit.sh.
- Next: write t1713/blx04-submit.sh, jobb1713.sh (stock block + arm block in one model load if the keys are read per
  call, else the arm alone beside the twin), chainb1713.sh; dated addenda to GO.md and RULE.txt before the first blx04
  job; launch detached; hand off waiting.

## State at 14:42 PST (after the 8th compaction; run 6684 hands off waiting here)
- Coordinator update 14:38 PST: the route is back since 14:33 PST (my test at 14:39 PST: f202 answers). Device jobs go
  to f202 through its broker again; no blx04 job of this task was ever submitted and none will be; the blx04 files
  (drive_flash1713.py, jobb1713.sh, blx04-submit.sh, chainb1713.sh) were never written and are not needed.
- chain1713.sh (sha256 9723fe4a6946bbe0...) runs detached since 14:41 PST as `chain1713b` (pid 1125235), started from
  /home/smarton/fasth3/data/t1713 with --results 'out/*/*.json'. Log and rc: tt-project/state/runs/6684/chain1713b.log / .rc.
  retry_when: `/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp detach --check /home/smarton/fasth3/tt-metal/tt-project/state/runs/6684/chain1713b.rc`
  At 14:42 PST it waited in the bridge copy lane to copy the upscaler file to f202 (stage). Order: stock, L4, L3, L2, M2,
  one process per job (RULE.txt line 9), warm clip then seeds 44, 42, 43; 5 jobs + at most 4 repeats (GO.md).
  A new run that must relaunch it: a new detach name (chain1713c), same command; the chain adopts tags and clips on the box.
- Box log: two WAIT lines written (14:16 PST route down 17 min; 14:33 PST 8 min, the update reached the run at 14:38 PST).
- Useful for a later single-job A/B (data from tree ba296b215de6, pipeline_minimax_h3.py): MINIMAX_H3_LOWRES_STEPS, _SCALE
  and _UPSCALE are read per call (lines 4351-4370, 2751, 2829, 4487); MINIMAX_H3_LOWRES_UPSCALER (the file) is read once
  at load (line 1272). For a keyframe job the stage runs only when LOWRES_STEPS is in os.environ; STEPS=0 turns it off.
  So one process that loaded the upscaler can render stock and every arm by switching os.environ per clip. The lane's
  driver (t1598/drive_flash1598.py) has no per-clip arm: a patched copy with `<arm>@<token>` plan tokens would do it
  (kind and time key must include the arm so each arm gets its own warm clip). chip_shapes() accepts 1/2 (24x42) and
  2/3 (32x56) for the 48x84 target.
- Point (c), forward 6 alone low-fidelity (arm a-last; key MINIMAX_H3_SDPA_LOFI_FORWARDS=6; landed unset in commit
  d9649bb06011 by task 1694): records are in task 1686, not 1700. /home/smarton/fasth3/private/flash-cuts/t1686/TABLE.txt
  lines 55-79, /home/smarton/fasth3/data/t1686/post/SEC-j4.txt, tables/VB-a-last.txt, tables/QUAL-a-last.txt,
  /home/smarton/fasth3/data/t1694/VERDICT.
  Present: seconds 13.79 -> 13.61 s (0.18 s; per seed 0.291/0.130/0.238; one job on yyz2-d30u08, but the stock block ran
  at host load 36-39 and the arm block at 13-15); background ratio_own 0.950/0.998/1.018 (within 1.10); flicker
  0.992/0.988/1.002; luma fall at most 0.2; PSNR 42.31/42.06/41.22 dB; VBench per seed: imaging quality -0.0028/-0.0042/
  -0.0034, motion smoothness -0.0010/-0.0010/-0.0006 (lower on 3 of 3 seeds; inside this task's V allowance on the
  three-seed mean: -0.0035 against 0.004, -0.0009 against 0.001).
  Missing: the written look at the pairs (pairs exist in /home/smarton/fasth3/private/flash-cuts/t1686/pairs/; QUAL line
  35 "n/a"), the fur and eyes rows, seconds with both blocks under the same host load.
  Verdict not complete -> not follow-up number one as a default-on landing; follow-up: take the three missing parts.
- Next (the wake, standard tier): read chain1713b.log (CHAIN_END rc: 0 all, 3 jobs used up, 7 NOTSTARTED, 8 twin differs,
  9 stage failed, 75 no route or no window) and /home/smarton/fasth3/data/t1713/out/<label>/*.json; then the reads as in
  "Next step" 2-3 above (S, B, P, V, A; ROWS note per arm with "f202, 160 W limit"; ranked table; follow-ups; o674 receipt).
  Table corrections to carry: 3/4 size not runnable; refine refused for Flash; forward-6 row cites tasks 1686/1694;
  serving-side row 2-3 s (owner the serving project, note dfe54e01c2dcf86b); final seconds of a holding arm on yyz2-d30u08.
- Hand-off of run 6684 (14:45 PST): status waiting on chain1713b. Sent: ROWS note on the forward-6 records, launch note,
  o674 progress. Filed there: only the `upstream:` follow-up (tp-commit cannot add new files from a run with no
  worktree). NOT yet filed (the final hand-off files them): one code task per arm that held; a lane driver with
  per-clip arms + a tip build on f202; a Flash refine/two-pass form; the search beyond the list; the yyz2-d30u08
  confirmation. The forward-6 missing parts are this task's own at the wake (coordinator: "where a part is missing,
  take that part"): the written look at the t1686 pairs and the fur/eyes rows from the existing clips on CPU
  (through fasth3-cpu); its equal-load seconds need a tree with the key (d9649bb06011, not in ba296b215de6): with the
  confirmation job, or a follow-up.

## Run 6713 state (16:08 PST 12-12, after the 3rd compaction)
- chain1713b (f202) ran no device job: copy-queue lines only, 14:41-15:55 PST; stopped. WAIT line (74 min) is in the box log.
- No upscaler copy needed: f201 has FastH3's own `/home/smarton/fasth3-f201/models/upscaler/upscaler.safetensors`
  (364309088 bytes, sha256 e45171c8...e4e9); the same sha is at f202 `/srv/ltx/sulphur/models/v1/upscaler.safetensors` and
  om-f3-gbh02 `/mnt/sulphur/models/v1/upscaler.safetensors` (the serving project's; read only).
- New: `drive_flash1713.py` (drive_flash1597.py + T1713_ARM=<name>:<small forwards>:<scale>: stock and the arm in the same
  process, pair by pair; `# READY1205` kept), `chain1713c.sh` (f201 form; one job per arm l4 l2 m2 l3; not launched),
  key files `/home/smarton/fasth3/data/t1713/stage/tasks/t1713ab-{l4,l3,l2,m2}.env` (f201 paths).
- 16:05 PST update: box order is om-f3-gbh02 first, f202 once warm-cover passes, f201 last. Next step: read
  `tt-project/t1599/send1599.sh` and its job script, point the chain and key files at that lane, stage the driver, send.
- No device job of this task has run yet.

## Run 6713 state (16:20 PST 12-12, after the 4th compaction): the om-f3-gbh02 path
- Box order (16:05 PST update): om-f3-gbh02 first, f202 once its warm-cover check passes, f201 last.
- om-f3-gbh02 was ready at 16:09 PST (warm-cover rc 0; `t1599/send1599.sh check` said GO; load about 3).
- Lane change for it (task 1599's lane, FastH3's own folder /mnt/sulphur/fasth3):
  - `t1599/job1599.sh`: a tasks/ file may name `T1599_DRIVER=drive_flash<digits>.py` (a file under in/, must carry
    `# READY1205` and `_stop_gate`); with no such line the job is as before.
  - `t1599/send1599.sh`: `SEND1599_PLAN` may replace the fixed two-clip plan.
  - key files for the box: /home/smarton/fasth3/data/t1713/stage/f302/tasks/t1713ab-{l4,l3,l2,m2}.env
    (T1599_DRIVER=drive_flash1713.py, MINIMAX_H3_LOWRES_UPSCALER=/mnt/sulphur/models/v1/upscaler.safetensors read in
    place, T1713_ARM=<arm>:<small forwards>:<scale>).
- Next steps, in order: tp-commit the two t1599 files; stage bin/job1599.sh, in/drive_flash1713.py and the four key
  files on the box under `ttp lock om-f3-gbh02` (ledger entry); write t1713/chain1713d.sh (template: chain1713c.sh's
  collect/rows, chain1599.sh's gone/result loop through send1599.sh); note to sulphur; GO.md and RULE.txt addenda;
  `ttp detach chain1713d --idle-ok "waits on the om-f3-gbh02 broker" --step none -- tt-project/t1713/chain1713d.sh`;
  hand off waiting. No device job of this task has run yet.

## Run 6713 state (16:27 PST 12-12, after the 6th compaction)
- Order of msg 5048 (16:20 PST update, user order o675): my part is ONE Flash first+last padded-length job on om-f3-gbh02
  (10 s 1344x768, 6 forwards, seed 44; 42/43 if room), ahead of the low-res arms. Arm 1 = as served (bucket path,
  MINIMAX_H3_DYNAMIC_LENGTH=0, expected 77910 rows -> 79872), arm 2 = next 1024 step (78848), arm 3 = tree default
  (dynamic, 256 step -> 78080), plus one text clip (mos). ROWS note by 18:00 PST, report by 18:30 PST. Task 1717 lands.
- Facts: lane twin clip ex4s-n243-f6-e-s44 IS first+last (mode e). Text clip = mos-n243-f6-t-s44. Ladder:
  models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3.py line 426 (MINIMAX_H3_BUCKET_LADDER_4X8), _select_bucket 2240,
  _padded_length 2251, dynamic switch resolved at create_pipeline (load time).
- Design: drive_flash1713.py gets T1713_PAD=<letter>:<rung>,... ; pad letter prefix in plan token (pex4s-..., wpex4s-...);
  rungs added through bucket_ladder kwarg; per clip pipeline.bucket_ladder hides the other pad rungs; record pad_arm,
  pad_rung, request_rows. Tasks file t1713pad.env; chain chain1713e.sh (first), then chain1713d.sh (low-res arms).
- Written, not launched: chain1713d.sh, launch1713d.sh (model-free: stage, ledger, chain). Nothing staged on the box.
- Route to guest boxes down since 16:13 PST (loopback forward refused; tests 16:16, 16:18, 16:20, 16:26 PST). blx04 is
  closed to this task (14:37 PST update). No device job of this task has run yet.
- Next: implement the driver edit + chain1713e.sh, update stage1713d.sh/launch1713d.sh, WAIT line (route down), sulphur
  note, o674 progress, result.json waiting on the route test with on_pass_cmd launch1713d.sh.

## Run 6713, addendum of 16:41 PST 12-12: the padded-length job of Flash first+last (order of message id 5048) is prepared

What is known from code and the lane's record (no device job of this task has run yet):
- As served (the serving worker's h3_dense_ladder in /home/sulphur/ltx-server/ltx_server/worker.py, read only: a rung every
  H3_BUCKET_STEP=2048 rows added to pipeline.bucket_ladder after creation; MINIMAX_H3_DYNAMIC_LENGTH=0): our short
  prompt, 77690 rows -> 77824 (a Flash table-floor rung, FLASH_TABLE_FLOOR_RUNGS t2va 4x8 = 77824, 113664; the lane's twin
  record on om-f3-gbh02 says bucket 77824). A prompt of the served length (about 492 text tokens, 77910 rows) -> 79872, a
  rung the tree has no table for. The tree alone (no step added) gives 82688 for that prompt: both readings (the serving
  project's 79872 and task 1717's 82688) are right, they differ by the post-creation step.
- Tighter arms need no tree change: the serving env switch H3_BUCKET_STEP=1024 gives 78848, 256 gives 78080.
The job (label t1713-pad, tasks file t1713pad.env: T1713_DENSE=2048, T1713_PAD=g:0:L,p:78848:L,q:78080:L,r:82688:L,u:79872):
- driver t1713/drive_flash1713.py: the ladder is extended after creation by the serving rule (printed line 'T1713 ladder:'
  with the flags; dense_applied in each record), a letter pads its clips to its rung (0 = as served), :L adds LONG_TAIL
  (189 words) to the prompt. No rung table is changed. Each record has bucket, request_rows, last_seq_len, prompt_words.
- plan a: short as served (ex4s, the lane's twin: 9e4ba95f7a2ecf18 / 0b9816e082610250 expected), g (long as served,
  expect 79872), p (long at 78848), text clip mos-n243-f6-t-s44, r (long at 82688); each after its warm-up clip.
  plan b: seed 42 of the first three, q (long at 78080), u (short at 79872).
- chain t1713/chain1713e.sh (plans a then b, up to 5 sends a plan, marker PAD_ROWS_a in
  /home/smarton/fasth3/data/t1713/chain/chain1713e.log, then CHAIN_END); launch1713d.sh stages (stage1713d.sh) and starts
  chain e, then chain d (the low-res arms) after it.
- route to the guest boxes down since about 16:12 PST 12-12 (test at 16:41 PST 12-12: rc=255); blx04 is closed to this task. The
  hand-off waits on the route test; launch1713d.sh is its on_pass_cmd.
Pins (sha256, first 16):
  a95f41f1287d921d  t1713/drive_flash1713.py
  57831f2574b1599a  t1713/chain1713e.sh
  b66de542561db9a2  t1713/stage1713d.sh
  3fe095720df3021b  t1713/launch1713d.sh
  df84765833906edf  t1713/chain1713d.sh
  8ecded3858cb65b3  /home/smarton/fasth3/data/t1713/stage/f302/tasks/t1713pad.env
Next step after the wake: read chain1713e.log (PADREC, ROWREC, TWIN lines), ttp note 'ROWS ...' at once (per arm: padded
length, request rows, seconds a clip, box, 1-minute load; first+last minus text split into padding and the rest), the
rows to task 1717 and by ttp note --reply 8da9cd1e6bb3b156 to the serving project; then the picture lines against arm 1
(fasth3-cpu), labelled mp4 pairs, task 1717's FIRST2 note for its arm-2 choice; then the low-res arms' reads (chain d).
  110a2a9c2e31b2b2  t1713/probe1713e.sh

## Run 6734 (17:35 PST 12-12 on): the padded-length job moved to blx04

- Coordinator's update of 17:32 PST: blx04 takes FastH3 jobs again; the Flash first+last padded-length job goes there
  now (routes to om-f3-gbh02, f202, f201 down since 16:12 PST).
- Made: `run1713.sh` (check mode and CPU-only collect mode pass with the 8-clip plan), `blx04-submit.sh`,
  `specF-pad-a.txt`, `specF-pad-b.txt`, `chain1713f.sh`, `measure1713f.sh`, `last1713f.py`. GO.md has the addendum.
- Started 17:43 PST: `ttp detach chain1713f` (T1713_JOBS=a). Log `state/runs/6734/chain1713f.log`, rc file
  `state/runs/6734/chain1713f.rc`, chain state `t1713/chain1713f.state`, chainlib log
  `/home/smarton/fasth3/data/t1713/chain/chain1713f.chainlib.log`. The submit is retried every 120 s while another
  FastH3 job runs or waits on blx04 (40 tries).
- Records and clips: `/home/smarton/fasth3/data/t1713/out/flashon-pad/` (`flashon-pad-<token>.json|mp4`, `run.log`).
  The chain prints PADREC, ROWREC and TWIN lines after each job and sends a ROWS note by itself.
- Next step once `CHAIN_END` is in the log: `t1713/measure1713f.sh 44` (picture lines p against g, through
  fasth3-cpu), judge by task 1717's RULE-padding.txt (0.3 s under g with lines 3 to 6 held, else "no gain"), ROWS
  note with the verdict, `ttp note --reply 8da9cd1e6bb3b156 '<rows> [Authored by AI]'` to the serving project, rows
  to task 1717, `fasth3-box-hours` is written by chain_job. Then job b (`T1713_JOBS=b`, same chain) after the other
  five chains had a turn, and chain d (low res) after that.

### Run 6734, state at 17:53 PST 12-12 (after the 3rd compaction)
- chain1713f (job a, blx04) waits its turn since 17:43 PST: submits refused every 2 min (one FastH3 job at a time on
  blx04; the chains of tasks 1709, 1716, 1712, 1717, 1707 wait longer and go first). No clip exists yet.
- Made and tested (syntax, killscan, judge on synthetic records): `measure1713f.sh` (picture lines: first_frames,
  picture_offsets, still_flicker, h3_bg_stability --pair, last-frame PSNR; pairs p, q, r against g and u against the
  short prompt), `judge1713f.py` (rows + RULE-padding.txt lines 1 to 6 per pair; exit 0 only when g and p of seed 44
  both exist), `finish1713f.sh [job]` (measure, judge, writes `/home/smarton/fasth3/data/t1713/pad/ROWS-pad-<job>.md`,
  sends the ROWS note to the coordinator and the `--reply 8da9cd1e6bb3b156` note to the serving project, obligation
  progress; marker `pad/finish-<job>.done`), `post1713f.sh [job] [chain rc file]` (waits for the chain's rc file, then
  runs finish; outside the 600 s limit of an on_pass_cmd).
- Started 17:52 PST: `ttp detach post1713f` (job a). Log `state/runs/6734/post1713f.log`, rc file
  `state/runs/6734/post1713f.rc`; it ends with `POST_END rc=<n>` (0 rows and notes out; 3 pair of seed 44 not complete;
  1 chain log without CHAIN_END; 75 the chain did not end in 6 h).
- Exact next step for the wake (once `ttp detach --check state/runs/6734/post1713f.rc` passes): read
  `/home/smarton/fasth3/data/t1713/pad/ROWS-pad-a.md` (the VERDICT, TWIN and GAP lines; `chain/pada.*.tail` on a
  failure: last 20 lines and first error line are in it), check `pad/note-a.log` and `pad/reply-a.log`, add the rows to
  the ranked table in `/home/smarton/fasth3/data/t1713/`, then job b only after the other five chains had a turn
  (`T1713_JOBS=b` with a new detach name: `ttp detach chain1713g --idle-ok "waits on the blx04 broker" -- env
  T1713_JOBS=b bash tt-project/t1713/chain1713f.sh`, then `ttp detach post1713g ... post1713f.sh b <chain1713g.rc>`),
  and chain d (low-res) on om-f3-gbh02 when its route answers or on blx04 after the padded-length jobs.
- The running chain's own ROWS note has an empty load field (it reads host.loadavg; the record key is host.load1):
  judge1713f.py reads host.load1.

## Run 6748, state at 18:31 PST 12-12 (woken by the 17:58 PST update)

- 17:58 PST update taken (note at 18:25 PST): the driver already writes each clip's record when the clip ends
  (drive_flash1713.py, `<label>-<name>.json`), job a's plan has the as-served clip (g, 79872) and its 78848 twin (p)
  first, and a cut job is sent again under the next key with only the missing clips (chain1713f.sh, 3 keys).
- No device job of this task has run. chain1713f (run 6734, pid 3297981): 23 submits of pada.1 refused on blx04,
  17:43 to 18:30 PST (one FastH3 job at a time, other chains and owners first; since about 18:15 PST "a broker update
  is pending there and installs only while no job runs or waits: FastH3 submits wait N s more"). Its 40 tries end about
  19:05 PST. All other routes (f201, f202, om-f3-gbh02, yyz2-d30u08, yyz2-c21u08) down at 18:25 PST.
- New: `keep1713f.sh` (detached in run 6748, pid 1223552, log state/runs/6748/keep1713f.log). It waits for
  state/runs/6734/post1713f.rc; if the first chain left no finished job a, it runs chain1713f.sh again (90 submits a
  round, same keys, up to 8 rounds or 8 h) and then finish1713f.sh (rows file, ROWS note, reply to the serving
  project, o674 progress). Last line `KEEP_END rc=<n>`: 0 rows and notes out; 2/3/6 the job script failed (read
  /home/smarton/fasth3/data/t1713/chain/pada.*.tail); 10 no finished pair; 12 the three keys are used.
- The 18:30 PST report went out in this run's hand-off message: padded lengths from code (short prompt 77690 ->
  77824; served-length prompt 77910 -> 79872 as the serving worker steps the ladder, 82688 with the tree alone; text
  under 76800), first+last minus text on record 1.2 to 1.6 s, and that the two-arm job has not run and why.
- Next (wake on `ttp detach --check state/runs/6748/keep1713f.rc`): read /home/smarton/fasth3/data/t1713/pad/ROWS-pad-a.md
  (VERDICT, TWIN, GAP) and the keeper log's last line; report the rows; then job b only after the other five chains had
  a turn (`T1713_JOBS=b`, chain1713f.sh under a new detach name, then finish1713f.sh b), chain d (low-res arms) on
  om-f3-gbh02 when its route answers or on blx04 after the padded-length jobs, the ranked table, the follow-ups.

## Run 6762 (18:57-19:10 PST 12-12): pada moved from blx04 to om-f3-gbh02 (update of 18:56 PST)

- blx04's galaxy is held by the serving project's test hold since 18:36 PST (latest end 02:36 PST 12-13). Stopped with
  `ttp detach --stop` at 18:58 PST: chain1713f, post1713f, keep1713f (run 6734's jobs). No blx04 job of this task was
  ever taken (36 refusals, state `pada.1 refused`), so nothing runs twice.
- Route test to om-f3-gbh02 and f202 passed 18:59 PST. warm-cover: om-f3-gbh02 rc 0, f202 rc 75 (no other ready box
  holds h3-10eros warm). `t1599/send1599.sh check`: GO. So om-f3-gbh02 is the box.
- chain1713e.sh: PLAN_a now starts with the deciding pair (wg, g, wp, p, then w, stock s44, wmos, mos, wr, r); the load
  field reads host.load1. sha256 81af99e699292d6c.
- Staged 19:01 PST (`ttp lock om-f3-gbh02 -- stage1713d.sh`, log $D/chain/stage1713d.log, STAGED; ledger #9753).
  Note to the serving project: 8f842e688b5788b4.
- Chain: `ttp detach chain1713e` with T1713_PLANS=a; log and rc tt-project/state/runs/6762/chain1713e.{log,rc}.
  Job t1713pada1 sent 19:02:32 PST (budget 570 s, label t1713-pad, tasks file t1713pad.env); the device opened 19:03:12,
  Flash loaded 19.3 s. Up to 5 jobs; a later job renders only the missing clips. Records and clips come to
  $D/out/t1713-pad/, log tails to $D/chain/t1713pada<n>.flash.tail.
- End step: `ttp detach post1713e` (post1713e.sh; log and rc in the same run folder). It runs finish1713f.sh twice:
  `a-pair` as soon as g and p of seed 44 are both here (ROWS note, reply 8da9cd1e6bb3b156 to the serving project, o674
  progress; marker $D/pad/pair-tried, done file $D/pad/finish-a-pair.done), then `a` at the chain's end (all arms; no
  second reply). Rows file both times: $D/pad/ROWS-pad-a.md. finish1713f.sh and measure1713f.sh now take the folder,
  label, box and tails from T1713F_OUT, T1713F_LABEL, T1713F_BOX, T1713F_TAILS (defaults: the blx04 path).
- The power limit of om-f3-gbh02 is on no record I could read; the rows say so. Both arms run in one job on one box.

Next step (mechanical):
1. `cat /home/smarton/fasth3/data/t1713/pad/ROWS-pad-a.md; tail -n 5 tt-project/state/runs/6762/post1713e.log`.
   If finish a-pair failed (no finish-a-pair.done, no note-a-pair.log): fix and run
   `T1713F_PAIR_ONLY=1 T1713F_OUT=$D/out/t1713-pad T1713F_LABEL=t1713-pad T1713F_BOX=om-f3-gbh02 T1713F_TAILS="$D/chain/t1713pada*.flash.tail" T1713F_CHAIN_LOG=<chain log> bash tt-project/t1713/finish1713f.sh a-pair`.
2. After the chain's end (post1713e.rc): put the verdict lines in the hand-off message; `fasth3-box-hours` rows are
   written by the chain.
3. Then, still open from the spec: plan b (seed 42 pair, q and u arms: `T1713_PLANS=b` on chain1713e.sh) and the
   low-res arms L4, L3, L2, M2 (chain1713d.sh on om-f3-gbh02, or f202 once its warm-cover passes), the ranked table
   in $D, one follow-up per lever that held. Tasks 1712 (chain B) and 1711 queue on om-f3-gbh02 behind pada: at most
   two FastH3 chains on one guest box while another usable one is idle.

### Run 6762, after 19:04 PST: job 1 on om-f3-gbh02 was given back before a clip; guard; blx04 fallback
- t1713pada1: device open 19:03:12 PST, Flash loaded in 53.3 s (19:04:06), stopped 19:04:08 by job1599.sh's hold
  check: RESULT `STOPPED by users first, hold check busy (rc 1: busy: /health answered 503 (the device is not ready)),
  send it again`. No clip, no record. Right after it the lane check read `BUSY ... the worker is loading model`, and GO
  again at 19:08 PST.
- The hold check is the serving project's `deploy/host/ltx-idle-check` (read only, never ours to change): a 503 from
  /health counts as busy. Its header says a worker that handed the chips to a tenant's job stays idle, but the 503 came
  about 40 s after our device open. This job body had never run a render on f302 before (t1599 NOTES line 266), so
  whether the check ever lets a job past its load is not known yet.
- chain1713e.sh now ends (fin 8) when two jobs in a row are stopped by the hold check with no new record: each such
  job costs the serving worker a reload and brings no row.
- 19:09 PST: chain restarted as `chain1713e2` (adopts job 1's RESULT, sends t1713pada2), end step as `post1713e2`
  (logs and rc files in tt-project/state/runs/6762/).
- 19:08 PST update: blx04's galaxy is open for FastH3 again. If om-f3-gbh02 stays shut over 10 min or stops job 2 the
  same way: stop chain1713e2 and post1713e2 by `ttp detach --stop`, then
  `FASTH3_BLX04_REASON="guest box under the serving project's update" T1713_JOBS=a ttp detach --idle-ok "waits on the
  blx04 broker" --step none chain1713g -- bash tt-project/t1713/chain1713f.sh` and
  `ttp detach --idle-ok "waits on the blx04 chain" --step none post1713g -- bash tt-project/t1713/post1713f.sh a
  <run dir>/chain1713g.rc`; the ROWS note must say the job moved to blx04 and why.
- 19:09:30 PST on: om-f3-gbh02 refuses every send (`warm-cover f302 rc=75 waiting: no other ready box holds h3 warm
  (msg #8488)`: the serving project updates f201 and f301 tonight, f302 follows). t1713pada2 was never sent.
- 19:13 PST: chain1713e2 and post1713e2 stopped (in the chain's sleep, nothing sent). One detached job now does it all:
  `switch1713` = tt-project/t1713/switch1713.sh (log and rc tt-project/state/runs/6762/switch1713.{log,rc}; its own
  logs /home/smarton/fasth3/data/t1713/chain/switch/{e,post-e,f,post-f}.log). It runs chain1713e.sh (plan a,
  T1713_SHUT_CAP=600 counted from 19:09:30) with post1713e.sh as its end step; when the chain ends with 9 (shut over
  10 min) or 8 (hold check twice) and no pair rows came from om-f3-gbh02, it runs chain1713f.sh job a on blx04 (reason
  'guest box under the serving project's update'; specF-pad-a.txt carries the new `blx04 reason:` line) with
  post1713e.sh as end step on $D/out/flashon-pad. Never both boxes at once. It ends with `SWITCH_END rc=<n> box=<box>`.
- Next step for the wake (once `ttp detach --check tt-project/state/runs/6762/switch1713.rc` passes): read
  /home/smarton/fasth3/data/t1713/pad/ROWS-pad-a.md (VERDICT, TWIN, GAP lines), pad/note-a*.log and reply-a*.log;
  on a failure the tails in $D/chain (pada.*.tail for blx04, t1713pada*.flash.tail for om-f3-gbh02). Then plan b
  (blx04: T1713_JOBS=b on chain1713f.sh; om-f3-gbh02: T1713_PLANS=b on chain1713e.sh) and the low-res arms (chain d),
  the ranked table and the follow-ups.
- 19:20:40 PST: the om-f3-gbh02 chain reached its shut cap (over 600 s of refused sends since 19:09:30 PST). Its end
  (`fin 9`) first waits for the serving worker (`after()`, up to 8 min): `send1599.sh after` read `WORKER_NOT_BACK ...
  DEVICE IDLE` once, then at 19:22:21 PST `WORKER_BACK ... only the serving worker runs (ltx-host, preemptable, job
  767)`, and the chain printed `CHAIN_END rc=9`. The switch moved plan a to blx04 at 19:22:21 PST; its first submit was
  refused (`blx04-broker-gate`: the broker's health gate after another job, device reset). No blx04 job was pending.
- 19:22:33 PST: I stopped `switch1713` (I had not seen yet that it had moved 12 s before) and started the blx04 part
  alone at 19:25:00 PST: `switch1713b` = `T1713_SWITCH_BLX04=1 bash tt-project/t1713/switch1713.sh
  /home/smarton/fasth3/data/t1713/chain/switch` (log and rc tt-project/state/runs/6762/switch1713b.{log,rc}; f.log,
  post-f.log, f.rc in that folder). chain1713f.sh retries a refused submit every 120 s, one FastH3 job at a time.
  Nothing of this task runs or waits on om-f3-gbh02 now.
- Next step for the wake (once `ttp detach --check tt-project/state/runs/6762/switch1713b.rc` passes): as above
  (ROWS-pad-a.md, note-a*.log, reply-a*.log; tails $D/chain/pada.*.tail). A later chain on om-f3-gbh02: `fin` should
  skip `after()` when the chain sent no job (not changed yet), and the lane's hold check gave job 1 back on a 503 of
  /health 56 s after our own device open: one more such stop before a clip ends the chain (rc 8).
- 19:25 PST update (coordinator): the rows' due time is 20:15 PST; the job goes to whichever of om-f3-gbh02 and blx04
  opens first, never both; rows name the tree. Done for it: the job stays on blx04 (switch1713b; om-f3-gbh02 is not
  tried in parallel), finish1713f.sh reads /home/smarton/fasth3/data/t1713/pad/tree-<label>.txt and puts it in the
  rows and the note (ba296b215de6 on build f1d42f712847; ltx-rt's tip 7521c0d87053 is not restaged).

## Run 6777 (19:58-20:20 PST 12-12): plan a moved to yyz2-d30u08 (coordinator's update of 19:56 PST)

- Why: blx04 refused the submit of pada.1 22 times from 19:25 to 20:08 PST (other owners' jobs waiting in its queue);
  om-f3-gbh02 is shut by the serving project's warm-cover check. yyz2-d30u08 is open for FastH3 dev jobs since
  19:25 PST (Quad's note b0a50902bbea2e48), task 1709 first there, this task second.
- Staged on yyz2-d30u08 by 20:06 PST (three small files, sha256 equal on both sides), folder
  /mnt/raid/smarton/fasth3-d30u08: `in/t1713/drive_flash1713.py` (a95f41f1287d921d), `bin/job1713.sh`
  (ea7b62e853a470d5; job1588.sh with this task's driver; local copy /home/smarton/fasth3/data/t1713/stage/d30/),
  `tasks/t1713-pad.env` (2e97dfdf8a1f3e55: T1588_TREE=tree-ba296b215de6, T1713_DENSE=2048, T1713_PAD as on blx04).
  Checked equal with blx04's inputs: in/cases.json = t1526/cases1526.json (a69caf23320a749c), both ex4 frames, the
  tree's COMMIT ba296b215de6 on the box's build f1d42f712847. A Flash load there took 289 s in task 1588, so plan a
  (8 clips) may need two jobs of 570 s.
- Item 4: the blx04 route was stopped at 20:09 PST (`ttp detach --stop .../runs/6762/switch1713b.rc`); the last line of
  chain1713f.state is `pada.1 refused`: blx04 never admitted it.
- Sent: `ttp detach ... switch1713h -- bash tt-project/t1713/switch1713h.sh` at 20:10 PST (rc file
  tt-project/state/runs/6777/switch1713h.rc). It runs chain1713h.sh (up to 4 direct runs `job1713.sh flash <tag> 570
  t1713-pad <plan a> t1713-pad.env` under `ttp lock yyz2-d30u08`, tags t1713padh<k>-<HHMMSS UTC>; logs
  /home/smarton/fasth3/data/t1713/chain/<tag>.log and .flash.tail, chain log chain/switch/h.log) and the end step
  post1713e.sh (log chain/switch/post-h.log; T1713F_OUT=out/d30-pad, label t1713-pad).
- Item 2 (twin by bytes): records and clips land in out/d30-in; they are copied to out/d30-pad, where the end step
  reads, only once t1713-pad-ex4s-n243-f6-e-s44.json has latent 9e4ba95f7a2ecf18 and frames 0b9816e082610250. A
  difference: CHAIN_END rc=8, no rows from that box.
- No rows that count from yyz2-d30u08 (chain rc 6, 8 or 75 with no pair): the wrapper writes the reason to
  /home/smarton/fasth3/data/t1713/chain/h.fail and runs the blx04 part of switch1713.sh (logs chain/switch/f.log,
  post-f.log). A wake that finds h.fail: read it; a failed device open, a hang or an unreadable chip goes to Quad with
  `ttp note --to Quad '<text> [Authored by AI]'`; never a reset.
- At 20:11 PST the lock was held by another project's job (ttproject task #11805) with 3 waiting, ours among them.
- Next step when the wrapper has ended: `cat /home/smarton/fasth3/data/t1713/pad/ROWS-pad-a.md`, the SWITCH_END line of
  tt-project/state/runs/6777/switch1713h.log, then the receipts of o675 and o674 progress, then what is still open:
  plan b (q 78080, r 82688, u short at 79872) after the other chains had a turn, the low-res arms (chain1713d.sh),
  the ranked table and the follow-ups.

## Run 6782 (12-12, 20:27-... PST)

- Fixed the chain's `ttp lock` call (options go before the resource) and relaunched the pair (plan a) on yyz2-d30u08 at
  20:28 PST as job t1713padh1-042834. It HUNG: all 32 chips opened without error, then the first transformer weight
  write from the cache never returned (20:29:11 PST; main thread waiting, one thread at 97% CPU, no file reads; the
  same load takes about 10 s). Stop file, SIGTERM and SIGUSR1 did nothing. Evidence:
  /home/smarton/fasth3/data/t1713/chain/hang-d30u08-t1713padh1-042834.txt. The job before ours on that box was
  ttproject's, which hung at 20:26 PST and left chip 28 at 1350 MHz (its note db1cdc22a124e28a).
- 20:45:58 PST: SIGKILL to our own driver pid (2132888), job1713.sh ended with rc 6 after 1041 s, chain switch1713h
  stopped with `ttp detach --stop`. No rows. No reset, no chip written. Quad told (note cc19bb69c953e200), ttproject
  answered (54bdf177fcfaca66), update of 20:45 PST acked. No more task 1713 jobs on yyz2-d30u08.
- Coordinator's update of 20:45 PST: the pair re-runs on yyz2-c21u08 (ahead of task 1712's chain) or blx04, never on
  yyz2-d30u08, never on two boxes. Rows owed to the chat by 21:45 PST.
- Low-res arms moved to yyz2-c21u08 (addenda of 20:45 PST in RULE.txt and GO.md): chain1713k.sh (not launched yet),
  staged there: bin/job1713.sh (5cce0693fad94acd), in/t1713/drive_flash1713.py (a95f41f1287d921d),
  tasks/t1713ab-{l4,l3,l2,m2}.env, models/upscaler/upscaler.safetensors (e45171c819d6e80b). Ledger entry 9777.
- Known weakness: job1713.sh never ends a driver that hangs inside a C++ call (it sends no SIGKILL), so a hang keeps
  the lane lock until the driver is ended by pid. The c21 chains carry a hang guard of their own (see below).

### Run 6782, state at 20:57 PST (written after the 4th compaction)

Done since the hang on yyz2-d30u08:
- Hang guard in the c21 job script: `/home/smarton/fasth3/data/t1713/stage/c21/job1713.sh` (sha256 3d9ab78df228a7a2, old copy
  `job1713.sh.5cce0693`), staged to yyz2-c21u08 `bin/job1713.sh`: a driver still running 30 s after the stop file gets its
  thread list written to `jobs/<tag>/HANG`, SIGKILL by its own pid, and the job exits 9. The d30u08 copy and the job1588.sh
  family do not have it yet (follow-up).
- New chains (tt-project/t1713/ is git-ignored: nothing to commit, `tp-commit --check` lists none of mine):
  `chain1713p.sh` (the pair, plan a, on yyz2-c21u08, label t1713-pad, tags t1713kpad<k>-<HHMMSS>, out
  `$D/out/c21-pad`, CHAIN_END rc 0/6/7/8/9/75), `switch1713p.sh` (the detached process: end step post1713e.sh, the pair
  chain, on rc 9 marker `$D/chain/HANG-c21u08` + urgent line to Quad and nothing more sent, on no rows the blx04
  fallback through switch1713.sh with `T1713_SWITCH_BLX04=1`, then the arms chain chain1713k.sh l4 l2 m2 l3).
  `chain1713k.sh` and `switch1713.sh` patched (rc 9; `T1713_BLX04_REASON`, `T1713_BLX04_BOXTEXT`).
- Machine change ledger, yyz2-c21u08: 9777 and 9780 (tasks/t1713-pad.env, the job script with the guard), both expire in 3 d.
- Notes sent: Quad urgent cc19bb69c953e200 (d30u08 hang), ttproject reply 54bdf177fcfaca66 (what the job saw on chip
  28: no line naming it, only the AICLK 1343 MHz warning), Quad reply 38e808eb1dd509e0 (first c21 job), the 20:45 update
  acked, `ttp obligation progress o674` at about 20:54 PST.
- Launched 20:52:29 PST: `ttp detach switch1713p` (rc file `tt-project/state/runs/6782/switch1713p.rc`, log beside it;
  chain logs `$D/chain/switch/p.log`, `post-p.log`, `k.log`; job logs `$D/chain/t1713kpad*.log`).
  At 20:56 PST it still waits for the lane lock: a ttproject spilled push-checks run holds it shared since 20:31 PST
  (pid 2050110 on g15blx04, 4 pytest processes on yyz2-c21u08, load 9.2). The chain waits 900 s a try, 2 tries, then
  CHAIN_END rc=75 and the blx04 fallback by itself. No job has run on yyz2-c21u08 yet.
- Wake probe: `tt-project/t1713/probe1713p.sh <epoch>` (0 once `$D/pad/ROWS-pad-a.md` is there, a HANG marker, the
  chain's end, or the epoch has passed).

Exact next step at the wake:
1. `tail -n 5 $D/chain/switch/p.log`; `cat $D/pad/ROWS-pad-a.md` (VERDICT, TWIN, seconds per arm); check that the end
   step sent the ROWS note and the reply to 8da9cd1e6bb3b156 (`$D/chain/switch/post-p.log`, `$D/pad/reply-a-pair.log`);
   if not sent, send them by hand. Then `ttp obligation receipt` for o675, `ttp obligation progress o674`.
2. No rows by 21:38 PST: one status line for the chat (the box, why, when), wait again on the same probe with a later epoch.
3. HANG marker or `p.fail`: read p.log / f.log, no reset, nothing more to that box; Quad was told model-free.
4. Then the arms: `$D/chain/switch/k.log`, `$D/out/c21-t1713-<arm>/`, RULE.txt lines S, B, P, V (fasth3-score, never on
   blx04), A; `ttp note "ROWS <lever>: ..."` per arm; plan b if still wanted; the ranked table and the follow-ups.

## Run 6793 (21:05-... PST 12-12): the 21:05 verdict was void; pair re-sent with warm-ups; l4 rows

- VOID: finish1713f.sh's verdict in $D/pad/ROWS-pad-a.md (78848: 20.20 s against 48.17 s, -27.97 s, PASS). Cause: in
  drive_flash1713.py the warm-up branch compared a 6-tuple against the 7-tuple `kind` (with pad), so every warm-up clip
  was skipped and all four clips of job t1713kpad1-045229 were cold. Fixed (sha b6ea85ababaef100), restaged on
  yyz2-c21u08 by rename at 21:10:25 PST (ledger 9789). l4 (job t1713kl41-050530) ran the old driver: its seed-44 pair
  is cold (seconds from seeds 42, 43 only); l2 and later run the fixed one.
- What stands from the first pair job: padded lengths (served-length prompt 77925 rows -> 79872; short 77690 -> 77824;
  text 73475 -> 73728); steady s a forward 2.370 (79872), 2.391 (78848), 2.216 (77824), 2.041 (73728); picture lines held.
- Corrections sent 21:11-21:12 PST: ttp note (ROWS ... CORRECTION), reply to sulphur on thread 8da9cd1e6bb3b156 (queued,
  353b22719b63a29a), ROWS-pad-a.md marked VOID at its top.
- Re-run: `ttp detach switch1713w` (run 6793; rc file tt-project/state/runs/6793/switch1713w.rc) = chain1713w.sh
  (label t1713-padw, plan wg,g44,wp,p44,g42,p42,we,e44,wm,m44; out $D/out/c21-padw; log $D/chain/switch/w.log) then
  finish1713w.sh <rc> -> finish1713wf.sh w (measure1713w.sh, judge1713w.py with the VOID guard: cold clip or a forward
  over 15% off the median) -> $D/padw/ROWS-pad-w.md, ROWS note, reply to sulphur, o674 progress, o675 receipt if not VOID.
  Chain rc != 0: one note, $D/padw/fail.noted; then read $D/chain/t1713kpadw*.log and re-send (c21u08 or blx04 with the
  21:00 PST reason line; never d30u08).
- l4 (4 forwards at 1/2 + 2 full), seeds 42/43 warm: 8.19 / 8.22 s a clip against stock 14.91 / 15.00 s (-6.7 s);
  small forwards 0.372 s each, hand-off forward 2.61 s, last 2.21 s. Picture lines B, P, A: rows1713k.sh <arm>
  (-> $D/arms/<arm>/ROWS-<arm>.md); V: fasth3-score --list $D/arms/<arm>/vb.list, detached.
- Arms chain (run 6782's detach switch1713p -> chain1713k.sh): l4 done 21:10, l2 started 21:11:49, then m2, l3.

## Run 6793, state at 22:02 PST 12-12 (after compaction 4)

Done since 21:13 PST:
- Warm pair (padded 78848 against 79872), valid rows: `/home/smarton/fasth3/data/t1713/padw/ROWS-pad-w.md`. No gain by the 0.3 s bar
  (seed 44 16.32 against 16.54 s, seed 42 16.22 against 16.22 s; picture lines held). Coordinator recorded order o675 as delivered: no further padded-length job.
- Low-res-first arms l4, l3, l2, m2 judged by RULE.txt with `rows1713k.sh <arm>` (rows: `/home/smarton/fasth3/data/t1713/arms/<arm>/ROWS-<arm>.md`).
  All four MISS on B and P (S held, A held, V not scored). l4 8.20 s (6.75 s saved), l3 10.105 s, l2 11.968 s, m2 12.723 s against stock 14.96 s.
  One ROWS note per arm sent at about 21:57 PST.
- Order o690 (message id 5109), read from code at ba296b215de6:
  - The Flash forward's step is not a length step. The fused all-gather matmuls take their block sizes from a swept table by M-tiles a core
    (`models/tt_dit/models/transformers/minimax_h3/agmm_config.py:40-44, 296, 307-323`); the fast "floor" entry is used only at rungs listed in
    `FLASH_TABLE_FLOOR_RUNGS = {("t2va", 4, 8): (77824, 113664)}` (`models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3_flash.py:32`, flag
    `MINIMAX_H3_AGMM_TABLE_FLOOR`, line 37). 77824, 77952, 78080, 78848, 79872 all have 26 tiles a core: only 77824 is listed, so only it is fast.
    LightX2V's pipeline lists no floor rungs (`pipeline_minimax_h3.py:2073-2075`), so it shows no step.
    Floor rows go into the transformer at construction (`pipeline_minimax_h3.py:2116`).
  - Test (a): the 77925 rows hold no pad: 72576 video + 810 audio + 2016 condition + 2032 keyframe blocks + 491 real prompt tokens
    (`pipeline_minimax_h3.py:1590-1606, 2789-2791`; `packing.py:284`). Pad to the rung is at `pipeline_minimax_h3.py:4753-4756`, masked out of attention.
    101 rows fewer only by cutting real tokens (a prompt of 390 tokens or fewer lands on 77824): arm NOT rendered, per the order.
  - Lever that keeps the prompt: list the served rung (79872, or 78848) in `FLASH_TABLE_FLOOR_RUNGS`; estimate 0.16-0.19 s a forward, 1.0-1.1 s a clip; its own code task.

Next steps (exact):
1. Append the o690 addendum to RULE.txt (before any clip).
2. Send the test (a) ROWS note (code answer, no render).
3. Test (b) job on yyz2-c21u08: new tasks env `tasks/t1713-rung.env` (T1713_PAD=g:79872:L,n:77952:L,q:78080:L, T1713_DENSE=2048), plan
   `wgex4s..s44,gex4s..s44,wnex4s..s44,nex4s..s44,wqex4s..s44,qex4s..s44,wex4s..s44,ex4s..s44`; script copies with suffix `r`, folder `$D/rung`;
   detached with a model-free end step that sends the ROWS note; then hand off waiting at light tier.

## Run 6793, state at 22:12 PST 12-12 (after compaction 5): order o690 jobs launched

- RULE.txt addendum written 22:05 PST (R1 to R6), before any clip of o690. Test (a) answered from the code and its ROWS
  note sent (not rendered: 77925 = 72576 video + 810 audio + 2016 condition + 2032 keyframe blocks + 491 real prompt
  tokens; no pad inside it; 101 rows go only by cutting real tokens).
- Driver patched (sha 76c5b9c8f10c7079, staged on yyz2-c21u08 by rename, ledger 9802): `T1713_FLOOR=<rung>` adds the
  rung to `FLASH_TABLE_FLOOR_RUNGS` in the driver's process only; each record has `programs_built` (program-cache
  entries added by the clip) and `floor_rungs`.
- New scripts here: judge1713r.py (FORWARD lines by R3, VERDICT by R1/R2, TWIN by R6), chain1713r.sh (key, plan from
  the environment), measure1713r.sh, finish1713r.sh `<key> <chain rc> <phase>`, switch1713r.sh (rung job, then floor job).
- On the box: tasks/t1713-rung.env (`T1713_PAD=g:0:L,n:77952:L,q:78080:L`), tasks/t1713-floor.env
  (`T1713_PAD=g:79872:L,p:78848:L`, `T1713_FLOOR=78848`).
- Launched 22:10:14 PST: `ttp detach switch1713r` (rc file tt-project/state/runs/6793/switch1713r.rc, log beside it).
  The rung job started on the box 22:10:18 PST (tag t1713krung1-061014). Chain logs: data/t1713/chain/switch/rung.log,
  floor.log; rows: data/t1713/rung/ROWS-rung.md, data/t1713/floor/ROWS-floor.md; rc files chain.rc, finish-1.rc,
  finish-2.rc in data/t1713/rung and data/t1713/floor. finish1713r.sh sends the ROWS note of each job by itself
  (phase 1: seconds; phase 2: picture lines, a second note only when an arm gained 0.3 s or more).
- Other orders seen at 22:09 PST: voice match (message id 5116) and the author's speed (message id 5117) are other
  tasks' work; no SOL arm and no LoFi-on-all-forwards arm here.
- Next step: when switch1713r.rc exists, read the two ROWS files, write the ranked table
  (data/t1713/RANKED.md) with the row "table floor at the served first+last rung" (measured from the floor job, else
  estimate 1.0-1.1 s a clip), `ttp obligation receipt o690`, hand off done with the follow-ups (code task: floor list
  gets the served first+last rung with VBench and the look; the search beyond 8.0 s). Chain rc 75: the same job goes
  to blx04 through blx04-submit.sh with FASTH3_BLX04_REASON and the reason line of the order, never both boxes.

## Run 6793, state at 22:16 PST 12-12 (after compaction 6): test (b) sent again as key rungb

- The first test (b) job (key rung) failed at 22:12 PST, chain rc 6, after 98 s. First error line:
  `ValueError: pad_to=77952 must be a multiple of sp_factor * TILE = 256` (transformer_minimax_h3.py:612).
  Device closed cleanly; no box fault, no note to Quad. That is the answer for 77952: not a possible rung
  (the nearest possible rung above 77925 rows is 78080).
- RULE.txt: addendum R3a of 22:15 PST (the job runs again as key rungb without the 77952 arm; no record of the
  failed job is used).
- finish1713r.sh, switch1713r.sh, ranked1713.sh are re-keyed to rungb. Box file tasks/t1713-rungb.env staged
  (ledger #9803; #9802 covers the rung and floor files).
- Launched 22:13:43 PST: `ttp detach switch1713rb` (rc file state/runs/6793/switch1713rb.rc). It runs job rungb
  (as served 79872, 78080, anchor 77824; seeds 44 and 42), sends its ROWS note (finish phase 1), then job floor
  (78848 with the table floor against as served), its ROWS note, and the picture lines (phase 2) of both.
- ranked1713.sh writes /home/smarton/fasth3/data/t1713/RANKED.md; rerun it after the ROWS files exist.
- Next step: when switch1713rb.rc exists, read FORWARD/TWIN/VERDICT lines of
  /home/smarton/fasth3/data/t1713/rungb/ROWS-rungb.md and floor/ROWS-floor.md, run ranked1713.sh,
  `ttp obligation receipt o690`, write result.json. Chain rc 75: the same job goes to blx04 through
  blx04-submit.sh with the reason line (never both boxes). rc 8 in the floor job: rows do not count by R6.

## Run 6793, state at 22:31 PST 12-12 (after compaction 7)
- rungb (job t1713krungb1-061343, twin BYTES_EQUAL, builds 0): 77824 2.218/2.217 s a forward, 15.42/15.02 s a clip; 78080 2.426/2.411, 16.27/16.21; 79872 as served 2.397/2.412, 16.46/16.20. 78080 against as served: -0.09 s a clip: no gain. 77952 is not a possible rung (256-row multiple). ROWS note sent.
- floor (job t1713kfloor1-061822, twin BYTES_EQUAL, builds 0): 78848 with the table floor 2.261/2.257 s a forward, 15.30/15.26 s a clip, against 79872 as served 16.45/16.19: -1.04 s a clip (mean of 2 seeds). Picture: seed 42 misses line 5 (a different padded length is a different picture). ROWS note sent by finish1713r.sh. Rows: /home/smarton/fasth3/data/t1713/floor/ROWS-floor.md
- The route to yyz2-c21u08 was down 22:22 to about 22:29 PST (loopback forward refused); back at 22:31 PST.
- Coordinator update 22:25 PST: the decider is the fast block-table entry at the served length 79872 against as served, same noise, same job, seeds 44 and 42, warm clips; bytes equal or the picture lines; bar 0.3 s a clip; the ROWS note names file, line, test; no obligation record; nothing lands.
- Decider plan (key `served`): driver flag `:F` in T1713_PAD sets `agmm_table_floor_rows` on the transformer's modules per clip (read at forward time: attention_minimax_h3.py:966, :522; transformer_block_minimax_h3.py:591). T1713_PAD=g:79872:L,f:79872:L:F. The one-line serving change if it holds: models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3_flash.py:32 -> (77824, 79872, 113664); test: models/tt_dit/tests/models/minimax_h3/test_flash_minimax_h3.py:486.
- Next step: stage driver + tasks/t1713-served.env on the box, launch chain1713r.sh with T1713R_KEY=served detached, judge, ROWS note, rerun ranked1713.sh, result.json.

## Run 6793, state at 22:38 PST 12-12 (after compaction 8: hand-off)

- 22:35 PST update of the coordinator: the 79872 fast-entry arm (the "decider" of the rule addendum of 22:32 PST) is
  cancelled; a pinned code task owns the change (79872 on the Flash floor list) with its own pair on seeds 42-44.
  Nothing of it ran and nothing reached the box. Unused, never to be launched: `served1713.sh`, the `served` case of
  `finish1713r.sh`, the driver patch (local sha256 d2d6efd66ed647cd; the box keeps 76c5b9c8f10c7079), the local file
  `/home/smarton/fasth3/data/t1713/stage/c21/tasks/t1713-served.env`.
- No more device jobs from this task on yyz2-c21u08 (the code task and the as-served chain need its lock).
- VBench of the low-res arms: detached job `t1713vb` of run 6793, started 22:35:52 PST:
  `fasth3-score --list /home/smarton/fasth3/data/t1713/arms/vb-all.list` (15 rows: the 6 of l4, and the 3 arm clips
  of each of l3, l2, m2; the stock clips are byte-equal across the four jobs per seed, so stock is scored once,
  logs `arms/l4/vb/t1713k-l4-s<seed>-stock.log`). Check: `ttp detach --check tt-project/state/runs/6793/t1713vb.rc`.
  A rerun of the list resumes (scored clips are skipped).
- Next step, once the list has ended: `tt-project/t1713/vjudge1713.sh` (copies l4's stock logs to l3, l2, m2, runs
  `rows1713k.sh <arm>` for the four arms so line V is judged, reruns `ranked1713.sh`), then one
  `ttp note "ROWS low-res V: ..."` with the three-seed means against rule line V (0.004 / 0.001 under stock at most),
  then the final hand-off (`done`).

## Run 6822 (23:21 to about 23:40 PST 12-12): VBench line V judged, the SOL row, the pairs, hand-off

- VBench (job `t1713vb`, rc 0; `vjudge1713.sh` detached as `vjudge1713`, rc 0): line V HELD on all four low-res arms
  (three-seed mean arm minus stock, imaging / motion smoothness: l4 -0.0002 / +0.0002, l3 +0.0013 / +0.0003,
  l2 +0.0010 / +0.0005, m2 +0.0023 / +0.0003). The verdict of all four stays MISS on B (background) and P (picture).
  ROWS note "ROWS low-res V" sent 23:27 PST.
- Coordinator's update of 23:20 PST (acked): the author's SOL setting on all 6 forwards (tau 1.25) is task 1736's
  measurement (text 9.35 / 9.38 / 9.56 against 13.99 / 13.94 / 14.04 s; first+last seed 44 11.21 against 15.06 s).
  It is row 3 of RANKED.md, citing task 1736; its picture state as that task's first table reads at 23:19 PST:
  over the allowance (background 1.246 / 1.113 on seeds 44 / 42; 19 seed reads, 9 means); task 1736 writes the verdict.
  Not measured again here, no device job.
- `ranked1713.sh` edited (V held on rows 1, 2, 6, 8; row 3 = SOL from task 1736; rows renumbered, 28 rows;
  row 13 = table floor, owner code task 1738) and rerun: /home/smarton/fasth3/data/t1713/RANKED.md.
- Pairs for the misses (RULE.txt line 29): `pairs1713.sh` through fasth3-cpu, look folder
  /home/smarton/fasth3/private/flash-lowres-1212 (pairs/pair-<arm>-s<seed>.mp4 stock left / arm right,
  absdiff-<arm>-s<seed>.mp4 = |arm - stock| x8, page-<arm>-s<seed>.mp4 = the pair over the frame-to-frame
  difference videos; rows/). Ledger: blx04 change #9831 (ends 2026-12-26 21:00 PST; undo rm -rf of the folder).
- Folded follow-up from task 1714 (proof clip on om-f3-gbh01): `tt-project/t1714/send1714.sh check` said BUSY three times,
  23:22 to 23:36 PST (stream-hold: f302 has no worker up). Not started; passed on as a follow-up of the hand-off.
- No device job sent in this run. Nothing of this task runs or waits on a box.

### Run 6822, end (23:35 PST 12-12)
- Pairs done: job pairs1713c rc 0, `PAIRS1713_END fail=0 n=36`. Look folder `/home/smarton/fasth3/private/flash-lowres-1212/`
  (ledger change 9831 on blx04, ends 2026-12-26 21:00 PST): `pairs/` 12 pair, 12 absdiff, 12 page files (arms l4 l3 l2 m2,
  seeds 44 42 43; the difference videos in the page files are 640 px wide), `rows/` the four ROWS files and RANKED.md, README.txt.
- No device job in this run. The 1714 check (`tt-project/t1714/send1714.sh check`) said BUSY three times, 23:22 to 23:36 PST: passed on as a follow-up.
- Nothing left to do here: the hand-off of run 6822 is the final one (ranked list, three follow-ups).
