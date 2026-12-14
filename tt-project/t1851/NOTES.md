# t1851 Flash block-size trials (measure only, no push)

Started 22:16 PST 2026-12-13 (run 7225).

## Done
- Read 1844's kit (tt-project/t1844: run1844.sh, patch1844.py, rows1844.py) and 1833's broker pattern (commit 2332a72cf86b).
- Tip of ltx-rt: 721c4cfd08d2. Table (agmm_config.py): (5376,5376,12) -> (4,6,16) to_qkv; (7168,1344,12) -> (6,8,8) to_out.
  Text clip 73728 rows = 9216 a device, per-core M 24 tiles; both ops take the no-pin path of agmm_kwargs (default_block_size).
- L1 fit (program factory CBs: in0 2*M*K, in1 2*K*N, out M*N, intermediate M*N fp32, bias N, ternary_a M*N, ternary_c N;
  bf16 2 KiB, fp32 4 KiB a tile). Blackhole tensix: L1 1536 KiB, MEM_MAP_END 39 KiB, kernel config 69 KiB -> 1428 KiB for CBs.
  - to_qkv (4,6,16) served 896 KiB; (6,6,16) 1136 KiB fits; (4,6,20) 1096 KiB fits.
  - to_out (6,8,8) served 864 KiB; (8,8,8) 1056 KiB fits; (12,8,8) 1440 KiB > 1428 KiB: does NOT fit (if intermediate is fp32;
    check to_out's compute kernel config before calling it unrunnable).

## Plan
- Arms switch inside one driver process: plan tokens xs/xq6/xq4/xo8 set env T1851_AGMM ("k:n:rows=M,K,N"), read at call time by
  the staged tree's patched agmm_kwargs (no-pin path only); each clip record carries arm + block sizes seen.
- Noise fix: draw() holds references; _save_noise runs after call_s (end mark); sha256 compared with t1844/results.jsonl.
- Box folder: /mnt/raid/smarton/fasth3-c21u08/t1851 (tree-721c4cfd08d2 by hard links from t1801/tree-79d8c58b378a, build a29b7b89691c).
- One broker job, run-bg -t 600 --preemptable, exit mapping 7|75 -> 0, rc file.

## Next step
Write patch1851.py, agmm trial patch, job/run/send scripts; commit; ledger entry; stage; lint; send.

## State at 22:34 PST (run 7225, after the 4th compaction)

Settled:
- out-m12 does not run: to_out (12,8,8) needs 1440 KiB of CBs (in0 2xMxK bf16, in1 2xKxN bf16, out MxN bf16,
  intermediate MxN fp32 because fp32_dest_acc_en is on, bias N, the fused gate's ternary_a MxN and ternary_c N)
  against about 1428 KiB (MEM_MAX_KERNEL_SIZE 1497 KiB - default_l1_kernel_config_size 69 KiB). No L1 check in
  the factory: it would throw at CB allocation mid-forward, and a failed broker job resets the mesh. -> cells_unrunnable.
  to_qkv (6,6,16) 1136 KiB, (4,6,20) 1096 KiB, to_out (8,8,8) 1056 KiB fit.
- Caveat: models/tt_dit/utils/matmul.py get_matmul_config lets a legacy grid-table hit win over default_block_size.
  So the driver records the op's real config (M,K,N block) per clip: an op wrapper around
  ttnn.experimental.all_gather_minimal_matmul_async (proof of the arm), and on the unmeasured warm clips only it
  syncs before/after and sums ms per KxN per forward (to_qkv / to_out ms a forward rows).
- Arms as plan tokens: xs (served), xq6, xq4, xo8, xs2 (served again, drift). Each sets/unsets T1851_AGMM in the
  driver and clears `seen` so the arm's warm-up clip renders.
- Coordinator updates 22:28 PST: (1) chip fault reported on yyz2-c21u08 at 22:20 PST: checked 22:30 PST, box
  answers, 32 chips, broker idle, job 009 ended exit 0 at 22:22 PST -> stay on c21u08, re-check right before the
  send; else yyz2-d30u08's broker. (2) order 5658 (reboots for tt-kmd 2.13.0): my one job is <= 600 s,
  preemptable, resumes from clips on disk: nothing changes.

Next step: write patch1851.py (noise save after the end mark, aiclk, arm tokens, op wrapper), the agmm_config
trial patch, job1851.sh / run1851.sh / send1851.sh; stage /mnt/raid/smarton/fasth3-c21u08/t1851 (cp -al of
t1801/tree-79d8c58b378a, then the files that differ at tip 721c4cfd08d2 written as new files); ledger entry;
device-lint + occupancy; one run-bg job; rows; FLASH-LEFT.md lines; clean-up; result.json.

## 22:40 PST (run 7225, after compaction 5): design fixed, nothing staged or sent yet

- The denoise forwards replay a ttnn trace. So an arm change must release the denoise traces
  (`pipeline._release_denoise_traces()`, as the driver's `_overlap` does) and clear `seen` so the
  arm's warm-up clip re-captures. A Python wrapper on `all_gather_minimal_matmul_async` only sees the
  capture: it records the block sizes really used per KxN (no sync, no timers). "ms a forward" of
  to_qkv / to_out per arm = profiled served number (tasks 1637/1675) + the arm's forward delta.
- to_qkv and to_out pass pins (`_qkv_pins`, `_out_pins`): the trial patch in `agmm_kwargs` handles
  both the pin path (new MinimalMatmulConfig with the pin's subblock and grid) and the no-pin path.
  Key: `T1851_AGMM="<k>:<n>=<M>,<K>,<N>"`, read at call time.
- Arm tokens in the plan: xs, xq6, xq4, xo8, xs2 (served again). out-m12 is unrunnable (L1).
- Update 22:34 PST: send with `tt-project/harness/templates/broker-box/send.sh run yyz2-c21u08 1851
  <tag> 570 "<what>" -- <command>` under `ttp detach`; the kit needs `$Q/job.env` on the box
  (Q=/mnt/raid/smarton/fasth3-c21u08/t1851). Report: broker completed? rc file true? box-hours row?
- Staging plan: `cp -al t1801/tree-79d8c58b378a t1851/tree-721c4cfd08d2`, then replace (rm + new
  file) the 7 files that differ at tip + patched agmm_config.py, write COMMIT; env file copy with
  T1593_TREE=tree-721c4cfd08d2 in t1851/tasks/; job1851.sh = job1801.sh with t1851 paths.
- Next step: read job1801.sh 326-423 (arm-suffixed names in the done check), write patch1851.py,
  job1851.sh, run1851.sh, rows reader; ledger entry; stage; re-check broker; send; note the job id.

## 22:45 PST state (after compaction 6)
- Design is settled, no kit file written yet, nothing on the box, no ledger entry, no job sent.
- Trial key: `T1851_AGMM="<k>:<n>:<per_core_M>=<M>,<K>,<N>"`, read at call time at the return of
  `agmm_block_size` (agmm_config.py) and, guarded, on the pin path in `agmm_kwargs` (only when the pin's
  subblock tiles the new block). Arms: xs/xs2/xs3 (key unset), xq6 `5376:5376:12=6,6,16`,
  xq4 `5376:5376:12=4,6,20`, xo8 `7168:1344:12=8,8,8`. out-m12 does not fit L1 (1440 KiB of CBs).
- run1851.sh exit mapping for the harness kit's job.sh: 0/7/75 as they are, 76 -> 75, 6 -> 0 with a
  printed `T1851 inner rc=6` (true code in jobs/<name>.rc on the box).
- Next: write patch1851.py, agmm1851.py, job1851.sh (sed of job1801.sh, t1801 -> t1851 on lines 68/161/166,
  arm-token skip on line 174), run1851.sh, stage1851.sh, rows1851.py; py_compile / bash -n; tp-commit; ledger
  entry; stage /mnt/raid/smarton/fasth3-c21u08/t1851; re-check broker and 32 chips; send with
  `ttp detach t1851-a --idle-ok "waits on the yyz2-c21u08 broker" -- tt-project/harness/templates/broker-box/send.sh run yyz2-c21u08 1851 a 570 "<what>" -- bash /mnt/raid/smarton/fasth3-c21u08/t1851/run1851.sh a`.

## 22:51 PST state (run 7225, after the 7th compaction)

Done and in this folder: `agmm1851.py` (trial key `T1851_AGMM="<k>:<n>:<per_core_M>=<M>,<K>,<N>"` in agmm_config.py,
table and pin path), `patch1851.py` (drive1801.py -> drive1851.py: noise copy after the clip's end mark with
`noise_save_s`, arm tokens xs/xs2/xs3/xs4/xq6/xq4/xo8 that set the key and release the denoise traces, `agmm_blocks`
per clip row, chip clock at clip start / mid / end). Both applied and compiled in the run's kit folder.
L1: out-m12 does not fit (1440 KiB of CBs against about 1428 KiB) -> `cells_unrunnable`.

Box (update 22:47 PST, message id 5668): no job on yyz2-c21u08 before tt-buddy's free note (chip 22). No job of this
task has gone out. yyz2-d30u08 (`/mnt/raid/smarton/fasth3-d30u08`) has tree-721c4cfd08d2, build-a29b7b89691c, models,
inputs; at 22:50 PST its broker runs another owner's job 029 with job 015 queued, host load 64 (other owners' python).

Next: write job1851.sh (sed of job1801.sh; `T` comes from `hostname -s` there, both boxes covered), run1851.sh,
stage1851.sh, rows1851.py; stage `t1851` on d30u08 (and c21u08); send with
`tt-project/harness/templates/broker-box/send.sh run <alias> 1851 a 570 "..." -- bash <lane>/t1851/run1851.sh a`
under `ttp detach`; to d30u08 only if its 1-minute load is under 48, else c21u08 right after the free note.

## 22:58 PST: both boxes staged, nothing sent yet

- `stage1851.sh` ran for yyz2-d30u08 and yyz2-c21u08: `<lane>/t1851/` holds tree-721c4cfd08d2 (hard-link copy; the 7
  files that differ from 79d8c58b378a and the trial agmm_config.py written new, sha256 fc2366452dda5f5c; source trees
  untouched), drive1801.py (= patched driver), cases1801.json, job1851.sh, run1851.sh, job.env, tasks/<env file>.
  Ledger entries #10246 (d30u08) and #10247 (c21u08): undo `rm -rf <lane>/t1851` on each; close them after the rows
  are read and the folders removed.
- 22:53 PST: d30u08 host load 59 with two other jobs queued on its broker (too loaded for seconds rows); c21u08 load 25,
  32 chips at 800 MHz, but closed for FastH3 jobs until the coordinator passes tt-buddy's free note.
- Send (one command, after the free note, c21u08; or d30u08 if its load is under 48):
  `ttp detach t1851-a --idle-ok "waits on the yyz2-c21u08 broker" -- tt-project/harness/templates/broker-box/send.sh run yyz2-c21u08 1851 a 570 "Flash block-size trial, 5 arms" -- bash /mnt/raid/smarton/fasth3-c21u08/t1851/run1851.sh a`
  then `send.sh probe yyz2-c21u08 1851 a` is the retry_when. Stopped on time (7): send tag b with the plan
  `xs3,<3 clips>,<arms not done>` as run1851.sh's 2nd argument.
- Rows: copy `<lane>/t1851/out/t1851a-served/results.jsonl` here and run `rows1851.py results.jsonl ../t1844/results.jsonl`.

## 22:58 PST: handed off waiting, no job sent (run 7225)

- 22:56 PST: yyz2-d30u08 host load 62 (58 / 42), another owner's job on its broker: run1851.sh would end 75 there
  (load 48 or more) and seconds rows would be weak. yyz2-c21u08: load 25, its broker in a post-job device reset,
  queue empty; tt-buddy's free note had not been passed on. No FastH3 job of this task ran on either box.
- Next wake (light): read the task's updates. Free note for c21u08 there (or d30u08's 1-minute load under 48): re-read
  load and `tt-device-mcp status` on that box, run the send command of the section above (for d30u08 swap the alias
  and the lane folder /mnt/raid/smarton/fasth3-d30u08), `ttp note` the job, tp-commit tt-project/t1851/broker/, hand off waiting
  with retry_when `tt-project/harness/templates/broker-box/send.sh probe <alias> 1851 a`, wake_tier standard.
  No free note and d30u08 still loaded: wait again (time check, 10 min).
- Wake after the job (standard): the pending list of the summary: rows, second job if 7, FLASH-LEFT.md lines (the
  noise-copy line of step 1 too), kit report, box folders and ledger entries #10246 / #10247, result.json with message.

## Run 7245 (23:10 PST 12-13): the job is sent

- 23:00 PST update: yyz2-c21u08 is free from 22:39 PST and is the box for the job. Host load 33 at 23:12 PST.
- Sent 23:13 PST with the kit: `ttp detach --step none t1851-a1 --idle-ok ... -- tt-project/harness/templates/broker-box/send.sh run yyz2-c21u08 1851 a 570 "Flash block-size trial, 5 arms" -- bash /mnt/raid/smarton/fasth3-c21u08/t1851/run1851.sh a`.
  Broker job 027, queued at position 2 (behind task 1850's job 025 and another project's 026).
  Sender's records: tt-project/t1851/broker/ (a.job, a.submit, a.occ, a.probe); log and rc: tt-project/state/runs/7245/t1851-a1.{log,rc}.
- Kit finding 1 (for the harness follow-up): `ttp detach <name> -- send.sh run ...` with the default step (test) waits on
  blx04's realtime stream although the sender only sshes to the broker box; it needs `--step none` placed before the name
  (`ttp detach t1851-a --step none ...` is refused: "unknown option --step before the command"). send.sh's header does not say so.
  My first detach (t1851-a) waited there and was stopped by me before it submitted anything.
- FLASH-LEFT.md has section 8.10 with the noise-copy line (step 1) and the L1 fit; the device rows go below it.

Next step (the wake):
1. `tt-project/harness/templates/broker-box/send.sh probe yyz2-c21u08 1851 a` (0 = ended); `cat tt-project/state/runs/7245/t1851-a1.rc`
   and the log's last line `RC <code> SECONDS <s>`.
2. Kit report: `ssh yyz2-c21u08 'tt-device-mcp status -j 027 | head; cat /mnt/raid/smarton/fasth3-c21u08/t1851/rc/a; cat /mnt/raid/smarton/fasth3-c21u08/t1851/jobs/a.rc'`
   and `grep 1851 <box-hours file>` (bin/fasth3-box-hours): broker status completed? rc file = true code and seconds? box-hours row = real seconds?
3. Rows: scp `<lane>/t1851/out/t1851a-served/results.jsonl` to tt-project/t1851/, `python3 rows1851.py results.jsonl ../t1844/results.jsonl`.
   rc 7 (stopped on time): send tag b, plan `xs3,<3 clips>,<arms not done>` as run1851.sh's 2nd argument. rc 75 (load 48 or more): send again, new tag.
4. FLASH-LEFT.md 8.10 rows, result.json (`message`, cells, cells_unrunnable out-m12), follow-ups, clean-up of both lane folders, ledger #10246 / #10247.

## Run 7247 (23:21-23:30 PST 12-13): job 027 failed at collection, fixed, tag b sent

- Job 027 (tag a, yyz2-c21u08, started 23:21:02 PST): broker status `failed`, exit 6, 11.2 s, device never opened.
  First error line: `E   NameError: name 'ARMS1851' is not defined` (drive ...py:276 in plan_clips, reached from the
  module-level `_REFUSED = _arm_refusal()`). Cause: my patch put the constants with the helpers before `_render`,
  after the import-time plan. py_compile cannot see that.
- The broker did NOT reset or hold the box after job 027 (no hold / health-gate entry after it in `tt-device-mcp
  status`; the 23:18-23:21 hold was for another project's job 026). Its line: `Idle: 11.0s with the device held and
  no device work`.
- Kit report for job 027: broker showed it (`failed`, exit 6: run1851.sh passed the 6 on); `<lane>/t1851/rc/a` holds
  `6 11` (true code and seconds); the sender printed `JOB 027`, `RC 6 SECONDS 11`; box-hours row of 12-13 reads
  `task 1851 11 s Flash block-size trial, 5 arms, a (broker job 027, rc 6)`. So the kit's three records are right.
- Fixes (commit d5414a74e71c): patch1851.py puts ARMS1851 / ARM1851 / BLOCKS1851 before `plan_clips`, and lets the
  trial tokens through task 1700's import-time `arm_refusal` (a second refusal, found by the CPU check below, before
  any job was sent); run1851.sh ends the broker command 0 when the inner rc 6 is a collection failure (the true code
  stays in `jobs/<tag>.rc`).
- CPU check on the box before the resend (no device, `TT_VISIBLE_DEVICES=` kept empty, nice 19): the staged driver
  imported with the job's environment, `_REFUSED None`, plan of 20 entries (5 arm tokens, each with its warm clip
  and seeds 42 / 44), `pytest --collect-only`: 1 test collected. Staged driver sha256 64517da8a64b842a.
- Tag b sent 23:28 PST (broker job 032, started 23:28:24 PST) with the kit: `ttp detach --step none t1851-b1 ... send.sh run yyz2-c21u08 1851 b 570 ...
  -- bash /mnt/raid/smarton/fasth3-c21u08/t1851/run1851.sh b`. Box free at the send (no job running or queued, no
  HOLD, load 25.9, picker says yyz2-c21u08). Sender log and rc: tt-project/state/runs/7247/t1851-b1.{log,rc}.

Next step (unchanged from the list above):
1. `ssh yyz2-c21u08 'cat <lane>/t1851/jobs/b.rc; tail -30 <lane>/t1851/jobs/b.log'`; rc 0: copy
   `<lane>/t1851/out/t1851a-served/results.jsonl` here, `python3 rows1851.py results.jsonl ../t1844/results.jsonl`.
   rc 7 (stopped on time): send tag c with the same command (the driver skips the clips that exist), or with plan
   `xs3,<3 clips>,<arms not done>` as run1851.sh's 2nd argument. A device fault: one urgent note to Quad, no retry.
2. Rows into FLASH-LEFT.md 8.10, kit report, clean-up of both lane folders (ledger #10246, #10247), result.json.

## Run 7254 (00:10-00:40 PST 12-14): rows of broker job 032, close

- Job 032 (tag b): broker completed, exit 0, 277.9 s; `rc/b` = `0 278`; sender log `RC 0 SECONDS 278`; box-hours row 278 s. Job 027 (tag a): failed exit 6, `rc/a` = `6 11`, box-hours 11 s. No difference between the three records.
- Rows: `results.jsonl` (15 clips), table by `python3 rows1851.py results.jsonl ../t1844/results.jsonl`; job log `broker/b.job.log`.
- Verdict: to_qkv (6,6,16) and to_out (8,8,8) byte-equal (frames, latent, sound), no gain beyond served's spread (served forwards 8.079 s a clip in its first block, 8.164 s in its last). (4,6,20) not byte-equal, no gain. to_out M 12 does not fit L1 (not run).
- Driver fix: noise copy 0.028 s a clip after the end mark. Defect: the sha256 row hashes the kept reference after the clip changed it in place (differs from task 1844's row and between arms). Same noise shown by the served frames' sha256 equal to task 1844's. Fix is a follow-up (copy at the draw, or draw again after the clip).
- Written into FLASH-LEFT.md 8.10 with the gap, reconcile, ab-check and conclusion lines.
- Both lane folders removed and ledger #10246, #10247 closed (see result.json of run 7254).
