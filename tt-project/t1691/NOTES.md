# Task 1691 notes

Times are EST (America/Toronto). Run 6520 started 02:16 EST 2026-12-10.

## Done

- Rule: `RULE-1691.md`, commit 1b1997308f80, written before any job. Never rewritten.
- Ledger entry 8809 (yyz2-c31u02 `/mnt/raid/smarton/fasth3-t1678`, the stored reference) renewed to 2026-12-17.
- No device job yet. No file of this task on any box yet.

## What the reading settled (tree c1c2bd5c8ad3, the lane's tree)

- Attention product at this shape (sp factor 8): `ttnn.transformer.ring_joint_scaled_dot_product_attention`, compute
  config `attn.sdpa_compute_kernel_config` (HiFi2, fp32 accumulation off), program config from
  `attn._sdpa_program_config(seq_local, ring=True)`, cached in `attn._sdpa_program_configs`.
  fp32 accumulation there selects the op's older compute path; it refuses a `matmul_math_fidelity` in the program
  config (so `attn.sdpa_matmul_fidelity = None`, cache cleared).
- Task 1196 (448x256): the kernel refused fp32 accumulation at the tree's chunk sizes for L1 room (1712128 B against
  1572864 B) and ran at q 128, k 256. Expect the same here: one more try at (128, 256) in the same process, named in
  the rows.
- to_out: the block calls `attn.to_out(..., **pin)` with the pin's compute config. Patch: a class-level wrapper of the
  linear's `forward`, keyed by `id(attn.to_out)`, swaps `compute_kernel_config` to HiFi4 without approx mode (keeps the
  pin's other fields) and records what it was given.
- ff2: `block.ff.ff2.compute_config` is the linear's own config; a `compute_kernel_config` passed to the feed-forward
  overrides it. Patch: set `ff2.compute_config` and wrap the ff2 linear's methods so a passed config is swapped too.
- Modulation: `block.mm_compute_kernel_config` is read at call time by the adaln projection and the gathers. Patch: set it
  to HiFi4 without approx mode. The gathers are a one-hot selector times a table, so little change is expected.
- Patch helpers to reuse: `tt-project/t1196/drive_t1196.py` lines 171-262 and 500-566 (`_config`, `_seen`, `_Chunks`,
  the wrappers, the retry after a memory refusal, the hang watchdog).

## Plan (changed 02:36 EST: the retry is its own process, order S, F, P, Pc)

One job, up to four arm processes (each about 80 s by task 1678's job A, plus kernel compiles), inside 560 s of the gate's end:
1. arm-S as served: x00 and v00 must equal task 1663's twin in bytes.
2. arm-F (`T1691_PATCH=out,ff`): to_out, ff2 and the modulation at HiFi4 without approx mode. Cannot be refused for room;
   it is 'the patches that fit' if the attention patch is refused, and half of the halving otherwise.
3. arm-P (`T1691_PATCH=sdpa,out,ff`): arm-F plus fp32 accumulation in the attention product at the tree's chunks.
4. arm-Pc (`T1691_PATCH=sdpa,out,ff T1691_CHUNKS=128,256`): only when arm-P was refused and `refusal.json` says memory.
   The retry is a new process (forward 1 may be a trace capture; a second try inside the process is not safe).
The rule's arm P is arm-P, else arm-Pc (chunks named in the rows), else arm-F with the refusal named.
arm.json carries a `patches` record: asked, applied, what each op was given.
No compare on yyz2-d30u08's host. The chain pulls the dumps to the project host (as chainall1678.sh `pull` does, in lock
holds of under 4 min), pushes them to yyz2-c31u02 `/mnt/raid/smarton/fasth3-t1678/dev1691/<arm>` under
`ttp lock --shared yyz2-c31u02`, and runs there at nice 19, 4 threads: `bin/cmpblk1678.py --ref $T/ref --dev S=.. --dev P=..
--out ..` (the stored per-block reference) and the velocity rows per pool.

## More that the reading settled (02:20-02:36 EST)

- ff2 gets no config from the block (`_ff1_kwargs` only renames ff1's): it uses its own `ff2.compute_config`, the object
  the block's `mm_compute_kernel_config` was at build time. Both are set by the patch.
- Chunks: the floor-rung override does not apply at 11296 rows a device, so `attn.measured_sdpa_chunk_sizes = _Chunks(any=..)`
  plus `attn._sdpa_program_configs.clear()` forces them.
- Patch point: `before_step` of the driver, right before forward 1, where `sv.install(target)` runs (`warmup=False`, so
  nothing ran before); `target.transformer_blocks`.
- job1678.sh's on-box compare (lines 181-192) is dropped in job1691.sh. Arm ends from the gate's end: S 150, F 300,
  P 440, Pc 560.
- Coordinator update 02:30 EST: the hand-off also states the visible fault from records only (tasks 1659, 1524, 1542,
  1663; TT Console's LightX2V clip if on record, else 'not known'); arm P under 0.95 or no visible fault on record: one
  paragraph of what is known, no third job. Obligation o569: `ttp obligation progress o569` at least every 2 h.

## State at 02:58 EST (after the 7th compaction): the chain runs detached, waiting for the lane lock

- Committed: `drive1691.py`, `job1691.sh` (e3c57a0792b4), `chain1691.sh`, `cmp1691.py` (053db987692a, 35857cae6e59),
  `FAULT-1691.md` (the visible fault from records: no artifact on record; more motion, a push-in, a few grey levels; no
  TT Console clip of this request on record: not known).
- Ledger: 8856 (yyz2-d30u08: in/t1691, out/t1691, jobs/t1691-*), 8857 (yyz2-c31u02: fasth3-t1678/dev1691), both to
  2026-12-17. 8809 renewed to 2026-12-17.
- Launched 02:54 EST: `ttp detach chain1691` (pid 3559866), log and rc in `tt-project/state/runs/6520/chain1691.{log,rc}`.
  Staged on the lane (sha256 equal). Job tag `c1210-0754-1`. The lane lock was held by Quad task 15637 since 02:51 EST;
  the chain waits in its queue (holds of up to 50 min, 8 times). No device job has run yet.
- The job (one device job, `job1691.sh`): arm-S as served, arm-F (`out,ff`), arm-P (`sdpa,out,ff`), arm-Pc (the same at
  chunks 128,256, only after a refusal of arm-P with `"retry_chunks": true`). No compare on the lane's host.
- After the job the chain fetches the small results to `/home/smarton/fasth3/data/t1691/job1`, pulls v00.pt of every arm
  and the block samples of the rule's arm P (arm-P, else arm-Pc, else arm-F), pushes them to yyz2-c31u02
  `/mnt/raid/smarton/fasth3-t1678/dev1691`, and runs there at nice 19 on 4 threads: `cmp1691.py` (velocity rows per pool
  against `in/forward00-fp32.pt`; its SELFCHECK wants arm-S / fp32 = 0.7363 / 0.9042 / 0.9386; python with torch:
  `/mnt/raid/smarton/fasth3-t1659/cpubf16/venv/bin/python`) and `bin/cmpblk1678.py` (S = task 1678's `dev/arm-S`, the
  same twin in bytes; P = this job's arm). Tables come to `/home/smarton/fasth3/data/t1691/cmp`
  (rows.json, rows.txt, blk1691.json, blk1691.txt, cmp.rc). Last log line: `CHAIN1691 done rc=<n>`.
- A second start of the chain sends no job once the box's DEVICE-JOBS has a line; markers in
  `/home/smarton/fasth3/data/t1691/marks` let it resume the pulls, pushes and the compare.

## Run 6538 (04:00-04:20 EST 12-10): the job is judged, the result is written

- Chain: `CHAIN1691 done rc=0` at 03:55 EST. Job `c1210-0754-1` on yyz2-d30u08, 02:57-03:02 EST, rc 0:
  `RESULT1691 S=ok F=ok P=fail Pc=ok twinS=equal`. 1 of 2 device jobs used. Chain pid 3559866 is gone; nothing of this
  task runs on any box.
- By RULE-1691.md: end 2, 'partly'. Frames 12-42 against fp32: arm S 0.7363 (SELFCHECK ok), arm F 0.7364, arm P
  refused for L1 room at the served chunks (1712128 B against 1572864 B), arm Pc (chunks 128/256) 0.7464. Line 0.95.
- No second job: arm P misses the line, and no visible artifact is on record (FAULT-1691.md). No further arm.
- Files: `RESULT-1691.md` (the hand-off's text), `rows1691.txt`, `rows1691.json`, `blk1691.txt`, `patches1691.json`,
  `arm-P-refusal.txt`. Full results: `/home/smarton/fasth3/data/t1691/job1` and `/home/smarton/fasth3/data/t1691/cmp`.
- `FIRST:` note sent 04:02 EST. Ledger entries 8856 (yyz2-d30u08) and 8857 (yyz2-c31u02) hold the dumps to 2026-12-17.
- Left: nothing but the hand-off (result.json, the receipt for o569). The end of the line is the coordinator's to
  propose; no follow-up starts a seventh task.

## Exact next step (the wake)

1. `tail -n 30 tt-project/state/runs/6520/chain1691.log`; `cat /home/smarton/fasth3/data/t1691/job1/RESULT1691`.
2. Arm S: `twinS=equal` in RESULT1691 and `SELFCHECK ok` in `cmp/rows.txt`, else the job's rows do not count (say so).
3. Arm P by RULE-1691.md: the 12-42 row of the rule's arm P against 0.95 and against arm S (0.7363; within 0.005 above
   counts as 'at arm S'). Name which arm it is, the chunks, and any refusal (`job1/arm-P/refusal.json`: first error line
   and the last 20 log lines from `job1/logs/<tag>.txt`). arm.json `patches` says what each op was given.
   arm-F against arm-P is the first halving (the linears alone against the linears plus the attention accumulation).
4. `ttp note "FIRST: ..."`, `ttp obligation progress o569 "<file or commit>"`.
5. No second job unless arm P reaches 0.95 AND a visible fault is on record: none is (FAULT-1691.md), so by the update of
   02:30 EST the task ends with one paragraph of what is known; no further arm. The end of the line is the
   coordinator's to propose.
6. Write a `RESULT-1691.md` with the rows per pool (S, F, P or Pc), the per-block samples (blk1691.txt), the reference in
   full, what is not known, the seconds cost as unknown; commit; `tp-commit --check`; result.json with `message` for the
   chat, cells rule, arm-s, arm-p, `no_push`, the conclusion; `ttp obligation receipt o569` once checked.
7. If the chain ended with rc 1 before the compare: read its log, fix the phase, start it again (it resumes; no new job).
