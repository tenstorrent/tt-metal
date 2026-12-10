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

## State at 02:45 EST (after the 5th compaction)

- `drive1691.py` written: the copy of task 1678's driver plus `PATCH`/`CHUNKS`, `_config`, `_seen`, `_Chunks`, `_patch(tr, rec)`
  (class-level wrappers keyed by id for to_out, ff2, adaln_proj; the SDPA op wrapper; the three patch groups; restore),
  the call in `before_step` right before the saver's install, `refusal.json` on any exception of the arm (with
  `"memory": true|false`), `patch`/`chunks`/`patches` in arm.json. Parses; killscan clean. Arms: arm-S, arm-F, arm-P, arm-Pc.
- SDPA patch rule (task 1196's): the fidelity in force (`sdpa_matmul_fidelity`, else the compute config's) moves into the
  compute config, `fp32_dest_acc_en=True`, `sdpa_matmul_fidelity=None`, program config cache cleared: only the accumulation changes.
- The visible fault from records: `FAULT-1691.md` (no artifact on record; more motion, a push-in, a few grey levels; no
  TT Console clip of this request on record).
- Still to write: `job1691.sh`, `chain1691.sh`. No device job yet, no file of this task on any box, no ledger entry yet.

## Exact next step

1. Write `drive1691.py` (copy of `../t1678/drive1678.py`, T1678_ to T1691_, plus the patch code), `job1691.sh`
   (copy of `../t1678/job1678.sh`: three arms, no compare on the box, at most 2 jobs), `cmp1691.py`, `chain1691.sh`.
2. `bash -n`, Python parse, `ttp killscan`; commit with tp-commit.
3. Ledger entries for in/t1691, out/t1691, jobs/t1691-* on yyz2-d30u08 and the compare folder on yyz2-c31u02.
4. `ttp occupancy yyz2-d30u08 --step test`; `ttp detach chain1691 --idle-ok "waits on the yyz2-d30u08 lock" -- bash
   tt-project/t1691/chain1691.sh`; hand off `waiting`, light tier.
