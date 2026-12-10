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

## Plan

One job, three arm processes (each about 80 s by task 1678's job A), inside 570 s:
1. arm-S as served: x00 and v00 must equal task 1663's twin in bytes.
2. arm-F: to_out, ff2 and the modulation at HiFi4 without approx mode (no attention change; cannot be refused for room).
3. arm-P: arm-F plus fp32 accumulation in the attention product; on a refusal that reads as memory, one more try at
   chunks (128, 256).
The rule's arm P is arm-P when it runs; if the device refuses it, arm P is the arm with the patches that fit (arm-F)
and the refusal is named. arm.json carries a `patches` record: asked, applied, what each op was given.
The compare runs on yyz2-c31u02 at nice 19 (never on yyz2-d30u08's host): velocity rows per pool against task 1663's
`ref/forward00.pt`, block samples against `/mnt/raid/smarton/fasth3-t1678`.

## Exact next step

1. Write `drive1691.py` (copy of `../t1678/drive1678.py`, T1678_ to T1691_, plus the patch code), `job1691.sh`
   (copy of `../t1678/job1678.sh`: three arms, no compare on the box, at most 2 jobs), `cmp1691.py`, `chain1691.sh`.
2. `bash -n`, Python parse, `ttp killscan`; commit with tp-commit.
3. Ledger entries for in/t1691, out/t1691, jobs/t1691-* on yyz2-d30u08 and the compare folder on yyz2-c31u02.
4. `ttp occupancy yyz2-d30u08 --step test`; `ttp detach chain1691 --idle-ok "waits on the yyz2-d30u08 lock" -- bash
   tt-project/t1691/chain1691.sh`; hand off `waiting`, light tier.
