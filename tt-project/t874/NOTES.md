# t874 notes: size cuts B (balance by steps) and C (member tables) on CPU

Run 3240 started 16:18 PST 2026-11-27. CPU only, nothing lands (`no_push`).

## Inputs
- Masks (10 s, 10 served-recipe): `/home/smarton/fasth3/data/t764/masks/f243/mask_sol_step{1,5}_layer{0,12,24,36,48}.npz`
  (`mask` = [8 shards, 14 heads, 150 Q blocks, 1200 K blocks], TP rank 0). Profiled case sol:s5l24 = step5 layer24.
- Profile (main with marks): `/home/smarton/fasth3/data/exabox/t840-prof-1127T171601/out_mprofg/` (raw CSV 110 MB;
  per-core rows only in the raw CSV, `reduced.json` holds chip mean/max/min).
- Kernels as profiled: `/home/smarton/fasth3/data/t840/kern/mprofg/`, sources `/home/smarton/fasth3/data/t840/src/cut/`;
  factory from git commit d149eaae9a9c.

## Model facts (from the sources)
- Units a chip: 14 heads x 150 Q blocks = 2100, head-major; 110 cores; static split 20 units on the first 10 cores, 19 after.
- Unit cost = kept real-token blocks of the unit's mask row (all 8 shards) + 24 (`kUnitCost`), cap 4095.
- Cross-chip `place_swaps`, then in-chip `plan_unit_tables` (static kept when 5*static_max <= 6*max(mean, biggest unit)).
- Compute: per (pass, ring iteration) per piece (or pair of pieces on a one-head core): `step_pieces` builds the member
  tables, then `res_run_groups` packs members by width into steps of at most kQkCap tiles; each step pays stage S1.
- Mark slot 32 ("member tables") = start of `step_pieces` to just before `run_groups` (blk_count loop + member loop +
  key-bias wait). Timed on TRISC UNPACK only; math and pack threads build the same tables.

## Plan
1. percore874.py: per-core life, slot sums and end marks from the raw CSV (detached, fasth3-cpu).
2. replay874.py: port of the plan + step and table counts on the 10 masks; fit per-step and per-block time; predict spread.
3. MESSAGE.md: table of B and C, reconcile, gap to 1.55x and 3.7 s.

## Result (2026-11-27 PST): see MESSAGE.md

- B1 (step-aware cost, same planner): -0.49 ms a call mean, 0.00 on the profiled mask. No saving.
- B2 (deal by K/V piece): 0.26 median / 0.76 mean ms a call on the model; not yet recommended.
- C: nothing is rebuilt inside a call; the cost is the scan. C1 0.2-0.4 ms a call, C2 up to 0.70.
- Corrections to earlier notes here: chips 17/21/25/29 are ring position 6 with a static plan (not "shard 7");
  a step has 50 sparse calls, a clip 400 (#872), not 48 / 384.
- Data: /home/smarton/fasth3/data/t874/fit874.json, twohead874.jsonl.
