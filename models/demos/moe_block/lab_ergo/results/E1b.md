# E1b: full-sync gate/up DST (128-row sub-blocks at H 8192), chip 1, 2026-12-01

## What
Lab switch in `flat_routed_expert_plan.cpp` (shared tree, env-gated, off by default, not for merge):
- `FLAT_LAB_GU_FULL_SYNC=1`: gate/up pairs (np <= 2) get 8 DST tiles in a full-sync fp32 DST with no row passes,
  whatever the x ring holds (`gu_dst` returns {8, false}; `gu_full_sync` set when mt x gwt > 4). x blocks are
  streamed and popped once, as in the non-row-pass path.
- `FLAT_LAB_XSLOTS=n` forces the x ring size.
The factory and kernels already supported this (SE_DST_TILES = dst_tiles, `dst_full_sync_en`); only the planner gate changed.
Rebuilt incrementally (16 s); the installed `build/lib/_ttnncpp.so` was swapped by rename (see KNOWLEDGE: install).

## How to run
```
S=scripts/run_safe_pytest_fanout.sh; T=models/demos/moe_block/lab_ergo/test_e1_flat_proxy.py
FLAT_LAB_GU_FULL_SYNC=1 [FLAT_LAB_XSLOTS=12] E1_MODELS=ergo_proxy,glm53 $S --chip 1 --profile --run-all "$T::test_e1_perf" -s
FLAT_LAB_GU_FULL_SYNC=1 E1_MODELS=ergo_proxy,glm53 $S --chip 1 --run-all "$T::test_e1_accuracy" -s
```

## Results (8 experts a chip, uniform, fast dispatch + tracy, avg of 6 calls, spread < 1%; first-to-last start <= 1.6 us)

Plan with full-sync: mt 4 (128-row sub-blocks), 64 gate/up x 2 tiles, 32 down x 8 columns, hbuf 2 (was 3).

| rows on chip | Ergo proxy, E1 (64 rows) | Ergo FS x24 | Ergo FS x16 | Ergo FS x12 | Ergo FS x8 | GLM, E1 (row passes) | GLM FS x24 |
|---|---|---|---|---|---|---|---|
| 1237 | 697.9 | 667.6 | 669.5 | 665.0 | 670.1 | 516.8 | 500.8 |
| 2500 | 1167.5 | 927.9 | 869.7 | 882.8 | 897.4 | 746.4 | 676.2 |
| 5034 | 2081.4 | 1500.5 | 1605.5 | 1527.3 | 1544.5 | 1185.6 | 1177.3 |
| flat arena | 1,054,720 | 1,447,936 | 1,247,232 | 1,247,232 | 1,247,232 | 1,343,488 | |

- Ergo proxy: **-4 / -24 / -27%** at x12. Slope over the range: 0.227 us a row (E1: 0.364); vs GLM's 0.176 that is 1.29x,
  about the H ratio (1.33): the 64-row penalty is gone, Ergo now costs its width.
- GLM with full-sync instead of row passes: -3.1 / -9.4 / -0.7%. Full-sync is not worse than row passes even where the ring
  holds the whole K.
- x ring 8-24 slots: within ~7%, not monotonic (x16 best at 2500 rows, x24 at 5034). The arena falls 1.448 -> 1.247 MB
  below 24 slots (the down cores' h buffers then set it), which leaves ~200 KB a gate/up cell free for the combine's
  FlatCores landing (E3 counted free tails at a 1030 KB flat arena: re-check).
- Accuracy: all 6 cases pass, worst expert PCC 0.9982 (unchanged).

## Not done
- Gated proxy only (Ergo's non-gated up/down is E4); 16 experts a chip (the 4x4 load); 12x10 grid.
- Why the x-ring effect is non-monotonic (per-stage zones).
- hbuf 2 vs 3: full-sync's plan took 2 h buffers; not swept.
