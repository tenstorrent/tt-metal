# Verifier perf baseline and per-stage breakdown

Box: Blackhole p150b ×8 (LoudBox 2×4, no wrap links). Harness: `eval/golden_tests/matmul_reduce_scatter/perf_measure.py`
(eval/ccl_perf.py protocol), 5 experiments × 500 calls, production router config (14 KiB + 64 B payload).

The flagged perf case (Kimi K2.7 o_proj, **Ring** G = 4 on a 1×4 TORUS_XY placement) cannot run on this box: there is
no 4-device ring (`resolve_pinned_mesh` finds none). It is measured through its **Linear G = 4 stand-in**: the golden
cell with the same shape, dtypes, scatter_dim, num_links and fidelity (`nodeids_focus.json`). The op compiles fp32
DEST for both the stand-in and the flagged case (fp32_dest_acc_en is a floor), so the datapath is identical; only the
schedule (LINE vs RING) differs.

## Headline (final code)

| Case | fastest chip | slowest chip | SOL (QB2, Line) | measured / SOL | measured − SOL |
|------|--------------|--------------|-----------------|----------------|----------------|
| 640×2048×7168, A bf16, W bf8b, sd −1, L2, HiFi2 (flagged shape, Linear stand-in) | **242.7 µs** | 263.7 µs | 61.8 µs (matmul) | 3.93× | 180.9 µs |
| 640×3072×7168, A bf16, W bf8b, sd −1, L2, HiFi3 (kimi_k3_kda_o_proj loose case, Linear) | 379.7 µs | 388.9 µs | 139.0 µs (matmul) | 2.73× | 240.7 µs |

Not dispatch-bound (max back-to-back gap 0.59 µs). Raw: `base/golden00000.json`, `base/golden00001.json`.

## Stage ablations (flagged shape, Linear stand-in, fastest chip)

`TT_MRS_ABLATE` (private, host `_ablations()`, kernels `mrs::ablate`) compiles out stages; results are wrong by design,
so these were measured with `CCL_PERF_QUICK=1`. Raw: `ablate_*/golden00000.json`.

| Variant | What runs | fastest | slowest | vs SOL term |
|---------|-----------|---------|---------|-------------|
| full | everything | 242.7 | 263.7 | 61.8 (matmul bound) |
| no_xfer | matmul + operand DRAM reads / multicast + store (no ports, no arrivals) | 222.6 | 226.9 | local work |
| no_xfer + no_math | **operand DRAM reads + line multicast only** | **152.7** | 157.3 | dram 40.1 → 3.8× |
| no_xfer + no_read | **matmul only** (credit-only windows) | **83.5** | 83.8 | matmul 61.8 → 1.35× |
| no_math + no_read | **transport only** (chain, ports, fabric, landing) | **173.3** | 178.1 | eth 45.9 (Line) → 3.8× |
| no_math | reads + transport | 205.4 | 215.4 | |
| no_read | matmul + transport | 181.7 | 187.6 | |

Reading:
- Local work (222.6) ≈ operand movement (152.7) + matmul (83.5) − 13.6: the reads and the matmul barely overlap. The
  reader serialises, per window, a full-window DRAM read (kb = Kt = 64 → 192 W tiles per W-line sender) → one
  barrier → a blocking handshake multicast, then the next operand; only 10 W-line senders (M_ON_X) read W.
- Transport alone (173.3) is as slow as the local work; in the full op it is mostly hidden behind the slow local
  work (full − no_xfer = 20.1 µs exposed). Once the local work approaches its ~85 µs matmul floor, transport becomes
  the critical path.
- The matmul itself is 1.35× its SOL (fp32 DEST half-sync subblocks ≤ 4 tiles; 12 output tiles per core at C = 2
  against 10.4 ideal).
