# RA.3 (reproduce the roofline numbers on c10u02): do RA.1 and the c03u08 reference hold on RA.1's own node?

Measurement only: no model, test or op change. Node bh-glx-110-c10u02 (RA.1's node), head 20bac00bffe (model, forks, ttnn
identical to RA.1's code), 2026-12-14. Same commands as RA.1 (taken from the runner's records of 12-10), same extractors
(`RA.1_extract_wd4.py`, `RA.1_extract_profiles.py`) and roofline (`RA.1_roofline.py`), unchanged.
`roofline_utilization.py` restored from the c03u08 reference (byte-for-byte the printed heredoc).
New: `RA.3_compare.py` (the tables below), `RA.3_ref_c03u08.json` (the c03u08 numbers that survive, typed in by hand).

## Verdict (plain)

**RA.1 reproduces on this node, in totals, per row, in bounds and in the top-5 gaps.**

- **Totals:** serving path 79.7 ms (131k) and 96.1 ms (1M) against RA.1's 79.2 / 94.3 (rows summed, median of 4 runs):
  +0.6 % and +1.9 %; at 1M RA.3's runs (95.6-101.1) overlap RA.1's (95.2-96.5), with the same run-to-run booking noise
  WD.4 saw at 1M. Decoder path (profile sections): 171.9-172.5 vs 171.2-171.9 ms at 131k, 277.4-279.3 vs 274.7-278.9 at 1M.
- **Rows beyond run-to-run spread: 2**, both known booking noise, not an op: the engram upload booked under layer 0
  (0.008 -> 0.146 ms) and layer 0's history sends at 1M (0.002 -> 0.674 ms; WD.4 listed layer_send at 1M as run-to-run).
  (Rule: |delta| > 10 %, a side >= 0.05 ms a layer, RA.1's runs and RA.3's runs do not overlap; both nodes' raw runs are on this node.)
- **Bounds: no change** in any row of any cell.
- **Top-5 gaps: same in 3 of 4 cells.** The serving path (both positions) and the 1M decoder path are identical in members and
  order. Decoder path at 131k: 5th place swaps between two near-equal rows (attention projections 3.82 -> 3.81 ms,
  mHC post (attention) 3.73 -> 3.88 ms).
- **Utilization (share of the chunk, % of matmul FPU / DRAM / link peak) moves by at most 1-2 points** in every large piece
  (routed experts + combine DRAM 55 % at 131k / 59 % at 1M; projections DRAM 61-62 %; MoE dispatch links 82 %; indexer
  score FPU 34 % at 1M serving, 30 % on the 1M decoder path).

**The c03u08 node was the slow one.** Its 3-5 % higher serving totals (83.4 / 100.5 ms) do not appear here, on the same
code. Its open question "were RA.1's 1M decoder rows outliers?" is answered: no. RA.3 gets the same high values again on
this node (decoder candidate layer 20: engram 0.475 -> 0.663, attention other 0.669 -> 0.792; re-index layers: mHC post
0.583 -> 0.653, router + shared expert 0.705 -> 0.704 ms a layer), where c03u08 had 0.114 / 0.321 / 0.301 / 0.493. So these
rows differ between nodes, not between runs. Cause of the node difference: not determined (not asked).

One caveat on the decoder totals: c03u08 quoted 176.5-177.0 ms at 131k as "+3 % over RA.1's 171". The per-op rows summed
give 176.1-176.4 (RA.1) and 176.7-177.2 (RA.3) on this node, while the profile's section sum gives 171-172. The reference
does not say which sum it used; if it was the rows sum, its decoder offset at 131k was a comparison of two different sums.

## What ran (facts)

| | RA.1 (12-10, this node) | c03u08 reference (12-11) | RA.3 (12-14, this node) |
|---|---|---|---|
| node | bh-glx-110-c10u02 | bh-glx-120-c03u08 | bh-glx-110-c10u02 |
| AICLK (record meta) | 1.3509 GHz | 1.3506 GHz | 1.3505 (probe) / 1.3320 (measurement record) |
| serving path | WD.4 record | own run | own run, 0 program builds after warm-up in every cell |

- (a) Serving path: `tests/perf/test_wd1_chunk_time.py`, the gate's packed env, `DS41_DECODER_SKIP=decode`, `WD1_ENTRY=harness,serving
  WD1_PROF=4 WD1_CASES=4x2k WD1_KINDS=steady WD1_POS=131072,1024000`, resident runner (tracking off, reserve 25 GB). Each cell: 7
  plain, 7 instrumented, 3 fine, 2 rt, 4 profiled runs. Tables use the harness cell (as RA.1). Probe first (131k, 1 profiled run:
  79.4 ms). Raw: /scratch/dnijemcevic/ra3/wd4.json.gz.
- (b) Decoder layers: `tests/test_profile.py`, `BRINGUP_CHUNK=8192 DS41_PACKED=off DS41_POS_DYNAMIC=on DS41_ENGRAM_TABLE=resident
  BRINGUP_POS_TOKENS=agentic_cc DS41_DECODER_SKIP=off`, `BRINGUP_POS` 131072 / 1024000, 3 runs each (the first 131k run was the
  probe). The per-op rows are in the profile json itself (no merge needed). Raw: /scratch/dnijemcevic/ra3/profiles/.
- Model loads: 3 (21 layers for (a); 40 layers for (b); the runner started a new process again for the 1M profiles). Host RAM with
  the model held: 115-120 GB available of 377 GB.
- Device time: ~20 minutes including loads.

## Not validated / limits

- c03u08's per-layer-type rows did not survive (only its totals, the 131k serving piece table, the first 8 pieces at 1M, two decoder
  pieces at 1M and its gap list): that column is empty in the per-layer tables and partly empty in the piece tables.
- The record's AICLK reads 1.332 GHz in the measurement and 1.3505 in the probe; the totals match RA.1 anyway. Not investigated.
- Only device time; walls are recorded in the raw file but not compared here.

Recompute (repo root): `python3 <results>/RA.3_compare.py /scratch/dnijemcevic/wd4/wd4.json.gz /scratch/dnijemcevic/ra1/profiles
/scratch/dnijemcevic/ra3/wd4.json.gz /scratch/dnijemcevic/ra3/profiles`; per-piece tables alone:
`python3 roofline_utilization.py RA.3_rows_wd4.json RA.3_rows_dec.json`.

## Totals: device ms a chunk (rows summed; per run)

| cell | RA.1 median | RA.1 runs | c03u08 | RA.3 median | RA.3 runs | RA.3 vs RA.1 |
|---|---|---|---|---|---|---|
| 4x2k|steady|131072 | 79.2 | [79.5, 79.5, 79.9, 79.9] | [82.2, 83.9, 83.3, 83.4] | 79.7 | [80.8, 80.6, 80.2, 79.8] | +1 % |
| 4x2k|steady|1024000 | 94.3 | [96.5, 95.2, 96.4, 95.9] | [102.1, 99.8, 101.2, 99.5] | 96.1 | [95.6, 98.5, 101.1, 100.1] | +2 % |
| single|dec|131072 | 175.7 | [176.2, 176.1, 176.4] | [176.5, 177.0, 176.7] | 176.8 | [177.1, 177.2, 176.7] | +1 % |
| single|dec|1024000 | 281.2 | [280.7, 284.7, 280.2] | [280.5, 281.9, 282.6] | 281.6 | [285.1, 284.2, 283.3] | +0 % |

Decoder profiles, device ms from the profile's sections (the number RA.1 and c03u08 quote; it leaves out the MoE
dispatch / head / tail rows that only the per-op rows carry):

| position | RA.1 runs | c03u08 runs | RA.3 runs |
|---|---|---|---|
| 131072 | [171.3, 171.2, 171.9] | [176.5, 177.0, 176.7] | [172.5, 172.3, 171.9] |
| 1024000 | [275.3, 278.9, 274.7] | [280.5, 281.9, 282.6] | [279.3, 277.9, 277.4] |

## Per unique layer type: Serving path (layers 0-19 + layer 20's KV head; 4x2k steady, harness entry)

c03u08's per-layer rows were not printed in the surviving reference: that column is empty here (see the piece tables).


### position 131072


#### window (L0): RA.1 3.53 / RA.3 3.80 ms a layer (+8 %)

| module | RA.1 ms | c03u08 ms | RA.3 ms | delta % | RA.1 runs min-max | RA.3 runs min-max | bound RA.1 / RA.3 | ratio RA.1 / RA.3 | beyond spread |
|---|---|---|---|---|---|---|---|---|---|
| MoE experts + combine | 0.948 | | 0.939 | -1 % | 0.915-1.221 | 0.913-0.962 | DRAM | 1.8x / 1.8x |  |
| attention: wq_b / wo_a / wo_b | 0.554 | | 0.750 | +35 % | 0.547-0.560 | 0.497-1.019 | DRAM | 1.8x / 2.4x |  |
| MoE dispatch (CCL) | 0.362 | | 0.367 | +1 % | 0.349-0.403 | 0.359-0.394 | link | 1.2x / 1.2x |  |
| MoE head: router + shared expert | 0.267 | | 0.273 | +2 % | 0.262-0.299 | 0.269-0.276 | link | 1.7x / 1.7x |  |
| mHC pre | 0.248 | | 0.248 | -0 % | 0.248-0.250 | 0.247-0.249 | DRAM | 4.0x / 4.0x |  |
| attention: sparse SDPA | 0.220 | | 0.203 | -8 % | 0.213-0.234 | 0.198-0.212 | DRAM | 3.2x / 3.0x |  |
| attention: RoPE | 0.194 | | 0.169 | -13 % | 0.182-0.214 | 0.166-0.554 | DRAM | 1.5x / 1.3x |  |
| mHC post (attention) | 0.182 | | 0.183 | +1 % | 0.178-0.184 | 0.179-0.188 | DRAM | 3.6x / 3.6x |  |
| engram upload (device side of the host copy) | 0.008 | | 0.146 | +1828 % | 0.000-0.066 | 0.079-0.212 | none (latency) | - / - | **yes** |
| history sends (CCL) | 0.145 | | 0.136 | -6 % | 0.112-0.149 | 0.112-0.700 | link | 22.8x / 21.4x |  |
| mHC post (FFN) + window carry | 0.100 | | 0.097 | -3 % | 0.098-0.106 | 0.094-0.108 | DRAM | 1.8x / 1.8x |  |
| q_a projection | 0.090 | | 0.090 | -0 % | 0.090-0.091 | 0.089-0.090 | DRAM | 2.1x / 2.1x |  |
| MoE tail | 0.088 | | 0.083 | -6 % | 0.075-0.118 | 0.069-0.116 | link | 4.5x / 4.2x |  |
| window carry (CCL) | 0.069 | | 0.069 | +0 % | 0.069-0.069 | 0.069-0.070 | link | 6.4x / 6.4x |  |
| norms | 0.048 | | 0.048 | +0 % | 0.047-0.048 | 0.048-0.048 | DRAM | 7.1x / 7.0x |  |

#### window + engram (L1): RA.1 4.96 / RA.3 4.97 ms a layer (+0 %)

| module | RA.1 ms | c03u08 ms | RA.3 ms | delta % | RA.1 runs min-max | RA.3 runs min-max | bound RA.1 / RA.3 | ratio RA.1 / RA.3 | beyond spread |
|---|---|---|---|---|---|---|---|---|---|
| engram | 1.444 | | 1.409 | -2 % | 1.412-1.447 | 1.400-1.428 | DRAM | 2.6x / 2.6x |  |
| MoE experts + combine | 0.916 | | 0.945 | +3 % | 0.855-0.929 | 0.855-0.984 | DRAM | 1.7x / 1.8x |  |
| attention: wq_b / wo_a / wo_b | 0.564 | | 0.562 | -0 % | 0.563-0.571 | 0.551-0.581 | DRAM | 1.8x / 1.8x |  |
| attention: sparse SDPA | 0.399 | | 0.403 | +1 % | 0.348-0.440 | 0.385-0.478 | DRAM | 5.8x / 5.9x |  |
| MoE dispatch (CCL) | 0.312 | | 0.331 | +6 % | 0.308-0.348 | 0.306-0.353 | link | 1.0x / 1.1x |  |
| MoE head: router + shared expert | 0.289 | | 0.289 | -0 % | 0.274-0.337 | 0.259-0.340 | link | 1.8x / 1.8x |  |
| mHC post (attention) | 0.201 | | 0.222 | +10 % | 0.181-0.301 | 0.179-0.251 | DRAM | 3.9x / 4.3x |  |
| attention: RoPE | 0.209 | | 0.206 | -2 % | 0.183-0.221 | 0.193-0.216 | DRAM | 1.6x / 1.6x |  |
| mHC post (FFN) + window carry | 0.171 | | 0.181 | +6 % | 0.164-0.184 | 0.173-0.189 | DRAM | 3.1x / 3.3x |  |
| history sends (CCL) | 0.113 | | 0.116 | +2 % | 0.108-0.130 | 0.097-0.121 | link | 17.9x / 18.2x |  |
| MoE tail | 0.101 | | 0.073 | -28 % | 0.066-0.139 | 0.069-0.150 | link | 5.1x / 3.7x |  |
| q_a projection | 0.089 | | 0.091 | +1 % | 0.088-0.090 | 0.090-0.091 | DRAM | 2.1x / 2.1x |  |
| history decode / pack (per chunk) | 0.076 | | 0.076 | +1 % | 0.075-0.076 | 0.076-0.077 | DRAM | 14.1x / 14.2x |  |
| window carry (CCL) | 0.054 | | 0.054 | +0 % | 0.054-0.054 | 0.054-0.058 | link | 6.4x / 6.4x |  |
| norms | 0.018 | | 0.018 | +1 % | 0.018-0.018 | 0.018-0.018 | DRAM | 7.1x / 7.1x |  |

#### compressed-KV source (L2, L8): RA.1 5.65 / RA.3 5.64 ms a layer (-0 %)

| module | RA.1 ms | c03u08 ms | RA.3 ms | delta % | RA.1 runs min-max | RA.3 runs min-max | bound RA.1 / RA.3 | ratio RA.1 / RA.3 | beyond spread |
|---|---|---|---|---|---|---|---|---|---|
| indexer | 1.048 | | 1.043 | -0 % | 1.034-1.061 | 1.030-1.063 | FPU | 3.5x / 3.4x |  |
| MoE experts + combine | 0.871 | | 0.869 | -0 % | 0.852-0.905 | 0.850-0.879 | DRAM | 1.7x / 1.6x |  |
| compressor | 0.605 | | 0.607 | +0 % | 0.604-0.610 | 0.600-0.612 | link | 1.9x / 1.9x |  |
| attention: sparse SDPA | 0.543 | | 0.549 | +1 % | 0.533-0.559 | 0.544-0.550 | DRAM | 3.6x / 3.7x |  |
| attention: wq_b / wo_a / wo_b | 0.490 | | 0.489 | -0 % | 0.489-0.490 | 0.489-0.492 | DRAM | 1.6x / 1.6x |  |
| indexer top-k | 0.441 | | 0.441 | -0 % | 0.441-0.441 | 0.441-0.441 | DRAM | 13.5x / 13.5x |  |
| MoE dispatch (CCL) | 0.364 | | 0.367 | +1 % | 0.352-0.381 | 0.334-0.400 | link | 1.2x / 1.2x |  |
| MoE head: router + shared expert | 0.280 | | 0.265 | -5 % | 0.267-0.294 | 0.263-0.293 | link | 1.8x / 1.7x |  |
| mHC post (attention) | 0.204 | | 0.189 | -8 % | 0.190-0.218 | 0.180-0.226 | DRAM | 4.0x / 3.7x |  |
| mHC post (FFN) + window carry | 0.170 | | 0.171 | +1 % | 0.156-0.178 | 0.165-0.183 | DRAM | 3.1x / 3.1x |  |
| attention: RoPE | 0.170 | | 0.171 | +0 % | 0.170-0.171 | 0.170-0.172 | DRAM | 1.3x / 1.3x |  |
| attention index table | 0.143 | | 0.143 | +0 % | 0.143-0.143 | 0.143-0.144 | none (latency) | - / - |  |
| history sends (CCL) | 0.121 | | 0.122 | +0 % | 0.121-0.122 | 0.121-0.122 | link | 19.1x / 19.1x |  |
| MoE tail | 0.082 | | 0.090 | +9 % | 0.074-0.093 | 0.077-0.099 | link | 4.2x / 4.6x |  |
| window carry (CCL) | 0.079 | | 0.080 | +1 % | 0.074-0.103 | 0.075-0.087 | link | 11.1x / 11.3x |  |
| index-key sends (CCL) | 0.039 | | 0.039 | -0 % | 0.039-0.040 | 0.039-0.041 | link | 14.6x / 14.6x |  |

#### source + engram (L14): RA.1 6.55 / RA.3 6.57 ms a layer (+0 %)

| module | RA.1 ms | c03u08 ms | RA.3 ms | delta % | RA.1 runs min-max | RA.3 runs min-max | bound RA.1 / RA.3 | ratio RA.1 / RA.3 | beyond spread |
|---|---|---|---|---|---|---|---|---|---|
| indexer | 1.031 | | 1.067 | +4 % | 1.020-1.072 | 1.019-1.104 | FPU | 3.4x / 3.6x |  |
| engram | 0.998 | | 1.003 | +1 % | 0.989-1.012 | 0.998-1.026 | FPU | 1.8x / 1.8x |  |
| MoE experts + combine | 0.903 | | 0.902 | -0 % | 0.887-0.927 | 0.898-0.906 | DRAM | 1.7x / 1.7x |  |
| compressor | 0.581 | | 0.580 | -0 % | 0.574-0.586 | 0.578-0.580 | link | 1.9x / 1.9x |  |
| attention: sparse SDPA | 0.495 | | 0.494 | -0 % | 0.489-0.502 | 0.490-0.506 | DRAM | 3.3x / 3.3x |  |
| attention: wq_b / wo_a / wo_b | 0.490 | | 0.489 | -0 % | 0.488-0.501 | 0.488-0.492 | DRAM | 1.6x / 1.6x |  |
| indexer top-k | 0.441 | | 0.441 | +0 % | 0.440-0.441 | 0.441-0.441 | DRAM | 13.4x / 13.5x |  |
| MoE dispatch (CCL) | 0.347 | | 0.352 | +2 % | 0.331-0.357 | 0.343-0.399 | link | 1.1x / 1.2x |  |
| MoE head: router + shared expert | 0.291 | | 0.272 | -6 % | 0.280-0.299 | 0.265-0.295 | link | 1.8x / 1.7x |  |
| mHC post (attention) | 0.185 | | 0.181 | -2 % | 0.183-0.195 | 0.179-0.184 | DRAM | 3.6x / 3.5x |  |
| mHC post (FFN) + window carry | 0.175 | | 0.172 | -2 % | 0.161-0.183 | 0.151-0.181 | DRAM | 3.2x / 3.1x |  |
| attention: RoPE | 0.171 | | 0.171 | -0 % | 0.171-0.172 | 0.170-0.171 | DRAM | 1.3x / 1.3x |  |
| attention index table | 0.143 | | 0.143 | -0 % | 0.142-0.145 | 0.142-0.144 | none (latency) | - / - |  |
| history sends (CCL) | 0.122 | | 0.122 | +0 % | 0.121-0.122 | 0.121-0.122 | link | 19.2x / 19.2x |  |
| MoE tail | 0.076 | | 0.072 | -5 % | 0.071-0.082 | 0.070-0.075 | link | 3.9x / 3.7x |  |
| window carry (CCL) | 0.062 | | 0.067 | +9 % | 0.054-0.076 | 0.054-0.097 | link | 7.9x / 9.0x |  |
| index-key sends (CCL) | 0.039 | | 0.039 | +0 % | 0.039-0.040 | 0.038-0.041 | link | 14.4x / 14.4x |  |

#### reuse (L3-7, 9-13, 15-19): RA.1 3.49 / RA.3 3.50 ms a layer (+0 %)

| module | RA.1 ms | c03u08 ms | RA.3 ms | delta % | RA.1 runs min-max | RA.3 runs min-max | bound RA.1 / RA.3 | ratio RA.1 / RA.3 | beyond spread |
|---|---|---|---|---|---|---|---|---|---|
| MoE experts + combine | 0.974 | | 0.976 | +0 % | 0.967-0.981 | 0.974-0.979 | DRAM | 1.8x / 1.8x |  |
| attention: sparse SDPA | 0.531 | | 0.531 | +0 % | 0.525-0.535 | 0.527-0.536 | DRAM | 3.5x / 3.5x |  |
| attention: wq_b / wo_a / wo_b | 0.494 | | 0.494 | -0 % | 0.493-0.495 | 0.493-0.495 | DRAM | 1.6x / 1.6x |  |
| MoE dispatch (CCL) | 0.374 | | 0.380 | +2 % | 0.366-0.386 | 0.367-0.383 | link | 1.2x / 1.2x |  |
| MoE head: router + shared expert | 0.280 | | 0.279 | -0 % | 0.271-0.288 | 0.275-0.295 | link | 1.8x / 1.8x |  |
| mHC post (attention) | 0.195 | | 0.189 | -3 % | 0.194-0.206 | 0.188-0.198 | DRAM | 3.8x / 3.7x |  |
| mHC post (FFN) + window carry | 0.171 | | 0.173 | +1 % | 0.165-0.174 | 0.172-0.176 | DRAM | 3.1x / 3.1x |  |
| attention: RoPE | 0.173 | | 0.171 | -1 % | 0.172-0.179 | 0.170-0.172 | DRAM | 1.3x / 1.3x |  |
| q_a projection | 0.089 | | 0.089 | +0 % | 0.089-0.090 | 0.089-0.089 | DRAM | 2.1x / 2.1x |  |
| MoE tail | 0.087 | | 0.083 | -4 % | 0.079-0.098 | 0.078-0.094 | link | 4.4x / 4.2x |  |
| window carry (CCL) | 0.054 | | 0.054 | +0 % | 0.054-0.054 | 0.054-0.054 | link | 6.4x / 6.4x |  |
| index-key sends (CCL) | 0.029 | | 0.027 | -7 % | 0.018-0.032 | 0.018-0.035 | link | 80.8x / 75.3x |  |
| engram upload (device side of the host copy) | 0.005 | | 0.021 | +303 % | 0.009-0.043 | 0.000-0.074 | none (latency) | - / - |  |
| norms | 0.018 | | 0.018 | -0 % | 0.018-0.018 | 0.018-0.018 | DRAM | 7.3x / 7.3x |  |
| history sends (CCL) | 0.010 | | 0.011 | +7 % | 0.009-0.016 | 0.010-0.017 | link | 23.5x / 25.1x |  |

#### L20 KV head only (serving): RA.1 0.56 / RA.3 0.56 ms a layer (-0 %)

| module | RA.1 ms | c03u08 ms | RA.3 ms | delta % | RA.1 runs min-max | RA.3 runs min-max | bound RA.1 / RA.3 | ratio RA.1 / RA.3 | beyond spread |
|---|---|---|---|---|---|---|---|---|---|
| compressor | 0.561 | | 0.561 | -0 % | 0.558-0.564 | 0.555-0.569 | link | 1.6x / 1.6x |  |

### position 1024000


#### window (L0): RA.1 4.96 / RA.3 5.39 ms a layer (+9 %)

| module | RA.1 ms | c03u08 ms | RA.3 ms | delta % | RA.1 runs min-max | RA.3 runs min-max | bound RA.1 / RA.3 | ratio RA.1 / RA.3 | beyond spread |
|---|---|---|---|---|---|---|---|---|---|
| history decode / pack (per chunk) | 1.325 | | 1.302 | -2 % | 1.294-1.353 | 1.256-1.329 | DRAM | 10.5x / 10.3x |  |
| MoE experts + combine | 0.808 | | 0.807 | -0 % | 0.790-0.811 | 0.788-0.814 | DRAM | 1.5x / 1.5x |  |
| history sends (CCL) | 0.002 | | 0.674 | +36269 % | 0.002-0.002 | 0.660-0.748 | none (latency) | - / - | **yes** |
| attention: wq_b / wo_a / wo_b | 0.562 | | 0.540 | -4 % | 0.559-1.108 | 0.526-0.644 | DRAM | 1.8x / 1.8x |  |
| engram upload (device side of the host copy) | 0.368 | | 0.173 | -53 % | 0.015-0.505 | 0.115-0.230 | none (latency) | - / - |  |
| MoE head: router + shared expert | 0.305 | | 0.311 | +2 % | 0.279-0.390 | 0.267-0.333 | link | 1.9x / 2.0x |  |
| MoE dispatch (CCL) | 0.275 | | 0.281 | +2 % | 0.262-0.283 | 0.267-0.294 | link | 0.9x / 0.9x |  |
| attention: sparse SDPA | 0.252 | | 0.229 | -9 % | 0.236-0.259 | 0.218-0.234 | DRAM | 3.7x / 3.3x |  |
| mHC pre | 0.249 | | 0.248 | -0 % | 0.246-0.249 | 0.247-0.249 | DRAM | 4.0x / 4.0x |  |
| mHC post (attention) | 0.214 | | 0.216 | +1 % | 0.178-0.265 | 0.196-0.243 | DRAM | 4.2x / 4.2x |  |
| attention: RoPE | 0.206 | | 0.202 | -2 % | 0.197-0.233 | 0.188-0.204 | DRAM | 1.6x / 1.5x |  |
| mHC post (FFN) + window carry | 0.101 | | 0.106 | +5 % | 0.092-0.111 | 0.099-0.110 | DRAM | 1.8x / 1.9x |  |
| q_a projection | 0.090 | | 0.090 | +1 % | 0.088-0.090 | 0.088-0.091 | DRAM | 2.1x / 2.1x |  |
| window carry (CCL) | 0.072 | | 0.082 | +14 % | 0.069-0.094 | 0.069-0.093 | link | 7.0x / 9.0x |  |
| MoE tail | 0.079 | | 0.078 | -2 % | 0.077-0.093 | 0.073-0.090 | link | 4.0x / 3.9x |  |
| norms | 0.048 | | 0.047 | -1 % | 0.047-0.048 | 0.047-0.048 | DRAM | 7.1x / 6.9x |  |

#### window + engram (L1): RA.1 7.73 / RA.3 7.74 ms a layer (+0 %)

| module | RA.1 ms | c03u08 ms | RA.3 ms | delta % | RA.1 runs min-max | RA.3 runs min-max | bound RA.1 / RA.3 | ratio RA.1 / RA.3 | beyond spread |
|---|---|---|---|---|---|---|---|---|---|
| history decode / pack (per chunk) | 3.473 | | 3.476 | +0 % | 3.455-3.494 | 3.467-3.501 | DRAM | 23.7x / 23.8x |  |
| engram | 1.000 | | 1.005 | +1 % | 0.971-1.029 | 0.973-1.032 | FPU | 1.9x / 1.9x |  |
| MoE experts + combine | 0.948 | | 0.971 | +2 % | 0.894-1.033 | 0.935-1.061 | DRAM | 1.8x / 1.8x |  |
| attention: wq_b / wo_a / wo_b | 0.548 | | 0.551 | +1 % | 0.537-0.551 | 0.547-0.556 | DRAM | 1.8x / 1.8x |  |
| MoE dispatch (CCL) | 0.349 | | 0.346 | -1 % | 0.328-0.357 | 0.338-0.371 | link | 1.1x / 1.1x |  |
| MoE head: router + shared expert | 0.319 | | 0.300 | -6 % | 0.265-0.360 | 0.266-0.375 | link | 2.0x / 1.9x |  |
| attention: sparse SDPA | 0.225 | | 0.234 | +4 % | 0.212-0.231 | 0.218-0.238 | DRAM | 3.3x / 3.4x |  |
| mHC post (attention) | 0.217 | | 0.219 | +1 % | 0.176-0.237 | 0.181-0.233 | DRAM | 4.2x / 4.3x |  |
| attention: RoPE | 0.193 | | 0.188 | -3 % | 0.187-0.201 | 0.179-0.191 | DRAM | 1.5x / 1.4x |  |
| mHC post (FFN) + window carry | 0.164 | | 0.167 | +2 % | 0.151-0.178 | 0.156-0.176 | DRAM | 3.0x / 3.0x |  |
| q_a projection | 0.090 | | 0.090 | +0 % | 0.087-0.091 | 0.088-0.091 | DRAM | 2.1x / 2.1x |  |
| MoE tail | 0.090 | | 0.084 | -7 % | 0.089-0.094 | 0.069-0.103 | link | 4.6x / 4.3x |  |
| window carry (CCL) | 0.070 | | 0.066 | -7 % | 0.054-0.078 | 0.054-0.078 | link | 9.6x / 8.7x |  |
| norms | 0.018 | | 0.018 | +1 % | 0.018-0.018 | 0.017-0.018 | DRAM | 7.1x / 7.3x |  |
| attention: other | 0.014 | | 0.014 | -1 % | 0.014-0.016 | 0.014-0.014 | none (latency) | - / - |  |

#### compressed-KV source (L2, L8): RA.1 10.44 / RA.3 11.12 ms a layer (+7 %)

| module | RA.1 ms | c03u08 ms | RA.3 ms | delta % | RA.1 runs min-max | RA.3 runs min-max | bound RA.1 / RA.3 | ratio RA.1 / RA.3 | beyond spread |
|---|---|---|---|---|---|---|---|---|---|
| indexer | 5.597 | | 5.480 | -2 % | 5.618-5.785 | 5.393-5.627 | FPU | 3.0x / 2.9x |  |
| indexer top-k | 0.640 | | 1.527 | +139 % | 0.634-0.644 | 0.642-3.935 | DRAM | 8.2x / 20.3x |  |
| MoE experts + combine | 0.897 | | 0.903 | +1 % | 0.889-0.903 | 0.892-0.947 | DRAM | 1.7x / 1.7x |  |
| compressor | 0.598 | | 0.600 | +0 % | 0.593-0.601 | 0.585-0.610 | link | 1.4x / 1.4x |  |
| attention: sparse SDPA | 0.539 | | 0.517 | -4 % | 0.530-0.552 | 0.507-0.523 | DRAM | 3.6x / 3.4x |  |
| attention: wq_b / wo_a / wo_b | 0.505 | | 0.489 | -3 % | 0.504-0.773 | 0.480-0.506 | DRAM | 1.6x / 1.6x |  |
| MoE dispatch (CCL) | 0.320 | | 0.322 | +1 % | 0.299-0.345 | 0.306-0.334 | link | 1.0x / 1.1x |  |
| MoE head: router + shared expert | 0.268 | | 0.271 | +1 % | 0.264-0.287 | 0.269-0.275 | link | 1.7x / 1.7x |  |
| mHC post (attention) | 0.179 | | 0.186 | +4 % | 0.178-0.184 | 0.179-0.192 | DRAM | 3.5x / 3.6x |  |
| attention: RoPE | 0.183 | | 0.170 | -7 % | 0.178-0.598 | 0.169-0.208 | DRAM | 1.4x / 1.3x |  |
| mHC post (FFN) + window carry | 0.167 | | 0.175 | +5 % | 0.154-0.184 | 0.165-0.182 | DRAM | 3.0x / 3.2x |  |
| window carry (CCL) | 0.147 | | 0.106 | -28 % | 0.078-0.240 | 0.089-0.345 | link | 24.2x / 16.4x |  |
| attention index table | 0.144 | | 0.143 | -1 % | 0.143-0.148 | 0.143-0.144 | none (latency) | - / - |  |
| history sends (CCL) | 0.112 | | 0.096 | -14 % | 0.096-0.114 | 0.087-0.100 | none (latency) | - / - |  |
| MoE tail | 0.094 | | 0.088 | -7 % | 0.083-0.105 | 0.081-0.104 | link | 4.8x / 4.5x |  |
| index-key sends (CCL) | 0.041 | | 0.042 | +1 % | 0.041-0.042 | 0.042-0.046 | link | 15.3x / 15.5x |  |

#### source + engram (L14): RA.1 11.04 / RA.3 10.92 ms a layer (-1 %)

| module | RA.1 ms | c03u08 ms | RA.3 ms | delta % | RA.1 runs min-max | RA.3 runs min-max | bound RA.1 / RA.3 | ratio RA.1 / RA.3 | beyond spread |
|---|---|---|---|---|---|---|---|---|---|
| indexer | 5.178 | | 5.214 | +1 % | 5.094-5.218 | 5.077-5.259 | FPU | 2.7x / 2.8x |  |
| engram | 0.992 | | 0.993 | +0 % | 0.987-1.001 | 0.981-1.020 | FPU | 1.8x / 1.8x |  |
| MoE experts + combine | 0.874 | | 0.923 | +6 % | 0.806-0.899 | 0.840-0.972 | DRAM | 1.7x / 1.7x |  |
| indexer top-k | 0.692 | | 0.696 | +1 % | 0.690-0.699 | 0.687-0.698 | DRAM | 8.9x / 9.0x |  |
| compressor | 0.580 | | 0.576 | -1 % | 0.578-0.591 | 0.571-0.582 | link | 1.4x / 1.4x |  |
| attention: wq_b / wo_a / wo_b | 0.487 | | 0.490 | +1 % | 0.478-0.490 | 0.481-0.494 | DRAM | 1.6x / 1.6x |  |
| attention: sparse SDPA | 0.455 | | 0.449 | -1 % | 0.448-0.459 | 0.432-0.457 | DRAM | 3.0x / 3.0x |  |
| MoE dispatch (CCL) | 0.346 | | 0.358 | +4 % | 0.311-0.380 | 0.303-0.386 | link | 1.1x / 1.2x |  |
| MoE head: router + shared expert | 0.277 | | 0.270 | -2 % | 0.271-0.295 | 0.267-0.274 | link | 1.8x / 1.7x |  |
| mHC post (attention) | 0.182 | | 0.197 | +9 % | 0.180-0.282 | 0.177-0.216 | DRAM | 3.5x / 3.9x |  |
| window carry (CCL) | 0.197 | | 0.070 | -65 % | 0.080-0.224 | 0.054-0.230 | link | 33.7x / 9.4x |  |
| mHC post (FFN) + window carry | 0.176 | | 0.168 | -4 % | 0.159-0.200 | 0.166-0.186 | DRAM | 3.2x / 3.0x |  |
| attention: RoPE | 0.170 | | 0.170 | -0 % | 0.167-0.171 | 0.167-0.171 | DRAM | 1.3x / 1.3x |  |
| MoE tail | 0.162 | | 0.078 | -52 % | 0.068-0.184 | 0.070-0.182 | link | 8.3x / 4.0x |  |
| attention index table | 0.143 | | 0.143 | +0 % | 0.142-0.144 | 0.142-0.143 | none (latency) | - / - |  |
| history sends (CCL) | 0.081 | | 0.081 | -0 % | 0.080-0.081 | 0.080-0.082 | none (latency) | - / - |  |
| index-key sends (CCL) | 0.041 | | 0.041 | +1 % | 0.040-0.042 | 0.041-0.042 | link | 15.2x / 15.3x |  |

#### reuse (L3-7, 9-13, 15-19): RA.1 3.28 / RA.3 3.29 ms a layer (+0 %)

| module | RA.1 ms | c03u08 ms | RA.3 ms | delta % | RA.1 runs min-max | RA.3 runs min-max | bound RA.1 / RA.3 | ratio RA.1 / RA.3 | beyond spread |
|---|---|---|---|---|---|---|---|---|---|
| MoE experts + combine | 0.900 | | 0.902 | +0 % | 0.890-0.920 | 0.899-0.915 | DRAM | 1.7x / 1.7x |  |
| attention: sparse SDPA | 0.499 | | 0.491 | -2 % | 0.496-0.553 | 0.482-0.512 | DRAM | 3.3x / 3.3x |  |
| attention: wq_b / wo_a / wo_b | 0.493 | | 0.489 | -1 % | 0.492-0.552 | 0.481-0.494 | DRAM | 1.6x / 1.6x |  |
| MoE dispatch (CCL) | 0.335 | | 0.329 | -2 % | 0.331-0.344 | 0.319-0.338 | link | 1.1x / 1.1x |  |
| MoE head: router + shared expert | 0.272 | | 0.276 | +2 % | 0.269-0.275 | 0.274-0.282 | link | 1.7x / 1.8x |  |
| mHC post (attention) | 0.184 | | 0.187 | +2 % | 0.179-0.194 | 0.185-0.207 | DRAM | 3.6x / 3.7x |  |
| attention: RoPE | 0.172 | | 0.170 | -1 % | 0.171-0.203 | 0.170-0.172 | DRAM | 1.3x / 1.3x |  |
| mHC post (FFN) + window carry | 0.167 | | 0.166 | -1 % | 0.162-0.171 | 0.162-0.169 | DRAM | 3.0x / 3.0x |  |
| q_a projection | 0.089 | | 0.089 | +0 % | 0.088-0.089 | 0.088-0.090 | DRAM | 2.1x / 2.1x |  |
| MoE tail | 0.082 | | 0.085 | +5 % | 0.078-0.094 | 0.084-0.099 | link | 4.2x / 4.3x |  |
| window carry (CCL) | 0.054 | | 0.066 | +22 % | 0.054-0.078 | 0.054-0.078 | link | 6.5x / 8.8x |  |
| norms | 0.018 | | 0.018 | +0 % | 0.018-0.018 | 0.018-0.018 | DRAM | 7.2x / 7.2x |  |
| engram upload (device side of the host copy) | 0.007 | | 0.010 | +42 % | 0.000-0.037 | 0.009-0.012 | none (latency) | - / - |  |

#### L20 KV head only (serving): RA.1 0.56 / RA.3 0.56 ms a layer (+0 %)

| module | RA.1 ms | c03u08 ms | RA.3 ms | delta % | RA.1 runs min-max | RA.3 runs min-max | bound RA.1 / RA.3 | ratio RA.1 / RA.3 | beyond spread |
|---|---|---|---|---|---|---|---|---|---|
| compressor | 0.556 | | 0.556 | +0 % | 0.553-0.564 | 0.555-0.561 | link | 1.6x / 1.6x |  |

## Per unique layer type: Decoder layers (single 8192 request, decoder skip off)

c03u08's per-layer rows were not printed in the surviving reference: that column is empty here (see the piece tables).


### position 131072


#### reuse L3 (same run, reference): RA.1 3.58 / RA.3 3.61 ms a layer (+1 %)

| module | RA.1 ms | c03u08 ms | RA.3 ms | delta % | RA.1 runs min-max | RA.3 runs min-max | bound RA.1 / RA.3 | ratio RA.1 / RA.3 | beyond spread |
|---|---|---|---|---|---|---|---|---|---|
| MoE experts + combine | 0.927 | | 0.922 | -1 % | 0.921-0.928 | 0.920-0.931 | DRAM | 1.8x / 1.7x |  |
| attention: sparse SDPA | 0.566 | | 0.578 | +2 % | 0.564-0.570 | 0.574-0.581 | DRAM | 3.8x / 3.8x |  |
| attention: wq_b / wo_a / wo_b | 0.501 | | 0.502 | +0 % | 0.500-0.507 | 0.496-0.503 | DRAM | 1.6x / 1.6x |  |
| MoE head: router + shared expert | 0.385 | | 0.384 | -0 % | 0.366-0.388 | 0.380-0.390 | link | 2.4x / 2.4x |  |
| MoE dispatch (CCL) | 0.361 | | 0.381 | +5 % | 0.359-0.371 | 0.371-0.385 | link | 1.2x / 1.2x |  |
| mHC post (attention) | 0.229 | | 0.226 | -1 % | 0.209-0.233 | 0.220-0.233 | DRAM | 4.5x / 4.4x |  |
| mHC post (FFN) + window carry | 0.178 | | 0.185 | +4 % | 0.168-0.201 | 0.185-0.190 | DRAM | 3.2x / 3.4x |  |
| attention: RoPE | 0.172 | | 0.173 | +1 % | 0.172-0.172 | 0.172-0.174 | DRAM | 1.3x / 1.3x |  |
| q_a projection | 0.091 | | 0.091 | -0 % | 0.091-0.092 | 0.091-0.091 | DRAM | 2.1x / 2.1x |  |
| attention: other | 0.076 | | 0.076 | +0 % | 0.076-0.090 | 0.076-0.081 | link | 22.6x / 22.7x |  |
| MoE: to_layout | 0.071 | | 0.071 | +0 % | 0.071-0.071 | 0.071-0.071 | none (latency) | - / - |  |
| norms | 0.019 | | 0.019 | +0 % | 0.018-0.019 | 0.018-0.019 | DRAM | 7.6x / 7.7x |  |

#### decoder candidate (L20, full): RA.1 8.12 / RA.3 8.14 ms a layer (+0 %)

| module | RA.1 ms | c03u08 ms | RA.3 ms | delta % | RA.1 runs min-max | RA.3 runs min-max | bound RA.1 / RA.3 | ratio RA.1 / RA.3 | beyond spread |
|---|---|---|---|---|---|---|---|---|---|
| indexer | 2.439 | | 2.438 | -0 % | 2.439-2.441 | 2.437-2.438 | FPU | 3.4x / 3.4x |  |
| MoE experts + combine | 1.273 | | 1.280 | +1 % | 1.262-1.287 | 1.276-1.284 | DRAM | 2.4x / 2.4x |  |
| indexer top-k | 0.858 | | 0.856 | -0 % | 0.858-0.858 | 0.856-0.858 | DRAM | 6.2x / 6.1x |  |
| attention: sparse SDPA | 0.535 | | 0.552 | +3 % | 0.534-0.543 | 0.543-0.553 | DRAM | 3.6x / 3.7x |  |
| attention: wq_b / wo_a / wo_b | 0.501 | | 0.501 | +0 % | 0.500-0.503 | 0.500-0.509 | DRAM | 1.6x / 1.6x |  |
| MoE dispatch (CCL) | 0.459 | | 0.449 | -2 % | 0.457-0.461 | 0.441-0.464 | link | 1.5x / 1.5x |  |
| compressor | 0.393 | | 0.406 | +3 % | 0.393-0.406 | 0.390-0.435 | link | 1.7x / 1.8x |  |
| MoE head: router + shared expert | 0.374 | | 0.387 | +3 % | 0.359-0.403 | 0.362-0.389 | link | 2.4x / 2.5x |  |
| attention: other | 0.321 | | 0.330 | +3 % | 0.312-0.353 | 0.329-0.339 | link | 27.4x / 30.4x |  |
| mHC post (attention) | 0.234 | | 0.228 | -3 % | 0.233-0.253 | 0.227-0.229 | DRAM | 4.6x / 4.4x |  |
| mHC post (FFN) + window carry | 0.227 | | 0.227 | -0 % | 0.224-0.227 | 0.225-0.232 | DRAM | 4.1x / 4.1x |  |
| attention: RoPE | 0.173 | | 0.174 | +1 % | 0.172-0.173 | 0.173-0.174 | DRAM | 1.3x / 1.3x |  |
| engram | 0.151 | | 0.130 | -14 % | 0.147-0.155 | 0.124-0.168 | link | 3.0x / 2.6x |  |
| q_a projection | 0.097 | | 0.097 | -0 % | 0.097-0.097 | 0.097-0.097 | DRAM | 2.1x / 2.1x |  |
| MoE: to_layout | 0.071 | | 0.071 | +0 % | 0.071-0.071 | 0.071-0.071 | none (latency) | - / - |  |
| norms | 0.019 | | 0.018 | -1 % | 0.019-0.019 | 0.018-0.019 | DRAM | 7.7x / 7.6x |  |

#### decoder re-index (L24, 28, 32, 36): RA.1 6.85 / RA.3 6.90 ms a layer (+1 %)

| module | RA.1 ms | c03u08 ms | RA.3 ms | delta % | RA.1 runs min-max | RA.3 runs min-max | bound RA.1 / RA.3 | ratio RA.1 / RA.3 | beyond spread |
|---|---|---|---|---|---|---|---|---|---|
| indexer | 2.038 | | 2.040 | +0 % | 2.038-2.039 | 2.039-2.040 | FPU | 3.5x / 3.5x |  |
| MoE experts + combine | 1.005 | | 1.018 | +1 % | 1.005-1.010 | 1.013-1.019 | DRAM | 1.9x / 1.9x |  |
| indexer top-k | 0.856 | | 0.856 | -0 % | 0.856-0.857 | 0.856-0.857 | DRAM | 6.1x / 6.1x |  |
| attention: sparse SDPA | 0.554 | | 0.551 | -1 % | 0.553-0.555 | 0.551-0.552 | DRAM | 3.7x / 3.7x |  |
| attention: wq_b / wo_a / wo_b | 0.500 | | 0.499 | -0 % | 0.499-0.501 | 0.498-0.500 | DRAM | 1.6x / 1.6x |  |
| MoE dispatch (CCL) | 0.430 | | 0.428 | -0 % | 0.416-0.439 | 0.427-0.434 | link | 1.4x / 1.4x |  |
| MoE head: router + shared expert | 0.382 | | 0.393 | +3 % | 0.380-0.389 | 0.387-0.409 | link | 2.4x / 2.5x |  |
| attention: other | 0.277 | | 0.291 | +5 % | 0.267-0.286 | 0.265-0.307 | link | 41.2x / 46.7x |  |
| mHC post (FFN) + window carry | 0.228 | | 0.235 | +3 % | 0.226-0.233 | 0.229-0.241 | DRAM | 4.1x / 4.3x |  |
| mHC post (attention) | 0.224 | | 0.231 | +3 % | 0.212-0.239 | 0.218-0.244 | DRAM | 4.4x / 4.5x |  |
| attention: RoPE | 0.173 | | 0.173 | +0 % | 0.172-0.174 | 0.173-0.174 | DRAM | 1.3x / 1.3x |  |
| q_a projection | 0.097 | | 0.097 | -0 % | 0.097-0.097 | 0.097-0.097 | DRAM | 2.1x / 2.1x |  |
| MoE: to_layout | 0.071 | | 0.071 | +1 % | 0.071-0.071 | 0.071-0.071 | none (latency) | - / - |  |
| norms | 0.019 | | 0.019 | +0 % | 0.019-0.019 | 0.019-0.019 | DRAM | 7.6x / 7.6x |  |

#### decoder reuse (L21-23, 25-27, ...): RA.1 3.79 / RA.3 3.82 ms a layer (+1 %)

| module | RA.1 ms | c03u08 ms | RA.3 ms | delta % | RA.1 runs min-max | RA.3 runs min-max | bound RA.1 / RA.3 | ratio RA.1 / RA.3 | beyond spread |
|---|---|---|---|---|---|---|---|---|---|
| MoE experts + combine | 1.062 | | 1.065 | +0 % | 1.061-1.066 | 1.060-1.070 | DRAM | 2.0x / 2.0x |  |
| attention: sparse SDPA | 0.549 | | 0.553 | +1 % | 0.549-0.550 | 0.552-0.553 | DRAM | 3.7x / 3.7x |  |
| attention: wq_b / wo_a / wo_b | 0.499 | | 0.499 | -0 % | 0.498-0.500 | 0.498-0.500 | DRAM | 1.6x / 1.6x |  |
| MoE dispatch (CCL) | 0.409 | | 0.422 | +3 % | 0.410-0.418 | 0.418-0.422 | link | 1.3x / 1.4x |  |
| MoE head: router + shared expert | 0.378 | | 0.382 | +1 % | 0.373-0.384 | 0.379-0.383 | link | 2.4x / 2.4x |  |
| mHC post (attention) | 0.242 | | 0.250 | +3 % | 0.238-0.245 | 0.242-0.256 | DRAM | 4.7x / 4.9x |  |
| mHC post (FFN) + window carry | 0.224 | | 0.220 | -2 % | 0.224-0.226 | 0.218-0.225 | DRAM | 4.1x / 4.0x |  |
| attention: RoPE | 0.172 | | 0.173 | +0 % | 0.172-0.172 | 0.173-0.173 | DRAM | 1.3x / 1.3x |  |
| q_a projection | 0.091 | | 0.091 | +0 % | 0.091-0.091 | 0.091-0.091 | DRAM | 2.1x / 2.1x |  |
| attention: other | 0.078 | | 0.079 | +2 % | 0.077-0.079 | 0.079-0.081 | link | 23.1x / 23.7x |  |
| MoE: to_layout | 0.071 | | 0.071 | +0 % | 0.070-0.071 | 0.071-0.071 | none (latency) | - / - |  |
| norms | 0.019 | | 0.019 | +0 % | 0.018-0.019 | 0.019-0.019 | DRAM | 7.6x / 7.6x |  |

### position 1024000


#### reuse L3 (same run, reference): RA.1 4.27 / RA.3 4.25 ms a layer (-0 %)

| module | RA.1 ms | c03u08 ms | RA.3 ms | delta % | RA.1 runs min-max | RA.3 runs min-max | bound RA.1 / RA.3 | ratio RA.1 / RA.3 | beyond spread |
|---|---|---|---|---|---|---|---|---|---|
| attention: sparse SDPA | 0.826 | | 0.900 | +9 % | 0.825-0.827 | 0.899-0.901 | DRAM | 5.5x / 6.0x |  |
| MoE experts + combine | 0.870 | | 0.875 | +1 % | 0.866-0.880 | 0.865-0.880 | DRAM | 1.6x / 1.7x |  |
| attention: wq_b / wo_a / wo_b | 0.662 | | 0.653 | -1 % | 0.656-0.668 | 0.651-2.674 | DRAM | 2.1x / 2.1x |  |
| mHC post (attention) | 0.393 | | 0.378 | -4 % | 0.285-0.394 | 0.194-0.399 | DRAM | 7.7x / 7.4x |  |
| MoE head: router + shared expert | 0.369 | | 0.332 | -10 % | 0.334-0.427 | 0.307-0.341 | link | 2.3x / 2.1x |  |
| MoE dispatch (CCL) | 0.360 | | 0.348 | -3 % | 0.354-0.362 | 0.345-0.355 | link | 1.2x / 1.1x |  |
| attention: RoPE | 0.349 | | 0.328 | -6 % | 0.332-0.349 | 0.315-0.346 | DRAM | 2.7x / 2.5x |  |
| mHC post (FFN) + window carry | 0.151 | | 0.155 | +3 % | 0.151-0.153 | 0.153-0.163 | DRAM | 2.7x / 2.8x |  |
| attention: other | 0.106 | | 0.100 | -6 % | 0.100-0.114 | 0.099-0.105 | link | 34.1x / 31.6x |  |
| q_a projection | 0.092 | | 0.092 | +0 % | 0.091-0.092 | 0.091-0.092 | DRAM | 2.1x / 2.1x |  |
| MoE: to_layout | 0.071 | | 0.071 | -0 % | 0.071-0.071 | 0.071-0.071 | none (latency) | - / - |  |
| norms | 0.019 | | 0.019 | +1 % | 0.019-0.019 | 0.018-0.019 | DRAM | 7.6x / 7.7x |  |

#### decoder candidate (L20, full): RA.1 27.34 / RA.3 27.69 ms a layer (+1 %)

| module | RA.1 ms | c03u08 ms | RA.3 ms | delta % | RA.1 runs min-max | RA.3 runs min-max | bound RA.1 / RA.3 | ratio RA.1 / RA.3 | beyond spread |
|---|---|---|---|---|---|---|---|---|---|
| indexer | 15.872 | | 15.877 | +0 % | 15.870-15.875 | 15.874-15.877 | FPU | 3.8x / 3.8x |  |
| indexer top-k | 6.233 | | 6.233 | +0 % | 6.233-6.233 | 6.233-6.233 | DRAM | 6.0x / 6.0x |  |
| MoE experts + combine | 1.021 | | 1.020 | -0 % | 1.018-1.028 | 0.982-1.048 | DRAM | 1.9x / 1.9x |  |
| attention: other | 0.669 | | 0.792 | +18 % | 0.603-0.904 | 0.662-0.854 | link | 159.3x / 206.4x |  |
| engram | 0.475 | | 0.663 | +40 % | 0.399-0.670 | 0.446-0.700 | link | 9.4x / 13.1x |  |
| attention: sparse SDPA | 0.545 | | 0.540 | -1 % | 0.541-0.550 | 0.535-0.548 | DRAM | 3.6x / 3.6x |  |
| attention: wq_b / wo_a / wo_b | 0.502 | | 0.500 | -0 % | 0.497-0.503 | 0.499-0.501 | DRAM | 1.6x / 1.6x |  |
| MoE dispatch (CCL) | 0.459 | | 0.470 | +2 % | 0.454-0.477 | 0.463-0.487 | link | 1.5x / 1.5x |  |
| MoE head: router + shared expert | 0.385 | | 0.416 | +8 % | 0.383-0.397 | 0.395-0.417 | link | 2.5x / 2.6x |  |
| compressor | 0.394 | | 0.404 | +2 % | 0.388-0.404 | 0.400-0.416 | link | 1.8x / 1.8x |  |
| mHC post (attention) | 0.240 | | 0.223 | -7 % | 0.218-0.240 | 0.217-0.241 | DRAM | 4.7x / 4.4x |  |
| mHC post (FFN) + window carry | 0.174 | | 0.177 | +2 % | 0.163-0.188 | 0.166-0.190 | DRAM | 3.2x / 3.2x |  |
| attention: RoPE | 0.173 | | 0.173 | +0 % | 0.172-0.173 | 0.173-0.173 | DRAM | 1.3x / 1.3x |  |
| q_a projection | 0.097 | | 0.097 | -0 % | 0.097-0.097 | 0.097-0.097 | DRAM | 2.1x / 2.1x |  |
| MoE: to_layout | 0.071 | | 0.071 | +0 % | 0.071-0.072 | 0.071-0.071 | none (latency) | - / - |  |
| norms | 0.018 | | 0.018 | +0 % | 0.018-0.019 | 0.018-0.019 | DRAM | 7.6x / 7.6x |  |
| history sends (CCL) | 0.011 | | 0.011 | +0 % | 0.011-0.012 | 0.011-0.011 | none (latency) | - / - |  |

#### decoder re-index (L24, 28, 32, 36): RA.1 23.39 / RA.3 23.48 ms a layer (+0 %)

| module | RA.1 ms | c03u08 ms | RA.3 ms | delta % | RA.1 runs min-max | RA.3 runs min-max | bound RA.1 / RA.3 | ratio RA.1 / RA.3 | beyond spread |
|---|---|---|---|---|---|---|---|---|---|
| indexer | 12.130 | | 12.089 | -0 % | 12.128-12.131 | 12.084-12.099 | FPU | 3.1x / 3.1x |  |
| indexer top-k | 6.256 | | 6.256 | +0 % | 6.256-6.256 | 6.256-6.256 | DRAM | 6.1x / 6.1x |  |
| MoE experts + combine | 1.061 | | 1.045 | -2 % | 1.051-1.065 | 1.041-1.064 | DRAM | 2.0x / 2.0x |  |
| MoE head: router + shared expert | 0.705 | | 0.704 | -0 % | 0.572-0.812 | 0.631-0.764 | link | 4.5x / 4.5x |  |
| mHC post (attention) | 0.583 | | 0.653 | +12 % | 0.532-0.848 | 0.593-0.711 | DRAM | 11.4x / 12.8x |  |
| attention: other | 0.560 | | 0.628 | +12 % | 0.517-0.736 | 0.573-0.674 | link | 149.0x / 175.2x |  |
| attention: sparse SDPA | 0.556 | | 0.554 | -0 % | 0.554-0.556 | 0.551-0.554 | DRAM | 3.7x / 3.7x |  |
| attention: wq_b / wo_a / wo_b | 0.499 | | 0.499 | -0 % | 0.499-0.500 | 0.498-0.499 | DRAM | 1.6x / 1.6x |  |
| MoE dispatch (CCL) | 0.461 | | 0.466 | +1 % | 0.460-0.462 | 0.459-0.470 | link | 1.5x / 1.5x |  |
| mHC post (FFN) + window carry | 0.222 | | 0.226 | +2 % | 0.209-0.227 | 0.215-0.227 | DRAM | 4.0x / 4.1x |  |
| attention: RoPE | 0.173 | | 0.173 | +0 % | 0.172-0.173 | 0.173-0.173 | DRAM | 1.3x / 1.3x |  |
| q_a projection | 0.097 | | 0.097 | -0 % | 0.097-0.098 | 0.097-0.097 | DRAM | 2.1x / 2.1x |  |
| MoE: to_layout | 0.071 | | 0.071 | -0 % | 0.071-0.071 | 0.071-0.071 | none (latency) | - / - |  |
| norms | 0.019 | | 0.019 | -0 % | 0.019-0.019 | 0.019-0.019 | DRAM | 7.6x / 7.6x |  |

#### decoder reuse (L21-23, 25-27, ...): RA.1 3.86 / RA.3 3.84 ms a layer (-0 %)

| module | RA.1 ms | c03u08 ms | RA.3 ms | delta % | RA.1 runs min-max | RA.3 runs min-max | bound RA.1 / RA.3 | ratio RA.1 / RA.3 | beyond spread |
|---|---|---|---|---|---|---|---|---|---|
| MoE experts + combine | 1.037 | | 1.029 | -1 % | 1.034-1.037 | 1.029-1.035 | DRAM | 2.0x / 1.9x |  |
| attention: sparse SDPA | 0.550 | | 0.555 | +1 % | 0.548-0.552 | 0.555-0.556 | DRAM | 3.7x / 3.7x |  |
| attention: wq_b / wo_a / wo_b | 0.498 | | 0.499 | +0 % | 0.498-0.499 | 0.499-0.499 | DRAM | 1.6x / 1.6x |  |
| MoE dispatch (CCL) | 0.434 | | 0.430 | -1 % | 0.430-0.437 | 0.430-0.435 | link | 1.4x / 1.4x |  |
| MoE head: router + shared expert | 0.407 | | 0.400 | -2 % | 0.406-0.407 | 0.397-0.405 | link | 2.6x / 2.5x |  |
| mHC post (FFN) + window carry | 0.254 | | 0.251 | -1 % | 0.251-0.263 | 0.251-0.256 | DRAM | 4.6x / 4.6x |  |
| mHC post (attention) | 0.245 | | 0.244 | -0 % | 0.244-0.247 | 0.245-0.251 | DRAM | 4.8x / 4.8x |  |
| attention: RoPE | 0.172 | | 0.172 | +0 % | 0.172-0.172 | 0.172-0.173 | DRAM | 1.3x / 1.3x |  |
| q_a projection | 0.091 | | 0.091 | +0 % | 0.091-0.091 | 0.091-0.091 | DRAM | 2.1x / 2.1x |  |
| attention: other | 0.083 | | 0.081 | -3 % | 0.082-0.083 | 0.079-0.084 | link | 25.4x / 24.5x |  |
| MoE: to_layout | 0.071 | | 0.071 | -0 % | 0.071-0.071 | 0.071-0.071 | none (latency) | - / - |  |
| norms | 0.019 | | 0.018 | -0 % | 0.019-0.019 | 0.018-0.019 | DRAM | 7.6x / 7.6x |  |

## Rows beyond run-to-run spread (|delta| > 10 %, a side >= 0.05 ms a layer, RA.3's runs and RA.1's runs do not overlap)

| cell | layer type | module | RA.1 ms | RA.3 ms | delta |
|---|---|---|---|---|---|
| 4x2k|steady|131072 | window (L0) | engram upload (device side of the host copy) | 0.008 | 0.146 | +1828 % |
| 4x2k|steady|1024000 | window (L0) | history sends (CCL) | 0.002 | 0.674 | +36269 % |

## Per piece utilization: Serving path (layers 0-20), 131072 (RA.3 79.7 ms a chunk)

% = the time that limit alone needs at its peak / the measured time (RA.3's measurement; c03u08's in brackets where it survives).

| piece | RA.1 ms | c03u08 ms | RA.3 ms | delta % RA.3 vs RA.1 | share (RA.3) | matmul FPU % | DRAM % | links % | closest limit RA.1 -> RA.3 |
|---|---|---|---|---|---|---|---|---|---|
| MoE experts + combine | 19.13 | 19.87 | 19.16 | +0 % | 24.1 % | 19 (18) | 55 (53) | 32 (31) | DRAM 55 % -> DRAM 55 % |
| attention: wq_b / wo_a / wo_b | 9.99 | 10.14 | 10.18 | +2 % | 12.8 % | 50 (50) | 61 (61) | 0 (0) | DRAM 62 % -> DRAM 61 % |
| attention: sparse SDPA | 10.16 | 10.70 | 10.16 | +0 % | 12.8 % | 13 (12) | 28 (27) | 0 (0) | DRAM 28 % -> DRAM 28 % |
| MoE dispatch (CCL) | 7.36 | 7.64 | 7.48 | +2 % | 9.4 % | 0 (0) | 0 (0) | 82 (80) | link 83 % -> link 82 % |
| MoE head: router + shared expert | 5.60 | 5.63 | 5.54 | -1 % | 7.0 % | 12 (12) | 11 (11) | 57 (56) | link 56 % -> link 57 % |
| mHC post (attention) | 3.89 | 4.83 | 3.79 | -3 % | 4.8 % | 0 (0) | 27 (21) | 0 (0) | DRAM 26 % -> DRAM 27 % |
| attention: RoPE | 3.50 | 3.87 | 3.46 | -1 % | 4.3 % | 0 (0) | 76 (68) | 0 (0) | DRAM 75 % -> DRAM 76 % |
| mHC post (FFN) + window carry | 3.35 | 3.55 | 3.39 | +1 % | 4.3 % | 0 (0) | 30 (29) | 2 (2) | DRAM 31 % -> DRAM 30 % |
| indexer | 3.13 | 3.54 | 3.15 | +1 % | 4.0 % | 26 (23) | 7 (7) | 0 (0) | FPU 27 % -> FPU 26 % |
| engram | 2.44 | 2.45 | 2.41 | -1 % | 3.0 % | 22 (22) | 20 (20) | 13 (12) | FPU 22 % -> FPU 22 % |
| compressor | 2.35 | 2.44 | 2.36 | +0 % | 3.0 % | 4 (4) | 13 (13) | 41 (39) | link 41 % -> link 41 % |
| MoE tail | 1.73 | 1.67 | 1.65 | -5 % | 2.1 % | 0 (0) | 19 (18) | 24 (24) | link 23 % -> link 24 % |
| q_a projection | 1.52 | 1.55 | 1.52 | +0 % | 1.9 % | 42 (43) | 47 (48) | 0 (0) | DRAM 47 % -> DRAM 47 % |
| indexer top-k | 1.32 | 1.34 | 1.32 | +0 % | 1.7 % | 0 (0) | 7 (7) | 0 (0) | DRAM 7 % -> DRAM 7 % |
| window carry (CCL) | 1.15 | 1.11 | 1.16 | +1 % | 1.5 % | 0 (0) | 0 (0) | 14 (15) | link 14 % -> link 14 % |
| history sends (CCL) | 0.77 | 0.78 | 0.78 | +0 % | 1.0 % | 0 (0) | 0 (0) | 5 (5) | link 5 % -> link 5 % |
| index-key sends (CCL) | 0.55 | 0.54 | 0.52 | -5 % | 0.7 % | 0 (0) | 0 (0) | 3 (3) | link 2 % -> link 3 % |
| engram upload (device side of the host copy) | 0.09 | 0.07 | 0.46 | +438 % | 0.6 % | 0 (0) | 0 (0) | 0 (0) | latency -> latency |
| attention index table | 0.43 | 0.44 | 0.43 | +0 % | 0.5 % | 0 (0) | 0 (0) | 0 (0) | latency -> latency |
| norms | 0.33 | 0.35 | 0.33 | +0 % | 0.4 % | 0 (0) | 14 (13) | 0 (0) | DRAM 14 % -> DRAM 14 % |
| mHC pre | 0.25 | 0.25 | 0.25 | -0 % | 0.3 % | 0 (0) | 25 (25) | 0 (0) | DRAM 25 % -> DRAM 25 % |
| history decode / pack (per chunk) | 0.15 | 0.16 | 0.15 | +1 % | 0.2 % | 0 (0) | 7 (7) | 0 (0) | DRAM 7 % -> DRAM 7 % |

## Per piece utilization: Serving path (layers 0-20), 1024000 (RA.3 96.1 ms a chunk)

% = the time that limit alone needs at its peak / the measured time (RA.3's measurement; c03u08's in brackets where it survives).

| piece | RA.1 ms | c03u08 ms | RA.3 ms | delta % RA.3 vs RA.1 | share (RA.3) | matmul FPU % | DRAM % | links % | closest limit RA.1 -> RA.3 |
|---|---|---|---|---|---|---|---|---|---|
| MoE experts + combine | 17.92 | 18.83 | 18.04 | +1 % | 18.8 % | 20 (19) | 59 (56) | 34 (32) | DRAM 59 % -> DRAM 59 % |
| indexer | 16.37 | 18.02 | 16.17 | -1 % | 16.8 % | 34 (30) | 4 (4) | 0 (0) | FPU 33 % -> FPU 34 % |
| attention: wq_b / wo_a / wo_b | 10.00 | 10.31 | 9.89 | -1 % | 10.3 % | 51 (49) | 62 (60) | 0 (0) | DRAM 62 % -> DRAM 62 % |
| attention: sparse SDPA | 9.50 | 10.23 | 9.31 | -2 % | 9.7 % | 14 (13) | 31 (28) | 0 (0) | DRAM 30 % -> DRAM 31 % |
| MoE dispatch (CCL) | 6.63 | 6.76 | 6.56 | -1 % | 6.8 % | 0 (0) | 0 (0) | 93 (90) | link 92 % -> link 93 % |
| MoE head: router + shared expert | 5.51 | 5.71 | 5.57 | +1 % | 5.8 % | 12 (12) | 11 (11) | 56 (55) | link 57 % -> link 56 % |
| history decode / pack (per chunk) | 4.80 | 5.06 | 4.78 | -0 % | 5.0 % | 0 (0) | 6 (5) | 0 (0) | DRAM 6 % -> DRAM 6 % |
| mHC post (attention) | 3.74 | 4.37 | 3.82 | +2 % | 4.0 % | 0 (0) | 27 (23) | 0 (0) | DRAM 27 % -> DRAM 27 % |
| indexer top-k | 1.97 |  | 3.75 | +90 % | 3.9 % | 0 | 6 | 0 | DRAM 12 % -> DRAM 6 % |
| attention: RoPE | 3.51 |  | 3.45 | -2 % | 3.6 % | 0 | 76 | 0 | DRAM 75 % -> DRAM 76 % |
| mHC post (FFN) + window carry | 3.29 |  | 3.28 | -0 % | 3.4 % | 0 | 31 | 2 | DRAM 31 % -> DRAM 31 % |
| compressor | 2.33 |  | 2.33 | -0 % | 2.4 % | 4 | 27 | 42 | link 42 % -> link 42 % |
| engram | 1.99 |  | 2.00 | +0 % | 2.1 % | 27 | 24 | 15 | FPU 27 % -> FPU 27 % |
| MoE tail | 1.74 |  | 1.70 | -3 % | 1.8 % | 0 | 18 | 23 | link 23 % -> link 23 % |
| q_a projection | 1.52 |  | 1.52 | +0 % | 1.6 % | 42 | 47 | 0 | DRAM 47 % -> DRAM 47 % |
| window carry (CCL) | 1.45 |  | 1.42 | -2 % | 1.5 % | 0 | 0 | 10 | link 10 % -> link 10 % |
| history sends (CCL) | 0.41 |  | 1.05 | +155 % | 1.1 % | 0 | 0 | 0 | latency -> latency |
| attention index table | 0.43 |  | 0.43 | -0 % | 0.4 % | 0 | 0 | 0 | latency -> latency |
| norms | 0.33 |  | 0.33 | +0 % | 0.3 % | 0 | 14 | 0 | DRAM 14 % -> DRAM 14 % |
| engram upload (device side of the host copy) | 0.48 |  | 0.33 | -31 % | 0.3 % | 0 | 0 | 0 | latency -> latency |
| mHC pre | 0.25 |  | 0.25 | -0 % | 0.3 % | 0 | 25 | 0 | DRAM 25 % -> DRAM 25 % |
| index-key sends (CCL) | 0.12 |  | 0.13 | +1 % | 0.1 % | 0 | 0 | 6 | link 7 % -> link 6 % |

## Per piece utilization: Decoder path (layers 20-39), 131072 (RA.3 93.1 ms a chunk)

% = the time that limit alone needs at its peak / the measured time (RA.3's measurement; c03u08's in brackets where it survives).

| piece | RA.1 ms | c03u08 ms | RA.3 ms | delta % RA.3 vs RA.1 | share (RA.3) | matmul FPU % | DRAM % | links % | closest limit RA.1 -> RA.3 |
|---|---|---|---|---|---|---|---|---|---|
| MoE experts + combine | 21.23 |  | 21.32 | +0 % | 22.9 % | 17 | 50 | 29 | DRAM 50 % -> DRAM 50 % |
| attention: sparse SDPA | 10.99 |  | 11.05 | +1 % | 11.9 % | 13 | 27 | 0 | DRAM 27 % -> DRAM 27 % |
| indexer | 10.59 |  | 10.60 | +0 % | 11.4 % | 23 | 7 | 0 | FPU 23 % -> FPU 23 % |
| attention: wq_b / wo_a / wo_b | 9.99 |  | 9.98 | -0 % | 10.7 % | 51 | 62 | 0 | DRAM 62 % -> DRAM 62 % |
| MoE dispatch (CCL) | 8.31 |  | 8.49 | +2 % | 9.1 % | 0 | 0 | 72 | link 73 % -> link 72 % |
| MoE head: router + shared expert | 7.57 |  | 7.68 | +2 % | 8.3 % | 8 | 8 | 41 | link 42 % -> link 41 % |
| mHC post (attention) | 4.75 |  | 4.90 | +3 % | 5.3 % | 0 | 21 | 0 | DRAM 22 % -> DRAM 21 % |
| mHC post (FFN) + window carry | 4.50 |  | 4.47 | -1 % | 4.8 % | 0 | 23 | 2 | DRAM 23 % -> DRAM 23 % |
| indexer top-k | 4.28 |  | 4.28 | -0 % | 4.6 % | 0 | 16 | 0 | DRAM 16 % -> DRAM 16 % |
| attention: RoPE | 3.44 |  | 3.46 | +0 % | 3.7 % | 0 | 76 | 0 | DRAM 76 % -> DRAM 76 % |
| attention: other | 2.59 |  | 2.68 | +3 % | 2.9 % | 0 | 0 | 3 | link 4 % -> link 3 % |
| q_a projection | 1.85 |  | 1.86 | +0 % | 2.0 % | 42 | 47 | 0 | DRAM 47 % -> DRAM 47 % |
| MoE: to_layout | 1.42 |  | 1.42 | +0 % | 1.5 % | 0 | 0 | 0 | latency -> latency |
| compressor | 0.39 |  | 0.41 | +3 % | 0.4 % | 0 | 2 | 52 | link 55 % -> link 52 % |
| norms | 0.37 |  | 0.37 | +0 % | 0.4 % | 0 | 13 | 0 | DRAM 13 % -> DRAM 13 % |
| engram | 0.15 |  | 0.13 | -14 % | 0.1 % | 0 | 0 | 39 | link 34 % -> link 39 % |

## Per piece utilization: Decoder path (layers 20-39), 1024000 (RA.3 179.2 ms a chunk)

% = the time that limit alone needs at its peak / the measured time (RA.3's measurement; c03u08's in brackets where it survives).

| piece | RA.1 ms | c03u08 ms | RA.3 ms | delta % RA.3 vs RA.1 | share (RA.3) | matmul FPU % | DRAM % | links % | closest limit RA.1 -> RA.3 |
|---|---|---|---|---|---|---|---|---|---|
| indexer | 64.39 | 65.60 | 64.23 | -0 % | 35.8 % | 30 (30) | 3 | 0 | FPU 30 % -> FPU 30 % |
| indexer top-k | 31.26 | 31.30 | 31.26 | +0 % | 17.4 % | 0 | 17 (17) | 0 | DRAM 17 % -> DRAM 17 % |
| MoE experts + combine | 20.82 |  | 20.64 | -1 % | 11.5 % | 17 | 51 | 30 | DRAM 51 % -> DRAM 51 % |
| attention: sparse SDPA | 11.02 |  | 11.08 | +1 % | 6.2 % | 13 | 27 | 0 | DRAM 27 % -> DRAM 27 % |
| attention: wq_b / wo_a / wo_b | 9.97 |  | 9.97 | +0 % | 5.6 % | 51 | 62 | 0 | DRAM 62 % -> DRAM 62 % |
| MoE head: router + shared expert | 9.31 |  | 9.23 | -1 % | 5.2 % | 7 | 7 | 34 | link 34 % -> link 34 % |
| MoE dispatch (CCL) | 8.81 |  | 8.79 | -0 % | 4.9 % | 0 | 0 | 69 | link 69 % -> link 69 % |
| mHC post (attention) | 6.24 |  | 6.50 | +4 % | 3.6 % | 0 | 16 | 0 | DRAM 16 % -> DRAM 16 % |
| mHC post (FFN) + window carry | 4.88 |  | 4.85 | -1 % | 2.7 % | 0 | 21 | 2 | DRAM 21 % -> DRAM 21 % |
| attention: other | 4.16 |  | 4.52 | +9 % | 2.5 % | 0 | 0 | 2 | link 2 % -> link 2 % |
| attention: RoPE | 3.44 |  | 3.45 | +0 % | 1.9 % | 0 | 76 | 0 | DRAM 76 % -> DRAM 76 % |
| q_a projection | 1.85 |  | 1.85 | -0 % | 1.0 % | 42 | 47 | 0 | DRAM 47 % -> DRAM 47 % |
| MoE: to_layout | 1.42 |  | 1.42 | -0 % | 0.8 % | 0 | 0 | 0 | latency -> latency |
| engram | 0.48 |  | 0.66 | +40 % | 0.4 % | 0 | 0 | 8 | link 11 % -> link 8 % |
| compressor | 0.39 |  | 0.40 | +2 % | 0.2 % | 0 | 2 | 52 | link 55 % -> link 52 % |
| norms | 0.37 |  | 0.37 | -0 % | 0.2 % | 0 | 13 | 0 | DRAM 13 % -> DRAM 13 % |

## Top-5 gaps over the roofline floor (ms a chunk, measured - floor of the modelled ops, per module)


### 4x2k|steady|131072: top 5 same

| rank | RA.1 | gap ms | c03u08 gap ms | RA.3 | gap ms | bound RA.1 / RA.3 |
|---|---|---|---|---|---|---|
| 1 | MoE experts + combine | 8.6 | 9.3 | MoE experts + combine | 8.6 | DRAM / DRAM |
| 2 | attention: sparse SDPA | 7.3 | 7.9 | attention: sparse SDPA | 7.3 | DRAM / DRAM |
| 3 | attention: wq_b / wo_a / wo_b | 3.8 | 4.0 | attention: wq_b / wo_a / wo_b | 4.0 | DRAM / DRAM |
| 4 | mHC post (attention) | 2.9 | 3.8 | mHC post (attention) | 2.8 | DRAM / DRAM |
| 5 | MoE head: router + shared expert | 2.5 | 2.5 | MoE head: router + shared expert | 2.4 | link / link |

### 4x2k|steady|1024000: top 5 same

| rank | RA.1 | gap ms | c03u08 gap ms | RA.3 | gap ms | bound RA.1 / RA.3 |
|---|---|---|---|---|---|---|
| 1 | indexer | 10.8 | 12.4 | indexer | 10.6 | FPU / FPU |
| 2 | MoE experts + combine | 7.4 | 8.3 | MoE experts + combine | 7.5 | DRAM / DRAM |
| 3 | attention: sparse SDPA | 6.7 | 7.4 | attention: sparse SDPA | 6.5 | DRAM / DRAM |
| 4 | history decode / pack (per chunk) | 4.5 | 4.8 | history decode / pack (per chunk) | 4.5 | DRAM / DRAM |
| 5 | attention: wq_b / wo_a / wo_b | 3.8 | 4.1 | attention: wq_b / wo_a / wo_b | 3.7 | DRAM / DRAM |

### single|dec|131072: top 5 CHANGED

| rank | RA.1 | gap ms | c03u08 gap ms | RA.3 | gap ms | bound RA.1 / RA.3 |
|---|---|---|---|---|---|---|
| 1 | MoE experts + combine | 10.7 |  | MoE experts + combine | 10.8 | DRAM / DRAM |
| 2 | attention: sparse SDPA | 8.0 |  | attention: sparse SDPA | 8.0 | DRAM / DRAM |
| 3 | indexer | 7.6 |  | indexer | 7.6 | FPU / FPU |
| 4 | MoE head: router + shared expert | 4.4 |  | MoE head: router + shared expert | 4.5 | link / link |
| 5 | attention: wq_b / wo_a / wo_b | 3.8 |  | mHC post (attention) | 3.9 | DRAM / DRAM |

### single|dec|1024000: top 5 same

| rank | RA.1 | gap ms | c03u08 gap ms | RA.3 | gap ms | bound RA.1 / RA.3 |
|---|---|---|---|---|---|---|
| 1 | indexer | 46.3 |  | indexer | 46.1 | FPU / FPU |
| 2 | indexer top-k | 26.1 |  | indexer top-k | 26.1 | DRAM / DRAM |
| 3 | MoE experts + combine | 10.3 |  | MoE experts + combine | 10.1 | DRAM / DRAM |
| 4 | attention: sparse SDPA | 8.0 |  | attention: sparse SDPA | 8.1 | DRAM / DRAM |
| 5 | MoE head: router + shared expert | 6.2 |  | MoE head: router + shared expert | 6.1 | link / link |
