# MB.1: MoE load balance on real traffic (experts, chips, packings, histories) and the ranked options

This task only measured. It changed no model code, setting, default or fork. Probe test:
`models/demos/deepseek_v41_flash_d_p/tests/perf/test_moe_balance_probe.py`. Summary (every table below):
`results/MB.1_probe.json`. The raw record is 1.17 MB gzipped, over the 500 KB commit limit, so it stays in /scratch:
`/scratch/dnijemcevic/mb1/mb1_raw.json.gz`. `analyse(raw)` in the test rebuilds every number without a device (~45 s).
NON-MODEL CHANGES: none.

## Method

- **Load.** One load on the resident runner: layers 0-20 (20 MoE layers), `DECODER_SKIP=decode` and the gate's packed
  environment. Device time for the whole probe: 96 s. The probe ran twice on the same code: the routing was bit-identical; the device times differed by up to 5 %. The tables are from the recorded (second) run.
- **Traffic.** The agentic_cc text, cut into 8 regions of 16,384 tokens each (region r starts at token r x 131072).
  Each region is one request in its own slot. The three packings read exactly the same tokens:
  - 1x8k: one region a chunk.
  - 4x2k: 4 regions a chunk.
  - 8x1k: all 8 regions in every chunk.

  Every request advances chunk by chunk as it does in serving. There are 16 chunks per cell and 6 cells: the three
  packings at histories 131072 and 1024000. That gives 320 layer-chunks per cell and 1,920 in total. Position = history
  + offset in the region. As in the ladder, the KV below the history is the fresh slot's.
- **Routing.** For every MoE layer of every chunk, the head's counts are read back in the test only (diagnostic): the
  rows of each of the 384 experts and each chip's 12 expert ids. On every layer-chunk the rows sum to 8192 x 6
  (asserted).
- **Device time: one profiled MoE layer a chunk** (rotating, so all 20 layers are covered; 96 layer samples). This is
  MI.1's split under the real-time profiler (per program, per chip, device clock):
  - `flat`: the flat routed expert alone, on the layer's real rows. This is each chip's own expert work, with no
    cross-chip barrier.
  - `rec`: the fused `routed_experts_combine` re-called on the same inputs (bit-identical outputs).
- **In-chunk.** 2 chunks per cell were run again with no reads, under the real-time profiler. Only the MoE programs
  were kept (head, dispatch, rec, tail per chip and layer). This is not the device profiler's per-op mode.
- **Cost model.** The device per-chip records give a fit for one chip's flat time. Refitted here on 3,072 chip-layers:
  `us = 64.8 + 30.7 x active experts + 4.22 x row tiles` (R² 0.902; MI.1's fit was 77 + 29.8 a + 4.16 t). The fused call
  = slowest chip + the combine's exposed tail: median 86.5 us, measured `rec - flat` (MI.1: 80).
  - Checks: the model's 4x2k 131072 call is 19.44 ms a chunk. The in-chunk slowest chip measured 19.02 ms (MI.1 / WD.6:
    19.66 - 20.13 ms).
  - The model predicts the slowest chip's own time to a median of -33 us (p10 -101, p90 +33) of the measured `flat` max.
  - Every option below is this model applied to measured routings.
- **Train / test.** Placement and replica tables are learned on the first half of each region's tokens. The 131072
  cells are pooled for this. The tables are scored on the second half: held-out tokens from the same sessions.
  "Cross-session" learns on regions 0-3 only and scores on chunks that hold only regions 4-7: other sessions.

## 1. How uneven: tokens per expert, per chip, per column

Medians over all 320 layer-chunks of a cell (p10-p90 in brackets).

| cell | chip rows max/mean | chip tiles max/mean | busiest chip tiles (mean 54) | column (96 experts) rows max/mean | hottest expert / mean expert | experts idle | active experts a chip (min) |
|---|---|---|---|---|---|---|---|
| 1x8k 131072 | 2.26 (1.85-2.82) | 2.12 (1.76-2.63) | 115 | 1.16 (p90 1.29) | 13.5x (1733 rows) | 11 | 11.6 (10) |
| 4x2k 131072 | 2.11 (1.82-2.60) | 1.99 (1.72-2.43) | 108 | 1.15 (p90 1.25) | 11.1x (1425) | 8 | 11.7 (10) |
| 8x1k 131072 | 2.05 (1.80-2.48) | 1.94 (1.71-2.31) | 105 | 1.14 (p90 1.24) | 10.3x (1313) | 8 | 11.7 (10) |
| 1x8k 1024000 | 2.25 (1.85-2.93) | 2.12 (1.76-2.71) | 114 | 1.17 (p90 1.30) | 13.8x (1771) | 12 | 11.5 (10) |
| 4x2k 1024000 | 2.14 (1.77-2.72) | 2.01 (1.68-2.53) | 109 | 1.16 (p90 1.27) | 11.4x (1453) | 9 | 11.7 (10) |
| 8x1k 1024000 | 2.07 (1.78-2.57) | 1.95 (1.68-2.40) | 105 | 1.15 (p90 1.24) | 10.5x (1345) | 8 | 11.7 (10) |

- **The imbalance is per chip, not per column.** A mesh column's 96 experts carry within 1.15x of the mean. The busiest
  chip carries about 2x the mean chip.
- **The hottest expert decides.** One expert takes 1,100-2,700 rows (35-86 tiles) of a 49,152-row layer. That is up to
  1.6x a mean chip's entire load (54 tiles), on one chip.
  - Top-1 expert share: 2.7-3.6 % of the rows. Top-8: 15-18 %. Top-32: 37-43 % (a uniform split would give 0.26 % /
    2.1 % / 8.3 %).
- **Every chip still streams almost all its weights.** 11.5-11.7 of the 12 experts a chip are active on average, and
  never fewer than 10. Balance cannot remove the 12-expert weight stream (MI.1: 545 us a layer). It can only remove the
  busiest chip's extra tiles.
- **Spread over chunks.** Within a layer, the standard deviation of chip tiles max/mean over chunks is 0.16-0.28. Per
  layer the ratio sits at 1.76-2.48 (4x2k 131072). The worst layers are L18 (2.48, p90 2.67) and L7 (2.34, hottest
  expert 2741 rows).
- **The hot set moves.** Hot-8 overlap between consecutive chunks of the same requests is 0.62-0.75 when packed and
  0.38-0.50 for 1x8k. Between different sessions it is 0.375 (p10 0.125, p90 0.625). This agrees with DS41-302.

Per layer (4x2k 131072, medians over 16 chunks):

| MoE layer | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 19 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| chip tiles max/mean | 1.96 | 2.02 | 1.92 | 1.82 | 1.90 | 2.17 | 1.96 | 2.34 | 1.94 | 2.08 | 2.03 | 2.16 | 1.88 | 1.94 | 1.85 | 1.76 | 2.10 | 2.13 | 2.48 | 1.80 |
| p90 over chunks | 2.08 | 2.42 | 2.08 | 2.05 | 2.13 | 2.38 | 2.46 | 2.62 | 2.20 | 2.29 | 2.20 | 2.54 | 2.27 | 2.11 | 2.15 | 1.98 | 2.47 | 2.41 | 2.67 | 2.07 |
| hottest expert rows | 1148 | 1337 | 1164 | 1248 | 1391 | 1257 | 1305 | 2741 | 1721 | 1617 | 1418 | 2363 | 1319 | 1071 | 1887 | 1222 | 1726 | 1838 | 2387 | 1118 |
| ideal-balance saving (us) | 219 | 233 | 212 | 186 | 198 | 267 | 225 | 308 | 214 | 250 | 241 | 270 | 208 | 216 | 202 | 175 | 257 | 246 | 345 | 180 |

## 2. What the imbalance costs (device time)

- **Measured, one profiled layer a chunk** (`flat`, each chip's own work; 16 layers per cell):

| cell | slowest chip - median chip (us a layer) | slowest / median | slowest chip (us) | median chip (us) | fused call `rec` (us) |
|---|---|---|---|---|---|
| 1x8k 131072 | 264 (183-459) | 1.41 | 907 | 642 | 966 |
| 4x2k 131072 | 277 (160-382) | 1.44 | 913 | 636 | 1007 |
| 8x1k 131072 | 266 (201-309) | 1.42 | 893 | 636 | 972 |
| 1x8k 1024000 | 306 (209-449) | 1.48 | 925 | 633 | 1011 |
| 4x2k 1024000 | 297 (208-445) | 1.48 | 919 | 633 | 1013 |
| 8x1k 1024000 | 269 (217-384) | 1.43 | 901 | 631 | 995 |

  The slowest chip's excess over the median chip is 264-306 us a layer, which is **5.3-6.1 ms a chunk** over 20 MoE
  layers. MI.1's single chunk gave 295 us / 5.9 ms.

- **In the chunk** (2 chunks a cell, no reads; ms a chunk, summed over the 20 MoE layers; per-chip program start to end):

| cell | rec: slowest / mean / fastest chip | dispatch: slowest / mean / fastest chip | head: slowest / mean | tail: slowest / mean |
|---|---|---|---|---|
| 1x8k 131072 | 19.72 / 18.91 / 17.50 | 8.16 / 7.37 / 5.66 | 7.40 / 5.58 | 3.01 / 1.76 |
| 4x2k 131072 | 19.02 / 18.18 / 16.66 | 7.45 / 6.78 / 5.45 | 7.02 / 5.56 | 3.09 / 1.79 |
| 8x1k 131072 | 19.31 / 18.42 / 16.86 | 7.60 / 6.92 / 5.52 | 7.13 / 5.59 | 3.26 / 1.80 |
| 1x8k 1024000 | 20.07 / 19.11 / 17.57 | 8.32 / 7.50 / 5.72 | 7.69 / 5.69 | 3.16 / 1.79 |
| 4x2k 1024000 | 19.58 / 18.61 / 17.02 | 7.92 / 7.18 / 5.60 | 8.27 / 6.18 | 3.37 / 1.84 |
| 8x1k 1024000 | 19.52 / 18.61 / 17.21 | 7.87 / 7.11 / 5.58 | 8.33 / 6.20 | 3.12 / 1.81 |

  - **Combine.** Every chip's `rec` program lasts about as long as the slowest chip's: the mean chip is only 0.9 ms
    under the slowest. The combine's barrier and the rows each chip waits for make the fast chips wait. So the
    imbalance is paid by the whole mesh, not hidden.
  - **Dispatch.** A chip's dispatch time does not follow the rows it receives: corr -0.26..-0.30, slope -25..-31 us per
    1000 rows. The heavy chips' dispatch is slightly shorter: they start later and wait less. The dispatch's 0.7 ms a
    chunk slowest-vs-mean gap is head skew (DS41-301), not row imbalance. **Balancing experts saves nothing in the
    dispatch;** all of the gain is in `routed_experts_combine`.

- **Ideal balance** (the same experts' tiles spread evenly; cost model): the saving a chunk:

| cell | call now (ms a chunk) | balanced (ms) | ideal saving (ms) p10-p90 | busiest-chip tiles a chunk vs balanced |
|---|---|---|---|---|
| 1x8k 131072 | 20.07 | 14.77 | **5.28** (4.87-6.23) | 2303 vs 1095 |
| 4x2k 131072 (serving) | 19.44 | 14.81 | **4.65** (4.25-5.27) | 2171 vs 1092 |
| 8x1k 131072 | 19.36 | 14.84 | **4.52** (4.15-4.92) | 2136 vs 1092 |
| 1x8k 1024000 | 20.18 | 14.72 | **5.44** (5.04-5.92) | 2344 vs 1093 |
| 4x2k 1024000 | 19.72 | 14.78 | **4.94** (4.66-5.29) | 2226 vs 1092 |
| 8x1k 1024000 | 19.52 | 14.79 | **4.73** (4.37-5.05) | 2183 vs 1092 |

  The balanced call (14.8 ms) is still about 2 ms above the median chip's own work (12.6-12.8 ms): the combine's tail
  plus fragmentation. Without splitting an expert, a chip can never go below the hottest expert's tiles. That floor
  costs 0.4-0.9 ms of the ideal (see `hot_expert_floor` in §4).

## 3. Does packing even the load?

Yes, a little:
- **Chip tiles max/mean** falls from 2.12 (1x8k) to 1.99 (4x2k) to 1.94 (8x1k) at 131072, and the same at 1024000.
- **The modelled call** falls from 20.07 to 19.44 to 19.36 ms a chunk: 0.6-0.7 ms from 1x8k to a packed chunk.
- **Why.** Several requests in a chunk dilute any one request's hot experts. The hottest expert drops from 13.5x to
  10.3x the mean, and the chunk-to-chunk spread drops from 0.27 to 0.17. The p90 tail shrinks most (2.63 -> 2.31).
- **What packing does not change.** About 2x max/mean remains: these experts are hot for every agentic session.
- **History.** 1024000 is 0.15-0.3 ms a chunk worse than 131072 on the same tokens. Only attention over the
  (synthetic) history differs, so this is a small, real routing shift with position, not a balance effect.

## 4. Ranked options (device ms a chunk, 4x2k steady, serving path, `DECODER_SKIP=decode`; host ~0 for all)

All options are scored on held-out tokens (test half) with the cost model; medians over 8 test chunks. "Net" subtracts
the costs measured elsewhere. **Every option changes the MoE, so every one needs the owner's word.**

| # | option | 4x2k 131072 | 4x2k 1024000 | other sessions (4x2k 131072 / 1024000) | cost / risk | owner's MoE word |
|---|---|---|---|---|---|---|
| 1 | **Static expert placement** (permute which experts share a chip, per layer, from measured frequency + co-activation) | **-2.39** (in-sample tokens -3.43; frequency only -2.32) | -1.64 (frequency only -1.24) | -1.87 / -1.50 | none at run time (see below) | yes |
| 2 | Capacity-aware dispatch (cap a chip's rows at 1.25x / 1.5x the mean; the overflow free or dropped) | upper bound -3.07 / -2.06 | -3.31 / -2.32 | - | changes the routing (dropped or re-routed tokens): an accuracy change against the reference; overflow computed elsewhere needs the expert's weights there (= replicas) | yes |
| 3 | Static replicas, 32 a layer (a 13th slot a chip, P.46's rule: a hot expert's rows split evenly over 2 holders) | gross -1.57, **net -0.57** | gross -1.04, net -0.04 | net -0.08 / +0.29 | head remap +50 us a layer = +1.0 ms (DS41-305); +19.9 MB a chip a layer (0.8 GB for 40 layers); the 13th expert's weight stream (+31 us on its chip) | yes |
| 4 | Placement + 32 static replicas | gross -1.98, net -0.98 | net -0.18 | - | as #3; **worse than #1 alone**: once placed, the replica's extra stream costs more than its split saves | yes |
| 5 | Dynamic replicas from the previous chunk's counts (P.47 / P.48 shape) | gross -1.64 (oracle, this chunk's own: -1.93) | gross -1.88 (oracle -2.05) | - | before the fill (32 x 19.9 MB copied a layer a chunk), the remap (+1.0 ms) and the stalls: P.48 measured them and the owner rejected it | yes |
| - | ceiling: per-chunk best placement (oracle) / ideal balance | -4.35 / -4.74 | -4.59 / -5.01 | - | not static: weights cannot move per chunk | - |

### Option 1: static placement, explained

- **What it is.** The head maps expert e to chip e / 12 (`routing_planner.hpp`: `experts_per_chip` contiguous). The
  routing has no expert groups (`topk_method noaux_tc`, `sqrtsoftplus`, no `n_group`). So a placement is a load-time
  relabelling, per layer:
  - permute the router's gate rows and its score-correction bias by π;
  - load expert π(e') into slot e' (the routed weight cache under a new key).
- **What stays the same.** No kernel, op or program changes, and no per-chunk cost. Top-k is permutation-equivariant
  apart from exact score ties broken by index, so the outputs are the same up to those ties. The combine is order-free
  (int32 snap).
- **The table.** A per-layer 384-entry table (40 layers on the full model), learned offline from routing counts.
- **How well it holds.** It was learned here at history 131072 and transfers at 75 % to 1024000 (-1.64 vs -2.39) and
  at 78 % to other sessions (-1.87). Learning it on more and varied traffic (other texts, both histories) is the open
  risk: DS41-302 found hot experts follow the text, so a table learned on agentic traffic may do less on prose or code.
- **Frequency vs co-activation.** Frequency alone (LPT on mean tiles) gets 97 % of it at 131072 and 76 % at 1024000.
  The co-activation-aware swaps (minimising the train chunks' mean slowest chip) add 0.07-0.4 ms.
- **Estimate.**
  - Device: -1.5..-2.4 ms a 4x2k chunk.
  - Agent time: ~1 day. A placement table builder from census counts, a load-time permutation in the adapter's
    router / routed weight load, an expert cache rebuild, and the ladder plus an A/B.
  - Also worth a probe: per-layer tables learned on several texts.

### Option 2: capacity-aware dispatch

Its saving is an upper bound with the overflow free. In this model the overflow either changes the outputs (drop, or
re-route to the next expert) or needs replicas to compute it. It does not meet the accuracy rules as a pure perf
change.

### The replication branch (`dnijemcevic/moe_replication`)

- **Where it stands.** It forked at b7856ed3d30 and is 5,621 commits behind HEAD. It carries P.45 (MOE_COUNTS),
  P.46 (MOE_REPLICAS: a static 13th slot), P.47 (a runtime fill copy op), P.48 (an online policy, rejected by the owner)
  and R.1-R.5. It does not apply cleanly to this tree: the MoE was replaced by the block (CL.1), and P.84's replica path
  is gone from settings. So nothing was measured from it.
- **What it measured** on the old MoE, novel 1x8k last rung:
  - experts section 92.1 ms (R.1) -> 66.4 (R.3: previous-chunk table, 32 copies) -> 64.2 (R.5: oracle);
  - device 171.0 -> 145.6 / 142.7 ms.

  That MoE was 4.6x heavier than today's (92 vs 20 ms), so its -26 ms does not carry over.
- **What it would give today.** On today's block, P.84 (static replicas) measured combine -0.2..-0.56 ms against a
  head remap of +0.65..+1.12 ms (DS41-305). This probe models static replicas at net -0.04..-0.57 and dynamic ones at
  gross -1.6..-1.9 before fill costs. That is below option 1, and option 4 shows replicas do not add to a placement.

### What main's MoE offers

- **Experts per chip.** `models/demos/deepseek_v3_d_p` / `ttnn/cpp/ttnn/operations/experimental/moe_block` place
  experts contiguously per chip as ours does. `experts_per_chip_override` exists.
- **No replication.** `init_helpers.py:715`: "we support replicated experts (See Issue #41293)" is still a TODO.
- **Capacity factor.** `dispatch_buffer_capacity_factor` only sizes the dispatch buffer: no token is dropped and no
  load is capped.
- **`is_balanced`.** This is a zigzag *sequence* placement for attention (SP), not an expert balance.
- **The head's planner** balances a chip's own experts over its cores by rows (`routing_planner.hpp` step 6), the same
  as our fork. That is inside a chip, not across chips.

So main has nothing that evens the load across chips. The expert-id table plus a router permutation (option 1) works
with main's ops unchanged.

## Reproduce

```
PYTHONPATH=$PWD python -m models.demos.common.bringup gate MB.1 --spec models/demos/deepseek_v41_flash_d_p/bringup/ledgers/galaxy_8x4-full/spec.yaml --check
```

The device part takes ~100 s after the load. Knobs: `MB1_POS` (131072, 1024000), `MB1_CASES` (1x8k, 4x2k, 8x1k),
`MB1_CHUNKS` (16, a multiple of 8), `MB1_STRIDE` (131072), `MB1_RT` (2), `MB1_REPS` (3), `MB1_PROF` (1), `MB1_OUT`.
Offline: `analyse(json.load(gzip.open('/scratch/dnijemcevic/mb1/mb1_raw.json.gz')))`.
