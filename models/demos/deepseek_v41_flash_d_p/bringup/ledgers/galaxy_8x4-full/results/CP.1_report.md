# CP.1: packed history-transfer plan cutoffs (basic / long hiding / gather engine)

This is a measurement only. No model code, setting or default changed. Probe test:
`models/demos/deepseek_v41_flash_d_p/tests/perf/test_gather_cutoff_probe.py`. Raw data:
`/scratch/dnijemcevic/cp1/probe.json`. NON-MODEL CHANGES: none.

## 1. CPU bands (gather_hide's own estimate, no device)

The long plan engages when `Hide._long_items` sees an item whose estimated gather outlasts one attention phase:
`GATHER_FIXED_MS + owners x rows_per_owner x REC / OWNED_BYTES_MS > COVER_ATTN_MS`, with 0.15 + ... > 1.6 ms.
Every packing's items are owned groups (`OwnedGroup`, 32 owners, stripe 256, ratio 2; the device run printed them).
An owned item's `start` is the LONGEST segment history (`OwnedRun(max(starts))`). The estimate therefore depends on
one history's bytes (h / 2 rows x 320 B) and not on the segment count or the sum. `rows_per_owner x owners` is the
same on every box, so the band edges are identical on 2x2, 2x4, 4x4 and 8x4. The engine takes over by
`gather_engine.use(max start)` at `GATHER_ENGINE_MIN_HIST` = 393216.

| per-segment history h (longest) | estimate (ms) | plan the defaults choose |
|---|---|---|
| < 221184 (27 whole chunks) | <= 1.57 | basic |
| 221184 .. 393215 | 1.63 .. 2.77 | long hiding |
| >= 393216 | >= 2.77 | engine |

The same bands as sums of histories (every segment at h, as the ladder):

| packing | segments | basic: sum < | long: sum in | engine: sum >= |
|---|---|---|---|---|
| 4x2k | 4 | 884,736 | 884,736 .. 1,572,863 | 1,572,864 |
| 4x1792s | 5 | 1,105,920 | 1,105,920 .. 1,966,079 | 1,966,080 |
| 8x1k | 8 | 1,769,472 | 1,769,472 .. 3,145,727 | 3,145,728 |

So, by the defaults: 4x2k at 262144 runs long, 4x2k at 524288 runs the engine, 8x1k at 131072 runs basic, and 8x1k
at 262144 runs long.

## 2. Device (one load, gate env, layers 0-20 under DECODER_SKIP=decode)

The plan was switched in-process for every chunk:

| plan | settings |
|---|---|
| basic | PACKED_LONG_HIDE=off, engine forced off |
| long | PACKED_LONG_HIDE=on, engine forced off, `_long_items` forced True |
| engine | GATHER_ENGINE_ALWAYS=on |

Every timed chunk asserted the plan its `Hide` took, and none ran another plan (`wrong_plan` empty). The traffic was
fresh:
- the previous chunk ran untimed before each timed chunk;
- the lane order rotated every chunk;
- the position moved through +0 / 512 / 1024 / 1536 chunk by chunk.

After warm-up, 8 rounds ran every plan once each, in seeded random order. The exposed gathers come from 3 stamped
chunks per plan: the median of the worst chip's region stalls and overrun, plus the serial deadline sends (key
finish, flush, drains). 0 program builds in every cell. Walls are medians in ms. "vs basic" is the paired per-round
median difference (negative = faster), with the number of the 8 rounds where the plan was slower. Total: 251 s for
the 4 cells.

### 4x2k (4 segments)

| sum of histories (h) | kind | basic wall / exposed | long wall / exposed / vs basic | engine wall / exposed / vs basic | engine vs long (paired) | basic IQR |
|---|---|---|---|---|---|---|
| 1,048,576 (262144) | steady | 91.20 / 3.08 | 90.36 / 1.77 / -0.70 (3/8) | 89.60 / 0.48 / -0.99 (1/8) | -0.58 (3/8) | 1.08 |
| 1,048,576 (262144) | resumed | 90.81 / 3.00 | 90.37 / 1.30 / -0.79 (3/8) | 89.68 / 0.46 / -1.80 (0/8) | -0.84 (1/8) | 1.14 |
| 2,097,152 (524288) | steady | 100.72 / 8.47 | 97.22 / 3.01 / -3.45 (0/8) | 95.20 / 0.55 / -5.24 (1/8) | -1.75 (1/8) | 0.66 |
| 2,097,152 (524288) | resumed | 100.27 / 8.44 | 95.76 / 3.18 / -4.52 (0/8) | 94.60 / 0.63 / -5.77 (1/8) | -1.02 (1/8) | 0.47 |

### 8x1k (8 segments)

| sum of histories (h) | kind | basic wall / exposed | long wall / exposed / vs basic | engine wall / exposed / vs basic | engine vs long (paired) | basic IQR |
|---|---|---|---|---|---|---|
| 1,048,576 (131072) | steady | 88.12 / 0.77 | 88.13 / 1.76 / -0.04 (4/8) | 88.57 / 0.43 / +0.43 (5/8) | +0.31 (5/8) | 4.36 (two 101-102 ms outliers) |
| 1,048,576 (131072) | resumed | 87.41 / 0.74 | 88.37 / 1.68 / +1.07 (7/8) | 88.67 / 0.96 / +1.31 (7/8) | +0.49 (4/8) | 0.63 |
| 2,097,152 (262144) | steady | 93.35 / 2.27 | 92.86 / 1.28 / -0.34 (3/8) | 92.91 / 0.39 / -0.60 (3/8) | +0.15 (6/8) | 0.66 |
| 2,097,152 (262144) | resumed | 93.16 / 3.05 | 91.63 / 1.80 / -1.29 (2/8) | 91.37 / 0.47 / -1.53 (1/8) | -0.37 (3/8) | 1.19 |

### Winner per cell (margin vs the run-to-run spread)

| cell | winner | margin |
|---|---|---|
| 4x2k 262144 (1M) | engine | -1.0 / -1.8 ms vs basic, 1/8 and 0/8 rounds slower. About 1-1.5x the basic IQR: small but consistent. Long is -0.7 / -0.8 (3/8 slower), inside the spread. |
| 4x2k 524288 (2M) | engine | -5.2 / -5.8 ms vs basic, 8-12x the IQR. Long is -3.5 / -4.5 and also clear, but the engine beats long by 1.0-1.75 ms (1/8 slower). |
| 8x1k 131072 (1M) | basic | Resumed: long +1.07 and engine +1.31 (7/8 rounds slower each, about 2x the IQR). Steady: a tie within noise. |
| 8x1k 262144 (2M) | engine and long tied, both ahead of basic | Basic -0.3..-0.6 (steady, within noise) and -1.3..-1.5 (resumed, about 1x the IQR). Engine vs long is +0.15 / -0.37, a tie. |

## 3. Findings

- **One cutoff on the SUM does not fit both packings.** At the same sum of ~1M, 4x2k (h 262144) is won by the engine
  and 8x1k (h 131072) by basic. At ~2M, 4x2k (h 524288) exposes 8.5 ms under basic, but 8x1k (h 262144) exposes only
  2.3-3.1 ms. The exposure under basic follows the per-segment (longest) history: 3.0-3.1 ms (4x2k) and 2.3-3.1 ms
  (8x1k) at h = 262144; 8.5 ms at 524288; 0.75 ms at 131072. It does not follow the sum. This matches the design: an
  owned send moves each segment's history to its own chips only, so a chip receives one history whatever the segment
  count. The estimate gather_hide already uses (longest history) is the right axis. The segment count is not a
  measurable second axis at these cells: at h = 262144, 8 segments vs 4 change basic's exposure by less than the
  spread.
- **Long hiding wins nowhere.** In every cell its median wall is at or above the engine's: engine - long is -0.4 to
  -1.75 ms at h >= 262144, and +0.15 / +0.31 / +0.49 (ties, inside the spread) elsewhere. Its exposure is 1.3-3.2 ms
  against the engine's 0.4-0.6. Below its band (8x1k 131072, forced) it loses to basic like the engine does. Two modes
  are enough on this evidence: **basic below a cutoff on the longest segment history, the engine above it.**
- **Where the cutoff lies.** Basic wins at h = 131072 (resumed, 7/8; steady tie). The engine wins at h = 262144 in
  both packings (-0.6..-1.8 ms; 0-3/8 slower). The engine-vs-basic crossover is between 131072 and 262144 per-segment
  history. The shipped GATHER_ENGINE_MIN_HIST = 393216 leaves 221184..393215 to long hiding, where the engine measured
  0.4-0.8 ms better on 4x2k (paired) and tied on 8x1k. This probe does not pin the crossover within 131072..262144.
  That needs the sweep below.
- The 8x1k 131072 steady basic walls have two 101-102 ms outliers (IQR 4.4). Its p10-p90 is 87.1-101.7. The medians
  (88.1 / 88.1 / 88.6) are a tie.

## 4. What a full sweep would need

- **Packings:** 4x1792s (5 segments, items owned: same estimate) at h = 196608, 229376, 262144, 327680 and 524288.
- **More histories on 4x2k and 8x1k** to locate the basic -> engine crossover between 131072 and 262144:
  - per segment 163840, 196608, 229376 (just over the long edge 221184) and 327680;
  - for 4x2k also 393216, 786432 and 1024000, to confirm the engine above.
- **2-3 mixed-history chunks**, since every plan keys on the LONGEST history:
  - 4x2k with one segment at 524288 and three at 8192;
  - 8x1k with one at 262144 and seven at 32768;
  - 4x2k at 262144 / 131072 / 65536 / 16384.

  These show whether one long segment should switch the whole chunk to the engine. A cutoff on the sum would never
  do that; a cutoff on the longest history does.
- **More rounds** (N >= 16, as EA.1) at the cells within 1x IQR (4x2k 262144 steady, 8x1k 262144 both kinds,
  8x1k 131072 steady).
- **Per-chunk device time** (the plain profile, `GE_PROF`-style) to separate the host-bound span. Host enqueue is
  60-69 ms of the 88-100 ms walls here.
