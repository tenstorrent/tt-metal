# IX.1: index first, then gather only what is needed (layer 2 selective history fetch)

Owner task (2026-12-01). After layer 2's indexer top-k, each chip would fetch only the compressed history rows its
queries selected. The alternatives are (A) not gathering layer 2's history ahead at all, or (B) fetching selectively
only the remainder that has not arrived yet. The CPU union study comes first, then the op-level send rate. (A) and (B)
were to be built only if those two predicted a win.

**Verdict: (A) and (B) not built.** The union is small: at 1M a chip's queries select about 6-7.5 % of layer 2's
history. But an index-driven send of scattered rows is bound by the fabric's packet rate: about 8.4 k packets/ms a chip,
whatever the payload. Sent one 320-B row a packet, it runs at 8.4 k rows/ms (2.7 GB/s). Today's contiguous runs move
19 rows a packet at about 100 k rows/ms (31.9 GB/s), 12 times faster. Fetching the union that way takes 3.7-4.6 ms of
serial sends at 1M. The exposure it could remove is about 2.0 ms (GE.1's drains at layer 2), so it loses at every rung,
in both variants. No model code was changed and no switch was added. The model is bit-identical to the previous step
by construction.

## 1. Union study (CPU; tests/perf/ix1_union_study.py)

**Source.** The reference's own indexer outputs from the s56320 golden (native numerics; tale-of-two-cities, 56,320
tokens): `kv_cache/layer_{2,8,14}.safetensors` `topk_idx` [56320, 512]. The values are compressed rows at ratio 2, with
-1 meaning none. A packed 4x2k chunk gives each chip 256 contiguous query rows (the head -> sequence all_to_all) and
each 8-chip segment 2048 rows. The union counts the distinct compressed rows that those queries' top-512 select.

**Scaling.** The golden's longest history is 28,160 rows; the rungs are 131k (262k tokens) to 512k (1M) rows.
- For every 256-query block, U(H) was fitted as c H^a over histories H >= 4096 rows (and >= 12288 as a second fit),
  then evaluated at the rungs.
- Bounds:
  - lower: the union stops growing where the golden ends;
  - upper: the fraction measured at 28k rows stays constant (the random-pick value at 1M, about 23 %, also lies
    inside this range).
- Exponents: a = 0.45-0.52 for layer 2, 0.58-0.61 for layer 8, 0.43-0.46 for layer 14. The selections cluster strongly.
  At 28k rows, 256 queries select 8.3k distinct rows for layer 2, against 27.9k for random picks.
- Caveat: this is one text, at histories 18 times shorter than 1M.

Fraction of the history selected (fit H >= 4k / fit H >= 12k; bounds in brackets):

| layer | measured at 28k rows (chip / segment) | 262k | 524k | 786k | 1M |
|---|---|---|---|---|---|
| 2 chip (256 q) | 0.295 / 0.632 | 0.146 / 0.128 | 0.104 / 0.087 | 0.086 / 0.069 | **0.075 / 0.060** [0.016 .. 0.295] |
| 2 segment (2048 q) | | 0.438 | 0.366 | 0.330 | 0.308 |
| 2 chip, newest 27 % of the history | 0.50 | 0.256 | 0.194 | 0.165 | 0.149 |
| 2 chip, newest 50 % | 0.40 | 0.201 | 0.149 | 0.126 | 0.112 |
| 8 chip | 0.416 / 0.808 | 0.230 / 0.218 | 0.176 / 0.164 | 0.150 / 0.138 | 0.135 / 0.124 |
| 8 segment | | 0.655 | 0.594 | 0.561 | 0.540 |
| 8 chip, newest 27 % / 50 % | | 0.333 / 0.266 | 0.268 / 0.207 | 0.236 / 0.179 | 0.218 / 0.162 |
| 14 chip | 0.263 / 0.598 | 0.130 / 0.121 | 0.089 / 0.081 | 0.072 / 0.064 | 0.062 / 0.055 |
| 14 segment | | 0.452 | 0.376 | 0.338 | 0.315 |
| 14 chip, newest 27 % / 50 % | | 0.205 / 0.144 | 0.149 / 0.099 | 0.124 / 0.080 | 0.109 / 0.069 |

**The un-arrived range.** The engine sends each owner's local rows in order, and an owner's local row order is the
global order (tt/sparse_attention.py docstring: local row = (g / (N stripe)) stripe + g mod stripe). So what GE.1 has
not sent at layer 2's deadline is the newest part of the history. At 4x2k 1M the drains there are about 2.0 ms
(GE.1 report section 2). At the contiguous rate that is about 195k rows a chip of history and index keys, between 27 %
and 50 % of the 512k history rows: hence those two rows of the table. Recency raises the selected fraction there:
about 15 % of the newest 27 % for layer 2, against 6-7.5 % of the whole history.

**Per segment.** A segment's union is 31 % (layer 2) to 54 % (layer 8) of the history at 1M. A multicast to the
segment's 8 chips would move 4-9 times the rows of a per-chip fetch, so the fetch should be per chip.

Layers 3-7 read layer 2's compressed KV with layer 2's top-k (config: kv_source_layers [2, 8, 14, 20],
index_source_layers [2, 8, 14, ...]), so one fetch would serve layers 2-7.

## 2. Send rate (op level; tests/perf/test_ix1_send_rate.py, mesh only, resident runner, 0 device opens)

**Setup.** The gather engine (ttnn.bringup.gather_engine, column 11, GE.1) sends one history-like piece: 320-B
records, 4 segments of 8 chips, and every chip receives its segment's rows from the 31 others. The piece's K word sets
the pages a packet:
- **K = 1** is an index-driven send's per-row cost: each selected row is its own 320-B DRAM read and, since its
  destination row is scattered too, its own fabric packet. An index list adds only a 4-byte id per row read from L1.
- **K = 2 / 4** bound a fabric scatter write (`NOC_SCATTER_WRITE_MAX_CHUNKS` = 4 chunks a packet). It was not built,
  so this is a ceiling.
- **K = max** (19 rows a packet) is today's contiguous send.

Device clock stamps, worst chip, median of 5. The outputs of every K equal K = max's on all 32 chips.

| rows a chip received | K = max | K = 4 | K = 2 | K = 1 |
|---|---|---|---|---|
| 35,712 (R 1152: the layer-2 union at 1M) | 0.457 ms, 78.1 k rows/ms, 25.0 GB/s | 1.348 ms, 26.5 k/ms | 2.327 ms, 15.3 k/ms | **4.346 ms, 8.2 k/ms, 2.6 GB/s** |
| 253,952 (R 8192: steady) | 2.546 ms, 99.7 k/ms, 31.9 GB/s | 8.947 ms, 28.4 k/ms | 15.719 ms, 16.2 k/ms | **30.108 ms, 8.4 k/ms, 2.7 GB/s** |

The rate is a packet rate: 8.4 k (K = 1), 8.1 k (K = 2) and 7.1 k (K = 4) packets/ms a chip. Larger packets give more
bytes per packet but almost the same packets per ms. K = max is bound by the links at 31.9 GB/s (DS41-438).

Beside the compute, K = 1 at R 8192, the stand-ins from GE.1 on the 11 x 10 grid:

| beside | compute alone -> beside | rows sent beside |
|---|---|---|
| index top-k (topk_large_indices over [32, 262144]) | 12.82 -> 13.15 ms (+2.6 %) | 8.6 k/ms a chip (alone 8.4) |
| 2D-mcast matmul (the compute-bound stand-in of the q path / sparse_sdpa) | 16.22 -> 16.55 ms (+2.1 %) | 8.3 k/ms a chip |

The index-driven send keeps its rate beside the top-k and the matmul. Sparse_sdpa itself was not set up as a
stand-in. Its reader is DRAM-bound like the top-k's, and both bracket it.

## 3. Prediction for (A) and (B), and why they were not built

**What can be removed.** The exposure these variants can remove is source 2's serial drains at layer 2. At 4x2k 1M
those are about 2.0 ms of GE.1's 2.59 ms exposed; at 786k the whole exposure is 1.29 ms. Below 655k GE.1 is off, and
GH.1's exposure there is mostly index-key pieces, not source-2 history.

**What a selective fetch costs.** The selected rows a chip must fetch, at the measured rates:

| case (layer 2, per chip) | rows | K = 1 (index-driven, as specified) | 4-chunk scatter-write ceiling | compacted into full packets (K = max rate, est.) | removable |
|---|---|---|---|---|---|
| (A) 1M, the whole union (fit; bounds) | 30.7-38.4k (8.3k .. 151k) | **3.7-4.6 ms** (1.0 .. 18) | 1.1-1.35 ms | 0.31-0.39 ms | ~2.0 ms |
| (A) 786k | 27.1-33.8k | **3.2-4.0 ms** | 0.95-1.19 ms | 0.27-0.34 ms | <= 1.29 ms |
| (B) 1M, the newest 27-50 % only | 20.6-28.7k | **2.5-3.4 ms** | 0.72-1.0 ms | 0.21-0.29 ms | ~2.0 ms |

Every variant also pays a fixed cost on the critical path. Each chip must turn its 131k top-k ids into per-owner
requests (a bitmap of up to 512k rows and its owner slices), exchange them, then fetch and wait. That is about
0.1-0.2 ms of device time (estimated, not built) plus 1-2 more launches of host work a chunk (OV-110: ~0.25-0.35 ms a
region launch). In (A) the fetch cannot start before layer 2's top-k and must end before layer 2's sparse_sdpa, so it
is serial.

- **As specified (selected rows sent to their table rows, one a packet):** a loss at every rung, for both (A) and (B).
  The fetch alone (2.5-4.6 ms) exceeds what it removes (<= 2.0 ms). This holds even at the lower bound for (A) at 1M
  (1.0 ms + fixed costs against 2.0). Not built.
- **With a 4-chunk scatter-write kernel (a new port mode, not built):** at best +0.5 to +0.9 ms device at 1M for (A),
  +0.8 to +1.1 for (B), about 0 or a loss at 786k, and off below. These best cases ignore the host launches. They are
  inside the 1M wall's run-to-run noise (~1 ms, GE.1 section 2). Not predicted to drop walls measurably.
- **Compaction (the only design with a clear predicted device gain):** each owner packs the rows a chip selected into
  full payloads, sent into a compact per-chip staging table. The top-k ids are then remapped on the device (the rank
  of each id in the chip's bitmap) for the sparse_sdpa of layers 2-7. It reads the same row values in the same order,
  so the output stays bit-identical. Estimate: about 0.4-0.6 ms serial at 1M, giving +1.3 to +1.6 ms device at 1M and
  +0.6 to +0.8 ms at 786k, before host launches. This is no longer the experiment as specified. It needs three new
  native ops (request exchange, compacted index-driven send, id remap) and a change to sparse_attention's table and
  index path for packed chunks. It is a separate owner decision, sized here.

## 4. Re-run

- Union study (CPU, ~1 min): `PYTHONPATH=$PWD python -m models.demos.deepseek_v41_flash_d_p.tests.perf.ix1_union_study --json /tmp/ix1_union.json`.
- Send rate (mesh only, ~15 s on the resident runner): `python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --cmd "BRINGUP_CHUNK=8192 scripts/run_safe_pytest.sh --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/perf/test_ix1_send_rate.py"`
  (knobs IX1_ROWS (1152,8192), IX1_KS (2,4), IX1_REPS (5), IX1_RAW (/tmp/ix1_send_rate.json)).
