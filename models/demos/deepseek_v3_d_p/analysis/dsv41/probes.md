# DSV4.1 at the GLM-5.3 probes

For **5,120 tokens**, the [D12 cluster scenario](scaling.md) favors one-stage
TP1 for isolated latency and TP1 split before L10 for independent work.
The split saves 4.07 ms per interval at 100K and only 2.22 ms at the 1M tail.
Its ring score cost grows from 2.40 to 19.74 ms across the three source
layers, and the blocking handoff grows from 1.63 to 4.04 ms. Additional
pipeline overhead of 2.22 ms at the tail could erase the advantage.

Run from the repository root with Python 3.10+. Each line covers one probe
and [layout](layouts.md), 2 sizes × 6 positions × 17 placements = 204 rows.

```sh
python -m models.demos.deepseek_v3_d_p.analysis.dsv41.probes > probes.jsonl
```

## Where the measurements would land

The [launcher](https://github.com/tenstorrent/tt-metal/blob/7f054772a44/models/demos/common/prefill/runners/ci/run_multirank_pcc.sh#L523-L528)
selects the chunks containing zero-based offsets 0, 50,000, 100,000 and
256,000, then the chunks ending at half and all of 1,044,480 tokens.
Both GLM-5.3 windows coincide. Each cell gives **chunk index · prior tokens
→ tokens through this chunk · label**. The model reads the prior count.
The summary rounds the end divided by 1,024 to nearest, ties to even.

| Probe | 5,120 tokens (204 chunks) | 2,560 tokens (408 chunks) |
|---|---|---|
| Start | 0 · 0 → 5,120 @5k | 0 · 0 → 2,560 @2k |
| 50K | 9 · 46,080 → 51,200 @50k | 19 · 48,640 → 51,200 @50k |
| **100K** | 19 · 97,280 → 102,400 @100k | 39 · 99,840 → 102,400 @100k |
| 256K | 50 · 256,000 → 261,120 @255k | 100 · 256,000 → 258,560 @252k |
| Half | 101 · 517,120 → 522,240 @510k | 203 · 519,680 → 522,240 @510k |
| **1M** | 203 · 1,039,360 → 1,044,480 @1020k | 407 · 1,041,920 → 1,044,480 @1020k |

The historical [scaling comparison](scaling.md) still uses 131,072 and
1,024,000 **prior** tokens. Keep those results separate from these endpoints.

## Analytical partial device costs

Single lane, one chunk per forward on one Blackhole Galaxy. The table shows
the lowest modeled isolated latency and sustained interval across the sweep.
One-stage TP1 has equal service, latency and interval. The split columns
use TP1 cut 10. All times are ms, with rates in useful tokens/s per Galaxy.

| Tokens | End | One stage | Split service | Split latency | Split interval | Split tok/s |
|---:|---|---:|---:|---:|---:|---:|
| 5120 | @100k | 40.22 | 68.67 | 70.30 | 36.15 | 141,641 |
| 5120 | @1020k | 57.71 | 97.43 | 101.47 | 55.49 | 92,270 |
| 2560 | @100k | 30.35* | 48.26 | 49.20 | 25.12 | 101,923 |
| 2560 | @1020k | 44.39* | 68.40 | 71.76 | 38.99 | 65,654 |

\* All five 2,560-token one-stage estimates violate DJ's 32-token record
alignment (80 rows per chip). Treat them as hypothetical only. Two stages
give 160 rows per chip. Check `unsupported` for every layout. Kernel, buffer
and memory feasibility remain open. Null TP denotes DJ, null cut one stage.

`service_ms` sums `cluster.stage_ms`. Each stage includes the D12 substitutions
for sparse SDPA, ring scores and fused routing (`cluster.cohort_ms` reports
their totals). `cluster.latency_ms` adds handoff to service.
`cluster.interval_ms` adds handoff to the slowest stage assuming two independent
slots. `analytical_tok_s` divides chunk tokens by that interval in seconds.
These point estimates omit host costs and unpriced operations. The sustained
rate assumes independent work at the same depth throughout.

## Comparing genuine producer logs

Use the pinned [summary](https://github.com/tenstorrent/tt-metal/blob/7f054772a44/models/demos/common/prefill/runners/ci/summarize_ci_run.py#L533-L689)
on compatible rank logs from a measured run. For example, with RANKLOGS set
to the mpirun output root and RANKS to the pipeline rank count, in that checkout:

```sh
python models/demos/common/prefill/runners/ci/summarize_ci_run.py \
  --ranklogs "$RANKLOGS" --pipeline-ranks "$RANKS" --chunks-per-forward 1 \
  --chunk-size 5120 --real-chunks 204 --probe-chunks 0,9,19,50,101,203
```

For 2,560 use `--chunk-size 2560 --real-chunks 408 --probe-chunks 0,19,39,100,203,407`.
Match placement, tokens and chunk index. The summary's default probe list differs.
For this unpacked case let d be the index, L and R be d ± 4 clipped to the
request, and E be producer retirement time in seconds.

* `throughput_tok_s` is (R − L) × tokens / (E[R] − E[L]), excluding L.
  A nonpositive interval gives no rate. `ttft_s` is E[d] minus the first
  layer acknowledgement of the request, skipping d = 0. Whole-chunk-only
  acknowledgements support throughput but suppress TTFT and layer timing.
* `chunk_time_ms` takes the median over L through R of summed stage work,
  excluding waits and handoffs. Each stage spans first to last layer
  acknowledgement scaled by layers / (layers − layers in first acknowledgement).
  A single batch or median acknowledgement gap below 0.5 ms leaves work
  unavailable. The median requires a strict majority of finite samples.
  `stage_ms` uses separate per-stage medians.
* `latency_ms` takes the same window's median first acknowledgement to retire.
  `queued_ms` takes the median summed positive wait for each downstream stage
  to finish the previous forward after its predecessor finishes this forward.
  It excludes waiting before stage zero.

No measured DSV4.1 acknowledgements enter this sweep. Real rates and TTFT
require producer timestamps. Use the same windows for a quantitative
reconciliation, including the shorter windows at the edges.
