# Frozen at the six GLM-5.3 probe positions

**A constant offset misses the change with history.** From 102,400 to
1,044,480 tokens the [DJ partial model](probes.md) grows 17.49 ms.
Synchronized serving grows 11.30 ms. Even comparing the largest tail
sample with the smallest 100K sample gives only 11.70 ms. The profiled
device total grows 10.22 ms in a separate experiment. The discrepancy
already appears on device, although a single profile per position gives
no estimate of run-to-run variation.

Blackhole Galaxy 8×4, one lane, 5,120 tokens, layers 0–19 plus the L20 KV
head. Only DJ (null TP and cut) was measured. Each gap is **measured minus
partial model**, in ms per chunk. Brackets give the observed minimum and
maximum gaps from rounded wall samples. They exclude model uncertainty
and between-batch variation. The first chunk has no predecessor.

| Through tokens | Model | Isolated gap | Device gap | Served gap |
|---:|---:|---:|---:|---:|
| 5,120 | 41.22 | 19.78 [19.48, 20.78] | — | — |
| 51,200 | 42.13 | 21.77 [21.37, 22.07] | 17.67 | 22.87 [22.27, 23.17] |
| 102,400 | 43.13 | 19.47 [19.17, 22.27] | 16.66 | 21.47 [21.07, 22.37] |
| 261,120 | 46.23 | 19.97 [19.57, 20.17] | 14.69 | 20.17 [20.07, 20.37] |
| 522,240 | 51.34 | 19.46 [19.16, 20.66] | 15.75 | 21.66 [21.46, 21.76] |
| 1,044,480 | 60.61 | 12.69 [11.89, 13.69] | 9.40 | 15.29 [13.19, 15.29] |

## What the gaps include

* [Isolated](https://github.com/tenstorrent/tt-metal/blob/554541d6bae/models/demos/common/bringup/testing/profile.py)
  uses zero KV history and real new tokens. The sixth sorted wall sample of
  ten follows warm-up and uses cached programs. Repeated positions may
  favor cache reuse.
* [Device and served](https://github.com/tenstorrent/tt-metal/blob/554541d6bae/models/demos/deepseek_v41_flash_d_p/tests/test_skip_positions.py)
  use a real preceding chunk with synthetic distant history. Device is
  the slowest chip's summed program time for one profiled synced chunk
  (`steady_device_ms`). Served is the median of five synchronized adapter
  calls with per-layer acknowledgements and payload already on device.
  Their difference cannot isolate host cost.
* Steady wall covers three consecutive chunks with a final sync. Resumed
  chains replay 128 tokens. At the tail their starts shift to 1,029,120
  and 1,013,760 respectively. Neither provides a matching single-chunk
  residual or a GLM retirement-window rate.

The [cluster scenario](scaling.md) assigns 8.67 ms of the 17.49 ms growth
to ring scores (1.45 → 10.13 ms). The profiled indexer section grows
7.39 ms (1.19 → 8.58 ms), but covers different work. Section maxima can
select different chips. Summing them or fitting score efficiency from
them would conflate boundaries. To attribute the remaining discrepancy,
capture per-chip intervals matched to modeled calls at both depths,
including overlap and gaps. Aggregate samples alone cannot establish
resource utilization, a transferable correction or a speedup for any
other layout.

## Reproduce

Use Python 3.10+ from the repository root and set PLANNING to the planning
checkout at `2aec82d`. Its `references/frozen.md` alongside the input
records the timing batch on `bh-glx-120-b06u08`, Frozen `554541d6bae`.
The comparison recomputes the model from the [scaling implementation](scaling.py)
at base `54dbf0b9341` and checks the snapshot to four decimal places.

```sh
r="$PLANNING/wip/deepseek-mainlining/references"
python -m models.demos.deepseek_v3_d_p.analysis.dsv41.calibration < "$r/frozen-probes.json"
```
