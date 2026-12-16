# One-Galaxy layout screen

[scenario](layouts.py) transforms the [DJ composition](reference.md) for
the same useful prefill segment per lane. The numbers are partial resource
estimates. None of the new layouts has measured latency or demonstrated
kernel support. Inspect each call's missing and untimed terms alongside
the times. An empty `unsupported` tuple means no flagged issue in this
screen, without certifying a serving configuration.

```python
from models.demos.deepseek_v3_d_p.analysis.dsv41.layouts import scenario

run = scenario(5120, prefix=131072, tp=4, cut=10, slots=2)
print(run.unsupported, run.latency_ns, run.interval_ns, run.handoff_bytes)
for stage in run.stages:
    print(stage.ns, stage.total_bytes / 2**30, stage.layers[0].keys())
```

## Placement and ownership

| TP argument | One 8×4 | Each 4×4 at cuts 8, 10, 14 | Shared FFN TP |
|---|---|---|---|
| omitted | DJ whole queries | unavailable | 4 |
| 1 | SP32 | SP16 | 1 |
| 2 | SP16 | SP8 | 2 |
| 4 | SP8 | SP4 | 4 |
| 8 | SP4 | SP2 | 8 |

Use row-major contiguous TP groups. Pairs occupy adjacent columns, fours
one row and eights two rows with a serpentine perimeter ring. A pair can
exchange directly. Fours assume row wrap or relaying. SP counts independent
query groups. Partition packed queries by lane before grouping. Reject groups
crossing lanes. Keep DJ's four-column embedding, Engram and key replication,
column score rings, within-lane working history and stage-wide expert
placement. These are logical groups. Two equal-direction 25 GB/s links
per rank cut are an optimistic ingress assumption from [ops](ops.py).
Stage-local rings require local wrap or equivalent forwarding without
crossing stages. Physical congestion, multi-hop contention and transport
setup remain unresolved. Multiplying per-rank ingress by rank count gives
aggregate delivered bytes only for uniform calls, excluding relays.

* Preserve row owners through mHC, Q-A, compression, index and selection.
  Gather BFP8 latent rows across TP before Q-B. Each rank handles 64/TP
  heads on TP times as many rows. Gather current window KV each block
  and uint32 picks once per source. Assume the preceding 127 window rows
  reach each reader at the reference ingress cost. Shard O-A by its eight
  groups and O-B along K. BF16 reduce-scatter restores whole rows before
  mHC. Check conversion error, halo replication and temporary storage on
  hardware. Tile-aligned widths alone do not prove kernel eligibility.
* Shared intermediate and router input widths split over shared FFN TP.
  Retain the reference FFN feed and MoE head, dispatch, combine and tail
  boundaries with the new group widths. EP owns 12 or 24 full experts per
  rank on 32 or 16 chips. The hot rank receives `skew` times its mean six
  choices per token, distributed evenly over its experts, with uniform
  sourcing and other ranks absorbing the deficit. Assume distinct remote
  dispatch tokens until all remote tokens are used. Combine traffic retains
  every assignment. Co-locate this hot rank with the last query shard.
  Expert padding, imbalance within the rank and actual routes require traces.

## Schedule and cut traffic

Use [stage_ns](reference.py) for each contiguous slice including L20 on
the last stage. Serial sums per-call maxima. `overlap=True` permits only
the next old gather to use residual fabric and DRAM on eligible calls up
to the first consumer. This is a sensitivity even below DJ's downloader
thresholds. Working tables must survive all readers. No transfer of current
writes starts before the producer. Acknowledgements survive slicing as counts.

Pass four BF16 streams and the complete pending FP32 mix tile payload
(24 values per token). L8 and L10 need a fifth BF16 branch for the fused
residual. Before L14 the standalone residual has already run. Deliver IDs,
slot, prefix and three preceding Engram IDs separately with unpriced
control, synchronization and host work. At L10 send L8's selected list per
TP reader and authoritative BF16 L8 KV shards for the entire visible extent,
even on replay. Repack and gather on B before L10. No second selection.
For TP1 at 5120 fresh this adds 10 MiB of indices and 2.5 MiB of KV.
The full old transfer avoids maintaining a second persistent slot copy.

A and B occupy contiguous halves of the Galaxy. Handoff D blocks both,
with four boundary pairs each relaying four matched rank payloads over
two outbound links. Charge the busiest pair and endpoint DRAM. Exclude
staging overhead. `handoff_bytes` counts all 16 payloads once. First
latency is A + D + B. `early_latency_ns` allows an idle B given early
slot metadata to hide the exposed leading old gather under A at cuts
8 and 14. There is no such credit for the L10 transfer or at saturation.

For independent equal chunks with at least twice the lane count in slots
on two stages, the conditional interval is max(A,B) + D. Reserve two
handoff buffers per endpoint. Publish after writes, wait for consumption
before reuse, block the faster stage on the slower and assume independent
stage resources outside D. For N such chunks use latency plus N−1 intervals.
With insufficient slots or dependent cache updates, serialize by summing
latencies and advance prefix between chunks. Shared host contention and
actual queue progress require a whole-run measurement.

## Per-chip DRAM screen

Use the largest stage total and minimum stage slot ceiling for a supplied
per-chip allowance. No default free-memory assumption. The estimate includes

* Loaded matrix bytes for the 20 full blocks and partial head across the
  mesh, even for replay. Match the [operation formats](ops.py), including
  replicated Q-A and mHC, split projections and all local routed experts.
  BF16 embedding uses 129280 rows split four ways (DJ 554541d6bae,
  `tt/model.py:1135` and `bringup/results/knowledge_use/PL.1.plan.1.json:59`).
* A dedicated four-stream buffer, largest non-history producer output,
  double-buffered handoff and two 320-byte-per-row working tables per
  rank for current and next source. The L10 destination retains incoming
  shards until its local gather completes.
* Per slot, a chunk-rounded sequence extent covering prefix plus tokens.
  Round each slot to the full engine chunk (tokens × lanes), even for
  packed queries. For 4 × 2048 at prefix 131072 this reserves 139264
  positions per slot (DJ `tt/runners/adapter.py:757–762`).
  DJ `tt/runners/kv_contract.py:12–44,136–165` gives replicated 128-row
  BF16 snapshots for **40** served layers, unique BF16 KV and four copies
  of each 192-byte key. L2/8/14 use half rate and L20 full rate with
  re-index aliases. B owns L20–39. Assume stage-local protocol tables and
  balanced shards. Use the same minimum extent across layouts at fixed
  chunk size. A deployment reserving longer sequences needs larger slabs.

A 32-token stripe violation (e.g. 2560/32) precludes this unchanged cache
contract. Such results remain arithmetic probes. Exceeding the allowance
rejects the specified buffer plan. Passing leaves unresolved allocator
padding, additional live activations, trace and protocol storage, window
rings, scales, small weights, host buffers and L1 reservations. Do not
apply savings from omitted decoder weights again. Validate the chosen
maximum sequence length, packed placement, simultaneous lifetimes, expert
routing and actual peak allocations before admitting slots.
