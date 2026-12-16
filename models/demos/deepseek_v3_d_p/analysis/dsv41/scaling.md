# When does TP2 beat TP1?

For a resumed 5,120-token chunk on one Galaxy, **TP2 can afford only 87.6 µs extra per sparse SDPA**. Splitting heads halves the heads per chip but doubles the number of queries each chip serves. If compressed reads dominate and each partition gathers its own records, the estimated penalty is 355 µs per call. Start with SP32 × TP1 and measure that penalty before choosing SP16 × TP2. At four packed lanes TP2 needs an actual saving.

## Reproduce the comparison

Run from the repository root with Python 3.10+.

```sh
python -m models.demos.deepseek_v3_d_p.analysis.dsv41.scaling > scaling.jsonl
```

Each of four workloads has 17 [placements](layouts.md). Null TP means DJ's mixed layout. Null cut means one stage. For two stages the cut names the first layer on the second mesh. Three TP8 splits per packed workload cross lane boundaries and return a rejection. The remaining 62 rows include five estimates each.

* **Baseline** uses the serialized [layout model](layouts.py). For every other estimate replace 18 sparse SDPA times at L2–19, three ring scores at L2/8/14 and 20 fused routed experts with combine at L0–19. Keep the larger of each replacement and its original ideal. Window-only calls, top-k, gathers, dispatch and every other term stay fixed within a placement. No [residual factors](residuals.md) apply.
* **Cluster** transfers [unstaged SP.2 and IX.5](attention.md) and [MB.1](experts.md) using the nearest packing and history's median chip skew. Dense TP leaves score owners and EP fixed. Splitting the pipeline doubles rows per chip and experts per rank.
* **Staged** changes only SDPA to the SP.2 staging proxy, closer to DJ's default. **Balanced** instead changes only fused routing to unit skew, retaining tile fragmentation and **holding dispatch fixed**. **Held** instead gives sparse SDPA the unstaged TP1 time at the same stage geometry, subject to the logical floor. It asks what happens if a different kernel absorbs the replicated reads. It gives no guarantee of achieving that time.

Within each estimate, `cohort_ms` sums each of the three operation families over the chunk. Add only the change in these sums to their respective stages. `latency_ms` sums all stages and the blocking handoff. `interval_ms` takes the longest stage plus the handoff, assuming two independent sets of slots. These are **partial device costs**, excluding host work, unpriced SFPU and synchronization costs. No overlap within stages, capacity validation, L1 staging fit or alternate kernel correctness is assumed. See [layout limitations](layouts.md).

## One-stage partial service

Device ms per chunk. S and L denote 131,072 and 1,024,000 prior tokens **per lane**. The cluster columns show absolute times. The last columns isolate the TP2 alternative assumptions.

| New tokens | History | DJ | TP1 | TP2 | TP4 | TP8 | TP2 staged | TP2 balanced | TP2 held |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 5120 | S | 43.79 | 40.88 | 45.69 | 62.07 | 96.25 | 42.85 | 42.50 | 39.30 |
| 5120 | L | 60.33 | 57.42 | 62.23 | 78.61 | 112.79 | 61.70 | 59.07 | 55.84 |
| 4×2048 | S | 58.84 | 53.22 | 63.48 | 90.87 | 145.71 | 58.93 | 58.99 | 53.26 |
| 4×2048 | L | 83.13 | 77.50 | 87.77 | 115.16 | 170.00 | 86.93 | 83.15 | 77.55 |

Divide TP1 cluster time minus TP2 held time by 18 to get the allowable extra SDPA time. For 5120 at either history the margin is 1.576 ms per chunk. Starting at 354.9 µs, TP2 must come in below 442.5 µs per call to win. Staging both sides still leaves TP2 behind (42.85 vs 39.46 ms at S). For packed lanes the margin is −0.046 ms, so TP2 must beat 567.9 µs by 2.54 µs per call. Balancing routes saves both TP choices equally. DJ and TP1 also share the same 41 call costs within each scenario. Their difference comes from the remaining graph, including the shared FFN layout.

## Pipeline ranking

Best one-stage and split intervals in device ms at each setting. All winning splits use SP16 × TP1 per stage. Parentheses give the cut. The last column is first-chunk service at the cluster winning split.

| Work | Baseline single / split | Cluster single / split | Staged single / split | Balanced single / split | Cluster first |
|---|---:|---:|---:|---:|---:|
| 5120 S | TP2 25.57 / 24.71 (10) | TP1 40.88 / 36.67 (10) | TP1 39.46 / 35.27 (10) | TP1 37.69 / 33.48 (10) | 71.49 |
| 5120 L | TP2 37.10 / 35.93 (10) | TP1 57.42 / 55.17 (10) | TP1 57.15 / 54.93 (10) | TP1 54.25 / 52.00 (10) | 100.96 |
| 4×2048 S | TP1 32.87 / 32.41 (10) | TP1 53.22 / 50.70 (10) | TP1 50.94 / 48.54 (10) | TP1 48.72 / 46.21 (10) | 97.72 |
| 4×2048 L | TP1 48.12 / 48.37 (8) | TP1 77.50 / 83.91 (10) | TP1 77.08 / 83.54 (10) | TP1 72.89 / 78.61 (8) | 145.37 |

Held retains the cluster winning splits and restores TP2's lead among single stages for 5120. At packed L, cluster cut 8 spends 82.05 ms on stage B plus 2.10 ms handoff. Cut 10 spends 71.22 ms on stage A plus 12.69 ms handoff including forwarded history. Just 0.24 ms more relative cost flips that order. Balancing helps cut 8's 12-layer critical stage more than cut 10's ten layers. Both cuts trail single-stage TP1 here. At 5120 S an extra 4.21 ms of split overhead would erase the cluster interval advantage.

## Historical check on the 41 calls only

Use the [WD.4 extracts and provenance](residuals.md) at survey pin `554541d6bae`. Select ordinary steady 4×2k rows by layer and operation as above (`sparse_sdpa`, `ring_indexer_score`, `routed_experts_combine`). Each occurs once per selected layer. Sum field six, the per-row median device interval on each run's ladder-selected chip. For DJ theory sum the maximum bound per row from the adjacent `RA.1_roofline.py` function `roofline(section, op, shape, prefix, cores)`. For our estimates sum the DJ placement's `cohort_ms`. These sums cannot establish elapsed critical-path time or warm-up behavior.

| History | RA.1 / RA.3 ms | Estimate | ms | Signed error vs RA.1 / RA.3 ms |
|---|---:|---|---:|---:|
| S | 31.135 / 31.216 | DJ theory | 13.943 | −17.192 / −17.273 |
| S | | Baseline | 11.885 | −19.251 / −19.331 |
| S | | Cluster | 32.232 | +1.097 / +1.016 |
| S | | Staged | 29.955 | −1.180 / −1.261 |
| L | 42.635 / 42.332 | DJ theory | 18.561 | −24.074 / −23.771 |
| L | | Baseline | 16.118 | −26.517 / −26.214 |
| L | | Cluster | 45.506 | +2.872 / +3.175 |
| L | | Staged | 45.083 | +2.449 / +2.752 |

Errors use unrounded values. The newer probes use different inputs, revisions or chip reductions. In particular MB.1 overpredicts long-history RA.1 routed time by 1.65 ms. Agreement on the sum leaves substantial transfer risk, especially at EP16 and for 5120. [Attention](attention.md) and [experts](experts.md) detail the resource bounds and historical single-request checks. No alternate layout was measured. The discriminating test is a matched TP1/TP2 run with identical picks, routes and staging, checking output and cache equivalence, slowest-chip SDPA and exposed gather/reduction time. Measure both stages together before relying on the narrow cut margin.
