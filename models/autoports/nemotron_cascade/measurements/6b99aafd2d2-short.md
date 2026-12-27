# Short evaluation performance at 6b99aafd2d2

| Eval | Slots | Wall s | Generated | TTFT ms | Active t/s/user | Active t/s | Wall t/s/slot | Wall t/s | Host/steps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| gpqa10 | 7 | 453.76 | 149975 | 347.61 | 72.779 | 331.101 | 47.216 | 330.514 | 0/34694 |
| swe2 | 1 | 264.97 | 24433 | 298.82 | 174.294 | 174.094 | 92.211 | 92.211 | 0/24433 |

Active user rate uses inter-token intervals. Active aggregate divides their count by the union of server decode intervals plus exposed gaps. Wall rates count all generated tokens including first tokens.

| Eval | Prompt | Cache hits | Submitted | Excess | Replayed | Preemptions | Prefill s | Prefill share | Idle s | Gap µs/pair |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| gpqa10 | 1959 | 0 | 1959 | 0 | 0 | 0 | 0.770 | 0.170% | 0.095 | 0.861 |
| swe2 | 2271602 | 2185984 | 85618 | 0 | 0 | 0 | 21.749 | 13.465% | 103.441 | 2.731 |

Prefill share uses observed prefill and decode intervals. Idle is time outside either interval. The gap counts positive delays from a decode result becoming ready to the next submission starting, averaged over adjacent decode pairs including overlaps. Excess is submitted prompt tokens minus cache misses.

| Eval | Routed steps | Live rows | Avg KV/row | Experts/layer | Read floor ms | Step ms | DRAM | Live rows/s ceiling |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| gpqa10 | 34694 | 149975 | 14518.2 | 21.89 | 7.7963 | 13.0550 | 59.719% | 554.47 |
| swe2 | 24433 | 24433 | 27558.8 | 6.00 | 3.6088 | 5.7236 | 63.052% | 277.10 |

KV length is weighted by live rows. Expert count averages distinct routed experts per layer and step. The ceiling counts all dispatched live rows, including asynchronous steps whose output is discarded. Read floors use the loaded projection formats. Only fully observed periods get a DRAM percentage.

The independent response and SWE patch audits are in [the evaluation record](../evals/README.md).
