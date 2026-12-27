# GPQA Diamond performance at 6b99aafd2d2

| Eval | Slots | Wall s | Generated | TTFT ms | Active t/s/user | Active t/s | Wall t/s/slot | Wall t/s | Host/steps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| gpqa198 | 7 | 9697.75 | 3424529 | 133.73 | 51.880 | 353.904 | 50.447 | 353.126 | 0/511025 |

Active user rate uses inter-token intervals. Active aggregate divides their count by the union of server decode intervals plus exposed gaps. Wall rates count all generated tokens including first tokens.

| Eval | Prompt | Cache hits | Submitted | Excess | Replayed | Preemptions | Prefill s | Prefill share | Idle s | Gap µs/pair |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| gpqa198 | 48163 | 0 | 48163 | 0 | 0 | 0 | 17.363 | 0.179% | 5.632 | 1.502 |

Prefill share uses observed prefill and decode intervals. Idle is time outside either interval. The gap counts positive delays from a decode result becoming ready to the next submission starting, averaged over adjacent decode pairs including overlaps. Excess is submitted prompt tokens minus cache misses.

| Eval | Routed steps | Live rows | Avg KV/row | Experts/layer | Read floor ms | Step ms | DRAM | Live rows/s ceiling |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| gpqa198 | 511025 | 3424528 | 26112.2 | 31.51 | 11.4303 | 18.9343 | 60.368% | 586.28 |

KV length is weighted by live rows. Expert count averages distinct routed experts per layer and step. The ceiling counts all dispatched live rows, including asynchronous steps whose output is discarded. Read floors use the loaded projection formats. Only fully observed periods get a DRAM percentage.
