# Terminal-Bench 2.1 performance at 6b99aafd2d2

| Eval | Slots | Wall s | Generated | TTFT ms | Active t/s/user | Active t/s | Wall t/s/slot | Wall t/s | Host/steps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| terminal | 1 | 8314.22 | 839379 | 951.12 | 146.093 | 146.092 | 100.957 | 100.957 | 0/847850 |

Active user rate uses inter-token intervals. Active aggregate divides their count by the union of server decode intervals plus exposed gaps. Wall rates count all generated tokens including first tokens.

| Eval | Prompt | Cache hits | Submitted | Excess | Replayed | Preemptions | Prefill s | Prefill share | Idle s | Gap µs/pair |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| terminal | 49045565 | None | 1257262 | None | 0 | 0 | 410.610 | 6.612% | 2104.187 | 0.501 |

Prefill share uses observed prefill and decode intervals. Idle is time outside either interval. The gap counts positive delays from a decode result becoming ready to the next submission starting, averaged over adjacent decode pairs including overlaps. Excess is submitted prompt tokens minus cache misses.

| Eval | Routed steps | Live rows | Avg KV/row | Experts/layer | Read floor ms | Step ms | DRAM | Live rows/s ceiling |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| terminal | 847850 | 847850 | 103556.0 | 6.00 | 4.5208 | 6.8406 | 66.087% | 221.20 |

KV length is weighted by live rows. Expert count averages distinct routed experts per layer and step. The ceiling counts all dispatched live rows, including asynchronous steps whose output is discarded. Read floors use the loaded projection formats. Only fully observed periods get a DRAM percentage.

Three client disconnects during timed-out tasks prevent exact cache-hit accounting over all calls. The generated total reflects completed client replies. Server generation reached 847,847 tokens, including 8,468 without final client usage records.
