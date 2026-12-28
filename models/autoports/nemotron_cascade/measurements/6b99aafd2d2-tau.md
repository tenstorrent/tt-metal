# Tau3 traffic on 6b99aafd2d2, incomplete evaluation

The clean-run check in serving.eval_grid rejected the exit 1 snapshot. Untouched raw timing and route records cover all 20 attempted tasks including retries and task 6, which has no reward. The measurements below include that traffic. There is no complete score.

For replication, check job.log for exit 1 and the server and harness revision in run.json. Filter serving.union_report.records to the half-open period_ns in summary.json. Check accounting.json and summary.json agree on the step counts and host steps, and verify active rows and that no ready event is missing. Apply serving.union_report.describe to all these steps and report with serving.eval_grid.output.

| Eval | Slots | Wall s | Generated | TTFT ms | Active t/s/user | Active t/s | Wall t/s/slot | Wall t/s | Host/steps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| tau (incomplete) | 6 | 1368.37 | 392636 | 279.67 | 59.411 | 321.846 | 47.823 | 286.937 | 0/87757 |

Active user rate uses inter-token intervals. Active aggregate divides their count by the union of server decode intervals plus exposed gaps. Wall rates count all generated tokens including first tokens.

| Eval | Prompt | Cache hits | Submitted | Excess | Replayed | Preemptions | Prefill s | Prefill share | Idle s | Gap µs/pair |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| tau (incomplete) | 15590429 | 14836736 | 753693 | 0 | 0 | 0 | 192.443 | 13.698% | 26.446 | 49.812 |

Prefill share uses observed prefill and decode intervals. Idle is time outside either interval. The gap counts positive delays from a decode result becoming ready to the next submission starting, averaged over adjacent decode pairs including overlaps. Excess is submitted prompt tokens minus cache misses.

| Eval | Routed steps | Live rows | Avg KV/row | Experts/layer | Read floor ms | Step ms | DRAM | Live rows/s ceiling |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| tau (incomplete) | 87757 | 392619 | 14784.5 | 21.90 | 7.8437 | 13.8654 | 56.570% | 570.38 |

KV length is weighted by live rows. Expert count averages distinct routed experts per layer and step. The ceiling counts all dispatched live rows, including asynchronous steps whose output is discarded. Read floors use the loaded projection formats. Only fully observed periods get a DRAM percentage.
