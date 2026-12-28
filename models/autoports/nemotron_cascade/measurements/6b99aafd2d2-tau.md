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

## Predeclared replication

The second execution used the same server, 6b99aafd2d2, and harness 91c965f6431. It sampled independently for all 20 tasks. The task IDs, order, sampling settings, number of workers, model, judges and scoring are unchanged. Worker seeds 20261246 through 20261265 are the next block of 20, with each internal simulator seed derived by the stock code. The original run stays visible. The two executions are on the same tasks and are not 40 independent questions.

Snapshot 20261228-074311-6b99aafd2d2. The server exited normally, the evaluator returned 1 on a missing reward. Reconciliation used the same incomplete-run checks as the table above. All 1,131 logged calls have exact IDs, with 563 user calls, 567 agent calls and one judge call. The audit marked three undeclared calls. The simulator produced 12 positive rewards, seven zeros, one missing. Of graded tasks, airline was 3/4, retail 5/7, telecom 4/8. Conditional on being graded, 12/19 is 63.16% with a 41.04–80.85% Wilson 95% interval. The full set of binary outcomes is bounded at 60–65%, 7.9 to 12.9 points below the card's 72.9%. The simulated user and assertion judge both ran the same Cascade model as the agent.

The first missing task retail/11 was graded positive in this replication. Here retail/29, task 8, yielded a single end-of-sequence token on agent call 131 of the reply log. The worker requires content or tool calls and kept its failure after three automatic retries. The seven calls in each of four attempts at seed 350575 matched, 1,658 generated IDs per attempt. The other empty records are 154, 188, 225. The FP32 model ranked that end token first at the same prompt, probability .7853403. No task was replaced.

Run from the model folder with the same activated environment. The clean check still rejects the replication. The review program reads the saved trial and reply files even on this exit.

```bash
export TT_METAL_TRACE_ALLOC_TRACKING=1 PYTHONFAULTHANDLER=1
export CASCADE_PROFILE_DECODE=1 CASCADE_PROFILE_PREFILL=1 CASCADE_PROFILE_PREFILL_EVENTS=1
CASCADE_TAU_REPLICATE=1 python evals/launch.py --rev 6b99aafd2d2 --harness 91c965f6431 tau
python evals/review_tau.py "$snapshot/tau"
```


| Eval | Slots | Wall s | Generated | TTFT ms | Active t/s/user | Active t/s | Wall t/s/slot | Wall t/s | Host/steps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| tau replication (incomplete) | 6 | 1468.25 | 392098 | 275.92 | 62.349 | 303.349 | 44.509 | 267.052 | 0/110158 |

Active user rate uses inter-token intervals. Active aggregate divides their count by the union of server decode intervals plus exposed gaps. Wall rates count all generated tokens including first tokens.

| Eval | Prompt | Cache hits | Submitted | Excess | Replayed | Preemptions | Prefill s | Prefill share | Idle s | Gap µs/pair |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| tau replication (incomplete) | 19019254 | 18282240 | 737014 | 0 | 0 | 0 | 197.210 | 13.326% | 41.143 | 56.280 |

Prefill share uses observed prefill and decode intervals. Idle is time outside either interval. The gap counts positive delays from a decode result becoming ready to the next submission starting, averaged over adjacent decode pairs including overlaps. Excess is submitted prompt tokens minus cache misses.

| Eval | Routed steps | Live rows | Avg KV/row | Experts/layer | Read floor ms | Step ms | DRAM | Live rows/s ceiling |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| tau replication (incomplete) | 110158 | 392075 | 15817.2 | 17.68 | 6.7251 | 11.6999 | 57.480% | 529.24 |

KV length is weighted by live rows. Expert count averages distinct routed experts per layer and step. The ceiling counts all dispatched live rows, including asynchronous steps whose output is discarded. Read floors use the loaded projection formats. Only fully observed periods get a DRAM percentage.

## Replication stop control

Use the same two replay commands as the primary study in REPORT.md with the 20261228-074311 snapshot, records 131 and 126 and device diagnostic revision d8628b8bd25. The replay at 20261228-090458 exited 0. The independent restored calls recovered all 18,612,224 cold logits exactly, including the actual sampled stop. The 131 label occurs separately in each run's log, with different tasks and different inputs.

| Record | Input | Reused | Output | FP32 first EOS probability | QB2 first EOS probability | Top-1 agreement | Mean KL | p95 KL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 131 | 5938 | 5632 | 1 | .7853403 | .7809818 | 1/1 | .0001491 | .0001491 |
| 126 | 5723 | 5504 | 141 | .0000740 | .0000682 | 140/141 | .0000657 | .0003981 |

Both implementations ranked the end token ID 11 first on 131 and ID 13 first on 126. These results point to an empty response permitted by the distribution and rejected by the stock harness. Neither trial receives an imputed reward.

## Final replication

The predeclared final trial used server 6b99aafd2d2 and harness 62aef4e82ef. The 20 worker seeds were 20261266 through 20261285 inclusive. I checked the task order against the prior trial, each worker seed against the manifest, the hashes of repeated conversations, the model IDs and the roles. Both the simulated user and the agent used the same served Cascade. The judge ran on this model too. No settings, prompts, grading or task choices were adjusted based on the first two trials.

The server exited 0, and the evaluator exited 1 because the stock simulator provided no reward on tasks 6 and 14. The results are **14 positive, four negative, two missing**. The full score is unknown, bounded by 70–80% for binary outcomes. Conditional on grading, 14/18 is 77.78% with a 54.79–91.00% Wilson 95% interval. The card reports 72.9%. Conditional results by domain were 3/4 for airline, 5/7 for retail and 6/7 for telecom. Task 19 reached the step limit for zero reward. The other graded tasks ended with a user stop. There is no complete 20-task score in any of the three trials.

There were 1,547 recorded calls with exact token IDs, 800 agent, 745 simulated user and two judge calls. The audit found one undeclared tool call. The stock evaluator classified each of these two ungraded tasks as an infrastructure error when a stop yielded no visible response. Each retry reproduced the same conversation at the same simulation seed, even where prefix reuse differed.

| Task | Role | Simulation seed | Calls per attempt | Generated per attempt | Stop records | Final reply IDs including EOS |
|---|---|---:|---:|---:|---|---:|
| 6 retail/11 | Agent | 92024 | 110 | 18349 | 282, 598, 990, 1331 | 98 |
| 14 telecom | Simulated user | 510631 | 108 | 17832 | 836, 1155, 1439, 1547 | 50 |

Use the same replication command above with `CASCADE_TAU_REPLICATE=2` and `--harness 62aef4e82ef`. This trial has snapshot 20261228-121002-6b99aafd2d2. The complete-run checker still requires a clean exit. I reconciled all raw steps in the recorded period with the engine counters and the audit's 418,139 generated IDs. The times include the failed conversations and retries.


| Eval | Slots | Wall s | Generated | TTFT ms | Active t/s/user | Active t/s | Wall t/s/slot | Wall t/s | Host/steps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Tau3 third (incomplete) | 6 | 1496.85 | 418139 | 208.58 | 61.612 | 317.798 | 46.558 | 279.346 | 0/103685 |

Active user rate uses inter-token intervals. Active aggregate divides their count by the union of server decode intervals plus exposed gaps. Wall rates count all generated tokens including first tokens.

| Eval | Prompt | Cache hits | Submitted | Excess | Replayed | Preemptions | Prefill s | Prefill share | Idle s | Gap µs/pair |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Tau3 third (incomplete) | 19097286 | 18224384 | 872902 | 0 | 0 | 0 | 234.351 | 15.191% | 19.493 | 24.989 |

Prefill share uses observed prefill and decode intervals. Idle is time outside either interval. The gap counts positive delays from a decode result becoming ready to the next submission starting, averaged over adjacent decode pairs including overlaps. Excess is submitted prompt tokens minus cache misses.

| Eval | Routed steps | Live rows | Avg KV/row | Experts/layer | Read floor ms | Step ms | DRAM | Live rows/s ceiling |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Tau3 third (incomplete) | 103685 | 418117 | 11688.1 | 19.93 | 7.1473 | 12.6428 | 56.533% | 564.21 |

KV length is weighted by live rows. Expert count averages distinct routed experts per layer and step. The ceiling counts all dispatched live rows, including asynchronous steps whose output is discarded. Read floors use the loaded projection formats. Only fully observed periods get a DRAM percentage.

### Final stop replay

Run the original replay with the 20261228-121002 snapshot, records 282 and 836, eight CPU threads, and diagnostic revision deb718cadf9. The original token IDs, same-speaker reasoning history, native rendered prompts and stop IDs were all checked. I used the first of the four instances of each response. The later attempts of record 836 reported 14,080 cached tokens, compared to the first attempt's 13,952. The generated sequence was unchanged. The 20261228-131900 device snapshot recovered the 19,398,656 logits bit for bit between cold and prefix-restored calls.

| Record | Role | Prompt | Restored | Output | FP32 final stop p | QB2 final stop p | Top-1 agreement | KL mean | KL p95 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 282 | Agent | 21135 | 20992 | 98 | .7250501 | .7245531 | 98/98 | .000004197 | .000012467 |
| 836 | User | 14165 | 13952 | 50 | .0558704 | .0503267 | 50/50 | .000021897 | .000049590 |

Every sampled ID was in both top-p sets. On 282, stop ID 11 ranked first on both paths. On 836, both ranked ID 13 ahead of 11. The simulated user sampled the second-ranked token inside the nucleus. Neither returned visible content or a tool call. The official evaluator retained the failures. This analysis assigns neither trial a reward.
