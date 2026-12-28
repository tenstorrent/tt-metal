# HTTP performance on 6b99aafd2d2

Snapshot 20261227-231030-6b99aafd2d2. Matched prompts on the physical generator at 20261228-042212. Mixed-load validation at 20261227-130516.

sweep, 20261227-231030-6b99aafd2d2. Host sampling 0/7933 steps excluding warmup. Preemptions 0.

128/128 COMPLETE, 54.76% of tier throughput ceiling and 57.62% inverse latency ratio.

| Offered wave | TTFT ms | Min ms | Max ms | t/s/user | Min t/s | Total t/s | Active total t/s | Peak live | Host steps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 128x128 | 48.929 | 48.410 | 49.805 | 190.015 | 189.976 | 190.015 | 190.015 | 1 | 0/635 |
| B1-P2048 | 379.850 | 379.850 | 379.850 | 188.409 | 188.409 | 188.409 | 188.409 | 1 | 0/127 |
| B1-P4096 | 760.919 | 760.919 | 760.919 | 187.403 | 187.403 | 187.403 | 187.403 | 1 | 0/127 |
| B1-P8192 | 1541.920 | 1541.920 | 1541.920 | 184.633 | 184.633 | 184.633 | 184.633 | 1 | 0/127 |
| B1-P32768 | 6642.841 | 6642.841 | 6642.841 | 174.514 | 174.514 | 174.514 | 174.514 | 1 | 0/127 |
| B1-P131072 | 34540.922 | 34540.922 | 34540.922 | 144.541 | 144.541 | 144.541 | 144.541 | 1 | 0/127 |
| B1-P1048448-near-limit | 946269.905 | 946269.905 | 946269.905 | 33.594 | 33.594 | 33.594 | 33.594 | 1 | 0/127 |
| B1-P1048575-one-output | 990836.363 | 990836.363 | 990836.363 | — | — | — | — | 1 | 0/0 |
| B16-P128 | 339.255 | 162.709 | 537.838 | 35.841 | 34.727 | 537.672 | 537.672 | 16 | 0/133 |
| B16-P4096 | 7745.926 | 851.951 | 15010.624 | 17.668 | 12.470 | 128.538 | 128.538 | 11 | 0/307 |
| B16-P32768 | 62308.631 | 6703.056 | 117929.030 | 45.916 | 43.727 | 18.150 | 45.916 | 1 | 0/2032 |
| B16-P131072 | 303021.790 | 35019.836 | 571040.413 | 43.549 | 41.476 | 3.785 | 43.549 | 1 | 0/2032 |
| B16-P1048448-near-limit | 8388384.572 | 991617.897 | 15785226.947 | 34.311 | 33.344 | 0.137 | 34.311 | 1 | 0/2032 |

Total includes idle intervals between decode streams. Active total excludes those intervals. The 128/128 row pools five independent requests and their individual decode durations.

| Offered wave | vLLM TTFT ms | Extra to client ms | vLLM decode ms | HTTP decode ms | vLLM t/s/user | Total incl. prefill t/s | Coalesced IDs |
|---|---:|---:|---:|---:|---:|---:|---:|
| 128x128 | 47.810 | 1.119 | 668.581 | 668.368 | 189.954 | 178.448 | 0 |
| B1-P2048 | 377.341 | 2.509 | 675.619 | 674.066 | 187.976 | 121.452 | 0 |
| B1-P4096 | 757.202 | 3.717 | 680.420 | 677.684 | 186.649 | 88.975 | 0 |
| B1-P8192 | 1535.922 | 5.999 | 692.625 | 687.853 | 183.360 | 57.405 | 0 |
| B1-P32768 | 6617.409 | 25.432 | 750.512 | 727.735 | 169.218 | 17.366 | 2 |
| B1-P131072 | 34477.680 | 63.241 | 933.666 | 878.645 | 136.023 | 3.614 | 5 |
| B1-P1048448-near-limit | 945836.101 | 433.804 | 4154.593 | 3780.443 | 30.569 | 0.135 | 14 |
| B1-P1048575-one-output | 990432.747 | 403.615 | 0.000 | 0.000 | — | 0.001 | 0 |
| B16-P128 | 333.174 | 6.081 | 3543.715 | 3543.415 | 35.838 | 519.164 | 0 |
| B16-P4096 | 7738.027 | 7.900 | 7189.873 | 7187.947 | 17.664 | 122.925 | 0 |
| B16-P32768 | 62265.308 | 43.323 | 2781.831 | 2765.934 | 45.653 | 17.259 | 10 |
| B16-P131072 | 302869.506 | 152.284 | 2983.816 | 2916.225 | 42.563 | 3.581 | 36 |
| B16-P1048448-near-limit | 8387296.601 | 1087.971 | 4155.098 | 3701.442 | 30.565 | 0.130 | 257 |

vLLM times are request means from the server histograms. Its per-user rate divides all inter-token intervals by summed request decode time. Total including prefill uses all output tokens and elapsed client wall time. Coalesced IDs share a receive timestamp with a previous ID on the same stream. Delayed delivery of early tokens can shorten the observed client decode interval and inflate rates based on it. A dash indicates no measurable interval.

128/128 averaged 90.5043 routed experts per layer.

| Single client | Weight ms | FPU ms | Step floor ms | TTFT floor ms | TTFT share | Decode share |
|---|---:|---:|---:|---:|---:|---:|
| 128x128 | 22.930 | 1.304 | 3.280 | 26.209 | 53.57% | 62.32% |
| B1-P2048 | 37.683 | 20.630 | 3.303 | 40.985 | 10.79% | 62.23% |
| B1-P4096 | 37.746 | 41.900 | 3.327 | 45.228 | 5.94% | 62.35% |
| B1-P8192 | 37.872 | 86.475 | 3.376 | 89.852 | 5.83% | 62.34% |
| B1-P32768 | 38.627 | 410.865 | 3.671 | 414.537 | 6.24% | 64.07% |
| B1-P131072 | 41.650 | 2684.554 | 4.851 | 2689.405 | 7.79% | 70.12% |
| B1-P1048448-near-limit | 69.860 | 99196.463 | 15.859 | 99212.322 | 10.48% | 53.28% |
| B1-P1048575-one-output | 69.863 | 99219.419 | 15.861 | 99235.280 | 10.02% | — |

1048576 input plus 128 output exceeds the total context limit for both requested waves. The near-limit rows use 1048448 plus 128. A single output has no inter-token interval.

| Traffic | Steps | Dispatched IDs | Extra | Mean prefix | Experts/layer | Mean DRAM ms | Peak total t/s | Active share |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 128x128 | 127 | 127 | 0 | 191.000 | 6.000 | 3.280 | 304.840 | 62.32% |
| 128x128 | 127 | 127 | 0 | 191.000 | 6.000 | 3.280 | 304.840 | 62.32% |
| 128x128 | 127 | 127 | 0 | 191.000 | 6.000 | 3.280 | 304.840 | 62.32% |
| 128x128 | 127 | 127 | 0 | 191.000 | 6.000 | 3.280 | 304.840 | 62.33% |
| 128x128 | 127 | 127 | 0 | 191.000 | 6.000 | 3.280 | 304.840 | 62.37% |
| B1-P2048 | 127 | 127 | 0 | 2111.000 | 6.000 | 3.303 | 302.713 | 62.24% |
| B1-P4096 | 127 | 127 | 0 | 4159.000 | 6.000 | 3.328 | 300.478 | 62.37% |
| B1-P8192 | 127 | 127 | 0 | 8255.000 | 6.000 | 3.377 | 296.105 | 62.35% |
| B1-P32768 | 127 | 127 | 0 | 32831.000 | 6.000 | 3.672 | 272.324 | 64.08% |
| B1-P131072 | 127 | 127 | 0 | 131135.000 | 6.000 | 4.852 | 206.112 | 70.13% |
| B1-P1048448-near-limit | 127 | 127 | 0 | 1048511.000 | 6.000 | 15.860 | 63.051 | 53.28% |
| B16-P128 | 133 | 2032 | 0 | 191.000 | 43.314 | 12.313 | 1240.867 | 43.33% |
| B16-P4096 | 307 | 2032 | 0 | 4159.000 | 24.088 | 7.939 | 833.698 | 15.42% |
| B16-P32768 | 2032 | 2032 | 0 | 32831.000 | 6.000 | 3.672 | 272.324 | 16.86% |
| B16-P131072 | 2032 | 2032 | 0 | 131135.000 | 6.000 | 4.852 | 206.112 | 21.13% |
| B16-P1048448-near-limit | 2032 | 2032 | 0 | 1048511.000 | 6.000 | 15.860 | 63.051 | 54.42% |

| Mixed arrivals | Original t/s/user | Total t/s | Slowest | Still active | Minimum during prefill | Queue to first finish s | Remainder s | Incoming TTFT s | Incoming t/s | Host steps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| mixed | 47.467 | 744.280 | 47.444 | 15 | 11.498 | 21.051 | 6.780 | 27.831 | 175.432 | 0/1156 |
| mixed-stagger | 37.094 | 563.759 | 36.520 | 15 | 10.752 | 10.178 | 8.742 | 18.920 | 42.655 | 0/1029 |

## Repeating the single-user point

I ran the same prompt generator and seed on three fresh servers at 6b99aafd2d2. Each issued one warmup and five different requests with 128 input and 128 sampled output tokens, with no prefix hits and zero host sampling in the 635 timed decode steps. Throughput uses all 635 inter-token intervals, 127 per request. The output tokens can vary across runs. The dedicated full sweep above is the gate observation.

| UTC snapshot | Purpose | Client TTFT ms | t/s per user | ≤56 ms | ≥174 t/s |
|---|---|---:|---:|---|---|
| 20261227-130516 | Validation during CPU reconstruction | 56.00305 | 188.805 | Missed | Met |
| 20261227-231030 | Dedicated full sweep | 48.929 | 190.015 | Met | Met |
| 20261228-132111 | Independent repetition | 49.012 | 189.968 | Met | Met |

The dedicated run and the final repetition were within 0.084 ms TTFT and 0.048 tokens/s of one another. The simultaneous CPU work in the first measurement could explain some of the latency difference. These observations cannot isolate the effect of CPU load from other timing variation. The final warmup was 59.643 ms. The five timed first-token latencies were 49.483, 48.759, 49.387, 48.644 and 48.790 ms. The adapter mean was 46.172 ms, vLLM 47.901 ms and client 49.012 ms. The same point was COMPLETE at 54.75% of the tier throughput ceiling and 57.53% inverse latency ratio. The earlier 20261228-042212 physical timing has an exact check on the source sweep TTFT. That check rejected its use with this later observation. I then collected a [matching physical profile](6b99aafd2d2-physical.md#independent-profile-through-32768) in snapshot 20261228-133007 with the original identity check. Its 90.50435 experts per layer, 22.929775 ms prompt read floor, 3.279658 ms step floor and 26.209433 ms combined floor matched the full sweep. The repeat achieved 53.475% of this combined first-token limit.

To reproduce the repeat in the activated environment, run from the checkout root on the free allocation. Read the summary for this job alone. Use the output directory printed by the runner for D.

```bash
M=models/autoports/nemotron_cascade
export TT_METAL_TRACE_ALLOC_TRACKING=1 PYTHONFAULTHANDLER=1
export CASCADE_PROFILE_DECODE=1 CASCADE_PROFILE_PREFILL=1 CASCADE_PROFILE_PREFILL_EVENTS=1
CASCADE_POINT_SEED=1798290881678920142 CASCADE_COMPARE_GENERATOR=1 python "$M/job.py" --rev 6b99aafd2d2 --timeout 720 --idle 400 -- bash @/serving/validate.sh point
python -m models.autoports.nemotron_cascade.serving.summary "$D/point.jsonl"
```
