# Server validation on 6b99aafd2d2

Snapshot 20261227-130516-6b99aafd2d2. 22 passed in 388.93s. Request-only thinking disable on the parameter tests. All other phases used thinking by default.

| Phase | Seconds | Host steps | Steps | Host fraction |
|---|---:|---:|---:|---:|
| chat | 0.966 | 0 | 119 | 0.000% |
| point | 4.653 | 0 | 762 | 0.000% |
| cache | 4.104 | 0 | 213 | 0.000% |
| packed | 8.560 | 0 | 870 | 0.000% |
| mixed | 57.499 | 0 | 2185 | 0.000% |
| api | 389.571 | 8890 | 13422 | 66.235% |
| probe | 262.912 | 0 | 37491 | 0.000% |

| Parameter test | Result |
|---|---:|
| `test_n[2]` | passed |
| `test_n[3]` | passed |
| `test_max_tokens[5]` | passed |
| `test_max_tokens[10]` | passed |
| `test_stop[stop_seq0]` | passed |
| `test_stop[stop_seq1]` | passed |
| `test_seed_reproducibility` | passed |
| `test_coherence_verbatim_echo` | passed |
| `test_non_uniform_seeding` | passed |
| `test_logprobs` | passed |
| `test_determinism_parameters[temperature-0.0]` | passed |
| `test_determinism_parameters[top_k-1]` | passed |
| `test_determinism_parameters[top_p-0.01]` | passed |
| `test_penalties[presence_penalty-1.2-repeat_trap-messages0]` | passed |
| `test_penalties[presence_penalty-1.2-natural_repetition-messages1]` | passed |
| `test_penalties[presence_penalty-1.2-semantic_repetition-messages2]` | passed |
| `test_penalties[frequency_penalty-1.2-repeat_trap-messages0]` | passed |
| `test_penalties[frequency_penalty-1.2-natural_repetition-messages1]` | passed |
| `test_penalties[frequency_penalty-1.2-semantic_repetition-messages2]` | passed |
| `test_penalties[repetition_penalty-1.5-repeat_trap-messages0]` | passed |
| `test_penalties[repetition_penalty-1.5-natural_repetition-messages1]` | passed |
| `test_penalties[repetition_penalty-1.5-semantic_repetition-messages2]` | passed |

| t/s/user | TTFT ms | Adapter ms | Client less adapter ms | Queue ms | Engine prefill ms | Engine decode ms |
|---|---:|---:|---:|---:|---:|---:|
| 188.8050 | 56.0031 | 47.0365 | 8.9665 | 0.0429 | 49.5436 | 672.9741 |

point, 20261227-130516-6b99aafd2d2. Host sampling 0/635 steps excluding warmup. Preemptions 0.

128/128 COMPLETE, 54.41% of tier throughput ceiling and 50.34% inverse latency ratio.

| Offered wave | TTFT ms | Min ms | Max ms | t/s/user | Min t/s | Total t/s | Active total t/s | Peak live | Host steps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 128x128 | 56.003 | 52.739 | 58.463 | 188.805 | 186.723 | 188.805 | 188.805 | 1 | 0/635 |

Total includes idle intervals between decode streams. Active total excludes those intervals. The 128/128 row pools five independent requests and their individual decode durations.

| Offered wave | vLLM TTFT ms | Extra to client ms | vLLM decode ms | HTTP decode ms | vLLM t/s/user | Total incl. prefill t/s | Coalesced IDs |
|---|---:|---:|---:|---:|---:|---:|---:|
| 128x128 | 51.409 | 4.594 | 672.974 | 672.652 | 188.715 | 175.666 | 0 |

vLLM times are request means from the server histograms. Its per-user rate divides all inter-token intervals by summed request decode time. Total including prefill uses all output tokens and elapsed client wall time. Coalesced IDs share a receive timestamp with a previous ID on the same stream. Delayed delivery of early tokens can shorten the observed client decode interval and inflate rates based on it. A dash indicates no measurable interval.

128/128 weight floor assumes all experts pending the measured route replay.

| Single client | Weight ms | FPU ms | Step floor ms | TTFT floor ms | TTFT share | Decode share |
|---|---:|---:|---:|---:|---:|---:|
| 128x128 | 31.623 | 1.304 | 3.280 | 34.902 | 62.32% | 61.92% |

| Traffic | Steps | Dispatched IDs | Extra | Mean prefix | Experts/layer | Mean DRAM ms | Peak total t/s | Active share |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 128x128 | 127 | 127 | 0 | 191.000 | 6.000 | 3.280 | 304.840 | 62.11% |
| 128x128 | 127 | 127 | 0 | 191.000 | 6.000 | 3.280 | 304.840 | 62.16% |
| 128x128 | 127 | 127 | 0 | 191.000 | 6.000 | 3.280 | 304.840 | 61.25% |
| 128x128 | 127 | 127 | 0 | 191.000 | 6.000 | 3.280 | 304.840 | 62.14% |
| 128x128 | 127 | 127 | 0 | 191.000 | 6.000 | 3.280 | 304.840 | 62.02% |

| Mixed arrivals | Original t/s/user | Total t/s | Slowest | Still active | Minimum during prefill | Queue to first finish s | Remainder s | Incoming TTFT s | Incoming t/s | Host steps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| mixed | 47.467 | 744.280 | 47.444 | 15 | 11.498 | 21.051 | 6.780 | 27.831 | 175.432 | 0/1156 |
| mixed-stagger | 37.094 | 563.759 | 36.520 | 15 | 10.752 | 10.178 | 8.742 | 18.920 | 42.655 | 0/1029 |
