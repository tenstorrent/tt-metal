# Earlier performance checkpoints through 18 December

## HTTP speed checkpoints

Computed by report_served.py from raw client timings and counted scheduler steps. Total decode/s uses all delivered tokens after first responses, divided by elapsed time from first to last response token. Output/s incl. TTFT divides all generated tokens by the entire request interval. At B1 the TTFT floor adds one decode to the larger of prompt matmul time and one weight pass. The 128-token counts were replayed on 1797587742, and both prompt hashes and counts were checked against the two timed inputs. The earlier batched checkpoint records expert IDs in the timed trace itself. Recheck both on the release setup. All times in the table are milliseconds.

### HTTP job 1797622135-12c1e392b8

| Users | Input | Output | Runs | TTFT ms | Floor ms | Share | Step ms | DRAM ms | Share | Tokens/s/user | Total decode/s | Output/s incl. TTFT | Host steps | Host first tokens |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 128 | 3 | 66.239 | 29.606 | 44.70% | 6.6476 | 4.5315 | 68.17% | 150.431 | 150.432 | 140.568 | 0/381 | 0/3 |
| 1 | 2048 | 128 | 3 | 273.877 | 45.930 | 16.77% | 6.7994 | 4.5704 | 67.22% | 147.073 | 147.073 | 112.526 | 0/381 | 0/3 |
| 1 | 4096 | 128 | 3 | 505.994 | 83.601 | 16.52% | 6.8084 | 4.5786 | 67.25% | 146.877 | 146.878 | 93.377 | 0/381 | 0/3 |
| 1 | 8192 | 128 | 3 | 1031.324 | 163.342 | 15.84% | 7.1375 | 4.5949 | 64.38% | 140.106 | 140.397 | 66.080 | 0/381 | 0/3 |
| 1 | 32768 | 128 | 1 | 4308.311 | 646.538 | 15.01% | 7.0358 | 4.6932 | 66.71% | 142.131 | 142.131 | 24.606 | 0/127 | 0/1 |
| 16 | 128 | 128 | 3 | 431.264 | 19.515 | 4.52% | 22.3588 | 14.0321 | 62.76% | 44.725 | 714.443 | 625.726 | 0/381 | 0/48 |
| 16 | 4096 | 128 | 1 | 4404.587 | 670.730 | 15.23% | 52.1731 | 13.3930 | 25.67% | 19.167 | 192.722 | 184.645 | 0/134 | 0/16 |
| 16 | 32768 | 128 | 1 | 37451.882 | 5449.892 | 14.55% | 279.3218 | 12.4637 | 4.46% | 3.580 | 29.460 | 27.902 | 0/187 | 0/16 |

T128 expert unions across layers were 6680, 6449, 6480.
The 128/128 point meets **COMPLETE**, with 79.98% of the BF16 decode ceiling (188.095 tokens/s) and 0.779× its TTFT ceiling (84.993 ms).
T2048 expert unions across layers were 11448, 11465, 11542.
Batched TTFT uses a relaxed FPU bound for mean completion, single-prompt work times (users + 1)/2 less mean arrival skew, with a minimum of one prompt. Batched DRAM time weights measured step floors by active users in 1797622135-12c1e392b8.
Preemptions 0, recomputed prompt tokens 0.

### HTTP job 1797616973-0d7790cadf

| Users | Input | Output | Runs | TTFT ms | Floor ms | Share | Step ms | DRAM ms | Share | Tokens/s/user | Total decode/s | Output/s incl. TTFT | Host steps | Host first tokens |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 128 | 2 | 76.037 | 31.033 | 40.81% | 7.2700 | 5.2563 | 72.30% | 137.552 | 137.552 | 128.074 | 0/254 | 0/2 |
| 1 | 4096 | 128 | 2 | 508.919 | 84.325 | 16.57% | 7.4370 | 5.3034 | 71.31% | 134.463 | 134.463 | 88.056 | 0/254 | 0/2 |
| 1 | 32768 | 128 | 2 | 4327.196 | 647.263 | 14.96% | 7.6547 | 5.4181 | 70.78% | 130.638 | 130.638 | 24.153 | 0/254 | 0/2 |

T128 expert unions across layers were 6676, 6467.
The 128/128 point meets **COMPLETE**, with 73.13% of the BF16 decode ceiling (188.095 tokens/s) and 0.895× its TTFT ceiling (84.993 ms).
Preemptions 0, recomputed prompt tokens 0.

### HTTP job 1797599793-508e335423

| Users | Input | Output | Runs | TTFT ms | Floor ms | Share | Step ms | DRAM ms | Share | Tokens/s/user | Total decode/s | Output/s incl. TTFT | Host steps | Host first tokens |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 128 | 2 | 68.321 | 31.033 | 45.42% | 7.6020 | 5.2563 | 69.14% | 131.544 | 131.544 | 123.807 | 0/254 | 0/2 |
| 1 | 4096 | 128 | 2 | 555.733 | 84.325 | 15.17% | 7.8110 | 5.3034 | 67.90% | 128.024 | 128.024 | 82.697 | 0/254 | 0/2 |
| 1 | 32768 | 128 | 2 | 4765.529 | 647.263 | 13.58% | 8.0497 | 5.4181 | 67.31% | 124.229 | 124.229 | 22.115 | 0/254 | 0/2 |

T128 expert unions across layers were 6676, 6467.
The 128/128 point meets **COMPLETE**, with 69.93% of the BF16 decode ceiling (188.095 tokens/s) and 0.804× its TTFT ceiling (84.993 ms).
Preemptions 0, recomputed prompt tokens 0.

### HTTP job 1797594523-5aba3076d0

| Users | Input | Output | Runs | TTFT ms | Floor ms | Share | Step ms | DRAM ms | Share | Tokens/s/user | Total decode/s | Output/s incl. TTFT | Host steps | Host first tokens |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 128 | 128 | 1 | 108.460 | 3.552 | 3.28% | 10.4198 | 6.1077 | 58.62% | 95.971 | 187.039 | 178.771 | 0/127 | 0/2 |
| 4 | 128 | 128 | 1 | 185.325 | 5.991 | 3.23% | 12.9752 | 7.7015 | 59.36% | 77.070 | 288.782 | 279.251 | 0/127 | 0/4 |
| 8 | 128 | 128 | 1 | 337.835 | 10.717 | 3.17% | 16.6361 | 10.4659 | 62.91% | 60.110 | 427.809 | 417.733 | 0/127 | 0/8 |
| 16 | 128 | 128 | 1 | 622.807 | 17.103 | 2.75% | 23.4491 | 14.6657 | 62.54% | 42.646 | 576.532 | 567.977 | 0/127 | 0/16 |

Batched TTFT uses a relaxed FPU bound for mean completion, single-prompt work times (users + 1)/2 less mean arrival skew, with a minimum of one prompt. Batched DRAM time weights measured step floors by active users in 1797594523-5aba3076d0.
Preemptions 0, recomputed prompt tokens 0.


## Stage timing checkpoint

The two 1M batch targets coincide at B1 under the capacity substitution in the speed skill. At 1,048,576 tokens, 8 replicated DSA layers × (544 bytes of K/V plus 256 bytes of index keys) require 6.25 GiB per chip per sequence before guard pages. Job 1797600720 had 343,058,432 bytes left at B1. Two independent users need an additional 6.25 GiB. Neither B16 nor B2 fits this pool. The 1M decode benchmark uses additional guard rows to loop the final position without overwriting existing KV. The head in 1797618726 uses BFP8_B. XOR page order keeps each position associated with the same values. The newer cold prompt used BF16 KV (10 GiB per sequence before guard rows), 896-byte expert tiles, 24 BFP8_B shared input projections and four BF16, mixed GDP with shadow V, XOR allocation and a striped scan. Uninterrupted final logits match synchronized replay exactly. The latter adds 3.564 s in aggregate. DSA took 155.371 s against an 8.952 s FPU floor. The additional seven matmuls per GDP token, counted from e2c5a7fc869, add 0.152 s to the 1M FPU floor. Historical tables below retain their original convention. Shorter prompt points use BF16 KV.

The samples here use independent checkpoints. B1 and B16 decode at 4096 and 32768 use 24 shared W1 matrices in BFP8_B and 4 in BF16, mixed GDP with protected V and 896-byte split routed tiles. Only B1 uses retained wide and expert residuals. B16 uses GDP schedule 97 with six buffers and state VC5. Utilization is lower than at 1088 bytes despite shorter steps because compulsory reads fell more than wall time. The 1M decode checkpoint uses compact KV, XOR allocation, key network 4 and 1088-byte routed tiles. Prompt job 1797617933 uses 896-byte split tiles with two fidelity passes per plane, even lanes and BF16 KV. Stage tables include signed residuals from the separate probes.

## 1797624368-7588dda86d

DRAM floors count actual expert unions. Layer durations are start-to-start on a separate replay, followed by isolated embedding and head probes. The signed difference includes measurement variation and sampling on feedback steps if no isolated sampler timing was recorded.

### forward B1 C32768, 10.00 experts per layer

| Stage | Floor (ms) | Measured (ms) | Gap (ms) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000012 | 0.006976 | +0.006964 | 0.17% |
| GDP | 1.355965 | 2.249465 | +0.893500 | 60.28% |
| DSA | 0.471704 | 0.984016 | +0.512312 | 47.94% |
| Dense | 0.294960 | 0.362554 | +0.067594 | 81.36% |
| MoE | 1.991524 | 2.675258 | +0.683734 | 74.44% |
| Head | 0.417804 | 0.522533 | +0.104729 | 79.96% |
| Unassigned difference | 0.000000 | 0.019598 | +0.019598 | — |
| Uninterrupted | 4.531969 | 6.820400 | +2.288431 | 66.45% |

### feedback B1 C32768, 10.00 experts per layer

| Stage | Floor (ms) | Measured (ms) | Gap (ms) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000012 | 0.006976 | +0.006964 | 0.17% |
| GDP | 1.355965 | 2.249879 | +0.893914 | 60.27% |
| DSA | 0.471704 | 0.985722 | +0.514018 | 47.85% |
| Dense | 0.294960 | 0.362391 | +0.067431 | 81.39% |
| MoE | 1.991524 | 2.675458 | +0.683934 | 74.44% |
| Head | 0.417804 | 0.522533 | +0.104729 | 79.96% |
| Isolated sampling | 0.000000 | 0.040015 | +0.040015 | — |
| Unassigned difference | 0.000000 | -0.003375 | -0.003375 | — |
| Uninterrupted | 4.531969 | 6.839600 | +2.307631 | 66.26% |

### forward B1 C4096, 10.00 experts per layer

| Stage | Floor (ms) | Measured (ms) | Gap (ms) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000012 | 0.006976 | +0.006964 | 0.17% |
| GDP | 1.355965 | 2.250089 | +0.894124 | 60.26% |
| DSA | 0.357016 | 0.770871 | +0.413855 | 46.31% |
| Dense | 0.294960 | 0.362836 | +0.067876 | 81.29% |
| MoE | 1.991524 | 2.676739 | +0.685215 | 74.40% |
| Head | 0.417804 | 0.522533 | +0.104729 | 79.96% |
| Unassigned difference | 0.000000 | 0.011056 | +0.011056 | — |
| Uninterrupted | 4.417281 | 6.601100 | +2.183819 | 66.92% |

### feedback B1 C4096, 10.00 experts per layer

| Stage | Floor (ms) | Measured (ms) | Gap (ms) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000012 | 0.006976 | +0.006964 | 0.17% |
| GDP | 1.355965 | 2.249763 | +0.893798 | 60.27% |
| DSA | 0.357016 | 0.771221 | +0.414205 | 46.29% |
| Dense | 0.294960 | 0.362369 | +0.067409 | 81.40% |
| MoE | 1.991524 | 2.676355 | +0.684831 | 74.41% |
| Head | 0.417804 | 0.522533 | +0.104729 | 79.96% |
| Isolated sampling | 0.000000 | 0.040015 | +0.040015 | — |
| Unassigned difference | 0.000000 | 0.004668 | +0.004668 | — |
| Uninterrupted | 4.417281 | 6.633900 | +2.216619 | 66.59% |

## 1797624473-7588dda86d

DRAM floors count actual expert unions. Layer durations are start-to-start on a separate replay, followed by isolated embedding and head probes. The signed difference includes measurement variation and sampling on feedback steps if no isolated sampler timing was recorded.

### forward B16 C32768, 62.63 experts per layer

| Stage | Floor (ms) | Measured (ms) | Gap (ms) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000192 | 0.015112 | +0.014920 | 1.27% |
| GDP | 1.564045 | 3.578510 | +2.014465 | 43.71% |
| DSA | 0.963176 | 2.488164 | +1.524988 | 38.71% |
| Dense | 0.294960 | 0.479412 | +0.184452 | 61.53% |
| MoE | 5.952830 | 13.607187 | +7.654357 | 43.75% |
| Head | 0.417804 | 0.605312 | +0.187508 | 69.02% |
| Unassigned difference | 0.000000 | 0.135902 | +0.135902 | — |
| Uninterrupted | 9.193007 | 20.909600 | +11.716593 | 43.97% |

### feedback B16 C32768, 120.79 experts per layer

| Stage | Floor (ms) | Measured (ms) | Gap (ms) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000192 | 0.015112 | +0.014920 | 1.27% |
| GDP | 1.564045 | 3.579098 | +2.015053 | 43.70% |
| DSA | 0.963176 | 2.488435 | +1.525259 | 38.71% |
| Dense | 0.294960 | 0.479346 | +0.184386 | 61.53% |
| MoE | 10.329767 | 16.103546 | +5.773779 | 64.15% |
| Head | 0.417804 | 0.605312 | +0.187508 | 69.02% |
| Isolated sampling | 0.000000 | 0.189681 | +0.189681 | — |
| Unassigned difference | 0.000000 | 0.091969 | +0.091969 | — |
| Uninterrupted | 13.569944 | 23.552500 | +9.982556 | 57.62% |

### forward B16 C4096, 61.46 experts per layer

| Stage | Floor (ms) | Measured (ms) | Gap (ms) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000192 | 0.015112 | +0.014920 | 1.27% |
| GDP | 1.564045 | 3.578551 | +2.014506 | 43.71% |
| DSA | 0.504424 | 1.656610 | +1.152186 | 30.45% |
| Dense | 0.294960 | 0.479463 | +0.184503 | 61.52% |
| MoE | 5.864462 | 13.586388 | +7.721926 | 43.16% |
| Head | 0.417804 | 0.605312 | +0.187508 | 69.02% |
| Unassigned difference | 0.000000 | 0.076065 | +0.076065 | — |
| Uninterrupted | 8.645887 | 19.997500 | +11.351613 | 43.23% |

### feedback B16 C4096, 117.89 experts per layer

| Stage | Floor (ms) | Measured (ms) | Gap (ms) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000192 | 0.015112 | +0.014920 | 1.27% |
| GDP | 1.564045 | 3.579273 | +2.015228 | 43.70% |
| DSA | 0.504424 | 1.656848 | +1.152424 | 30.44% |
| Dense | 0.294960 | 0.479564 | +0.184604 | 61.51% |
| MoE | 10.111569 | 15.840888 | +5.729319 | 63.83% |
| Head | 0.417804 | 0.605312 | +0.187508 | 69.02% |
| Isolated sampling | 0.000000 | 0.189681 | +0.189681 | — |
| Unassigned difference | 0.000000 | 0.276321 | +0.276321 | — |
| Uninterrupted | 12.892994 | 22.643000 | +9.750006 | 56.94% |

## 1797622382-983d1b067a

DRAM floors count actual expert unions. Layer durations are start-to-start on a separate replay, followed by isolated embedding and head probes. The signed difference includes measurement variation and sampling on feedback steps if no isolated sampler timing was recorded.

### forward B1 C1048576, 10.00 experts per layer

| Stage | Floor (ms) | Measured (ms) | Gap (ms) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000012 | 0.007151 | +0.007139 | 0.17% |
| GDP | 1.942562 | 2.757853 | +0.815291 | 70.44% |
| DSA | 1.373855 | 2.632488 | +1.258633 | 52.19% |
| Dense | 0.294960 | 0.369473 | +0.074513 | 79.83% |
| MoE | 2.291044 | 2.933431 | +0.642387 | 78.10% |
| Head | 0.417804 | 0.521617 | +0.103813 | 80.10% |
| Unassigned difference | 0.000000 | 0.030187 | +0.030187 | — |
| Uninterrupted | 6.320237 | 9.252200 | +2.931963 | 68.31% |

### feedback B1 C1048576, 10.00 experts per layer

| Stage | Floor (ms) | Measured (ms) | Gap (ms) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000012 | 0.007151 | +0.007139 | 0.17% |
| GDP | 1.942562 | 2.759485 | +0.816923 | 70.40% |
| DSA | 1.373855 | 2.655704 | +1.281849 | 51.73% |
| Dense | 0.294960 | 0.368377 | +0.073417 | 80.07% |
| MoE | 2.291044 | 2.935242 | +0.644198 | 78.05% |
| Head | 0.417804 | 0.521617 | +0.103813 | 80.10% |
| Isolated sampling | 0.000000 | 0.040646 | +0.040646 | — |
| Unassigned difference | 0.000000 | 0.007878 | +0.007878 | — |
| Uninterrupted | 6.320237 | 9.296100 | +2.975863 | 67.99% |

## 1797617933-e531c02ea8

FPU floors use useful matmul work. Synchronized stage timings include host waits absent from uninterrupted prompt measurements.

### Cold prompt 128

| Stage | Floor (s) | Measured (s) | Gap (s) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000000 | 0.000131 | +0.000131 | — |
| GDP | 0.000830 | 0.015626 | +0.014796 | 5.31% |
| DSA | 0.000134 | 0.003180 | +0.003045 | 4.23% |
| Dense | 0.000127 | 0.001731 | +0.001604 | 7.34% |
| MoE | 0.001335 | 0.042262 | +0.040927 | 3.16% |
| Head | 0.000003 | 0.000530 | +0.000527 | 0.50% |
| Unassigned difference | 0.000000 | -0.005972 | -0.005972 | — |
| Uninterrupted | 0.002429 | 0.057487 | +0.055058 | 4.22% |

### Cold prompt 4096

| Stage | Floor (s) | Measured (s) | Gap (s) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000000 | 0.001996 | +0.001996 | — |
| GDP | 0.026564 | 0.128403 | +0.101839 | 20.69% |
| DSA | 0.005683 | 0.075473 | +0.069790 | 7.53% |
| Dense | 0.004067 | 0.016424 | +0.012357 | 24.76% |
| MoE | 0.042706 | 0.274079 | +0.231373 | 15.58% |
| Head | 0.000003 | 0.000604 | +0.000602 | 0.44% |
| Unassigned difference | 0.000000 | -0.007962 | -0.007962 | — |
| Uninterrupted | 0.079022 | 0.489017 | +0.409995 | 16.16% |

### Cold prompt 32768

| Stage | Floor (s) | Measured (s) | Gap (s) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000000 | 0.017427 | +0.017427 | — |
| GDP | 0.212511 | 1.039195 | +0.826683 | 20.45% |
| DSA | 0.055148 | 0.925457 | +0.870309 | 5.96% |
| Dense | 0.032538 | 0.129857 | +0.097320 | 25.06% |
| MoE | 0.341645 | 2.215756 | +1.874111 | 15.42% |
| Head | 0.000003 | 0.000580 | +0.000577 | 0.46% |
| Unassigned difference | 0.000000 | -0.102146 | -0.102146 | — |
| Uninterrupted | 0.641845 | 4.226126 | +3.584282 | 15.19% |

### Extension from a cached prefix

The two DRAM times assume maximum and minimum overlap among previously cached KV rows used by the new queries. Both include one read of the prefix index keys and the recorded expert unions. The utilization column uses the larger of the FPU and lower DRAM floors. Times are milliseconds. At maximum context the last legal full window is used.

| Prefix | New | Expert reads | FPU | DRAM min | DRAM disjoint | Measured | Utilization |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4096 | 128 | 6643 | 2.491 | 22.247 | 22.280 | 63.991 | 34.77% |
| 4096 | 512 | 9506 | 9.956 | 29.948 | 29.981 | 110.946 | 26.99% |
| 4096 | 2048 | 11966 | 39.837 | 36.579 | 36.611 | 278.433 | 14.31% |
| 4096 | 4096 | 12586 | 79.728 | 38.270 | 38.303 | 508.715 | 15.67% |
| 32768 | 128 | 6920 | 2.540 | 23.107 | 23.598 | 71.826 | 32.17% |
| 32768 | 512 | 10350 | 10.154 | 32.331 | 32.823 | 138.258 | 23.38% |
| 32768 | 2048 | 12027 | 40.628 | 36.857 | 37.349 | 375.970 | 10.81% |
| 32768 | 4096 | 12615 | 81.310 | 38.462 | 38.954 | 699.187 | 11.63% |

## 1797633366-981fae0e81

FPU floors use useful matmul work. Synchronized stage timings include host waits absent from uninterrupted prompt measurements.

### Cold prompt 1048576

| Stage | Floor (s) | Measured (s) | Gap (s) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000000 | 0.529335 | +0.529335 | — |
| GDP | 6.800365 | 32.784177 | +25.983812 | 20.74% |
| DSA | 8.952347 | 155.370745 | +146.418398 | 5.76% |
| Dense | 1.041204 | 4.165629 | +3.124425 | 25.00% |
| MoE | 10.932644 | 70.865791 | +59.933147 | 15.43% |
| Head | 0.000003 | 0.000576 | +0.000574 | 0.46% |
| Unassigned difference | 0.000000 | -3.563506 | -3.563506 | — |
| Uninterrupted | 27.726562 | 260.152749 | +232.426186 | 10.66% |

### Extension from a cached prefix

The two DRAM times assume maximum and minimum overlap among previously cached KV rows used by the new queries. Both include one read of the prefix index keys and the recorded expert unions. The utilization column uses the larger of the FPU and lower DRAM floors. Times are milliseconds. At maximum context the last legal full window is used.

| Prefix | New | Expert reads | FPU | DRAM min | DRAM disjoint | Measured | Utilization |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1044480 | 128 | 6515 | 4.284 | 25.478 | 29.640 | 207.274 | 12.29% |
| 1044480 | 512 | 8779 | 17.130 | 31.695 | 48.374 | 190.909 | 16.60% |
| 1044480 | 2048 | 11141 | 68.533 | 38.062 | 54.741 | 622.402 | 11.01% |
| 1044480 | 4096 | 12558 | 137.121 | 41.896 | 58.575 | 1212.197 | 11.31% |
### Million-token prompt 1797633366-981fae0e81 versus 1797600720-3a7444a89e

Each row is an independent difference between cumulative timestamps. Wall and DSA are from separate passes. Durations in seconds.

| End position | Previous wall | Wall | Previous DSA | DSA | DSA FPU floor | DSA utilization | MoE | GDP |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 131072 | 29.019 | 23.353 | 12.183 | 10.311 | 0.309 | 2.99% | 8.847 | 4.093 |
| 262144 | 37.487 | 29.050 | 20.711 | 15.987 | 0.541 | 3.38% | 8.850 | 4.091 |
| 393216 | 43.116 | 30.379 | 26.317 | 17.294 | 0.772 | 4.46% | 8.855 | 4.095 |
| 524288 | 50.220 | 32.057 | 33.440 | 18.961 | 1.003 | 5.29% | 8.852 | 4.094 |
| 655360 | 56.360 | 34.780 | 39.561 | 21.671 | 1.235 | 5.70% | 8.861 | 4.107 |
| 786432 | 59.256 | 35.805 | 42.431 | 22.678 | 1.466 | 6.47% | 8.870 | 4.105 |
| 917504 | 59.211 | 36.377 | 42.380 | 23.255 | 1.698 | 7.30% | 8.861 | 4.095 |
| 1048576 | 61.190 | 38.351 | 44.376 | 25.215 | 1.929 | 7.65% | 8.869 | 4.104 |

Previous DSA fit after 32768 with x = midpoint / 1048576 gives 14.665 + 33.541x µs/token/layer, R² 0.8790. Fitted growth accounts for 140.54 s. Reducing the slope 10% would save 14.05 s.
Current DSA fit after 32768 with x = midpoint / 1048576 gives 12.276 + 12.976x µs/token/layer, R² 0.8357. Fitted growth accounts for 54.37 s. Reducing the slope 10% would save 5.44 s.
