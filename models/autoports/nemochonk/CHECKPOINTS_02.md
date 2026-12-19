# Earlier accuracy and speed measurements through 01:17 UTC on 19 December

The first run used BF16 KV at 16 slots with a 73728 context limit. The second used the single-user compressed million-token pool. Both enter through the serving adapter. Rows marked pass cover complete windows, with the first 128 tokens admitted as a prompt in the second short run. Per-window limits are mean KL 0.003, p95 0.01 and agreement at least 97% short or 96% long. Smaller slices show local variation, including excursions above the window limits. Only tool output is excluded. Scores recomputed from saved logits by report_accuracy.py.

### 1797596661-82db202254

| Corpus | Position bucket | Scored | KL mean | KL p95 | Top 1 | Gate |
|---|---|---:|---:|---:|---:|---|
| short | all from 0 | 482 | 0.0023237 | 0.0051837 | 98.76% | pass |
| short | 0–127 | 128 | 0.0024201 | 0.0087100 | 97.66% |  |
| short | 128–255 | 105 | 0.0060345 | 0.0136902 | 100.00% |  |
| short | 256–383 | 121 | 0.0011001 | 0.0047096 | 98.35% |  |
| short | 384–511 | 128 | 0.0003399 | 0.0014061 | 99.22% |  |
| short | all from 128 | 354 | 0.0012350 | 0.0045531 | 98.59% | pass |
| short | 128–255 | 105 | 0.0017062 | 0.0048341 | 98.10% |  |
| short | 256–383 | 121 | 0.0012720 | 0.0045926 | 97.52% |  |
| short | 384–511 | 128 | 0.0008135 | 0.0021021 | 100.00% |  |
| long_32768 | all from 32768 | 482 | 0.0018283 | 0.0053226 | 98.76% | pass |
| long_32768 | 32768–32895 | 128 | 0.0028188 | 0.0162462 | 99.22% |  |
| long_32768 | 32896–33023 | 98 | 0.0035293 | 0.0115915 | 95.92% |  |
| long_32768 | 33024–33151 | 128 | 0.0008159 | 0.0032247 | 99.22% |  |
| long_32768 | 33152–33279 | 128 | 0.0005479 | 0.0026570 | 100.00% |  |
| agent_33811 | all from 33811 | 512 | 0.0019870 | 0.0085240 | 98.83% | pass |
| agent_33811 | 33792–33919 | 109 | 0.0023256 | 0.0107341 | 98.17% |  |
| agent_33811 | 33920–34047 | 128 | 0.0021228 | 0.0067722 | 99.22% |  |
| agent_33811 | 34048–34175 | 128 | 0.0016896 | 0.0072953 | 100.00% |  |
| agent_33811 | 34176–34303 | 128 | 0.0020777 | 0.0096292 | 97.66% |  |
| agent_33811 | 34304–34431 | 19 | 0.0005225 | 0.0036937 | 100.00% |  |

### 1797587945-5651ff8f66

| Corpus | Position bucket | Scored | KL mean | KL p95 | Top 1 | Gate |
|---|---|---:|---:|---:|---:|---|
| short | all from 0 | 482 | 0.0028721 | 0.0054223 | 98.55% | pass |
| short | 0–127 | 128 | 0.0047711 | 0.0044657 | 98.44% |  |
| short | 128–255 | 105 | 0.0057048 | 0.0177331 | 100.00% |  |
| short | 256–383 | 121 | 0.0009575 | 0.0031786 | 97.52% |  |
| short | 384–511 | 128 | 0.0004593 | 0.0023670 | 98.44% |  |
| short | all from 128 | 354 | 0.0009498 | 0.0043139 | 99.15% | pass |
| short | 128–255 | 105 | 0.0012445 | 0.0072176 | 99.05% |  |
| short | 256–383 | 121 | 0.0011391 | 0.0042782 | 99.17% |  |
| short | 384–511 | 128 | 0.0005290 | 0.0021843 | 99.22% |  |
| long_32768 | all from 32768 | 482 | 0.0023099 | 0.0067857 | 99.17% | pass |
| long_32768 | 32768–32895 | 128 | 0.0044030 | 0.0146388 | 99.22% |  |
| long_32768 | 32896–33023 | 98 | 0.0033073 | 0.0119991 | 96.94% |  |
| long_32768 | 33024–33151 | 128 | 0.0009822 | 0.0046096 | 100.00% |  |
| long_32768 | 33152–33279 | 128 | 0.0007807 | 0.0038576 | 100.00% |  |
| agent_33811 | all from 33811 | 512 | 0.0019520 | 0.0075789 | 99.22% | pass |
| agent_33811 | 33792–33919 | 109 | 0.0017753 | 0.0082177 | 97.25% |  |
| agent_33811 | 33920–34047 | 128 | 0.0022988 | 0.0061312 | 100.00% |  |
| agent_33811 | 34048–34175 | 128 | 0.0017790 | 0.0063502 | 100.00% |  |
| agent_33811 | 34176–34303 | 128 | 0.0019895 | 0.0099102 | 99.22% |  |
| agent_33811 | 34304–34431 | 19 | 0.0015426 | 0.0052412 | 100.00% |  |

### Protected shared W1 and GDP comparison

Keep four sensitive shared projections in BF16. In the other 24 shared experts use native BFP8_B on decode and its rounded BF16 copy on prefill. GDP preserves one BF16 value stripe per bank. At 16 active teacher slots, all 1920 rows match the single-user logit tensors. The four full windows pass the same limits. The highest p95, 0.009703 on agent-written text, leaves little margin. The first 128 positions have 95.31% agreement, and some 128-token groups exceed 0.01 p95 as also seen in the control. The HTTP comparison uses the same settings.

### 1797618990-eeae7a4a5d

| Corpus | Position bucket | Scored | KL mean | KL p95 | Top 1 | Gate |
|---|---|---:|---:|---:|---:|---|
| short | all from 0 | 482 | 0.0025178 | 0.0075184 | 98.55% | pass |
| short | 0–127 | 128 | 0.0059734 | 0.0098673 | 95.31% |  |
| short | 128–255 | 105 | 0.0022662 | 0.0126963 | 100.00% |  |
| short | 256–383 | 121 | 0.0009966 | 0.0038109 | 99.17% |  |
| short | 384–511 | 128 | 0.0007067 | 0.0018579 | 100.00% |  |
| short | all from 128 | 354 | 0.0013957 | 0.0052560 | 98.59% | pass |
| short | 128–255 | 105 | 0.0024658 | 0.0121973 | 100.00% |  |
| short | 256–383 | 121 | 0.0014198 | 0.0054506 | 97.52% |  |
| short | 384–511 | 128 | 0.0004950 | 0.0028039 | 98.44% |  |
| long_32768 | all from 32768 | 482 | 0.0026156 | 0.0064644 | 98.13% | pass |
| long_32768 | 32768–32895 | 128 | 0.0069842 | 0.0130213 | 97.66% |  |
| long_32768 | 32896–33023 | 98 | 0.0015717 | 0.0074855 | 97.96% |  |
| long_32768 | 33024–33151 | 128 | 0.0007695 | 0.0032613 | 98.44% |  |
| long_32768 | 33152–33279 | 128 | 0.0008922 | 0.0040937 | 98.44% |  |
| agent_33811 | all from 33811 | 512 | 0.0022285 | 0.0097030 | 99.22% | pass |
| agent_33811 | 33792–33919 | 109 | 0.0019672 | 0.0087982 | 100.00% |  |
| agent_33811 | 33920–34047 | 128 | 0.0031530 | 0.0121133 | 100.00% |  |
| agent_33811 | 34048–34175 | 128 | 0.0022751 | 0.0072892 | 99.22% |  |
| agent_33811 | 34176–34303 | 128 | 0.0017298 | 0.0083591 | 97.66% |  |
| agent_33811 | 34304–34431 | 19 | 0.0005447 | 0.0028097 | 100.00% |  |

## 1797641306-9401a6316e

Uninterrupted timing excludes layer markers. The marker effect compares the medians of the profiled and unmarked replays with identical routes.
DRAM floors count actual expert unions. Layer durations are start-to-start on a separate replay, followed by isolated embedding and head probes. The signed difference includes measurement variation and sampling on feedback steps if no isolated sampler timing was recorded.

### forward B1 C32768, 10.00 experts per layer, marker effect +0.0039 ms

| Stage | Floor (ms) | Measured (ms) | Gap (ms) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000012 | 0.006854 | +0.006842 | 0.18% |
| GDP | 1.355965 | 2.281766 | +0.925801 | 59.43% |
| DSA | 0.471704 | 0.914472 | +0.442768 | 51.58% |
| Dense | 0.294960 | 0.363297 | +0.068337 | 81.19% |
| MoE | 2.129764 | 2.522031 | +0.392267 | 84.45% |
| Head | 0.417804 | 0.519300 | +0.101496 | 80.46% |
| Unassigned difference | 0.000000 | 0.002481 | +0.002481 | — |
| Uninterrupted | 4.670209 | 6.610200 | +1.939991 | 70.65% |

### feedback B1 C32768, 10.00 experts per layer, marker effect +0.0015 ms

| Stage | Floor (ms) | Measured (ms) | Gap (ms) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000012 | 0.006854 | +0.006842 | 0.18% |
| GDP | 1.355965 | 2.280860 | +0.924895 | 59.45% |
| DSA | 0.471704 | 0.920010 | +0.448306 | 51.27% |
| Dense | 0.294960 | 0.363257 | +0.068297 | 81.20% |
| MoE | 2.129764 | 2.522055 | +0.392291 | 84.45% |
| Head | 0.417804 | 0.519300 | +0.101496 | 80.46% |
| Isolated sampling | 0.000000 | 0.040022 | +0.040022 | — |
| Unassigned difference | 0.000000 | -0.018559 | -0.018559 | — |
| Uninterrupted | 4.670209 | 6.633800 | +1.963591 | 70.40% |

### forward B1 C4096, 10.00 experts per layer, marker effect +0.0013 ms

| Stage | Floor (ms) | Measured (ms) | Gap (ms) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000012 | 0.006854 | +0.006842 | 0.18% |
| GDP | 1.355965 | 2.282625 | +0.926660 | 59.40% |
| DSA | 0.357016 | 0.803362 | +0.446346 | 44.44% |
| Dense | 0.294960 | 0.363001 | +0.068041 | 81.26% |
| MoE | 2.129764 | 2.533065 | +0.403301 | 84.08% |
| Head | 0.417804 | 0.519300 | +0.101496 | 80.46% |
| Unassigned difference | 0.000000 | 0.002893 | +0.002893 | — |
| Uninterrupted | 4.555521 | 6.511100 | +1.955579 | 69.97% |

### feedback B1 C4096, 10.00 experts per layer, marker effect +0.0037 ms

| Stage | Floor (ms) | Measured (ms) | Gap (ms) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000012 | 0.006854 | +0.006842 | 0.18% |
| GDP | 1.355965 | 2.281500 | +0.925535 | 59.43% |
| DSA | 0.357016 | 0.805780 | +0.448764 | 44.31% |
| Dense | 0.294960 | 0.363071 | +0.068111 | 81.24% |
| MoE | 2.129764 | 2.533324 | +0.403560 | 84.07% |
| Head | 0.417804 | 0.519300 | +0.101496 | 80.46% |
| Isolated sampling | 0.000000 | 0.040022 | +0.040022 | — |
| Unassigned difference | 0.000000 | -0.020452 | -0.020452 | — |
| Uninterrupted | 4.555521 | 6.529400 | +1.973879 | 69.77% |

## 1797641360-c2232017a6

Uninterrupted timing excludes layer markers. The marker effect compares the medians of the profiled and unmarked replays with identical routes.
DRAM floors count actual expert unions. Layer durations are start-to-start on a separate replay, followed by isolated embedding and head probes. The signed difference includes measurement variation and sampling on feedback steps if no isolated sampler timing was recorded.

### forward B16 C32768, 58.07 experts per layer, marker effect +0.0026 ms

| Stage | Floor (ms) | Measured (ms) | Gap (ms) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000192 | 0.014289 | +0.014097 | 1.34% |
| GDP | 1.564045 | 3.931425 | +2.367380 | 39.78% |
| DSA | 0.963176 | 2.247010 | +1.283834 | 42.86% |
| Dense | 0.294960 | 0.469956 | +0.174996 | 62.76% |
| MoE | 5.747356 | 11.011600 | +5.264244 | 52.19% |
| Head | 0.417804 | 0.600690 | +0.182886 | 69.55% |
| Unassigned difference | 0.000000 | 0.047231 | +0.047231 | — |
| Uninterrupted | 8.987533 | 18.322200 | +9.334667 | 49.05% |

### feedback B16 C32768, 124.67 experts per layer, marker effect +0.0075 ms

| Stage | Floor (ms) | Measured (ms) | Gap (ms) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000192 | 0.014289 | +0.014097 | 1.34% |
| GDP | 1.564045 | 3.926035 | +2.361990 | 39.84% |
| DSA | 0.963176 | 2.254063 | +1.290887 | 42.73% |
| Dense | 0.294960 | 0.469644 | +0.174684 | 62.80% |
| MoE | 10.760644 | 14.584509 | +3.823865 | 73.78% |
| Head | 0.417804 | 0.600690 | +0.182886 | 69.55% |
| Isolated sampling | 0.000000 | 0.186919 | +0.186919 | — |
| Unassigned difference | 0.000000 | 0.150951 | +0.150951 | — |
| Uninterrupted | 14.000821 | 22.187100 | +8.186279 | 63.10% |

### forward B16 C4096, 56.86 experts per layer, marker effect -0.0031 ms

| Stage | Floor (ms) | Measured (ms) | Gap (ms) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000192 | 0.014289 | +0.014097 | 1.34% |
| GDP | 1.564045 | 3.930772 | +2.366727 | 39.79% |
| DSA | 0.504424 | 1.550693 | +1.046269 | 32.53% |
| Dense | 0.294960 | 0.469801 | +0.174841 | 62.78% |
| MoE | 5.656780 | 10.972134 | +5.315354 | 51.56% |
| Head | 0.417804 | 0.600690 | +0.182886 | 69.55% |
| Unassigned difference | 0.000000 | 0.026422 | +0.026422 | — |
| Uninterrupted | 8.438205 | 17.564800 | +9.126595 | 48.04% |

### feedback B16 C4096, 123.53 experts per layer, marker effect +0.0087 ms

| Stage | Floor (ms) | Measured (ms) | Gap (ms) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000192 | 0.014289 | +0.014097 | 1.34% |
| GDP | 1.564045 | 3.926261 | +2.362216 | 39.84% |
| DSA | 0.504424 | 1.550083 | +1.045659 | 32.54% |
| Dense | 0.294960 | 0.469739 | +0.174779 | 62.79% |
| MoE | 10.674484 | 14.466702 | +3.792218 | 73.79% |
| Head | 0.417804 | 0.600690 | +0.182886 | 69.55% |
| Isolated sampling | 0.000000 | 0.186919 | +0.186919 | — |
| Unassigned difference | 0.000000 | 0.169018 | +0.169018 | — |
| Uninterrupted | 13.455909 | 21.383700 | +7.927791 | 62.93% |

## 1797641474-c1d47e40fd

FPU floors use useful matmul work. Synchronized stage timings include host waits absent from uninterrupted prompt measurements.

### Cold prompt 128

| Stage | Floor (s) | Measured (s) | Gap (s) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000000 | 0.000146 | +0.000146 | — |
| GDP | 0.000849 | 0.013381 | +0.012533 | 6.34% |
| DSA | 0.000134 | 0.003183 | +0.003049 | 4.22% |
| Dense | 0.000127 | 0.001732 | +0.001605 | 7.34% |
| MoE | 0.001335 | 0.042495 | +0.041161 | 3.14% |
| Head | 0.000003 | 0.000540 | +0.000538 | 0.49% |
| Unassigned difference | 0.000000 | -0.007232 | -0.007232 | — |
| Uninterrupted | 0.002447 | 0.054247 | +0.051800 | 4.51% |

### Cold prompt 4096

| Stage | Floor (s) | Measured (s) | Gap (s) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000000 | 0.001949 | +0.001949 | — |
| GDP | 0.027157 | 0.123048 | +0.095891 | 22.07% |
| DSA | 0.005683 | 0.075748 | +0.070065 | 7.50% |
| Dense | 0.004067 | 0.015966 | +0.011899 | 25.47% |
| MoE | 0.042706 | 0.234783 | +0.192078 | 18.19% |
| Head | 0.000003 | 0.000551 | +0.000548 | 0.48% |
| Unassigned difference | 0.000000 | -0.008884 | -0.008884 | — |
| Uninterrupted | 0.079615 | 0.443161 | +0.363546 | 17.97% |

### Cold prompt 32768

| Stage | Floor (s) | Measured (s) | Gap (s) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000000 | 0.016122 | +0.016122 | — |
| GDP | 0.217256 | 0.985473 | +0.768216 | 22.05% |
| DSA | 0.055148 | 0.913604 | +0.858456 | 6.04% |
| Dense | 0.032538 | 0.128372 | +0.095834 | 25.35% |
| MoE | 0.341645 | 1.881725 | +1.540079 | 18.16% |
| Head | 0.000003 | 0.000555 | +0.000552 | 0.48% |
| Unassigned difference | 0.000000 | -0.059769 | -0.059769 | — |
| Uninterrupted | 0.646590 | 3.866080 | +3.219491 | 16.72% |

### Extension from a cached prefix

The two DRAM times assume maximum and minimum overlap among previously cached KV rows used by the new queries. Both include one read of the prefix index keys and the recorded expert unions. The utilization column uses the larger of the FPU and lower DRAM floors. Times are milliseconds. At maximum context the last legal full window is used.

| Prefix | New | Expert reads | FPU | DRAM min | DRAM disjoint | Measured | Utilization |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4096 | 128 | 6632 | 2.509 | 21.757 | 21.790 | 60.438 | 36.00% |
| 4096 | 512 | 9486 | 10.030 | 29.434 | 29.466 | 109.730 | 26.82% |
| 4096 | 2048 | 11988 | 40.134 | 36.177 | 36.210 | 277.661 | 14.45% |
| 4096 | 4096 | 12579 | 80.321 | 37.791 | 37.823 | 466.282 | 17.23% |
| 28672 | 128 | 6305 | 2.552 | 20.977 | 21.403 | 64.705 | 32.42% |
| 28672 | 512 | 9884 | 10.200 | 30.602 | 31.028 | 120.278 | 25.44% |
| 28672 | 2048 | 11850 | 40.812 | 35.905 | 36.331 | 301.646 | 13.53% |
| 28672 | 4096 | 12455 | 81.677 | 37.556 | 37.982 | 509.224 | 16.04% |

### HTTP job 1797640670-90b49c0180

| Users | Input | Output | Runs | TTFT ms | Floor ms | Share | Step ms | DRAM ms | Share | Tokens/s/user | Total decode/s | Output/s incl. TTFT | Host steps | Host first tokens |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 128 | 3 | 57.717 | 25.990 | 45.03% | 6.5203 | 4.5084 | 69.14% | 153.368 | 153.368 | 144.491 | 0/381 | 0/3 |
| 1 | 2048 | 128 | 3 | 258.873 | 44.088 | 17.03% | 6.5518 | 4.5473 | 69.41% | 152.631 | 152.631 | 117.321 | 0/381 | 0/3 |
| 1 | 4096 | 128 | 3 | 450.363 | 84.171 | 18.69% | 6.5590 | 4.5555 | 69.45% | 152.461 | 152.461 | 99.732 | 0/381 | 0/3 |
| 1 | 8192 | 128 | 3 | 915.059 | 164.506 | 17.98% | 6.5704 | 4.5719 | 69.58% | 152.198 | 152.198 | 73.161 | 0/381 | 0/3 |
| 1 | 32768 | 128 | 1 | 3877.957 | 651.260 | 16.79% | 6.6716 | 4.6702 | 70.00% | 149.889 | 149.889 | 27.088 | 0/127 | 0/1 |
| 16 | 128 | 128 | 3 | 267.914 | 20.390 | 7.61% | 20.6835 | 12.3560 | 59.74% | 48.348 | 773.343 | 707.270 | 0/381 | 0/48 |
| 16 | 4096 | 128 | 1 | 5477.549 | 676.244 | 12.35% | 34.4857 | 7.9525 | 23.06% | 28.998 | 168.482 | 163.619 | 0/367 | 0/16 |
| 16 | 32768 | 128 | 1 | 39616.643 | 5494.818 | 13.87% | 31.7255 | 4.6705 | 14.72% | 31.520 | 28.117 | 26.879 | 0/2032 | 0/16 |

T128 expert unions across layers were 6689, 6475, 6496.
The 128/128 point meets **COMPLETE**, with 81.54% of the BF16 decode ceiling (188.095 tokens/s) and 0.679× its TTFT ceiling (84.993 ms).
T2048 expert unions across layers were 11469, 11479, 11558.
Batched TTFT uses a relaxed FPU bound for mean completion, single-prompt work times (users + 1)/2 less mean arrival skew, with a minimum of one prompt. Batched DRAM time weights measured step floors by active users in 1797640670-90b49c0180.
Preemptions 0, recomputed prompt tokens 0.

### Earlier million-token decoder at 117 KiB

## 1797642153-bd2a4b969d

Uninterrupted timing excludes layer markers. The marker effect compares the medians of the profiled and unmarked replays with identical routes.
DRAM floors count actual expert unions. Layer durations are start-to-start on a separate replay, followed by isolated embedding and head probes. The signed difference includes measurement variation and sampling on feedback steps if no isolated sampler timing was recorded.

### forward B1 C1048576, 10.00 experts per layer, marker effect +0.0001 ms

| Stage | Floor (ms) | Measured (ms) | Gap (ms) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000012 | 0.006860 | +0.006848 | 0.17% |
| GDP | 1.450577 | 2.382301 | +0.931724 | 60.89% |
| DSA | 1.389208 | 2.654342 | +1.265134 | 52.34% |
| Dense | 0.294960 | 0.362996 | +0.068036 | 81.26% |
| MoE | 2.129764 | 2.484503 | +0.354739 | 85.72% |
| Head | 0.417804 | 0.519347 | +0.101543 | 80.45% |
| Unassigned difference | 0.000000 | 0.010252 | +0.010252 | — |
| Uninterrupted | 5.682325 | 8.420600 | +2.738275 | 67.48% |

### feedback B1 C1048576, 10.00 experts per layer, marker effect +0.0057 ms

| Stage | Floor (ms) | Measured (ms) | Gap (ms) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000012 | 0.006860 | +0.006848 | 0.17% |
| GDP | 1.450577 | 2.381482 | +0.930905 | 60.91% |
| DSA | 1.389208 | 2.669334 | +1.280126 | 52.04% |
| Dense | 0.294960 | 0.362950 | +0.067990 | 81.27% |
| MoE | 2.129764 | 2.484064 | +0.354300 | 85.74% |
| Head | 0.417804 | 0.519347 | +0.101543 | 80.45% |
| Isolated sampling | 0.000000 | 0.040224 | +0.040224 | — |
| Unassigned difference | 0.000000 | -0.013262 | -0.013262 | — |
| Uninterrupted | 5.682325 | 8.451000 | +2.768675 | 67.24% |
