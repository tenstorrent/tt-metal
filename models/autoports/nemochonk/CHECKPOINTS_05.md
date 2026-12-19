# Acceptance checkpoint 0c76c7defee, 19 December

See [the current report](REPORT.md) for release measurements. Extended warmup failed after the standard, million and conversation measurements.

## Acceptance results

**22/22 API tests passed** in 246.39 s on `0c76c7defee`. All 141 choices had visible text. No waivers. All 504 standard and 216 million-profile layer checks passed. Solo and concurrent adapter runs matched bit for bit on 1,920 next-token distributions. At 32,768 tokens, mean KL was 0.00187, p95 was 0.00602 and top-1 agreement was 98.13%. Near one million, HTTP top-1 was 99.17% with p95 KL of 0.00840.

**173.39 tokens/s with 43.47 ms TTFT** for 128 in and 128 out on the frozen server meets COMPLETE. At the B1 32,768-token target, decode took 6.0832 ms, **76.77% DRAM utilization** against a 50% target. All three single-user TTFT targets passed. Sixteen users at 128 reached 912.04 decode tokens/s total. Earlier evals scored 176/198 GPQA Diamond and 62/100 SWE Verified. Three supplemental [trajectory checks](#conversation-and-restored-sessions) fail FP32 bounds, including one clipped replay at 89.30% top-1.

## Uninterrupted hardware results

Measurements include the decoder and output sampling with token feedback in the actual server pool. The seeded KV cache measures step time at the specified context. Accuracy uses the separate full-history prefill. Each decode timing is the median of seven 16-step trials without markers. DRAM floor = useful bytes read on one chip divided by 512 GB/s. Actual routed expert unions matter because co-scheduled tokens can share experts. A forward-only repeat has a different token distribution. Sampling and KV feedback determine the primary numbers below.

| Users | Cached tokens | DRAM floor ms | Step ms | DRAM utilization | Tokens/s/user |
|---:|---:|---:|---:|---:|---:|
| 1 | 4096 | 4.5555 | 5.8996 | 77.22% | 169.50 |
| 1 | 32768 | 4.6702 | 6.0832 | 76.77% | 164.39 |
| 1 | 1048576 | 5.6823 | 7.9443 | 71.53% | 125.88 |
| 16 | 4096 | 13.4544 | 18.6078 | 72.31% | 53.74 |
| 16 | 32768 | 14.1114 | 19.4710 | 72.47% | 51.36 |

| Cold prompt | FPU floor s | Measured s | FPU utilization |
|---:|---:|---:|---:|
| 128 | 0.002447 | 0.038261 | 6.40% |
| 4096 | 0.079615 | 0.385858 | 20.63% |
| 32768 | 0.646590 | 3.409226 | 18.97% |
| 1048576 | 27.878405 | 182.880136 | 15.24% |

At B1 32768 the 1.413 ms decode gap includes 0.461 ms in GDP, 0.444 in sparse attention and 0.351 in experts. At the same prompt length the three largest prefill gaps are experts at 1.203 s, sparse attention at 0.790 s and GDP at 0.720 s. Separate synchronized timings add overhead, shown explicitly by the signed unassigned differences. See [stage timings](#stage-timings).

## Served performance

At one user the mean TTFTs at 128, 4096 and 32768 tokens met the respective 170, 600 and 4600 ms targets. All 4346 decode steps and 93 first tokens used device sampling. Per-user speed is the inverse of mean time per token after the first. The last column of throughput includes queue time and prefill. On 16 simultaneous 32768-token requests the scheduler finished one response before starting the next. All 2032 steps had one active user. The high per-user rate during generation there coincides with 36.30 s mean TTFT and only 29.90 output tokens/s overall.

### HTTP job 1797706679-0c76c7defe

| Users | Input | Output | Runs | TTFT ms | Floor ms | Share | Step ms | DRAM ms | Share | Tokens/s/user | Total decode/s | Output/s incl. TTFT | Host steps | Host first tokens |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 128 | 3 | 43.473 | 25.990 | 59.78% | 5.7673 | 4.5084 | 78.17% | 173.390 | 173.390 | 164.943 | 0/381 | 0/3 |
| 1 | 2048 | 128 | 3 | 224.718 | 44.088 | 19.62% | 6.3035 | 4.5473 | 72.14% | 158.642 | 159.919 | 125.444 | 0/381 | 0/3 |
| 1 | 4096 | 128 | 3 | 387.806 | 84.171 | 21.70% | 5.8986 | 4.5555 | 77.23% | 169.531 | 169.531 | 112.576 | 0/381 | 0/3 |
| 1 | 8192 | 128 | 3 | 793.309 | 164.506 | 20.74% | 5.9289 | 4.5719 | 77.11% | 168.664 | 168.664 | 82.774 | 0/381 | 0/3 |
| 1 | 32768 | 128 | 1 | 3389.186 | 651.260 | 19.22% | 6.0875 | 4.6702 | 76.72% | 164.270 | 164.270 | 30.751 | 0/127 | 0/1 |
| 16 | 128 | 128 | 3 | 233.746 | 20.096 | 8.60% | 17.5356 | 12.3560 | 70.46% | 57.027 | 912.038 | 831.795 | 0/381 | 0/48 |
| 16 | 4096 | 128 | 1 | 4535.768 | 675.871 | 14.90% | 26.9340 | 8.4655 | 31.43% | 37.128 | 197.424 | 191.342 | 0/282 | 0/16 |
| 16 | 32768 | 128 | 1 | 36300.643 | 5493.417 | 15.13% | 6.2134 | 4.6705 | 75.17% | 160.943 | 31.958 | 29.896 | 0/2032 | 0/16 |

T128 expert unions across layers were 6689, 6475, 6496.
The 128/128 point meets **COMPLETE**, with 92.18% of the BF16 decode ceiling (188.095 tokens/s) and 0.511× its TTFT ceiling (84.993 ms).
T2048 expert unions across layers were 11469, 11479, 11558.
Batched TTFT uses a relaxed FPU bound for mean completion, single-prompt work times (users + 1)/2 less mean arrival skew, with a minimum of one prompt.
Batched DRAM time weights measured step floors by active users in 1797706679-0c76c7defe.
Preemptions 0, recomputed prompt tokens 0.


The explicit Max probe 1797706487 returned 130 reasoning tokens in 161 tokens and produced the correct product of 23 and 37 in the answer channel. The client recorded 144 chunks. All 161 steps used the device sampler. Across the Max, plain, automatic tool and constrained JSON probes the host sampled 115/324 steps.

The independent ID repeat 1797706891 matched the timing job in all 93 outputs and usage records. All 11904 token IDs also matched 1797704739.

## Standard profile accuracy against FP32

### Layer residuals at 1797706032-0c76c7defe

Each program receives its FP32 reference input rounded to the device format. Decode uses position zero on independent pages. Prefill uses contiguous rows. All four chips agreed exactly on every output. Layer indices start at zero.

| Path | Passed | Min PCC | Max relative L2 | Layer at max L2 | Max absolute gain error |
|---|---:|---:|---:|---|---:|
| B1 | 72 | 0.9999634 | 0.85653% | DSA 30 | 0.06840% |
| B2 | 72 | 0.9999636 | 0.85653% | DSA 30 | 0.06838% |
| B4 | 72 | 0.9999632 | 0.85653% | DSA 30 | 0.06840% |
| B8 | 72 | 0.9999626 | 0.85653% | DSA 30 | 0.06840% |
| B16 | 72 | 0.9999666 | 0.85653% | DSA 30 | 0.06838% |
| T128 | 72 | 0.9999035 | 1.41345% | MoE 67 | 0.13703% |
| T4096 | 72 | 0.9998723 | 1.26275% | MoE 67 | 0.13525% |


The adapter ran each teacher history alone and then all four with 12 other requests in the 16-slot batch. Every logit matched on 1,920 vectors of 262,144 entries, including unscored vectors. The CPU check recomputed every metric to 1e−11 absolute tolerance. Limits apply to complete scored windows and are mean KL ≤ 0.003, p95 ≤ 0.010, and top-1 agreement ≥ 97% short or ≥ 96% long. The 128-position buckets show how errors vary within each window. Masks exclude tool output.


### 1797706267-0c76c7defe

| Corpus | Position bucket | Scored | KL mean | KL p95 | Top 1 | Gate |
|---|---|---:|---:|---:|---:|---|
| short | all from 0 | 482 | 0.0017361 | 0.0050411 | 98.55% | pass |
| short | 0–127 | 128 | 0.0014823 | 0.0058595 | 97.66% |  |
| short | 128–255 | 105 | 0.0036335 | 0.0166837 | 99.05% |  |
| short | 256–383 | 121 | 0.0011339 | 0.0049759 | 98.35% |  |
| short | 384–511 | 128 | 0.0010027 | 0.0016432 | 99.22% |  |
| short | all from 128 | 354 | 0.0010805 | 0.0041242 | 98.02% | pass |
| short | 128–255 | 105 | 0.0019666 | 0.0081694 | 100.00% |  |
| short | 256–383 | 121 | 0.0010320 | 0.0035428 | 96.69% |  |
| short | 384–511 | 128 | 0.0003996 | 0.0016352 | 97.66% |  |
| long_32768 | all from 32768 | 482 | 0.0018706 | 0.0060213 | 98.13% | pass |
| long_32768 | 32768–32895 | 128 | 0.0035265 | 0.0104755 | 97.66% |  |
| long_32768 | 32896–33023 | 98 | 0.0026354 | 0.0089012 | 97.96% |  |
| long_32768 | 33024–33151 | 128 | 0.0009388 | 0.0033726 | 97.66% |  |
| long_32768 | 33152–33279 | 128 | 0.0005610 | 0.0027636 | 99.22% |  |
| agent_33811 | all from 33811 | 512 | 0.0023181 | 0.0069832 | 99.22% | pass |
| agent_33811 | 33792–33919 | 109 | 0.0018361 | 0.0086060 | 98.17% |  |
| agent_33811 | 33920–34047 | 128 | 0.0031967 | 0.0070716 | 99.22% |  |
| agent_33811 | 34048–34175 | 128 | 0.0015979 | 0.0068359 | 100.00% |  |
| agent_33811 | 34176–34303 | 128 | 0.0027476 | 0.0060409 | 99.22% |  |
| agent_33811 | 34304–34431 | 19 | 0.0011245 | 0.0042412 | 100.00% |  |

### 1797706361-0c76c7defe

| Corpus | Position bucket | Scored | KL mean | KL p95 | Top 1 | Gate |
|---|---|---:|---:|---:|---:|---|
| short | all from 0 | 482 | 0.0017361 | 0.0050411 | 98.55% | pass |
| short | 0–127 | 128 | 0.0014823 | 0.0058595 | 97.66% |  |
| short | 128–255 | 105 | 0.0036335 | 0.0166837 | 99.05% |  |
| short | 256–383 | 121 | 0.0011339 | 0.0049759 | 98.35% |  |
| short | 384–511 | 128 | 0.0010027 | 0.0016432 | 99.22% |  |
| short | all from 128 | 354 | 0.0010805 | 0.0041242 | 98.02% | pass |
| short | 128–255 | 105 | 0.0019666 | 0.0081694 | 100.00% |  |
| short | 256–383 | 121 | 0.0010320 | 0.0035428 | 96.69% |  |
| short | 384–511 | 128 | 0.0003996 | 0.0016352 | 97.66% |  |
| long_32768 | all from 32768 | 482 | 0.0018706 | 0.0060213 | 98.13% | pass |
| long_32768 | 32768–32895 | 128 | 0.0035265 | 0.0104755 | 97.66% |  |
| long_32768 | 32896–33023 | 98 | 0.0026354 | 0.0089012 | 97.96% |  |
| long_32768 | 33024–33151 | 128 | 0.0009388 | 0.0033726 | 97.66% |  |
| long_32768 | 33152–33279 | 128 | 0.0005610 | 0.0027636 | 99.22% |  |
| agent_33811 | all from 33811 | 512 | 0.0023181 | 0.0069832 | 99.22% | pass |
| agent_33811 | 33792–33919 | 109 | 0.0018361 | 0.0086060 | 98.17% |  |
| agent_33811 | 33920–34047 | 128 | 0.0031967 | 0.0070716 | 99.22% |  |
| agent_33811 | 34048–34175 | 128 | 0.0015979 | 0.0068359 | 100.00% |  |
| agent_33811 | 34176–34303 | 128 | 0.0027476 | 0.0060409 | 99.22% |  |
| agent_33811 | 34304–34431 | 19 | 0.0011245 | 0.0042412 | 100.00% |  |

The diagnostic ran through the same KV allocation and scheduler as the timed endpoint. Its host processor observed each distribution before choosing the prescribed next token. It forced 1919/1919 decode steps and 4/4 prompt samples. Three prompt-end predictions precede the scored intervals. The remaining 1920 rows include those masked out of the accuracy aggregates.

### HTTP sampler inputs, standard, 1797707092-0c76c7defe

| Teacher | Positions | Scored | Mean KL | P95 KL | Top 1 | Exact adapter rows | Aggregate |
|---|---|---:|---:|---:|---:|---:|---|
| short | 0–511 | 482 | 0.0017361 | 0.0050411 | 98.548% | 512/512 | pass |
| short | 0–127 | 128 | 0.0014823 | 0.0058595 | 97.656% |  |  |
| short | 128–255 | 105 | 0.0036335 | 0.0166837 | 99.048% |  |  |
| short | 256–383 | 121 | 0.0011339 | 0.0049759 | 98.347% |  |  |
| short | 384–511 | 128 | 0.0010027 | 0.0016432 | 99.219% |  |  |
| short | 128–511 | 354 | 0.0010805 | 0.0041242 | 98.023% | 384/384 | pass |
| short | 128–255 | 105 | 0.0019666 | 0.0081694 | 100.000% |  |  |
| short | 256–383 | 121 | 0.0010320 | 0.0035428 | 96.694% |  |  |
| short | 384–511 | 128 | 0.0003996 | 0.0016352 | 97.656% |  |  |
| long_32768 | 32768–33279 | 482 | 0.0018706 | 0.0060213 | 98.133% | 512/512 | pass |
| long_32768 | 32768–32895 | 128 | 0.0035265 | 0.0104755 | 97.656% |  |  |
| long_32768 | 32896–33023 | 98 | 0.0026354 | 0.0089012 | 97.959% |  |  |
| long_32768 | 33024–33151 | 128 | 0.0009388 | 0.0033726 | 97.656% |  |  |
| long_32768 | 33152–33279 | 128 | 0.0005610 | 0.0027636 | 99.219% |  |  |
| agent_33811 | 33811–34322 | 512 | 0.0023181 | 0.0069832 | 99.219% | 512/512 | pass |
| agent_33811 | 33811–33919 | 109 | 0.0018361 | 0.0086060 | 98.165% |  |  |
| agent_33811 | 33920–34047 | 128 | 0.0031967 | 0.0070716 | 99.219% |  |  |
| agent_33811 | 34048–34175 | 128 | 0.0015979 | 0.0068359 | 100.000% |  |  |
| agent_33811 | 34176–34303 | 128 | 0.0027476 | 0.0060409 | 99.219% |  |  |
| agent_33811 | 34304–34322 | 19 | 0.0011245 | 0.0042412 | 100.000% |  |  |


## Million-token profile

The pool at 1,048,576 positions holds one sequence. Per chip, eight attention layers store 1,024 bytes of K/V and 256 bytes of index keys per position. This costs 10 GiB per sequence before guards. Even the compact pool in 1797600720 left only 343,058,432 bytes free. B1 is therefore both the single-user and maximum-batch measurement. Using the million-token profile on the same short reference inputs, all 216 layer comparisons passed.

The 7.9443 ms decode step includes a 1.040 ms gap in sparse attention out of 2.262 ms total above the DRAM floor. The 182.880 s uninterrupted cold prefill processed 5,734 tokens/s. Of 155.002 s above its FPU floor, sparse attention accounted for 92.310 s. The full prompt and seeded decode measurements exercise the generator directly. The server limits the sum of input and generated tokens to 1,048,576. For a 128-token HTTP response we therefore use 1,048,448 prompt tokens. See [stage breakdowns](#million-token-stage-measurements).

### Layer residuals at 1797707824-0c76c7defe

Each program receives its FP32 reference input rounded to the device format. Decode uses position zero on independent pages. Prefill uses contiguous rows. All four chips agreed exactly on every output. Layer indices start at zero.

| Path | Passed | Min PCC | Max relative L2 | Layer at max L2 | Max absolute gain error |
|---|---:|---:|---:|---|---:|
| B1 | 72 | 0.9999634 | 0.85653% | DSA 30 | 0.06840% |
| T128 | 72 | 0.9999035 | 1.41345% | MoE 67 | 0.13703% |
| T4096 | 72 | 0.9998723 | 1.26275% | MoE 67 | 0.13525% |

### Maximum server context

The server sweep uses repeated short prompt tokens with a distinct start, while the standalone cold prefill uses the long FP32 reference input. These two timings include different expert routes. With this request the two speed sweeps together used host sampling on 0/4,473 decode steps and 0/94 first tokens.

### HTTP job 1797708581-0c76c7defe

| Users | Input | Output | Runs | TTFT ms | Floor ms | Share | Step ms | DRAM ms | Share | Tokens/s/user | Total decode/s | Output/s incl. TTFT | Host steps | Host first tokens |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1048448 | 128 | 1 | 170662.555 | 27879.780 | 16.34% | 8.4059 | 5.6822 | 67.60% | 118.964 | 118.964 | 0.745 | 0/127 | 0/1 |

Preemptions 0, recomputed prompt tokens 0.

### Full-history comparison

At positions 1,048,064–1,048,575 the complete 512-position teacher window passed. Scoring excluded 30 tool output tokens. The highest bucket p95 was 0.02346 at positions 1,048,192–1,048,319. This is higher than the 0.010 limit applied to the complete window. The last two buckets each measured under 0.0032. The final layer 23 recurrent state had 1.68% relative L2 error. Its error at 524,288 was 1.85%.

### 1797707956-0c76c7defe

| Corpus | Position bucket | Scored | KL mean | KL p95 | Top 1 | Gate |
|---|---|---:|---:|---:|---:|---|
| short | all from 0 | 482 | 0.0015371 | 0.0048560 | 98.76% | pass |
| short | 0–127 | 128 | 0.0013023 | 0.0043359 | 98.44% |  |
| short | 128–255 | 105 | 0.0031475 | 0.0191649 | 99.05% |  |
| short | 256–383 | 121 | 0.0011380 | 0.0045366 | 98.35% |  |
| short | 384–511 | 128 | 0.0008282 | 0.0016814 | 99.22% |  |
| short | all from 128 | 354 | 0.0009605 | 0.0043442 | 98.02% | pass |
| short | 128–255 | 105 | 0.0015145 | 0.0075664 | 98.10% |  |
| short | 256–383 | 121 | 0.0010035 | 0.0039798 | 97.52% |  |
| short | 384–511 | 128 | 0.0004656 | 0.0025455 | 98.44% |  |
| long_32768 | all from 32768 | 482 | 0.0018646 | 0.0054014 | 98.13% | pass |
| long_32768 | 32768–32895 | 128 | 0.0038417 | 0.0060141 | 97.66% |  |
| long_32768 | 32896–33023 | 98 | 0.0020771 | 0.0087606 | 97.96% |  |
| long_32768 | 33024–33151 | 128 | 0.0007940 | 0.0027222 | 97.66% |  |
| long_32768 | 33152–33279 | 128 | 0.0007953 | 0.0038101 | 99.22% |  |
| agent_33811 | all from 33811 | 512 | 0.0020857 | 0.0072976 | 99.61% | pass |
| agent_33811 | 33792–33919 | 109 | 0.0020506 | 0.0072746 | 100.00% |  |
| agent_33811 | 33920–34047 | 128 | 0.0020486 | 0.0065846 | 99.22% |  |
| agent_33811 | 34048–34175 | 128 | 0.0027867 | 0.0075369 | 99.22% |  |
| agent_33811 | 34176–34303 | 128 | 0.0016283 | 0.0073001 | 100.00% |  |
| agent_33811 | 34304–34431 | 19 | 0.0008956 | 0.0040959 | 100.00% |  |

### 1797708838-0c76c7defe

| Corpus | Position bucket | Scored | KL mean | KL p95 | Top 1 | Gate |
|---|---|---:|---:|---:|---:|---|
| long_1048064 | all from 1048064 | 482 | 0.0025428 | 0.0083926 | 99.17% | pass |
| long_1048064 | 1048064–1048191 | 128 | 0.0040488 | 0.0138278 | 100.00% |  |
| long_1048064 | 1048192–1048319 | 98 | 0.0053748 | 0.0234552 | 98.98% |  |
| long_1048064 | 1048320–1048447 | 128 | 0.0008441 | 0.0031754 | 99.22% |  |
| long_1048064 | 1048448–1048575 | 128 | 0.0005672 | 0.0031360 | 98.44% |  |

### GDP teacher carry · 1797708838-0c76c7defe

Errors are relative L2 against FP32, after consuming the given number of tokens. Head numbers start at zero.

| Layer | Tokens | State | History | Worst head | Its error |
|---:|---:|---:|---:|---:|---:|
| 0 | 32768 | 0.003212 | 0.002164 | 1 | 0.005055 |
| 0 | 262144 | 0.002822 | 0.001988 | 10 | 0.004996 |
| 0 | 524288 | 0.002867 | 0.002032 | 14 | 0.004533 |
| 0 | 1048064 | 0.003070 | 0.001898 | 19 | 0.007292 |
| 0 | 1048576 | 0.002477 | 0.001877 | 2 | 0.004149 |
| 23 | 32768 | 0.013787 | 0.006519 | 16 | 0.021449 |
| 23 | 262144 | 0.013339 | 0.013179 | 22 | 0.023234 |
| 23 | 524288 | 0.018504 | 0.015556 | 12 | 0.036573 |
| 23 | 1048064 | 0.014275 | 0.007181 | 22 | 0.022822 |
| 23 | 1048576 | 0.016809 | 0.004953 | 15 | 0.024029 |

### Million-token HTTP validation

The HTTP sampler reproduced all 2,431 comparable adapter vectors exactly, including the last 511 legal next-token predictions in the million-token request. At position 1,048,575 the next token would exceed the context limit. That final vector appears only in the adapter comparison. Forcing the recorded sequence required host access to all 2,430 decode steps and five first tokens in the diagnostic.

### HTTP sampler inputs, million, 1797709079-0c76c7defe

| Teacher | Positions | Scored | Mean KL | P95 KL | Top 1 | Exact adapter rows | Aggregate |
|---|---|---:|---:|---:|---:|---:|---|
| short | 0–511 | 482 | 0.0015371 | 0.0048560 | 98.755% | 512/512 | pass |
| short | 0–127 | 128 | 0.0013023 | 0.0043359 | 98.438% |  |  |
| short | 128–255 | 105 | 0.0031475 | 0.0191649 | 99.048% |  |  |
| short | 256–383 | 121 | 0.0011380 | 0.0045366 | 98.347% |  |  |
| short | 384–511 | 128 | 0.0008282 | 0.0016814 | 99.219% |  |  |
| short | 128–511 | 354 | 0.0009605 | 0.0043442 | 98.023% | 384/384 | pass |
| short | 128–255 | 105 | 0.0015145 | 0.0075664 | 98.095% |  |  |
| short | 256–383 | 121 | 0.0010035 | 0.0039798 | 97.521% |  |  |
| short | 384–511 | 128 | 0.0004656 | 0.0025455 | 98.438% |  |  |
| long_32768 | 32768–33279 | 482 | 0.0018646 | 0.0054014 | 98.133% | 512/512 | pass |
| long_32768 | 32768–32895 | 128 | 0.0038417 | 0.0060141 | 97.656% |  |  |
| long_32768 | 32896–33023 | 98 | 0.0020771 | 0.0087606 | 97.959% |  |  |
| long_32768 | 33024–33151 | 128 | 0.0007940 | 0.0027222 | 97.656% |  |  |
| long_32768 | 33152–33279 | 128 | 0.0007953 | 0.0038101 | 99.219% |  |  |
| agent_33811 | 33811–34322 | 512 | 0.0020857 | 0.0072976 | 99.609% | 512/512 | pass |
| agent_33811 | 33811–33919 | 109 | 0.0020506 | 0.0072746 | 100.000% |  |  |
| agent_33811 | 33920–34047 | 128 | 0.0020486 | 0.0065846 | 99.219% |  |  |
| agent_33811 | 34048–34175 | 128 | 0.0027867 | 0.0075369 | 99.219% |  |  |
| agent_33811 | 34176–34303 | 128 | 0.0016283 | 0.0073001 | 100.000% |  |  |
| agent_33811 | 34304–34322 | 19 | 0.0008956 | 0.0040959 | 100.000% |  |  |
| long_1048064 | 1048064–1048574 | 481 | 0.0025479 | 0.0083973 | 99.168% | 511/511 | pass |
| long_1048064 | 1048064–1048191 | 128 | 0.0040488 | 0.0138278 | 100.000% |  |  |
| long_1048064 | 1048192–1048319 | 98 | 0.0053748 | 0.0234552 | 98.980% |  |  |
| long_1048064 | 1048320–1048447 | 128 | 0.0008441 | 0.0031754 | 99.219% |  |  |
| long_1048064 | 1048448–1048574 | 127 | 0.0005709 | 0.0031412 | 98.425% |  |  |

## Conversation and restored sessions

The three primary FP32 windows pass. HTTP and adapter vectors match on all 1,408 rows. On the first five recorded assistant messages, restored and cold execution match at all 170 + 311 + 512 + 512 + 512 = 2,017 positions. The six fixed sessions in 1797709628 match their cold equivalents at all 2,770 positions.

**Three supplemental FP32 failures remain.** The independent scoring command exits 1. The short tool control exceeds both KL thresholds. Its longer sibling exceeds p95 by 0.0001379. The two trajectories have identical TT logits through their 63 shared decisions. The longer suffix alone passes, but both original aggregates stay in the table. The clipped, repetitive stagger-0 history misses all three bounds. Its p95 is largest at positions 256–383. These checks measure teacher-forced distributions independently of the API tests.

Cold equivalence rules out a restored-state discrepancy on these trajectories. [Precision experiments](EXPERIMENTS_06.md) showed that even an idealized CPU run with 15 fraction bits on non-router projections changed 403 continuation routes on stagger-0. At 18 bits routes matched. The four-rank CPU model with wider GDP transfers passed the two tool histories. The [hardware tests](EXPERIMENTS_07.md) did not reproduce that result across all histories. In 1797702066 wider GDP, wide gates and binary16 decode TP still yielded control p95 of 0.018972, despite reducing full reply p95 to 0.009504. No experimental precision setting replaces the frozen defaults and no acceptance threshold changes.

### 1797709379-0c76c7defe

| Corpus | Position bucket | Scored | KL mean | KL p95 | Top 1 | Gate |
|---|---|---:|---:|---:|---:|---|
| short | all from 128 | 354 | 0.0012651 | 0.0039381 | 98.87% | pass |
| short | 128–255 | 105 | 0.0027134 | 0.0064304 | 99.05% |  |
| short | 256–383 | 121 | 0.0010019 | 0.0038938 | 98.35% |  |
| short | 384–511 | 128 | 0.0003258 | 0.0012190 | 99.22% |  |
| long_32768 | all from 32768 | 482 | 0.0020268 | 0.0041155 | 98.13% | pass |
| long_32768 | 32768–32895 | 128 | 0.0049303 | 0.0065307 | 97.66% |  |
| long_32768 | 32896–33023 | 98 | 0.0019419 | 0.0087056 | 96.94% |  |
| long_32768 | 33024–33151 | 128 | 0.0007852 | 0.0032048 | 98.44% |  |
| long_32768 | 33152–33279 | 128 | 0.0004298 | 0.0023040 | 99.22% |  |
| agent_33811 | all from 33811 | 512 | 0.0022905 | 0.0081773 | 99.02% | pass |
| agent_33811 | 33792–33919 | 109 | 0.0020368 | 0.0087898 | 98.17% |  |
| agent_33811 | 33920–34047 | 128 | 0.0032705 | 0.0094371 | 97.66% |  |
| agent_33811 | 34048–34175 | 128 | 0.0022782 | 0.0077680 | 100.00% |  |
| agent_33811 | 34176–34303 | 128 | 0.0017346 | 0.0065510 | 100.00% |  |
| agent_33811 | 34304–34431 | 19 | 0.0009723 | 0.0040687 | 100.00% |  |

### HTTP sampler inputs, conversation, 1797709529-0c76c7defe

| Teacher | Positions | Scored | Mean KL | P95 KL | Top 1 | Exact adapter rows | Aggregate |
|---|---|---:|---:|---:|---:|---:|---|
| short | 128–511 | 354 | 0.0012651 | 0.0039381 | 98.870% | 384/384 | pass |
| short | 128–255 | 105 | 0.0027134 | 0.0064304 | 99.048% |  |  |
| short | 256–383 | 121 | 0.0010019 | 0.0038938 | 98.347% |  |  |
| short | 384–511 | 128 | 0.0003258 | 0.0012190 | 99.219% |  |  |
| long_32768 | 32768–33279 | 482 | 0.0020268 | 0.0041155 | 98.133% | 512/512 | pass |
| long_32768 | 32768–32895 | 128 | 0.0049303 | 0.0065307 | 97.656% |  |  |
| long_32768 | 32896–33023 | 98 | 0.0019419 | 0.0087056 | 96.939% |  |  |
| long_32768 | 33024–33151 | 128 | 0.0007852 | 0.0032048 | 98.438% |  |  |
| long_32768 | 33152–33279 | 128 | 0.0004298 | 0.0023040 | 99.219% |  |  |
| agent_33811 | 33811–34322 | 512 | 0.0022905 | 0.0081773 | 99.023% | 512/512 | pass |
| agent_33811 | 33811–33919 | 109 | 0.0020368 | 0.0087898 | 98.165% |  |  |
| agent_33811 | 33920–34047 | 128 | 0.0032705 | 0.0094371 | 97.656% |  |  |
| agent_33811 | 34048–34175 | 128 | 0.0022782 | 0.0077680 | 100.000% |  |  |
| agent_33811 | 34176–34303 | 128 | 0.0017346 | 0.0065510 | 100.000% |  |  |
| agent_33811 | 34304–34322 | 19 | 0.0009723 | 0.0040687 | 100.000% |  |  |

### Fixed sessions 1797709628-0c76c7defe

| Teacher | Positions | Restored | Scored | Mean KL | P95 KL | Top 1 | Aggregate |
|---|---|---:|---:|---:|---:|---:|---|
| short | 128–511 | 128 | 354 | 0.0012651 | 0.0039381 | 98.870% | pass |
| short | 128–255 |  | 105 | 0.0027134 | 0.0064304 | 99.048% |  |
| short | 256–383 |  | 121 | 0.0010019 | 0.0038938 | 98.347% |  |
| short | 384–511 |  | 128 | 0.0003258 | 0.0012190 | 99.219% |  |
| long_32768 | 32768–33279 | 32768 | 482 | 0.0020268 | 0.0041155 | 98.133% | pass |
| long_32768 | 32768–32895 |  | 128 | 0.0049303 | 0.0065307 | 97.656% |  |
| long_32768 | 32896–33023 |  | 98 | 0.0019419 | 0.0087056 | 96.939% |  |
| long_32768 | 33024–33151 |  | 128 | 0.0007852 | 0.0032048 | 98.438% |  |
| long_32768 | 33152–33279 |  | 128 | 0.0004298 | 0.0023040 | 99.219% |  |
| agent_33811 | 33811–34322 | 33792 | 512 | 0.0022905 | 0.0081773 | 99.023% | pass |
| agent_33811 | 33811–33919 |  | 109 | 0.0020368 | 0.0087898 | 98.165% |  |
| agent_33811 | 33920–34047 |  | 128 | 0.0032705 | 0.0094371 | 97.656% |  |
| agent_33811 | 34048–34175 |  | 128 | 0.0022782 | 0.0077680 | 100.000% |  |
| agent_33811 | 34176–34303 |  | 128 | 0.0017346 | 0.0065510 | 100.000% |  |
| agent_33811 | 34304–34322 |  | 19 | 0.0009723 | 0.0040687 | 100.000% |  |
| tool-control | 196–323 | 192 | 128 | 0.0049003 | 0.0258807 | 98.438% | FAIL |
| tool-control | 196–255 |  | 60 | 0.0038673 | 0.0252936 | 100.000% |  |
| tool-control | 256–323 |  | 68 | 0.0058117 | 0.0252943 | 97.059% |  |
| tool-reply | 196–915 | 192 | 720 | 0.0019646 | 0.0101379 | 98.333% | FAIL |
| tool-reply | 196–255 |  | 60 | 0.0038672 | 0.0252945 | 100.000% |  |
| tool-reply | 256–383 |  | 128 | 0.0028865 | 0.0157191 | 98.438% |  |
| tool-reply | 384–511 |  | 128 | 0.0025901 | 0.0106412 | 98.438% |  |
| tool-reply | 512–639 |  | 128 | 0.0016160 | 0.0116617 | 98.438% |  |
| tool-reply | 640–767 |  | 128 | 0.0015883 | 0.0076953 | 95.312% |  |
| tool-reply | 768–895 |  | 128 | 0.0004050 | 0.0020869 | 100.000% |  |
| tool-reply | 896–915 |  | 20 | 0.0009745 | 0.0066253 | 100.000% |  |
| stagger-0 | 126–639 | 96 | 514 | 0.2403060 | 1.4838852 | 89.300% | FAIL |
| stagger-0 | 126–127 |  | 2 | 0.5832320 | 1.0828982 | 100.000% |  |
| stagger-0 | 128–255 |  | 128 | 0.3447726 | 2.0791355 | 83.594% |  |
| stagger-0 | 256–383 |  | 128 | 0.4139747 | 2.5273822 | 84.375% |  |
| stagger-0 | 384–511 |  | 128 | 0.1935159 | 1.0049130 | 92.188% |  |
| stagger-0 | 512–639 |  | 128 | 0.0036025 | 0.0132064 | 96.875% |  |

Both tool trajectories have identical TT distributions for all 63 shared decisions. Separate FP32 comparisons follow.

| Teacher | Decisions | Count | Mean KL | P95 KL | Top 1 |
|---|---|---:|---:|---:|---:|
| tool-control | 196–258 | 63 | 0.0048796 | 0.0273054 | 98.413% |
| tool-control | 259–323 | 65 | 0.0049203 | 0.0191099 | 98.462% |
| tool-reply | 196–258 | 63 | 0.0048795 | 0.0273039 | 98.413% |
| tool-reply | 259–915 | 657 | 0.0016851 | 0.0088545 | 98.326% |

## Pinned API acceptance

The native tokenizer emits a model-settings block and does not offer an off level. The launcher now starts ordinary chat in the answer channel by prefilling the empty native reasoning block, two extra prompt tokens. Explicit low, high and max requests retain their original prompts, as do tool requests and assistant continuations. Captured responses show 141/141 choices with visible content from 138 requests, up from 79/141 on the Dec 18 run. No hidden reasoning was reclassified. The previous commit passed twice. Timing excludes server startup, shutdown and independent probes.

Job 1797705606-0c76c7defe, suite 560d03fc50f80b6ddbe7870872edc37c89c18bbf. 22/22 passed in 246.39 s. Host sampling 9739/12084 decode steps.

| Upstream test | Verdict | Class | Response ID | Evidence |
|---|---|---|---|---|
| `test_n[2]` | passed | Passed | `b4fe363b72d2819a` | 1 response |
| `test_n[3]` | passed | Passed | `9c5b75455debf9dd` | 1 response |
| `test_max_tokens[5]` | passed | Passed | `8b3cf1d74ccfc6e3` | 1 response |
| `test_max_tokens[10]` | passed | Passed | `8f7bc5cfc97d1c32` | 1 response |
| `test_stop[stop_seq0]` | passed | Passed | `8f57d55654608901` | 1 response |
| `test_stop[stop_seq1]` | passed | Passed | `870dfc274292fd1c` | 1 response |
| `test_seed_reproducibility` | passed | Passed | `ad85191ce87394ec` | 2 responses |
| `test_coherence_verbatim_echo` | passed | Passed | `886711b5b9bdf424` | 1 response |
| `test_non_uniform_seeding` | passed | Passed | `8581db7a5ef085df` | 32 responses |
| `test_logprobs` | passed | Passed | `970d691e76b47dac` | 1 response |
| `test_determinism_parameters[temperature-0.0]` | passed | Passed | `8dc32aee26b1ba1e` | 2 responses |
| `test_determinism_parameters[top_k-1]` | passed | Passed | `9ce7a70427a1ec46` | 2 responses |
| `test_determinism_parameters[top_p-0.01]` | passed | Passed | `8ae6e2b5d8de007e` | 2 responses |
| `test_penalties[presence_penalty-1.2-repeat_trap-messages0]` | passed | Passed | `adcf0853ffe2cb8d` | 10 responses |
| `test_penalties[presence_penalty-1.2-natural_repetition-messages1]` | passed | Passed | `8d7449624a879860` | 10 responses |
| `test_penalties[presence_penalty-1.2-semantic_repetition-messages2]` | passed | Passed | `89018240230d8fb3` | 10 responses |
| `test_penalties[frequency_penalty-1.2-repeat_trap-messages0]` | passed | Passed | `953243cf8511e1df` | 10 responses |
| `test_penalties[frequency_penalty-1.2-natural_repetition-messages1]` | passed | Passed | `b3cfc1983d1e0a18` | 10 responses |
| `test_penalties[frequency_penalty-1.2-semantic_repetition-messages2]` | passed | Passed | `9f057ce5be6cfe13` | 10 responses |
| `test_penalties[repetition_penalty-1.5-repeat_trap-messages0]` | passed | Passed | `ac9eb386af604755` | 10 responses |
| `test_penalties[repetition_penalty-1.5-natural_repetition-messages1]` | passed | Passed | `a7c0acb63707b504` | 10 responses |
| `test_penalties[repetition_penalty-1.5-semantic_repetition-messages2]` | passed | Passed | `a855516664007603` | 10 responses |

Response IDs omit the chatcmpl- prefix. Penalty seeds list the baseline followed by the penalized requests that exhausted the 1024-token cap without visible text. Independent two-token controls from 1797705606-0c76c7defe used a repeated first token 29180 and an alternative 3794.
- presence_penalty 1.2 changed the second token from 29180 to 3794.
- frequency_penalty 1.2 changed the second token from 29180 to 3794.
- repetition_penalty 1.5 changed the second token from 29180 to 3794.

Diagnostic requests follow the unmodified suite and do not affect its verdicts. Low is the minimum supported reasoning effort.

## Stage timings

## 1797707299-0c76c7defe

Sparse attention reads 52,428,800 B/chip of the following expert weights.
Per chip, GDP reads 131,072,000 B of the next expert weights. Expert programs read 135,571,968 useful B of the next GDP input (138,313,728 B including padding). The stage floors charge useful bytes to the program that reads them. The total is unchanged.
Uninterrupted timing excludes layer markers. The marker effect compares the medians of the profiled and unmarked replays with identical routes.
DRAM floors count actual expert unions. Layer durations are start-to-start on a separate replay, followed by isolated embedding and head probes. The signed difference includes measurement variation and sampling on feedback steps if no isolated sampler timing was recorded.

### forward B1 C32768, 10.00 experts per layer, marker effect +0.0065 ms

| Stage | Floor (ms) | Measured (ms) | Gap (ms) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000012 | 0.006826 | +0.006814 | 0.18% |
| GDP | 1.347176 | 1.811844 | +0.464668 | 74.35% |
| DSA | 0.574104 | 1.013051 | +0.438947 | 56.67% |
| Dense | 0.294960 | 0.363167 | +0.068207 | 81.22% |
| MoE | 2.036153 | 2.387103 | +0.350950 | 85.30% |
| Head | 0.417804 | 0.489203 | +0.071399 | 85.40% |
| Unassigned difference | 0.000000 | -0.012994 | -0.012994 | — |
| Uninterrupted | 4.670209 | 6.058200 | +1.387991 | 77.09% |

### feedback B1 C32768, 10.00 experts per layer, marker effect +0.0007 ms

| Stage | Floor (ms) | Measured (ms) | Gap (ms) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000012 | 0.006826 | +0.006814 | 0.18% |
| GDP | 1.347176 | 1.808518 | +0.461342 | 74.49% |
| DSA | 0.574104 | 1.018016 | +0.443912 | 56.39% |
| Dense | 0.294960 | 0.363118 | +0.068158 | 81.23% |
| MoE | 2.036153 | 2.387220 | +0.351067 | 85.29% |
| Head | 0.417804 | 0.489203 | +0.071399 | 85.40% |
| Isolated sampling | 0.000000 | 0.037124 | +0.037124 | — |
| Unassigned difference | 0.000000 | -0.026825 | -0.026825 | — |
| Uninterrupted | 4.670209 | 6.083200 | +1.412991 | 76.77% |

### forward B1 C4096, 10.00 experts per layer, marker effect +0.0010 ms

| Stage | Floor (ms) | Measured (ms) | Gap (ms) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000012 | 0.006826 | +0.006814 | 0.18% |
| GDP | 1.347176 | 1.810289 | +0.463113 | 74.42% |
| DSA | 0.459416 | 0.831442 | +0.372026 | 55.26% |
| Dense | 0.294960 | 0.363173 | +0.068213 | 81.22% |
| MoE | 2.036153 | 2.387518 | +0.351365 | 85.28% |
| Head | 0.417804 | 0.489203 | +0.071399 | 85.40% |
| Unassigned difference | 0.000000 | -0.006552 | -0.006552 | — |
| Uninterrupted | 4.555521 | 5.881900 | +1.326379 | 77.45% |

### feedback B1 C4096, 10.00 experts per layer, marker effect +0.0005 ms

| Stage | Floor (ms) | Measured (ms) | Gap (ms) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000012 | 0.006826 | +0.006814 | 0.18% |
| GDP | 1.347176 | 1.808155 | +0.460979 | 74.51% |
| DSA | 0.459416 | 0.832104 | +0.372688 | 55.21% |
| Dense | 0.294960 | 0.363249 | +0.068289 | 81.20% |
| MoE | 2.036153 | 2.387361 | +0.351208 | 85.29% |
| Head | 0.417804 | 0.489203 | +0.071399 | 85.40% |
| Isolated sampling | 0.000000 | 0.037124 | +0.037124 | — |
| Unassigned difference | 0.000000 | -0.024422 | -0.024422 | — |
| Uninterrupted | 4.555521 | 5.899600 | +1.344079 | 77.22% |

## 1797707414-0c76c7defe

Uninterrupted timing excludes layer markers. The marker effect compares the medians of the profiled and unmarked replays with identical routes.
DRAM floors count actual expert unions. Layer durations are start-to-start on a separate replay, followed by isolated embedding and head probes. The signed difference includes measurement variation and sampling on feedback steps if no isolated sampler timing was recorded.

### forward B16 C32768, 58.07 experts per layer, marker effect +0.0058 ms

| Stage | Floor (ms) | Measured (ms) | Gap (ms) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000192 | 0.014276 | +0.014084 | 1.34% |
| GDP | 1.564045 | 3.034072 | +1.470027 | 51.55% |
| DSA | 0.963176 | 2.041762 | +1.078586 | 47.17% |
| Dense | 0.294960 | 0.469495 | +0.174535 | 62.82% |
| MoE | 5.748052 | 9.420818 | +3.672766 | 61.01% |
| Head | 0.417804 | 0.573051 | +0.155247 | 72.91% |
| Unassigned difference | 0.000000 | 0.039625 | +0.039625 | — |
| Uninterrupted | 8.988229 | 15.593100 | +6.604871 | 57.64% |

### feedback B16 C32768, 126.14 experts per layer, marker effect -0.0054 ms

| Stage | Floor (ms) | Measured (ms) | Gap (ms) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000192 | 0.014276 | +0.014084 | 1.34% |
| GDP | 1.564045 | 3.033848 | +1.469803 | 51.55% |
| DSA | 0.963176 | 2.056201 | +1.093025 | 46.84% |
| Dense | 0.294960 | 0.469278 | +0.174318 | 62.85% |
| MoE | 10.871260 | 13.003453 | +2.132193 | 83.60% |
| Head | 0.417804 | 0.573051 | +0.155247 | 72.91% |
| Isolated sampling | 0.000000 | 0.129741 | +0.129741 | — |
| Unassigned difference | 0.000000 | 0.191151 | +0.191151 | — |
| Uninterrupted | 14.111437 | 19.471000 | +5.359563 | 72.47% |

### forward B16 C4096, 56.74 experts per layer, marker effect +0.0055 ms

| Stage | Floor (ms) | Measured (ms) | Gap (ms) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000192 | 0.014276 | +0.014084 | 1.34% |
| GDP | 1.564045 | 3.034160 | +1.470115 | 51.55% |
| DSA | 0.504424 | 1.358454 | +0.854030 | 37.13% |
| Dense | 0.294960 | 0.469388 | +0.174428 | 62.84% |
| MoE | 5.647924 | 9.401855 | +3.753931 | 60.07% |
| Head | 0.417804 | 0.573051 | +0.155247 | 72.91% |
| Unassigned difference | 0.000000 | 0.030115 | +0.030115 | — |
| Uninterrupted | 8.429349 | 14.881300 | +6.451951 | 56.64% |

### feedback B16 C4096, 123.51 experts per layer, marker effect +0.0086 ms

| Stage | Floor (ms) | Measured (ms) | Gap (ms) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000192 | 0.014276 | +0.014084 | 1.34% |
| GDP | 1.564045 | 3.033864 | +1.469819 | 51.55% |
| DSA | 0.504424 | 1.357000 | +0.852576 | 37.17% |
| Dense | 0.294960 | 0.469166 | +0.174206 | 62.87% |
| MoE | 10.672972 | 12.838453 | +2.165481 | 83.13% |
| Head | 0.417804 | 0.573051 | +0.155247 | 72.91% |
| Isolated sampling | 0.000000 | 0.129741 | +0.129741 | — |
| Unassigned difference | 0.000000 | 0.192249 | +0.192249 | — |
| Uninterrupted | 13.454397 | 18.607800 | +5.153403 | 72.31% |

## 1797707206-0c76c7defe

FPU floors use useful matmul work. Synchronized stage timings include host waits absent from uninterrupted prompt measurements.

### Cold prompt 128

| Stage | Floor (s) | Measured (s) | Gap (s) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000000 | 0.000135 | +0.000135 | — |
| GDP | 0.000849 | 0.011974 | +0.011125 | 7.09% |
| DSA | 0.000134 | 0.003204 | +0.003069 | 4.19% |
| Dense | 0.000127 | 0.001630 | +0.001503 | 7.80% |
| MoE | 0.001335 | 0.028876 | +0.027541 | 4.62% |
| Head | 0.000003 | 0.000499 | +0.000496 | 0.53% |
| Unassigned difference | 0.000000 | -0.008056 | -0.008056 | — |
| Uninterrupted | 0.002447 | 0.038261 | +0.035814 | 6.40% |

Prompt throughput 3,345.44 tokens/s.

### Cold prompt 4096

| Stage | Floor (s) | Measured (s) | Gap (s) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000000 | 0.001947 | +0.001947 | — |
| GDP | 0.027157 | 0.115937 | +0.088780 | 23.42% |
| DSA | 0.005683 | 0.065484 | +0.059801 | 8.68% |
| Dense | 0.004067 | 0.015707 | +0.011640 | 25.89% |
| MoE | 0.042706 | 0.190595 | +0.147889 | 22.41% |
| Head | 0.000003 | 0.000525 | +0.000523 | 0.50% |
| Unassigned difference | 0.000000 | -0.004338 | -0.004338 | — |
| Uninterrupted | 0.079615 | 0.385858 | +0.306242 | 20.63% |

Prompt throughput 10,615.31 tokens/s.

### Cold prompt 32768

| Stage | Floor (s) | Measured (s) | Gap (s) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000000 | 0.016252 | +0.016252 | — |
| GDP | 0.217256 | 0.936868 | +0.719612 | 23.19% |
| DSA | 0.055148 | 0.844878 | +0.789731 | 6.53% |
| Dense | 0.032538 | 0.125116 | +0.092578 | 26.01% |
| MoE | 0.341645 | 1.544228 | +1.202583 | 22.12% |
| Head | 0.000003 | 0.000521 | +0.000519 | 0.51% |
| Unassigned difference | 0.000000 | -0.058638 | -0.058638 | — |
| Uninterrupted | 0.646590 | 3.409226 | +2.762637 | 18.97% |

Prompt throughput 9,611.56 tokens/s.

### Extension from a cached prefix

The two DRAM times assume maximum and minimum overlap among previously cached KV rows used by the new queries. Both include one read of the prefix index keys and the recorded expert unions. The utilization column uses the larger of the FPU and lower DRAM floors. Times are milliseconds. At maximum context the last legal full window is used.

| Prefix | New | Expert reads | FPU | DRAM min | DRAM disjoint | Measured | Utilization |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4096 | 128 | 6632 | 2.509 | 21.757 | 21.790 | 43.347 | 50.19% |
| 4096 | 512 | 9486 | 10.030 | 29.434 | 29.466 | 109.716 | 26.83% |
| 4096 | 2048 | 11988 | 40.134 | 36.177 | 36.210 | 241.236 | 16.64% |
| 4096 | 4096 | 12579 | 80.321 | 37.791 | 37.823 | 407.583 | 19.71% |
| 28672 | 128 | 6305 | 2.552 | 20.977 | 21.403 | 48.486 | 43.26% |
| 28672 | 512 | 9884 | 10.200 | 30.602 | 31.028 | 120.352 | 25.43% |
| 28672 | 2048 | 11850 | 40.812 | 35.905 | 36.331 | 264.797 | 15.41% |
| 28672 | 4096 | 12455 | 81.677 | 37.556 | 37.982 | 449.906 | 18.15% |

## Million-token stage measurements

## 1797708036-0c76c7defe

Per chip, GDP reads 131,072,000 B of the next expert weights. Expert programs read 102,804,480 useful B of the next GDP input (113,614,848 B including padding). The stage floors charge useful bytes to the program that reads them. The total is unchanged.
Uninterrupted timing excludes layer markers. The marker effect compares the medians of the profiled and unmarked replays with identical routes.
DRAM floors count actual expert unions. Layer durations are start-to-start on a separate replay, followed by isolated embedding and head probes. The signed difference includes measurement variation and sampling on feedback steps if no isolated sampler timing was recorded.

### forward B1 C1048576, 10.00 experts per layer, marker effect -0.0027 ms

| Stage | Floor (ms) | Measured (ms) | Gap (ms) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000012 | 0.006880 | +0.006868 | 0.17% |
| GDP | 1.505787 | 2.086104 | +0.580317 | 72.18% |
| DSA | 1.389208 | 2.413719 | +1.024511 | 57.55% |
| Dense | 0.294960 | 0.363502 | +0.068542 | 81.14% |
| MoE | 2.074554 | 2.555014 | +0.480460 | 81.20% |
| Head | 0.417804 | 0.475836 | +0.058033 | 87.80% |
| Unassigned difference | 0.000000 | 0.015744 | +0.015744 | — |
| Uninterrupted | 5.682325 | 7.916800 | +2.234475 | 71.78% |

### feedback B1 C1048576, 10.00 experts per layer, marker effect +0.0041 ms

| Stage | Floor (ms) | Measured (ms) | Gap (ms) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000012 | 0.006880 | +0.006868 | 0.17% |
| GDP | 1.505787 | 2.084787 | +0.579000 | 72.23% |
| DSA | 1.389208 | 2.428950 | +1.039742 | 57.19% |
| Dense | 0.294960 | 0.363199 | +0.068239 | 81.21% |
| MoE | 2.074554 | 2.555819 | +0.481265 | 81.17% |
| Head | 0.417804 | 0.475836 | +0.058033 | 87.80% |
| Isolated sampling | 0.000000 | 0.037139 | +0.037139 | — |
| Unassigned difference | 0.000000 | -0.008310 | -0.008310 | — |
| Uninterrupted | 5.682325 | 7.944300 | +2.261975 | 71.53% |

## 1797708148-0c76c7defe

FPU floors use useful matmul work. Synchronized stage timings include host waits absent from uninterrupted prompt measurements.

### Cold prompt 1048576

| Stage | Floor (s) | Measured (s) | Gap (s) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000000 | 0.539108 | +0.539108 | — |
| GDP | 6.952207 | 30.757431 | +23.805224 | 22.60% |
| DSA | 8.952347 | 101.262022 | +92.309675 | 8.84% |
| Dense | 1.041204 | 4.077823 | +3.036619 | 25.53% |
| MoE | 10.932644 | 49.509541 | +38.576897 | 22.08% |
| Head | 0.000003 | 0.000512 | +0.000510 | 0.52% |
| Unassigned difference | 0.000000 | -3.266301 | -3.266301 | — |
| Uninterrupted | 27.878405 | 182.880136 | +155.001732 | 15.24% |

Prompt throughput 5,733.68 tokens/s.

### Extension from a cached prefix

The two DRAM times assume maximum and minimum overlap among previously cached KV rows used by the new queries. Both include one read of the prefix index keys and the recorded expert unions. The utilization column uses the larger of the FPU and lower DRAM floors. Times are milliseconds. At maximum context the last legal full window is used.

| Prefix | New | Expert reads | FPU | DRAM min | DRAM disjoint | Measured | Utilization |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1044480 | 128 | 6533 | 4.303 | 25.727 | 29.889 | 190.956 | 13.47% |
| 1044480 | 512 | 8794 | 17.204 | 31.809 | 48.488 | 150.788 | 21.10% |
| 1044480 | 2048 | 11141 | 68.830 | 38.136 | 54.815 | 426.608 | 16.13% |
| 1044480 | 4096 | 12566 | 137.714 | 41.991 | 58.670 | 783.737 | 17.57% |
