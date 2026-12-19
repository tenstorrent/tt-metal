# Precision and performance experiments

This appendix to [the run report](REPORT.md) covers the coupled accuracy and kernel experiments leading to the first mixed 1M cache measurement. The [device ledger](DEVICE_RUNS.md) records timings, revisions, and termination status. All projection, routing, attention and expert switches below are experimental unless explicitly listed in the release configuration.

### Host precision limits and transfer plan

The cache feasibility sweep used 48 visits each from the first SWE request, the short fixture and the 32K continuation. A signed byte scaled by the high word's exponent gave relative errors in K/V of 1.630/1.633, 1.632/1.633, 1.632/1.631 × 10⁻⁶, worst layer 1.746 × 10⁻⁶. The uncorrected high words were about 0.000415 relative. Using both half words gives 1.56–1.57 × 10⁻⁷. Among 104,792,064 SWE words 207,605 positive endpoint corrections hit the 127 limit. These are included in both errors. This justifies considering the representation at the 1M capacity point. At 512K using the full two-word correction fits with more memory for precision diagnostics. 0.007 h CPU.

At a693c35a228 the additional K grouping in the fused WO program matched all 32 replay cases (0.0067 h device). At 2048 visits 0/5 took 1049.08/1102.58 vs 1049.02/1100.61 µs previously. No benefit. CPU significant-bit control at 14 bits after each visit gave .088267/.267029/93.15% top-1. The first affected rows and visits differ with rounding level and trial. Compare staged peer releases with the updated row exchange on B1/B16 at both 128 and 32768 with exact full-logit checks. The priority half yielded 2.205 µs improvement in isolated B16 or up to 0.106 ms per step. Earlier release saved up to 0.281 ms. Estimate 0.012 h for submission and .035 device h.

### Whole-path precision control

6849cf90c25 isolated QKV and router products with paired KV and FP32 convolution history. First-visit median residual relative error improved from 0.000567 to 0.000305 but the error after all 48 visits remained large, 14224 changed sets and .364483 / 2.139488 / 84.33% top-1. QKV and router splitting alone fails the target. The whole-sequence CPU control with two BF16 terms on every linear input retained every route through the first 34 visits. Check all device products together. Expect the eight-way projections to increase the prompt time substantially. The purpose of this phase is to determine which precision is sufficient.

For validating these controls, add a single short full-path test that covers all logits, every selected route, fused chunks of up to 16 consecutive tokens, batched and single-token decoding, and independent repeated timing. This can catch numerical and schedule defects before spending 7–10 minutes on a server startup. Runs outside the serving defaults. Estimate 0.08 h for the test and 0.07 h device. The 32-bit probe for each input uses existing per-visit goldens. Separate useful bytes from expanded sparse reads.

### Cross-check precision through both schedules

At 6849cf90c25 the eight-way QKV and router, paired KV and FP32 recurrence control took 0.0858 device h, with exact restoration. Isolated expert set differences fell from 118 to 71. Median relative error at visit 0 on FP32 inputs was 0.000305 for the residual, 0.000308 after experts. The remaining attention, output and expert products still matter. Scores across all 1066 rows follow.

| FP32 through first N visits | Changed sets after N | Mean KL | KL p95 | Top-1 % | Prompt top-1 % | Generated top-1 % |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 14224 | 0.3644834 | 2.1394879 | 84.33 | 83.28 | 100.00 |
| 1 | 14410 | 0.4125511 | 2.1930124 | 84.62 | 83.58 | 100.00 |
| 3 | 10951 | 0.2664159 | 1.2982475 | 86.59 | 85.69 | 100.00 |
| 6 | 10938 | 0.2575779 | 1.2762864 | 87.43 | 86.59 | 100.00 |
| 12 | 5610 | 0.0965343 | 0.3030602 | 92.21 | 91.69 | 100.00 |
| 18 | 2890 | 0.0580623 | 0.1318172 | 94.28 | 93.89 | 100.00 |
| 24 | 1155 | 0.0296994 | 0.0491784 | 97.56 | 97.40 | 100.00 |
| 30 | 295 | 0.0079321 | 0.0055319 | 98.97 | 98.90 | 100.00 |
| 36 | 100 | 0.0034424 | 0.0004303 | 99.53 | 99.50 | 100.00 |
| 42 | 20 | 0.0030500 | 0.0000327 | 100.00 | 100.00 | 100.00 |
| 48 | 0 | 0.0000049 | 0.0000174 | 100.00 | 100.00 | 100.00 |

On CPU two BF16 input terms per linear except vocabulary projection gave mean KL 1.77 × 10⁻⁹, p95 3.20 × 10⁻⁹ and 100% top-1. This supports keeping two activation terms and targeting product accumulation. For each of two fixtures check all wide scores, the exact same logits and expert IDs through consecutive 16-row visits, then exact B1 versus B16 on independent branches from one prefix with disjoint write pages. Time captured execution including vocabulary projection. Estimate 0.065 h preparation and 0.08 h device.

### Local precision without extra DRAM reads

At 19 significant bits the rounding-only CPU control gave 2.31 × 10⁻¹⁰ mean KL, 3.17 × 10⁻¹⁰ p95 and every top choice correct. Median relative error at visit 47 was 1.86 × 10⁻⁶ and peak 1.02 × 10⁻⁴. It took .108 h to visit 47. CPU linear operands at two terms had 1.93 × 10⁻⁶ median error at the first layer.

For the localized weight control, the cold mask contributes one 32–48 KiB L1 initialization per worker. Each subsequent 2 KiB tile incurs one 2 KiB L1 read and 2 KiB of updates in the eight output slots. The wide form can reuse the 216-tile ordinary bank across all tasks and never stream expanded weights. At width 2048, a single ordinary visit with 64 row tiles, 70 stripes, 72 K tiles, eight classes and two inputs has a 2.55 ms FPU floor on 96 workers at 1.35 GHz. This imposes a lower bound even if every weight is resident. At decode, on top of the projected 6.77 ms of avoidable reads, avoiding expansion saves 1.61 GiB per chip. Estimate .08 h integration for both schedules if the probe wins, .04 h device validation.

### Joint speed control on real history

At a92f48f87c6, 0.0394 device h with dynamic traces, prefill at 128 / 4096 / 32768 was .113281 / 1.434363 / 12.272941 s. At 128 and 4096 this saves 9.1 and 241.2 ms vs f5c32f61989. At 32768 measured savings vs 17e95aa29d1 were 8.537 s prefill, 0.1354 ms B1 and 5.6908 ms B16 decode. This combines the distributed front, fused output/TP, 108-worker expert schedule, row exchange and read-ahead. It passed shared-query and terminal-row equality at all three lengths. This is the speed comparator for the precision work. Its arithmetic still has the SWE system-prompt problem. No default change.

Grouped times show observed / useful DRAM floor / difference in microseconds. The tail includes timing residuals.

| Batch | Prefix | Step ms | DRAM ms | Utilization |
|---:|---:|---:|---:|---:|
| 1 | 128 | 9.9007 | 5.0086 | 50.59% |
| 1 | 4,096 | 10.4040 | 5.1437 | 49.44% |
| 1 | 32,768 | 11.0032 | 5.6024 | 50.92% |
| 16 | 128 | 33.0910 | 15.4772 | 46.77% |
| 16 | 4,096 | 37.5202 | 17.4053 | 46.39% |
| 16 | 32,768 | 44.8225 | 23.0036 | 51.32% |

| Batch | Prefix | Block mixes + gates + QKV | Attention + O | Two TP sums, conv, barriers | Router + experts | Tail + remaining |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 2627 / 1157 / 1470 | 1732 / 354 / 1378 | 952 / 6 / 947 | 3906 / 3041 / 864 | 684 / 450 / 234 |
| 1 | 4,096 | 2631 / 1157 / 1474 | 2178 / 490 / 1689 | 1010 / 6 / 1005 | 3900 / 3041 / 859 | 684 / 450 / 234 |
| 1 | 32,768 | 2624 / 1157 / 1467 | 2804 / 948 / 1856 | 990 / 6 / 984 | 3907 / 3041 / 865 | 679 / 450 / 228 |
| 16 | 128 | 8505 / 1157 / 7348 | 3683 / 539 / 3144 | 2980 / 88 / 2892 | 17033 / 13244 / 3790 | 890 / 450 / 439 |
| 16 | 4,096 | 8498 / 1157 / 7341 | 8269 / 2700 / 5569 | 3171 / 88 / 3083 | 16669 / 13010 / 3658 | 914 / 450 / 464 |
| 16 | 32,768 | 8494 / 1157 / 7337 | 17435 / 10040 / 7395 | 3108 / 88 / 3020 | 14724 / 11268 / 3456 | 1061 / 450 / 611 |

### Tokens 0 + 128

Uninstrumented 0.113281 s, 1.737% useful FPU utilization. The second replay took 0.111421 s, with 0.110726 s between stage clocks. Maximum marker 1.456 µs. Maximum rank spread 0.0341 ms.

| Part | Observed ms | FPU ms | DRAM ms | Gap ms |
|---|---:|---:|---:|---:|
| experts | 54.1982 | 1.3107 | 34.3416 | 19.8567 |
| front_qkv | 18.3844 | 0.4723 | 1.5787 | 16.8057 |
| attention | 16.0347 | 0.0159 | 0.1111 | 15.9236 |
| mlp_mix | 9.2847 | 0.0238 | 0.5551 | 8.7296 |
| project_tp_conv | 7.8090 | 0.1430 | 0.4643 | 7.3447 |
| mlp_tp_conv | 4.3272 | 0.0000 | 0.2246 | 4.1026 |
| other | 0.6876 | 0.0015 | 0.4513 | 0.2363 |

### Tokens 0 + 4,096

Uninstrumented 1.434363 s, 4.669% useful FPU utilization. The second replay took 1.429623 s, with 1.413244 s between stage clocks. Maximum marker 1.446 µs. Maximum rank spread 0.4710 ms.

| Part | Observed ms | FPU ms | DRAM ms | Gap ms |
|---|---:|---:|---:|---:|
| experts | 463.1588 | 41.9430 | 83.3383 | 379.8205 |
| attention | 368.0652 | 4.5763 | 3.5628 | 363.4889 |
| front_qkv | 300.1508 | 15.1130 | 17.5343 | 282.6166 |
| project_tp_conv | 110.6423 | 4.5756 | 4.8018 | 105.8405 |
| mlp_mix | 91.9372 | 0.7626 | 16.0402 | 75.8970 |
| mlp_tp_conv | 77.0571 | 0.0000 | 7.0874 | 69.9697 |
| other | 2.2326 | 0.0015 | 0.9372 | 1.2954 |

### Tokens 4,096 + 2,048

Uninstrumented 0.732351 s, 4.740% useful FPU utilization. The second replay took 0.730912 s, with 0.723341 s between stage clocks. Maximum marker 1.459 µs. Maximum rank spread 0.1404 ms.

| Part | Observed ms | FPU ms | DRAM ms | Gap ms |
|---|---:|---:|---:|---:|
| experts | 231.4987 | 20.9715 | 38.4576 | 193.0410 |
| attention | 200.5039 | 3.5166 | 1.8716 | 196.9873 |
| front_qkv | 150.2411 | 7.5565 | 8.7671 | 141.4739 |
| project_tp_conv | 55.3029 | 2.2878 | 2.4022 | 52.9007 |
| mlp_mix | 45.9583 | 0.3813 | 8.0201 | 37.9382 |
| mlp_tp_conv | 38.7175 | 0.0000 | 3.5450 | 35.1725 |
| other | 1.1182 | 0.0015 | 0.4686 | 0.6496 |

### Tokens 0 + 32,768

Uninstrumented 12.272941 s, 5.008% useful FPU utilization. The second replay took 12.248805 s, with 12.116880 s between stage clocks. Maximum marker 1.461 µs. Maximum rank spread 0.9811 ms.

| Part | Observed ms | FPU ms | DRAM ms | Gap ms |
|---|---:|---:|---:|---:|
| attention | 3767.1570 | 115.4947 | 32.7471 | 3651.6623 |
| experts | 3692.3176 | 335.5443 | 606.2867 | 3086.0309 |
| front_qkv | 2401.7736 | 120.9040 | 140.2741 | 2261.4994 |
| project_tp_conv | 885.1875 | 36.6048 | 38.4327 | 846.7547 |
| mlp_mix | 735.4129 | 6.1008 | 128.3213 | 607.0917 |
| mlp_tp_conv | 617.1590 | 0.0000 | 56.7173 | 560.4417 |
| other | 17.8720 | 0.0015 | 7.4978 | 10.3742 |

### Tokens 32,768 + 2,048

Uninstrumented 0.826746 s, 5.347% useful FPU utilization. The second replay took 0.824544 s, with 0.815980 s between stage clocks. Maximum marker 1.442 µs. Maximum rank spread 0.7104 ms.

| Part | Observed ms | FPU ms | DRAM ms | Gap ms |
|---|---:|---:|---:|---:|
| attention | 291.5749 | 13.0067 | 2.3304 | 278.5682 |
| experts | 233.1690 | 20.9715 | 46.7391 | 186.4299 |
| front_qkv | 150.3115 | 7.5565 | 8.7671 | 141.5444 |
| project_tp_conv | 55.0847 | 2.2878 | 2.4022 | 52.6825 |
| mlp_mix | 45.9496 | 0.3813 | 8.0201 | 37.9295 |
| mlp_tp_conv | 38.7732 | 0.0000 | 3.5450 | 35.2282 |
| other | 1.1171 | 0.0015 | 0.4686 | 0.6485 |

### Four FP32 partials for the masked product

At 7c6557bab65 the 11 s standalone projection stopped on the first expanded-weight test. Ordinary visit 0 took 50.97 µs with 1.94146 × 10⁻⁴ relative error. Masking took 233.006 µs with 7.55184 × 10⁻⁶, exceeding the fixed 4 × 10⁻⁶ threshold. This represents a single uninterrupted accumulation over 576 tiles and 2304 nonzero terms. If summation error scales with the number of nonzero terms, splitting it into four disjoint 576-term FP32 accumulators should reduce this component to ~1.9 × 10⁻⁶. The arithmetic costs three FP32 tile adds per worker after the same GEMM work, under 1 µs at 8 results per cycle. Keep both layouts in identical order, compare every element and recheck the same target. Keep the single sum reproducible. Estimate 0.03 h development and .012 h device.

7c6557bab65 whole trajectory results are arriving. First visit median residual relative error fell from 3.05 × 10⁻⁴ to 1.07 × 10⁻⁵ and output error to 1.04 × 10⁻⁵. The first route change was at zero-based visit 9 and the full-score top-1 was 92.40%, still outside the short bound. Measure systematic output gain and residual orthogonal error separately in the partial-sum probe. The two-term CPU linear test took 0.1390 h to visit 47 with median output error 5.35 × 10⁻⁶ there.

### Earliest affected expert selection

7c6557bab65 combined precision (0.04836 h). All wide logits and route IDs were restored exactly. FP32 inputs at every visit leave just one mismatched expert set of 51,168 at visit 22, position 692. With ordinary model inputs the first changed choice now comes at visit 9 position 300. The score gap at that row in FP32 is 1.028 × 10⁻⁶. Its normalized first-order margin is 9.28 × 10⁻⁶, fourth smallest of the 51,168. The residual at that row is already 8.59 × 10⁻⁶ from FP32. The next affected decision is at visit 12 position 395 where input error has risen to 1.01 × 10⁻⁴. Precision has to improve before that first decision. This is a general arithmetic requirement. No token, visit or fixture-specific overrides.

| FP32 through first N visits | Changed sets after N | Mean KL | KL p95 | Top-1 % | Prompt top-1 % | Generated top-1 % |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 4641 | 0.1265128 | 0.3981053 | 92.40 | 91.89 | 100.00 |
| 1 | 4641 | 0.1265079 | 0.3983980 | 92.40 | 91.89 | 100.00 |
| 3 | 4633 | 0.1343210 | 0.4035570 | 92.31 | 91.79 | 100.00 |
| 6 | 4628 | 0.1343559 | 0.4028242 | 92.31 | 91.79 | 100.00 |
| 12 | 2808 | 0.0736798 | 0.1876292 | 95.78 | 95.50 | 100.00 |
| 18 | 80 | 0.0006566 | 0.0000615 | 99.62 | 99.60 | 100.00 |
| 24 | 463 | 0.0053706 | 0.0076760 | 98.78 | 98.70 | 100.00 |
| 30 | 0 | 0.0000048 | 0.0000171 | 100.00 | 100.00 | 100.00 |
| 36 | 0 | 0.0000048 | 0.0000173 | 100.00 | 100.00 | 100.00 |
| 42 | 0 | 0.0000048 | 0.0000171 | 100.00 | 100.00 | 100.00 |
| 48 | 0 | 0.0000049 | 0.0000174 | 100.00 | 100.00 | 100.00 |

CPU three-term operands gave mean KL 1.31 × 10⁻¹⁰, p95 1.54 × 10⁻¹⁰, all top choices retained, in .122 h to visit 47. The device router has only four output tiles per chip and currently accumulates all 576 weight tiles for each in one FP32 register tile. Reduce the accumulation length per destination by four, then pay three FP32 tile adds per visit. Expected extra cost below 0.05 ms per B1 step. Use the same common projection in prefill and decode. Estimate .035 h integration, .05 h device.

### Joint prefill and local masking

e41aad9ecf3 (0.0304 h) passed cold and mixed, randomly leased pages poisoned before use. The 16-request mixed test resumed the eighth row after 128 tokens and compared against sixteen full independent prompts. All logits and 17 pages per group across all visits and ranks matched exactly. All seven cold trials included three autoregressive feedback checks. Time in seconds for independent vs joint prompt ingestion, including last logits.

| Requests | Total aligned length | Independent s | Joint s |
|---:|---:|---:|---:|
| 2 | 256 | 0.208744 | 0.154831 |
| 16 | 2048 | 1.644913 | 0.615553 |
| 4 | 512 | 0.358938 | 0.226003 |
| 3 | 1024 | 0.515183 | 0.345715 |
| 3 | 2048 | 0.977542 | 0.700383 |
| 7 | 1024 | 0.811177 | 0.346289 |
| 16 | 2048 | 1.655929 | 0.61435 |

7a51c055251 passed the eight-plane input, output and controller validation on visits 0, 18, 23 and 47. a4228656915 (.0076 h) failed the separate unmasked half GEMM limit. All masked attention tests in the same job passed serial vs wide, B1 vs B16 and cached history. Mean gated result error vs FP32 was 2.77–3.03 × 10⁻⁶ at 128 and 512 rows with the higher precision path. The two-term WO input conversion alone is about 2.44 × 10⁻⁶. Keep the aligned mask checks. The single accumulation of 576 tiles earlier raised the output error above the local test threshold. Use four FP32 partials for the fused local version as well. Process 18 K tiles per partial, with both input terms co-resident. Allocate eight destinations using full synchronization in wide programs. During decode use the lower half of each tile for the second input term. This keeps the reduction order identical. Six offline compute builds passed. Time against the streamed diagnostic on the same fixtures and require exact cross-schedule equality before considering this for serving.

a693c35a228, third WO run, 0.0044 h, 32 identical comparisons. With sharing added to the blocked strategy the 2048 projections on visits 0 and 5 took 1073.95 and 1104.29 µs vs 1049.02 and 1100.61 µs without either. Both switches stay off.

### Real history at higher precision

The new arithmetic controls reserve additional weight banks and an extra half-word per KV element. Their short checks alone cannot establish either working capacity or trace costs. For 524288 tokens, 5136 pages in each of eight banks include one rolling local pool and space for independent branches. A 1024-page plus 16-page reserve matches the 1M pool policy. This reduces KV and history allocation by 4096 pages vs 9232 or about 9.87 GiB per chip with two planes and the FP32 ring. Check actual free and largest contiguous DRAM after capture. Use the same unforked texts and shared prefix checks including the last row. Estimate .05 h integration, .07 h short measurement, .20 h for 32K with full products. Pause deployment changes until exact prompt and decode agreement is established.

e4d7090b4e7, .0215 h device. Two-phase release trials with fixed batches and repeated history. Every full-logit comparison passed. At B1 the early release saved .0544 ms and at B16 .0377 ms at the target context, below the .281 ms isolated B16 ceiling. At 128 the savings were .0481 and .0445 ms. Forward priority alone saved only .0027 and .0286 ms at 32768, exclude it. Verify the joint version before adoption.

| B | History | Baseline ms | Early release ms | Forward priority ms |
|---:|---:|---:|---:|---:|
| 1 | 128 | 9.9076 | 9.8595 | 9.8869 |
| 1 | 32768 | 11.0322 | 10.9778 | 11.0295 |
| 16 | 128 | 33.6401 | 33.5956 | 33.6349 |
| 16 | 32768 | 47.6104 | 47.5727 | 47.5818 |

### Fused kernel capacity

At 941d323f8f0, .0193 device h. Wide short 553 scored positions mean KL .00007765, p95 .00008551, 100% top-1. Decode at 16 rows failed before launch on program memory capacity, 133824 B required vs 130144 B. Code bytes BRISC 30444, NCRISC 11204, TRISC0/1/2 18448/31060/40568. The FP32 history diagnostic has the smaller six-tile CB13 and about 56 KiB of headroom from the previous live allocation limit. Move 40 KiB to kernel configuration using worker_l1_size 1328 KiB for that path alone. No additional operations or extra traffic. Retired only the two queued duplicates at 479fa263286 and 46ff1fcc95d before launch. The first rerun uses the local four-way sums and new router. Estimate .023 h integration and .07 h device.

### Isolated corrected projection and joint experts

At 62e24eef764 (.00375 h on device), all five four-way partial sum cases passed the unchanged limit of 4 × 10⁻⁶. Local reuse is bit-identical to streamed masks for 1,433,600 values. At visit 0 summation error improved from 7.55 to 1.18 parts per million. Median time saved 149 µs per standalone projection, or 7.16 ms of potential across 48 visits before overlap. The streamed and local tests use the same tile-major and lane-minor order.

| Visit | Standard µs | Expanded µs | Local µs | Error ppm | Gain error ppm | Orthogonal ppm |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 50.574 | 231.714 | 82.845 | 1.178 | -0.308 | 1.137 |
| 5 | 51.849 | 232.378 | 82.457 | 1.124 | -0.487 | 1.013 |
| 18 | 50.079 | 232.285 | 83.576 | 0.997 | -0.201 | 0.976 |
| 23 | 50.139 | 232.885 | 83.693 | 1.012 | -0.273 | 0.975 |
| 47 | 50.478 | 233.625 | 83.121 | 1.387 | -0.123 | 1.382 |

The ordinary half GEMM limit in a4228656915 remains a failure. ce7f0611bd7 passed the separate masked microtest at 6.1 × 10⁻⁸ relative for eight terms and 1.7 × 10⁻⁷ for 32 terms. Expert trials at f7b2cd68287 (.0193 h) matched all tested routes and partial outputs in the optimized probe vs its control. Reusing masks, pairing gate and up, and overlapping producer work brought 2048 rows from 56.17/56.77 ms to 25.40/25.69 ms at visits 0/5. At visit 0 the same sequence improved 128 rows from 11.95 to 5.53 ms. Estimate about 1.46 s reduction per 2048 rows for the full model relative to uncached precision masks. Validate all 32K teacher-forced scores, exact suffix and resume, using these options with local QKV. Estimated .024 h integration and .07 h device. This is an offline precision control.

### Bound how long high precision is needed

The isolation measurement improves to 98.97% after using FP32 through visit 30 in the earlier paired input control at 6849cf90c25 and to 100% in the all-product control at 7c6557bab65. This suggests a direct speed test. Keep whole blocks of six visits in the higher precision arithmetic, then use the faster arithmetic for the rest. Choose the same visits for all rows and prompts, retaining all branches, convolution taps and messages. Do not alter token-dependent routing or the scoring mask. Evaluate 0/18/24/30/36/42/48 as diagnostic endpoints before changing any serving code. At 30 visits the maximum reduction in extra cache storage for 9232 pages is 3.38 GiB. Replacing the final 18 corrected expert projections at 2048 rows with the ordinary path could save roughly 0.37 s per chunk (25.4−4.8 ms per visit). The attention work saved will depend on global positions. Estimate .10 h tooling and .06 h device.

At 52eaec8459c (.0398 h device) the router partials alone left 4641 changed sets and the same single isolated flip at visit 22 position 692. The earliest changed set in the full run was still at visit 9. Retain this as a controlled variable for the local projection comparison. Isolate the decline in late visits by switching physical banks and attention cache together. Each independent cold replay uses real teacher-forced IDs. Require every earlier choice to match the most precise schedule bitwise, and every choice and logit on full restoration. Timings here are eager and exclude the head, for diagnosis only.

| FP32 through first N visits | Changed sets after N | Mean KL | KL p95 | Top-1 % | Prompt top-1 % | Generated top-1 % |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 4641 | 0.1265053 | 0.3982929 | 92.40 | 91.89 | 100.00 |
| 1 | 4651 | 0.1265081 | 0.3981861 | 92.31 | 91.79 | 100.00 |
| 3 | 4631 | 0.1323448 | 0.4035296 | 92.40 | 91.89 | 100.00 |
| 6 | 2992 | 0.0742498 | 0.2022270 | 94.37 | 93.99 | 100.00 |
| 12 | 2719 | 0.0703215 | 0.1776150 | 95.87 | 95.60 | 100.00 |
| 18 | 80 | 0.0006567 | 0.0000612 | 99.62 | 99.60 | 100.00 |
| 24 | 387 | 0.0033618 | 0.0060458 | 99.16 | 99.10 | 100.00 |
| 30 | 0 | 0.0000048 | 0.0000175 | 100.00 | 100.00 | 100.00 |
| 36 | 0 | 0.0000048 | 0.0000176 | 100.00 | 100.00 | 100.00 |
| 42 | 0 | 0.0000048 | 0.0000172 | 100.00 | 100.00 | 100.00 |
| 48 | 0 | 0.0000049 | 0.0000174 | 100.00 | 100.00 | 100.00 |

### Independent branches after memory correction

At b7f509c53d0 (.0363 h), both fixtures passed wide vs narrow on every logit and all 48 expert sets per token. All 16 separately writable branches also matched B1, including a nontrivial common prefix. Capture and warmup use the production trace allocation guard. Measured medians include vocabulary projection. Useful B1 DRAM floors count both terms of KV, the FP32 convolution history, and exclude multiply-read operands.

| Fixture | Scored | Mean KL | p95 | Top-1 | Prompt length / padded | Prompt ms | Decode prefix | B1 ms / floor ms | B16 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Short | 553 | .00000409 | .00000828 | 100% | 579 / 608 | 1543.60 | 512 | 49.8291 / 5.0949 | 180.5520 |
| SWE first | 1066 | .134326 | .402894 | 92.31% | 1066 / 1088 | 2460.44 | 1024 | 49.9323 / 5.1930 | 191.0545 |

The projection fix helps ordinary reasoning and leaves the unstable SWE choices. Next reduce the 72 K tile expert inputs in groups of eight (W13) and nine (W2). Each merge costs a tile add and clear, up to 18 such pairs for W13 and eight for W2, vs 1728 main matrix tile products at one wave. Preserve 15 additional activation tail bits in transport. Include explicit first changed expert positions and measure per-visit errors and gain on the wide replay. Estimate .05 h implementation, .045 h device.

### Grouping the eight product instructions

At 62e24eef764 local QKV with one 32-row term took 83.1 µs median per projection. Each worker's 576 HiFi4 tile products cost 27.31 µs at peak plus three add instructions over FP32 tiles. The read floor for 70 ordinary matrices of 72 BF16 tiles is 20.16 µs. The approximately 56 µs of scope to reduce per visit would be 2.69 ms across the model. First test the effect of handing the entire group to the arithmetic unit at once. The in-tree matmul_block_k assumes advancing tiles of A. For this case retain its state tracking and Blackhole throttling but unpack a stationary input tile and all eight successive weight tiles. The second variation tests the existing decoder bank sizes, increasing mask slots from two to three and the block per weight address handoff from eight to 24 tiles. PACK already overlaps UNPACK between handoffs. Verify both against every result from the streamed and current local controls at each of five visits. Estimate .06 h and .006 h device.

All three offline TRISC builds passed with the stationary input and three slots enabled. At d21bd758d99 the attention probe measured 1.22–1.49 ppm mean context error over the final 32 queries up through 64 pages. QK and PV each contributed about 1 ppm or less. At 256 pages both RVV products together still left 4.8 ppm. Check the length scale separately before considering another product change.

### Higher precision continuation

At 250b908cb56 (.0414 device h) on the corrected local four-way schedule with expert mask reuse, 128 rows took .345122 s (0.570% useful FPU), 4096 took 5.488015 s (1.220%), 32768 took 53.140468 s (1.157%). For 128 rows this is 228.5 ms below the observed wide expert-only latency projected from the initial 11.95 ms at visit 0 across 48 visits, before including other stages. First 384 serial teacher steps after prefill took 12.017 s including host validation (~31.2 ms/step). Last logits of cold and resumed continuations matched every bit of serial replay. Agreement with FP32 still fails, in particular on the first complete position bucket.

| Position | Scored | Mean KL | p95 | Top-1 % |
|---|---:|---:|---:|---:|
| 32767 | 1 | .064077 | .064077 | 100 |
| 32768–32895 | 128 | .047785 | .181205 | 89.84 |
| 32896–33023 | 128 | .001392 | .006633 | 98.44 |
| 33024–33151 | 127 | .002985 | .010144 | 97.64 |
| 33152–33279 | 52 | .001745 | .007706 | 98.08 |
| All | 436 | .015662 | .048737 | 95.64 |

Extend the stored-history intervention to the corrected two-half layout, and measure per-visit error and propagated route changes. The first suffix row's logit comes from the original prefill. Retain it in all comparisons. Estimate .06 h code, .07 h device.

CPU layout tests checked the signed residual, high and low order, all four shards, page boundaries, invalid configuration and exact reconstruction of 1, 127, 128, 129, 256 and 1023 rows. Each observed page is compared with its original FP32 history before replacement. Keep the cache checksum and final restoration test on the full tensor.

### Precision over fixed visit ranges

At b52c14e47dd (.0403 device h) every first segment retained exactly the routes of the full-precision device schedule. The final restoration recovered every logit and route on both fixtures. These eager seconds exclude final projection, and include host dispatch. Do not use as traced measurements. Boundaries are fixed across all inputs. At visit 9 the first changed set on the SWE fixture predates every nonzero switch under test, limiting the attainable improvement. The 30-visit and shorter switches are also distinguishable from full precision on the short fixture. No defaults changed.

| Fixture | Precise visits | Eager s | Changed sets | Mean KL | p95 | Top-1 % |
|---|---:|---:|---:|---:|---:|---:|
| agent_first | 48 | 1.54074 | 4630 | 0.13432608 | 0.40289351 | 92.308 |
| agent_first | 0 | 0.78027 | 14248 | 0.39666973 | 2.23020008 | 83.302 |
| agent_first | 18 | 0.77717 | 5111 | 0.12072427 | 0.44981517 | 91.651 |
| agent_first | 24 | 0.98036 | 4876 | 0.13190939 | 0.39320633 | 92.214 |
| agent_first | 30 | 1.10745 | 4729 | 0.13366120 | 0.40505211 | 91.651 |
| agent_first | 36 | 1.26495 | 4679 | 0.13474668 | 0.42810159 | 92.214 |
| agent_first | 42 | 1.42891 | 4639 | 0.13415519 | 0.40341615 | 92.308 |
| agent_first | 48 | 1.53838 | 4630 | 0.13432608 | 0.40289351 | 92.308 |
| short | 48 | 0.93958 | 1 | 0.00000409 | 0.00000828 | 100.000 |
| short | 0 | 0.72688 | 3959 | 0.01138037 | 0.02231574 | 97.649 |
| short | 18 | 0.74357 | 696 | 0.00103452 | 0.00432070 | 99.277 |
| short | 24 | 0.75538 | 407 | 0.00101203 | 0.00288918 | 99.458 |
| short | 30 | 0.72218 | 212 | 0.00033698 | 0.00070912 | 99.819 |
| short | 36 | 0.76258 | 61 | 0.00025273 | 0.00028495 | 100.000 |
| short | 42 | 0.87258 | 6 | 0.00003789 | 0.00001156 | 100.000 |
| short | 48 | 0.95845 | 1 | 0.00000409 | 0.00000828 | 100.000 |

At 7a51c055251 (.0133 h) distributed row changes matched all 24 rank and trace comparisons. Grouped coefficients, face operations and gate scheduling lowered the 2048-row visit 18 front / post mix from 3886.19 / 1203.67 to 3210.65 / 1017.53 µs. Scope is about 20 ms across 24 controlled visits. Use the dynamic traced measurement to choose further work. For the 512K allocation measure all stages at 128, 4K and 32K now with the same arithmetic and expert schedule as 250b908cb56. This also tests the actual timing ceiling of a run of the full length. Estimate .09 device h, including a second instrumentation pass and B16 branches.

### Activation correction independent of partial sums

At 55e2fca9511 (.0056 h) the isolated expert partial sum variant failed its first B1 result with relative error 63.43, gain 62.66 vs 1.0 and routing error 1.19 × 10⁻⁷. The control with ordinary accumulation passed. At that point the integrated arithmetic probe was already running. Reject this implementation of short expert sums. Keep the same accuracy limits. Run the activation correction separately on the original accumulation order, keeping earlier QKV and router improvements. Estimate .012 h submission and .045 device h. The post-activation BF16 pair contributes about two ppm of input error, of interest against errors of a few ppm from prior projections.

### Score margin attribution

At f391aadb2a8 (.0149 h device) the first residual was within 4.39 ppm median on short inputs but the failed expert summation caused 2.00 relative error after experts. At 27,210 changed selections the run scored KL 13.0072/21.6495 and 2.17% top-1, and repeated last logits differed in all 200,058 entries. Reject. At 6f68266469d (.0049 h) all 20 output checks matched the streamed control. Median times for two slots, grouped instructions, three slots at 24 tiles per handoff, and both were 84.54, 83.30, 96.98, and 97.26 µs. The instruction result is within variation. Use the two-slot schedule in subsequent trials where possible.

At 686998fe238 (.0074 h) 39/39 exact local WO and controller checks, 23,986,176 values. WO B16 82.90 → 41.54 µs, down 43.62 → 41.41 µs, up 42.41 → 27.47 µs. Estimated narrow savings 1.99 ms for WO and up to .36 ms for each controlled projection type, before overlap. At 9133f0bb0e7 the Q28 length scale reduced pre-gating error from 4.61 to 1.98 ppm at 32K. The speed helper rejected five replays. Do not infer its cost yet.

To locate the early route change, differentiate the FP32 gap between the eighth and ninth scores on the unperturbed trajectory, holding prior selections fixed. Use the first changed expert pair in the measured device run, zero-based visit 9 position 300. Replay one layer at a time from saved tensors including residual blocks. Require exact reproduction of the original CPU outputs. The independent gradients at each residual, normalized router input and output enable a signed, first-order attribution using device errors measured with upstream states restored. Estimate .12 h tooling, .06 h CPU, .03 h device. This diagnostic does not alter the model or scoring.

The four-thread CPU replay had 26 unequal entries out of 136448 router scores, maximum absolute difference 2.98 × 10⁻⁸. The saved CPU references for this sequence used five threads. Matching that count recovered the exact target scores, residuals and MLP inputs across all ten visits, and all nine intervening outputs. FP32 differentiation took 72.01 s (.0200 CPU h). At visit 9 position 300 the eighth and ninth biased scores are separated by 1.0281801 × 10⁻⁶. The norm of the derivative at the input to that layer is .12424, and .02742 at the embedding after propagating through all saved blocks. Future positions have exactly zero derivative. Verify the device's local error terms by restoring the input, attention residual, then the two-word MLP operand. Keep a natural run on each side to detect failed restoration. Compare the linear prediction with a full CPU router on the measured TT inputs. Estimate .04 device h.

### History correction with paired half words

9be56029506 (.0768 device h) restored all logits exactly. Every intervention included the original first logit at position 32767. Changed sets are counted on the 461 additional rows vs FP32.

| Replaced from FP32 | Changed expert sets | First changed visit / row in continuation | Mean KL | p95 | Top-1 % |
|---|---:|---:|---:|---:|---:|
| None | 2676 | 12 / 107 | .01566169 | .04873696 | 95.64 |
| Local | 2022 | 12 / 107 | .00459634 | .01634022 | 96.79 |
| Global | 2476 | 13 / 117 | .01498351 | .04119664 | 96.10 |
| Both | 344 | 24 / 337 | .00078564 | .00079558 | 98.85 |

The stored words themselves introduced ~0.16 ppm of K/V relative error on the FP32 input. By the first global visit 5, median actual K/V errors were 5.72/6.26 ppm but nine keys and thirteen values already exceeded 1%, starting near position 2858. At global visit 11 the corresponding counts were 1263 and 1602, median 140/188 ppm. At visit 17, counts 16273 and 19383. The precision of the historical activations matters more than the encoding. Retain the actual prefix states and margins using the same eight-thread fp32 run, and check exact equality to the prior reference on the suffix, all K/V histories and all logits. Estimate .04 h tooling, .50 h CPU from the 1209 s isolated reference plus shared bandwidth and about 44 GiB on disk.

### Long position scaling with route recording

The 32K CPU replay is in progress. At visit 0 alone, five rows have a gap under 2 × 10⁻⁶ between selected and excluded scores, with minimum 5.07 × 10⁻⁷. Trace the complete set of choices for every 2048-row chunk, using the existing per-visit route recorder. This adds 48 × 2048 × 128 = 12 MiB of writes per chip per chunk with an ideal write cost of 24.6 µs at 512 GB/s, plus separate readback. The trace is for diagnosis. Compare recorded and ordinary terminal logits before continuing. Apply the Q28 tau control on the same precise path, using both narrow and wide kernels. This calculation only changes full attention beyond 8192 and has no additional KV reads. Estimate .08 h tooling and .055 device h.

Started full FP32 record at 23:22:10 (estimate .75 h CPU). Require exact reproduction of every saved suffix, retained history and final output. Compare all 1,572,864 sets of eight experts through 32K across all four ranks with precise position scaling, checking last logits against the ordinary trace-free chunk and forced decode against prefill. Estimated .06 h device and .07 h tooling. At 546afce8913 the precise operand schedule without this change ran 27.63 ms at B1 or 22.47% of its own floor, a 16.63 ms regression versus the fast run. The floor increased by only .61 ms, leaving at least 16 ms of additional overhead to investigate.

### Precision cost on real history

546afce8913 (.0691 device h). Same paired history, masked expert, expanded output and controller and streamed masked QKV arithmetic as the continuation. The hybrid pool held 5136 physical pages per bank at context capacity 524288. After trace capture, 5,395,621,888 bytes were free per rank, largest contiguous block 5,385,079,808. The shared row and the last prefill row matched independent decode exactly at all three lengths. Decode stage entries are observed, DRAM floor and difference, in µs. Stage observations use the device clocks apportioned to the step with vocabulary projection and remaining overhead in the final column.

| Batch | Prefix | Step ms | DRAM ms | Utilization |
|---:|---:|---:|---:|---:|
| 1 | 128 | 23.4397 | 5.0212 | 21.42% |
| 1 | 4,096 | 24.5015 | 5.2913 | 21.60% |
| 1 | 32,768 | 27.6296 | 6.2088 | 22.47% |
| 16 | 128 | 134.5551 | 15.6551 | 11.63% |
| 16 | 4,096 | 150.1849 | 19.7757 | 13.17% |
| 16 | 32,768 | 187.5421 | 32.7529 | 17.46% |

| Batch | Prefix | Block mixes + gates + QKV | Attention + O | Two TP sums, conv, barriers | Router + experts | Tail + remaining |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 7906 / 1157 / 6749 | 6780 / 367 / 6413 | 1267 / 6 / 1261 | 6679 / 3041 / 3637 | 809 / 450 / 359 |
| 1 | 4,096 | 7917 / 1157 / 6760 | 7890 / 637 / 7253 | 1238 / 6 / 1232 | 6682 / 3041 / 3641 | 775 / 450 / 325 |
| 1 | 32,768 | 7909 / 1157 / 6752 | 10984 / 1554 / 9430 | 1248 / 6 / 1242 | 6679 / 3041 / 3638 | 809 / 450 / 359 |
| 16 | 128 | 13949 / 1157 / 12792 | 10030 / 735 / 9295 | 4412 / 92 / 4320 | 105267 / 13220 / 92047 | 897 / 450 / 447 |
| 16 | 4,096 | 13950 / 1157 / 12793 | 27251 / 5058 / 22193 | 4153 / 92 / 4060 | 103993 / 13018 / 90975 | 838 / 450 / 388 |
| 16 | 32,768 | 13954 / 1157 / 12797 | 77128 / 19738 / 57390 | 4180 / 92 / 4088 | 91187 / 11315 / 79872 | 1093 / 450 / 643 |

Prefill stage clocks include instrumented full replays and the next 2048 rows in isolation. The gap is against the larger of DRAM and FPU floors.

### Tokens 0 + 128

Uninstrumented 0.343681 s, 0.572% useful FPU utilization. The second replay took 0.342503 s, with 0.339928 s between stage clocks. Maximum marker 1.436 µs. Maximum rank spread 0.2746 ms.

| Part | Observed ms | FPU ms | DRAM ms | Gap ms |
|---|---:|---:|---:|---:|
| experts | 231.7318 | 1.3107 | 34.3649 | 197.3669 |
| front_qkv | 49.4334 | 0.4723 | 1.5787 | 47.8547 |
| attention | 24.7007 | 0.0159 | 0.1111 | 24.5896 |
| mlp_mix | 12.4318 | 0.0238 | 0.5551 | 11.8767 |
| project | 10.1869 | 0.1430 | 0.3686 | 9.8182 |
| mlp_tp_conv | 5.4029 | 0.0000 | 0.2246 | 5.1783 |
| attn_tp_conv | 5.3518 | 0.0000 | 0.2062 | 5.1456 |
| other | 0.6885 | 0.0015 | 0.4513 | 0.2372 |

### Tokens 0 + 4,096

Uninstrumented 5.490131 s, 1.220% useful FPU utilization. The second replay took 5.484558 s, with 5.459330 s between stage clocks. Maximum marker 1.448 µs. Maximum rank spread 0.8512 ms.

| Part | Observed ms | FPU ms | DRAM ms | Gap ms |
|---|---:|---:|---:|---:|
| experts | 2447.6358 | 41.9430 | 83.2372 | 2364.3986 |
| front_qkv | 1264.7143 | 15.1130 | 17.5343 | 1247.1800 |
| attention | 970.8732 | 4.5763 | 3.6777 | 966.2968 |
| mlp_mix | 271.3188 | 0.7626 | 16.0402 | 255.2786 |
| project | 198.4846 | 4.5756 | 1.8432 | 193.9090 |
| mlp_tp_conv | 152.6853 | 0.0000 | 7.0874 | 145.5979 |
| attn_tp_conv | 151.3874 | 0.0000 | 6.4976 | 144.8898 |
| other | 2.2308 | 0.0015 | 0.9372 | 1.2936 |

### Tokens 4,096 + 2,048

Uninstrumented 2.868438 s, 1.210% useful FPU utilization. The second replay took 2.867452 s, with 2.855288 s between stage clocks. Maximum marker 1.436 µs. Maximum rank spread 0.6330 ms.

| Part | Observed ms | FPU ms | DRAM ms | Gap ms |
|---|---:|---:|---:|---:|
| experts | 1218.2551 | 20.9715 | 38.4654 | 1179.7897 |
| front_qkv | 632.1767 | 7.5565 | 8.7671 | 623.4095 |
| attention | 616.9270 | 3.5166 | 2.0193 | 613.4104 |
| mlp_mix | 135.6521 | 0.3813 | 8.0201 | 127.6321 |
| project | 99.2527 | 2.2878 | 0.9216 | 96.9649 |
| mlp_tp_conv | 76.1730 | 0.0000 | 3.5450 | 72.6280 |
| attn_tp_conv | 75.7364 | 0.0000 | 3.2501 | 72.4863 |
| other | 1.1151 | 0.0015 | 0.4686 | 0.6465 |

### Tokens 0 + 32,768

Uninstrumented 53.122742 s, 1.157% useful FPU utilization. The second replay took 53.085190 s, with 52.885352 s between stage clocks. Maximum marker 1.530 µs. Maximum rank spread 1.4934 ms.

| Part | Observed ms | FPU ms | DRAM ms | Gap ms |
|---|---:|---:|---:|---:|
| experts | 19414.0883 | 335.5443 | 604.4515 | 18809.6368 |
| attention | 17142.6046 | 115.4947 | 37.9112 | 17027.1099 |
| front_qkv | 10118.5389 | 120.9040 | 140.2741 | 9978.2648 |
| mlp_mix | 2170.9269 | 6.1008 | 128.3213 | 2042.6056 |
| project | 1587.9209 | 36.6048 | 14.7456 | 1551.3161 |
| mlp_tp_conv | 1220.8384 | 0.0000 | 56.7173 | 1164.1212 |
| attn_tp_conv | 1212.5890 | 0.0000 | 51.9987 | 1160.5903 |
| other | 17.8452 | 0.0015 | 7.4978 | 10.3474 |

### Tokens 32,768 + 2,048

Uninstrumented 4.050756 s, 1.091% useful FPU utilization. The second replay took 4.050966 s, with 4.037989 s between stage clocks. Maximum marker 1.461 µs. Maximum rank spread 0.5137 ms.

| Part | Observed ms | FPU ms | DRAM ms | Gap ms |
|---|---:|---:|---:|---:|
| attention | 1776.3365 | 13.0067 | 2.9368 | 1763.3298 |
| experts | 1240.0554 | 20.9715 | 46.8402 | 1193.2153 |
| front_qkv | 632.5333 | 7.5565 | 8.7671 | 623.7662 |
| mlp_mix | 135.8031 | 0.3813 | 8.0201 | 127.7830 |
| project | 99.2362 | 2.2878 | 0.9216 | 96.9483 |
| mlp_tp_conv | 76.7977 | 0.0000 | 3.5450 | 73.2527 |
| attn_tp_conv | 76.1118 | 0.0000 | 3.2501 | 72.8618 |
| other | 1.1152 | 0.0015 | 0.4686 | 0.6466 |

### Scaled projection precision

At 9ff3e61f9a2 the extra W2 activation bits gave 100% top-1 on 553 short positions but 142 route differences, KL mean .00007394, p95 .00004727. On 1066 positions from the first SWE request, 4570 route sets differed starting at visit 9, position 300. KL mean .135076, p95 .435701 and 92.40% top-1. This leaves the same early defect. B1/B16 took 24.14/170.06 ms at 512. Hold off adopting the extra activation work.

Test fixed power-of-two scaling inside the 8-way dense schedule. The maximum RMS gain times sqrt(2304) was 648 across all 24 layers, maximum |QKV weight| .89844. Scale the leading term by 64, residual by 65536, weight by 32768. Thus the largest possible leading input is at most 41472 and its absolute rounding error before scaling back at most 16. The required product count, weight traffic, input bytes and mask scratch are unchanged with both terms masked. A single pass over the lower term instead of eight could save 7/16 of the matrix work on wide inputs but would require repacking the narrow input. Measure both errors. Estimate .05 h tooling and .01 h hardware. Record full-prefix differences at the same time as reference visits become available.

Integrate the scaled projection as an explicit test option on the original local-mask schedule. Estimate .13 h to implement, .06 h device. Reuse the 16-bit activation and weight storage. Preserve 32-bit accumulation and weight format in every other stage. Measure prefill, B1 and B16 costs against b7f509c53d0 and the updated scheduling control. Test replay, deactivation of the scale for all other products, route sets and logits. At 9ff3e61f9a2 (.0461 h), B1/B16 at 1024 were 24.214/180.154 ms and the 1066-token prefill took 1.7961 s. Every separate branch and prompt logit was exact against the same arithmetic. At 7a51c055251 the 16-row diagnostic exceeded the larger worker allocation's 130144-byte text limit by 96 bytes. A 1328 KiB worker allocation leaves another 40960 bytes for kernel text on the paired path.

### Paired attention schedule

Native checks on the scaled QKV change at 0abc7809b6e passed all six wide and narrow TRISCs after supplying the full polynomial and low relative projection flags to the standalone compiler. Keep the hardware test queued. At 895c4e8b9bc (.0394 device h) nine scheduling choices retained identical attention outputs on both local and global visits after 32K with 512 new queries. Best enabled cached operand masks, pipelined loads and stores, register conversion and exponential, hardware loops, double buffering and relative profile reuse. Measured local 2.300 → 1.348 ms, global 43.366 → 16.968 ms. Applying .586–.391 time ratios to the previous 17.14 s total for attention gives 7.1–10.4 s potential savings for the 32K prefill. Add dynamic prefill checks at the first and last 2048 rows, all ranks and block outputs, assignments and final logit, with the original scheduling and Q28. Estimate .045 h tooling, .07 h hardware.

### Error propagation on the first SWE request

At ca69da43d6f (.0216 h), replaying FP32 routing on the actual normalized input at visit 9 position 300 changed the margin from +1.02818 to −1.28150 millionths. At that input the linearized margin was −1.32967, and with each layer independently restored the sum predicted −.84746. The router itself retained the FP32 expert when the layer started from the original input. The error has built up by then. The complete final state and all assignments were bitwise reproduced after removing the interventions. Separate the contributions from just rounding normalized Q, K and V inputs, the gated context and expert input in the FP32 reference. Use the same derivative and correct normalization, testing paired BF16 and scaled binary16 without the device matrix products. Estimate .04 h tool and .02 h CPU.

All numbers in millionths of the score gap. The last column of terms includes only MLP input rounding at the target visit, and the expert branch including activation rounding on previous visits. Contributions are first-order estimates around identical FP32 inputs.

| Visit | Attention branch | MLP mix | Experts or rounding | Total |
|---:|---:|---:|---:|---:|
| 0 | -0.10517 | -0.00522 | -0.10030 | -0.21068 |
| 1 | -0.11878 | +0.00465 | -0.14931 | -0.26344 |
| 2 | -0.18844 | -0.01505 | -0.08874 | -0.29223 |
| 3 | -0.14076 | -0.00270 | -0.09920 | -0.24266 |
| 4 | -0.13699 | +0.01218 | -0.17719 | -0.30200 |
| 5 | -0.09314 | -0.00196 | -0.03092 | -0.12603 |
| 6 | -0.04176 | -0.01586 | -0.12726 | -0.18488 |
| 7 | -0.42172 | +0.07698 | -0.16373 | -0.50847 |
| 8 | +0.10728 | -0.09550 | +0.21334 | +0.22511 |
| 9 | +0.21213 | -0.43716 | +0.25381 | +0.02877 |

Rounding paired BF16 activations at the unperturbed values gives shifts of −.20458, +.00810, +.10484, +.26505 and +.29932 millionths for Q, K, V, gated context and expert input respectively. The sum is **+.47272**, opposite the measured shift. Scaled binary16 reduces the combined rounding estimate to +.00824. CPU .00762 h. The negative contributions from both branches in the first eight visits merit checking each operation, in particular shared operations such as TP and residual convolution. Save projections, gated context, both rank sums before exchange and both residuals, with inputs restored at exactly the same sites. Require all original checks and all rank tensors finite. Estimate .04 h tooling, .035 h device, .03 h CPU.

### Earliest divergences over 32K

At ef449ab7507 (.0539 device h) Q28 scaling and full-prefix recording took 53.123 s prefill excluding record reads. Four ranks selected identical ordered lists, with identical terminal logits after uninstrumented replay. Teacher forcing, full-suffix prefill and resumed suffix still agree exactly. KL mean .016539, p95 .060063 and top-1 96.10% vs .015662 / .048737 / 95.64%. The first complete bucket (32768–32895) scores .048757 / .188319 / 90.63%. Remains outside bounds. The first changed choice was at position 11220 in the first visit, with .50664 millionths between #8 and #9. The next four changes at visit 2 were at 12070, 14051, 26382 and 26590. The first of these was 850 tokens after the previous change and had a much larger margin of 27.17 millionths. The change at 2858 that already affects the first global keys started at visit 4. Through visit 17, 14047 of 589824 sets differed and 7033 positions had changed at least once.

At 8a9b7287d34 (.0052 device h) scaled input term reconstruction reduced relative error from 2.42–2.62 ppm to .043–.045 ppm. Largest weight error .000026 ppm. After matrix multiplication and FP32 addition of eight independent results on visits 0/5/18/47, paired BF16 errors were 1.461/1.571/1.375/1.670 ppm, scaled binary16 errors 1.593/1.650/1.459/1.798 ppm. The residual alone can use an ordinary matrix product with <.001 ppm change in the norm of the error on the scaled schedule. Keep both terms masked for the integrated four-way test to match narrow.

Next test uses 4 or 8 independent partials with 6 through 10 leading fraction bits. With 6 bits on the left, a two-phase product might be exact. At 576 tiles per worker this reduces the high-term floor from 27.31 to 13.65 µs and leaves the 20.16 µs shared weight read floor. Estimate .06 h implementation, .015 h device. Activation rounding and accumulation may move oppositely. Check the whole projection against double using the unchanged inputs. The saved-gradient replay for within-layer attribution matched all ten attention outputs, residuals and MLP inputs in FP32 in .007 h before loading any device errors.

### Router work distribution

At 0abc7809b6e (.0449 h) both paths and all independent trials agreed on every route and logit. The 579-token prefill took .93173 s and B1/B16 at 512 took 23.90/135.47 ms. The first SWE request took 1.5610 s prompt and 23.99/144.10 ms decode at 1024. KL short .00000409/.00000821, 100% top-1, one changed set. Agent request .121749/.355792, 92.87%, 4332 changed sets starting at (9,300). Keep the scaled version diagnostic only. At d37fc57c935 (.0156 h) local WO and controllers passed narrow vs wide outputs on visits 18, 23, 0 and 47 with 1328 KiB of worker L1.

For B1 at 32K, expert work including routing at 546afce8913 costs 6679 µs against 3041 µs floor. Four workers each consume 576 BF16 tiles, 1.18 MB per visit after expansion. The useful router bandwidth floor is only 1.15 µs for four ordinary stripes, while even the expanded DRAM floor is 9.22 µs and the existing four-worker FPU floor is 27.31 µs. Split among sixteen workers to cut the compute floor to 6.83 µs. Target .87 ms/step from the gap between matrix and expanded DRAM floors before extra synchronization, with room for a further gain from lower per-worker NoC load. Transmit each worker's one 4096-byte partial to its stripe owner. Reuse the empty schedule area, retain the exact high and low lane sums, add in the same order and use the same sigmoid. Check against the identical single-worker sums and FP32 across the five visits and both batch sizes. Estimate .10 h implementation and .02 h device.

### Capacity with local weight masks

Use the first 32768 real tokens, earlier intermediate lengths and private branches with an allocation for 786432 tokens. Each rank adds 2048 physical pages × 8 banks × (6144 raw bytes + 262144 KV + 55296 residual convolution bytes) = 5,301,600,256 bytes. With 5,395,621,888 free previously and 990,904,320 bytes recovered by dropping the redundant zeros from WO and controllers, projected headroom is 1,084,925,952 bytes before allocator effects. This capacity check precedes any run that actually fills the full allocation. Keep four-way partial sums and the Q28 length factor. Use the local WO and control schedule from d37fc57c935, faster validated stripe phases and the separate grouped TP reductions. Expected savings at B1 of order 2 ms WO and .5 ms controller, up to 27% of the 12.29 s front/mix prefill time at 32K. Estimate .05 h setup, .09 h device.

At ecf3a420b14 (.0484 h) the 12-option attention combination passed 32768 + 512 at 13.77 ms global, 1.082 ms local. It failed one-row checks at pages 64/65/128/256/8192 and the 32765 + 2039 resumed case for both global and local attention. Leave off. At ef449ab7507 the expert partial-sum experiment with a new accumulator per W2 expert had gain 59.95 at visit zero. Keep that off too. The new 16-worker router uses a different buffer and keeps the expert math unchanged.

#### Full 32K comparison and precision schedule

80055fa6564 took 0.0575 device hours. With the pipelined wide attention schedule 128, 4096 and 32768 tokens took 0.342782, 5.047565 and 43.79336 s (0.574%, 1.327%, 1.404% FPU). Saved 9.33 s at 32K against 7.1–10.4 predicted. All 1,572,864 ordered expert sets match ef449ab7507, with all 20 block × rank tensors equal bitwise in both the first and last 2048 prompt rows. Teacher-forced, cold and resumed logits also match the previous run exactly. Awaiting narrow and unaligned comparisons before promotion.

bfa10633580 (0.023 device h) decomposed the first SWE margin change using local errors with restored FP32 inputs and the reference gradient. Signed parts in millionths are QKV −0.1813, context −0.0402, output projection −1.1098, attention residual −0.0038, experts −0.7337, MLP residual +0.0104 and final mixture +0.1355. Concentrate on the two large products before spending on other components. Try the first four whole banks with high arithmetic, retaining FP32 history and the high router throughout, 0.07 h tooling and 0.06 h hardware estimated. Prior 24-visit short top-1 simulation was 99.46%. Forecast half the high arithmetic penalty removed and 4.508 GiB per rank saved for a 1M pool.

#### Sign of the projection error

Measured the error relative to the exact FP64 product on the actual stored inputs and BF16 weights, with the same comparison on the reference's original inputs. At visits 0 through 3 the projection mean errors were all positive, +3.638, +3.677, +3.929, +3.790 ppm of output RMS. Overall RMS relative errors 4.354, 4.282, 4.501, 4.289 ppm. CPU means <0.001 ppm in magnitude, RMS 0.242–0.257 ppm. The complete expert result also has a large positive component (+2.455, +2.521 and +2.439 ppm in the first three visits). This direction predicts a negative shift in the sensitive margin via the derivative. CPU analysis 0.013 h.

Sign trial, estimate 0.06 agent h and 0.05 device h. Multiply each odd TP rank's WO and W2 shards by −1 on upload. Replace the first two adds with subtraction, leaving the tree, mathematical product and DRAM floor unchanged. No extra multiply or synchronization in a forward pass. Equal directional bias would cancel. The visit 1 projection would have 2.194 ppm scatter left if that were the only change. Expect near-neutral speed and a smaller signed error. Check both ordinary and vector summation, wide against decode and against FP32. The active dense path uses local masks and four partial accumulators, which can also reduce the original expanded-bank bias.

#### High and low projection terms

At bec9b4b46c3 (.0061 h), QKV RMS errors in ppm against FP64 from the original FP32 inputs were as follows. Four vs eight denotes independent accumulation groups, not the number of masked lanes (eight throughout).

| Visit | 10 fraction bits, four | 6 bits, four | 6 bits, eight | Four, high HiFi4 / HiFi2 µs |
|---:|---:|---:|---:|---:|
| 0 | 3.142 | .664 | .433 | 83.82 / 84.06 |
| 5 | 3.112 | .666 | .474 | 82.58 / 82.57 |
| 18 | 2.798 | .576 | .395 | 82.72 / 83.03 |
| 47 | 3.466 | .782 | .483 | 83.51 / 82.57 |

The six-bit HiFi2 high products were bitwise identical for both group counts. The saved 13.65 µs of matrix arithmetic did not shorten the critical path, so leave HiFi4 on. Try this split in the existing four-group kernels, using a single RNE step to prevent double rounding. Scale the low word by 8192 here (65536 in the microfixture) to cover any residual up to 4 given the 648 normalized activation bound. The high-product scale stays 2²¹ and the low product scale becomes 2²⁸. Expect QKV error below one ppm on real activations and near-neutral speed. Budget .045 agent hours and .05 device hours. Compare to the other signed trial before adding any schedule improvements.

All six TRISC compilations for wide and decoder passed with opposite TP signs, six-bit leading operands and local controller, QKV and WO masks. Job 74228b32e23 (.0518 h) established bitwise equivalence for the nine-option wide schedule on individual rows through 1M by repeated pages, across B1 and B16, and on actual unaligned and resumed segments (32765+2039, 32768+2048) in both attention types. The combined experiment exited nonzero when two later diagnostic sets including the tiled bias operation diverged. Those sets remain excluded.

#### Multiple waves of expert work

2673ee67ab2 stopped on B16 visit zero (.0457 h to watchdog exit). For B1 all outputs matched and grouping cut scheduled time 35.14 to 16.85 µs and stage 471.69 to 454.08 µs, .85 ms extrapolated across 48 visits vs .87 ms predicted. Disallowed for serving until all tests pass. The unclean exit triggered the locked triage, process-group kill and board reset path. At B16 there are seven expert waves vs one at B1. CB49 was used by both the writer in routing and UNPACK in later waves. All 64 router workers across ranks stopped after pushing two activation tiles to CB46. All 224 other workers pushed three. All consumed exactly 144 tiles of CB47 and had 2 pushes and 1 pop on CB49. On the router workers this counts the initial routing transfer, so the second expert partial could not advance. Reuse the writer-only score queue for the initial transfer. Pack a full two-tile rotation to retain score offsets and leave CB49 with its single consumer for all waves. Same acceptance test, .04 agent and .04 device h estimated.

At the first 37 prefix visits a CPU router-only diagnostic took .039 h. On unchanged FP32 MLP inputs, computing the matrix in FP64 then sigmoid in FP32 changed three selections out of 1,229,473 (two at visit 7, one at visit 23). Rounding MLP inputs to a BF16 pair before this calculation changed six, compared to three with a scaled binary16 pair. Applying sigmoid in double then narrowing before adding bias gave the same counts. At v0 row 11220 the winning margin (millionths) was .5066 in FP32, .4321 using a double dot product and .3725 with BF16-paired activations. The isolated rounding did not cause that selection to change.

#### Contraction lanes in the token dimension

Estimate .075 agent h and .01 device h. One and two live tokens leave enough room in a 32-row tile to expand each token into two activation terms and eight disjoint K classes. A single multiply by the original matrix then yields the same eight independent sums per term as a wide kernel grouping by contraction index modulo eight. This changes summation order from the previous four K ranges. First require that row and destination groupings give identical sums with both BF16 and binary16, and check against the full FP64 product. The decoder projection FPU floor falls from 27.31 to 3.41 µs. With the same 20.16 µs DRAM floor the theoretical gap to the measured 83.1 µs is 62.94 µs per visit, or 3.02 ms across the model. The first probe uses prebuilt input tiles and measures the multiplication alone. Account for the row preparation and final reduction in the integrated test.

At 4096 tokens, 9d4659e9c54 spent 3.536 ms in QKV vs a useful bandwidth bound of .930 ms. With other costs fixed, reaching that bound would shorten 22.51 ms to 19.90 ms. Compare b5544ebef7e with the pipelined attention control over all 1,572,864 prefix positions × visits followed by the original 32K teacher-forced and resumed tests, contingent on the short and independent decode checks. Estimate .02 h analysis and .06 h device.

#### 786432 capacity and 32K timing at 9d4659e9c54

The larger hybrid pool left 1,082,271,744 B free per rank after capture, within 0.25% of the forecast (0.0693 device h). This run filled only 34816 positions. The B1 logits matched the first of 16 independent branches. The last cold row at each boundary also matched sequential decode, including after prefill restored the partially overwritten page. This trial deliberately retained the earlier attention schedule to measure the other changes. At B1 32K vs 546afce8913, 27.6296 to 25.6714 ms saved 1.9582 ms. Attention and output projection together saved 1.765 ms and TP 0.382 ms. The mixes and QKV regressed 0.193 ms. That falls short of the anticipated 2.5 ms net. At 32K prefill the two mix stages dropped 12.289 to 11.661 s (5.1% vs a 27% ceiling), while WO cost an additional 13.6 ms. Prefill overall took 51.3124 s vs 53.1227 s.

Below, stage triplets are measured, DRAM bound and excess in microseconds. Critical-path stage totals use unrounded times for arithmetic. Layers can overlap work internally. B1 32K spends 3.5361 ms on QKV, .3573 ms on clip, 7.5656 ms on attention and 1.2965 ms on WO.

| Batch | Prefix | Step ms | DRAM ms | Utilization |
|---:|---:|---:|---:|---:|
| 1 | 128 | 21.4364 | 5.0212 | 23.42% |
| 1 | 4,096 | 22.5110 | 5.2913 | 23.51% |
| 1 | 32,768 | 25.6714 | 6.2088 | 24.19% |
| 16 | 128 | 131.0894 | 15.5929 | 11.89% |
| 16 | 4,096 | 147.5717 | 19.7757 | 13.40% |
| 16 | 32,768 | 185.7921 | 32.7995 | 17.65% |

| Batch | Prefix | Block mixes + gates + QKV | Attention + O | Two TP sums, conv, barriers | Router + experts | Tail + remaining |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 8108 / 1157 / 6951 | 5026 / 367 / 4659 | 857 / 6 / 851 | 6694 / 3041 / 3652 | 752 / 450 / 302 |
| 1 | 4,096 | 8106 / 1157 / 6949 | 6084 / 637 / 5447 | 853 / 6 / 847 | 6691 / 3041 / 3650 | 777 / 450 / 327 |
| 1 | 32,768 | 8102 / 1157 / 6945 | 9219 / 1554 / 7665 | 866 / 6 / 860 | 6679 / 3041 / 3638 | 805 / 450 / 355 |
| 16 | 128 | 13263 / 1157 / 12106 | 8234 / 735 / 7498 | 3642 / 92 / 3550 | 105035 / 13158 / 91877 | 916 / 450 / 465 |
| 16 | 4,096 | 13296 / 1157 / 12140 | 25418 / 5058 / 20359 | 3526 / 92 / 3434 | 104238 / 13018 / 91220 | 1093 / 450 / 643 |
| 16 | 32,768 | 13250 / 1157 / 12093 | 75360 / 19738 / 55622 | 3851 / 92 / 3759 | 92346 / 11362 / 80984 | 985 / 450 / 535 |

### Tokens 0 + 128

Uninstrumented 0.332169 s, 0.592% useful FPU utilization. The second replay took 0.330740 s, with 0.328488 s between stage clocks. Maximum marker 1.455 µs. Maximum rank spread 0.2681 ms.

| Part | Observed ms | FPU ms | DRAM ms | Gap ms |
|---|---:|---:|---:|---:|
| experts | 231.8479 | 1.3107 | 34.3649 | 197.4830 |
| front_qkv | 45.6830 | 0.4723 | 1.5787 | 44.1044 |
| attention | 24.7038 | 0.0159 | 0.1111 | 24.5927 |
| mlp_mix | 10.0798 | 0.0238 | 0.5551 | 9.5246 |
| project | 7.7402 | 0.1430 | 0.3686 | 7.3715 |
| mlp_tp_conv | 3.9455 | 0.0000 | 0.2246 | 3.7209 |
| attn_tp_conv | 3.8003 | 0.0000 | 0.2062 | 3.5941 |
| other | 0.6871 | 0.0015 | 0.4513 | 0.2358 |

### Tokens 0 + 4,096

Uninstrumented 5.261574 s, 1.273% useful FPU utilization. The second replay took 5.257267 s, with 5.231440 s between stage clocks. Maximum marker 1.448 µs. Maximum rank spread 0.9983 ms.

| Part | Observed ms | FPU ms | DRAM ms | Gap ms |
|---|---:|---:|---:|---:|
| experts | 2448.8265 | 41.9430 | 83.2216 | 2365.6049 |
| front_qkv | 1197.3442 | 15.1130 | 17.5343 | 1179.8099 |
| attention | 970.8905 | 4.5763 | 3.6777 | 966.3141 |
| mlp_mix | 259.7861 | 0.7626 | 16.0402 | 243.7459 |
| project | 200.1656 | 4.5756 | 1.8432 | 195.5900 |
| mlp_tp_conv | 77.1796 | 0.0000 | 7.0874 | 70.0922 |
| attn_tp_conv | 75.0163 | 0.0000 | 6.4976 | 68.5188 |
| other | 2.2309 | 0.0015 | 0.9372 | 1.2937 |

### Tokens 4,096 + 2,048

Uninstrumented 2.755214 s, 1.260% useful FPU utilization. The second replay took 2.752657 s, with 2.740861 s between stage clocks. Maximum marker 1.451 µs. Maximum rank spread 0.9717 ms.

| Part | Observed ms | FPU ms | DRAM ms | Gap ms |
|---|---:|---:|---:|---:|
| experts | 1217.4648 | 20.9715 | 38.3566 | 1179.1082 |
| attention | 616.9226 | 3.5166 | 2.0193 | 613.4060 |
| front_qkv | 598.9040 | 7.5565 | 8.7671 | 590.1368 |
| mlp_mix | 129.9877 | 0.3813 | 8.0201 | 121.9676 |
| project | 100.0888 | 2.2878 | 0.9216 | 97.8010 |
| mlp_tp_conv | 38.6687 | 0.0000 | 3.5450 | 35.1237 |
| attn_tp_conv | 37.7088 | 0.0000 | 3.2501 | 34.4588 |
| other | 1.1158 | 0.0015 | 0.4686 | 0.6472 |

### Tokens 0 + 32,768

Uninstrumented 51.312399 s, 1.198% useful FPU utilization. The second replay took 51.258371 s, with 51.061989 s between stage clocks. Maximum marker 1.496 µs. Maximum rank spread 1.3238 ms.

| Part | Observed ms | FPU ms | DRAM ms | Gap ms |
|---|---:|---:|---:|---:|
| experts | 19422.6314 | 335.5443 | 604.7937 | 18817.8378 |
| attention | 17141.1317 | 115.4947 | 37.9112 | 17025.6370 |
| front_qkv | 9580.9074 | 120.9040 | 140.2741 | 9440.6332 |
| mlp_mix | 2079.7232 | 6.1008 | 128.3213 | 1951.4019 |
| project | 1601.4722 | 36.6048 | 14.7456 | 1564.8673 |
| mlp_tp_conv | 612.5357 | 0.0000 | 56.7173 | 555.8184 |
| attn_tp_conv | 605.7332 | 0.0000 | 51.9987 | 553.7345 |
| other | 17.8542 | 0.0015 | 7.4978 | 10.3564 |

### Tokens 32,768 + 2,048

Uninstrumented 3.947683 s, 1.120% useful FPU utilization. The second replay took 3.935309 s, with 3.922969 s between stage clocks. Maximum marker 1.439 µs. Maximum rank spread 0.5541 ms.

| Part | Observed ms | FPU ms | DRAM ms | Gap ms |
|---|---:|---:|---:|---:|
| attention | 1775.8564 | 13.0067 | 2.9368 | 1762.8497 |
| experts | 1240.8107 | 20.9715 | 46.8168 | 1193.9939 |
| front_qkv | 598.8805 | 7.5565 | 8.7671 | 590.1133 |
| mlp_mix | 130.0501 | 0.3813 | 8.0201 | 122.0300 |
| project | 100.1199 | 2.2878 | 0.9216 | 97.8321 |
| mlp_tp_conv | 38.4774 | 0.0000 | 3.5450 | 34.9325 |
| attn_tp_conv | 37.6573 | 0.0000 | 3.2501 | 34.4072 |
| other | 1.1162 | 0.0015 | 0.4686 | 0.6476 |

#### Full prefix comparison at 32K

The CPU reference reproduced the saved suffix, prior K/V, hidden states and logits bit for bit, 2743.10 s (.762 h vs .75 forecast). On the same FP32 MLP inputs through all 48 visits and all 33229 positions, including the suffix, the double-precision router product changed 4 of 1,594,992 expert sets. Using BF16-paired inputs changed 10 and scaled binary16 pairs changed 4. Counts were unchanged when computing sigmoid in double and rounding before the bias. The final 11 visits took .011 h to check. These are independent counterfactuals. The reference remained FP32.

The actual stored choices of ef449ab7507 and 80055fa6564, as unordered sets, diverged from FP32 in 310808 of 1572864 prompt rows × visits. A total of 32042 distinct positions changed at least once. At visits 5, 11, 17, 23, 29, 35, 41 and 47 respectively, 4, 504, 1740, 7201, 6462, 11302, 10334 and 10873 sets differed out of 32768. Arithmetic outside the final router and the propagation of early changes matter much more than casting the input at that final step.

#### Expert masks on the weight side

At b5f804934fe (.0176 device h) the two sides of fully masked multiplication gave identical narrow results at all five visits but large differences in throughput. Median B1 stage went from 139.72 to 242.65 µs. B16 went from 4572.93 to 1435.15 µs. Keep the activation masks on one row. Switch to weight masks at larger batches and on prefill. This is also an accuracy trial, as it masks the lower term at every shape, unlike earlier full-model runs. Compared with the prior partially masked B16 block at 3177 µs for 51 experts, 1635 µs for the same visit suggests a 74 ms saving over 48 visits before accounting for different expert populations. Estimate .04 h setup and .06 device h. No default change pending full validation.

#### Split schedule result

At 17392143b38 (.0353 device h) the first 24 high visits followed by the lower-cost arithmetic gave short 553 mean .001266, p95 .003823 and top-1 99.638%, with 446 changed expert sets starting exactly at visit 24. The 579-token prompt took .60237 s. Decode at 512 took 16.0207 / 85.7292 ms B1/B16 with B1 floor 5.0703 ms. On 1066 SWE positions there were 4755 changed sets starting at (9,300), mean .131105, p95 .451242 and top-1 92.120%. Prompt 1.01958 s and B1/B16 at 1024 16.1317 / 91.4713 ms, B1 floor 5.1439 ms. All independent branches, narrow and wide logits and routes matched. The first SWE change predates the precision boundary.

#### Four-way row layout

The eight-term isolated comparison is queued. Independently try a four-way alternative on the full graph. In the full schedule eight separate terms per high and low row would require 16 full-tile accumulators where there are only eight. Use four accumulators per term in wide and in B16 and intermediate batches. In B1, generate two complementary input matrices with one nonzero per group of eight in each of four rows on each face. Store one in the usual input, the other in the 72-tile bank that received activations. Expand the compact stripes in reverse order to preserve unread inputs and hold both reservations until their last use. Each original weight tile is used twice. Per worker, the matrix floor is now 144 × 64 cycles, 6.83 µs vs 27.31. The 20.16 µs weight bandwidth bound still dominates. The useful bound is the 2.61 ms gap from the integrated QKV clocks, without additional DRAM traffic or L1 storage. Estimate .10 h development and .05 device h. Test all logits against the wide lane grouping and measure the effect on expert sets and comparisons with FP32.

All six offline device compilations passed with folding, paired attention, local WO, local control, binary16 operands and signed TP.

#### First signed result

At b5544ebef7e (.0332 device h), 72 of 27792 short expert sets differed from FP32 starting at (26,293), mean KL .00012066, p95 .00002536, top-1 100% on 553 positions. Prompt .88590 s for 579, step 21.9228/132.142 ms for B1/B16 at 512. On the SWE prompt, 6753 of 51168 sets changed. It retained the original expert at (9,300) but diverged at (10,149), two experts 108 and 57 separated by 1.01328 millionths in FP32. This is a larger error overall, mean .140044, p95 .539285 and 90.62% top-1. Prompt 1.47685 s for 1066 and steps 22.0039/141.326 ms at 1024. Wide, single and grouped traces agreed exactly with one another. Retain as a diagnostic while locating the numerical error. The scale of independent noise corresponding to one boundary width at the first two flips was 9.281 and 8.067 ppm respectively.

Estimate .05 h analysis, .025 h CPU and .03 h board for a second propagation test. Use the same FP32 derivatives and saved intermediates, undoing the rank sign on host copies only for the product check. Estimate what further input precision could save. In parallel, the distributed controller and QKV schedule at abef0906147 took .0199 device h, all 24 comparisons exact. At 2048 tokens on visits 18 and 23, front fell 18.91/19.27 to 6.80/7.00 ms, MLP mixing from 4.32/4.30 to 1.38/1.37 ms. Forecast 5.8 seconds saved at 32K from the 24 controller visits alone.

#### Range checks and integrated schedule

At the second expert boundary the derivative norm at the embedding was .03369 (83.11 s CPU). Casting only the inputs to two BF16 terms in the exact derivative gives a signed margin shift of −.40152 millionths. Its Q, K, V, output-input and MLP parts were −.00184, +.05374, −.28173, +.12509, −.29678. Two scaled binary16 terms instead gave −.000739 in total on the reference activation test (.006 h). The input representation is only part of the error.

Full 24-layer host range scan, estimate .03 h and measured .019 h. For the 7077888 nonzero router coefficients, multiplying by exactly 65536 fits all values in the normal binary16 range. The smallest magnitude is 1.20781e−9 and largest .56640625. For W13 the 15371060403 nonzero coefficients range from 2⁻²² to 2688 and the W2 range is 2⁻²¹ to 2688. No common multiplier can preserve the extremes. Use the original inner scale in the 20 NVFP4 layers and multiply by 256 on the four MXFP8 layers when encoding W13. The largest possible normalized MLP input magnitude from the learned gains is 246, leaving room for the two-term projection scaling.

At b5f804934fe the simultaneous attention diagnostics took .0522 device h. The combined job failed the additional tiny and grouped cases, kept disabled. At B1 on 2048 local and 32768 full, the five normal-geometry options matched exactly. They took 67.159 and 431.027 µs against 93.160 and 553.191 µs (KV floors 4.092 and 131.072). Project 40 × 26 + 8 × 122 µs = 2.02 ms off B1 at 32K before overlap. Integrate these with the distributed local controller and ordinary rank signs in a diagnostic, .05 agent and .06 hardware hours estimated. Compare all 16 branches and both prompt shapes before keeping these options. The attention-only options are specific to decode.

#### Router recovery and row verification

At 86ac257b18b (.0138 h), all 20 comparisons passed using only CB44 for writer transfers. At visits 0, 5, 18, 23 and 47 the median B1 savings from the distributed router were 17.75 µs vs 18.1 forecast, equivalent to .852 ms over 48 visits, and 20.41 µs at B16. No further stall. At 4ade3806a51 (.00425 h) all 32 spare-row QKV comparisons were exact. Folded BF16 49.96–51.26 µs, 1.37–1.67 ppm error vs FP64. Scaled six-bit high plus binary16 remainder 50.26–50.72 µs, .391–.481 ppm. Against the 83.1 µs single-term projection this saves about 32.5 µs of 62.94 µs theoretical headroom. These are pre-expanded inputs. Against the 166.8–178.4 µs pair of full 32-row kernels, this measurement uses only two tokens.

The six-bit signed path 3ddea475485 (.0372 h) changed 88 short sets and 6755 SWE sets. 553 short mean .00012965, p95 .00003569 and 100% top-1. SWE .140024, .539547, 90.62%, still first change at (10,149). The 579 and 1066 prompts took .90183 and 1.50510 s and B1/B16 steps took 21.921/132.6816 ms at 512 and 21.9699/141.943 at 1024. Every branch and all grouped comparisons matched. The projection-only change is insufficient.

#### Byte accounting

Estimate .05 h and .01 h CPU for descriptors and tests. With six instead of eight 128×128 BF16 matrices per paired page, a 9232-page, eight-bank pool saves 4,840,226,816 bytes. Against the observed free space at 786432 that projects 620,898,304 B free per rank at 1M. The B1 32K read floor for correction data falls by .303064 ms before decompression. Propagate the exact physical stride for both forks and counters, reject mismatched geometry. The attention implementation at e57f541557a is still under standalone test. Wait for that result before full model runs.

### Expert input precision and integrated relocation check

The CPU scan over all 24 physical layers completed in 75.46 s. Inner W13 tiles round trip exactly through normal binary16 with exponent shifts 0 on layers 0–19 and 8 on 20–23. Router matrices admit shift 16. Use the same paired six-bit high and ten-bit residual activations as QKV, undo the shifts in the existing two-term merge and compensate W13's weight shift in its outer scale. Two additional multiplies per vector in 3 tiles per active wave should cost under 0.1 ms over 48 batch-one visits. The v10 p149 FP32 sensitivity check predicts removal of about 0.30 millionths of margin error from MLP input rounding. Estimate 0.24 h including a full model comparison.

The integrated weight-mask trial aa1f9fe30e5 reached a loader assertion before producing a score. Disassembly of TRISC1 shows an unpaired HI20 for the residual callback at 0xe4a0 on a branch to 0xcecc. Keep the small SFPU wrapper out of line for weight masks to avoid sharing a low address instruction across branches. Expected cost under 10 µs over the model at batch one. Estimate 0.05 h, verify with the integrated job.

#### Signed QKV partials

273546c8633 passed six offline builds for the scaled expert inputs. The job before that needed the 180 s idle watchdog after the address relocation failure and took .0731 device h before recovery. The next probe 8e592ac8f53 (.0011 h) exited on CLI ordering before opening the mesh.

In ten visits on restored FP32 inputs, Q/K/V projection biases averaged 1.016, .977 and .893 ppm relative to output RMS (overall errors 2.375, 2.148, 1.997). The sink bias is 1.265 ppm out of 1.644. Even with no other improvement, cancelling this component would lower these errors by 10–37%. Estimate .06 h implementation and .04 device h. Negate the odd contraction indices in the stored weights, then subtract the two corresponding partials in the existing tree. Four lane groups, same bandwidth, no extra additions. Estimate under .05 ms additional SFPU initialization time B1 over the model, zero change in the folded reduction cost. Check odd and even signs by reconstructing the original product exactly with FP64 inputs.

#### TP sign and folded row results

b5544ebef7e on the 32768 prefix, .0421 device h. Time .33918, 4.82013, 41.93750 s at 128, 4096, 32768. 288766 expert sets out of 1572864 changed at 31723 distinct positions. First at visit 0, row 11220 again. At visits 5, 11, 17, 23, 29, 35, 41, 47 the counts were 6, 397, 1489, 6279, 5914, 10643, 9802, 10369. The 436 teacher scores had KL mean .008117 p95 .039302 and top-1 96.79%, vs .016539 / .060063 / 96.10% without the sign change. By 128-position bucket after 32K the mean / p95 / top-1 % values were .020237/.092801/92.19, .001666/.008258/97.66, .004160/.016560/100, .001991/.009318/98.08 plus the single preceding position .103463 and exact top choice. First bucket still below the goal.

5f403f527e6 passed all three CPU encoding tests and all six native TRISC builds. 326955009f8 folded the eight contraction classes onto four rows per term at batch one. At 512, 20.0405 vs 21.9228 ms, 1.8823 ms gained vs 1.5 predicted. Batch 16 132.04 ms. Short 553 .00019045/.00015002/100%, 215 route differences starting at (20,485), .86364 s for 579. SWE 1066 .039758/.051914/97.37% with 1405 changed sets starting at (15,839). Stronger overall, still at 91.41 and 86.72% in buckets 768 and 896. Compare this same arithmetic at 32K, .05 h device.

The offline PACK disassembly shows five whole-vector spills plus five reloads from the expansion loop per input tile. At 72 tiles and two vector registers per spill instruction that is 1440 registers per worker. For 16-byte registers and one register per cycle as a working estimate, this is 1.07 µs per visit, .051 ms total before issue and stack address generation. Measure register bytes and loop cycles directly. Estimate .05 h to compare two implementations offline then test the most promising.

At 326955009f8 (.0325 device h) all chunk, batch and solo branches matched with no tolerance. SWE 1066 took 1.39720 s, B1/B16 at 1024 took 20.0788/140.9086 ms. The four-row code has ten spill instructions in the current PACK binary, zero for a reverse face loop, a separate call, and an indexed gather with two rows per vector. All three substitutions compiled offline. Compare the two inline alternatives with the original through 36 expansions per alternative, including the overlapping final stripe. Estimate .006 h on board.

24d593d3188 (.0183 device h) on the signed TP build located the change at (10,149). The FP32 router margin was +1.01328 millionths and the same FP32 router on TT inputs gave −.58115. With fresh FP32 layer inputs, sensitivity summed over eleven visits was −.42704 from attention, −.34335 from mixing and −.32711 from expert/activation error, predicting −.08525. The linear estimate at the actual target input was −.49822. Separately on FP32 inputs for each individual branch, the QKV, context, WO and expert product contributions were +.04942, −.53215, +.02023 and −.04492. These exclude intermediate MLP mix errors and nonlinear interaction, so their sum is not the entire error. Repeating the unmodified execution restored the exact choices and final state.

The first compact page probe e57f541557a stopped at the Python descriptor check after .0021 h. The tensor shape type only exposes integer subscripts. 40ccc1a3e16 converts to a tuple before checking each dimension.

#### Combining the signed TP and folded QKV schedules

At f260648999a (.0316 device h), 553 short positions with all expert sets matching yielded KL .000001416/.000008064 and 100% top-1. On 1066 SWE positions 4332 sets changed starting at (9,300), KL .121819/.355855 and 92.96%. All grouped and individual checks passed exactly. 579 and 1066 prompts took .69036 and 1.11592 s. Steps at 512 took 20.7432 and 80.4550 ms and at 1024 took 20.7833 and 85.4335 ms (B1 and B16). At 512 the combined scheduling gains were 1.18 and 51.69 ms against b5544ebef7e although this also includes masking the lower expert terms. 651a644499e passed all six prefill sizes for the batched weight mask on visit 0, .0092 device h. It took 4.88 / 22.45 ms per visit at 128 / 2048 against 4.83 / 25.36 ms with the earlier unbatched activation masks across 48 visits.

Now test TP signs, four QKV lanes, folded decode and the recovered 16-worker router with the faster schedule, estimate .04 h per integration job. Predicted B1 512 step 20.74 − 1.88 − .85 = 18.01 ms. Then test the same through the first 24 visits and keep the late, less expensive path only if the accuracy checks hold. The prior split saved 5.9 ms at 512, predict ~3.5 ms remaining with the faster projection and expert schedule.

#### Two input tiles per masked product

Both full and split schedules are queued. Next target the 2048-row QKV stage. For 72 K tiles and 8 lanes the high and low terms cost 1152 HiFi4 products per output, 54.61 µs on one worker at 1.35 GHz. In a 1024-row wave, 16 groups of workers distribute 32 row tiles for each of Q, K and V. The worker owning three Q columns processes six output tiles, at least .328 ms of matrix arithmetic per wave. In the replicated program sharing that worker among all three terms is unnecessary. In the distributed pull layout both activations are adjacent, so a 2×1 block with the same RHS halves matmul issue calls from 1152 to 576. Group both rows in adjacent DEST slots and preserve the original FP32 tree. If each avoided call saves ten non-overlapped cycles, expect 4.27 µs per output, ~51 µs per two-wave visit. For the scatter, four L1 rows in one load instead of four shrink the 64 load instructions per tile to 16. Estimate .08 h development, .02 h device for isolated comparisons with each change separately and combined.

273546c8633 had no short route changes. KL .000001439/.000008195 and 100% top-1. The 1066-position SWE result .121865/.355678/92.87% had 4331 changed sets, first (9,300). No near-boundary improvement compared with f260648999a. Both sets of independent paths matched exactly. B1/B16 at 512 and 1024 took 22.0313/84.6171 ms and 22.0666/91.9351 ms. The 579 / 1066 prompts took .82485 / 1.34847 s. This build omitted the separate distributed-row and aligned-attention speedups, and spent about 64 s preparing the scaled banks. Keep the BF16 expert inputs unless a further comparison establishes an advantage.

The paired QKV kernel compiled in all three TRISC modes. RVV group indices require literals even in fully unrolled loops. Four explicit field selections resolved the initial PACK error.

#### Full pool with sampler and prompt traces

Estimate .07 h tooling plus .07 h for a warmup covering B1/2/4/8/16, seven prompt widths and ten sampler traces. At 3aa27256d62, DRAM allocated per chip was 28,501,103,616 B with 5,140,756,480 B free using a 512 MiB trace region. A 128 MiB region frees 402,653,184 B. Add 4,840,226,816 B for a correction byte per element on all banks (or two bytes on half the banks), 226,885,632 B for unrounded raw history, 99,090,432 B for eight router planes, ~27 MB of packed logits, and an extra term for 768-wide gated vectors (~6.2 MB). That leaves about 344 MB before other changes to weights, transient allocations, decode contexts, and fragmentation. Measure the actual payload using the logical page widths, allocator headroom before and after all traces, and an async boundary crossing on noncontiguous users in each bucket. Test-only selection of the candidate flags, weights and physical shapes leaves the server configuration unchanged.

Estimate .04 h CPU for the FP32 score derivative at (15,839), then .02 h for fixed-input rounding contributions. The target is the first changed set on the signed TP four-lane projection, 326955009f8. At that visit the median relative post-layer error was 4.618 ppm and the maximum .10197 after a single change.

#### Repair signed projection page size

At f446f78709f (.0546 h) all 72 distributed comparisons and their instrumented replays matched. For the controlled 2048-row front, six-bit scaled leading terms at visits 18 and 23 took 7.330 and 7.467 ms vs 20.461 and 20.722 ms replicated. Per-rank peak relative errors 1.562 and 1.901 ppm (2.185 and 2.481 for ordinary BF16 pairs). Ordinary half pairs gave 3.105 and 3.607 ppm. This costs about .5 ms per controlled front beyond distributed BF16.

5f403f527e6 (.0223 h) failed the all-rank routing check on the short prompt with 107960/222336 entries unequal. Traced this to the type of the signed projection matrices. All 96 rank-local matrices returned by the reference were FP32. Negating odd rows preserved this dtype and the resulting 4096-byte tile size instead of 2048. The device instructions read BF16. The values on all 24 layers are exactly representable as BF16 and must be stored that way. Add a payload check before every replacement upload and test both FP32 and BF16 sources, including rejection of a nonrepresentable coefficient. Estimate .025 h correction and .04 h for the same integrated check with strict identity tests intact. No arithmetic or floor change.

#### Long history with four QKV lanes

The second run at 326955009f8 measured .32940 / 4.81958 / 41.94907 s at 128, 4096, 32768. Among 1572864 prompt route sets, 271320 differed from FP32 across 31246 positions. At visits 5 through 47 every six, changed counts were 4, 366, 1298, 5743, 5397, 10077, 9439, 10063. On 436 positions the teacher scores were mean KL .010701, p95 .028412, 97.48% agreement. Per absolute bucket:

| Predictions | N | Mean KL | p95 | Top-1 % |
|---|---:|---:|---:|---:|
| 32767 | 1 | .013574 | .013574 | 100 |
| 32768–32895 | 128 | .030956 | .069720 | 92.97 |
| 32896–33023 | 128 | .001119 | .004985 | 99.22 |
| 33024–33151 | 127 | .003864 | .011296 | 100 |
| 33152–33279 | 52 | .001066 | .004851 | 98.08 |

For the first SWE mismatch (15,839), the FP32 gap between 65 and 110 was 1.99676 millionths. Gradient calculation took .0344 h. In a separate CPU sensitivity experiment on unchanged FP32 inputs, rounding only operands at the first 16 visits moved this gap by +.772, +.130, +.780, −1.363, +1.628 for Q, K, V, output and MLP. Overall positive, so operand rounding alone cannot explain the change. Scaled binary16 pairs reduce these predicted shifts to +.002, +.002, +.006, −.066, −.010. The CPU derivative test uses ten bits for both terms. A separate replay with stored TT stage outputs will quantify the local product errors.

#### Scaled attention output

Forecast .12 h development and .04 h hardware. Gated values are bounded by sqrt(128) because of RMS normalization, convex weighting with a sink, and sigmoid gating. Try a leading six-bit word at 2^11 and residual ten-bit word at 2^18, using the same regular matrix arithmetic as QKV. Across 24 layers the smallest nonzero output coefficient is 1.16e−10, max .76953125. Use 2^16 on WO, measure losses below the scaled normal cutoff and charge these to accuracy. Estimated overhead per head at B1 is eight vectors × ~20 extra instructions, plus two scales in the existing merge. Even at four cycles each this adds under .04 ms per step if it serializes across all visits. Keep off unless accuracy and speed warrant it.

The scaled WO scan (.00089 CPU h) found 6 under-range coefficients out of 169869312. Largest magnitude removed 8.586e−10, relative weight norm error 4.919e−12. The exact split, storage and outer-scale CPU checks passed 4/4 after the page fix. The full rank scan on BF16 payloads passed 96/96. The scaled WO native builds passed for UNPACK, MATH, PACK of the decoder, wide QKV and wide output.

At 0a1c1d43ddc (.0232 device h), the four extra tiled prefill options including the cross-boundary fix now pass every aligned, unaligned and single-position test through 1048575. At 32768 + 2048 they measured 55.869 ms global and 3.908 ms local vs 178.654 / 8.695 ms without scheduling. Also measured no effect of changing bit zero on normal E5M9 RHS words across all four chips, all 30720 signed finite normal prefixes, identity and dense inputs, ordinary and eight-plane products.

The expansion probe d3f0c39c41f (.0021 device h before recovery) had one result tensor. The generic-op validator requires at least two tensors and stopped the run before any measurements. Return two independent pages for timings and mismatch counts, also checking the launch processed 331776 lanes per chip in each configuration. Keep all per-element checks. Estimate .02 h to update and .006 h to verify.

#### Tiled wide attention and compact expansion options

Estimate .04 h integration and .06 h device. The 0a1c1d43ddc block check measured 55.869 ms with final 32K + 2048 tiled prefill at a global visit. Eight global visits in the last 2048-token chunk at that length plus forty local visits at 3.908 ms each would spend about .603 s in attention. Compare this with the prior measured stage and require identical routes and logits with the corresponding full-history control. Propagate both the offset and ninth bit options to writers and readers, guarantee six physical matrices per page on every hybrid group using either flag, and reject incompatible partial schedules.

#### Real-history stage check on folded projection arithmetic

The first path test at 40ccc1a3e16 passed all rank and all-logit checks (.031 h). 579 / 1066 prompts took .69047 and 1.11609 s. B1 / B16 at 512 took 18.2725 / 79.8477 ms (B1 forecast 18.01), at 1024 18.3168 / 85.1099 ms. Short 553 had .00019076/.00014981/100% and 215 changed sets from the same (20,485) as 326955009f8. SWE 1066 .140229/.496520/90.62%, 6784 changed sets from (10,149), substantially worse. The new expert schedule changes arithmetic by masking the low term as well as the high. Strict branch and chunk equivalence removes dependence on how this request is batched but does not guarantee agreement with FP32.

On 32K, measure the 326955009f8 arithmetic again with schedule-only changes (grouped router, distributed front, aligned attention, tiled prefill). Leave out the low term mask for this run. Estimated .075 h device with 786432 allocated. Expect 25.67 − 1.88 − .85 − 2.02 = 20.92 ms B1 vs 6.21 ms DRAM. Use the same 32K tokens, cache forks and last-row checks as 9d4659e9c54. The earlier SUM probe d3f0c39c41f (.0064 h) captured a correct individual expert dot within 1.36 ppm but incorrect first accumulation on two ranks. Keep off pending a repaired, fully checked sum.

#### Split-schedule rounding defect

The second 40ccc1a3e16 run (.0255 device h) scored .001172/.003582/99.64% on 553 short positions with 525 changed sets and .50243 s at 579. It then failed the exact chunk check on 3200717 of 3200928 logits of the first 16 tokens, peak .0247802, despite all expert sets matching. Do not use this result as a passing configuration. The 1M feedback benchmark waits on this defect.

Found a concrete schedule error. At visit 24 the split discarded the alignment flag but kept the native conversion. This selected exactly the shifts that missed 148/146 even ties per chip at cf0381d4da4 while the wide path uses the explicit conversion. Keep both flags together on paired visits and drop both on the late ordinary schedule. Also fix the fallback when only a subset of cache banks is compact. Require both or neither for integrated plans. Estimate .025 h patch and .036 h device for a direct rerun.

#### Projection conversion ties

The new projection encoder also uses narrowing shifts 13 and 17. Standardize these on the verified 16-bit rounding instruction. Shift the first left three places and the second right one with a sticky bit so exact halfway cases remain distinct from adjacent values. This adds at most three vector instructions for each leading term and one for the residual, about 576 instructions per 2304 inputs divided among 24 producers. Expect less than .04 ms per step. Estimate .04 h implementation and .006 h device. Compare all 147456 raw words per chip and format with the CPU mantissa/exponent calculation, including both sides of all ties, at scale pairs 6/16, 6/13 and 11/18. No default uses these experimental operands.

**Distributed QKV issue experiment.** 07323614b31 tested four schedules on visits 18/23/5. At 2048 rows the distributed stage took 6799.94/6986.36/4448.71 µs originally, 6623.28/6811.02/4306.50 with wider weight loads, 6789.10/6971.49/4428.47 with paired issue and 6536.62/6695.46/4189.54 together. The paired schedule alone saved 11 µs vs the 51 µs estimate at v18. Together the v18 projection maximum fell from 1592 to 1427 µs per 1024 rows. Both options are candidates for integration. Visit 18 also improved 682.45→656.36 µs at 128. All four schedules passed the numerical checks. Test took .068 h on device.

**Correction to the distributed estimate.** Each group generates six slots locally, then consumes all 24 slots after the exchange. This is 24 outputs for a worker with three columns (eight slots per branch), 1.311 ms for its 27,648 masked products at 64 cycles apiece, 92% of peak at 1.427 ms. Saving ten cycles per paired issue across both waves would be 205 µs before overlap. The extra arithmetic from isolation of each K lane remains in the gap to the useful FLOP floor. Eliminating the remaining issue time can save at most .18 s in the controlled 32K prefill visits, so prioritize the number of products.

The 326955009f8 diagnostic (.0084 device h) rejected signed reductions with unsigned weights before execution. Its transport probe predates the matching sign-aware upload in 24d593d3188. Re-run unchanged flags with the corrected probe at 706ca7fb41b. Estimate .02 device h and .02 h analysis.

**Signed QKV at 8b02e48168f.** Short 553 scores .00000141/.00000835/100% with every selected set intact. SWE first 1066 .00065514/.00086980/99.62%. The first changed set moved from visit 15 to 33, changed count 1405 to 129. Prompt times .86356 s at 579 and 1.39760 s at 1066. Compare at 32K with both distributed weight load and pairing plus the aligned attention flags and grouped router at 706ca7fb41b, estimate .06 h device. Expect 41.95 s less tiled-attention savings and about .2 s additional QKV savings. The new result will test whether the arithmetic improvement generalizes to a different trajectory.

8b02e48168f completed all routing and logit identity checks (.0303 device h). B1/B16 512 20.0079/132.1076 ms, 1024 20.0637/140.8514. Against 326955009f8 the B1 1024 difference was .0151 ms, within timing variation.

**Earlier grouped router transfer.** 16 workers consume two 72-tile K classes each. CB48 is free after QKV and holds exactly the first half. It can hide up to 2,359,296 B / 512 GB/s = 4.61 µs per visit at peak bandwidth, .221 ms over the stack. The two 3.41 µs matrix passes set a 6.83 µs floor against a previous 16.85 µs scheduled stage. Target .2 ms by starting the reader before MLP input release. After 72 pages it will block until the independent UNPACK consumer obtains that input. A separate RVV reduction would need to reproduce the matrix processor's biased rounding in order to match prefill. First assess overlap with the same reductions. Estimate .05 h coding and .025 h device for B1/16 at five visits.

#### Folded expansion

At 29687ed86f0 (9.3 s board), the original, reverse face loop and gather expansions matched every word across four chips and nine overlapping expansions per mode. Median cycles 37088 / 28155 / 94313 at 16-byte VLEN. The loop avoided 8933 cycles (6.62 µs), up to .318 ms across all visits. Reject the indexed gather.

Estimate .045 h to precompute all eight 16-bit masks per invocation. Replace each compare/merge with a single bitwise AND. Each worker writes 73,728 bytes and reads 9,216, at least 5184 cycles at one 16-byte transfer per cycle. Eliminating two cycles for each of the 2304 destination rows would save 3.41 µs per visit, .164 ms per step. Try both one face at a time and four unrolled faces. Keep the complete overlap test and compare the fastest valid loop in the fused decoder.

40ccc1a3e16 passed the first 8-bit compact global decode, batch, cold and resume comparisons. Its 4 timing repeats for wide failed the multiple-of-eight trace requirement after .0133 h board. B1 at 32K on this global visit rose from 351 to 1838 µs. The alternate 9-bit and pipelined formats need separate measurements.

At 34c2a8a5a64 (.030 h device) scaled output projection with signed TP and four ordinary QKV lane partials gave no SWE selection differences at any of 51,168 positions × visits. Score on 1066 .00000483/.00001767/100%. On 553 short .00012978/.00003539/100%, 89 changed sets beginning at visit 26. All chunk, solo and batch logits matched exactly, 579 / 1066 inputs .86555 / 1.40028 s and B1/B16 512 20.0682/132.2108 ms, 1024 20.0968/140.9864 ms. Speed impact at 1024 +.018 / +.078 ms vs 326955009f8. This build predates the fix to half-word ties. Measure again on the corrected conversion with the distributed speed options (.04 device h). Expect step within 1% of the ordinary projection at the same settings.

**Retain signed QKV in the second half.** The sign-adjusted QKV matrix is shared across visits. Its cancellation requires four independent lane groups, so the ordinary light schedule is ineligible. Test a new schedule that retains the signed projection including the masked weights, its input and partial sum order in both segments. It changes the controller, attention, O and expert projections at visit 24, retaining the masked router and TP signs. First 24 visits should match 8b02e48168f exactly, including expert IDs. Total KV bytes at 1M are identical to six planes in every visit, while at 32K eight full global visits split evenly between four and eight planes. At B1 512 estimate ~14.6 ms using the midpoint of 18.27 ms (corrected) and ~10 ms (fast) plus .45 ms for retaining the folded products. Estimate .045 h coding and .04 h device.

7d0db2a9a94 passed all twelve CPU tests for the old and signed split, all widths, conflicting flags and exact physical page extents. The full split is queued. At c08572b8502, 128 / 4096 / 32768 prefill was .32528 / 4.70090 / 40.29670 s, useful FPU .605 / 1.425 / 1.525%. Relative to 326955009f8 the tiled prefill saved 1.652 s at 32K. All 12,582,912 ordered routing IDs matched 326955009f8 exactly. The same 271,320 of 1,572,864 sets differed from FP32. Long scores are unchanged at .010701/.028412/97.48% for n=436. Timing includes real scattered prefix pages.

**Eval concurrency.** Extend the 128, 4096 and 32768 text and last-row checks to 2/4/8 users on request. Require each smaller batch to equal the entire corresponding prefix of 16 independent branches for all logits. This supplies a bound on eval time before server overhead. A 3000 s SWE trial spending 227 s in tools and setup and sharing the prefill engine at 750 input/s with three others can spend 2318 s in decode for 85,245 fresh tokens. At 29,076 generated that requires at least 12.54 decode tokens/s per user (under 79.7 ms/step). Estimate .025 h harness and .095 device h for the signed QKV schedule at 786432 capacity. Include the reverse-order expansion, forecast B1 improvement .32 ms.

**Router partial sums.** Estimate .08 h implementation and .04 h device. On the same FP32 activation, using a rounded BF16 pair and a FP64 router changed ten choices over 1,594,992. The device has an extra directional error from each long FP32 accumulation. Typical maximum score errors in the isolated XA tests are about 1.4 × 10⁻⁶, larger than the first decision margin at 32K (5.07 × 10⁻⁷). Negate planes 2/3 and 6/7, subtract adjacent K pairs before the final sum in each of the 4-worker, 16-worker and prefill implementations. For a common additive bias this cancels all four terms, without any additional BF16 products, tiles or bytes. Replacing one SFPU initialization with two should cost well under .1 ms across all visits. Test the integrated signed QKV path, including independent all-rank routing checks and every short and SWE logit. The baseline for this comparison is 8b02e48168f. The 32K tiled prefill and unchanged continuation scores at c08572b8502 completed in .0379 h.

Signed router at b74469816bf passed CPU reconstruction for every one of 294,912 coefficients and rejected mismatched storage. This experiment remains off awaiting the device check.

**8-row attention.** B1 SDPA carries only three live rows per KV group. The f265ef4537f diagnostic isolates 8×32 operands, vector masks, aligned half conversion, cached QK groups and page iteration without the incompatible 32×32 instruction. At b5f804934fe 8-row alone matched 32×32 and reduced 32K global B1 from 431 to 309 µs against the same expanded-cache DRAM bound of 132 µs. Even if the local path is unchanged this would save .98 ms across the eight global visits. The matrix floor drops from 152 to 38 µs assuming proportional issue time. Test against the original five flags on B1 and B16, estimate .05 device h.

Estimate .05 h to make the real text step breakdown reproducible directly from the device logs. Require each timing median, component sum, recorded bandwidth ratio and final batch agreement marker to agree. Show the independent last row times separately, since the 1M model has room for a final token after 1,048,575 prior tokens and no legal logit position after 1,048,576.

#### Distributed front, grouped router and aligned paired attention on real text

At c08572b8502, .0496 device h including both end-of-page and next-page checks. Capacity 786432, free bytes per rank 1,082,140,672, largest contiguous 1,082,068,992. Timing spans actual prompts up to 32768 with a further 2048 suffix. Every shared row and all restored last logits matched across 1 and 16. At B1 32K, prediction 20.92 ms vs measured 20.5863 ms. Against 9d4659e9c54, QKV 3.5361→1.6877 ms (1.85 ms saving vs 1.88 expected), attention 7.5656→4.9805 ms (2.59 vs 2.02), WO 1.2965→1.2898, router and experts 6.679→6.027 ms (.652 vs .852 expected). The signed TP/four-lane arithmetic also passed the independent long checks on the same commit. The distributed front saved 6.04 s at 32K vs 5.8 expected compared to the replicated sweep. Experts alone still cost 19.415 s of 34.256. This is the largest prefill gap by a factor of 3.

Reproduce from the real-history log with `python tools/decode_report.py LOG`, then add `--terminal` for the independent last rows. Values in the stage table are observed / minimum / gap in µs. The first timing uses isolated new pages. The next timing restores the rotating history before each observation. Per-stage rounding and host overhead in the tail account for small differences from total step times.

| Batch | Cached tokens | Step ms | DRAM ms | Utilization |
|---:|---:|---:|---:|---:|
| 1 | 128 | 17.7776 | 5.0212 | 28.24% |
| 1 | 4,096 | 18.6196 | 5.2913 | 28.42% |
| 1 | 32,768 | 20.5863 | 6.2088 | 30.16% |
| 16 | 128 | 129.6214 | 15.6551 | 12.08% |
| 16 | 4,096 | 139.2823 | 19.7757 | 14.20% |
| 16 | 32,768 | 158.5030 | 32.9006 | 20.76% |

| Batch | Cached tokens | Block mixes + gates + QKV | Attention + O | TP sums + conv | Router + experts | Tail + remaining |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 6252 / 1157 / 5095 | 3862 / 367 / 3495 | 846 / 6 / 840 | 6030 / 3041 / 2989 | 787 / 450 / 337 |
| 1 | 4,096 | 6249 / 1157 / 5093 | 4764 / 637 / 4127 | 890 / 6 / 884 | 6028 / 3041 / 2986 | 688 / 450 / 238 |
| 1 | 32,768 | 6248 / 1157 / 5091 | 6631 / 1554 / 5077 | 855 / 6 / 849 | 6027 / 3041 / 2986 | 825 / 450 / 375 |
| 16 | 128 | 13276 / 1157 / 12119 | 6912 / 735 / 6177 | 3447 / 92 / 3355 | 105017 / 13220 / 91797 | 969 / 450 / 519 |
| 16 | 4,096 | 13268 / 1157 / 12111 | 17503 / 5058 / 12445 | 3872 / 92 / 3780 | 103550 / 13018 / 90532 | 1090 / 450 / 640 |
| 16 | 32,768 | 13265 / 1157 / 12108 | 47117 / 19738 / 27379 | 3596 / 92 / 3504 | 92634 / 11463 / 81171 | 1890 / 450 / 1440 |

#### Restored last tokens

| Batch | Cached tokens | Step ms | DRAM ms | Utilization |
|---:|---:|---:|---:|---:|
| 1 | 127 | 17.7642 | 5.0210 | 28.26% |
| 1 | 4,095 | 18.4492 | 5.2913 | 28.68% |
| 1 | 32,767 | 20.3784 | 6.2088 | 30.47% |
| 16 | 127 | 140.1409 | 17.0750 | 12.18% |
| 16 | 4,095 | 134.8128 | 19.3476 | 14.35% |
| 16 | 32,767 | 166.1181 | 34.2298 | 20.61% |

| Batch | Cached tokens | Block mixes + gates + QKV | Attention + O | TP sums + conv | Router + experts | Tail + remaining |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 127 | 6257 / 1157 / 5100 | 3782 / 367 / 3416 | 830 / 6 / 824 | 6026 / 3041 / 2985 | 868 / 450 / 418 |
| 1 | 4,095 | 6254 / 1157 / 5098 | 4492 / 637 / 3855 | 832 / 6 / 827 | 6026 / 3041 / 2985 | 844 / 450 / 394 |
| 1 | 32,767 | 6253 / 1157 / 5096 | 6375 / 1554 / 4820 | 848 / 6 / 843 | 6027 / 3041 / 2986 | 875 / 450 / 425 |
| 16 | 127 | 13255 / 1157 / 12098 | 6460 / 732 / 5727 | 3260 / 92 / 3168 | 116181 / 14643 / 101538 | 985 / 450 / 535 |
| 16 | 4,095 | 13253 / 1157 / 12096 | 16088 / 5058 / 11031 | 3423 / 92 / 3331 | 100899 / 12590 / 88308 | 1149 / 450 / 699 |
| 16 | 32,767 | 13306 / 1157 / 12149 | 45645 / 19738 / 25907 | 3481 / 92 / 3389 | 102068 / 12792 / 89275 | 1619 / 450 / 1168 |

### Tokens 0 + 128

Uninstrumented 0.307074 s, 0.641% useful FPU utilization. The second replay took 0.306568 s, with 0.304206 s between stage clocks. Maximum marker 1.447 µs. Maximum rank spread 0.3559 ms.

| Part | Observed ms | FPU ms | DRAM ms | Gap ms |
|---|---:|---:|---:|---:|
| experts | 231.7461 | 1.3107 | 34.3649 | 197.3812 |
| front_qkv | 28.0172 | 0.4723 | 1.5787 | 26.4386 |
| attention | 17.9307 | 0.0159 | 0.1111 | 17.8195 |
| mlp_mix | 10.0674 | 0.0238 | 0.5551 | 9.5122 |
| project | 7.7338 | 0.1430 | 0.3686 | 7.3652 |
| attn_tp_conv | 4.0581 | 0.0000 | 0.2062 | 3.8518 |
| mlp_tp_conv | 3.9648 | 0.0000 | 0.2246 | 3.7402 |
| other | 0.6874 | 0.0015 | 0.4513 | 0.2361 |

### Tokens 0 + 4,096

Uninstrumented 3.942341 s, 1.699% useful FPU utilization. The second replay took 3.940685 s, with 3.910849 s between stage clocks. Maximum marker 1.454 µs. Maximum rank spread 1.3326 ms.

| Part | Observed ms | FPU ms | DRAM ms | Gap ms |
|---|---:|---:|---:|---:|
| experts | 2448.1263 | 41.9430 | 83.2994 | 2364.8269 |
| front_qkv | 601.2052 | 15.1130 | 17.5343 | 583.6710 |
| attention | 411.9277 | 4.5763 | 3.6777 | 407.3514 |
| project | 200.1882 | 4.5756 | 1.8432 | 195.6126 |
| mlp_mix | 98.5824 | 0.7626 | 16.0402 | 82.5423 |
| mlp_tp_conv | 75.5880 | 0.0000 | 7.0874 | 68.5006 |
| attn_tp_conv | 72.9975 | 0.0000 | 6.4976 | 66.4999 |
| other | 2.2333 | 0.0015 | 0.9372 | 1.2961 |

### Tokens 4,096 + 2,048

Uninstrumented 2.004599 s, 1.732% useful FPU utilization. The second replay took 2.003092 s, with 1.987726 s between stage clocks. Maximum marker 1.456 µs. Maximum rank spread 1.1672 ms.

| Part | Observed ms | FPU ms | DRAM ms | Gap ms |
|---|---:|---:|---:|---:|
| experts | 1217.0103 | 20.9715 | 38.3721 | 1178.6381 |
| front_qkv | 300.5566 | 7.5565 | 8.7671 | 291.7895 |
| attention | 245.9368 | 3.5166 | 2.0193 | 242.4202 |
| project | 100.1443 | 2.2878 | 0.9216 | 97.8565 |
| mlp_mix | 49.2915 | 0.3813 | 8.0201 | 41.2715 |
| mlp_tp_conv | 37.2766 | 0.0000 | 3.5450 | 33.7316 |
| attn_tp_conv | 36.3949 | 0.0000 | 3.2501 | 33.1449 |
| other | 1.1152 | 0.0015 | 0.4686 | 0.6466 |

### Tokens 0 + 32,768

Uninstrumented 34.255774 s, 1.794% useful FPU utilization. The second replay took 34.231870 s, with 33.968318 s between stage clocks. Maximum marker 1.457 µs. Maximum rank spread 1.5104 ms.

| Part | Observed ms | FPU ms | DRAM ms | Gap ms |
|---|---:|---:|---:|---:|
| experts | 19415.4146 | 335.5443 | 604.6459 | 18810.7687 |
| attention | 6143.3195 | 115.4947 | 37.9112 | 6027.8248 |
| front_qkv | 4810.7331 | 120.9040 | 140.2741 | 4670.4590 |
| project | 1601.2042 | 36.6048 | 14.7456 | 1564.5993 |
| mlp_mix | 788.6993 | 6.1008 | 128.3213 | 660.3780 |
| mlp_tp_conv | 607.1464 | 0.0000 | 56.7173 | 550.4291 |
| attn_tp_conv | 583.9531 | 0.0000 | 51.9987 | 531.9544 |
| other | 17.8475 | 0.0015 | 7.4978 | 10.3497 |

### Tokens 32,768 + 2,048

Uninstrumented 2.382881 s, 1.855% useful FPU utilization. The second replay took 2.382101 s, with 2.364102 s between stage clocks. Maximum marker 1.458 µs. Maximum rank spread 0.6413 ms.

| Part | Observed ms | FPU ms | DRAM ms | Gap ms |
|---|---:|---:|---:|---:|
| experts | 1240.4310 | 20.9715 | 46.8402 | 1193.5909 |
| attention | 597.9689 | 13.0067 | 2.9368 | 584.9621 |
| front_qkv | 300.4054 | 7.5565 | 8.7671 | 291.6383 |
| project | 100.1052 | 2.2878 | 0.9216 | 97.8174 |
| mlp_mix | 49.2922 | 0.3813 | 8.0201 | 41.2721 |
| mlp_tp_conv | 37.9985 | 0.0000 | 3.5450 | 34.4535 |
| attn_tp_conv | 36.7869 | 0.0000 | 3.2501 | 33.5368 |
| other | 1.1139 | 0.0015 | 0.4686 | 0.6453 |

**Sparse expert weights with an unmasked lower term.** Forecast .05 h integration and .04 h board for the full signed-QKV path after isolated validation. All 100 narrow masked comparisons at c08572b8502 (.0183 device h) were exact. Wider loads over four rows reduced the B16 median, 1,442.77→1,146.52 µs. Batched issue alone 1,441.99 µs and both 1,151.00. These use eight masks on both high and low terms, the arithmetic that lost selection agreement on SWE. Preserve the original high-only order by separating the lower activation faces in the spare CB60 pages, leaving batch one on input masks. The extra transfer per product copies 2 KiB in and 2 KiB out. Compared to the 16 KiB of isolated weights, budget 25% extra PACK time, estimating 1.43 ms per B16 visit or 68.8 ms in experts across 48. Against 92.6 ms at 32K this could remove ~24 ms, more on the short trace.

At 3a3be4d88a9, .0325 h device, the alignment guard fixed the failed exact check. All short and SWE rows matched between wide, consecutive, batched and solo executions. At 512 and 1024 B1/B16 13.8348/59.1961 ms and 13.9634/63.0399 ms. Prefill 579/1066 .50269/.83743 s. Short vs FP32 .001172/.003582/99.64% with 525 changed sets. SWE .147977/.599712/90.43%, 6861 changed sets, first (10,149). Reject this arithmetic. The first mismatch precedes the split itself. Continue the full-size allocator check independently, using the same physical shapes. A distinct 706ca7fb41b projection-rounding run (.0026 device h) exactly matched raw high and low words at all three scale/precision combinations, including halfway cases with both signs, on every chip.

7cc3ceca0a1 passed all 13 schedule and cache tests, estimate .04 h board. Check the original signed QKV result at 8b02e48168f with the lower terms still unmasked and faster weight loads, distributed front, tiled attention, reverse face expansion and grouped router. Require identical KL and route counts in addition to exact chunk and batched logits. This path leaves the old serving selection intact.

**Bounded temporary for compact KV.** On 1M, 512 chunks of 2048 and eight full visits extend the ordinary paired 55.87 ms global cost at 32K + 2048 to about 57 minutes on the global attention stages. Direct expansion repeats conversion on each column and head. Every 1 ms added on global 32K + 512 would add about 4.37 minutes in total if proportional to length. Use one 32 MiB workspace per chip shared across the serialized prompt widths. This would leave an estimated ~310 MB after trace capture vs ~344 MB with no window. Select only when configured with the six-plane layout, tiled wide attention and a compatible call. Estimate .04 h integration. Window measurement pending at e9a432a728d.

The narrower d872ceb22ab test (.00375 device h) confirmed exact WO and down on 16 rotations. WO 42.36→27.99 µs and down 40.87→24.52 µs per stage, upper bound ~1.47 ms saved across their respective 48 invocations. Measure this inside the decoder before selecting it.

**Visit-15 margin diagnosis.** At 706ca7fb41b the restored-input test ran .0173 device h. On 326955009f8 arithmetic, the reference +1.99676 millionths margin at (15,839) became −2.38419 for the FP32 router on the computed inputs (linear prediction −2.47153). The first wrong choice was restored with fresh inputs. Contributions from resetting the input of each visit separately total −6.26781 for attention, −.39259 for mixing and −.68159 for experts and activation rounding. Their sum predicts −5.33595, so interactions are material. Visit 6 dominates (−5.043 from attention). The separate branch-level diagnostic, which excludes intermediate MLP mix interaction, gave QKV −1.47778, context −1.54538, WO −.38246, attention convolution +.06130, experts +.20051, MLP convolution +.01618, final mix −.87913. On 8b02e48168f signed QKV this selection matched the reference.

**Small tile geometry.** Implement the isolated 8×32 option inside the one-program decoder with a full operand and pack reconfiguration at both edges of SDPA. Leave prologue, TP and projection geometry at 32×32. The two switches can consume at most ~20 µs per visit (assuming .98 ms gain from the eight global visits) before erasing their benefit. Hold the full-row instruction flag off in this trial and reject mixed schedules explicitly. Estimate .08 h programming, .03 h device on five fused layers. The shared-window descriptor 7f73336063b passed the CPU layout and segment tests. Integration awaits the window performance check.

#### Signed QKV at 32K

At 706ca7fb41b (.0404 h board) the teacher-forced and resumed suffix matched exactly. Prompt points 128/4096/32768 .30862/3.92952/34.14273 s (.637%, 1.704%, 1.800% useful FPU). The extra paired issue and weight loads saved .113 s vs .2 forecast at 32K with the sign change. Long n=436 mean KL .009070, p95 .018778, top-1 97.48%.

| Absolute positions | N | Mean KL | p95 KL | Top-1 |
|---|---:|---:|---:|---:|
| 32767 | 1 | .011198 | .011198 | 100% |
| 32768–32895 | 128 | .025423 | .034931 | 94.53% |
| 32896–33023 | 128 | .001254 | .006126 | 98.44% |
| 33024–33151 | 127 | .003638 | .015705 | 99.21% |
| 33152–33279 | 52 | .001288 | .005833 | 98.08% |

Sets differing from FP32 on 32K fell from 271,320 to 213,817. Of 32768 rows, 29631 differed at least once. At visits 5/11/17/23/29/35/41/47 the new counts are 3/161/765/3847/3912/8144/8073/8756. Visit 0 row 11220 remains a disagreement, margin .50664 millionths. Measure the complete first six visits of this prompt for each candidate, requiring reproduction of the signed reference device choices as the control. On each, estimate how much of the local error arises before the router by scoring the actual two activation terms with the checkpoint router on CPU. Track median error up to the input of each expert, and estimate drift in the choices separately. Estimate .1 h coding and .04 h board.

At 2039f6f991d all ten grouped-prefetch comparisons were bitwise exact. B1 savings across visits 0/5/18/23/47 in µs 11.89/−1.08/4.78/16.35/10.47. At B16 −.29/6.99/2.23/4.06/9.07. Compare on the full real graph as local variation is substantial.

f628b8d37e8 measured 20,882 cycles (15.47 µs) for unrolled masks over one row versus 22,850 mask loop, 28,155 index loop and 37,088 original, all exact on four chips. Use unrolled. For two and four rows the upstream stripe already delivers tiled input. Expand in place in descending row order, with a second activation bank reserved until both products complete. At 2× and 4× the one-row cost plus ~13 µs to multiply, budget 44/75 µs vs ~68 µs for streamed weights. Expect ~1.1 ms saved at two users, four as crossover control. Estimate 0.07 h including test build, queued jobs excluded.

At 706ca7fb41b (.0305 h device) correcting the scaled output tie handling kept the 89 short-prompt set changes (.00012966/.00003615/100%), but removed the earlier favorable rounding at a close router boundary. On 1066 SWE rows 6753 sets changed from visit 10 row 149 (.14004/.53957/90.62%). 18.2941/135.2211 ms at 1024. Reject that combination. 090898386d5 completed the two/four-row diagnostic, queued for comparative timings.

For 1M capacity try six planes over all visits with offset high and nine-bit correction instead of omitting the low word in the last four cache groups. This costs the same physical bytes per page. Estimated .04 h device on short prompts. The isolated 32768-context B1 global read rose from 355 to 653 µs, an extra 2.38 ms over eight layers. Signed eight and nine were 1425 and 2049 µs. A 32 MiB shared expansion buffer is available on the longer prefill widths. Require identical branches at short lengths before any 1M timing.

7d0db2a9a94 (.0347 device h) kept signed QKV throughout and selected the cheaper arithmetic after visit 23. Short KL .001280/.003614/99.10%, 519 changed sets. SWE prompt plus first response .04205/.04900/96.72%, 1094 sets. First changes on both at visit 24. Prompt 579/1066 .54848/.90476 s and B1/B16 14.1145/84.924 ms at 512, 14.2058/89.6187 at 1024. Branches exact for both. Long trial queued on 090898386d5, estimate .04 h device. No release decision from these short overall scores.

**Lossless weight bound.** Estimate .04 h CPU survey. If compact KV changes too many assignments or is too slow, a second way to fit fully expanded caches at 1M would be to free ~4.5 GB of the 12.23 GB per rank used by expert matrices. Standard BFP8_B failed exact coefficients. Check possible integer shifts and exponent ranges on inner coefficients before designing a custom loader. Ten bits per element would save 4.59 GB. A second issue is cost. At B1 the 15.93M active coefficients per visit / 72 workers need 221184 conversions per worker. At an optimistic 16 bytes per cycle, one load and one store plus two vector operations already consume ~0.05 ms per visit. Reject if that exceeds the improvement from removing compact KV.

The 218 range survey (.002 h CPU) sampled every 127th tile in each W13 and W2 tensor. The first 20 layers had 13 fraction patterns on a five-bit grid, with exponents reaching 129–138, while the last four had eight on a three-bit grid with exponents reaching 106–126. A direct one-byte exponent and fraction field cannot cover the samples losslessly. At ten bits, shifting and merging two streams plus loads and stores needs at least 5 vector passes, >4.9 ms per B1 step at eight coefficients per cycle before overlap. The 4.59 GB saving at ten bits leaves little space for exception metadata. For now measure the offset schedule. Revisit if its combined accuracy and speed miss.

Estimate .05 h to automate the same matched-position and generated-token breakdown for each teacher run, preserving scores over all original rows. The immediate previous input can differ across prefix lengths. Verify the complete continuation after it and every mask before calling the scores matched. For SWE, score the last logit from the prompt as the first predicted reply token and check the origin file.

#### Real text with signed projections across five batch sizes

At c97e3aa884e (.0600 device h) the 786432-context diagnostic with all eight planes gave 20.3005 ms at B1 32768, .2858 ms saved relative to c08572b8502, vs .32 ms expected. QKV measured 1.3694 vs 1.6877 ms. Median at B16 158.1652 ms including 88.6542 ms in MoE before the last down projection. All five decode widths agreed at every measured fork and after restoring the rotating convolution state. The standalone B1 page timing first sample was 21.6214 ms, then 20.2616–20.3221 ms. At 4K with 4 users an extra 1.83 ms of useful expert weight traffic relative to 2 users is associated with 24.67 ms more step time. Prioritize the sparse weight loads before making a concurrency decision.

| Batch | Cached tokens | Step ms | DRAM ms | Utilization |
|---:|---:|---:|---:|---:|
| 1 | 128 | 17.4670 | 5.0212 | 28.75% |
| 1 | 4,096 | 18.3060 | 5.2913 | 28.90% |
| 1 | 32,768 | 20.3005 | 6.2088 | 30.58% |
| 2 | 128 | 60.3889 | 6.8400 | 11.33% |
| 2 | 4,096 | 63.0728 | 7.9324 | 12.58% |
| 2 | 32,768 | 64.1674 | 8.8188 | 13.74% |
| 4 | 128 | 80.1130 | 9.2723 | 11.57% |
| 4 | 4,096 | 87.7465 | 10.8041 | 12.31% |
| 4 | 32,768 | 82.1851 | 12.9111 | 15.71% |
| 8 | 128 | 106.5837 | 12.7452 | 11.96% |
| 8 | 4,096 | 103.0976 | 13.9113 | 13.49% |
| 8 | 32,768 | 114.0995 | 20.4659 | 17.94% |
| 16 | 128 | 129.1285 | 15.5929 | 12.08% |
| 16 | 4,096 | 138.9784 | 19.7913 | 14.24% |
| 16 | 32,768 | 158.1652 | 32.8773 | 20.79% |

| Batch | Cached tokens | Block mixes + gates + QKV | Attention + O | TP sums + conv | Router + experts | Tail + remaining |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 5939 / 1157 / 4782 | 3848 / 367 / 3481 | 858 / 6 / 852 | 6027 / 3041 / 2985 | 795 / 450 / 345 |
| 1 | 4,096 | 5937 / 1157 / 4780 | 4721 / 637 / 4084 | 936 / 6 / 930 | 6027 / 3041 / 2985 | 685 / 450 / 235 |
| 1 | 32,768 | 5935 / 1157 / 4778 | 6619 / 1554 / 5064 | 891 / 6 / 885 | 6028 / 3041 / 2986 | 828 / 450 / 378 |
| 2 | 128 | 11314 / 1157 / 10158 | 4600 / 391 / 4208 | 1546 / 12 / 1534 | 42317 / 4830 / 37487 | 612 / 450 / 162 |
| 2 | 4,096 | 11309 / 1157 / 10152 | 5616 / 932 / 4684 | 1517 / 12 / 1506 | 43980 / 5382 / 38598 | 650 / 450 / 200 |
| 2 | 32,768 | 11311 / 1157 / 10154 | 9326 / 2767 / 6560 | 1372 / 12 / 1360 | 41229 / 4433 / 36795 | 929 / 450 / 479 |
| 4 | 128 | 11754 / 1157 / 10597 | 5202 / 441 / 4761 | 1720 / 23 / 1697 | 60611 / 7202 / 53410 | 826 / 450 / 376 |
| 4 | 4,096 | 11751 / 1157 / 10594 | 8622 / 1521 / 7101 | 1836 / 23 / 1813 | 64737 / 7653 / 57084 | 801 / 450 / 351 |
| 4 | 32,768 | 11753 / 1157 / 10596 | 16016 / 5191 / 10825 | 1658 / 23 / 1635 | 51597 / 6090 / 45508 | 1161 / 450 / 711 |
| 8 | 128 | 11809 / 1157 / 10652 | 5340 / 539 / 4801 | 2482 / 46 / 2436 | 86053 / 10553 / 75500 | 900 / 450 / 449 |
| 8 | 4,096 | 11815 / 1157 / 10658 | 11508 / 2700 / 8808 | 2701 / 46 / 2654 | 76191 / 9558 / 66633 | 883 / 450 / 433 |
| 8 | 32,768 | 11809 / 1157 / 10652 | 26347 / 10040 / 16307 | 2707 / 46 / 2661 | 71951 / 8772 / 63179 | 1285 / 450 / 834 |
| 16 | 128 | 13291 / 1157 / 12134 | 6881 / 735 / 6145 | 3812 / 92 / 3720 | 104415 / 13158 / 91258 | 729 / 450 / 279 |
| 16 | 4,096 | 13291 / 1157 / 12134 | 17478 / 5058 / 12420 | 4019 / 92 / 3926 | 103202 / 13034 / 90169 | 988 / 450 / 538 |
| 16 | 32,768 | 13260 / 1157 / 12103 | 47216 / 19738 / 27478 | 3674 / 92 / 3582 | 92231 / 11440 / 80792 | 1784 / 450 / 1333 |

#### Terminal rows at all five widths

| Batch | Cached tokens | Step ms | DRAM ms | Utilization |
|---:|---:|---:|---:|---:|
| 1 | 127 | 17.4871 | 5.0210 | 28.71% |
| 1 | 4,095 | 18.1073 | 5.2913 | 29.22% |
| 1 | 32,767 | 20.0638 | 6.2088 | 30.95% |
| 2 | 127 | 60.6868 | 6.9329 | 11.42% |
| 2 | 4,095 | 62.3317 | 7.7535 | 12.44% |
| 2 | 32,767 | 64.0136 | 8.8420 | 13.81% |
| 4 | 127 | 83.7183 | 9.7459 | 11.64% |
| 4 | 4,095 | 86.5190 | 10.8661 | 12.56% |
| 4 | 32,767 | 86.0460 | 13.5019 | 15.69% |
| 8 | 127 | 111.1863 | 13.5601 | 12.20% |
| 8 | 4,095 | 106.1533 | 14.2376 | 13.41% |
| 8 | 32,767 | 120.3026 | 21.4921 | 17.87% |
| 16 | 127 | 140.2090 | 17.0750 | 12.18% |
| 16 | 4,095 | 134.8629 | 19.3398 | 14.34% |
| 16 | 32,767 | 166.6384 | 34.2220 | 20.54% |

| Batch | Cached tokens | Block mixes + gates + QKV | Attention + O | TP sums + conv | Router + experts | Tail + remaining |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 127 | 5940 / 1157 / 4783 | 3836 / 367 / 3469 | 845 / 6 / 839 | 6027 / 3041 / 2986 | 840 / 450 / 390 |
| 1 | 4,095 | 5939 / 1157 / 4782 | 4515 / 637 / 3878 | 824 / 6 / 818 | 6028 / 3041 / 2987 | 802 / 450 / 352 |
| 1 | 32,767 | 5942 / 1157 / 4785 | 6346 / 1554 / 4791 | 894 / 6 / 888 | 6024 / 3041 / 2983 | 859 / 450 / 409 |
| 2 | 127 | 11322 / 1157 / 10166 | 4523 / 391 / 4132 | 1334 / 12 / 1323 | 42747 / 4923 / 37823 | 760 / 450 / 310 |
| 2 | 4,095 | 11316 / 1157 / 10159 | 5345 / 932 / 4414 | 1403 / 12 / 1392 | 43514 / 5203 / 38311 | 753 / 450 / 303 |
| 2 | 32,767 | 11309 / 1157 / 10152 | 9081 / 2767 / 6314 | 1354 / 12 / 1342 | 41312 / 4457 / 36855 | 958 / 450 / 508 |
| 4 | 127 | 11756 / 1157 / 10599 | 5149 / 440 / 4709 | 1666 / 23 / 1643 | 64228 / 7676 / 56552 | 918 / 450 / 468 |
| 4 | 4,095 | 11757 / 1157 / 10600 | 7066 / 1521 / 5545 | 1836 / 23 / 1813 | 64950 / 7715 / 57235 | 910 / 450 / 460 |
| 4 | 32,767 | 11752 / 1157 / 10596 | 14438 / 5191 / 9247 | 1792 / 23 / 1769 | 56997 / 6681 / 50317 | 1066 / 450 / 616 |
| 8 | 127 | 11808 / 1157 / 10651 | 5226 / 537 / 4688 | 2532 / 46 / 2485 | 90727 / 11370 / 79357 | 894 / 450 / 444 |
| 8 | 4,095 | 11817 / 1157 / 10660 | 10045 / 2700 / 7345 | 2385 / 46 / 2339 | 80848 / 9884 / 70964 | 1058 / 450 / 608 |
| 8 | 32,767 | 11819 / 1157 / 10662 | 24863 / 10040 / 14823 | 2489 / 46 / 2443 | 79818 / 9799 / 70019 | 1313 / 450 / 863 |
| 16 | 127 | 13261 / 1157 / 12104 | 6472 / 732 / 5739 | 3564 / 92 / 3472 | 115890 / 14643 / 101246 | 1023 / 450 / 572 |
| 16 | 4,095 | 13283 / 1157 / 12126 | 16037 / 5058 / 10979 | 3674 / 92 / 3582 | 100794 / 12582 / 88212 | 1074 / 450 / 623 |
| 16 | 32,767 | 13290 / 1157 / 12133 | 45642 / 19738 / 25904 | 3511 / 92 / 3418 | 102503 / 12785 / 89718 | 1693 / 450 / 1242 |

### Tokens 0 + 128

Uninstrumented 0.307171 s, 0.640% useful FPU utilization. The second replay took 0.306323 s, with 0.303812 s between stage clocks. Maximum marker 1.451 µs. Maximum rank spread 0.1803 ms.

| Part | Observed ms | FPU ms | DRAM ms | Gap ms |
|---|---:|---:|---:|---:|
| experts | 231.7074 | 1.3107 | 34.3649 | 197.3426 |
| front_qkv | 27.5350 | 0.4723 | 1.5787 | 25.9563 |
| attention | 17.9400 | 0.0159 | 0.1111 | 17.8289 |
| mlp_mix | 10.0694 | 0.0238 | 0.5551 | 9.5143 |
| project | 7.7343 | 0.1430 | 0.3686 | 7.3657 |
| mlp_tp_conv | 4.0773 | 0.0000 | 0.2246 | 3.8527 |
| attn_tp_conv | 4.0591 | 0.0000 | 0.2062 | 3.8529 |
| other | 0.6895 | 0.0015 | 0.4513 | 0.2382 |

### Tokens 0 + 4,096

Uninstrumented 3.926767 s, 1.706% useful FPU utilization. The second replay took 3.925852 s, with 3.895897 s between stage clocks. Maximum marker 1.457 µs. Maximum rank spread 1.0442 ms.

| Part | Observed ms | FPU ms | DRAM ms | Gap ms |
|---|---:|---:|---:|---:|
| experts | 2447.7940 | 41.9430 | 83.2761 | 2364.5179 |
| front_qkv | 586.8507 | 15.1130 | 17.5343 | 569.3165 |
| attention | 411.8832 | 4.5763 | 3.6777 | 407.3068 |
| project | 200.2392 | 4.5756 | 1.8432 | 195.6636 |
| mlp_mix | 98.5558 | 0.7626 | 16.0402 | 82.5156 |
| mlp_tp_conv | 75.2640 | 0.0000 | 7.0874 | 68.1766 |
| attn_tp_conv | 73.0789 | 0.0000 | 6.4976 | 66.5814 |
| other | 2.2315 | 0.0015 | 0.9372 | 1.2942 |

### Tokens 4,096 + 2,048

Uninstrumented 1.998047 s, 1.737% useful FPU utilization. The second replay took 1.997445 s, with 1.982019 s between stage clocks. Maximum marker 1.438 µs. Maximum rank spread 0.8225 ms.

| Part | Observed ms | FPU ms | DRAM ms | Gap ms |
|---|---:|---:|---:|---:|
| experts | 1217.9025 | 20.9715 | 38.3799 | 1179.5226 |
| front_qkv | 293.3836 | 7.5565 | 8.7671 | 284.6164 |
| attention | 245.9297 | 3.5166 | 2.0193 | 242.4131 |
| project | 100.0704 | 2.2878 | 0.9216 | 97.7826 |
| mlp_mix | 49.2793 | 0.3813 | 8.0201 | 41.2592 |
| mlp_tp_conv | 37.9641 | 0.0000 | 3.5450 | 34.4191 |
| attn_tp_conv | 36.3761 | 0.0000 | 3.2501 | 33.1261 |
| other | 1.1136 | 0.0015 | 0.4686 | 0.6450 |

### Tokens 0 + 32,768

Uninstrumented 34.132772 s, 1.801% useful FPU utilization. The second replay took 34.119769 s, with 33.855182 s between stage clocks. Maximum marker 1.520 µs. Maximum rank spread 2.0931 ms.

| Part | Observed ms | FPU ms | DRAM ms | Gap ms |
|---|---:|---:|---:|---:|
| experts | 19414.4768 | 335.5443 | 604.7626 | 18809.7142 |
| attention | 6143.4139 | 115.4947 | 37.9112 | 6027.9192 |
| front_qkv | 4695.1706 | 120.9040 | 140.2741 | 4554.8964 |
| project | 1601.5041 | 36.6048 | 14.7456 | 1564.8993 |
| mlp_mix | 788.4610 | 6.1008 | 128.3213 | 660.1397 |
| mlp_tp_conv | 609.0670 | 0.0000 | 56.7173 | 552.3498 |
| attn_tp_conv | 585.2449 | 0.0000 | 51.9987 | 533.2462 |
| other | 17.8440 | 0.0015 | 7.4978 | 10.3462 |

### Tokens 32,768 + 2,048

Uninstrumented 2.376791 s, 1.860% useful FPU utilization. The second replay took 2.375114 s, with 2.357001 s between stage clocks. Maximum marker 1.446 µs. Maximum rank spread 1.6666 ms.

| Part | Observed ms | FPU ms | DRAM ms | Gap ms |
|---|---:|---:|---:|---:|
| experts | 1240.3545 | 20.9715 | 46.8091 | 1193.5455 |
| attention | 598.0097 | 13.0067 | 2.9368 | 585.0030 |
| front_qkv | 293.4260 | 7.5565 | 8.7671 | 284.6588 |
| project | 100.0852 | 2.2878 | 0.9216 | 97.7974 |
| mlp_mix | 49.2894 | 0.3813 | 8.0201 | 41.2693 |
| mlp_tp_conv | 37.9722 | 0.0000 | 3.5450 | 34.4272 |
| attn_tp_conv | 36.7489 | 0.0000 | 3.2501 | 33.4988 |
| other | 1.1147 | 0.0015 | 0.4686 | 0.6460 |

**Paired accuracy populations.** Two new CPU tests passed. Alignment on the real arrays checked 462 positions and the identical 436 selected at short, 32K and 131K, plus 67/512/512 targets at 1000, 10371 and 33611 SWE prompt tokens. .017 h implementation and CPU. Retain complete diagnostic populations. Also score the generated portions separately, using time order and recorded prompt boundaries.

**Intermediate KV schedules.** The first four paired banks fit the 9232-page budget with four unpaired banks. Trading one early expanded bank and one late unpaired bank for two compact banks holds bytes fixed. The CPU intervention will measure whether the visits between those boundaries need eight planes. Estimate .10 h build, .04 h CPU, .04 device h per selected schedule. Early eight-plane banks have the same cost as the corrected path. At 32K replacing one unpaired and one expanded global kernel with two compact kernels adds ~.8 ms B1 before local costs. Require a measured accuracy improvement to pay that cost.

#### Rounding of cached values at 32K

The first CPU invocation (.006 h) evaluated the three early routes, then rejected a prefix-only capture missing suffix positions. With the matching suffix-layer files the full test took .0295 h. On each visit sample every 32nd query of the suffix after 32768, keeping full FP32 values of Q, relative logits and sink. Evaluate K/V rounding of both history and suffix in isolation and sum and attend in FP64. The output reference was checked against FP32 at each layer (<10 ppm). Median and maximum relative L2 in parts per million over 48 visits follow.

| Cache | Median | Maximum | Local median | Global median |
|---|---:|---:|---:|---:|
| Single E5M9 | 299.60 | 535.66 | 283.60 | 364.33 |
| Expanded two-term | .1130 | .1929 | .1045 | .1338 |
| Signed nine | .5804 | .9391 | .5433 | .7018 |
| Offset nine | .5801 | .9433 | .5431 | .7064 |

Also apply the local gradient of the FP32 expert decision margin to rounding the keys and values of all preceding visits including the current one. Positive widens the observed gap. In millionths, on positions (9,300), (10,149), (15,839) the single word shifts the gaps by +45.53/+133.53/+57.35, expanded by −.0116/+.0456/+.2508, signed by −.0531/+.0343/−.0146, offset by −.0515/+.0433/−.0563. These are sensitivities only. Cross terms, hardware summation and assignment changes still require device checks. A mixed diagnostic with 18 expanded, 12 compact and 18 single visits can preserve the first three original margins and extend the corrected arithmetic six visits vs the 24/24 split. Also support 12/24/12 and 6/36/6. All layouts use the same bytes and 23 host tests passed across allocation, scheduling, traffic and scoring.

**Signed router control** b74469816bf (.038 h device). 72 short set differences and .000121/.0000246/100% on 553. On the 1066-row SWE sample, 6779 differences beginning at (10,149), .1371/.4961/90.71%. Branch comparisons exact. Step times B1/B16 17.884/128.234 ms at 512 and 17.953/135.257 at 1024. Keep conventional router signs.

**8-row attention control** f265ef4537f (.0252 h device). All 15 ordinary expanded versus small-head calls passed. With cached planes, dense page order and aligned conversion B1 local at 2048 fell 68.05→60.20 µs. B1 global at 32768 fell 354.68→247.12 µs. B16 global at 4096 fell 683.53→488.22 µs. Project 1.17 ms saved per B1 step at 32768 against .98 ms projected before the run. Pending combined validation and separate compact comparison.

At fa63c47ce04 the mixed layout and gradient diagnostic are committed. CPU test cost included above. Agent moe at c97e3aa884e measured new isolated folded medians at B1/3/7/16 of 120.75/287.25/494.16/872.65 µs, all 100 comparisons passed. Relative CPU error 2.97 ppm and additive bias .036 ppm at B16. This uses a new arithmetic order. Require end-to-end validation before adoption.

**Task deadline sensitivity.** Estimate .06 h harness and .002 h CPU for the initial sweep. A saturated B4 schedule with 82 ms steps at 32K would take 3098 s just to generate 37844 tokens, beyond the 3000 s SWE task budget. The critical path to better end-to-end cost includes how concurrent tasks lengthen one another. Estimate each of the two observed workloads separately by the context of every request. Calibrate the prompt and decode estimates with the independently observed smoke-test histograms and 6b2e9b058ab, which ran the same baseline arithmetic. Account for the actual number of launches in prefill.

#### Feedback state restoration

3a3be4d88a9 (.0456 h device) allocated the complete split pool. Per rank DRAM weight bytes 13,951,401,984, cache 19,058,393,088, plans 718,812,160 before warmup. After capture 309,860,352 bytes free. Traces 78,528,512 of 134,217,728. Buckets 1,2,4,8 matched in this run. At B16 the async check passed position 127 then two tokens disagreed with synchronous at 128. This is a blocking failure.

Both replays used the same physical pages. The synchronous check writes position 127 into slot (127 mod 128) mod 3 = 1, also needed for position 124 by the second pass at 127. Thus a matching first greedy token does not imply a matching state. Test the same arithmetic on two independent page sets for the 127-token prefill. Before comparison require all 200058 logits of both prefilled copies to agree for each active row, then require identical token results on all three steps, with the second page unavailable at the first async step as before. Estimate .04 h diagnostic and .05 h device. The additional 31 serial 127-token prefills are expected to add ~10 s.

**Concurrency forecast.** The new workload_budget tool checks the lengths, order and cache hit totals of both smoke trajectories. It fits per-launch cost through the observed 128 and 2048 prefixes, a history slope from first to final 2048, and decode context slope only for the attention stage to avoid fitting differences in active experts. Calibrate on the served totals, attributing non-model time equally to both tasks. This assumes synchronized arrivals, equal history lengths, no tool overlap and no cache evictions. Longer contexts extrapolate the measured 4K–32K attention slope. The .04 h initial tool returned 870.62 and 594.60 s for the original two tasks at B1, matching 1465.22 s by construction. At c97e3aa884e the projected seconds are 1239/802 at B1, 3138/1852 at B2, 4306/2544 at B4, 6488/3844 at B8 and 10105/6045 at B16. This first multi-batch precision checkpoint needs faster expert execution to make concurrent eval viable.

7cc3ceca0a1 (.0136 device h) was rejected at static program validation during wide experts. The CB region ended at 1,556,480, 9,984 bytes into the first live allocation at 1,546,496. The TT_THROW invoked the locked recovery and cooldown. Retired the queued duplicate with offset KV (090898386d5) before it opened any hardware. At 1328 KiB worker size, the 40-page mask ring costs 16 KiB more than the 32-page selection that fit. An independent expert test uses a 1368 KiB worker, which takes space from the code ring and does not address this failure.

In test harnesses only, move 16 KiB of the unused L1_SMALL reserve to ordinary worker memory for the separate-low selection. No model tensor targets L1_SMALL. Allocator sources put the reserve at the top of L1 and determine the beginning of the worker space from worker_l1_size, so 8192 B of reserve should raise the upper limit by 16384 B without moving code or static CB addresses. Expected clearance 6400 B. Estimate .035 h patch and .04 device h retry. No expected performance change vs a fitting configuration. A separately tested 32-page low pass can avoid changing that partition.

At f0aea18adec the first B1 comparison failed during loading of the ordinary (full tile) baseline without typed plane issue. This was before any small-head comparison. The TRISC1 binary contained an unpaired HI20 at 0xf0d0 for ink_residual<false>, with the path jumping to 0xd7d4. The earlier fix only guarded weight masking, while this uses the activation path. Keep the same tiny SFPU wrapper out of line for either eight-plane build so the two halves of the address occur in one block. The estimate remains under 10 µs per step. Estimate .035 h diagnostic and .025 device h retest. The 256874dde14 helper supplies the separate-low L1 reservation to the four harnesses addressed here.

At c97e3aa884e B2/B4 the two mixing stages together cost 8.064/8.500 ms at 32768 vs 4.393 at B1. On B2 the plain front accounts for 49.15 µs/visit. A B2 worker consumes only 18432 bytes, one eighth of its 147456-byte tile delivery. A B4 worker consumes a quarter. On local attention and MLP the most heavily used source injects 72×6144 = 442368 bytes per phase, 10.24 µs ideal injection vs 1.28 or 2.56 for compact sends. At 16 bytes per cycle the added local copy costs at least 1.71/3.41 µs of load/store service. Test both one contiguous unicast per producer and consumer, and 24 rotated pulls per consumer with separate phase offsets. Expect a further 7–14 µs per phase, ~.67–1.34 ms per B2 step. Estimate .08 h implementation and .03 h device.

The loader failure at f0aea18adec used .0463 device h before watchdog exit, triage and locked recovery. fb750a17304 applies the callback fix. All 24 CPU layout and score tests passed including the L1 reservation. The compact delivery experiments require the corrected QKV and expert input terms on both phases. Each producer emits rows of 96 high and 96 low values. The pull version gives the MLP stripe an independent 4096-byte source offset so it cannot overwrite outstanding QKV reads.

The previous unmatched callback occupied >4 minutes including the device cooldown. A CPU-only relink of that run's archived TRISC1 object using the Blackhole JIT flags and its own weakened firmware reproduced the entire disassembly byte for byte at O3 and located the same unmatched callback at 0xf0d0. O2 and Os retained the defect. Estimate .055 h to reproduce with fresh source and check the pending configurations before the next device slot.

The original source built offline with its archived descriptor and O3 reproduces the identical f0d0 mismatch. On the same descriptor the corrected standard baseline, tiny, tiny with cached dense pages, compact B2 and original folded B2 cases all linked without an unmatched callback. Elapsed ~.037 h including JIT source inspection and the two scratch-directory setup corrections.

At b5476a5222d the first six visits of the signed control reproduce the earlier device expert assignments. Differences vs FP32 over 32768 tokens per visit are 1/0/2/0/1/3. The first differing input (0,11220) had a margin of .5066 millionths in FP32, .0447 with FP32 projection on the TT inputs. Scaled signed six-bit QKV passed all 196608 router comparisons with no different set and raised that margin to .7749. Scaled WO alone still missed it. Evaluate the full 48-visit propagation for these combinations and offset KV with a single shared immutable backbone, keeping the short aligned reasoning suffix and SWE generated-only scores separate. Estimate .08 h build, .07 h hardware vs .03–.04 h per independent load. This diagnostic measures eager wide arithmetic. It cannot justify a release without exact replay, teacher checks and measured served speeds.

**Completed early comparison** b5476a5222d (.0387 device h). Of 196608 rows the control changed 7 expert sets. Signing just the router changed 8, scaled signed WO 6, scaled signed QKV zero, both scaled 1 and both plus signed router zero. Isolated input error and router error canceled on one row in the final case. The QKV-only comparison matched the original CPU choice and the CPU choice on the new inputs at all six visits. Neither this sample nor a short task score selects the final release. In the shared screening job check the complete 48 stages, both corpora and all four shards of expert records.

#### Two-row projection and scaled arithmetic scheduling

At 090898386d5 (.0092 device h), B2 projected rows folded into spare operand positions gave 5/5 exact visit outputs and saved 38.12/35.51/38.53/24.72/26.51 µs on visits 0/5/18/23/47. Mean projected step saving 1.57 ms. The equivalent B4 saving was .19 ms with 5/5 exact. Recheck with new expert schedule before selection.

The current half_inputs helper sets 8×32 geometry for every left FP16 operand if the head option is present. Only the attention operands are actually eight rows. Make this a separate format choice for the controller and QKV operands, guarded by an explicit scaled signed schedule. The output rescaling, cache and FPU work are unchanged. The isolated head bound from f265ef4537f remains 1.17 ms B1 at 32K and should apply to a scaled QKV candidate independently. Also allow a shared scaled QKV matrix across paired/ordinary visits only when retaining identical signed QKV throughout. This would leave capacity unchanged at 1M, while preserving the early scaled precision of b5476a5222d. Estimate .09 h engineering and .04 h device.

090898386d5 (.0470 h device) signed split 24/24. Prefill 128/4096/32768 = .21843/3.11944/28.20689 s, useful FPU .901/2.147/2.179%. At the 436 positions from the real prefix, .0088941/.017149/97.48% vs .0090705/.018778/97.48% at 706ca7fb41b. After the boundary row the next four buckets were 93.75%, 99.22%, 99.21%, 98.08%. All resumed logits equaled consecutive ones. It changed 214830 expert sets out of 1572864 vs 213817 for the control (first both at 0,11220). The weak first bucket still warrants the scaled run. All 12 cache/transition host checks passed with the new geometry and negative cases intact.

Four offline TRISC1 builds of e1d2907e9ef (B1/16, first/last visits) passed the relocation scan. Shared QKV projection weights stay in place when the KV cache changes precision.

**Later QKV schedule.** Current scaled QKV performs eight masked operations per term. With 2048 rows on 96 distributed workers, 64×70×72×2×8 tiles at 64 cycles and 1350 MHz cost at least 2.55 ms per visit. The dense product costs .319 ms on the same workers. At 24 later visits, the floor difference is 53.5 ms per 2048 and .856 s per 32K. At B2 the isolated folded savings were about 33 µs/visit and dense QKV should remove another ~20 µs/visit. Test moving the sign of odd contracted columns onto both activation terms, retaining the identical 16-bit weight bank and two output scales. This saves the lane masks but changes product rounding. Require the full short and long precision and determinism checks. Estimate .12 h engineering and .05 h initial device. In comparison, a direct repeat of the prior fused WO/TP implementation on 36 product workers would cost ≥2.33 ms for masked WO alone, vs 2.85 ms for both on the present path, even before accounting for activation sharing, lane assembly or the transfer tail. Prioritize the QKV comparison.

The dense post-boundary experiment passed all 13 host cache and weight layout tests. Three native TRISC1 builds at 1, 4 and 16 users on visit 47 also passed. Use the same physical weights to compare every six-visit transition up to 24 both with and without later masks, plus the mixed 12/24/12 bank control. Estimate .04 h screen. The dense and masked paths both split the 16-column fragments at the same precision. For the dense case, bit 31 of the FP32 input toggles on odd columns before decomposition.

**Prefill routing.** At 549454afd5d visit zero, 128 and 2048 tokens reached the routing barrier after 540 and 1698 µs. Four columns of eight masked router planes require 2304 tiles or 4718592 bytes per 16 tokens. The 37.75/603.98 MB per rank imply DRAM floors 73.73/1179.65 µs. At 2048 the maximum per-worker input is two such slabs, 9.44 MB, at least 218 µs per receiver for a 32-byte NoC at 1350 MHz. Try feeding each consumer from an immutable set of weights read in 16 KiB messages with several requests in flight. Up to four replicated banks, each distributed over 96 cores, cost 36.86 µs at peak DRAM bandwidth. This use of CB47 ends before the first global dispatch barrier and starts after the 32 KiB of router counts. Estimate .11 h coding plus .025 h device for the standalone comparison. Target 15–40 ms per fully masked 2048 chunk before changing the transition point. The router matrix shape, partial order, bias, sigmoid and selection stay fixed.

01e1de2cd90 completed in .0471 device h. The two independent page sets matched all prefill logits and all feedback comparisons at 127, 128 and 129 in each of the five buckets 1/2/4/8/16. At B16, 128 tokens each, packing 16 cold prompts took 1.30179 s vs 2.94580 s serial, saving 1.64401 s (55.8%). The following decode was exact. After capture DRAM free 309860352 bytes per rank, 78528512 trace bytes used. This validates allocation and short reuse at 1M capacity.

**Router bank storage.** Checked 55296 packet mappings across 1/2/4 copies and all readers. On the 108-worker team CB47 is 116 pages with at most 67 half-kilobyte count records at its start until the dispatch barrier. The temporary uses pages 20–115 and no additional L1 allocation. Each of up to 64 consumers waits for all 96 staging workers before reading. Semaphore 5 belongs to the reader before its first W2 use.

At fb750a17304 (.0120 device h), 30/30 full decoder comparisons with small-head tiles were exact vs the full tile baseline on visits 0,5,18,23,47 at B1 and B16. All three new modes were faster on average. Small, small+cached and small+cached+dense improved B1 by 4.40, 3.48 and 6.84 µs/visit at the short fixture, B16 by 2.86, 4.07, 5.59 µs/visit. Need a real 32K profile to confirm the 1.17 ms forecast.

Estimate .055 h for a 32K transition sweep driver and .02–.04 device h per case. Reusing just the immutable weight bank saves roughly 30–45 s per additional case. Keep cache allocation, trace warmup, full-length prefill, route comparison, autoregressive teacher forcing, cold and resumed suffix checks separate. Compare against fully expanded with the same precision on the same 436 examples. Project ~.86 s for each dense 24-visit tail. Reducing precise coverage by another six visits saves at most one eighth of 1.24 s experts, .60 s attention and .10 s WO per 2048, at most 3.88 s per 32K before charging the faster substitutes.

**Short router target.** In a 128-token launch, 4 of 108 workers evaluate eight 16-token slabs. Each worker serializes 2×4×8×72 HiFi4 tile products (218.45 µs at 1350 MHz) and 32 scans of 128 candidates. The 4–5 µs/scan measured in earlier selection work alone imply a ≥112 µs saving from reducing the serial length to 4 scans per worker. Split the columns over four workers, keep stable row order and send selected records to the original row owners. Use 32 workers on 128, 64 on 256 and two workers per slab at 512. Per-worker product floor for 128 is now 27.31 µs (576×64 / 1350 MHz). Target 150–300 µs per early visit, or 3.6–7.2 ms at 24 visits. Estimate .095 agent h and .025 device h.

At fb750a17304 the separate-low integration passed (.0307 device h). All expert selections and 200058 logits per position matched across wide, narrow, batched and independent decode. 553 short .000001409/.000008354/100%, no changed sets. SWE 1066 .00065514/.0008698/99.62%, 129 changed starting at (33,233), exactly recovering 8b02e48168f. Prefills 579/1066 took .69282/1.10488 s. B1/B16 decode 17.381/88.410 ms at 512 and 17.445/93.639 ms at 1024.

The host enumeration of all 512 lengths verified complete coverage of active tokens without cross-row writes, plus every dispatch notification count and score group. Separate areas of CB42 hold the current 1024-byte score row, 32 returned records and up to eight outgoing records. Semaphore IDs 0 and 1 are retired before dispatch on all active workers. CB44 retains the scores until all recipients deliver their selections, even if the local reader retires earlier. No extra static L1.

At f81989a9111 (.0116 h), both compact activation variants passed all 20 comparisons at B2/4. The push schedule saved 35.02/21.00 µs per visit, receiver pulls saved 39.34/32.06. Project B2/B4 step gains of 1.89/1.54 ms for receiver pulls over the original. Folding and compact rows have alternative consumer layouts, so do not add their measured savings.

**Eliminate an intermediate activation copy.** The receiver-pull and folded variants have distinct input layouts. At B2/B4 the combined graph can consume 18432/36864 bytes per worker directly from the landing buffer and skip retile-to-CB0 followed by a new pass over CB0. The 36864/73728 bytes removed per worker cost at least .85/1.71 µs at 32 bytes/cycle, plus instructions and synchronization. Estimate .07 h implementation and .016 h board time, target 3/5 µs per visit incremental, in addition to the larger savings from using both existing schedules together. For the first tile only, a temporary in CB0 keeps the original activation rows valid. Verify every source and destination on CPU and require exact decoder outputs.

The CPU index replay recovered all 9216/18432 contiguous words and verified the source was still intact at every vector read. With four live rows per group, the last input word of group zero is 767, below the start of destination tile one at 1024. Tile zero alone needs staging. Compare against direct row pulls with and without a separate fold.

**Reporting the short sweep.** Estimate .04 h for checking the 553/436 reasoning rows, 1066 whole SWE and 67 generated rows and assembling a table directly from the logged values. Keep whole-sample numbers alongside reply-only results. Check that bucket populations and per-visit route counts agree with the totals. This is model output at the prompt projection before the device sampler. No served result is inferred.

#### Projection and cache arithmetic at 7ca249d9f7f

.1199 device h, 12 complete prefill cases. Each cell gives KL mean / p95 / top-1 %. Changes count position/visit pairs with a different expert set, then the first visit,position (zero based). Exact decoder replay is separate. Input and output mean scaled signed QKV and scaled WO, both uses the two together, router adds sign compensation on the router. The control uses signed BF16 QKV with four lane sums, signed TP outputs, masked expert high terms and expanded two-term KV. Offset uses compact nine-bit corrections throughout. Mixed N allocates N expanded visits, 48−2N compact and N single-term. Split is 24 expanded followed by 24 single-term. Expanded here refers to both hardware FP16 terms, each rounded to the respective device input width. All scores compare against the same CPU FP32 reference.

| Case | Reasoning 553 | Matched 436 | Changed sets | SWE 1066 | Generated 67 | Changed sets |
|---|---|---|---|---|---|---|
| control | 1.4087e-06 / 8.3536e-06 / 100.00 | 7.9905e-07 / 6.2801e-06 / 100.00 | 0 | 0.00065514 / 0.0008698 / 99.62 | 2.7681e-07 / 6.0465e-07 / 100.00 | 129 at 33,233 |
| input | 1.4038e-06 / 8.2905e-06 / 100.00 | 7.9784e-07 / 6.2555e-06 / 100.00 | 0 | 0.0020051 / 0.0027405 / 99.25 | 9.6352e-07 / 3.1963e-06 / 100.00 | 268 at 25,712 |
| output | 0.00012087 / 2.4918e-05 / 100.00 | 0.00015233 / 3.2866e-05 / 100.00 | 72 at 26,293 | 0.0020046 / 0.0027309 / 99.25 | 6.6958e-07 / 2.3188e-06 / 100.00 | 264 at 25,712 |
| both | 0.00012106 / 2.4986e-05 / 100.00 | 0.00015256 / 3.2913e-05 / 100.00 | 72 at 26,293 | 0.044235 / 0.064431 / 97.09 | 9.6456e-06 / 6.1797e-05 / 100.00 | 1499 at 15,839 |
| both_router | 0.00012053 / 2.3157e-05 / 100.00 | 0.0001519 / 3.2834e-05 / 100.00 | 72 at 26,293 | 0.00216 / 0.0026643 / 99.34 | 6.4228e-07 / 2.6734e-06 / 100.00 | 257 at 25,712 |
| offset | 0.0001293 / 3.5285e-05 / 100.00 | 0.00016302 / 5.5014e-05 / 100.00 | 90 at 26,293 | 0.002012 / 0.002876 / 99.25 | 9.8369e-07 / 3.449e-06 / 100.00 | 276 at 25,712 |
| offset_input | 0.00018997 / 0.00015011 / 100.00 | 0.00023996 / 0.00036568 / 100.00 | 215 at 20,485 | 0.0020046 / 0.0027328 / 99.25 | 9.4671e-07 / 2.6477e-06 / 100.00 | 267 at 25,712 |
| offset_both | 0.00019063 / 0.00015057 / 100.00 | 0.00024079 / 0.00036551 / 100.00 | 215 at 20,485 | 0.13708 / 0.49609 / 90.71 | 0.00014941 / 0.00057509 / 100.00 | 6779 at 10,149 |
| mixed18 | 0.0003682 / 0.00097077 / 99.82 | 0.00018053 / 0.0004788 / 99.77 | 201 at 26,293 | 0.01112 / 0.014907 / 98.41 | 3.7659e-07 / 1.9304e-06 / 100.00 | 458 at 30,706 |
| mixed12 | 0.00047756 / 0.00057809 / 100.00 | 0.00036281 / 0.00040711 / 100.00 | 131 at 26,293 | 0.0048167 / 0.00058867 / 99.72 | 1.2499e-07 / 8.2455e-07 / 100.00 | 118 at 36,8 |
| mixed6 | 0.00019215 / 0.00014153 / 100.00 | 0.00024248 / 0.00036178 / 100.00 | 218 at 20,485 | 0.14259 / 0.52834 / 90.99 | 0.00020462 / 0.00081605 / 100.00 | 6757 at 10,149 |
| split | 0.0012798 / 0.0036139 / 99.10 | 0.00074329 / 0.0017383 / 99.08 | 519 at 24,95 | 0.042046 / 0.049005 / 96.72 | 2.0215e-06 / 6.1438e-06 / 100.00 | 1094 at 24,387 |

All 12 generated-only top-1 rates were 100%. However, offset_both and mixed6 regressed on prompted tokens at (10,149). Combined QKV/WO regressed at (15,839), fixed on this sample by adding router signs. Control and mixed12 have the best joint top-1 results. The latter has higher mean KL on both corpora despite 99.72% SWE agreement. Check long positions for the fast variants, with the same prompt coverage and precision controls. Reject the severe prompt regressions.

**Reduction barrier.** B5f804934fe recorded the last 2048-position local partial near 48.3 µs, followed by head gathering, combination, multicast and release. The first shared arrival need only cover the 32 stripes that own a given KV head. With a 72-way barrier removed, forecast .8–2 µs saved per visit plus any overlap from completing the earlier head group independently. Use the existing leader's counter only for the last global release. The first two epochs are unchanged. The six head workers have private unused counters at the corresponding address. Limit to direct B1/B2; keep all other cases unchanged. Estimate .08 h design and verification, .025 h device. Also compare a second approach sending the B1 partials directly into the head receivers before notification, avoiding up to 32 remote reads of 640 bytes per receiver (≥.47 µs link time plus issue).

At 891a33f7e3d both native B2/4 TRISC1 builds passed the relocation check. All 13 CPU cache tests also passed after adding the independent head options. The SDPA experiment compares the direct baseline against six local arrival counters, then adds B1 partial delivery. It retains B16 as a control. All area movements are inside the existing CBs. The writer observes the same 9-page metadata ring as the V stream. Each consumer owns its counter, resets it before producing a gate result, and uses only the first 32 partial slots.

**Independent folded expert sums.** At 38e2df9c00c the grouped expert products measured 104 µs B1 and 886 µs B16. Over 48 visits the expected difference between 1.936 ms B16 separate-low and .886 ms folded is 50.4 ms, a large share of the 88.4 ms B16 at 512 on fb750a17304. Prioritize full-depth verification at .04 h device and .04 h for scheduling. The folded method groups K mod 8 in spare rows, then adds eight groups with a balanced tree and accumulates W2 in expert order. Visit-level error fell by about half on two trials, but route differences can grow through recurrence. Keep the signed projection and TP control used at fb750a17304, with validated WO and controller folds and cached 8-row attention heads. Also measure short prefill since 128 on the isolated visit took 3.139 ms vs 4.98 ms, but 2048 took 28.39 ms vs 22.84 ms.

**Controller warmup failure.** e1d2907e9ef reached .00119848/.00257561/99.46% on 553 positions with 386 changed expert sets (first visit 24 token 346), then stopped in the B1 decoder after both 16-row warmups. Automatic triage found all chips at operation 814, before QKV. On the controller up projection UNPACK was in local.hpp:194, PACK reserving the fourth 8-page mask block with 24 pages still outstanding in CB60, and Math blocked on its address mailbox. The watchdog killed the job at .0815 device h including triage and reset the chips. Cancelled the queued db935a56eb3 run with the same controller options before board acquisition. Scheduled the changed expert tree separately at a1a38dfb1d5 without the two B1 controller and WO changes. Estimated .045 device h.

**Head-plane prefetch.** Use a second 4 KiB group in CB59 to overlap expansion of the next four tiny high factors with matmul. With the cached query this removes three mailbox synchronizations from each 4-tile PV product, including each local 128-token partition. Bound by the plane expansion and QK/PV time. Expect 1–4 µs per active visit at 512 positions. Assess at B2/4/8/16 with the compact-row trials. Reject a burst path that assumes a 32-row MOP. Estimate .04 agent h plus .03 device h.

**Router staging results.** e60f0828256, .0123 device h. Staging the 4.72 MB of masked router weights on 96 workers gave the following times in microseconds. All 16 comparisons matched with zero delta and zero route changes at visit 0. One copy is preferable at 128 and 2048. It saves 4.15 and 10.82 ms respectively projected over 48 visits, below the 15–40 ms forecast. The second copy only helps at 512. No reason to replicate four times.

| Rows | Streamed total | One copy | Two copies | Four copies | Route alone, streamed to one |
|---:|---:|---:|---:|---:|---:|
| 1 | 538.88 | 524.16 | 510.39 | 534.44 | 195.34 to 151.56 |
| 128 | 4959.71 | 4873.19 | 4899.06 | 4929.76 | 538.28 to 451.87 |
| 512 | 8373.40 | 8314.71 | 8284.55 | 8322.43 | 622.04 to 546.50 |
| 2048 | 22863.84 | 22638.32 | 22678.47 | 22738.50 | 1698.99 to 1494.69 |

**Contiguous router products.** At 2048 the 64 active workers each make two passes of 4 × 8 × 72 HiFi4 matmuls, 218.45 µs at 64 cycles per tile vs 1494.69 µs measured with one copy. Moving the repeated 604 MB on chip may already dominate. Issue eight K steps per call with the same partial registers and plane order, targeting 80–200 µs per visit at 2048 and 20–60 µs at 128. Estimate .045 agent h plus .02 device h. At e055f7dd3ac all 16 cache tests and all four TRISC1 loader checks passed.

**One stage at a time.** At 596a74b267b the scaled shared bank with 24 paired visits matched 99.46% on the short text and 97.00% on the first SWE exchange. At 12 visits those values fell to 98.73% and 90.90%. Both matched 67/67 generated tokens. Test each of the three remaining dense computations independently on unpaired visits. All use the same weights and KV precision. Affected B1 ceilings from c97e3aa884e are at most 2.3 ms in the front and gates, 3.0 ms in attention and WO and 3.0 ms in the experts. In the compact middle test ordinary expert products, with up to half of the 2.448 s expert stage at 4096 affected, and repeat with the late controller and WO kept precise. Estimate .06 agent h, .09 device h. No production switches.

#### Shared scaled QKV and late precision at 596a74b267b

.0939 device h for all nine cases. Each cell reports mean KL / p95 KL / top-1 percent. Set changes include the first affected visit and position. The suffix dense moves the alternating signs from the accumulator to the input and uses the dense product after the split.

| Case | Reasoning 553 | Matched 436 | Changed sets | SWE 1066 | Generated 67 | Changed sets |
|---|---|---|---|---|---|---|
| split24 | 0.0011985 / 0.0025756 / 99.46 | 0.00057389 / 0.0018235 / 99.54 | 386 at 24,346 | 0.032784 / 0.037501 / 97.00 | 6.9311e-06 / 1.6015e-05 / 100.00 | 1084 at 24,387 |
| split18 | 0.0011317 / 0.0045731 / 99.46 | 0.00071128 / 0.0021937 / 99.54 | 720 at 18,528 | 0.080149 / 0.20367 / 94.09 | 3.9269e-05 / 0.00013572 / 100.00 | 3214 at 18,42 |
| split12 | 0.0025369 / 0.0081431 / 98.73 | 0.0014743 / 0.0051809 / 99.31 | 1463 at 14,285 | 0.11906 / 0.38489 / 90.90 | 8.0887e-05 / 0.00046683 / 100.00 | 6384 at 12,395 |
| split6 | 0.0069692 / 0.017986 / 97.11 | 0.0036852 / 0.0093079 / 97.48 | 2992 at 6,568 | 0.24691 / 1.1578 / 86.40 | 0.00014775 / 0.00026108 / 100.00 | 10518 at 6,76 |
| split24_dense | 0.0013881 / 0.0039094 / 99.10 | 0.00063604 / 0.0016121 / 99.31 | 518 at 24,95 | 0.038342 / 0.051193 / 96.62 | 1.0552e-05 / 3.8133e-05 / 100.00 | 1150 at 24,387 |
| split18_dense | 0.0016424 / 0.0049025 / 99.46 | 0.00071763 / 0.0020709 / 99.77 | 671 at 19,539 | 0.08623 / 0.25176 / 93.53 | 1.4591e-05 / 6.2328e-05 / 100.00 | 3769 at 18,888 |
| split12_dense | 0.0024021 / 0.0082611 / 98.92 | 0.0013852 / 0.0050517 / 99.77 | 1510 at 13,487 | 0.10663 / 0.4031 / 90.99 | 0.00023989 / 0.00037887 / 100.00 | 6643 at 12,395 |
| split6_dense | 0.0033147 / 0.010541 / 98.55 | 0.0022698 / 0.0073345 / 99.08 | 1952 at 8,358 | 0.27682 / 1.4327 / 86.96 | 0.0002242 / 0.0012312 / 100.00 | 11392 at 6,111 |
| mixed12_scaled | 0.00027143 / 0.00050775 / 100.00 | 9.9841e-05 / 0.00033882 / 100.00 | 122 at 26,293 | 0.0054062 / 0.0057793 / 99.16 | 1.2293e-06 / 4.2135e-06 / 100.00 | 335 at 25,712 |

The first 67 generated positions all agreed on top-1 even with very different first-exchange errors, so retain the full diagnostics. Moving the switch earlier than 24 loses at least six points on the full exchange. Dense late QKV does not recover the regression. The mixed layout (12 expanded, 24 compact, 12 unpaired) with scaled QKV holds 100% on both reasoning sets and 99.16% on the full exchange. Ordinary signed QKV with that cache held 99.72%. Carry both to the long controls. At c3de2dae880 all 17 host tests passed, including the independent transitions and per-visit cache strides.

**Sharded router reader offset.** At f0da56c5096 (.0056 device h) 1 and 17 rows were exact, with routing taking 54.60 and 70.94 µs. At 128, 635866 of 1179648 values differed from the single-step reference, max .005548. Each active owner on the four-column schedule publishes 72 pages into the 144-page activation ring CB7. The second data mover still calculated its offset for 32 rows per owner, where only a partial final block rotates the ring. This can mix the lower activation term of a reused expert with another wave. Compute the phase from the exact same group as the writer. The host check enumerates 55296 worker and length pairs and 221184 wave addresses. Repeat with no shared bank, one copy and four copies on two visits. Estimate .025 h agent and .035 h device.

**Same-trace comparison at 32K.** The new real_history option retains the 32K result, scores the actual B1 plan for the following 461 tokens and checks the logits at every complete replayed page against those decoded one at a time. This fits the 436 measured positions in the timing trial for roughly 10–15 extra seconds. Select mixed12 ordinary signed QKV as the first 1M-capacity control, with a separate low expert product, small attention operands, compact rows B2/4, and a single router copy on the masked visits. Leave the sharded-column experiment out pending validation. All fifteen native TRISC1 builds passed relocation checking. Based on the separate-low measurement and the single-layer timings, expect 70–95 ms at B16 and 16–20 ms B1 at 32K from 158.17/20.30 ms fully expanded. Estimate .045 h implementation, .075 h device.

**Carry the extra correction bit.** 2d10ce94aef full scaled QKV at 32K measured .003761/.010505/97.02% at 436 positions with 170101 changed expert sets vs 213817 at 706ca7fb41b. The first six visits match every set vs seven changes previously. The first departure was visit 6, token 22966, with 0.05960 × 10⁻⁶ margin. Splitting at 24 held 97.48% and improved mean KL to .002938, with 170656 changed sets. The mixed-precision hardware budget at 1M makes expansion speed important. In earlier tests f265ef4537f, the compressed offset format cost 653 µs vs 355 µs on a B1 32768 global layer and 100.4 vs 67 µs on a local layer. Four compact groups therefore cost about 1.86 ms/step.

At 0a1c1d43ddc all 30720 normalized RHS words were invariant to toggling the last bit under QK and PV. Add 1 to bit zero of the high KV word while subtracting nine from the exponent and reversing the sign. The carry produces the missing low mantissa bit in position one. Zero the denormal lanes as before. This removes two of about ten vector instructions on the expansion path. Target .20–.37 ms per B1 step at 32K. Estimate .05 agent h and .02 device h for two vector lengths checked against both physical pages and outputs.

#### Long replays on shared scaled weights, 2d10ce94aef

This .1554 device h sweep uses the same physical projection and router weights for five different prefill and decode schedules. Every case passed cold vs resumed and teacher vs last prefill logit checks. Recording the final prompt chunk and replaying without recording gave identical logits. In 48 × 32768 expert sets, all ordered selections were identical up to the stated switch, then the sets were compared after sorting all eight expert IDs. Times include the router recording kernel. Dense24 changes the signed QKV products after the switch.

| Schedule | 128 s | 4096 s | 32768 s | Mean KL | p95 KL | Top-1 | Changed sets | Changed vs full |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| full | 0.28991 | 3.74714 | 32.69650 | 0.003760956 | 0.01050491 | 97.02% | 170101 | 0 |
| split24 | 0.20903 | 3.05993 | 27.76950 | 0.002937565 | 0.0110902 | 97.48% | 170656 | 49935 |
| split18 | 0.18896 | 2.88505 | 26.48420 | 0.004762635 | 0.0185884 | 96.79% | 173021 | 112690 |
| split12 | 0.17126 | 2.73406 | 25.41103 | 0.009921501 | 0.02545199 | 96.56% | 221705 | 206834 |
| dense24 | 0.20350 | 2.93936 | 26.80049 | 0.002957494 | 0.01154305 | 97.25% | 170612 | 49906 |

The 24-visit split slightly improves agreement on the long set over the fully paired control and gives the best mean KL here. Switching at 18 or 12 loses short and long accuracy. Dense24 saves a further .969 s on the long input, but has higher short and long error. Keep split24 as a comparison for the mixed and per-stage alternatives. These are decoder diagnostics. No API change.

**Prompt widths.** With the 139 recorded SWE requests, replaying the uncached length distribution using the seven current powers of two calls 419 wide traces including 30 full chunks. The measured 128 and 2048 slope at c97e3aa884e gives .197 s of fixed cost per call. Extra widths of 96,192,384 reduce that count to 337, saving up to 16.16 s in this two-task sample before allowing for width-dependent efficiency. Adding 768 gives 322. A dynamic program over all exact sums of these widths gave the same counts as the largest-first policy. The 672 extra rows need roughly 120 MB at 718.8 MB for all seven existing widths plus decoder plans, within the 310 MB free before reserving the 32 MiB byte workspace. A fourth extra width doubles that allocation for just 15 launches. Start with three, preserving working space for vLLM. Compare full new and baseline logits on non-page-aligned suffixes and following single-token decode. Estimate .06 agent h and .07 device h. Carry experiment at 72e789bd457 passed the exhaustive host comparison over both signs, 31 exponents, 1024 high fractions and 256 bytes.

#### Independent attention arrivals and direct placement

404dc7a1991 completed in .0173 device h with exact cache, projection and output checks for all 18 replays. Times in microseconds per isolated attention visit.

| Batch | History | Common barrier | Per-head counters | Counters and direct B1 placement |
|---:|---:|---:|---:|---:|
| 1 | 128 | 50.286 | 47.043 | 48.013 |
| 1 | 2048 | 60.170 | 59.964 | 57.633 |
| 1 | 32768 | 248.571 | 240.104 | 241.262 |
| 2 | 4096 | 138.887 | 132.603 | 132.689 |
| 2 | 2048 | 74.016 | 70.924 | 69.955 |
| 16 | 4096 | 480.225 | 485.708 | 475.188 |

Use direct placement in the next comparison for its improvement on the 40 local visits. The projected saving is .160 ms per step on B1 32K. At B16 the alternate synchronization does not execute. At a20171660a7 B2/4/8/16 folded expert transfers saved 48/80/121/208 µs per visit, projecting 1.15/1.92/2.90/4.99 ms respectively on 24 paired visits. Build-check the combined B1/2/4/8/16 images with the scaled QKV bank and two cache schedules. Estimate .03 h agent and .02 h CPU wall.

**Capacity and time control.** The final 512-row standalone global visit at 1048064 used 8192 physical addresses at a1a38dfb1d5, representative repeated prefix. Expanded 403.54 ms vs packed with scratch 417.35 ms, exact cache and output. This is not a full prefill. The linear slope projects roughly 57 minutes over eight such visits and 512 chunks, before other stages. Both joint expert and head builds passed the native relocation check (10 images split, 15 mixed, .010 wall h).

**Evaluation concurrency.** The synchronized workload estimate assumes all requests arrive together. Recovered tool waits independently from the timestamps on 64 and 75 assistant steps and non-streaming completion durations, without inspecting reply contents. Total waits after the first response were 60.71 and 220.01 s, median ~.3 s, longest 31.35 s. At B4 some slots will be vacant during those waits. Estimate .08 agent h and .006 CPU h for event-driven timing on those two workloads at candidate history costs. Evaluate time to the 3000 s cap separately from overall throughput. No change to the harness timeout or score.

**Recorded timing simulation.** The queue_budget tool uses only length and time information, calibration to 4b7a2a12817 engine TTFT, output rate and wall time, and fixed 3000-second deadline accounting. With the two tasks in order, the solo control at 6b2e9b058ab recovered the observed 1465.22 s to within 1 µs. The per-turn tool gaps are nonnegative. Cumulative estimates below are for 50 repetitions of each task with their measured prefix hits. This tests throughput and deadline sensitivity, not performance on the actual 100 distinct issues. New arrivals wait for the current step, prefill serializes, active decode cost follows the longest request in the next power-of-two bucket. Setup and verifier overhead are outside agent time, charged equally to tasks. Runs exceeding the deadline continue in the timing model so the projected hours do not get an artificial benefit from failures.

At c97e3aa884e measured step costs, 7 widths give B1/B2/B4 28.35/30.71/24.85 h with p90 agent times of 1072/2501/4420 s. The extra widths save .279/.310/.266 h. The B4 case exceeds 3000 seconds on half the simulated tasks. This older configuration cannot meet the B4 objective. Calibration and replay took ~1 s CPU per configuration. The final forecast will use the joint measurements and the new short eval.

At a1a38dfb1d5 the standalone correction window run failed the optional native conversion comparison after passing physical pages. Native changed about 1.1% of outputs. Exclude it. The exact 32768+512 wide trials measured 13.721 ms baseline, 12.730 ms deferring softmax work, 12.802 ms using the shared base for PV, 12.215 ms with staging and both options. Retain only after full coverage.

**Single-row mismatch.** a1a38dfb1d5 measured .699 s for 579 rows in the full folded expert test. KL .000001418/.000008400, top-1 100%, zero expert set changes. All 579 rows matched narrow B16 chunks exactly, then all 200058 B1 logits differed from the first fork at 512, peak 2.552. Reject until fixed. The new test records the first mismatched attention or expert branch against a simultaneous independent B16 fork before performing the same strict checks. Independently vary the expert handoff, head operand shape and QKV tile construction without changing arithmetic. Estimate .06 h agent, .06 h device. e055f7dd3ac (.0051 h) stopped at the B8 assertion for options meant for B2 and B4. Its single-layer harness passed the options directly. Repeat with per-batch scheduling, keeping the guard.

#### Role of individual corrections at c3de2dae880

.1151 device h. Same columns as the last sweep. The split24 tests restore individual or combined high-product masks from visit 24. The first two mixed12 tests disable the expert masks on visits 12–35, the second also restores the late controller and WO. Mixed12_all uses all masks to the end. The cache storage changes independently.

| Case | Reasoning 553 | Matched 436 | Changed sets | SWE 1066 | Generated 67 | Changed sets |
|---|---|---|---|---|---|---|
| split24_ctrl | 0.0014132 / 0.002189 / 99.64 | 0.00070702 / 0.00082009 / 100.00 | 351 at 24,346 | 0.017409 / 0.030063 / 96.62 | 1.2837e-05 / 2.1278e-05 / 100.00 | 1177 at 24,164 |
| split24_wo | 0.0012496 / 0.0025957 / 99.28 | 0.00073088 / 0.0011881 / 99.31 | 335 at 24,126 | 0.026871 / 0.033788 / 97.56 | 3.3642e-06 / 1.8013e-05 / 100.00 | 1055 at 24,387 |
| split24_expert | 0.00088585 / 0.0021223 / 99.82 | 0.00081209 / 0.0015159 / 99.77 | 419 at 24,346 | 0.04183 / 0.047366 / 96.90 | 2.8671e-06 / 1.8513e-05 / 100.00 | 1153 at 24,387 |
| split24_projections | 0.00082372 / 0.0014002 / 99.64 | 0.00042111 / 0.00055832 / 99.77 | 352 at 24,114 | 0.028338 / 0.032553 / 97.19 | 2.456e-06 / 1.4404e-05 / 100.00 | 1001 at 24,387 |
| split24_all | 0.00047413 / 0.0014247 / 99.64 | 0.00029628 / 0.001194 / 99.54 | 361 at 24,114 | 0.014265 / 0.025522 / 98.22 | 4.0608e-06 / 1.6543e-05 / 100.00 | 879 at 24,387 |
| mixed12_early_expert | 0.0027403 / 0.012458 / 98.37 | 0.001236 / 0.0035021 / 99.31 | 855 at 17,5 | 0.09288 / 0.31063 / 93.15 | 4.2941e-05 / 0.00023465 / 100.00 | 4785 at 13,585 |
| mixed12_projections | 0.0026046 / 0.011784 / 98.37 | 0.0010442 / 0.0034337 / 99.31 | 852 at 17,5 | 0.092232 / 0.29843 / 93.06 | 4.0077e-05 / 0.00021824 / 100.00 | 4782 at 13,585 |
| mixed12_all | 7.1769e-05 / 0.00012079 / 100.00 | 7.9318e-05 / 0.00016734 / 100.00 | 88 at 26,293 | 0.005041 / 0.0031206 / 99.34 | 9.3468e-07 / 2.4789e-06 / 100.00 | 293 at 25,712 |

The joint restoration on split24 recovered 1.22 points on the SWE prompt and completion together, while individual changes range from −.38 to +.56 points. None recovers the mixed12 prompt quality. Removing expert masks at visit 12 brought the first changed expert set forward to visit 13 from 25 in the SWE trace and cost six points. Reject. Full masks in mixed12_all give the best short reasoning KL among these eight and a .18 point gain on SWE relative to mixed12_scaled. The earlier ordinary mixed12 test was .38 points better again on that trace and uses the original eight signed planes in place of six. Carry forward full masks only where the measured time and precision warrant it. No model-written disagreements in this comparison.

337ebb9a49b stopped at fixture selection in 2.8 s. The long fixture covers visits 0 and 5. Use both instead of requesting the missing 18.

**Stage counters.** At 788b3e0777b (.0596 h) warmed all ten decode plans and both dynamic widths with 435084288 bytes free per chip after trace capture on a 9232-block pool. First 128 tokens took .24301 s. Stage accounting failed before emitting the bounds as the driver supplied expanded_prefix to a function without that argument. Mirror the byte width rule in decode and check all cache transitions against it at short, local-window, long and maximum lengths. Estimate .015 h agent and .09 h device to repeat the complete measurement. The joint controller/attention/activation offline compilation also passed all 15 relocation checks in .005 h.

#### Correction expansion in fused decode

da913b7bf99 passed nine host tests including all 30 stage-to-decode comparisons. The isolated 72e789bd457 device test took .0368 h. Each of 24 comparisons against expanded offset corrections was exact, including the final page on the 8192-address permutation of identical immutable prefixes. Times below are per visit in µs. At 1M the full and compact layouts have respective floors of 4193.79 and 3145.34 µs. The mixed diagnostics at 658106425c1 also passed the corrected inactive-row comparisons before a separate packed helper failure.

| Visit and batch | Expanded | Full heads compact | Full carry 32 | Full carry 64 | Small compact | Small carry 32 | Small carry 64 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Local 2048 B1 | 66.18 | 101.42 | 146.43 | 100.19 | 97.95 | 134.96 | 90.87 |
| Global 4096 B16 | 679.99 | 1223.52 | 1781.97 | 1144.22 | 1155.97 | 1720.97 | 1067.92 |
| Global 32768 B1 | 351.09 | 648.53 | 941.30 | 604.95 | 614.08 | 927.43 | 567.41 |
| Global 1048448 B1 | 8608.61 | 16905.10 | 25288.15 | 15553.31 | 16067.30 | 24419.36 | 14686.41 |

Four global and twenty local compact visits project a .328 ms B1 gain at the target and 5.665 ms at 1M with small heads. The 32-word group loses at every point. Select 64-word carry only on the six-plane banks. No physical encoding or wide arithmetic change. Estimate .015 agent h for integration and independent transition tests.

2c22ddcfa71 passed ten host checks. **Prompt storage and length selection.** A dry run of the actual visit schedule uses seven of ten allocated residual states at peak, visits 25–29 and 37–41. With 5472 prompt rows, releasing the three unused tensors frees 151289856 bytes per rank before allocator rounding. The remaining two controller inputs, saved blocks, current input, loop entry and output must never alias. Keep the selection of the first free slot. Enumerate independent traces in 32-token units including exact power-of-two requests. Over lengths 32 to 2048 current seven widths take 193 launches and up to six per request. Additional 96, 160, 192, 224, 736 widths with minimum-count decomposition take 136 and at most three while retaining the same amount of padding. This projects 300 launches vs 419 on the 139 recorded requests, saving 37 relative to the 10-width plan and ~.06 h per 100 trials at .12 s per avoided launch. Estimate .045 h agent and .10 h device if memory and trace predictions hold. Use width-specific checks including partial first and last pages and the next decode at the same absolute position.

At c871cda2730 both host tests passed (.000003 h execution). They track individual logical states across all 48 visits, including prior loop outputs and entry blocks, and enumerate every length from 1 through 4096. The 12 widths are the seven powers of two plus the five that minimize total launches on a uniform distribution over all 64 lengths after tile rounding with up to 1440 additional rows. The two-trajectory projection is separate from selection. Agent time ~.033 h up to the host tests.

**Upper L1 bound.** At 59e1bde7cf0 (.0174 h) 10 prompt widths left 184163328 bytes DRAM per rank before warmup. Warmup stopped on an L1 overlap in the experts, region ending at 1556480 while the first live object was at 1555008. The larger trace set has per-width global semaphores for both exchanges and reductions. Two more widths require 20 additional aligned semaphores, estimated 640 B per worker. Leave a 4096 byte small partition for the explicit slot option, freeing another 4096 B at the top of ordinary L1 in the separate-low diagnostic and 20480 B in the folded one. Expected margin with the 40-page ring is 1984 B and with the 24-page fold plus four extra FP32 tiles 18368 B. No model allocation targets the small partition. Keep all checks. Estimate .015 h agent and .10 h device including the width test.

358389412cc passed all seven length and mixed-cache host checks in .014 s. For power-of-two or 10 widths the duration model gets the same first trace under either selector at all 64 boundaries. The 12-width case differs at 1472 padded tokens, using 736 + 736 in place of 1024 + 256 + 192. Exercise this choice on the hardware check of the exact unaligned suffix and next decode, along with 480, 960 and 1984. Compare the 12-width and 11-width cases to leave one width of trace space if needed. Estimate .015 h agent within the same full-pool device run.

b06a1e07e75 (.0278 h) B16 vs wide exactly equal at 512. B1 first differs at attention residual 18, the first controller visit, all 2304 elements changed with peak 2.147083 and 200058 logits changed. Switching expert activation alone produced the same difference. Switching to full attention operands, with either expert activation, produced zero changes. Retaining the 8-row heads but disabling folded QKV and its load/pair/unroll options also gave zero changes. The temporary control plan remained referenced when replaying the earlier trace, triggering the trace liveness guard. Release all trial allocations before replay. Withdraw the incompatible da913b7bf99 mixed run while still waiting for the lock. At ba4001e3296, B1 scaled signs with tiny heads and INK_CTRL_UP_INPUT passed isolated visits 18 and 23 at 304.44/304.71 µs vs added blocking 301.84/309.80 and vector 309.51/308.18. Try that jointly with the folded controller and output, new arrival and expert transfer in the 24-visit paired case. All 15 offline relocation checks passed on its mixed-cache extension. Estimated .06 device h, .05 agent h.

All 15 mixed arithmetic images compiled offline in .006 h with the compact head schedule and the unfolded QKV path that passed the B1 comparison. Use the 12/24/12 layout, full 1M capacity, corrected per-visit floor, original eight QKV lanes, nine-bit carry, paired folded experts through 36, and separate schedule for late visits. Keep the same teacher and fork checks. The measured 567 µs compact global time implies .865 ms more overhead vs all expanded at B1 32K. Estimate .11 device h with the full two-pass stage profiles. 20483a46a98 also confirmed 27.948 h at B1 vs 28.075 h with ten traces using the c97e3aa884e control, excluding warmup.

**Address-level diagnosis.** The four live objects that stopped b06a1e07e75 were program-cache allocations from later control warmups. Construct and warm all controllers before capturing any program. Record the 12 raw convolution rows of the visit-18 private page at offset zero on all ranks and compare only the four freshly written rows per rank. The prior logits and per-stage residual checks remain in place. Test separate controller staging, input expansion, dense heads and cache selection. Estimate .04 h agent and .055 h device. At 41bb226092b prefetch gave 1140/1617/2179/3540 µs vs 1128/1620/2179/3542 µs for B2/4/8/16 visit zero. Do not select by these times.

At 41bb226092b the first folded comparison stalled on visit 0 after eight successful measurements. After 150 s idle, triage found every one of 288 UNPACK workers in fold_tiled (fold.hpp line 223). The watchdog ended the process and reset the device under the lock (.0593 device h). The compact stripe writer had already pushed 72 CB2 pages. After consuming that reservation the tiled folding path asked PACK to push the next 72 pages on the same CB. The device keeps a producer-local counter, so this second producer cannot make the expected 144 cumulative pages visible. Enforce separate producer ownership. With compact input the accepted direct path expands the same landing in reverse order and publishes only CB0 from PACK. The two masked banks per input tile replace eight separate high products for the ordinary local stream. At 64 cycles/tile, 72 × 6 saved tile equivalents per worker have a compute bound of 20.48 µs per visit. Test the 24 paired and 24 late visits through representative controller, local and global checks. Estimate .022 agent h and .024 device h.

#### Corrected short router at 337ebb9a49b

All 42 comparisons on visits 0 and 5 passed in .0166 device h. Visits used real gates, load balancing and per-expert counts. Widths 1, 17, 128, 237, 256, 263 and 512 cover both sides of the transfer threshold. At visit 0 with zero, one and four shared router copies respectively, routing took 135.91/125.90/183.80 µs at 128, 235.82/199.86/317.50 at 256 and 451.31/369.44/456.07 at 512. Visit 5 with one copy gave 124.81, 204.02 and 367.91 µs. The older 93cdf4199e9 one-copy K-block experiment took 441.94 µs at 128 and 540.94 at 512. Use one copy and the short-column split for active paired expert visits up through 512 prompt rows. Projected 11.38 ms gain at 128 over 36 such visits.

Use the same teacher, page-permutation and cold versus resumed checks as the adapter on the captured 1M-pool candidates. This avoids about 3–5 minutes of rebuilding every trace for a separate test. Retain the production adapter and HTTP checks when the selected flags are installed. Estimate .025 h agent and .04 h additional device time for five data sets with resume. At 20483a46a98, baseline timing against the two calibration trajectories gives a .406 h reduction at concurrency one per 100 tasks for all five additional trace widths, .371 h without width 224. Only a forecast.

**Layer audit.** The adapter test refactor preserved the syntax trees of warmup, prefill, decode and evaluation. Combine the two prompt checks into a table of every logical layer including recurrent visits. Confirm the count of per-position routing differences, all 48 ordered visits, all 16-row chunks and both fork checks against the prefill. The per-visit values come from the FP32-reference prefill comparison. The strict decode assertions separately cover every logit and every routed set on the chunk path, with all independent-branch logits compared between widths. Estimate .025 agent h. Run on the previous high-precision control first and keep release results separately.

At 015336fc3ac the full 8b02e48168f baseline passed all layer-report validations. Four truncated controls failed as intended. At 2c22ddcfa71 the optimized resident expert check completed in .0524 h. All 320 traces on both signs and visits 0,5 agreed with grouped decode on the expert sets and the raw partials. The shared W2 schedule lowered median 128 and 2048 timings from 2.818 and 27.959 ms to 2.226 and 21.608. A gain of .0213 and .2286 s respectively over 36 paired visits is material even with the unaffected stages. Validate 19837285b33 with both router optimizations, unfolded input QKV and all 12 prompt widths using the captured 1M pool. Record the first separate active-allocation checks before warmup, then all sampler feedback and resumed teacher checks. Estimate .16 device h including compilation and two independent cold branches for all five datasets.

#### Row-level softmax and staged probability products

The initial a1a38dfb1d5 test (.0126 h) passed corner positions but handed the timing code a non-tensor while reading its first profile. With the raw history tensor preserved, 85d66a09af4 (.0585 h) passed all 26 point comparisons, 9 global and 9 local continuations and the B1/B16 controls. At 32768+512 the options row, defer and ahead_pv cut the observed global 13.701 ms to 12.076 ms. Word8 reduced it to 11.633 ms. Local times were 1.075/1.035/1.016 ms. Versus the prior throughput, the projected saving for a 32K cold prompt with 24 expanded paired layers is .265 s across 4 × 64 global waves at half history plus .076 s across 20 × 64 local waves. At 1M the same slope suggests ~4.1 minutes off the global part alone. Use only on the paired portion, leave the timing instrumentation out and validate compact positions and packed cold requests separately. Estimate .022 agent h and .09 device h combined with a path check.

#### First folded-expert scaled result

20483a46a98 (.0372 h device) solved the independent-row failure with scaled signed QKV and the alternate controller handoff. All 579 and 1066 real prefill rows matched narrow chunks on every logit and expert selection. All 16 independent B1 forks matched B16 on each prompt. Widths 608 and 1088 took .52160 and .88641 s. At positions 512 and 1024 the B1/B16 times were 12.048/45.553 and 12.173/48.013 ms. At 512 B1 useful DRAM floor 5.0703 ms gives 42.08%. However SWE 1066 top-1 was only 90.90%, mean/p95 KL .14870/.55047, 6877 changed selections starting at (10,149), before the switch at 24. Reject this arithmetic. The changed set follows a median 2.519 ppm attention residual error. The reference margin there was +1.01328 ppm. Compare the ordinary and scaled signed QKV banks with and without the signed router. Use the identical paired arithmetic otherwise and verify both reasoning and the full SWE prompt. Estimate .026 h agent and .10 h device for seven comparisons.

<details><summary>Full per-visit audit of the rejected arithmetic</summary>

Each row gives changed top-eight expert sets, median relative attention residual error, median relative
layer output error and largest relative layer output error. Errors are parts per million against FP32.
The reasoning and SWE prompts have 579 and 1066 input positions respectively. Visits start at zero.

- short mean KL / p95 KL / top-1 percent 0.0010958 / 0.0035583 / 99.46
- agent_first mean KL / p95 KL / top-1 percent 0.1487 / 0.55047 / 90.90

| Visit | Sets | Residual | Output | Peak | SWE sets | SWE residual | SWE output | SWE peak |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 1.607 | 1.807 | 4.4 | 0 | 1.649 | 1.946 | 4.5 |
| 1 | 0 | 1.795 | 1.668 | 3.1 | 0 | 1.826 | 1.710 | 4.2 |
| 2 | 0 | 1.613 | 1.590 | 3.0 | 0 | 1.621 | 1.616 | 3.4 |
| 3 | 0 | 1.538 | 1.520 | 3.1 | 0 | 1.515 | 1.562 | 3.1 |
| 4 | 0 | 1.482 | 1.473 | 3.6 | 0 | 1.488 | 1.486 | 3.0 |
| 5 | 0 | 1.536 | 1.374 | 3.6 | 0 | 1.513 | 1.442 | 4.0 |
| 6 | 0 | 1.344 | 1.451 | 4.5 | 0 | 1.412 | 1.540 | 4.9 |
| 7 | 0 | 1.805 | 1.837 | 8.6 | 0 | 1.860 | 1.946 | 8.3 |
| 8 | 0 | 2.071 | 2.208 | 11.8 | 0 | 2.044 | 2.235 | 7.2 |
| 9 | 0 | 2.388 | 2.639 | 14.0 | 0 | 2.352 | 2.603 | 11.2 |
| 10 | 0 | 2.690 | 2.587 | 15.0 | 1 | 2.519 | 2.509 | 49483.0 |
| 11 | 0 | 3.242 | 3.138 | 18.0 | 1 | 20.818 | 20.843 | 62859.8 |
| 12 | 0 | 3.770 | 3.951 | 17.5 | 4 | 143.960 | 153.225 | 189867.7 |
| 13 | 0 | 4.175 | 4.092 | 18.2 | 6 | 392.694 | 354.273 | 168776.6 |
| 14 | 0 | 4.227 | 4.044 | 20.3 | 9 | 624.209 | 578.251 | 148485.5 |
| 15 | 0 | 3.967 | 3.767 | 23.1 | 12 | 698.516 | 644.703 | 185636.3 |
| 16 | 0 | 3.376 | 3.150 | 22.0 | 9 | 859.169 | 751.693 | 133130.1 |
| 17 | 0 | 2.899 | 1.913 | 29.1 | 8 | 941.754 | 591.426 | 98972.2 |
| 18 | 0 | 1.837 | 2.103 | 25.2 | 31 | 1292.937 | 1313.837 | 110256.5 |
| 19 | 0 | 2.102 | 2.198 | 33.1 | 51 | 2029.011 | 2202.736 | 130088.5 |
| 20 | 0 | 2.425 | 2.591 | 41.0 | 68 | 2559.438 | 2878.296 | 238978.9 |
| 21 | 0 | 2.701 | 2.979 | 47.2 | 79 | 3533.256 | 3916.217 | 334789.5 |
| 22 | 0 | 3.149 | 3.329 | 56.8 | 103 | 4559.101 | 5034.153 | 392451.0 |
| 23 | 0 | 3.939 | 4.458 | 69.3 | 124 | 6596.625 | 7122.941 | 551954.2 |
| 24 | 2 | 645.081 | 579.228 | 272874.2 | 142 | 12729.544 | 16620.424 | 592411.5 |
| 25 | 3 | 604.376 | 561.862 | 230375.9 | 171 | 18357.929 | 19074.490 | 633545.3 |
| 26 | 5 | 713.779 | 654.939 | 174153.5 | 172 | 20953.353 | 21810.703 | 663276.1 |
| 27 | 5 | 686.714 | 610.309 | 131437.7 | 179 | 20730.222 | 21512.909 | 642137.3 |
| 28 | 3 | 598.212 | 560.553 | 97147.7 | 166 | 19343.456 | 19632.133 | 524645.5 |
| 29 | 2 | 584.017 | 463.919 | 53846.3 | 121 | 16372.457 | 13253.042 | 333758.5 |
| 30 | 8 | 465.799 | 427.059 | 93214.7 | 254 | 10216.686 | 12979.860 | 484365.8 |
| 31 | 9 | 520.521 | 516.317 | 78969.2 | 258 | 13429.472 | 15310.071 | 452182.1 |
| 32 | 5 | 588.348 | 607.544 | 74343.7 | 286 | 15559.762 | 18959.904 | 479708.3 |
| 33 | 11 | 714.875 | 758.847 | 80018.7 | 289 | 18996.637 | 23782.350 | 567335.7 |
| 34 | 11 | 885.941 | 887.470 | 85996.4 | 294 | 22865.454 | 29315.321 | 593563.7 |
| 35 | 10 | 1496.109 | 1562.956 | 130937.0 | 309 | 30314.438 | 41113.067 | 826493.5 |
| 36 | 17 | 2249.155 | 2388.007 | 177888.1 | 308 | 29661.201 | 41098.416 | 671387.7 |
| 37 | 26 | 3181.480 | 3203.174 | 159334.7 | 366 | 35360.072 | 52133.363 | 720232.7 |
| 38 | 29 | 4979.703 | 4693.801 | 166953.5 | 308 | 47644.228 | 53912.152 | 864281.3 |
| 39 | 33 | 4775.617 | 4571.599 | 163568.4 | 317 | 45288.019 | 48879.702 | 910272.5 |
| 40 | 21 | 5549.699 | 4899.627 | 288142.5 | 295 | 42899.702 | 41137.319 | 1080049.5 |
| 41 | 30 | 5414.140 | 4757.036 | 199426.3 | 290 | 39502.695 | 34676.258 | 1344040.8 |
| 42 | 22 | 4106.196 | 5194.845 | 198986.0 | 222 | 30430.118 | 44069.257 | 953403.3 |
| 43 | 24 | 4632.284 | 5241.621 | 228467.5 | 329 | 37218.966 | 49698.401 | 1019288.8 |
| 44 | 29 | 4848.212 | 4985.956 | 443453.3 | 279 | 41912.775 | 51699.959 | 1272240.5 |
| 45 | 26 | 5339.250 | 5925.321 | 631336.8 | 323 | 48251.998 | 57675.727 | 1119445.0 |
| 46 | 34 | 6758.912 | 6321.195 | 541126.1 | 311 | 50739.396 | 49672.730 | 1626094.2 |
| 47 | 30 | 7089.899 | 6322.097 | 485708.1 | 382 | 51610.239 | 55310.052 | 1601872.2 |

</details>

## Six ordered visits with signed routing across 42 corrected visits at c5c3def23c5

The 9232-page pool has 6 expanded, 36 compact and 6 ordinary visits. Signed scaled QKV and signed router. Ordered experts with direct low products through visit 5 followed by folded products through visit 41. Shared expert inputs, 108-worker WO and resident ordinary attention.

### Shared prefixes

The second table under each decode heading gives measured time, useful DRAM time and excess time in microseconds.

| Batch | Cached tokens | Step ms | DRAM ms | Utilization |
|---:|---:|---:|---:|---:|
| 1 | 128 | 14.0733 | 5.0150 | 35.63% |
| 1 | 4,096 | 14.9992 | 5.2176 | 34.79% |
| 1 | 32,768 | 17.5899 | 5.9058 | 33.57% |
| 2 | 128 | 23.0133 | 6.8277 | 29.67% |
| 2 | 4,096 | 24.2830 | 7.7695 | 32.00% |
| 2 | 32,768 | 29.1902 | 8.2126 | 28.13% |
| 4 | 128 | 30.8445 | 9.2478 | 29.98% |
| 4 | 4,096 | 35.6076 | 10.4782 | 29.43% |
| 4 | 32,768 | 44.4561 | 11.7144 | 26.35% |
| 8 | 128 | 40.6082 | 12.7038 | 31.28% |
| 8 | 4,096 | 47.6472 | 13.2829 | 27.88% |
| 8 | 32,768 | 67.5977 | 18.0492 | 26.70% |
| 16 | 128 | 55.5242 | 15.5024 | 27.92% |
| 16 | 4,096 | 70.0493 | 18.5501 | 26.48% |
| 16 | 32,768 | 110.0655 | 28.0438 | 25.48% |

| Batch | Cached tokens | Block mixes + gates + QKV | Attention + O | TP sums + conv | Router + experts | Tail + remaining |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 3955 / 1157 / 2798 | 3580 / 361 / 3220 | 788 / 6 / 783 | 5020 / 3041 / 1978 | 729 / 450 / 279 |
| 1 | 4,096 | 3957 / 1157 / 2800 | 4459 / 563 / 3896 | 825 / 6 / 819 | 5018 / 3041 / 1977 | 740 / 450 / 290 |
| 1 | 32,768 | 3951 / 1157 / 2794 | 7105 / 1252 / 5854 | 821 / 6 / 816 | 5017 / 3041 / 1976 | 696 / 450 / 245 |
| 2 | 128 | 7260 / 1157 / 6103 | 5057 / 379 / 4678 | 1040 / 12 / 1028 | 8966 / 4830 / 4136 | 690 / 450 / 240 |
| 2 | 4,096 | 7248 / 1157 / 6092 | 6243 / 784 / 5458 | 954 / 12 / 942 | 9134 / 5366 / 3768 | 704 / 450 / 254 |
| 2 | 32,768 | 7227 / 1157 / 6070 | 11462 / 2161 / 9302 | 948 / 12 / 936 | 8776 / 4433 / 4342 | 777 / 450 / 327 |
| 4 | 128 | 9672 / 1157 / 8515 | 5695 / 416 / 5279 | 1314 / 23 / 1291 | 13367 / 7202 / 6165 | 796 / 450 / 346 |
| 4 | 4,096 | 9679 / 1157 / 8522 | 10088 / 1227 / 8862 | 1312 / 23 / 1289 | 13733 / 7621 / 6111 | 795 / 450 / 345 |
| 4 | 32,768 | 9679 / 1157 / 8522 | 20540 / 3979 / 16560 | 1275 / 23 / 1252 | 12111 / 6105 / 6006 | 852 / 450 / 402 |
| 8 | 128 | 11655 / 1157 / 10498 | 5958 / 490 / 5468 | 1949 / 46 / 1903 | 20116 / 10561 / 9555 | 931 / 450 / 481 |
| 8 | 4,096 | 11653 / 1157 / 10496 | 13769 / 2111 / 11658 | 2101 / 46 / 2055 | 19257 / 9519 / 9738 | 867 / 450 / 417 |
| 8 | 32,768 | 11653 / 1157 / 10496 | 34627 / 7616 / 27012 | 1960 / 46 / 1914 | 18412 / 8780 / 9632 | 945 / 450 / 495 |
| 16 | 128 | 13594 / 1157 / 12437 | 7293 / 637 / 6656 | 3071 / 92 / 2979 | 30541 / 13166 / 17375 | 1025 / 450 / 574 |
| 16 | 4,096 | 13589 / 1157 / 12432 | 21576 / 3879 / 17697 | 3273 / 92 / 3181 | 30620 / 12971 / 17648 | 991 / 450 / 541 |
| 16 | 32,768 | 13595 / 1157 / 12438 | 63331 / 14889 / 48441 | 3292 / 92 / 3200 | 28748 / 11455 / 17293 | 1100 / 450 / 649 |

### Restored final positions

| Batch | Cached tokens | Step ms | DRAM ms | Utilization |
|---:|---:|---:|---:|---:|
| 1 | 127 | 14.0448 | 5.0149 | 35.71% |
| 1 | 4,095 | 14.6017 | 5.2176 | 35.73% |
| 1 | 32,767 | 17.2447 | 5.9057 | 34.25% |
| 2 | 127 | 23.0157 | 6.9207 | 30.07% |
| 2 | 4,095 | 23.9355 | 7.5906 | 31.71% |
| 2 | 32,767 | 28.7993 | 8.2281 | 28.57% |
| 4 | 127 | 31.3634 | 9.7215 | 31.00% |
| 4 | 4,095 | 33.3193 | 10.5636 | 31.70% |
| 4 | 32,767 | 43.0309 | 12.2975 | 28.58% |
| 8 | 127 | 41.4956 | 13.5114 | 32.56% |
| 8 | 4,095 | 45.2714 | 13.6637 | 30.18% |
| 8 | 32,767 | 66.5750 | 19.0676 | 28.64% |
| 16 | 127 | 55.9755 | 16.9775 | 30.33% |
| 16 | 4,095 | 67.0349 | 18.1765 | 27.11% |
| 16 | 32,767 | 108.8809 | 29.4120 | 27.01% |

| Batch | Cached tokens | Block mixes + gates + QKV | Attention + O | TP sums + conv | Router + experts | Tail + remaining |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 127 | 3959 / 1157 / 2802 | 3527 / 361 / 3166 | 797 / 6 / 791 | 5012 / 3041 / 1970 | 751 / 450 / 301 |
| 1 | 4,095 | 3953 / 1157 / 2796 | 4071 / 563 / 3508 | 782 / 6 / 776 | 5011 / 3041 / 1970 | 784 / 450 / 334 |
| 1 | 32,767 | 3955 / 1157 / 2798 | 6728 / 1252 / 5477 | 756 / 6 / 750 | 5007 / 3041 / 1965 | 799 / 450 / 349 |
| 2 | 127 | 7278 / 1157 / 6121 | 5020 / 379 / 4641 | 954 / 12 / 942 | 9016 / 4923 / 4093 | 747 / 450 / 297 |
| 2 | 4,095 | 7254 / 1157 / 6097 | 5833 / 784 / 5048 | 891 / 12 / 879 | 9131 / 5188 / 3944 | 827 / 450 / 376 |
| 2 | 32,767 | 7252 / 1157 / 6096 | 11130 / 2161 / 8970 | 888 / 12 / 877 | 8770 / 4449 / 4321 | 759 / 450 / 308 |
| 4 | 127 | 9668 / 1157 / 8511 | 5604 / 415 / 5188 | 1157 / 23 / 1134 | 13961 / 7676 / 6285 | 974 / 450 / 524 |
| 4 | 4,095 | 9676 / 1157 / 8519 | 7855 / 1226 / 6628 | 1166 / 23 / 1143 | 13725 / 7707 / 6018 | 898 / 450 / 448 |
| 4 | 32,767 | 9678 / 1157 / 8521 | 18306 / 3979 / 14327 | 1213 / 23 / 1190 | 12862 / 6688 / 6173 | 972 / 450 / 522 |
| 8 | 127 | 11643 / 1157 / 10486 | 5800 / 489 / 5311 | 1783 / 46 / 1737 | 21245 / 11370 / 9876 | 1025 / 450 / 575 |
| 8 | 4,095 | 11646 / 1157 / 10490 | 11531 / 2111 / 9420 | 1866 / 46 / 1820 | 19278 / 9900 / 9379 | 950 / 450 / 500 |
| 8 | 32,767 | 11649 / 1157 / 10492 | 32422 / 7616 / 24806 | 1777 / 46 / 1731 | 19648 / 9799 / 9849 | 1079 / 450 / 629 |
| 16 | 127 | 13578 / 1157 / 12422 | 6898 / 635 / 6263 | 2850 / 92 / 2758 | 31580 / 14643 / 16936 | 1070 / 450 / 619 |
| 16 | 4,095 | 13581 / 1157 / 12424 | 19562 / 3879 / 15683 | 2765 / 92 / 2673 | 30105 / 12598 / 17507 | 1022 / 450 / 571 |
| 16 | 32,767 | 13587 / 1157 / 12430 | 61315 / 14889 / 46426 | 2800 / 92 / 2708 | 30173 / 12824 / 17350 | 1005 / 450 / 555 |

### Tokens 0 + 128

Uninstrumented 0.173115 s, 1.136% useful FPU utilization. The second replay took 0.170084 s, with 0.167975 s between stage clocks. Maximum marker 1.445 µs. Maximum rank spread 0.2925 ms.

| Part | Observed ms | FPU ms | DRAM ms | Gap ms |
|---|---:|---:|---:|---:|
| experts | 97.4507 | 1.3107 | 34.3649 | 63.0859 |
| front_qkv | 27.9316 | 0.4723 | 1.5787 | 26.3529 |
| attention | 16.6041 | 0.0159 | 0.1111 | 16.4930 |
| mlp_mix | 9.9132 | 0.0238 | 0.5551 | 9.3581 |
| project | 6.8103 | 0.1430 | 0.3686 | 6.4416 |
| mlp_tp_conv | 4.3259 | 0.0000 | 0.2246 | 4.1013 |
| attn_tp_conv | 4.2520 | 0.0000 | 0.2062 | 4.0458 |
| other | 0.6872 | 0.0015 | 0.4513 | 0.2359 |

### Tokens 0 + 4,096

Uninstrumented 2.940245 s, 2.278% useful FPU utilization. The second replay took 2.933940 s, with 2.882064 s between stage clocks. Maximum marker 1.523 µs. Maximum rank spread 1.9195 ms.

| Part | Observed ms | FPU ms | DRAM ms | Gap ms |
|---|---:|---:|---:|---:|
| experts | 1642.9256 | 41.9430 | 83.2916 | 1559.6340 |
| front_qkv | 520.6429 | 15.1130 | 17.5343 | 503.1086 |
| attention | 378.0407 | 4.5763 | 3.6204 | 373.4644 |
| mlp_mix | 97.4288 | 0.7626 | 16.0402 | 81.3887 |
| project | 88.1936 | 4.5756 | 1.8432 | 83.6180 |
| mlp_tp_conv | 79.7622 | 0.0000 | 7.0874 | 72.6748 |
| attn_tp_conv | 72.8417 | 0.0000 | 6.4976 | 66.3441 |
| other | 2.2283 | 0.0015 | 0.9372 | 1.2911 |

### Tokens 4,096 + 2,048

Uninstrumented 1.493554 s, 2.324% useful FPU utilization. The second replay took 1.492803 s, with 1.466015 s between stage clocks. Maximum marker 1.456 µs. Maximum rank spread 3.7291 ms.

| Part | Observed ms | FPU ms | DRAM ms | Gap ms |
|---|---:|---:|---:|---:|
| experts | 820.7238 | 20.9715 | 38.3954 | 782.3283 |
| front_qkv | 260.4219 | 7.5565 | 8.7671 | 251.6548 |
| attention | 214.5103 | 3.5166 | 1.9456 | 210.9937 |
| mlp_mix | 48.7047 | 0.3813 | 8.0201 | 40.6846 |
| project | 44.1124 | 2.2878 | 0.9216 | 41.8246 |
| mlp_tp_conv | 39.9197 | 0.0000 | 3.5450 | 36.3747 |
| attn_tp_conv | 36.5071 | 0.0000 | 3.2501 | 33.2570 |
| other | 1.1153 | 0.0015 | 0.4686 | 0.6467 |

### Tokens 0 + 32,768

Uninstrumented 25.314211 s, 2.428% useful FPU utilization. The second replay took 25.290571 s, with 24.803274 s between stage clocks. Maximum marker 1.526 µs. Maximum rank spread 3.7291 ms.

| Part | Observed ms | FPU ms | DRAM ms | Gap ms |
|---|---:|---:|---:|---:|
| experts | 13107.6785 | 335.5443 | 604.4748 | 12503.2037 |
| attention | 4797.2984 | 115.4947 | 35.3313 | 4681.8037 |
| front_qkv | 4166.4241 | 120.9040 | 140.2741 | 4026.1500 |
| mlp_mix | 779.4472 | 6.1008 | 128.3213 | 651.1259 |
| project | 705.6852 | 36.6048 | 14.7456 | 669.0804 |
| mlp_tp_conv | 637.8964 | 0.0000 | 56.7173 | 581.1791 |
| attn_tp_conv | 591.0096 | 0.0000 | 51.9987 | 539.0109 |
| other | 17.8345 | 0.0015 | 7.4978 | 10.3367 |

### Tokens 32,768 + 2,048

Uninstrumented 1.723416 s, 2.565% useful FPU utilization. The second replay took 1.723129 s, with 1.686317 s between stage clocks. Maximum marker 1.444 µs. Maximum rank spread 0.9092 ms.

| Part | Observed ms | FPU ms | DRAM ms | Gap ms |
|---|---:|---:|---:|---:|
| experts | 820.7481 | 20.9715 | 46.8324 | 773.9157 |
| attention | 434.3554 | 13.0067 | 2.6337 | 421.3486 |
| front_qkv | 260.4279 | 7.5565 | 8.7671 | 251.6608 |
| mlp_mix | 48.7167 | 0.3813 | 8.0201 | 40.6966 |
| project | 44.0953 | 2.2878 | 0.9216 | 41.8075 |
| mlp_tp_conv | 39.5843 | 0.0000 | 3.5450 | 36.0393 |
| attn_tp_conv | 37.2745 | 0.0000 | 3.2501 | 34.0245 |
| other | 1.1146 | 0.0015 | 0.4686 | 0.6460 |

### 32K bank breakdown in milliseconds

| Visits | front_qkv | sliding | project | attn_tp_conv | mlp_mix | experts | mlp_tp_conv | global | Total ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0–5 | 364.325 | 223.423 | 87.533 | 73.683 | 88.764 | 1668.994 | 78.444 | 305.163 | 2890.329 |
| 6–11 | 371.568 | 317.580 | 87.471 | 74.879 | 49.640 | 1787.174 | 80.851 | 318.003 | 3087.167 |
| 12–17 | 377.553 | 317.900 | 87.472 | 73.569 | 55.084 | 1801.034 | 80.881 | 317.864 | 3111.357 |
| 18–23 | 660.275 | 317.709 | 87.480 | 73.934 | 128.201 | 1814.033 | 79.511 | 317.726 | 3478.870 |
| 24–29 | 673.998 | 317.789 | 87.461 | 73.852 | 134.221 | 1807.169 | 79.235 | 317.858 | 3491.583 |
| 30–35 | 660.256 | 317.784 | 87.482 | 73.628 | 128.080 | 1814.954 | 80.513 | 317.734 | 3480.431 |
| 36–41 | 674.099 | 317.743 | 87.490 | 74.005 | 134.298 | 1827.877 | 80.578 | 317.874 | 3513.965 |
| 42–47 | 384.350 | 276.865 | 93.296 | 73.459 | 61.159 | 586.443 | 77.884 | 178.282 | 1731.737 |
