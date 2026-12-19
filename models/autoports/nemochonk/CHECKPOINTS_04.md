# Pre-acceptance measurements, 19 December

See [the current report](REPORT.md) for release measurements.

## Checkpoint at 17:00 UTC, 19 December

Validation is in progress on four Blackhole chips. These checkpoints span different commits. Each decoder block is one program. Prompt attention overlaps adjacent projections where specified. The standard and million-token profiles have different KV budgets. The first release defaults in f28fa43130d select C9 and the extended SWE profile. Final checks must use the selected defaults for each profile.

| Outcome | Evidence to date | Open work |
|---|---|---|
| Sampled decode on seeded KV | B1 4096/32768 6.0434/6.1989 ms at 75.38/75.34% (1797684828, short vocabulary stream). B16 full pool 112-step C4096/32768 at 18.9983/19.8869 ms, 70.819/70.958% (1797694985). An eight-step trial with a narrower vocabulary stream ran at 19.6295 ms at 32768, 69.71% (1797690636), with different expert traffic. B1 1048576 at 149 KiB 8.0327 ms, 70.74% (1797679812). | B1 112-step 32768 replay with two waves 6.1832 and 6.1800 ms, 75.53/75.57% (1797690233). 1797699270 at the same context with three expert helpers and marked programs, 6.1285 ms, 76.205%. Verify final schedules with full server memory and selected arithmetic. |
| Cold prompt through adapter | 1797684694 B16 capacity T128/4096/32768 0.04361/0.38743/3.41382 s, 5.61/20.55/18.94% FPU. Earlier 1797633366 T1048576 260.153 s. | 1797691921 processed a 1048064-token prefix in 189.589 s. T4096 paired 1797691506 saved 2.11 ms with exact logits. The pooled pilot saved an estimated 2.07 s alone on a 7-prefix paired trial (1797687826). Four resident groups save an estimated 5.29 s in 1797697626. Check interaction with relay depth and query grouping at full 1M. |
| Served | HTTP 1797698896, 128 outputs, 149 KiB, 16 slots. B1 T128/4096/32768 173.48/170.14/164.85 t/s and TTFT .04487/.39234/3.40834 s. COMPLETE at 128. B16 56.01/37.27/164.27 t/s/user and TTFT .23232/4.51698/34.91002 s. Host sampled 0/4346 timed steps and 0/93 first tokens. | At B16 T32768 most clients wait for admission. Aggregate decode 31.96 and wall throughput 30.52 tokens/s. Matched 11904 IDs from 1797696745. C9 validation in progress. 39d53ec7d2d adds a 16-client queue for near-1M HTTP. Only one full-length request fits in chip memory at once (10 GiB KV per chip plus guard, weights, workspace and traces). |
| FP32 comparison | 1797647231 passed 504/504 layers. Standard 1797647910, conversation 1797653163 and million 1797642099 pass at 33811, agent p95 .006983/.008177/.007298. All five restored turns exactly equal cold (2017 logits). Near 1M, 1797675877, 1797690870 and 1797691921 bitwise identical KL .002543/.008393, top1 99.17%. Second 128-row block .005375/.023455, 98.98%. Reject unprotected 1797697771, .004847/.008773 overall. | Extended 245760 profile matched all 3425 logit rows on the 33811 and shorter prompts and all 2560 rotating rows at 32K. On a 245631-token prompt plus suffix and full-pool warm reuse, 2064 exact token IDs in 1797672700. 1797683131 at 245248 + 512, mean/p95 KL .002615/.008466 and 97.30% top-1. Reject the equivalent extended scan (1797692423) at .003635 mean KL. Warm equals cold and all 2560 remapped logit vectors equal solo. A truncated tool stress case diverges even with one BF16 cast in FP32. A complete 197-token control exceeds KL limits (.00490/.02588 on 128 continuations). Complete 720-token reply p95 .010138. Wider gates improve this to .0095705 (1797693386), still fail the 128-token control. BF16 head alone passes the full reply with p95 .009531 but misses the 128-token control and clipped stress continuation. Inline checkpoints reproduce all 76202 earlier HTTP tokens (1797680888). 1797688090 restored=full on all 1408 extended-profile logits. Worst four agent rows in 1797687446 show 21 route changes split across two ingress paths, all upstream of router arithmetic. |
| Served evaluations | GPQA Diamond 176/198 (88.89%, 95% Wilson 83.75–92.55%) in 4148.95 s, 10/10 in 482.24 s (95% Wilson 72.25–100%), SWE Verified 1/2 (9.45–90.55%) in 347.80 s plus 120.01 s verification, both submitted. [Setup and model card search](eval/notes.md). | SWE100 r1 62/100 audited (95% Wilson 52.21–70.90%) in 4916.34 s plus 1971.38 s verification. 54 stock solves and 8 with setup adjustments. Neither requested score was found on the card. |

## First acceptance HTTP run

Timing uses the standard 16-slot profile. The one-user cold measurements beat all three TTFT targets of 170, 600 and 4,600 ms. Per-user speed is the reciprocal of the mean interval between tokens after the first token. For 16 simultaneous 32,768-token prompts the scheduler completed each generation before admitting the next prompt. All 2,032 decode steps had one active user. The rate during generation, 164.14 tokens/s per user, therefore coexists with 34.72 s mean TTFT and 30.67 total output tokens/s over 66.78 s. The whole sweep used device sampling for all 4,346 decode steps and all 93 first tokens.

### HTTP job 1797704528-1009fc2c07

| Users | Input | Output | Runs | TTFT ms | Floor ms | Share | Step ms | DRAM ms | Share | Tokens/s/user | Total decode/s | Output/s incl. TTFT | Host steps | Host first tokens |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 128 | 3 | 42.674 | 25.990 | 60.90% | 5.7652 | 4.5084 | 78.20% | 173.456 | 173.456 | 165.175 | 0/381 | 0/3 |
| 1 | 2048 | 128 | 3 | 223.134 | 44.088 | 19.76% | 5.8955 | 4.5473 | 77.13% | 169.621 | 169.621 | 131.695 | 0/381 | 0/3 |
| 1 | 4096 | 128 | 3 | 387.252 | 84.171 | 21.74% | 5.8966 | 4.5555 | 77.26% | 169.589 | 169.589 | 112.656 | 0/381 | 0/3 |
| 1 | 8192 | 128 | 3 | 793.440 | 164.506 | 20.73% | 5.9084 | 4.5719 | 77.38% | 169.252 | 169.258 | 82.908 | 0/381 | 0/3 |
| 1 | 32768 | 128 | 1 | 3386.806 | 651.260 | 19.23% | 6.0817 | 4.6702 | 76.79% | 164.427 | 164.427 | 30.775 | 0/127 | 0/1 |
| 16 | 128 | 128 | 3 | 231.899 | 20.169 | 8.70% | 17.5077 | 12.3560 | 70.57% | 57.118 | 913.581 | 833.692 | 0/381 | 0/48 |
| 16 | 4096 | 128 | 1 | 4495.858 | 676.199 | 15.04% | 26.7589 | 8.4957 | 31.75% | 37.371 | 198.709 | 192.713 | 0/282 | 0/16 |
| 16 | 32768 | 128 | 1 | 34722.388 | 5494.591 | 15.82% | 6.0923 | 4.6705 | 76.66% | 164.141 | 32.103 | 30.666 | 0/2032 | 0/16 |

T128 expert unions across layers were 6689, 6475, 6496.
The 128/128 point meets **COMPLETE**, with 92.22% of the BF16 decode ceiling (188.095 tokens/s) and 0.502× its TTFT ceiling (84.993 ms).
T2048 expert unions across layers were 11469, 11479, 11558.
Batched TTFT uses a relaxed FPU bound for mean completion, single-prompt work times (users + 1)/2 less mean arrival skew, with a minimum of one prompt.
Batched DRAM time weights measured step floors by active users in 1797704528-1009fc2c07.
Preemptions 0, recomputed prompt tokens 0.


## First acceptance standard accuracy

### Layer residuals at 1797703808-1009fc2c07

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


The adapter ran the same four teacher histories alone and together with 12 unrelated requests in 16 active slots. Every one of the 1,920 logit vectors, including the unscored rows, matched exactly. Independent CPU rescoring against the pinned FP32 logits reproduced all metrics to 1e−11 absolute tolerance. Complete scored windows must have mean KL ≤ 0.003, p95 ≤ 0.010 and top-1 ≥ 97% short or ≥ 96% long. The 128-position subgroups expose local variation. The mask excludes tool output.


### 1797704111-1009fc2c07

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

### 1797704217-1009fc2c07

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

Probe 1797704326 streamed 186 text or reasoning chunks with 167 reasoning tokens in 212 generated tokens. The explicit Max request returned the correct product of 23 and 37 in visible content. Plain chat, automatic tool calls and strict JSON schema passed. Sampling ran on the host for 0/212 steps of the Max request and 115/375 across all four checks.

## HTTP speed checkpoints

report_served.py computes total decode rate from the first to last
response token. The last throughput column includes TTFT. The
single-user TTFT floor adds one decode to the larger of prompt
matmul time and one weight pass. Route replay 1797647964 verifies
the prompt hashes for 128 and 2048. Longer prompts use the FPU
bound. Each 32K input spans eight prefill chunks. At 16 users, the
1:16 interleave advances the first request by 127 decode steps
while the next prompt is admitted. Total decode/s can fall below
mean per-user speed when those streams do not overlap.

### HTTP job 1797647996-6b9712ce20

| Users | Input | Output | Runs | TTFT ms | Floor ms | Share | Step ms | DRAM ms | Share | Tokens/s/user | Total decode/s | Output/s incl. TTFT | Host steps | Host first tokens |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 128 | 3 | 50.331 | 25.990 | 51.64% | 6.1327 | 4.5084 | 73.51% | 163.059 | 163.059 | 154.352 | 0/381 | 0/3 |
| 1 | 2048 | 128 | 3 | 259.110 | 44.088 | 17.02% | 6.2386 | 4.5473 | 72.89% | 160.291 | 160.291 | 121.731 | 0/381 | 0/3 |
| 1 | 4096 | 128 | 3 | 422.300 | 84.171 | 19.93% | 6.2467 | 4.5555 | 72.93% | 160.084 | 160.084 | 105.288 | 0/381 | 0/3 |
| 1 | 8192 | 128 | 3 | 860.444 | 164.506 | 19.12% | 6.2743 | 4.5719 | 72.87% | 159.381 | 159.381 | 77.231 | 0/381 | 0/3 |
| 1 | 32768 | 128 | 1 | 3662.199 | 651.260 | 17.78% | 6.4169 | 4.6702 | 72.78% | 155.837 | 155.837 | 28.589 | 0/127 | 0/1 |
| 16 | 128 | 128 | 3 | 266.998 | 20.447 | 7.66% | 19.3507 | 12.3560 | 63.85% | 51.678 | 826.571 | 751.446 | 0/381 | 0/48 |
| 16 | 4096 | 128 | 1 | 5171.056 | 676.193 | 13.08% | 32.6457 | 7.9058 | 24.22% | 30.632 | 178.042 | 172.897 | 0/367 | 0/16 |
| 16 | 32768 | 128 | 1 | 37468.136 | 5494.838 | 14.67% | 30.0259 | 4.6705 | 15.55% | 33.305 | 29.714 | 28.410 | 0/2032 | 0/16 |

T128 expert unions across layers were 6689, 6475, 6496.
The 128/128 point meets **COMPLETE**, with 86.69% of the BF16 decode ceiling (188.095 tokens/s) and 0.592× its TTFT ceiling (84.993 ms).
T2048 expert unions across layers were 11469, 11479, 11558.
Batched TTFT uses a relaxed FPU bound for mean completion, single-prompt work times (users + 1)/2 less mean arrival skew, with a minimum of one prompt. Batched DRAM time weights measured step floors by active users in 1797647996-6b9712ce20.
Preemptions 0, recomputed prompt tokens 0.

### Standard profile audit

Worker settings verified against the release launcher and plugin `6b5d58cb06a4207866c5af700f62704afd10b6eb`.

| Job | tt-metal revision | Profile | Measurement | Worker parameters |
|---|---|---|---|---:|
| 1797647231-47a3c855e2 | 47a3c855e24c6d15765fb7d5ad2bea8dc47e74d8 | standard | layers | 62 |
| 1797647910-6b9712ce20 | 6b9712ce20767044b29faebf0ec10e021322c45a | standard | accuracy | 62 |
| 1797647431-47a3c855e2 | 47a3c855e24c6d15765fb7d5ad2bea8dc47e74d8 | standard | decode-one | 59 |
| 1797647486-d1b8a33272 | d1b8a332727583e15a11cf253c8f784aa52607ee | standard | decode | 62 |
| 1797647964-6b9712ce20 | 6b9712ce20767044b29faebf0ec10e021322c45a | standard | routes | 62 |
| 1797647996-6b9712ce20 | 6b9712ce20767044b29faebf0ec10e021322c45a | standard | http | 62 |

## Served evaluation checkpoints

| Run | Raw | Audited | 95% Wilson | Wall (s) | Verifier (s) | Output | TTFT (s) | Tokens/s/user | Total tokens/s | Host steps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| gpqa10 1797644400-183e0deff3 | 10/10 | 10/10 | 72.25%–100.00% | 482.24 | included | 137647 | 1.011 | 71.69 | 285.43 | 0/47792 (0.00%) |
| swe-short 1797644933-bb5a63c5ef | 1/2 | 1/2 | 9.45%–90.55% | 347.80 | 120.01 | 51761 | 0.591 | 118.24 | 148.83 | 0/40854 (0.00%) |
| gpqa198 1797648519-111915076a | 176/198 | 176/198 | 83.75%–92.55% | 4148.95 | included | 3056115 | 0.293 | 49.76 | 736.60 | 0/221171 (0.00%) |
| swe100 1797655417-6ff4361793 | 62/100 | 62/100 | 52.21%–70.90% | 4916.34 | 1971.38 | 2037820 | 0.657 | 41.87 | 414.50 | 0/214901 (0.00%) |

Wall includes prompt processing and agent tool calls. SWE verification runs separately. Per-user decode rates exclude the first token. GPQA uses client stream timestamps and SWE uses server request timings.

| Run | Difficulty | Raw | Raw 95% Wilson | Audited | Audited 95% Wilson | Card |
|---|---|---:|---:|---:|---:|---:|
| gpqa10 1797644400-183e0deff3 | Easy undergraduate level | 3/3 | 43.85%–100.00% | 3/3 | 43.85%–100.00% | — |
| gpqa10 1797644400-183e0deff3 | Hard undergraduate level | 3/3 | 43.85%–100.00% | 3/3 | 43.85%–100.00% | — |
| gpqa10 1797644400-183e0deff3 | Hard graduate level | 4/4 | 51.01%–100.00% | 4/4 | 51.01%–100.00% | — |
| swe-short 1797644933-bb5a63c5ef | <15 min fix | 1/1 | 20.65%–100.00% | 1/1 | 20.65%–100.00% | — |
| swe-short 1797644933-bb5a63c5ef | 1-4 hours | 0/1 | 0.00%–79.35% | 0/1 | 0.00%–79.35% | — |
| gpqa198 1797648519-111915076a | Easy undergraduate level | 48/52 | 81.83%–96.97% | 48/52 | 81.83%–96.97% | — |
| gpqa198 1797648519-111915076a | Hard undergraduate level | 59/62 | 86.71%–98.34% | 59/62 | 86.71%–98.34% | — |
| gpqa198 1797648519-111915076a | Hard graduate level | 67/82 | 71.99%–88.59% | 67/82 | 71.99%–88.59% | — |
| gpqa198 1797648519-111915076a | Unrated | 1/1 | 20.65%–100.00% | 1/1 | 20.65%–100.00% | — |
| gpqa198 1797648519-111915076a | Post-graduate level | 1/1 | 20.65%–100.00% | 1/1 | 20.65%–100.00% | — |
| swe100 1797655417-6ff4361793 | <15 min fix | 23/39 | 43.42%–72.92% | 23/39 | 43.42%–72.92% | — |
| swe100 1797655417-6ff4361793 | 15 min - 1 hour | 37/52 | 57.73%–81.67% | 37/52 | 57.73%–81.67% | — |
| swe100 1797655417-6ff4361793 | 1-4 hours | 2/8 | 7.15%–59.07% | 2/8 | 7.15%–59.07% | — |
| swe100 1797655417-6ff4361793 | >4 hours | 0/1 | 0.00%–79.35% | 0/1 | 0.00%–79.35% | — |

| GPQA run | Domain | Score | 95% Wilson | Cap | Hit cap | Output | At cap | Misses by cause |
|---|---|---:|---:|---:|---:|---:|---:|---|
| gpqa10 1797644400-183e0deff3 | All | 10/10 | 72.25%–100.00% | 65536 | 0 | 137647 | 0 | 0 / 0 / 0 / 0 |
| gpqa10 1797644400-183e0deff3 | Biology | 1/1 | 20.65%–100.00% | 65536 | 0 | 1726 | 0 | 0 / 0 / 0 / 0 |
| gpqa10 1797644400-183e0deff3 | Chemistry | 5/5 | 56.55%–100.00% | 65536 | 0 | 111810 | 0 | 0 / 0 / 0 / 0 |
| gpqa10 1797644400-183e0deff3 | Physics | 4/4 | 51.01%–100.00% | 65536 | 0 | 24111 | 0 | 0 / 0 / 0 / 0 |
| gpqa198 1797648519-111915076a | All | 176/198 | 83.75%–92.55% | 65536 | 11 | 3056115 | 720896 | 11 / 0 / 11 / 0 |
| gpqa198 1797648519-111915076a | Biology | 16/19 | 62.43%–94.48% | 65536 | 1 | 260350 | 65536 | 1 / 0 / 2 / 0 |
| gpqa198 1797648519-111915076a | Chemistry | 79/93 | 76.30%–90.82% | 65536 | 10 | 2157700 | 655360 | 10 / 0 / 4 / 0 |
| gpqa198 1797648519-111915076a | Physics | 81/86 | 87.10%–97.49% | 65536 | 0 | 638065 | 0 | 0 / 0 / 5 / 0 |

At cap counts all tokens from length-limited responses. Misses list capped replies, other unparsed answers, wrong letters and request errors in that order. Request errors take precedence. All responses remain in the denominator.

No matching card scores were found for these tasks. See [evaluation setup](eval/notes.md).

| Run | Workers | Prompt | Cached | Recomputed beyond misses | Preemptions | Outside HTTP (s) | Reply flags |
|---|---:|---:|---:|---:|---:|---:|---|
| gpqa10 1797644400-183e0deff3 | 16 | 1916 | 0 | 0 | 0 | 0.01 | None |
| swe-short 1797644933-bb5a63c5ef | 16 | 1689570 | 1567904 | 0 | 0 | 8.53 | possible_retrieval × 15 |
| gpqa198 1797648519-111915076a | 16 | 47796 | 0 | 0 | 0 | 0.01 | output_cap × 11, repeated_passage × 5 |
| swe100 1797655417-6ff4361793 | 12 | 84023232 | 78725440 | 0 | 0 | 13.92 | absent_from_client_log × 5, absent_from_trajectory × 5, api_error × 5, context_limited × 5, incomplete_reply × 5, invalid_characters × 4, invalid_tool_arguments × 2, output_cap × 5, possible_retrieval × 54, repeated_passage × 1 |

| Run | Calls | Cached tokens/call | Prefill calls (s) | Share of wall | Share of dispatch time | Steady steps matched | Served ms | Device ms | Est. gap ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| gpqa10 1797644400-183e0deff3 | 10 | 0.0 | 0.97 | 0.20% | 0.20% | 47759/47759 | 10.0676 | 10.5458 | -0.4782 |
| swe-short 1797644933-bb5a63c5ef | 44 | 35634.2 | 23.52 | 6.76% | 6.88% | 40661/40661 | 7.6889 | 7.4641 | 0.2248 |
| gpqa198 1797648519-111915076a | 198 | 0.0 | 19.31 | 0.47% | 0.54% | 220372/220372 | 18.6483 | 19.4828 | -0.8345 |
| swe100 1797655417-6ff4361793 | 2121 | 37117.1 | 994.54 | 20.23% | 21.21% | 203480/203480 | 17.5108 | 18.7222 | -1.2114 |

Prefill calls measure adapter wall time. Dispatch share estimates device occupancy from step starts, including any waits before the next dispatch. The estimated host gap subtracts the nearest measured seeded decode at the same physical batch and sampling path from steady server intervals. The signed difference includes context, routing, padding and overlap effects. Missing matches are excluded.

**SWE-bench Verified, r1.** 1797655417-6ff4361793 used 12 concurrent
agents on the 16-user conversation server, 131072 context and the
[original compatibility inventory](eval/SWE100.md). Agent and verifier
wall total 6887.72 s. The harness saw 214901 decode steps, all sampled
on device. The earlier 215086 count includes 185 before the evaluation
offset. 2116 successful requests and five HTTP length errors account for
all 2121 captures, including 12 outside the trajectory logs. All 4543
tool calls matched commands, all 94 submitted patches matched the
verifier inputs and the 62 solve audits cover 2638 calls. No solved
task used a fetched fix. The raw and audited counts agree throughout.
54/86 stock, 8/13 setup-adjusted, 0/1 explicit runtime override.
Counting all 14 exceptions as losses gives a conservative 54/100.
The strict all-stock score is unknown.

All six empty patches count as losses. Five requests exceeded context,
and one repeated formatting failures. Of the 32 graded losses, 18 were
coherent incorrect changes, one more (Django 10097) remains a loss with
no established infrastructure cause, and 10 reproduced setup failures on
unpatched repositories. Three more have dependency or network symptoms
(Astropy 8707, Requests 1921, Matplotlib 22871). These diagnoses grant
no credit. The new r2 manifest for the next run retains the same task
selection and all checks. See the [clean controls and exact differences](eval/SWE100.md#december-19-compatibility-inventory-r2).
The r1 results above have no r2 substitutions.

**GPQA Diamond.** The standard 65,536-token run at
111915076acfc7f04f00223bddaf6e452acaddc7 scored 88.89%.
The release audit matched all 63 worker parameters and
plugin 6b5d58cb06a4207866c5af700f62704afd10b6eb.
Every one of 198 prompts matched a captured reply. There
were 187 normal stops and 11 length stops, all in reasoning
with no final answer, and no parse or transport errors.
Capped generations consumed 23.59% of output tokens.
The two latest caps rectlyG9pCAAuWhoB and recuyeuT5rQ6qDt8F
did not repeat any 24-word span three times. All five
repeated-passage flags ended correctly. Four are discussed
in the notes below. The fifth, rec1oj2DveQWl9Rpw, repeats
a mathematical expression and finishes with 489 distinct
24-word sequences in its final 512 words. No intervention,
filtered response or partial retry.

Of 4148.95 s, 4109.56 s were steady decode, 16.98 s decode
transitions and 22.36 s from prompt dispatch to next dispatch.
Useful tokens filled 97.44% of physical decode slots. The
physical B1/2/4/8/16 traces ran 12008/2258/8405/11243/187257
decode steps and steady steps averaged 6.499/10.723/12.140/
14.746/20.054 ms. Every steady dispatch interval in these
four runs now has a matched physical bucket. The seeded
contexts and expert choices differ from the live traffic.
A negative difference means the served run was faster than
the matched seeded workload. It cannot determine actual
CPU idle time.

| Physical batch | Job | 4096 ms | 32768 ms | 65536 ms |
|---|---|---:|---:|---:|
| 1 | 1797647431 | 6.2186 | 6.3668 | — |
| 2 | 1797653968 | 9.8962 | 10.5526 | 11.2317 |
| 4 | 1797654100 | 11.9924 | 12.3731 | 12.6063 |
| 8 | 1797654230 | 15.9838 | 16.6182 | 17.1501 |
| 16 | 1797647486 | 20.1622 | 20.9528 | — |

Each column reports sampled step time for the indicated
seeded context. The three auxiliary traces each passed
62 launch parameter checks. The B1 measurement uses one
slot, all other runs have 16 available.

**Short runs.** GPQA used the standard profile and both SWE tasks ran concurrently
on the 16-slot conversation server. Both patches submitted.
The verifier completed both, with no empty patches or errors.
I matched all 44 turns to captures and reviewed all 100 commands.
Of 57 requests commands, 15 turns raised URL alerts for example.com
preparation, intercepted Session.send (5, 19) or 127.0.0.1 tests.
The agent read local 89c8cbb and ef8563a history, and changed
requests/models.py. No repository fetch, package installation or
downloaded solution. Agent-side tests hit 21 strict keyword errors.
The verifier passed one new and all five existing tests. Xarray
used 43 local commands and submitted the same patch as 1797597639.
Both test_integrate variants failed because DataArray.integrate
no longer accepted dim. All 2398 pass-to-pass tests passed.
No loops, caps, missing captures or corruptions flagged.

### Earlier short run

| Run | Raw | Audited | 95% Wilson | Wall (s) | Verifier (s) | Output | TTFT (s) | Tokens/s/user | Total tokens/s | Host steps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| gpqa10 1797592235-c4e62ee1dc | 10/10 | 10/10 | 72.25%–100.00% | 457.05 | included | 118873 | 3.021 | 60.12 | 260.09 | 0/37274 (0.00%) |
| swe-short 1797597639-429cfca01f | 1/2 | 1/2 | 9.45%–90.55% | 341.80 | 191.38 | 39169 | 0.830 | 106.84 | 114.60 | 0/33586 (0.00%) |

Wall includes prompt processing and agent tool calls. SWE verification runs separately. Per-user decode rates exclude the first token. GPQA uses client stream timestamps and SWE uses server request timings.

| Run | Difficulty | Raw | Raw 95% Wilson | Audited | Audited 95% Wilson | Card |
|---|---|---:|---:|---:|---:|---:|
| gpqa10 1797592235-c4e62ee1dc | Easy undergraduate level | 3/3 | 43.85%–100.00% | 3/3 | 43.85%–100.00% | — |
| gpqa10 1797592235-c4e62ee1dc | Hard graduate level | 4/4 | 51.01%–100.00% | 4/4 | 51.01%–100.00% | — |
| gpqa10 1797592235-c4e62ee1dc | Hard undergraduate level | 3/3 | 43.85%–100.00% | 3/3 | 43.85%–100.00% | — |
| swe-short 1797597639-429cfca01f | <15 min fix | 1/1 | 20.65%–100.00% | 1/1 | 20.65%–100.00% | — |
| swe-short 1797597639-429cfca01f | 1-4 hours | 0/1 | 0.00%–79.35% | 0/1 | 0.00%–79.35% | — |

No matching card scores were found for these tasks. See [evaluation setup](eval/notes.md).

| Run | Workers | Prompt | Cached | Recomputed beyond misses | Preemptions | Outside HTTP (s) | Reply flags |
|---|---:|---:|---:|---:|---:|---:|---|
| gpqa10 1797592235-c4e62ee1dc | 16 | 1916 | 0 | 0 | 0 | 0.02 | None |
| swe-short 1797597639-429cfca01f | 8 | 1126765 | 1024672 | 0 | 0 | 26.78 | possible_retrieval × 12 |

SWE short used both tasks concurrently at 429cfca01f, 8 available slots, 131072 context, 524288 requested BF16 KV, 16 prefix snapshots and 2048 prompt chunks. 37 full responses matched by ID, 102093 computed prompt tokens, 90.94% cached. All 12 retrieval alerts stemmed from requests tests. Of 54 commands in 22 model turns, the relevant URLs were example.com request preparation or loopback tests. The model inspected local git history, with no external fix fetched. The patch to requests/models.py passed. Both test_integrate variants failed on xarray with an unexpected dim keyword. That patch replaced dim with coord and omitted support for dim. All 2398 pass-to-pass cases passed. The agent inspected local history, including the original 2019 declarations, with no fetch. No cap, loop or garbling flags on either task. Earlier single-task attempts passed both, in 284.42 s at 59d6729848 and 355.45 s at f7decc1889, the latter retaining the dim alias. Do not combine those runs with this one.

See [evaluation setup](eval/notes.md) and [server metrics and audits](serving/validation.md). At the checkpoint's output length and aggregate rate, 198 tasks extrapolate to 2.51 h before longer completions and the final underfilled wave. Reserve 6 h. SWE currently has 86 stock and 14 compatibility images. The manifest digest is 5740c0708b6cd60c9ba2b7c7c1e54be2522b0ecc75beddc0e6bfb79085114e14. List compatibility and strict results separately.

## Teacher-forced accuracy

### Layer residuals at 1797647231-47a3c855e2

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

The standard release uses BF16 shared W1 and KV at 16 slots and
a 73728 context limit. Compare complete windows against the FP32
logits. The second short window starts after prefilling 128 tokens.
Limits are mean KL ≤ 0.003, p95 ≤ 0.01 and top-1 agreement ≥ 97%
on short windows and ≥ 96% on long windows. The 128-position
subsets expose local variation. For example the second cold block
has p95 0.01668 and 99.05% agreement. Only tool output is excluded.
[Earlier precision trials](CHECKPOINTS_02.md) include the
superseded BFP8_B shared projection setup.

### 1797647910-6b9712ce20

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

The following checkpoints use the conversation pool and the million-token
pool, respectively. Recheck both after selecting the final schedules.

### 1797653163-0e1267c0a7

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

### 1797642099-bd2a4b969d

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

## First acceptance pinned API run

All 22 checks passed on the unchanged suite. The confirmation run took 0.1295 device h vs 0.1333 h estimated, including cold server startup and shutdown. The 138 requests returned 141 choices. Every choice had visible text. Independent probes after the suite verified that all three penalties change the selected token. Host sampling includes requests with penalties and logprobs. The full release audit verified the CLI, the plugin, the worker environment and the pinned spec.

Job 1797703341-1009fc2c07, suite 560d03fc50f80b6ddbe7870872edc37c89c18bbf. 22/22 passed in 272.33 s. Host sampling 9756/12055 decode steps.

| Upstream test | Verdict | Class | Response ID | Evidence |
|---|---|---|---|---|
| `test_n[2]` | passed | Passed | `8248eab0d64b6006` | 1 response |
| `test_n[3]` | passed | Passed | `b86043d7f770ecee` | 1 response |
| `test_max_tokens[5]` | passed | Passed | `921473b89cb9481b` | 1 response |
| `test_max_tokens[10]` | passed | Passed | `af479c113bf3fd77` | 1 response |
| `test_stop[stop_seq0]` | passed | Passed | `84d0fc10cc2ade1f` | 1 response |
| `test_stop[stop_seq1]` | passed | Passed | `81c0729c3bab61a9` | 1 response |
| `test_seed_reproducibility` | passed | Passed | `86aeb3c188cac516` | 2 responses |
| `test_coherence_verbatim_echo` | passed | Passed | `b05c1b4f60be0972` | 1 response |
| `test_non_uniform_seeding` | passed | Passed | `b4af4cdbe0b3bce7` | 32 responses |
| `test_logprobs` | passed | Passed | `803d2a258c3092e2` | 1 response |
| `test_determinism_parameters[temperature-0.0]` | passed | Passed | `a23163255fe8f265` | 2 responses |
| `test_determinism_parameters[top_k-1]` | passed | Passed | `ae9d4c4b65ccb321` | 2 responses |
| `test_determinism_parameters[top_p-0.01]` | passed | Passed | `9faf56042571951d` | 2 responses |
| `test_penalties[presence_penalty-1.2-repeat_trap-messages0]` | passed | Passed | `b9253c7d55793a3d` | 10 responses |
| `test_penalties[presence_penalty-1.2-natural_repetition-messages1]` | passed | Passed | `9f72566a00473baa` | 10 responses |
| `test_penalties[presence_penalty-1.2-semantic_repetition-messages2]` | passed | Passed | `bb7023d8e65716b3` | 10 responses |
| `test_penalties[frequency_penalty-1.2-repeat_trap-messages0]` | passed | Passed | `bd8e38d8482d8df7` | 10 responses |
| `test_penalties[frequency_penalty-1.2-natural_repetition-messages1]` | passed | Passed | `83b882b42ca8551e` | 10 responses |
| `test_penalties[frequency_penalty-1.2-semantic_repetition-messages2]` | passed | Passed | `aad8814ee479655d` | 10 responses |
| `test_penalties[repetition_penalty-1.5-repeat_trap-messages0]` | passed | Passed | `bc2aa1fe5f8d6cfe` | 10 responses |
| `test_penalties[repetition_penalty-1.5-natural_repetition-messages1]` | passed | Passed | `a677ce9e57fb839f` | 10 responses |
| `test_penalties[repetition_penalty-1.5-semantic_repetition-messages2]` | passed | Passed | `919376b7c8265cd9` | 10 responses |

Response IDs omit the chatcmpl- prefix. Penalty seeds list the baseline followed by the penalized requests that exhausted the 1024-token cap without visible text. Independent two-token controls from 1797703341-1009fc2c07 used a repeated first token 29180 and an alternative 3794.
- presence_penalty 1.2 changed the second token from 29180 to 3794.
- frequency_penalty 1.2 changed the second token from 29180 to 3794.
- repetition_penalty 1.5 changed the second token from 29180 to 3794.

Diagnostic requests follow the unmodified suite and do not affect its verdicts. Low is the minimum supported reasoning effort.

## Stage timing checkpoint

The standard profile uses 16 physical lanes at contexts 4096 and
32768. The one-row benchmark binds the same single-user programs
with one active lane. Both use BF16 shared W1 and KV, split 896-byte
routed tiles, protected GDP values, full normalization scales and
three leading fraction bits for the gate input. The standard profile uses a 149 KiB
configuration ring. Expert floors count distinct routed weights.
Measured batched traffic can include repeated reads after eviction.
For prior checkpoints including compact 1M decode and the preceding
standard schedule see [early timings](CHECKPOINTS_01.md) and
[the 117 KiB sweep](CHECKPOINTS_02.md). See also [the first 149 KiB run](CHECKPOINTS_03.md).

## 1797647431-47a3c855e2

Per chip, GDP reads 131,072,000 B of the next expert weights. Expert programs read 125,153,280 useful B of the next GDP input (138,313,728 B including padding). The stage floors charge useful bytes to the program that reads them. The total is unchanged.
Uninterrupted timing excludes layer markers. The marker effect compares the medians of the profiled and unmarked replays with identical routes.
DRAM floors count actual expert unions. Layer durations are start-to-start on a separate replay, followed by isolated embedding and head probes. The signed difference includes measurement variation and sampling on feedback steps if no isolated sampler timing was recorded.

### forward B1 C32768, 10.00 experts per layer, marker effect +0.0039 ms

| Stage | Floor (ms) | Measured (ms) | Gap (ms) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000012 | 0.006825 | +0.006813 | 0.18% |
| GDP | 1.367525 | 1.952974 | +0.585449 | 70.02% |
| DSA | 0.471704 | 0.915852 | +0.444148 | 51.50% |
| Dense | 0.294960 | 0.363564 | +0.068604 | 81.13% |
| MoE | 2.118204 | 2.584234 | +0.466030 | 81.97% |
| Head | 0.417804 | 0.519715 | +0.101911 | 80.39% |
| Unassigned difference | 0.000000 | 0.003136 | +0.003136 | — |
| Uninterrupted | 4.670209 | 6.346300 | +1.676091 | 73.59% |

### feedback B1 C32768, 10.00 experts per layer, marker effect +0.0013 ms

| Stage | Floor (ms) | Measured (ms) | Gap (ms) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000012 | 0.006825 | +0.006813 | 0.18% |
| GDP | 1.367525 | 1.952174 | +0.584649 | 70.05% |
| DSA | 0.471704 | 0.920441 | +0.448737 | 51.25% |
| Dense | 0.294960 | 0.363699 | +0.068739 | 81.10% |
| MoE | 2.118204 | 2.584255 | +0.466051 | 81.97% |
| Head | 0.417804 | 0.519715 | +0.101911 | 80.39% |
| Isolated sampling | 0.000000 | 0.040000 | +0.040000 | — |
| Unassigned difference | 0.000000 | -0.020309 | -0.020309 | — |
| Uninterrupted | 4.670209 | 6.366800 | +1.696591 | 73.35% |

### forward B1 C4096, 10.00 experts per layer, marker effect +0.0020 ms

| Stage | Floor (ms) | Measured (ms) | Gap (ms) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000012 | 0.006825 | +0.006813 | 0.18% |
| GDP | 1.367525 | 1.953472 | +0.585947 | 70.00% |
| DSA | 0.357016 | 0.769772 | +0.412756 | 46.38% |
| Dense | 0.294960 | 0.363425 | +0.068465 | 81.16% |
| MoE | 2.118204 | 2.585619 | +0.467415 | 81.92% |
| Head | 0.417804 | 0.519715 | +0.101911 | 80.39% |
| Unassigned difference | 0.000000 | 0.002971 | +0.002971 | — |
| Uninterrupted | 4.555521 | 6.201800 | +1.646279 | 73.45% |

### feedback B1 C4096, 10.00 experts per layer, marker effect -0.0007 ms

| Stage | Floor (ms) | Measured (ms) | Gap (ms) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000012 | 0.006825 | +0.006813 | 0.18% |
| GDP | 1.367525 | 1.952863 | +0.585338 | 70.03% |
| DSA | 0.357016 | 0.769429 | +0.412413 | 46.40% |
| Dense | 0.294960 | 0.363476 | +0.068516 | 81.15% |
| MoE | 2.118204 | 2.585160 | +0.466956 | 81.94% |
| Head | 0.417804 | 0.519715 | +0.101911 | 80.39% |
| Isolated sampling | 0.000000 | 0.040000 | +0.040000 | — |
| Unassigned difference | 0.000000 | -0.018869 | -0.018869 | — |
| Uninterrupted | 4.555521 | 6.218600 | +1.663079 | 73.26% |

## 1797647486-d1b8a33272

Uninterrupted timing excludes layer markers. The marker effect compares the medians of the profiled and unmarked replays with identical routes.
DRAM floors count actual expert unions. Layer durations are start-to-start on a separate replay, followed by isolated embedding and head probes. The signed difference includes measurement variation and sampling on feedback steps if no isolated sampler timing was recorded.

### forward B16 C32768, 58.07 experts per layer, marker effect +0.0176 ms

| Stage | Floor (ms) | Measured (ms) | Gap (ms) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000192 | 0.014314 | +0.014122 | 1.34% |
| GDP | 1.564045 | 3.275273 | +1.711228 | 47.75% |
| DSA | 0.963176 | 2.244381 | +1.281205 | 42.91% |
| Dense | 0.294960 | 0.472018 | +0.177058 | 62.49% |
| MoE | 5.747356 | 10.422600 | +4.675244 | 55.14% |
| Head | 0.417804 | 0.602514 | +0.184710 | 69.34% |
| Unassigned difference | 0.000000 | 0.032000 | +0.032000 | — |
| Uninterrupted | 8.987533 | 17.063100 | +8.075567 | 52.67% |

### feedback B16 C32768, 124.67 experts per layer, marker effect +0.0089 ms

| Stage | Floor (ms) | Measured (ms) | Gap (ms) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000192 | 0.014314 | +0.014122 | 1.34% |
| GDP | 1.564045 | 3.271104 | +1.707059 | 47.81% |
| DSA | 0.963176 | 2.254702 | +1.291526 | 42.72% |
| Dense | 0.294960 | 0.471987 | +0.177027 | 62.49% |
| MoE | 10.760644 | 14.014876 | +3.254232 | 76.78% |
| Head | 0.417804 | 0.602514 | +0.184710 | 69.34% |
| Isolated sampling | 0.000000 | 0.186928 | +0.186928 | — |
| Unassigned difference | 0.000000 | 0.136374 | +0.136374 | — |
| Uninterrupted | 14.000821 | 20.952800 | +6.951979 | 66.82% |

### forward B16 C4096, 56.86 experts per layer, marker effect +0.0080 ms

| Stage | Floor (ms) | Measured (ms) | Gap (ms) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000192 | 0.014314 | +0.014122 | 1.34% |
| GDP | 1.564045 | 3.274406 | +1.710361 | 47.77% |
| DSA | 0.504424 | 1.549867 | +1.045443 | 32.55% |
| Dense | 0.294960 | 0.471878 | +0.176918 | 62.51% |
| MoE | 5.656780 | 10.388819 | +4.732039 | 54.45% |
| Head | 0.417804 | 0.602514 | +0.184710 | 69.34% |
| Unassigned difference | 0.000000 | 0.013402 | +0.013402 | — |
| Uninterrupted | 8.438205 | 16.315200 | +7.876995 | 51.72% |

### feedback B16 C4096, 123.53 experts per layer, marker effect +0.0014 ms

| Stage | Floor (ms) | Measured (ms) | Gap (ms) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000192 | 0.014314 | +0.014122 | 1.34% |
| GDP | 1.564045 | 3.271388 | +1.707343 | 47.81% |
| DSA | 0.504424 | 1.549941 | +1.045517 | 32.54% |
| Dense | 0.294960 | 0.472010 | +0.177050 | 62.49% |
| MoE | 10.674484 | 13.900369 | +3.225885 | 76.79% |
| Head | 0.417804 | 0.602514 | +0.184710 | 69.34% |
| Isolated sampling | 0.000000 | 0.186928 | +0.186928 | — |
| Unassigned difference | 0.000000 | 0.164736 | +0.164736 | — |
| Uninterrupted | 13.455909 | 20.162200 | +6.706291 | 66.74% |

### Million-token decoder at 149 KiB

The forward replay holds the logical position fixed. Sampling
starts with exactly 1048576 seeded tokens and advances 112 steps.
The benchmark allocates a guard of 128 positions to do this.
The server limits prompt plus completion to 1048576, so the
full-length prompt is an offline measurement. Its HTTP companion
reserves 128 positions for replies. The [previous run](CHECKPOINTS_02.md)
used 117 KiB. Job 1797646932 passed the audit of all 60 settings.

## 1797646932-fe22798253

Per chip, GDP reads 131,072,000 B of the next expert weights. Expert programs read 102,804,480 useful B of the next GDP input (113,614,848 B including padding). The stage floors charge useful bytes to the program that reads them. The total is unchanged.
Uninterrupted timing excludes layer markers. The marker effect compares the medians of the profiled and unmarked replays with identical routes.
DRAM floors count actual expert unions. Layer durations are start-to-start on a separate replay, followed by isolated embedding and head probes. The signed difference includes measurement variation and sampling on feedback steps if no isolated sampler timing was recorded.

### forward B1 C1048576, 10.00 experts per layer, marker effect +0.0018 ms

| Stage | Floor (ms) | Measured (ms) | Gap (ms) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000012 | 0.006865 | +0.006853 | 0.17% |
| GDP | 1.505787 | 2.132655 | +0.626868 | 70.61% |
| DSA | 1.389208 | 2.647370 | +1.258162 | 52.48% |
| Dense | 0.294960 | 0.363784 | +0.068824 | 81.08% |
| MoE | 2.074554 | 2.551401 | +0.476847 | 81.31% |
| Head | 0.417804 | 0.519715 | +0.101911 | 80.39% |
| Unassigned difference | 0.000000 | 0.010009 | +0.010009 | — |
| Uninterrupted | 5.682325 | 8.231800 | +2.549475 | 69.03% |

### feedback B1 C1048576, 10.00 experts per layer, marker effect -0.0068 ms

| Stage | Floor (ms) | Measured (ms) | Gap (ms) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000012 | 0.006865 | +0.006853 | 0.17% |
| GDP | 1.505787 | 2.131773 | +0.625986 | 70.64% |
| DSA | 1.389208 | 2.657368 | +1.268160 | 52.28% |
| Dense | 0.294960 | 0.363460 | +0.068500 | 81.15% |
| MoE | 2.074554 | 2.552737 | +0.478183 | 81.27% |
| Head | 0.417804 | 0.519715 | +0.101911 | 80.39% |
| Isolated sampling | 0.000000 | 0.039996 | +0.039996 | — |
| Unassigned difference | 0.000000 | 0.001085 | +0.001085 | — |
| Uninterrupted | 5.682325 | 8.273000 | +2.590675 | 68.69% |

## 1797646190-150c04e8f2

FPU floors use useful matmul work. Synchronized stage timings include host waits absent from uninterrupted prompt measurements.

### Cold prompt 128

| Stage | Floor (s) | Measured (s) | Gap (s) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000000 | 0.000138 | +0.000138 | — |
| GDP | 0.000849 | 0.013453 | +0.012604 | 6.31% |
| DSA | 0.000134 | 0.003202 | +0.003068 | 4.20% |
| Dense | 0.000127 | 0.001733 | +0.001606 | 7.33% |
| MoE | 0.001335 | 0.035743 | +0.034409 | 3.73% |
| Head | 0.000003 | 0.000541 | +0.000538 | 0.49% |
| Unassigned difference | 0.000000 | -0.007960 | -0.007960 | — |
| Uninterrupted | 0.002447 | 0.046849 | +0.044402 | 5.22% |

Prompt throughput 2,732.18 tokens/s.

### Cold prompt 4096

| Stage | Floor (s) | Measured (s) | Gap (s) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000000 | 0.001953 | +0.001953 | — |
| GDP | 0.027157 | 0.117679 | +0.090522 | 23.08% |
| DSA | 0.005683 | 0.076192 | +0.070510 | 7.46% |
| Dense | 0.004067 | 0.015935 | +0.011868 | 25.52% |
| MoE | 0.042706 | 0.212156 | +0.169451 | 20.13% |
| Head | 0.000003 | 0.000543 | +0.000540 | 0.49% |
| Unassigned difference | 0.000000 | -0.004852 | -0.004852 | — |
| Uninterrupted | 0.079615 | 0.419607 | +0.339991 | 18.97% |

Prompt throughput 9,761.52 tokens/s.

### Cold prompt 32768

| Stage | Floor (s) | Measured (s) | Gap (s) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000000 | 0.016223 | +0.016223 | — |
| GDP | 0.217256 | 0.948605 | +0.731349 | 22.90% |
| DSA | 0.055148 | 0.922214 | +0.867066 | 5.98% |
| Dense | 0.032538 | 0.130057 | +0.097519 | 25.02% |
| MoE | 0.341645 | 1.710117 | +1.368472 | 19.98% |
| Head | 0.000003 | 0.000551 | +0.000549 | 0.48% |
| Unassigned difference | 0.000000 | -0.062364 | -0.062364 | — |
| Uninterrupted | 0.646590 | 3.665403 | +3.018814 | 17.64% |

Prompt throughput 8,939.81 tokens/s.

### Extension from a cached prefix

The two DRAM times assume maximum and minimum overlap among previously cached KV rows used by the new queries. Both include one read of the prefix index keys and the recorded expert unions. The utilization column uses the larger of the FPU and lower DRAM floors. Times are milliseconds. At maximum context the last legal full window is used.

| Prefix | New | Expert reads | FPU | DRAM min | DRAM disjoint | Measured | Utilization |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4096 | 128 | 6632 | 2.509 | 21.757 | 21.790 | 52.385 | 41.53% |
| 4096 | 512 | 9486 | 10.030 | 29.434 | 29.466 | 110.082 | 26.74% |
| 4096 | 2048 | 11988 | 40.134 | 36.177 | 36.210 | 277.601 | 14.46% |
| 4096 | 4096 | 12579 | 80.321 | 37.791 | 37.823 | 441.295 | 18.20% |
| 28672 | 128 | 6305 | 2.552 | 20.977 | 21.403 | 57.322 | 36.59% |
| 28672 | 512 | 9884 | 10.200 | 30.602 | 31.028 | 120.771 | 25.34% |
| 28672 | 2048 | 11850 | 40.812 | 35.905 | 36.331 | 301.285 | 13.55% |
| 28672 | 4096 | 12455 | 81.677 | 37.556 | 37.982 | 483.705 | 16.89% |

### Previous million-token prompt

At 1,048,576 tokens the two requested batches coincide at B1.
The BF16 pool needs 8 layers × (1024 bytes of K/V plus 256 bytes
of index keys) × 1,048,576 tokens, 10 GiB per chip per sequence
before guards. Even a compact single pool in 1797600720 left
only 343,058,432 bytes. The historical cold prompt below used
24 BFP8_B shared W1 matrices, four BF16 and an earlier striped
attention scan.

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
