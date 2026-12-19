Current item: Correct HTTP teacher replay across idle scheduler steps | Started 2026-12-19T18:33:23Z | Next: Verify raw HTTP logits, refreeze for full acceptance | B1 32768 decode DRAM utilization: 75.466% unmarked 1797700653 (6.1885 ms, 30 steps), marked 76.205% 1797699270, 112-step unmarked 75.57% 1797690233

# NemoChonk Nano 95B A7B on QB2

## Acceptance status

**22/22 pinned API tests passed twice** on `1009fc2c07f`. The acceptance repeat took 272.33 s, with visible text in 141/141 choices and zero waivers (1797703341). The frozen HTTP run delivered **173.46 tokens/s at 42.67 ms TTFT** for 128 in and 128 out, meeting COMPLETE. Earlier builds scored **176/198 GPQA** and **62/100 SWE**. Both scores await frozen repeats. On the frozen build 504/504 layer checks passed. At 32,768 tokens mean and p95 KL were 0.00187 and 0.00602, with 98.13% top-1 agreement. In the earlier build two additional trajectory stress cases exceeded the limits.

## Checkpoint at 17:00 UTC, 19 December

Validation is in progress on four Blackhole chips. These checkpoints span different commits. Each decoder block is one program. Prompt attention overlaps adjacent projections where specified. The standard and million-token profiles have different KV budgets. The first release defaults in f28fa43130d select C9 and the extended SWE profile. Final checks must use the selected defaults for each profile.

| Outcome | Evidence to date | Open work |
|---|---|---|
| Sampled decode on seeded KV | B1 4096/32768 6.0434/6.1989 ms at 75.38/75.34% (1797684828, short vocabulary stream). B16 full pool 112-step C4096/32768 at 18.9983/19.8869 ms, 70.819/70.958% (1797694985). An eight-step trial with a narrower vocabulary stream ran at 19.6295 ms at 32768, 69.71% (1797690636), with different expert traffic. B1 1048576 at 149 KiB 8.0327 ms, 70.74% (1797679812). | B1 112-step 32768 replay with two waves 6.1832 and 6.1800 ms, 75.53/75.57% (1797690233). 1797699270 at the same context with three expert helpers and marked programs, 6.1285 ms, 76.205%. Verify final schedules with full server memory and selected arithmetic. |
| Cold prompt through adapter | 1797684694 B16 capacity T128/4096/32768 0.04361/0.38743/3.41382 s, 5.61/20.55/18.94% FPU. Earlier 1797633366 T1048576 260.153 s. | 1797691921 processed a 1048064-token prefix in 189.589 s. T4096 paired 1797691506 saved 2.11 ms with exact logits. The pooled pilot saved an estimated 2.07 s alone on a 7-prefix paired trial (1797687826). Four resident groups save an estimated 5.29 s in 1797697626. Check interaction with relay depth and query grouping at full 1M. |
| Served | HTTP 1797698896, 128 outputs, 149 KiB, 16 slots. B1 T128/4096/32768 173.48/170.14/164.85 t/s and TTFT .04487/.39234/3.40834 s. COMPLETE at 128. B16 56.01/37.27/164.27 t/s/user and TTFT .23232/4.51698/34.91002 s. Host sampled 0/4346 timed steps and 0/93 first tokens. | At B16 T32768 most clients wait for admission. Aggregate decode 31.96 and wall throughput 30.52 tokens/s. Matched 11904 IDs from 1797696745. C9 validation in progress. 39d53ec7d2d adds a 16-client queue for near-1M HTTP. Only one full-length request fits in chip memory at once (10 GiB KV per chip plus guard, weights, workspace and traces). |
| FP32 comparison | 1797647231 passed 504/504 layers. Standard 1797647910, conversation 1797653163 and million 1797642099 pass at 33811, agent p95 .006983/.008177/.007298. All five restored turns exactly equal cold (2017 logits). Near 1M, 1797675877, 1797690870 and 1797691921 bitwise identical KL .002543/.008393, top1 99.17%. Second 128-row block .005375/.023455, 98.98%. Reject unprotected 1797697771, .004847/.008773 overall. | Extended 245760 profile matched all 3425 logit rows on the 33811 and shorter prompts and all 2560 rotating rows at 32K. On a 245631-token prompt plus suffix and full-pool warm reuse, 2064 exact token IDs in 1797672700. 1797683131 at 245248 + 512, mean/p95 KL .002615/.008466 and 97.30% top-1. Reject the equivalent extended scan (1797692423) at .003635 mean KL. Warm equals cold and all 2560 remapped logit vectors equal solo. A truncated tool stress case diverges even with one BF16 cast in FP32. A complete 197-token control exceeds KL limits (.00490/.02588 on 128 continuations). Complete 720-token reply p95 .010138. Wider gates improve this to .0095705 (1797693386), still fail the 128-token control. BF16 head alone passes the full reply with p95 .009531 but misses the 128-token control and clipped stress continuation. Inline checkpoints reproduce all 76202 earlier HTTP tokens (1797680888). 1797688090 restored=full on all 1408 extended-profile logits. Worst four agent rows in 1797687446 show 21 route changes split across two ingress paths, all upstream of router arithmetic. |
| Served evaluations | GPQA Diamond 176/198 (88.89%, 95% Wilson 83.75–92.55%) in 4148.95 s, 10/10 in 482.24 s (95% Wilson 72.25–100%), SWE Verified 1/2 (9.45–90.55%) in 347.80 s plus 120.01 s verification, both submitted. [Setup and model card search](eval/notes.md). | SWE100 r1 62/100 audited (95% Wilson 52.21–70.90%) in 4916.34 s plus 1971.38 s verification. 54 stock solves and 8 with setup adjustments. Neither requested score was found on the card. |

The [board ledger](#time-and-api-equivalent-cost) links job IDs below to model commits, command lines, exit status and measured device hours. See the experiments [through 11:29 UTC](EXPERIMENTS_01.md), [11:30–20:27 UTC](EXPERIMENTS_02.md), [20:28–01:15 UTC](EXPERIMENTS_03.md), [01:16–05:36 UTC](EXPERIMENTS_04.md), [05:36–09:34 UTC](EXPERIMENTS_05.md) and [09:34–15:00 UTC](EXPERIMENTS_06.md) for plans, comparisons, failures and remaining risks. The item ledger below includes overlapping work.

## What executes on the chips

- Decode uses one MeshProgramDescriptor per layer for each physical batch 1/2/4/8/16. A layer contains its residual read, normalization, projections, recurrent or KV update where applicable, routing and expert computation where applicable, TP reduction and residual write. The shortcut reads the preceding mixer's input in parallel with the shared branch reading its output. There is no fallback graph of primitive operators.
- The trace also includes one TP embedding lookup and exchange before layer 0 and one final residual mixture, normalization and sharded vocabulary projection after layer 71. These use their own worker layouts and exchange protocols. The projection spans 262144 logits, which must be available as a result for teacher scoring and host policies. A separate token sampler reads these shards when requested, performs the global probability calculation and updates token slots and positions. This stage varies with the requested controls. A cached prompt chunk without a final token skips the head and sampler. Device input copies, result copies, and optional recurrent snapshot save/restore depend on host admission and cache ownership, so run at request boundaries.
- GDP, dense and expert prefill each use one fused program per ordinary physical chunk per layer. Sparse attention splits a 4,096-row chunk into windows. The standard and conversation profiles run 256 rows followed by ten 384-row windows. The million-token profile runs eight 512-row windows. Each window needs an input projection with normalization, a cache insertion and attention pass, and an output projection with reduction and residual. Equal neighbors fuse the output and next input projections. This gives 24 launches per standard chunk per attention layer, or 17 for the million-token profile. A one-token continuation uses the decode stack.
- The attention pass uses the projection workers and their L1 for key and query data, score selection and exchange. Keeping full projections resident would cost over a quarter of the search grid. A single program per 4,096 rows at T32768 would at best save the 23 extra launches per chunk × 8 chunks × 8 layers × 5.88 µs, about 8.66 ms, plus 6.82 ms at peak for the avoided 3.49 GB/chip of intermediate BF16 reads and writes. The measured DSA stage alone took 914 ms. Even on six spare workers the long-context projection test in 1797642851 delayed attention by up to 1.05 µs per query. Keep the ordered window split and fuse adjacent projections.
- Standard HTTP packs 9–16 independent cold short requests into sixteen 128-row segments. Dense, expert and segmented GDP use the combined rows. Attention partitions into 512-row groups of four with independent positions, masks and pages. One vocabulary projection gathers the final rows. The width-four fallback keeps separate recurrent programs. Inactive segments suppress cache and state writes. Study-only omissions are excluded from validation and serving.

## Environment and decisions

- Host qb2-120-p04t08, 4 Blackhole chips on p300c, firmware 19.8.1.0. Initial available memory 226.6 GiB and local disk free 2.0 TiB. Empty device holder list. Standalone systemd job, slurmd disabled and dead, no running daemon or allocation. A stale Slurm configuration lists the host but scontrol fails loading select/graph. The watcher restarted at 01:13:08 UTC without reboot.
- Codex gpt-6.3-astra. See [frozen spec](run_spec.json) for upstream and bringup-base commits. The plugin (0.1.0 editable) installer built vLLM 0.32.0+empty from the pinned PyPI source release. Its generated _version.py has no commit field value. Verified the v0.32.0 tag [5df63a7203cdb9328d824a27b682e77c7b9928be](https://github.com/vllm-project/vllm/tree/5df63a7203cdb9328d824a27b682e77c7b9928be) by comparing its 2641 Python sources under vllm/ with the installed files byte for byte. All match. Only the generated _version.py was extra. Plugin changes are listed below.
- Source study (0.05 h planned, 0.041 h elapsed). DeepSeek V3 B1 decoder_block uses role-specialized RISCs, L1 gather, multicast and per-rank fabric setup within a MeshProgramDescriptor. Gemma4 custom_ops provides the simpler single-program descriptors. This model has 32 GDP and 8 DSA mixers, 4 dense FFNs and 28 shortcut MoEs. Each shortcut reads the pre-mixer streams and its shared expert uses post-mixer streams. The 72-sublayer pattern stores E parameters under the preceding mixer key.
- Probe (0.2 h planned). Measure 96 MiB per rank (196.608 us nominal), varying reader count and barrier interval before committing to a projection layout. Empty program replays bound dispatch cost.

## Source and verification scope

The source chain in [run_spec.json](run_spec.json) starts from tt-metal 37178622051a06321789c9962d1c4b9b753a8131 plus 21 patches to 3f6678421d2afb0db40f61eef5eaaaa2932b7a7a, and vllm-tt-plugin f6fe76b63366053b648a7152e087daa3a507d033 plus 11 patches to d542ea0a356dfc5d1f778dc11d6c998c4a167443. Local model commits stay under models/autoports/nemochonk. No changes to upstream vLLM. All external changes are on the local plugin branch and controlled by model capabilities.

| Plugin commit | Opt-in behavior and effect |
|---|---|
| 40de5ec | Full-vocabulary device decode accepts min-p, avoiding host logits for the model's generation settings. |
| d398268 | Keeps asynchronous decode enabled for the corresponding min-p path. |
| ed420ec | Separates committed outputs from the original prompt on resumed host sampling for penalties and bad words. |
| e57671b | Sends per-row min-p thresholds to the device on prefill. |
| 9042cc6 | Experimental seeded companions path for compatible host-routed mixed batches. Retains on-device sampling for qualifying seeded rows when the model enables the option. |
| 6b5d58c | Explicit token score requests opt into packed host sampling on one data-parallel rank. Preserves per-request selected IDs and ordinary top-k companions. |

At 08:38:16–20 I ran the CPU reuse calculation via a module whose package initializer imported ttnn outside the job lock. The concurrent job 1797583095 exited cleanly. I excluded it, moved the calculation to report_reuse.py and reran the checks as 1797583541. The combined model regression command now blocks device imports.

## Frozen HTTP performance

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


## Frozen standard accuracy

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

## Pinned API acceptance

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


## API checkpoint before the default prompt fix

The suite used 16 slots, 4096 context and 4096 scheduler tokens, with temperature and penalties as specified by each upstream case. The pytest job returned 1 for the failures below. The vLLM server exited 0. Command lines, per-request logs and step counts are in the job folder. Classes describe the assumption behind a failure. A reply terminating in reasoning can have null visible content even when the API obeys the stop sequence or cap. None of these failures is waived. A prior setup had 12/22, including one additional echo failure, in [the original validation record](serving/validation.md).

Job 1797601578-f97598354c, suite 560d03fc50f80b6ddbe7870872edc37c89c18bbf. 13/22 passed in 412.18 s. Host sampling 8320/14191 decode steps.

| Upstream test | Verdict | Class | Response ID | Evidence |
|---|---|---|---|---|
| `test_n[2]` | passed | Passed | `95203af1f52a5078` | 1 response |
| `test_n[3]` | passed | Passed | `bc7df02fa26680ec` | 1 response |
| `test_max_tokens[5]` | passed | Passed | `a56a37c39274e4fd` | 1 response |
| `test_max_tokens[10]` | passed | Passed | `b25bec569c921324` | 1 response |
| `test_stop[stop_seq0]` | failed | Visible answer required | `875820741418e7a8` | Stopped on `Stop` in reasoning. Exact prefix with fixed seed. |
| `test_stop[stop_seq1]` | passed | Passed | `8a70da7738c00b35` | 1 response |
| `test_seed_reproducibility` | passed | Passed | `93dd4de6e93d1245` | 2 responses |
| `test_coherence_verbatim_echo` | passed | Passed | `8473802cce220947` | 1 response |
| `test_non_uniform_seeding` | failed | Output cap | `983e997511dd3e94` | 32 exact prefixes. 16 identical seed-zero, 16/16 distinct varied. |
| `test_logprobs` | passed | Passed | `a4c5870538139477` | 1 response |
| `test_determinism_parameters[temperature-0.0]` | passed | Passed | `83b84018de8e22e6` | 2 responses |
| `test_determinism_parameters[top_k-1]` | passed | Passed | `9a539e888923e034` | 2 responses |
| `test_determinism_parameters[top_p-0.01]` | passed | Passed | `b5a3356c99ae3e36` | 2 responses |
| `test_penalties[presence_penalty-1.2-repeat_trap-messages0]` | failed | Visible answer required | `ab80580a23a1ba5b` | Capped seeds 4 / none. All 5 pairs changed. |
| `test_penalties[presence_penalty-1.2-natural_repetition-messages1]` | passed | Passed | `a914c670347a11a4` | 10 responses |
| `test_penalties[presence_penalty-1.2-semantic_repetition-messages2]` | failed | Visible answer required | `bb3fcae434c986b1` | Capped seeds 4 / 2. All 5 pairs changed. |
| `test_penalties[frequency_penalty-1.2-repeat_trap-messages0]` | failed | Visible answer required | `a709d852176fbaa3` | Capped seeds 4 / none. All 5 pairs changed. |
| `test_penalties[frequency_penalty-1.2-natural_repetition-messages1]` | passed | Passed | `bc34ce0d4fb35438` | 10 responses |
| `test_penalties[frequency_penalty-1.2-semantic_repetition-messages2]` | failed | Visible answer required | `b22bb222d83ec4e7` | Capped seeds 4 / 1 2 3 4 1234. All 5 pairs changed. |
| `test_penalties[repetition_penalty-1.5-repeat_trap-messages0]` | failed | Visible answer required | `ba1a7ff5167e4a18` | Capped seeds 4 / 2 3 4 1234. All 5 pairs changed. |
| `test_penalties[repetition_penalty-1.5-natural_repetition-messages1]` | failed | Visible answer required | `887439d6df682c29` | Capped seeds none / 2. All 5 pairs changed. |
| `test_penalties[repetition_penalty-1.5-semantic_repetition-messages2]` | failed | Visible answer required | `a88e4115d953e9d3` | Capped seeds 4 / 1 2 3 4 1234. All 5 pairs changed. |

Response IDs omit the chatcmpl- prefix. Penalty seeds list the baseline followed by the penalized requests that exhausted the 1024-token cap without visible text. Independent two-token controls from 1797568590-75907d4f36 used a repeated first token 29180 and an alternative 3794.
- presence_penalty 1.2 changed the second token from 29180 to 3794.
- frequency_penalty 1.2 changed the second token from 29180 to 3794.
- repetition_penalty 1.5 changed the second token from 29180 to 3794.

Diagnostic requests follow the unmodified suite and do not affect its verdicts. Low is the minimum supported reasoning effort.

The fixed-seed stop replay agrees byte for byte up to the first requested stop in the unrestricted control. The 50-token seed test returned no answer text on all 32 calls. At a diagnostic cap of 512 tokens all 32 replies had visible text with the original reasoning as an exact prefix. The penalty controls above are earlier HTTP probes. The release suite will repeat them on the same launch as the original requests.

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

<!-- cost-start -->
## Time and API-equivalent cost

Snapshot at 2026-12-19 18:02:52 UTC using bringup/run_cost.py, including subagents. Item hours follow the status line at the top of the report. Work can overlap queued board tests and background CPU reference generation. The board log covers all 1795 completed attempts, including 160 nonzero exits. See entries [1–800](device_jobs.csv), 801–1600 in `device_jobs_02.csv` (local), 1601–1795 in `device_jobs_03.csv` (local). Durations in that log exclude time waiting for the lock and any reset between attempts. Paths beginning with `<model>` refer to this model folder. A blank plugin revision predates separate plugin logging.

$3,724.9734 API-equivalent · 6,742,866,001 tokens

40.8514 budget hours, 0.0000 paused. Agent spans overlap. Model hours sum agent spans. Cached and write tokens are included in input.

| Model | input | cached | writes | output | total | USD | hours |
|---|---:|---:|---:|---:|---:|---:|---:|
| gpt-6.3-astra | 6723545603 | 6656900399 | 0 | 13173777 | 6736719380 | 3722.8729 | 195.5499 |
| gpt-6.2-sol | 5305974 | 5099133 | 0 | 34281 | 5340255 | 1.2664 | 0.6642 |
| gpt-6.2-astra | 804309 | 747714 | 0 | 2057 | 806366 | 0.8341 | 0.0196 |
| Total (elapsed) | 6729655886 | 6662747246 | 0 | 13210115 | 6742866001 | 3724.9734 | 40.8514 |

| Agent | input | cached | writes | output | total | USD | hours |
|---|---:|---:|---:|---:|---:|---:|---:|
| main | 2939136896 | 2916750565 | 0 | 4302589 | 2943439485 | 1517.8944 | 40.8514 |
| 01a286b5-05d4-7ac3-9a03-b418459d2a4f | 515381890 | 510757739 | 0 | 1031294 | 516413184 | 282.5481 | 21.6975 |
| 01a286b5-1d12-7180-af9a-7c87f1b0b057 | 740431463 | 733838134 | 0 | 1473913 | 741905376 | 405.2384 | 20.9810 |
| 01a286b5-3598-7c43-a6d4-994c9b179ebd | 2677559 | 2603732 | 0 | 18780 | 2696339 | 0.5958 | 0.1299 |
| 01a286bc-b8e8-7762-b6aa-ad5fe05a7f78 | 1107628740 | 1097247559 | 0 | 2380853 | 1110009593 | 617.1826 | 28.9218 |
| 01a28b0f-3e0e-70d1-b1ad-7e9341c310dd | 35237341 | 34589322 | 0 | 80329 | 35317670 | 22.2330 | 1.6613 |
| 01a28b59-2bc3-7bf3-a4c8-ce43187e800a | 15868607 | 15655173 | 0 | 34591 | 15903198 | 9.3532 | 1.0610 |
| 01a28b70-0c55-7cc3-a7f6-57949817474f | 226722598 | 223892386 | 0 | 639733 | 227362331 | 137.7880 | 6.7096 |
| 01a28b86-9687-72b0-b997-82e781701f34 | 206911993 | 204317373 | 0 | 586940 | 207498933 | 125.9615 | 6.5484 |
| 01a28cd7-94ff-7481-a50a-c27d63d2e053 | 2214329 | 2112975 | 0 | 12522 | 2226851 | 0.5392 | 0.5104 |
| 01a28cda-6bde-7d33-ac91-64719c78092e | 6503275 | 6316393 | 0 | 25302 | 6528577 | 5.0337 | 0.1722 |
| 01a28cf1-a6c1-7e42-8455-f7cd6b51fd81 | 414086 | 382426 | 0 | 2979 | 417065 | 0.1314 | 0.0239 |
| 01a28cf3-e953-7a32-9949-adf393975cf9 | 9467107 | 9346283 | 0 | 27251 | 9494358 | 5.7951 | 0.3100 |
| 01a28cf4-9dae-78a2-9601-14cb39a19887 | 21061078 | 20649997 | 0 | 49677 | 21110755 | 13.5357 | 0.3874 |
| 01a28cf6-aa42-78e0-ad9c-b50bcfa87cce | 11092590 | 10898110 | 0 | 29735 | 11122325 | 7.1045 | 0.2105 |
| 01a28d0f-2a47-7bb3-bfa9-f3b139b02e6b | 28366190 | 27918759 | 0 | 86004 | 28452194 | 18.1871 | 0.6189 |
| 01a28d0f-ff24-7d73-818a-af6722f38ce0 | 16252197 | 16021799 | 0 | 36865 | 16289062 | 9.7265 | 0.2766 |
| 01a28d12-1967-7310-9227-ee43f2829d88 | 10516410 | 10336508 | 0 | 26655 | 10543065 | 6.6400 | 0.1936 |
| 01a28d25-a514-7e32-8746-ace46a63a293 | 15310352 | 15082365 | 0 | 29282 | 15339634 | 9.0281 | 0.2333 |
| 01a28d25-df4f-7ac0-9a7e-97242a594da3 | 15615111 | 15369804 | 0 | 44105 | 15659216 | 9.8746 | 0.3202 |
| 01a28d3c-8f03-7a30-a34f-c3298b707168 | 13701781 | 13496304 | 0 | 33853 | 13735634 | 8.3965 | 0.2886 |
| 01a28d3c-e766-7bd0-ba39-c2a2adac4036 | 14560896 | 14328378 | 0 | 35585 | 14596481 | 9.0149 | 0.2609 |
| 01a28d43-4574-7fb3-95e9-5ac6b5f2fcef | 10998100 | 10779869 | 0 | 21819 | 11019919 | 6.9306 | 0.1677 |
| 01a28d50-9e67-7c21-abd5-d54cda29f696 | 6983683 | 6839462 | 0 | 24474 | 7008157 | 4.8685 | 0.1822 |
| 01a28d50-c837-71a2-8a1c-ffabfc19725f | 7755149 | 7586069 | 0 | 23148 | 7778297 | 5.3130 | 0.1951 |
| 01a28d51-15b0-7f43-a019-42e8d0ea60ef | 14091366 | 13688708 | 0 | 48835 | 14140201 | 10.6501 | 0.3791 |
| 01a28d5d-6b73-7060-9f37-41ce7f05447b | 11011368 | 10817227 | 0 | 29571 | 11040939 | 7.0629 | 0.2247 |
| 01a28d5d-9a69-7c42-81c1-37a910ee18f9 | 7073359 | 6901855 | 0 | 25036 | 7098395 | 5.1342 | 0.1733 |
| 01a28d66-e20c-74a1-9205-2dca66fb6e02 | 20709417 | 20468833 | 0 | 46255 | 20755672 | 11.9624 | 0.3642 |
| 01a28d6a-980d-7401-a4ae-186ceffae457 | 54070070 | 53603410 | 0 | 124562 | 54194632 | 30.1571 | 3.9928 |
| 01a28d6e-4044-7542-920a-357125929cba | 8277705 | 8095742 | 0 | 28012 | 8305717 | 5.8145 | 0.2072 |
| 01a28d7f-272c-7623-b6ad-0f177c8e42da | 30568222 | 29907951 | 0 | 87208 | 30655430 | 20.7337 | 0.6885 |
| 01a28d7f-b67c-7dc2-9535-4250901ab82a | 18915134 | 18552118 | 0 | 53064 | 18968198 | 12.4475 | 0.4123 |
| 01a28d9a-02cc-7242-b4ef-fa271c31b959 | 17418759 | 17030240 | 0 | 51461 | 17470220 | 11.9787 | 0.4664 |
| 01a28da5-b67c-7b92-9928-229139a68bbc | 18331620 | 17985009 | 0 | 45793 | 18377413 | 11.7986 | 0.4262 |
| 01a28db6-228d-7313-92cf-476389cbf448 | 18929494 | 18570419 | 0 | 59131 | 18988625 | 12.6660 | 0.4571 |
| 01a28dbe-9969-7932-991d-11b1ca457f2f | 11889326 | 11670399 | 0 | 35985 | 11925311 | 7.8590 | 0.5793 |
| 01a28dcc-afe2-7561-bf77-d50a72d0217d | 12372890 | 12095178 | 0 | 37343 | 12410233 | 8.5535 | 0.2937 |
| 01a28dcf-871f-7c62-9c66-e32a3688849c | 13246244 | 13014456 | 0 | 36950 | 13283194 | 8.5381 | 0.2646 |
| 01a28ddd-2cd0-7272-922f-63a86d794c6d | 15701746 | 15366340 | 0 | 38053 | 15739799 | 10.3519 | 0.3544 |
| 01a28dde-b436-7d11-a40d-751ea1e6f3bf | 38363622 | 37704500 | 0 | 105940 | 38469562 | 24.5924 | 1.1490 |
| 01a28df8-94b2-7110-82fe-8b094b7d5892 | 14938281 | 14557190 | 0 | 46760 | 14985041 | 10.7420 | 0.4115 |
| 01a28e10-7fa5-74b2-b84e-a965667abc45 | 10491781 | 10301734 | 0 | 33187 | 10524968 | 6.9685 | 0.2558 |
| 01a28e22-7c10-74f1-a676-16cd496fb268 | 48186040 | 47514720 | 0 | 138773 | 48324813 | 29.9274 | 1.7402 |
| 01a28e22-bd31-7d40-825f-5f49fa63e6a4 | 27978995 | 27529199 | 0 | 101203 | 28080198 | 18.6582 | 0.7748 |
| 01a28e46-5bff-7b51-a434-8b5b6c3f5c70 | 53935987 | 53117725 | 0 | 181506 | 54117493 | 35.0534 | 1.4395 |
| 01a28e58-28b9-7dd1-860e-b9dcd225983e | 41428066 | 40723169 | 0 | 106438 | 41534504 | 26.1860 | 0.8762 |
| 01a28e68-1571-7e10-ae89-63513e5fb20e | 18616156 | 18305382 | 0 | 54470 | 18670626 | 11.9871 | 0.4194 |
| 01a28e80-830d-7732-a192-ddac270de8a3 | 24817535 | 24440755 | 0 | 73884 | 24891419 | 15.7459 | 0.8004 |
| 01a28eac-73fe-7423-ad86-5a16c014ee03 | 11520992 | 11297600 | 0 | 37587 | 11558579 | 7.8097 | 0.2801 |
| 01a28eb4-2029-75c2-9c44-87c640f4028c | 24520468 | 24083332 | 0 | 66391 | 24586859 | 15.7861 | 0.6359 |
| 01a28ec0-db13-7620-ab84-22dbf8937444 | 9090233 | 8897058 | 0 | 27000 | 9117233 | 6.1842 | 0.2137 |
| 01a28ee1-b747-79c0-bd73-409fa1e679b0 | 9654359 | 9386424 | 0 | 31861 | 9686220 | 7.1725 | 0.2825 |
| 01a28efe-50c2-7d30-b27c-c5b7b550fb5d | 26141161 | 25699756 | 0 | 62772 | 26203933 | 16.3220 | 0.6552 |
| 01a28f03-324b-71d0-a89d-2bfc47dc1c6f | 21147419 | 20765627 | 0 | 71798 | 21219217 | 14.2325 | 0.6268 |
| 01a28f0c-6831-7201-a3aa-5bcebced0303 | 19291282 | 18907408 | 0 | 56554 | 19347836 | 12.8961 | 0.5343 |
| 01a28f3b-7750-7b61-bbf6-baf52c0d1a00 | 18050488 | 17657680 | 0 | 50645 | 18101133 | 12.2313 | 0.4896 |
| 01a28f3b-aaa4-7733-9c1e-b6e09c8b7d41 | 29982856 | 29513764 | 0 | 79524 | 30062380 | 18.7392 | 0.9092 |
| 01a28f3e-8c32-7b40-8fec-4565cc6401e8 | 16093584 | 15782504 | 0 | 41263 | 16134847 | 10.4522 | 0.3978 |
| 01a28f5e-7cc2-7d01-b2df-c0fb18599e05 | 10745122 | 10522566 | 0 | 32513 | 10777635 | 7.2900 | 0.2746 |
| 01a28f77-266f-76f2-8464-92ee45824bf4 | 441009 | 406070 | 0 | 2452 | 443461 | 0.5400 | 0.0235 |
| 01a28f77-5147-7113-8296-d17e644085f1 | 804309 | 747714 | 0 | 2057 | 806366 | 0.8341 | 0.0196 |
| 01a286b4-8929-7f20-81e3-45cb5bfdf565 | 0 | 0 | 0 | 0 | 0 | 0.0000 | 40.8272 |
| Total (elapsed) | 6729655886 | 6662747246 | 0 | 13210115 | 6742866001 | 3724.9734 | 40.8514 |

| Work item | input | cached | writes | output | total | USD | hours |
|---|---:|---:|---:|---:|---:|---:|---:|
| (before first status) | 0 | 0 | 0 | 0 | 0 | 0.0000 | 0.0000 |
| host checks and fused model study | 3163997 | 2956429 | 0 | 13371 | 3177368 | 2.9484 | 0.0546 |
| QB2 bandwidth and dispatch probe | 5000232 | 4903810 | 0 | 26903 | 5027135 | 3.1085 | 0.0425 |
| dense FFN fusion | 23082562 | 22753139 | 0 | 68199 | 23150761 | 13.8071 | 0.1376 |
| GDP recurrence and fused projection | 12899504 | 12797770 | 0 | 37061 | 12936565 | 7.4154 | 0.0720 |
| DSA projections and indexer normalization | 30688009 | 30488487 | 0 | 46015 | 30734024 | 15.6322 | 0.1152 |
| shortcut MoE program | 41964707 | 41571319 | 0 | 103306 | 42068013 | 23.9079 | 0.2555 |
| full stack teacher forcing | 26298848 | 26020384 | 0 | 62342 | 26361190 | 15.1295 | 0.2088 |
| B1 decode profile and serving | 17528097 | 17402657 | 0 | 41119 | 17569216 | 9.6093 | 0.0934 |
| batched decode | 81333425 | 80727223 | 0 | 142292 | 81475717 | 42.8322 | 0.3851 |
| grouped prompt MoE | 58038449 | 57495502 | 0 | 131150 | 58169599 | 32.5878 | 0.3502 |
| traced prompt integration | 17900137 | 17758691 | 0 | 35049 | 17935186 | 9.6370 | 0.0853 |
| adapter accuracy and warm HTTP checkpoint | 12802631 | 12667533 | 0 | 26524 | 12829155 | 7.2088 | 0.0779 |
| MoE critical path profiling and HTTP concurrency | 15002877 | 14891151 | 0 | 25112 | 15027989 | 7.8547 | 0.0626 |
| GPQA-10 and measured stage bounds | 18152685 | 18030767 | 0 | 38727 | 18191412 | 9.7367 | 0.0940 |
| MoE gate traffic and projection overlap during GPQA-10 | 5801260 | 5715922 | 0 | 17668 | 5818928 | 3.6758 | 0.0493 |
| B16 MoE pipelining during GPQA-10 | 8164986 | 8026535 | 0 | 20885 | 8185871 | 5.1536 | 0.0540 |
| configuration buffer and sparse TP4 checks during GPQA-10 | 3519742 | 3483973 | 0 | 10121 | 3529863 | 2.0846 | 0.0274 |
| router precision diagnosis during GPQA-10 | 10370273 | 10276379 | 0 | 31688 | 10401961 | 6.1292 | 0.0690 |
| warm validation cache and two-user serving | 9726763 | 9655694 | 0 | 21349 | 9748112 | 5.2848 | 0.0603 |
| 256-token fused prompt expert pipeline | 9332337 | 9280812 | 0 | 17499 | 9349836 | 4.8245 | 0.0444 |
| profile decode and validate scheduling changes | 26109385 | 25883190 | 0 | 46032 | 26155417 | 14.0041 | 0.1338 |
| Check prompt windows, dispatch buffers and prefix reuse | 2902105 | 2870484 | 0 | 6023 | 2908128 | 1.6421 | 0.0136 |
| Adopt larger dispatch buffer and test timing with early MoE selection | 6022181 | 5942170 | 0 | 13363 | 6035544 | 3.5515 | 0.0370 |
| Stream expert activations for larger prompt chunks | 14169532 | 14031495 | 0 | 30387 | 14199919 | 7.9324 | 0.0914 |
| Validate 133 KiB dispatch capacity and larger prompt windows | 8507921 | 8426921 | 0 | 24525 | 8532446 | 4.9998 | 0.0614 |
| Profile expert stages and compare output head layouts | 3679596 | 3645932 | 0 | 6224 | 3685820 | 1.9766 | 0.0167 |
| Validate serving at 133 KiB and check protected value columns | 9896730 | 9793943 | 0 | 21829 | 9918559 | 5.6130 | 0.0508 |
| Repair delayed release and prefix copy initialization | 1720343 | 1706305 | 0 | 7195 | 1727538 | 1.0826 | 0.0149 |
| Measure true cold prefill and check the served adapter | 9331117 | 9276782 | 0 | 12886 | 9344003 | 4.6608 | 0.0314 |
| Reduce expert startup with parallel routing | 17698218 | 17598597 | 0 | 31367 | 17729585 | 9.0911 | 0.0846 |
| Validate larger embedding and FFN windows, prepare SWE checkpoint | 5423089 | 5347853 | 0 | 8888 | 5431977 | 3.0965 | 0.0201 |
| Isolate score rounding in near-tied routing and replay real API requests | 10147569 | 10080675 | 0 | 16130 | 10163699 | 5.2126 | 0.0391 |
| Reuse repeated expert weights within a decode batch | 8440702 | 8399523 | 0 | 14426 | 8455128 | 4.2663 | 0.0511 |
| Overlap expert tile exchange with the next group and measure projections | 4568367 | 4474088 | 0 | 10749 | 4579116 | 2.9738 | 0.0619 |
| Account for mixed precision and test protected GDP and head accuracy | 5571512 | 5490055 | 0 | 11998 | 5583510 | 3.3276 | 0.0378 |
| Desynchronize expert column reads and profile in-flight group transfers | 2457142 | 2425036 | 0 | 6425 | 2463567 | 1.4839 | 0.0151 |
| Serve SWE easy with recurrent prefix reuse and audit the run | 4532753 | 4480051 | 0 | 12604 | 4545357 | 2.7178 | 0.0310 |
| Overlap prompt MoE fabric delivery with latent expansion during SWE | 5358581 | 5297482 | 0 | 18062 | 5376643 | 3.3303 | 0.0393 |
| Pack batch MoE gate and latent inputs into row tiles | 2787413 | 2752638 | 0 | 11583 | 2798996 | 1.8426 | 0.0200 |
| Add a held-out fp32 check on model-written SWE tokens | 9110515 | 9038417 | 0 | 24631 | 9135146 | 5.1774 | 0.0463 |
| Test generated prefix reuse against cold replay and overlap GDP output | 3349611 | 3335446 | 0 | 5025 | 3354636 | 1.6485 | 0.0133 |
| Correct shortcut RMS reduction and separate cache effects from baseline route errors | 3082035 | 3062347 | 0 | 5792 | 3087827 | 1.6141 | 0.0158 |
| Trace full-model time and routing with in-batch expert reuse | 12200726 | 12100597 | 0 | 24215 | 12224941 | 6.6099 | 0.0678 |
| Multicast expert inputs and isolate the million-token index error | 11443094 | 11373328 | 0 | 22010 | 11465104 | 5.9879 | 0.0515 |
| Tie hardware attempts and costs to commits and work items | 763746 | 759178 | 0 | 2474 | 766220 | 0.4392 | 0.0057 |
| Correct the SFPU build and measure the first 2048 combined schedule | 9816014 | 9758932 | 0 | 18097 | 9834111 | 5.0841 | 0.0363 |
| Test FP32 wide residual storage on the shortcut path | 7828145 | 7791858 | 0 | 13109 | 7841254 | 3.9314 | 0.0308 |
| Verify all-layer sparse prefill ownership and short SWE hard readiness | 8677905 | 8614891 | 0 | 13754 | 8691659 | 4.5002 | 0.0503 |
| Verify CB29 repair, audit fused programs and run hard SWE | 3877880 | 3823631 | 0 | 10655 | 3888535 | 2.3896 | 0.0322 |
| Stream completed expert rows into fabric while later groups run | 6366774 | 6314889 | 0 | 12280 | 6379054 | 3.4322 | 0.0356 |
| Bound expert weight reuse and inter-core transfer savings | 6690705 | 6624133 | 0 | 17599 | 6708304 | 3.8862 | 0.0391 |
| Measure accuracy with FP32 storage in all decode residuals | 7346237 | 7301198 | 0 | 13617 | 7359854 | 3.8255 | 0.0295 |
| Reduce decode expert idle time and verify route-weight savings | 11939757 | 11805206 | 0 | 18992 | 11958749 | 6.5582 | 0.0592 |
| Pipeline expert planning with parallel selection | 9157464 | 9099444 | 0 | 14409 | 9171873 | 4.6803 | 0.0382 |
| Verify combined prompt schedules against 2048 baseline | 2692451 | 2669917 | 0 | 4861 | 2697312 | 1.4427 | 0.0107 |
| Free the fabric sender semaphore slots and verify streamed expert reduction | 6954897 | 6922314 | 0 | 12336 | 6967233 | 3.5230 | 0.0415 |
| Retain the low part of the shortcut through the gate dot product | 2998900 | 2980639 | 0 | 5814 | 3004714 | 1.5709 | 0.0180 |
| Trace 32K KL regression after larger scheduler chunks | 12853848 | 12795212 | 0 | 18388 | 12872236 | 6.3227 | 0.0631 |
| Isolate grouped MoE scatter and reordering costs during hard SWE | 5891305 | 5853463 | 0 | 10868 | 5902173 | 3.0788 | 0.0309 |
| Overlap expert output writes with next latent reorder | 5330026 | 5261370 | 0 | 14869 | 5344895 | 3.2486 | 0.0518 |
| Balance protected GDP readers and trace 32K accuracy | 5125408 | 5050608 | 0 | 11635 | 5137043 | 3.0840 | 0.0286 |
| Keep the wide mix and TP sum in FP32 through the residual update | 6514272 | 6428845 | 0 | 17638 | 6531910 | 3.9605 | 0.0512 |
| Bound router delay and diagnose cached prompt replay | 4946908 | 4895101 | 0 | 13278 | 4960186 | 2.9036 | 0.0243 |
| Extend corrected gate inputs to batched decode | 6151069 | 6107284 | 0 | 10865 | 6161934 | 3.2278 | 0.0348 |
| Locate first prefill divergence across GDP modes and chunk sizes | 4717173 | 4694492 | 0 | 5500 | 4722673 | 2.2792 | 0.0226 |
| Correct the batched gate argument list and rerun route capture | 7233027 | 7189882 | 0 | 11485 | 7244512 | 3.6805 | 0.0385 |
| Partition prompt expert groups across three sets of workers | 9794161 | 9752785 | 0 | 12779 | 9806940 | 4.7433 | 0.0541 |
| Test direct FP32 unpack on gate and residual paths | 4314510 | 4289893 | 0 | 5723 | 4320233 | 2.1418 | 0.0250 |
| Isolate 2048-row replay mismatch at the 4096-token checkpoint | 6898578 | 6810763 | 0 | 12982 | 6911560 | 3.9461 | 0.0328 |
| Protect all L1 projection panels through their last reader | 6405424 | 6366175 | 0 | 8567 | 6413991 | 3.2031 | 0.0310 |
| Share gate and expert weight space for B16 | 9903158 | 9842495 | 0 | 21570 | 9924728 | 5.2851 | 0.0562 |
| Check device penalty sampling and time suffix prefill | 8717246 | 8680468 | 0 | 11414 | 8728660 | 4.2230 | 0.0437 |
| Compare GDP modes and cross-check real suffixes after four thousand tokens | 9771087 | 9732256 | 0 | 11302 | 9782389 | 4.6556 | 0.0568 |
| Integrate three-way partitioning in the fused prompt expert layer | 8885430 | 8800242 | 0 | 14323 | 8899753 | 4.7745 | 0.0789 |
| Isolate the GDP precision change and measure full-stack prefill with 2048 physical rows | 7846493 | 7780799 | 0 | 15070 | 7861563 | 4.2407 | 0.0403 |
| Profile three-way prefill stages and price same-expert weight reuse | 8325465 | 8265177 | 0 | 17555 | 8343020 | 4.4906 | 0.0426 |
| Check generated versus prompt cache arithmetic, qualify agent accuracy and bound TTFT tail overlap | 2424001 | 2373761 | 0 | 5918 | 2429919 | 1.5881 | 0.0163 |
| Overlap expert sums and TP4 transfers with residual work on the eight prompt tilers | 7806663 | 7747124 | 0 | 15409 | 7822072 | 4.1915 | 0.0378 |
| Validate split prompt tails, ordered projection and partition timing | 9172259 | 9113753 | 0 | 19312 | 9191571 | 4.8860 | 0.0487 |
| Remove L1 overlap with all FP32 decode buckets live in prefill capture | 11910166 | 11776709 | 0 | 23389 | 11933555 | 6.7139 | 0.0679 |
| Measure full 32K prefill and reduce shared projection traffic | 9834670 | 9746606 | 0 | 21705 | 9856375 | 5.4714 | 0.0583 |
| Measure the B16 decode bottleneck by suppressing W1 and W2 work independently | 6644948 | 6596602 | 0 | 18408 | 6663356 | 3.7617 | 0.0353 |
| Qualify high precision defaults and test a second wave of B16 recurrent heads | 17234707 | 17084736 | 0 | 33052 | 17267759 | 9.3557 | 0.0863 |
| Tile the batched decoder’s post-reduction expert expansion and prefetch all three columns | 9863341 | 9789586 | 0 | 21547 | 9884888 | 5.3678 | 0.0518 |
| Fuse the exact activation and routing multiplier for a single live decode row | 19878804 | 19728073 | 0 | 31104 | 19909908 | 10.3412 | 0.0852 |
| Match prompt and decode residual precision across chunk boundaries | 6365379 | 6306864 | 0 | 15753 | 6381132 | 3.6210 | 0.0353 |
| Pipeline grouped prompt projections and scatter across adjacent expert groups | 6156993 | 6101758 | 0 | 9922 | 6166915 | 3.2795 | 0.0510 |
| Parallelize shortcut normalization and routing over all sixteen up-projection workers | 7920228 | 7856401 | 0 | 13916 | 7934144 | 4.2098 | 0.0653 |
| Stream prompt gate outputs into routing during the projection | 6181452 | 6105190 | 0 | 8181 | 6189633 | 3.3794 | 0.0422 |
| Combine faster bit-identical GDP and MoE decode schedules for a full-step comparison | 11523384 | 11427463 | 0 | 20108 | 11543492 | 6.1427 | 0.0561 |
| Pack W2 prompt outputs as one network packet per routed row and bank | 17177125 | 17055270 | 0 | 33790 | 17210915 | 9.1485 | 0.0825 |
| Measure the critical path across all sixteen prompt reduction windows | 4383968 | 4361768 | 0 | 7002 | 4390970 | 2.2024 | 0.0181 |
| Test grouped GDP precision and mixed vocabulary weights with the faster decode schedule | 10295218 | 10237583 | 0 | 15608 | 10310826 | 5.1804 | 0.0515 |
| Batch the fabric sender reads in each prompt expert layer | 4577707 | 4545551 | 0 | 7140 | 4584847 | 2.3611 | 0.0342 |
| Compare projection placements and dense prompt readers | 849830 | 825378 | 0 | 3215 | 853045 | 0.6544 | 0.0156 |
| Integrate exact decoder and prompt schedules | 4171725 | 4140941 | 0 | 7458 | 4179183 | 2.2010 | 0.0266 |
| Pipeline prompt latent normalization with the next window | 3795984 | 3766921 | 0 | 7811 | 3803795 | 2.0517 | 0.0333 |
| Measure packed prompt projections and eight-row fabric reads through vLLM | 2395067 | 2379323 | 0 | 2669 | 2397736 | 1.1844 | 0.0144 |
| Profile per-lane stalls in the fused prompt expert program | 5738628 | 5693112 | 0 | 13987 | 5752615 | 3.2009 | 0.0401 |
| Test one producer and consumer per expert group instead of eight | 11624690 | 11516919 | 0 | 24923 | 11649613 | 6.4659 | 0.0881 |
| Feed full latent rows into the paired expert kernels | 2510410 | 2492249 | 0 | 5439 | 2515849 | 1.3597 | 0.0174 |
| Balance assignment across the three prompt expert pipelines | 5201026 | 5161462 | 0 | 10559 | 5211585 | 2.8035 | 0.0374 |
| Integrate six-shard long context attention and verify full KV capacity | 6089638 | 5998559 | 0 | 14155 | 6103793 | 3.6943 | 0.0386 |
| Correct unaligned latent reads in the expert pair trial | 3503379 | 3475594 | 0 | 10711 | 3514090 | 2.0410 | 0.0172 |
| Measure short and 32K divergence using million-token KV precision | 6957395 | 6909640 | 0 | 12190 | 6969585 | 3.6335 | 0.0308 |
| Reduce per-tile overhead in the three-way prompt expert kernel | 3706256 | 3684495 | 0 | 7899 | 3714155 | 1.9638 | 0.0184 |
| Verify task-scoped SWE image evidence and inventory | 2993968 | 2978550 | 0 | 6071 | 3000039 | 1.5576 | 0.0135 |
| Quantify weight and compute stalls in the paired expert trial | 2328882 | 2305331 | 0 | 5647 | 2334529 | 1.3364 | 0.0119 |
| Repair million-context accuracy and isolate the compression penalty | 7545262 | 7490082 | 0 | 18208 | 7563470 | 4.1658 | 0.0443 |
| Test expert group widths with local bank reads | 2949472 | 2938073 | 0 | 4920 | 2954392 | 1.4632 | 0.0158 |
| Compare native sparse selection and recurrent rounding at million capacity | 7732122 | 7690127 | 0 | 11595 | 7743717 | 3.8758 | 0.0413 |
| Move 128 and 512 row expert layers onto three concurrent pipelines | 7960843 | 7913120 | 0 | 14418 | 7975261 | 4.1238 | 0.0301 |
| Attribute critical-path expert cycles to input, compute, and output waits | 7194611 | 7075517 | 0 | 16784 | 7211395 | 4.4543 | 0.0458 |
| Verify rounded GDP inputs on compact decode and prompt paths | 4062347 | 4011542 | 0 | 10936 | 4073283 | 2.4485 | 0.0256 |
| Split projection traffic between NoCs and overlap the W1 handoff | 7202300 | 7131595 | 0 | 16518 | 7218818 | 4.0790 | 0.0346 |
| Pipeline prompt residual reads and start shared projections on the first panel | 7557757 | 7517853 | 0 | 11814 | 7569571 | 3.7989 | 0.0310 |
| Qualify native early attention with long tables and four-user cold prompt packing | 4752367 | 4717729 | 0 | 11870 | 4764237 | 2.6390 | 0.0268 |
| Overlap the final shared and routed residual transfers across rows | 1574446 | 1562273 | 0 | 4198 | 1578644 | 0.8902 | 0.0129 |
| Reduce compact rounding work to active rows and measure end-to-end precision | 5409091 | 5374774 | 0 | 10489 | 5419580 | 2.8440 | 0.0266 |
| Fuse the prompt expert activation into one SFPU pass | 15152486 | 15065136 | 0 | 25022 | 15177508 | 7.7257 | 0.0664 |
| Compare selected prompt schedules across all 28 expert layers | 4054610 | 4026859 | 0 | 8623 | 4063233 | 2.1777 | 0.0224 |
| Overlap expert row assembly with first projection math | 7652037 | 7607356 | 0 | 18808 | 7670845 | 4.1527 | 0.0411 |
| Measure scan stalls and isolate long-context outliers under recurrent rounding | 10258787 | 10175741 | 0 | 16241 | 10275028 | 5.3843 | 0.0467 |
| Pipeline shortcut gathers for router and latent projection | 5607584 | 5562455 | 0 | 10341 | 5617925 | 2.9997 | 0.0209 |
| Validate tiled index-cache storage and inactive lanes in cold prompt groups | 7200895 | 7005441 | 0 | 11795 | 7212690 | 4.8376 | 0.0260 |
| Fix the 128-token layer 61 routing error with the original fp32 check | 30881680 | 30580932 | 0 | 54996 | 30936676 | 16.8382 | 0.1702 |
| Validate the expert input precision fix and measure W1/W2 read latency | 8760988 | 8704353 | 0 | 13625 | 8774613 | 4.4798 | 0.0477 |
| Reduce expert gather stalls and check precise reads across profiles | 6645280 | 6604544 | 0 | 8946 | 6654226 | 3.3255 | 0.0457 |
| Overlap shortcut normalization on the idle shared expert workers | 9355894 | 9313087 | 0 | 11521 | 9367415 | 4.5285 | 0.0631 |
| Test lossless MXFP4 expansion into BFP8_B expert tiles | 18898902 | 18797390 | 0 | 28150 | 18927052 | 9.4571 | 0.0963 |
| Adopt packed prefill after exact HTTP comparisons and profile the 384-row attention window | 3048882 | 3025302 | 0 | 5619 | 3054501 | 1.6235 | 0.0177 |
| Measure multicast and shared expert DRAM contention | 6148450 | 6116641 | 0 | 10775 | 6159225 | 3.1321 | 0.0338 |
| Validate decode and prompt floor accounting against saved traces | 6229874 | 6185873 | 0 | 8651 | 6238525 | 3.1724 | 0.0345 |
| Release precise expert reads and align validation and service memory budgets | 3079222 | 3065848 | 0 | 3865 | 3083087 | 1.4879 | 0.0141 |
| Replay every measured B16 token for profiling and time sampling separately | 4349777 | 4291875 | 0 | 4251 | 4354028 | 2.3500 | 0.0418 |
| Fix the compressed-cache agent p95 KL miss with independent normalization buffers | 6999495 | 6867183 | 0 | 23226 | 7022721 | 4.7344 | 0.1012 |
| Overlap batched expert projections at five-expert intervals while checking the precision fix | 6264200 | 6148787 | 0 | 19549 | 6283749 | 4.1648 | 0.0666 |
| Compare compressed and BF16 adapter accuracy after separating the two normalization buffers | 4148041 | 4117260 | 0 | 7444 | 4155485 | 2.1909 | 0.0347 |
| Test three-phase expert matmuls on exact MXFP4 input groups during adapter validation | 2900453 | 2876917 | 0 | 4958 | 2905411 | 1.5374 | 0.0215 |
| Isolate the B16 route replay failure and separate context inputs | 4828969 | 4789139 | 0 | 9076 | 4838045 | 2.5973 | 0.0281 |
| Verify the normalization fix across all 28 expert layers and audit both adapter profiles | 30726130 | 30527008 | 0 | 60079 | 30786209 | 16.2069 | 0.1584 |
| Parallelize single-user routing while validating split normalization and batched attention | 11187248 | 11124699 | 0 | 18395 | 11205643 | 5.6861 | 0.0522 |
| Test overlapping the next expert weight request with the current read on B16 | 15501622 | 15437264 | 0 | 21501 | 15523123 | 7.5498 | 0.0709 |
| Move prompt expert reductions to 64-row intervals and overlap them with fabric delivery | 5441691 | 5364766 | 0 | 14662 | 5456353 | 3.3478 | 0.0542 |
| Check prefix reuse across generated pages and validate revised HTTP defaults | 5878624 | 5761954 | 0 | 14933 | 5893557 | 3.8355 | 0.0517 |
| Tune expert DRAM requests under full-batch routing and check session accuracy | 6389164 | 6326914 | 0 | 13113 | 6402277 | 3.5533 | 0.0426 |
| Place expert readers on bank rows and test multicast index scans | 5861621 | 5813956 | 0 | 13326 | 5874947 | 3.2399 | 0.0518 |
| Reuse unpacked activation tiles across expert output columns | 7960278 | 7918250 | 0 | 13543 | 7973821 | 4.0452 | 0.0447 |
| Publish only prompt KV pages and repeat the generation control on one revision | 3356802 | 3338583 | 0 | 5395 | 3362197 | 1.6970 | 0.0167 |
| Align normalization and expansion to 64-row fabric deliveries | 3525604 | 3465322 | 0 | 6880 | 3532484 | 2.1436 | 0.0199 |
| Verify split multicast rectangles and exact batched cache writes | 3553650 | 3521770 | 0 | 8090 | 3561740 | 1.9873 | 0.0229 |
| Measure how grouped expert throughput scales from two to six lanes | 3479645 | 3453457 | 0 | 6638 | 3486283 | 1.8564 | 0.0236 |
| Test safe snapshot release under concurrent agent requests | 2591812 | 2570558 | 0 | 6895 | 2598707 | 1.4741 | 0.0199 |
| Fit the shared expert on 16 workers to make room for a fourth routed pipeline | 6941372 | 6903103 | 0 | 11263 | 6952635 | 3.5179 | 0.0323 |
| Time exact signed-word sampling on the faster B16 trajectory | 3311352 | 3296008 | 0 | 6210 | 3317562 | 1.6896 | 0.0229 |
| Enable short prompt windows and validate dynamic panel selection | 4068231 | 4051737 | 0 | 6524 | 4074755 | 2.0136 | 0.0205 |
| Model and test repeated weight reuse within streamed expert windows | 5584453 | 5562389 | 0 | 5777 | 5590230 | 2.6325 | 0.0206 |
| Isolate the five multicast counters from the fabric sender | 7431631 | 7391676 | 0 | 8575 | 7440206 | 3.6193 | 0.0291 |
| Run both expert residual reads concurrently using sixteen freed workers | 6354010 | 6322742 | 0 | 8272 | 6362282 | 3.1101 | 0.0350 |
| Enable paired shared columns and filtered per-chip attention at four and eight users | 10913498 | 10825101 | 0 | 14329 | 10927827 | 5.6104 | 0.0423 |
| Distribute expert weight reads across both NoCs by lane | 3902769 | 3867432 | 0 | 9437 | 3912206 | 2.2071 | 0.0209 |
| Run 16 shortcut workers alongside the 16 paired projection workers for prompts of 512 or more | 2223289 | 2201449 | 0 | 6841 | 2230130 | 1.3289 | 0.0150 |
| Check a delayed multicast and local attention refinement at compressed long positions | 4498233 | 4470130 | 0 | 7397 | 4505630 | 2.3088 | 0.0175 |
| Reduce the B1 expert reader skew and check GDP weight overlap | 3125428 | 3084287 | 0 | 6242 | 3131670 | 1.8125 | 0.0220 |
| Check dispatch stalls after the B16 projection change and the B1 depth 12 control | 2285474 | 2235138 | 0 | 6131 | 2291605 | 1.5420 | 0.0201 |
| Pair prompt workers to reduce the difference between first and last expert groups | 3786674 | 3755355 | 0 | 8295 | 3794969 | 2.0845 | 0.0178 |
| Validate two sampling workers per core and 128-logit regions in resident B16 decode | 4153799 | 4117774 | 0 | 11010 | 4164809 | 2.3757 | 0.0238 |
| Enable opt-in device sampling of first tokens with request-specific min-p | 3675712 | 3656325 | 0 | 5392 | 3681104 | 1.8333 | 0.0115 |
| Reduce attention index wait with four-reader multicast groups | 2583131 | 2563729 | 0 | 4366 | 2587497 | 1.3553 | 0.0192 |
| Check four active GDP rows and match 128-token HTTP floor to recorded expert routes | 4926992 | 4902743 | 0 | 10107 | 4937099 | 2.5594 | 0.0361 |
| Overlap expert column reads with prompt matmuls | 1645467 | 1631515 | 0 | 3807 | 1649274 | 0.9165 | 0.0152 |
| Check full BF16 prompt layout with a larger dispatch buffer | 2046898 | 2036243 | 0 | 3759 | 2050657 | 1.0501 | 0.0166 |
| Prioritize gate workers and serve their shortcut from two independent L1 copies | 2416363 | 2398193 | 0 | 5737 | 2422100 | 1.3341 | 0.0148 |
| Align sparse attention cutoffs for groups sharing index data | 3150950 | 3123427 | 0 | 5335 | 3156285 | 1.6830 | 0.0236 |
| Use all 32 idle workers for the shortcut then the shared prompt projection | 4127189 | 4107216 | 0 | 5277 | 4132466 | 2.0138 | 0.0157 |
| Measure cutoff alignment in four-reader groups and audit terminal sampling | 4356488 | 4330846 | 0 | 6991 | 4363479 | 2.2171 | 0.0174 |
| Enable dual sampler with 128-value regions and pair HTTP prefill sampling against host control | 5711896 | 5687569 | 0 | 8236 | 5720132 | 2.7991 | 0.0248 |
| Stream attention tiles from paired readers and compare row maxima | 3597336 | 3580943 | 0 | 3503 | 3600839 | 1.7036 | 0.0095 |
| Combine B1 expert placement, deferred W2 and larger dispatch ring on fixed trajectories | 3267360 | 3251612 | 0 | 5786 | 3273146 | 1.6581 | 0.0165 |
| Activate the validated 12-block GDP input buffer for single-user decode | 5255373 | 5223926 | 0 | 5901 | 5261274 | 2.5772 | 0.0231 |
| Adopt B16 paired GDP reads and the verified 149 KiB configuration ring | 3341835 | 3323903 | 0 | 5182 | 3347017 | 1.6803 | 0.0209 |
| Recheck BFP8_B vocabulary projection with precise routing and unchanged BF16 GDP | 5839345 | 5810171 | 0 | 9370 | 5848715 | 2.9323 | 0.0347 |
| Stream 24- and 48-tile sections of the gate and latent input | 3700965 | 3687500 | 0 | 4061 | 3705026 | 1.7452 | 0.0143 |
| Split sparse selection over both reader processors and verify exact top-2048 behavior | 9541838 | 9398006 | 0 | 14410 | 9556248 | 5.4863 | 0.0435 |
| Combine single-user GDP readout and residual reuse and bound expert prompt work | 521637 | 514668 | 0 | 1444 | 523081 | 0.3194 | 0.0052 |
| Time both prompt attention projections and overlap the next input | 2459819 | 2427779 | 0 | 6881 | 2466700 | 1.5027 | 0.0177 |
| Use the validated single-stream reader and deferred GDP reads and test helper waves | 3995184 | 3955136 | 0 | 10745 | 4005929 | 2.3322 | 0.0316 |
| Overlap standard attention traffic and recurrent activation reads | 2566746 | 2542543 | 0 | 5254 | 2572000 | 1.4208 | 0.0141 |
| Release MoE W1 outputs behind the next one to three input gathers | 6305511 | 6256043 | 0 | 11740 | 6317251 | 3.3678 | 0.0279 |
| Diagnose invalid retention mode 2 and exercise tied parallel selection | 6870449 | 6785280 | 0 | 10443 | 6880892 | 3.8132 | 0.0358 |
| Trial short GDP readouts for sixteen users and bound more expert reuse | 2407447 | 2338424 | 0 | 5066 | 2412513 | 1.6902 | 0.0197 |
| Retain single-user residuals, activate compact readout and test shared prompt keys | 2358050 | 2327763 | 0 | 9720 | 2367770 | 1.5622 | 0.0139 |
| Check larger expert reuse buffers on all ranks, including peak L1 | 5428834 | 5377106 | 0 | 10874 | 5439708 | 2.9996 | 0.0320 |
| Qualify the BFP8 vocabulary with compressed KV, greedy HTTP and seeded sampling | 1952186 | 1934437 | 0 | 4929 | 1957115 | 1.1129 | 0.0220 |
| Time the first complete 1048576-token admission with compressed KV | 929746 | 923852 | 0 | 3314 | 933060 | 0.5493 | 0.0116 |
| Shorten the wait between router panels and the expert plan | 6503059 | 6454700 | 0 | 11231 | 6514290 | 3.4180 | 0.0290 |
| Verify faster B16 recurrence and compare shared input tiling with direct reads | 1988041 | 1977081 | 0 | 4628 | 1992669 | 1.0636 | 0.0122 |
| Verify B16 route stability and measure decode with the revised vocabulary | 817112 | 813568 | 0 | 2361 | 819473 | 0.4482 | 0.0057 |
| Measure two-row scan updates and restrict RMS statistics to the live column | 3810660 | 3764413 | 0 | 7218 | 3817878 | 2.1645 | 0.0160 |
| Run and profile the one-million-token prompt, check filter costs on B1 | 6585409 | 6535558 | 0 | 11881 | 6597290 | 3.4883 | 0.0320 |
| Measure layer-dependent DSA scaling and overlap both B16 state gates | 2782394 | 2770473 | 0 | 4481 | 2786875 | 1.3828 | 0.0208 |
| Prototype direct W2-to-W1 latent delivery in the grouped expert program | 4503233 | 4471153 | 0 | 10798 | 4514031 | 2.4770 | 0.0410 |
| Capture real layer projections and chronological keys to reproduce slow 1M attention | 10742320 | 10669891 | 0 | 15176 | 10757496 | 5.4544 | 0.0520 |
| Compare merged index-score histograms on heterogeneous keys and captured activations | 4503294 | 4449555 | 0 | 12562 | 4515856 | 2.7122 | 0.0400 |
| Make resident first-token sampling the serving default and re-time both batches | 3478985 | 3428715 | 0 | 7735 | 3486720 | 2.0830 | 0.0231 |
| Measure asynchronous expert handoff in fused prompt layers | 7428116 | 7368473 | 0 | 14770 | 7442886 | 4.0153 | 0.0411 |
| Check B1 64-worker index selection with row and column prefix sums | 6024761 | 5995272 | 0 | 10402 | 6035163 | 3.0501 | 0.0322 |
| Compare prefill scheduling for concurrent long prompts | 2694865 | 2676240 | 0 | 5025 | 2699890 | 1.4205 | 0.0199 |
| Stream multiple expert weights concurrently for one user | 2596746 | 2583040 | 0 | 3942 | 2600688 | 1.3005 | 0.0180 |
| Apply 112-row routing to large prompt buckets and prepare eight-layer matched attention replay | 2703207 | 2693278 | 0 | 2367 | 2705574 | 1.2514 | 0.0134 |
| Measure full prompt with parallel sparse index selection and two senders | 4561169 | 4541746 | 0 | 4135 | 4565304 | 2.1375 | 0.0231 |
| Enable deeper per-worker expert reuse at B16 and check recurrent state through 1M | 3587319 | 3574074 | 0 | 3528 | 3590847 | 1.6767 | 0.0179 |
| Separate router stalls from prompt plan construction at 512 and 2048 rows | 3088930 | 3066848 | 0 | 6500 | 3095430 | 1.6634 | 0.0238 |
| Correct multicast expert bank order after failed exact-output check | 2492029 | 2442214 | 0 | 2783 | 2494812 | 1.4867 | 0.0139 |
| Validate column-only GDP updates for short and partial windows | 3704704 | 3677437 | 0 | 7345 | 3712049 | 1.9829 | 0.0216 |
| Overlap GDP projection handoff and quantify router arithmetic cost | 2110340 | 2090059 | 0 | 4463 | 2114803 | 1.1768 | 0.0212 |
| Compare exact ten-way quotient sharing on B1 expert routes | 5930111 | 5887613 | 0 | 9229 | 5939340 | 3.0642 | 0.0360 |
| Check the production 16-user arena and document program boundaries | 3666764 | 3645521 | 0 | 5164 | 3671928 | 1.8347 | 0.0177 |
| Drain all expert handoff atomics after a stalled experimental trace | 4969327 | 4945493 | 0 | 8445 | 4977772 | 2.5067 | 0.0296 |
| Test earlier shared score thresholds with the same recordings | 4815892 | 4791148 | 0 | 5478 | 4821370 | 2.3335 | 0.0244 |
| Check launch documentation against current defaults and remove unused DRAM accessor | 5647238 | 5613926 | 0 | 9079 | 5656317 | 2.8752 | 0.0225 |
| Verify the B1 prefix exchange at ties, longer tables and the 2048 boundary | 7487660 | 7419771 | 0 | 14478 | 7502138 | 4.0901 | 0.0460 |
| Qualify single-user decode combinations and profile expert prefill at 32K | 2492381 | 2464566 | 0 | 5483 | 2497864 | 1.4277 | 0.0171 |
| Recheck unequal expert assignment with current shared projection, prepare global index compaction | 6137060 | 6064418 | 0 | 14280 | 6151340 | 3.5781 | 0.0380 |
| Specialize the prompt expert activation for positive finite inputs | 2887540 | 2863915 | 0 | 6609 | 2894149 | 1.5989 | 0.0195 |
| Stress served cache eviction and explicit logprob requests | 7544479 | 7487227 | 0 | 13256 | 7557735 | 3.9831 | 0.0356 |
| Apply globally shared index cutoff and GDP projection schedule, split expert projection traffic | 6695092 | 6658943 | 0 | 12657 | 6707749 | 3.4590 | 0.0291 |
| Compare local KV staging for short-prompt attention and verify router arithmetic | 3419730 | 3392261 | 0 | 5991 | 3425721 | 1.8163 | 0.0155 |
| Shorten the exact top-ten expert scan, review FP32 at evaluation capacity | 8135927 | 8014884 | 0 | 13480 | 8149407 | 4.7135 | 0.0457 |
| Measure half-height attention tiles and B16 expert credit depth | 6530907 | 6455869 | 0 | 11723 | 6542630 | 3.6516 | 0.0286 |
| Profile B1 router and expert stalls with the updated head | 4224847 | 4185180 | 0 | 10607 | 4235454 | 2.4157 | 0.0191 |
| Test direct GDP W1 handoff, bound larger prompt chunks | 8989947 | 8887215 | 0 | 16212 | 9006159 | 5.0252 | 0.0372 |
| Build T4096 expert prefill, test GDP and long sparse schedules | 10547746 | 10471374 | 0 | 18658 | 10566404 | 5.5458 | 0.0389 |
| Repair resumed generated history and implement large expert chunk | 11419834 | 11364547 | 0 | 23787 | 11443621 | 5.9396 | 0.0468 |
| Validate streamed 4096-row expert layers, replay evicted generations | 8844992 | 8777895 | 0 | 11365 | 8856357 | 4.5025 | 0.0318 |
| Qualify B16 preemption and B1 combined weight and quotient timing | 4687906 | 4617742 | 0 | 12057 | 4699963 | 2.8907 | 0.0322 |
| Long DSA multicast completion and GPQA regression | 6557750 | 6437157 | 0 | 16490 | 6574240 | 4.1992 | 0.0436 |
| Stagger gate and latent reads within a ready panel | 3057725 | 3024505 | 0 | 9377 | 3067102 | 1.8506 | 0.0251 |
| Long DSA intermediate cutoff and GPQA qualification | 5212895 | 5156694 | 0 | 13072 | 5225967 | 3.0352 | 0.0312 |
| Capture active expert unions during concurrent HTTP decode | 9334960 | 9276504 | 0 | 18240 | 9353200 | 4.9078 | 0.0531 |
| Guard resumed prefix hits and seeded companion requests | 5611354 | 5584106 | 0 | 9394 | 5620748 | 2.8274 | 0.0295 |
| Test compact sparse merge and B1 rank scheduling | 1755051 | 1745523 | 0 | 1420 | 1756471 | 0.8312 | 0.0143 |
| Port exact top ten selection to prompt and concurrent decode | 2993288 | 2971742 | 0 | 6870 | 3000158 | 1.6359 | 0.0462 |
| Use shortcut workers to stream tiled expert inputs | 15314662 | 15260268 | 0 | 15458 | 15330120 | 7.1576 | 0.0779 |
| Compare lossless expert expansion and consolidate checkpoint evidence | 6844362 | 6813209 | 0 | 6418 | 6850780 | 3.2312 | 0.0332 |
| Adopt the exact B1 route and sparse scan schedule | 6690904 | 6571028 | 0 | 11390 | 6702294 | 4.0430 | 0.0636 |
| Reduce fused MoE decision broadcast latency | 3338000 | 3267865 | 0 | 9611 | 3347611 | 2.2527 | 0.0368 |
| Fix explicit token logprobs and repeated parser construction | 4538023 | 4474484 | 0 | 7708 | 4545731 | 2.6064 | 0.0248 |
| Qualify gate distribution at physical 4096 and profile expert tails | 6518626 | 6463079 | 0 | 13301 | 6531927 | 3.5616 | 0.0346 |
| Connect 4096-row compact expert planner and baseline it | 2212329 | 2200776 | 0 | 2093 | 2214422 | 1.0565 | 0.0093 |
| Overlap 32 or 64 row residual processing with expansion | 6746559 | 6689944 | 0 | 14755 | 6761314 | 3.7191 | 0.0381 |
| Verify explicit ID scores on opted-in host path and SWE score audit | 3165722 | 3142219 | 0 | 5900 | 3171622 | 1.6809 | 0.0136 |
| Build contiguous 4096-token per-layer fp32 checks | 6039453 | 6002986 | 0 | 8321 | 6047774 | 3.0258 | 0.0246 |
| Measure paired GDP convolutions and bound padded expert traffic | 4838994 | 4809435 | 0 | 7185 | 4846179 | 2.4476 | 0.0262 |
| Prototype removal of padded-lane expert traffic | 6908941 | 6872024 | 0 | 8262 | 6917203 | 3.3746 | 0.0539 |
| Reuse gate input storage for the B16 expert cache | 6070166 | 6039219 | 0 | 7844 | 6078010 | 2.9770 | 0.0420 |
| Fit 4096 fused prompts under the persistent L1 allocation | 5926821 | 5906111 | 0 | 7394 | 5934215 | 2.8239 | 0.0272 |
| Measure real prompt occupancy and savings from weight reuse | 2292168 | 2278662 | 0 | 3651 | 2295819 | 1.1656 | 0.0286 |
| Stage the shared expert input once per prompt panel | 6077740 | 6031274 | 0 | 8125 | 6085865 | 3.1092 | 0.0611 |
| Evaluate lossless MXFP4 orientation against existing precision | 1200633 | 1162117 | 0 | 3430 | 1204063 | 0.9102 | 0.0302 |
| Overlap the second shared projection with the first during prefill | 1504952 | 1490514 | 0 | 3770 | 1508722 | 0.8625 | 0.0264 |
| Repair the 4096-row buffer descriptor and verify L1 placement | 1636980 | 1625157 | 0 | 2039 | 1639019 | 0.8262 | 0.0185 |
| Integrate local KV reads and release shared rows at 64 | 1367777 | 1353561 | 0 | 2823 | 1370600 | 0.7681 | 0.0258 |
| Overlap final expert stores with W2 gathers | 5449602 | 5420737 | 0 | 5105 | 5454707 | 2.6034 | 0.0249 |
| Check GDP mixed precision against corrected fp32 path and bound sparse multicast traffic | 4413010 | 4389431 | 0 | 7391 | 4420401 | 2.2400 | 0.0362 |
| Check the inactive route shortcut at 5, 8, 9, 12 and 16 served users | 5217591 | 5193789 | 0 | 6539 | 5224130 | 2.5295 | 0.0220 |
| Validate a larger expert cache against all B16 routes | 1681710 | 1672770 | 0 | 1951 | 1683661 | 0.8187 | 0.0081 |
| Screen eight consecutive sparse attention candidates and measure cache admission room | 5088807 | 5066013 | 0 | 8744 | 5097551 | 2.5585 | 0.0248 |
| Validate 4096-row fused prompt through all layers | 905659 | 901915 | 0 | 2043 | 907702 | 0.4724 | 0.0222 |
| Reuse all retired stripes and evict the farthest next use | 3317906 | 3304287 | 0 | 5116 | 3323022 | 1.6353 | 0.0323 |
| Pipeline routed expert sums using alternate input and result slots | 1623576 | 1617956 | 0 | 1436 | 1625012 | 0.7496 | 0.0118 |
| Fix the shared staging panel name collision and rerun the exact checks | 4249283 | 4234024 | 0 | 3072 | 4252355 | 1.9386 | 0.0147 |
| Refresh per-stage prompt floors, numeric evidence and cost ledger | 1602412 | 1588387 | 0 | 1853 | 1604265 | 0.8217 | 0.0102 |
| Reprice earlier shared expert startup after halving the number of readers | 3305134 | 3247073 | 0 | 4207 | 3309341 | 1.9316 | 0.0274 |
| Pack each 96-channel shared output as one row transfer | 2607446 | 2591668 | 0 | 3977 | 2611423 | 1.3220 | 0.0139 |
| Promote per-bank expert selection broadcast and check packed shared outputs | 2839950 | 2819372 | 0 | 6452 | 2846402 | 1.5505 | 0.0235 |
| Record the shortcut and parallel W2 timestamps on the workers that execute them | 4493469 | 4471344 | 0 | 5232 | 4498701 | 2.1748 | 0.0244 |
| Compare packing short prompts into a 2048-row trace with serial and four-prompt traces | 2031807 | 2013937 | 0 | 3817 | 2035624 | 1.1012 | 0.0143 |
| Exercise both SWE tasks through the shared cache on the long-eval service geometry | 2738230 | 2720067 | 0 | 3880 | 2742110 | 1.3885 | 0.0184 |
| Attribute scatter completion to the last of all routed lanes and rebalance after W2 overlap | 6092295 | 6040155 | 0 | 8859 | 6101154 | 3.1875 | 0.0330 |
| Adopt larger B16 stripe cache and vary the B1 shared projection release | 8299530 | 8232415 | 0 | 9752 | 8309282 | 4.2200 | 0.0266 |
| Fit the independent 4096-row profiling traces, test parallel vocabulary readout | 3164937 | 3144728 | 0 | 3960 | 3168897 | 1.5780 | 0.0104 |
| Profile both KV formats with 4096-row prompts and recheck fp32 at the BF16 capacity boundary | 3199342 | 3184949 | 0 | 5087 | 3204429 | 1.5926 | 0.0137 |
| Validate farthest-use cache eviction on the full B16 route stream | 4862557 | 4793215 | 0 | 9832 | 4872389 | 2.8653 | 0.0392 |
| Check attention projection overlap and real shared activation staging | 1465058 | 1440638 | 0 | 5871 | 1470929 | 1.0065 | 0.0153 |
| Overlap residual reads with normalization at full prompt size | 5391415 | 5309455 | 0 | 15765 | 5407180 | 3.4101 | 0.0421 |
| Correct the three-tile experiment at the W1 to W2 transition | 2673006 | 2646511 | 0 | 8043 | 2681049 | 1.5923 | 0.0286 |
| Measure served sixteen-way prefill and audit SWE short | 3169841 | 3149924 | 0 | 5528 | 3175369 | 1.6404 | 0.0203 |
| Measure per-bank expert weight starvation across both projections | 5915411 | 5869427 | 0 | 14762 | 5930173 | 3.3061 | 0.0376 |
| Split a single expert weight stream across the two NoCs | 4285296 | 4255914 | 0 | 7283 | 4292579 | 2.2287 | 0.0199 |
| Check simultaneous short and long teacher rows across slots | 3193449 | 3170258 | 0 | 9646 | 3203095 | 1.8395 | 0.0244 |
| Audit the two SWE short task trajectories and patches | 4235335 | 4218298 | 0 | 5489 | 4240824 | 2.0432 | 0.0187 |
| Check the eight-prompt trace and attention on captured keys | 7273742 | 7241735 | 0 | 8793 | 7282535 | 3.5045 | 0.0409 |
| Tie scored replies to served time, host sampling and retrieved-fix audits | 2557623 | 2516312 | 0 | 4633 | 2562256 | 1.5223 | 0.0203 |
| Compare active request padding across five served batch sizes | 3324889 | 3259507 | 0 | 5257 | 3330146 | 2.0371 | 0.0216 |
| Relocate the high-latency expert readers on banks 1, 3 and 6 | 7304271 | 7209955 | 0 | 13763 | 7318034 | 4.1890 | 0.0443 |
| Isolate inactive MoE math and first recurrent projection waits | 5419088 | 5390909 | 0 | 8183 | 5427271 | 2.7091 | 0.0299 |
| Queue a timed full million-token cold prompt and synchronized replay | 4597006 | 4560164 | 0 | 5329 | 4602335 | 2.3320 | 0.0225 |
| Measure served 4096-row chunks under the BF16 cache profile | 4474734 | 4443219 | 0 | 6912 | 4481646 | 2.3059 | 0.0175 |
| Validate expert-cache speed and re-score both KV profiles by position | 8475091 | 8403937 | 0 | 15999 | 8491090 | 4.5708 | 0.0563 |
| Combine staged shared expert and overlapped input with reader balance at T4096 | 1809426 | 1775103 | 0 | 3743 | 1813169 | 1.1343 | 0.0208 |
| Enable shared staging and pipelined normalization on large prompt buckets | 8296196 | 8174566 | 0 | 18319 | 8314515 | 4.9756 | 0.0392 |
| Stream shared output to fabric in four blocks while routed expansion runs | 8288876 | 8218737 | 0 | 17830 | 8306706 | 4.5618 | 0.0527 |
| Locate the first per-layer divergence at high-KL positions on the short teacher | 2046083 | 2033834 | 0 | 2578 | 2048661 | 1.0146 | 0.0155 |
| Verify 4096-row traces with 16 simultaneous prompts and farthest-use eviction | 6175252 | 6081467 | 0 | 12235 | 6187487 | 3.6723 | 0.0399 |
| Enable inactive slot masking and compare relocated prompt readers | 5402734 | 5362220 | 0 | 6063 | 5408797 | 2.7115 | 0.0197 |
| Promote validated long-context attention and batched vocabulary projection | 2964723 | 2928894 | 0 | 5358 | 2970081 | 1.6725 | 0.0128 |
| Measure omitted inactive expert products with matched HTTP launches | 12952425 | 12872975 | 0 | 20415 | 12972840 | 6.6014 | 0.0460 |
| Overlap retained residuals with single-token expert routing | 8803423 | 8751283 | 0 | 12416 | 8815839 | 4.4143 | 0.0283 |
| Reduce shared expert in DST while waiting for routed expansion | 5411802 | 5369834 | 0 | 7466 | 5419268 | 2.7823 | 0.0208 |
| Release routed expansions every 64 rows at T4096 and test paired attention readers | 5652805 | 5582353 | 0 | 12852 | 5665657 | 3.3106 | 0.0265 |
| Separate BRISC and unpack ownership of shared tiler credits | 2551818 | 2522378 | 0 | 3991 | 2555809 | 1.4041 | 0.0089 |
| Test overlapping activation fetches and two-link prompt embedding | 3787358 | 3752162 | 0 | 6298 | 3793656 | 2.0344 | 0.0124 |
| Verify HTTP floors and inspect shared-tiler watchdog | 3907465 | 3883732 | 0 | 4479 | 3911944 | 1.9225 | 0.0114 |
| Overlap index scoring with completion of the attention projection | 7658687 | 7616815 | 0 | 11302 | 7669989 | 3.8338 | 0.0242 |
| Reduce attention output read barriers and cross-check served floor inputs | 3706185 | 3694203 | 0 | 4376 | 3710561 | 1.7486 | 0.0109 |
| Reconstruct served tier, prompt unions, and first-token and decode floors | 15281255 | 15177351 | 0 | 20966 | 15302221 | 7.7408 | 0.0744 |
| Measure T4096 mover and per-head release timing | 4004174 | 3960123 | 0 | 5029 | 4009203 | 2.1376 | 0.0269 |
| Cold million-token prompt and T4096 expert reuse bounds | 5050203 | 4996489 | 0 | 11823 | 5062026 | 2.9012 | 0.0587 |
| Overlap shared W1 input transfers and dual-column projection | 2884544 | 2806748 | 0 | 7883 | 2892427 | 2.0604 | 0.0354 |
| Study 1M compact prefill KV and staging costs | 5770969 | 5704028 | 0 | 8791 | 5779760 | 3.1688 | 0.0330 |
| Fit 4096-token prompt traces at million-token capacity | 1745106 | 1733876 | 0 | 2963 | 1748069 | 0.9019 | 0.0081 |
| Analyze sparse KV gather, TP return and output projection | 3957862 | 3920367 | 0 | 9788 | 3967650 | 2.2596 | 0.0272 |
| Compare one and two TP senders on real long attention windows | 4359627 | 4337364 | 0 | 5116 | 4364743 | 2.1177 | 0.0153 |
| Repair fast tilize dual-producer credits and bound compressed conversion savings | 2165071 | 2153915 | 0 | 3737 | 2168808 | 1.1003 | 0.0116 |
| Test clipped histogram cutoff and T1024 suffix | 3162303 | 3141088 | 0 | 6572 | 3168875 | 1.6890 | 0.0154 |
| Compare BF16 tilizers after compact KV expansion | 1969038 | 1958617 | 0 | 2493 | 1971531 | 0.9665 | 0.0136 |
| Check million-token stage profile and suffix DRAM bounds | 2565272 | 2528115 | 0 | 4512 | 2569784 | 1.4890 | 0.0163 |
| Check server parameter suite and reconcile long-prompt bottlenecks | 3700876 | 3659529 | 0 | 6304 | 3707180 | 2.0467 | 0.0217 |
| Stage T1024 prefix replay and paired index matmul | 2441771 | 2414679 | 0 | 5534 | 2447305 | 1.4040 | 0.0163 |
| Verify API failure classes against response IDs and independent controls | 11316537 | 11233297 | 0 | 23788 | 11340325 | 6.1108 | 0.0687 |
| Bound exact two-format expert reads and validate CPU reconstruction | 13020261 | 12953028 | 0 | 20821 | 13041082 | 6.5519 | 0.0659 |
| Build a traced 56-worker dual-format expert probe | 7735627 | 7661060 | 0 | 10510 | 7746137 | 4.0814 | 0.0832 |
| Check exact HTTP IDs under skip-inactive routing | 2179257 | 2156958 | 0 | 3697 | 2182954 | 1.1891 | 0.0095 |
| Measure BFP4 plus BFP2 on 56 workers | 5472956 | 5438531 | 0 | 7031 | 5479987 | 2.7321 | 0.0196 |
| Bound routes and padded expert tile costs for 4096-row prompts | 3198721 | 3155592 | 0 | 8516 | 3207237 | 1.9479 | 0.0291 |
| Distribute early B16 state reads and isolate congested prompt banks | 1815064 | 1803354 | 0 | 2576 | 1817640 | 0.9181 | 0.0133 |
| Profile individual DRAM reader swaps in the fused MoE layer | 1255100 | 1245945 | 0 | 3596 | 1258696 | 0.7155 | 0.0082 |
| Attribute expert cutoff changes to residual, normalization or gate errors | 7492380 | 7439878 | 0 | 8962 | 7501342 | 3.7544 | 0.0388 |
| Adopt the verified short-context attention schedule and confirm served logits | 1650535 | 1642035 | 0 | 2403 | 1652938 | 0.8209 | 0.0089 |
| Trace per-bank B1 work and verify post-change accuracy | 3476728 | 3456993 | 0 | 4530 | 3481258 | 1.7219 | 0.0205 |
| Bound accuracy impact of lower-bandwidth shared weights using fp32 layer inputs | 1881976 | 1871453 | 0 | 3550 | 1885526 | 0.9748 | 0.0203 |
| Validate four-piece W1 and packed shared output on 4K and 32K prompts | 2011361 | 2003157 | 0 | 2165 | 2013526 | 0.9535 | 0.0121 |
| Pair 1M seeded decode controls with exact route checks | 6400086 | 6375162 | 0 | 4804 | 6404890 | 2.9416 | 0.0262 |
| Emulate BFP8_B shared projections on the served accuracy path | 4944878 | 4913087 | 0 | 9001 | 4953879 | 2.5796 | 0.0365 |
| Reduce exact top-ten selection work on the B1 coordinator | 5497546 | 5471345 | 0 | 7382 | 5504928 | 2.6934 | 0.0293 |
| Bound the Q8 index scan with resident keys on each chip | 4978931 | 4959082 | 0 | 7234 | 4986165 | 2.4318 | 0.0266 |
| Profile real 811008-token attention captures across all 384 score workers | 1671274 | 1661549 | 0 | 1672 | 1672946 | 0.8093 | 0.0208 |
| Bound early exact cutoffs from disjoint page samples on captured 811K scores | 8315624 | 8229185 | 0 | 12367 | 8327991 | 4.4779 | 0.0457 |
| Test exact 12288-key threshold sample before the long index scan | 5955339 | 5876182 | 0 | 11151 | 5966490 | 3.4298 | 0.0675 |
| Stream key reads across attention partitions | 2715584 | 2649274 | 0 | 6446 | 2722030 | 1.8480 | 0.0298 |
| Validate early residual reduction on complete B1 decode | 1750172 | 1733960 | 0 | 2394 | 1752566 | 0.9190 | 0.0091 |
| Guarantee replacement candidates under pilot selection | 2007745 | 1979598 | 0 | 6807 | 2014552 | 1.2893 | 0.0292 |
| Enable skipping masked expert products after paired HTTP checks | 2051688 | 2034783 | 0 | 3041 | 2054729 | 1.0708 | 0.0133 |
| Compare split exact expert operands against the production B1 layer | 9895104 | 9806015 | 0 | 22838 | 9917942 | 5.5486 | 0.0543 |
| Test split operands and weight cache reuse at batch 16 | 6986532 | 6890182 | 0 | 14145 | 7000677 | 4.0927 | 0.0359 |
| Measure bitmap ordering on natural long-context selections | 2136659 | 2117318 | 0 | 6504 | 2143163 | 1.2618 | 0.0143 |
| Track required expert bytes from the instantiated model | 4167069 | 4136209 | 0 | 10051 | 4177120 | 2.3034 | 0.0270 |
| Fuse DSA score mixing and rejection bounds on SFPU | 4673328 | 4640387 | 0 | 8918 | 4682246 | 2.4764 | 0.0260 |
| Compare split expert operands across five prompt buckets | 3067320 | 3051746 | 0 | 3577 | 3070897 | 1.4884 | 0.0107 |
| Split B1 expert ranking over both router data movers | 10733224 | 10673380 | 0 | 12059 | 10745283 | 5.2305 | 0.0661 |
| Shorten local top-k compaction on overloaded Q8 shards | 4864502 | 4795831 | 0 | 7018 | 4871520 | 2.7484 | 0.0467 |
| Verify paired compact KV conversion in full attention windows | 450324 | 449352 | 0 | 478 | 450802 | 0.2066 | 0.0062 |
| Estimate the impact of cutoff sampling and histogram precision on real critical shards | 3310446 | 3284119 | 0 | 9019 | 3319465 | 1.8850 | 0.0265 |
| Measure larger causal samples for the 1M selector | 6431268 | 6388598 | 0 | 8782 | 6440050 | 3.2481 | 0.0276 |
| Bound an exact two-pass index scan using stored page maxima | 6990868 | 6910592 | 0 | 14130 | 7004998 | 3.9716 | 0.0540 |
| Compare tiled tagged decoding and larger causal pilots | 1096020 | 1076451 | 0 | 2877 | 1098897 | 0.7022 | 0.0150 |
| Combine score blending with screening and enable integrated pilot checks | 1073540 | 1051255 | 0 | 3755 | 1077295 | 0.7490 | 0.0172 |
| Integrate split expert decode, prefill and accuracy probes | 2083570 | 2055374 | 0 | 6101 | 2089671 | 1.2918 | 0.0294 |
| Measure BFP8_B shared W1 on the active decode path | 2522237 | 2498000 | 0 | 6587 | 2528824 | 1.4566 | 0.0196 |
| Remove redundant split expert math initialization and measure per-role stalls | 12735259 | 12630524 | 0 | 20953 | 12756212 | 6.7282 | 0.0544 |
| Fuse the exact shortcut mix in the prompt SFPU | 3410041 | 3391274 | 0 | 6636 | 3416677 | 1.7721 | 0.0162 |
| Select verified long decode and evaluate B16 GDP handoff | 3887405 | 3869490 | 0 | 6133 | 3893538 | 1.9364 | 0.0147 |
| Check extended bitmap layout on near-limit and tied rows | 3426321 | 3409430 | 0 | 3463 | 3429784 | 1.6374 | 0.0135 |
| Model initial cutoffs from larger disjoint tail samples | 1546752 | 1537831 | 0 | 3435 | 1550187 | 0.8239 | 0.0078 |
| Compare compatible split routing and B16 gather groups | 6402692 | 6361680 | 0 | 7097 | 6409789 | 3.1566 | 0.0196 |
| Stream pilot scores into paired halfword histograms | 6956826 | 6917478 | 0 | 12263 | 6969089 | 3.5723 | 0.0303 |
| Separate critical scan and merge counters from host readback | 3108817 | 3094916 | 0 | 6138 | 3114955 | 1.5947 | 0.0131 |
| Combine pilot, compaction, score and compact transfer improvements | 2383728 | 2376108 | 0 | 2058 | 2385786 | 1.0937 | 0.0091 |
| Group DSA publications and distribute the last projection | 5603916 | 5578807 | 0 | 6197 | 5610113 | 2.6803 | 0.0299 |
| Bound BFP8_B index cache accuracy and safe rescore volume | 4996310 | 4974384 | 0 | 5456 | 5001766 | 2.3834 | 0.0216 |
| Price exact rescoring on the slowest index workers | 4946669 | 4922701 | 0 | 8082 | 4954751 | 2.4841 | 0.0311 |
| Integrate and verify BFP8_B shared W1 at B1 | 8708523 | 8638266 | 0 | 11065 | 8719588 | 4.4600 | 0.0548 |
| Preserve separately rounded shortcut products and isolate each pass | 3169866 | 3141720 | 0 | 3327 | 3173193 | 1.6149 | 0.0132 |
| Trace delayed state writes across B16 and isolate split-weight bottlenecks | 5981188 | 5915357 | 0 | 10723 | 5991911 | 3.3217 | 0.0461 |
| Overlap adjacent prompt output and input projections | 987447 | 917265 | 0 | 3252 | 990699 | 1.0584 | 0.0167 |
| Exact two-phase split expert contraction and bisected gate | 4188941 | 4129275 | 0 | 14723 | 4203664 | 2.7180 | 0.0337 |
| Qualify split expert prompt on source-only format changes | 1738982 | 1708380 | 0 | 4346 | 1743328 | 1.1020 | 0.0104 |
| Check paired batch-16 triangular solves on live and inactive lanes | 5001242 | 4953632 | 0 | 10914 | 5012156 | 2.7989 | 0.0238 |
| Test two-pass arithmetic on exact BFP8 input groups | 2454985 | 2432202 | 0 | 6080 | 2461065 | 1.3983 | 0.0099 |
| Separate batched GDP recurrence and W1 reads across NoCs | 5330772 | 5283628 | 0 | 10910 | 5341682 | 2.9270 | 0.0251 |
| Balance B1 DSA projection read queues across the eight banks | 2975797 | 2951365 | 0 | 7153 | 2982950 | 1.6621 | 0.0103 |
| Retain disjoint recent-key counts across long attention checkpoints | 3317011 | 3291420 | 0 | 5769 | 3322780 | 1.7521 | 0.0136 |
| Release early K blocks to batched GDP while broadcasting the tail | 3167267 | 3142082 | 0 | 5901 | 3173168 | 1.6944 | 0.0184 |
| Pair validity checks and desynchronize B1 radix sends | 3751055 | 3723717 | 0 | 8821 | 3759876 | 2.0610 | 0.0214 |
| Enable delayed B16 GDP state writes after 716800 identical route IDs | 3808772 | 3782376 | 0 | 7712 | 3816484 | 2.0326 | 0.0215 |
| Model expert weight reuse at 4096 rows under ordered delivery deadlines | 3512666 | 3459383 | 0 | 5514 | 3518180 | 2.0306 | 0.0211 |
| Split short-table attention suffix selection across both movers | 2318018 | 2301627 | 0 | 6338 | 2324356 | 1.3053 | 0.0163 |
| Measure T4096 expert bandwidth exposure and stalls with 4096-row fp32 trajectories | 5701580 | 5651554 | 0 | 9398 | 5710978 | 3.0367 | 0.0232 |
| Test idle burst admission for concurrent short prompts | 2304064 | 2276818 | 0 | 3615 | 2307679 | 1.2733 | 0.0094 |
| Check split expert accuracy and whole-model B16 and B1 traces | 7867083 | 7793938 | 0 | 15438 | 7882521 | 4.3203 | 0.0305 |
| Check mixed GDP bandwidth with protected value channels and precision of native W1 in compact KV | 3014556 | 2992409 | 0 | 3466 | 3018022 | 1.5128 | 0.0062 |
| Qualify paired B16 solves and ordered K with protected GDP at 4096 rows | 3365464 | 3346476 | 0 | 5967 | 3371431 | 1.7292 | 0.0158 |
| Distribute B1 attention probabilities using paired row reads | 3344733 | 3322617 | 0 | 7174 | 3351907 | 1.7929 | 0.0127 |
| Check protected B16 GDP with paired solves and low-reader pacing | 11979570 | 11919834 | 0 | 21249 | 12000819 | 6.0958 | 0.0396 |
| Overlap shared W2 and expansion reads with the preceding write | 3922964 | 3906991 | 0 | 4292 | 3927256 | 1.8623 | 0.0176 |
| Replay identical expert programs alongside both GDP modes in the same arena | 3546908 | 3535645 | 0 | 2995 | 3549903 | 1.6242 | 0.0104 |
| Validate ordered GDP prompt shadows on all 31 protected layers | 4273433 | 4232933 | 0 | 5364 | 4278797 | 2.2317 | 0.0404 |
| Enable long-table bitmap and recheck pilot carry | 1471418 | 1447975 | 0 | 2548 | 1473966 | 0.8687 | 0.0140 |
| Measure 64-row weighted and fabric releases on 4096-row prompts | 1590940 | 1539597 | 0 | 3834 | 1594774 | 1.1799 | 0.0244 |
| Measure component ceilings inside the 4096-row MoE program | 1783832 | 1760100 | 0 | 3589 | 1787421 | 1.0375 | 0.0109 |
| Check paired GDP modes and expert timing sensitivity | 9012374 | 8908323 | 0 | 16338 | 9028712 | 5.0493 | 0.0504 |
| Bound B16 expert rereads and scheduling slack from real routes | 4478858 | 4441689 | 0 | 8247 | 4487105 | 2.4039 | 0.0235 |
| Measure dual expert phase and activation cost at B16 | 2315871 | 2297378 | 0 | 4303 | 2320174 | 1.2390 | 0.0133 |
| Validate earlier pilot cutoffs and short suffix attention | 4643294 | 4616585 | 0 | 5918 | 4649212 | 2.2970 | 0.0175 |
| Hoist W1 arithmetic setup out of the 160-expert loop | 4461432 | 4432055 | 0 | 6805 | 4468237 | 2.2800 | 0.0245 |
| Control B1 expert reader virtual channels independently of prior layers | 4616391 | 4591318 | 0 | 6052 | 4622443 | 2.2792 | 0.0202 |
| Run shared W1 precision with real server and matching floors | 3983574 | 3963227 | 0 | 6146 | 3989720 | 1.9939 | 0.0261 |
| Check paired attention transfer and depth at short and million-token positions | 2315461 | 2300245 | 0 | 4423 | 2319884 | 1.2187 | 0.0081 |
| Transfer shared W1 natively on batched decode | 6167060 | 6133514 | 0 | 6972 | 6174032 | 3.0007 | 0.0211 |
| Measure GDP predecessor effects on identical MoE binaries and weights | 8325824 | 8290207 | 0 | 10742 | 8336566 | 4.0307 | 0.0267 |
| Test channel inheritance on recurrent readers and integrated paired DSA windows | 7031471 | 6997879 | 0 | 7031 | 7038502 | 3.3491 | 0.0251 |
| Enable split expert ranking on BF16 W1 and verify HTTP timing | 4033791 | 4009440 | 0 | 5342 | 4039133 | 2.0123 | 0.0200 |
| Reserve the fabric connection semaphores for early reductions | 5308738 | 5192047 | 0 | 8596 | 5317334 | 3.3542 | 0.0261 |
| Use full-program stalls to bound 4096-row expert reuse | 4043749 | 4010160 | 0 | 11366 | 4055115 | 2.3274 | 0.0182 |
| Simulate two-slot expert weight reuse with bounded reordering | 7054141 | 6966647 | 0 | 11840 | 7065981 | 3.9602 | 0.0289 |
| Prototype alternating weight slot reuse at 4096 rows | 3441985 | 3416047 | 0 | 9222 | 3451207 | 1.9428 | 0.0183 |
| Verify fused slot reuse on real routed 4096-row activations | 7439046 | 7368485 | 0 | 10501 | 7449547 | 3.9319 | 0.0664 |
| Validate paired GDP solves through vLLM at batch 16 | 2546470 | 2507268 | 0 | 5261 | 2551731 | 1.5270 | 0.0226 |
| Measure expert weight channel assignment and split operand stalls | 4134086 | 4087150 | 0 | 9796 | 4143882 | 2.4022 | 0.0387 |
| Validate the B1 attention probability exchange with six projection buffers | 4256776 | 4222638 | 0 | 7655 | 4264431 | 2.2684 | 0.0305 |
| Combine explicit expert channel 1 with directed GDP projections | 10053499 | 9963546 | 0 | 15559 | 10069058 | 5.3274 | 0.0428 |
| Shorten the W2 row gather by batching transaction counts | 9909937 | 9846538 | 0 | 18324 | 9928261 | 5.1788 | 0.0375 |
| Compare native shared weights on concurrent HTTP and exact teacher replay | 8308930 | 8253881 | 0 | 12533 | 8321463 | 4.2433 | 0.0387 |
| Check independent recurrent state for sixteen packed prompts | 2117252 | 2075519 | 0 | 4066 | 2121318 | 1.3267 | 0.0144 |
| Profile million-token sparse decode in the complete trace | 9118521 | 9030902 | 0 | 16664 | 9135185 | 4.9799 | 0.0458 |
| Verify a fourth multicast buffer and quantify BF16 KV space at 1M | 2311246 | 2293800 | 0 | 4456 | 2315702 | 1.2353 | 0.0114 |
| Test full-precision KV at one million positions using split expert storage | 9200211 | 9119158 | 0 | 13500 | 9213711 | 4.8361 | 0.0571 |
| Bound chronological merge cost and validate sparse prompt blocking | 11192412 | 11078754 | 0 | 16874 | 11209286 | 6.0157 | 0.0492 |
| Compare even expert assignment and fixed read channel on split M32 prefill | 7621571 | 7559615 | 0 | 15445 | 7637016 | 4.1373 | 0.0371 |
| Validate split expert storage and packed TTFT on the vLLM path | 2446261 | 2431427 | 0 | 5339 | 2451600 | 1.3048 | 0.0114 |
| Combine B1 channel 2 with the selected weight and residual layouts | 3531675 | 3505139 | 0 | 3691 | 3535366 | 1.7620 | 0.0129 |
| Combine B1 channel assignment 2 with the selected weight and residual layouts | 1783855 | 1768226 | 0 | 4902 | 1788757 | 1.0284 | 0.0162 |
| Audit compressed KV and sparse projection traffic with bytewise cache checks | 3860639 | 3831068 | 0 | 6452 | 3867091 | 2.0271 | 0.0211 |
| Qualify combined mixed GDP, native shared W1 and split expert precision | 8430905 | 8387501 | 0 | 10631 | 8441536 | 4.1275 | 0.0246 |
| Overlap latent column assembly with W2 weight traffic | 15136657 | 15001373 | 0 | 25022 | 15161679 | 8.0837 | 0.0590 |
| Select B16 state traffic and B1 protected weight depth | 6031267 | 5983284 | 0 | 14248 | 6045515 | 3.3471 | 0.0300 |
| Test exact two-pass decode on BFP8_B input groups | 7104700 | 7013199 | 0 | 11757 | 7116457 | 4.0076 | 0.0362 |
| Reconcile checkpoint tables, gate accuracy and review packed prompt evidence | 4026029 | 3991347 | 0 | 7212 | 4033241 | 2.1625 | 0.0147 |
| Correct ragged serial observation and recheck segmented GDP | 5726398 | 5670534 | 0 | 6149 | 5732547 | 2.9611 | 0.0152 |
| Attribute the 1M DSA decode gap and compare ingress channels | 14556665 | 14471766 | 0 | 21801 | 14578466 | 7.3399 | 0.0513 |
| Measure bit-exact split weight upload and segmented prompt variants | 6073821 | 6022408 | 0 | 6612 | 6080433 | 3.0847 | 0.0501 |
| Integrate validated standard DSA schedules for cold and cached prompts | 2044063 | 2005975 | 0 | 3474 | 2047537 | 1.2461 | 0.0293 |
| Test reuse of both expert weight planes with even lane assignments | 1987444 | 1970619 | 0 | 4236 | 1991680 | 1.0923 | 0.0233 |
| Qualify long-context DSA in the full BF16 4096-row layout | 2946203 | 2911358 | 0 | 4423 | 2950626 | 1.6202 | 0.0391 |
| Overlap W2 routed output stores with weight streaming on the second RISC | 5672769 | 5641135 | 0 | 10805 | 5683574 | 2.9417 | 0.0389 |
| Verify ordinal index exchange in full decode and balance long attention reads | 4252471 | 4226528 | 0 | 4719 | 4257190 | 2.0869 | 0.0421 |
| Isolate DRAM address contention on the long decode index scan | 5585656 | 5517949 | 0 | 7779 | 5593435 | 3.0600 | 0.0515 |
| Apply long compact KV and BF16 W1 scheduling results | 702041 | 697581 | 0 | 2091 | 704132 | 0.3984 | 0.0070 |
| Localize agent-text KL regression from combined reductions | 11403152 | 11316107 | 0 | 16157 | 11419309 | 5.8691 | 0.0509 |
| Apply directed GDP and explicit expert VC to compatible prompt layouts | 8361337 | 8303899 | 0 | 14468 | 8375805 | 4.3598 | 0.0301 |
| Ensure paired HiFi4 and inherited-channel controls run before every new split diagnostic | 7751112 | 7701506 | 0 | 12644 | 7763756 | 3.9832 | 0.0263 |
| Select the validated six-buffer schedule for 16-row BF16 recurrence | 10800889 | 10737374 | 0 | 20993 | 10821882 | 5.6428 | 0.0393 |
| Bound first expert projection stalls and test high-precision alternatives for the activation | 17407668 | 17316816 | 0 | 29278 | 17436946 | 8.8247 | 0.0797 |
| Re-test shared W2 lookahead under even split routing and compare long decode NoC maps | 7381477 | 7303839 | 0 | 15565 | 7397042 | 4.1652 | 0.0545 |
| Isolate cached and host-staged split weight uploads after watchdog | 2732344 | 2710648 | 0 | 5976 | 2738320 | 1.4969 | 0.0138 |
| Test striped DSA key distribution on eight recorded layers and boundary windows | 6299039 | 6244823 | 0 | 8025 | 6307064 | 3.2527 | 0.0307 |
| Qualify a 256-row prompt bucket for 118 GPQA questions | 1002147 | 990238 | 0 | 1851 | 1003998 | 0.5654 | 0.0189 |
| Start shared W1 during 4096-row input normalization | 7718465 | 7570086 | 0 | 15769 | 7734234 | 4.8458 | 0.0676 |
| Prefetch B16 historical index keys during projection | 8564054 | 8506511 | 0 | 15228 | 8579282 | 4.4721 | 0.0468 |
| Qualify long-context attention defaults and earlier dense panel release | 9295168 | 9250586 | 0 | 13010 | 9308178 | 4.5773 | 0.0497 |
| Group attention QK and PV matmuls into ordered four-column loops | 8025820 | 7986959 | 0 | 11270 | 8037090 | 3.9565 | 0.0377 |
| Fuse residual gains with four-way summation at B1 | 4911469 | 4888567 | 0 | 9257 | 4920726 | 2.5089 | 0.0326 |
| Share tiled index keys across the six long-context prefill shards | 1330192 | 1324219 | 0 | 3191 | 1333383 | 0.7051 | 0.0108 |
| Coalesce each 32-key index page into 1–4 DRAM packets | 6934769 | 6886943 | 0 | 12909 | 6947678 | 3.6537 | 0.0370 |
| Reorder the full million-token page table with matched seeded KV | 9075076 | 9014343 | 0 | 16371 | 9091447 | 4.7464 | 0.0483 |
| Verify cache reuse under million-token page permutations | 1336319 | 1307077 | 0 | 4144 | 1340463 | 0.9225 | 0.0165 |
| Measure batched MoE W2 credit stalls across the two-plane stream | 1366893 | 1356282 | 0 | 2504 | 1369397 | 0.7276 | 0.0114 |
| Release the first W2 stripe after the first few experts | 6997231 | 6888516 | 0 | 12452 | 7009683 | 4.1232 | 0.0425 |
| Bound long-context score screening and expert sum throughput | 1852366 | 1825027 | 0 | 4018 | 1856384 | 1.1094 | 0.0150 |
| Strip redundant SFPU setup from ordered expert reduction | 9389218 | 9311325 | 0 | 13407 | 9402625 | 4.8840 | 0.0424 |
| Overlap single-user 32K history reads with projection | 2854452 | 2838821 | 0 | 4978 | 2859430 | 1.4597 | 0.0122 |
| Pair single-plane input-group runs on the full B16 model | 2310383 | 2295066 | 0 | 3600 | 2313983 | 1.1846 | 0.0157 |
| Measure sparse attention projection and QK/PV costs | 3256949 | 3171912 | 0 | 6553 | 3263502 | 2.2112 | 0.0210 |
| Retain W2 in L1 while adjacent sparse-attention windows overlap | 4723359 | 4681961 | 0 | 10314 | 4733673 | 2.6165 | 0.0281 |
| Use LayerNorm spare memory to retain adjacent attention input stripes | 6808866 | 6751382 | 0 | 11913 | 6820779 | 3.6369 | 0.0326 |
| Serialize TP4 split expert buffers and check physical upload contents | 8691840 | 8638455 | 0 | 14170 | 8706010 | 4.4493 | 0.0270 |
| Qualify eight-row GDP transfers and refresh the served checkpoint | 9282515 | 9225698 | 0 | 13319 | 9295834 | 4.6776 | 0.0326 |
| Use 16 staging workers for an additional routed expert pipeline | 17808405 | 17593880 | 0 | 35939 | 17844344 | 10.1913 | 0.1170 |
| Repair row matmul compilation and audit fourth-lane L1 addresses | 5283581 | 5228292 | 0 | 9206 | 5292787 | 2.9019 | 0.0305 |
| Measure all four expert lanes and their shared buffer offsets | 4807337 | 4766926 | 0 | 9386 | 4816723 | 2.6055 | 0.0257 |
| Overlap latent normalization with the first half of expansion | 7901278 | 7845407 | 0 | 10160 | 7911438 | 3.9915 | 0.0369 |
| Prove the two rolling buffers and half-window dependencies safe under skew | 1894970 | 1878848 | 0 | 5102 | 1900072 | 1.0846 | 0.0124 |
| Check full 4096-row layer under skew, two-phase weights and overlapping normalization | 5622265 | 5574308 | 0 | 11038 | 5633303 | 3.0549 | 0.0295 |
| Reduce single-user DSA projection skew across 24 readers | 7672308 | 7621761 | 0 | 14116 | 7686424 | 4.0177 | 0.0363 |
| Qualify XOR page placement at full context and bound index scan batching | 6550395 | 6520954 | 0 | 10953 | 6561348 | 3.2820 | 0.0276 |
| Batch two or four index pages per read barrier at 1M | 10660121 | 10556117 | 0 | 17521 | 10677642 | 5.7553 | 0.0547 |
| Qualify protected shared W1 plus GDP on eight HTTP points | 4365543 | 4336930 | 0 | 6533 | 4372076 | 2.2250 | 0.0171 |
| Group shared neurons by scale to reduce rounding loss | 6847186 | 6770283 | 0 | 14489 | 6861675 | 3.9029 | 0.0525 |
| Minimize shared projection error per BFP8 block | 3752393 | 3717247 | 0 | 8632 | 3761025 | 2.1133 | 0.0326 |
| Verify launch and direct-generator precision settings | 1629610 | 1614973 | 0 | 2890 | 1632500 | 0.8787 | 0.0193 |
| Check norm-sorted shared W1 with the served teacher adapter | 4195006 | 4159210 | 0 | 4654 | 4199660 | 2.1362 | 0.0265 |
| Overlap shortcut projection with its next input tile | 2312399 | 2292707 | 0 | 5213 | 2317612 | 1.2831 | 0.0399 |
| Bound non-compute time in 16-user sparse attention | 6882895 | 6810142 | 0 | 16265 | 6899160 | 3.9567 | 0.0605 |
| Refresh measured checkpoints and reconcile trace configurations | 1623778 | 1611305 | 0 | 4049 | 1627827 | 0.9063 | 0.0136 |
| Estimate attainable cold prefill time at one million tokens | 10465345 | 10403955 | 0 | 14005 | 10479350 | 5.2129 | 0.0799 |
| Replay production service settings in generator benchmarks | 7528513 | 7488233 | 0 | 8038 | 7536551 | 3.6391 | 0.0658 |
| Reduce unpack overhead in B16 split expert projections | 3191377 | 3106834 | 0 | 7016 | 3198393 | 2.1997 | 0.0781 |
| Model expert prompt traffic and idle time by worker | 1444202 | 1416147 | 0 | 2332 | 1446534 | 0.8842 | 0.0234 |
| Eliminate untilization and retilization between shared projections | 2158704 | 2134290 | 0 | 5497 | 2164201 | 1.2689 | 0.0418 |
| Overlap expert collective sends with earlier W2 windows | 4916152 | 4883978 | 0 | 6805 | 4922957 | 2.4832 | 0.0502 |
| Reuse each activation across three or four split expert columns | 2547969 | 2533111 | 0 | 4305 | 2552274 | 1.3043 | 0.0329 |
| Bound concurrent short-prompt attention and vocabulary costs | 3085441 | 3055399 | 0 | 3844 | 3089285 | 1.6163 | 0.0320 |
| Group four cold attention segments in a 512-row projection | 4142998 | 4120189 | 0 | 7370 | 4150368 | 2.1253 | 0.0525 |
| Share one vocabulary weight read across packed prompt completions | 4133865 | 4096455 | 0 | 5377 | 4139242 | 2.1529 | 0.0677 |
| Measure protected split-expert decode and bound stripe unpack | 1062852 | 1029407 | 0 | 4359 | 1067211 | 0.8537 | 0.0377 |
| Match seeded decode benchmark to server weights and verify index prefetch | 722916 | 712378 | 0 | 2702 | 725618 | 0.4773 | 0.0304 |
| Bound long index scan by compute, traffic and selection | 1495898 | 1462742 | 0 | 2984 | 1498882 | 0.9697 | 0.0296 |
| Balance contiguous index shards above 512K on captured prompts | 1323346 | 1310504 | 0 | 3739 | 1327085 | 0.7765 | 0.0253 |
| Measure admission and interleaved decode during simultaneous long prompts | 2964546 | 2937015 | 0 | 5181 | 2969727 | 1.6023 | 0.0436 |
| Shorten final route group construction on full prompt panels | 3402482 | 3383186 | 0 | 4375 | 3406857 | 1.6826 | 0.0398 |
| Repair prefetch guard and retest exact B1 history pages | 1163140 | 1155325 | 0 | 1598 | 1164738 | 0.5886 | 0.0170 |
| Carry shared W1 norm ordering into served dual layouts and teacher checks | 3261311 | 3237224 | 0 | 4522 | 3265833 | 1.6685 | 0.0353 |
| Send lane-local plans to pipeline routed W2 within the same L1 budget | 3452226 | 3435443 | 0 | 5678 | 3457904 | 1.7356 | 0.0381 |
| Refresh the stage, HTTP and cost checkpoints from captured evidence | 14092036 | 13859010 | 0 | 17178 | 14109214 | 8.0949 | 0.0508 |
| Hide B16 histogram barriers and combine key lookahead with the KV pipeline | 4324485 | 4181556 | 0 | 17991 | 4342476 | 3.5357 | 0.0601 |
| B16 ordered score ingestion and tagged lane reconstruction | 1651384 | 1623573 | 0 | 6739 | 1658123 | 1.1415 | 0.0192 |
| Align offline warmup with the launch sampler and retry the million-token prompt | 2136931 | 2102073 | 0 | 10287 | 2147218 | 1.5312 | 0.0244 |
| Exercise batched expert unpack and packed DSA and vocabulary on the launcher | 4953666 | 4899814 | 0 | 16274 | 4969940 | 3.0417 | 0.0384 |
| Carry measured per-batch schedules into offline and HTTP workers | 6613254 | 6560585 | 0 | 13699 | 6626953 | 3.5935 | 0.0340 |
| Prefer already restored prompt snapshots for eviction under SWE pressure | 6232335 | 6146650 | 0 | 9804 | 6242139 | 3.5363 | 0.0441 |
| Replay larger multicast groups in the long-prompt indexer | 2975403 | 2949670 | 0 | 3390 | 2978793 | 1.5213 | 0.0324 |
| Overlap prompt W1 nonlinear activation with the next matrix product | 3489915 | 3468787 | 0 | 4865 | 3494780 | 1.7511 | 0.0382 |
| Compare memory schedules in one model load with route and logit checks | 3881886 | 3863346 | 0 | 6351 | 3888237 | 1.9477 | 0.0557 |
| Combine rolling GDP W2 and shorter recurrent SFPU operations at 4096 rows | 3754767 | 3738676 | 0 | 3385 | 3758152 | 1.7596 | 0.0335 |
| Overlap decode gate score handoff and activation packing on expert workers | 4237130 | 4211463 | 0 | 5692 | 4242822 | 2.1176 | 0.0812 |
| Fix route audit capacity during long interleaved serving | 663403 | 629832 | 0 | 3304 | 666707 | 0.6527 | 0.0291 |
| Balance and stripe long BF16 prefill, check pilot bins | 631526 | 613237 | 0 | 2204 | 633730 | 0.4798 | 0.0173 |
| Check protected shared W1 accuracy on split experts and BF16 KV | 269938 | 265793 | 0 | 1008 | 270946 | 0.1798 | 0.0067 |
| Forecast throughput and first-token tradeoffs for concurrent prompt bursts | 1689489 | 1675165 | 0 | 3881 | 1693370 | 0.9399 | 0.0200 |
| Compare the protected server with and without packed attention and split experts | 511500 | 500993 | 0 | 1334 | 512834 | 0.3378 | 0.0143 |
| Remove division from lane-local prompt route construction and overlap W1 reads | 365088 | 362363 | 0 | 1070 | 366158 | 0.2095 | 0.0084 |
| Attribute TTFT and decode overhead using exact expert unions on HTTP replay | 578542 | 570735 | 0 | 976 | 579518 | 0.3298 | 0.0142 |
| Bound the exposed B1 GDP tail and plan its next overlap experiment | 4370930 | 4305236 | 0 | 8163 | 4379093 | 2.5742 | 0.0615 |
| Compare prompt expert overlap across all 28 layers on the release weight layout | 1369314 | 1359596 | 0 | 3131 | 1372445 | 0.7468 | 0.0244 |
| Map cold BF16 million-token latency by context range and establish stage targets | 2200919 | 2183814 | 0 | 3482 | 2204401 | 1.1496 | 0.0275 |
| Capture native BF16 long attention during a synchronized prompt replay | 1180233 | 1173149 | 0 | 3138 | 1183371 | 0.6515 | 0.0201 |
| Check million-token stage timings, update measured floors and compare replay projections | 3749959 | 3733025 | 0 | 4021 | 3753980 | 1.7895 | 0.0303 |
| Allocate suffix snapshots before capture and rerun BF16 million-token replay | 3727303 | 3636159 | 0 | 4861 | 3732164 | 2.3781 | 0.0363 |
| Screen B16 attention choices against the unpack improvement and check precision candidates | 2996571 | 2952147 | 0 | 3881 | 3000452 | 1.6915 | 0.0166 |
| Reduce batched expert traffic on split weights and measure the remaining DRAM gap | 5596005 | 5474334 | 0 | 14277 | 5610282 | 3.7342 | 0.0667 |
| Overlap prompt MoE projection startup and expert routing | 6610687 | 6530970 | 0 | 14182 | 6624869 | 3.8174 | 0.0564 |
| Qualify the paired multicast ring with BF16 KV and live prompt traces | 4148100 | 4108794 | 0 | 10758 | 4158858 | 2.3883 | 0.0392 |
| Integrate the winning single-row schedule and compare B16 dispatches | 13606057 | 13523277 | 0 | 18843 | 13624900 | 6.8253 | 0.0775 |
| Repair the B16 tagged histogram completion barrier and diagnose the stalled trace | 5431437 | 5403198 | 0 | 9367 | 5440804 | 2.7619 | 0.0315 |
| Test exact mixed GDP projection reuse in padding columns | 6107949 | 6059485 | 0 | 12474 | 6120423 | 3.3105 | 0.0602 |
| Verify adapter prefix replay on the SWE KV pool | 889159 | 803571 | 0 | 3336 | 892495 | 1.1396 | 0.0247 |
| Select million-context BF16 key-read routing | 1601015 | 1561746 | 0 | 5680 | 1606695 | 1.1661 | 0.0275 |
| Bound split MoE prompt critical path at T4096 | 3352281 | 3304856 | 0 | 8511 | 3360792 | 2.0418 | 0.0329 |
| Design early release of routed prompt groups | 2824629 | 2779245 | 0 | 4642 | 2829271 | 1.6605 | 0.0255 |
| Overlap the W2 latent column with prompt route planning | 6278238 | 6102900 | 0 | 11419 | 6289657 | 4.3006 | 0.0351 |
| Check rolling GDP projection and half-width decay on all layers | 4337046 | 4296278 | 0 | 11487 | 4348533 | 2.5041 | 0.0292 |
| Qualify a B16 BF16 conversation pool with 32 recurrent snapshots | 5183411 | 5150046 | 0 | 10688 | 5194099 | 2.7545 | 0.0273 |
| Check protected W1 and split expert precision against the four accuracy gates | 3516897 | 3500880 | 0 | 5238 | 3522135 | 1.7380 | 0.0155 |
| Isolate agent KL regression with split experts | 5816980 | 5780885 | 0 | 10632 | 5827612 | 3.0264 | 0.0389 |
| Rank shared W1 precision by isolated residual error on contiguous 4K | 9471562 | 9409610 | 0 | 16999 | 9488561 | 4.9394 | 0.0757 |
| Account for packed B16 cold prompt timing | 1898647 | 1867404 | 0 | 5005 | 1903652 | 1.1971 | 0.0198 |
| Profile the expert critical path and estimate larger prompt chunks | 4187371 | 4149126 | 0 | 7019 | 4194390 | 2.2464 | 0.0326 |
| Integrate staggered W2 and W1 local plans at T4096 | 652345 | 645868 | 0 | 1553 | 653898 | 0.3723 | 0.0057 |
| Explain native 4096 BF16 projection and cache disagreement at row 2112 | 8540727 | 8482065 | 0 | 15458 | 8556185 | 4.4804 | 0.0544 |
| Measure exposure to batched stripe readers after whole-stripe unpack | 10382839 | 10321466 | 0 | 13825 | 10396664 | 5.1726 | 0.0423 |
| Trace tail latency from final routed rows through shared expansion | 7895072 | 7843639 | 0 | 8750 | 7903822 | 3.8989 | 0.0409 |
| Release normalized rows and TP buffer credits in halves on the local-plan schedule | 3743014 | 3710807 | 0 | 6742 | 3749756 | 2.0117 | 0.0351 |
| Bound the 8192-row MoE layout on Blackhole L1 | 3546514 | 3435761 | 0 | 5772 | 3552286 | 2.4912 | 0.0251 |
| Probe a DRAM source for projected expert rows in the 8192 layout | 3401367 | 3366878 | 0 | 7536 | 3408903 | 1.9241 | 0.0270 |
| Encode all 81920 routed destinations and 64 release marks in the lane plan | 4106329 | 4084046 | 0 | 7713 | 4114042 | 2.1204 | 0.0549 |
| Fit 32 projection panels, TP signalling and local workspaces for 8192 rows | 8828635 | 8733353 | 0 | 15086 | 8843721 | 4.8590 | 0.0889 |
| Compile and compare 8192 expert, dense, embedding and attention windows | 1076232 | 1057875 | 0 | 2419 | 1078651 | 0.6668 | 0.0159 |
| Diagnose last partial prompt window at 1,048,448 served tokens | 2065383 | 2030675 | 0 | 2802 | 2068185 | 1.2020 | 0.0250 |
| Integrate optional 8192-row prefill with scratch and trace limits | 4711352 | 4631805 | 0 | 8038 | 4719390 | 2.8106 | 0.0532 |
| Use the 16 idle workers in 128-row expert programs | 8942907 | 8870621 | 0 | 12710 | 8955617 | 4.6349 | 0.0513 |
| Bind rotating GDP output work and half-panel decay for 4096-row prompts | 2134876 | 2122813 | 0 | 3420 | 2138296 | 1.0824 | 0.0170 |
| Bound batched expert traffic and overlapping activation work | 12711770 | 12571737 | 0 | 22207 | 12733977 | 7.0372 | 0.0614 |
| Compare warm and cold HTTP replies and model SWE replay time | 5877950 | 5796353 | 0 | 11062 | 5889012 | 3.4138 | 0.0360 |
| Test a 983040-token BF16 pool against longer SWE conversations | 7353141 | 7268526 | 0 | 13440 | 7366581 | 4.1219 | 0.0559 |
| Check split BF16 W1 thresholds, default candidates and the large cache | 4274786 | 4189058 | 0 | 10901 | 4285687 | 2.7975 | 0.0515 |
| Parallelize both MoE input reads over 24 cores each | 6988550 | 6705639 | 0 | 16515 | 7005065 | 5.6061 | 0.0603 |
| Unify launch, performance, accuracy and evaluation settings | 10335819 | 10214498 | 0 | 23587 | 10359406 | 5.9998 | 0.0741 |
| Front-load the batched shared expert weights during routing | 1396606 | 1386995 | 0 | 2432 | 1399038 | 0.7290 | 0.0182 |
| Validate long scan handoff with flowing keys across full chunks | 1464673 | 1456477 | 0 | 1567 | 1466240 | 0.7108 | 0.0137 |
| Document the release profiles and ensure supervised service shutdown | 1365745 | 1355730 | 0 | 1477 | 1367222 | 0.6815 | 0.0116 |
| Correct DRAM alignment in the T8192 expert gather | 1081967 | 1075996 | 0 | 2163 | 1084130 | 0.5647 | 0.0138 |
| Supervise graceful server shutdown and publish profile commands | 7803932 | 7718276 | 0 | 11170 | 7815102 | 4.2194 | 0.0580 |
| Balance expert groups by measured lane completion with local plans | 10576838 | 10455837 | 0 | 21106 | 10597944 | 5.9946 | 0.0848 |
| Overlap first expert weight reads with the preceding GDP reduction | 6999670 | 6904191 | 0 | 19352 | 7019022 | 4.2996 | 0.0700 |
| Compare four-lane T128 expert prefill against inherited HiFi4 | 712517 | 706613 | 0 | 1474 | 713991 | 0.3888 | 0.0075 |
| Check B16 expert NoC assignments and compact routing using release weights | 6468182 | 6376372 | 0 | 11302 | 6479484 | 3.7371 | 0.0538 |
| Measure projection delivery into the GDP receive ring and verify exact output | 1554267 | 1541967 | 0 | 2097 | 1556364 | 0.7991 | 0.0176 |
| Use the slowest bank reads to pick virtual channels for T4096 experts | 1681498 | 1670951 | 0 | 2685 | 1684183 | 0.8602 | 0.0179 |
| Check prefix reuse in the larger conversation pool against cold HTTP turns | 871294 | 866949 | 0 | 860 | 872154 | 0.4159 | 0.0086 |
| Verify FP32 history and state coverage on the million-token teacher | 2936485 | 2920533 | 0 | 3614 | 2940099 | 1.4404 | 0.0288 |
| Prove the 64-row GDP projection schedule on a complete 128-token prompt | 9247577 | 9181809 | 0 | 10500 | 9258077 | 4.6189 | 0.0594 |
| Include the seven recurrent matrix products in prefill floor accounting | 4142715 | 4095937 | 0 | 8257 | 4150972 | 2.3429 | 0.0410 |
| Prepare versioned speed and precision runs for the release profiles | 2024235 | 1979697 | 0 | 8654 | 2032889 | 1.4943 | 0.0335 |
| Find the limiting resource in the 4096-row split-expert pipeline | 7322758 | 7247049 | 0 | 13350 | 7336108 | 4.0385 | 0.0462 |
| Check the release profiles against the completed CPU references | 3092446 | 3082901 | 0 | 4169 | 3096615 | 1.4763 | 0.0167 |
| Check masked timing counters and compare long attention schedules | 4815402 | 4777578 | 0 | 7360 | 4822762 | 2.5080 | 0.0301 |
| Reduce the cost of irregular K and V reads in 32K attention | 10165466 | 9851561 | 0 | 23268 | 10188734 | 7.3826 | 0.0658 |
| Find the source of the repeated long-attention stall at prefix 196608 | 15360049 | 15258368 | 0 | 20656 | 15380705 | 7.7430 | 0.0554 |
| Keep long attention multicast paths within disjoint column pairs | 3361645 | 3308074 | 0 | 4119 | 3365764 | 1.9166 | 0.0191 |
| Check the expert input reorder and work balance across all 28 layers | 6930888 | 6871336 | 0 | 8557 | 6939445 | 3.5672 | 0.0586 |
| Measure reuse of each index key across sixteen query groups | 262741 | 241372 | 0 | 1183 | 263924 | 0.3148 | 0.0115 |
| Bind layer-tested prompt reordering and isolated long scans to worker options | 437260 | 421106 | 0 | 2488 | 439748 | 0.3972 | 0.0196 |
| Fit B1 expert reads into the GDP tail after projection traffic | 523029 | 508031 | 0 | 1944 | 524973 | 0.4010 | 0.0104 |
| Compare T128 fourth reader and measure GDP sender plans without instrumentation | 1408711 | 1343656 | 0 | 2770 | 1411481 | 1.1687 | 0.0150 |
| Verify the fourth T128 expert stream and GDP projection together on every block | 1285627 | 1256449 | 0 | 3904 | 1289531 | 0.8922 | 0.0108 |
| Measure four remapped response channels with activation reordering on 28 expert layers | 4269695 | 4204876 | 0 | 8150 | 4277845 | 2.5265 | 0.0307 |
| Localize the million-profile agent p95 miss to long DSA or weighted decoding | 2167161 | 2145150 | 0 | 4207 | 2171368 | 1.2024 | 0.0221 |
| Recover single-user GDP projection time with explicit read channels | 2212833 | 2196253 | 0 | 5194 | 2218027 | 1.2189 | 0.0158 |
| Estimate output head contribution to long-context KL from saved logits | 1344543 | 1328921 | 0 | 2801 | 1347344 | 0.7686 | 0.0240 |
| Rank GDP input precision by propagated residual error on fixed fp32 layers | 2728444 | 2711780 | 0 | 4965 | 2733409 | 1.4166 | 0.0346 |
| Validate five BF16 GDP layers on the million profile | 1655571 | 1641475 | 0 | 2445 | 1658016 | 0.8672 | 0.0164 |
| Separate marker-free decode throughput from per-layer profiling overhead | 2198437 | 2183654 | 0 | 3723 | 2202160 | 1.1406 | 0.0230 |
| Compare all HTTP points and model prompt interleaving for multi-user latency | 7578601 | 7404447 | 0 | 12361 | 7590962 | 4.8495 | 0.0426 |
| Eliminate crossing multicast signals from the faster six-relay index scan | 8376760 | 8309984 | 0 | 14077 | 8390837 | 4.4213 | 0.0299 |
| Check 8192-row end-to-end latency and paired gate precision across all batch buckets | 8319735 | 8272131 | 0 | 11607 | 8331342 | 4.1540 | 0.0427 |
| Reduce weight rereads across sixteen decode users and measure B1 late prefetch | 5131481 | 5059148 | 0 | 13446 | 5144927 | 3.1402 | 0.0375 |
| Share the B1 prefetch buffer across server buckets | 3885866 | 3822912 | 0 | 12893 | 3898759 | 2.5485 | 0.0322 |
| Overlap expert input tiling and shared output on long prompts, profile the sparse attention gap | 6547916 | 6462899 | 0 | 18540 | 6566456 | 4.0069 | 0.0409 |
| Split the direct attention selector across four processors at ≤32K | 3641521 | 3566064 | 0 | 12058 | 3653579 | 2.5124 | 0.0406 |
| Retune expert prefetch after reducing the GDP projection by eight microseconds | 3152594 | 3104452 | 0 | 7297 | 3159891 | 1.9188 | 0.0153 |
| Qualify selective BF16 layers at million capacity and bound peer aggregation | 2460490 | 2423629 | 0 | 6971 | 2467461 | 1.5432 | 0.0159 |
| Set release candidates for recurrent placement, selective precision and prefill | 10689987 | 10614449 | 0 | 20121 | 10710108 | 5.6549 | 0.0514 |
| Capture pre-sigmoid gate values in the fused expert layer | 11556335 | 11506453 | 0 | 16584 | 11572919 | 5.6650 | 0.0405 |
| Promote 72% sampled B1 schedule and measure full-window attention selections | 11660981 | 11493237 | 0 | 15701 | 11676682 | 6.5673 | 0.0535 |
| Overlap B2–16 gate and latent weight reads on spare GDP workers | 15545533 | 15389576 | 0 | 26673 | 15572206 | 8.4704 | 0.0993 |
| Qualify the 4096-row expert pipeline and million-token relay | 1410522 | 1395159 | 0 | 4877 | 1415399 | 0.8760 | 0.0109 |
| Enable four-way index scatter on standard 384-row windows | 6917830 | 6843217 | 0 | 15488 | 6933318 | 3.9537 | 0.0430 |
| Rebalance the two gate operands for Blackhole product alignment | 7189885 | 7147847 | 0 | 19251 | 7209136 | 3.9655 | 0.0552 |
| Select B16 residual retention and prepare gate qualification | 5241541 | 5182240 | 0 | 6213 | 5247754 | 2.7958 | 0.0231 |
| Qualify peer handoff at one million tokens | 10924103 | 10766449 | 0 | 19885 | 10943988 | 6.3632 | 0.0390 |
| Move B1 expert routing into the preceding GDP program | 12499319 | 12368526 | 0 | 30306 | 12529625 | 7.2060 | 0.0593 |
| Distinguish mixed-reader runtime layouts in the program cache | 4757395 | 4720911 | 0 | 6608 | 4764003 | 2.4446 | 0.0133 |
| Validate gate operand split and release schedules against fp32 | 11236548 | 11157090 | 0 | 20074 | 11256622 | 5.9015 | 0.0370 |
| Preserve FP32 shortcut scale through scalar broadcast | 14044185 | 13974806 | 0 | 23093 | 14067278 | 7.0687 | 0.0473 |
| Test full-precision RMS scaling in recurrent and expert layers | 5885528 | 5859379 | 0 | 8207 | 5893735 | 2.8812 | 0.0277 |
| Separate diagnostic timer allocations by MoE worker role | 4519465 | 4442199 | 0 | 11157 | 4530622 | 2.8413 | 0.0373 |
| Test compact index masks on the 811K replay | 1948916 | 1909201 | 0 | 4708 | 1953624 | 1.2697 | 0.0139 |
| Compare expert assignment by lane and paired DSA scans | 5699751 | 5604179 | 0 | 12034 | 5711785 | 3.4876 | 0.0312 |
| Test deeper recurrent reads and on-chip expert input reuse | 5361697 | 5292099 | 0 | 10202 | 5371899 | 3.0817 | 0.0224 |
| Measure pilot sharing across attention workers | 16293298 | 16144708 | 0 | 27979 | 16321277 | 8.7658 | 0.0533 |
| Compare every release layer from isolated FP32 inputs at prompt and decode widths | 17903412 | 17789672 | 0 | 33631 | 17937043 | 9.3710 | 0.0603 |
| Locate 117 KiB configuration buffer slowdown during layer validation | 6977126 | 6931452 | 0 | 11465 | 6988591 | 3.5966 | 0.0203 |
| Pipeline the two eight-row groups entering B16 expert routing | 10891762 | 10819437 | 0 | 22414 | 10914176 | 5.8029 | 0.0467 |
| Validate combined accuracy defaults across all 16 request slots | 6139038 | 6097190 | 0 | 9271 | 6148309 | 3.1445 | 0.0229 |
| Qualify gate correction at million capacity and wire long window scheduling | 6965511 | 6925152 | 0 | 12788 | 6978299 | 3.6045 | 0.0251 |
| Overlap shared MLP panels while checking adjacent long projections | 5310685 | 5234265 | 0 | 9823 | 5320508 | 3.0980 | 0.0224 |
| Check all service bindings against isolated teacher residuals | 4921231 | 4850160 | 0 | 11269 | 4932500 | 2.9594 | 0.0377 |
| Measure retained DSA pairs, qualify release profiles | 3831179 | 3782988 | 0 | 10165 | 3841344 | 2.3053 | 0.0209 |
| Pair T128 expert lag and planner across 28 layers | 3654391 | 3606157 | 0 | 12776 | 3667167 | 2.3394 | 0.0260 |
| Measure the L1 margin with prompt packing and prefetch | 3750110 | 3716780 | 0 | 9517 | 3759627 | 2.1340 | 0.0223 |
| Check B16 router input pipelining at model scale | 4162274 | 4119534 | 0 | 7906 | 4170180 | 2.3060 | 0.0206 |
| Verify release HTTP under standard capacity and concurrent load | 2819213 | 2783499 | 0 | 8964 | 2828177 | 1.7577 | 0.0189 |
| Overlap B16 expert output exchange with down projection | 8391077 | 8341412 | 0 | 15825 | 8406902 | 4.3669 | 0.0484 |
| Replay on-chip shared W1 and W2 panels at T4096 | 4503616 | 4480778 | 0 | 8649 | 4512265 | 2.3210 | 0.0217 |
| Qualify paired 1M scan with retained metadata and full profiles | 3935156 | 3914674 | 0 | 6748 | 3941904 | 1.9996 | 0.0148 |
| Check GDP heartbeat overlap and diagnose retained-pair replay | 5021217 | 4999342 | 0 | 5231 | 5026448 | 2.3840 | 0.0127 |
| Move shared expert reads onto the second NoC at T4096 | 1852058 | 1840576 | 0 | 2820 | 1854878 | 0.9409 | 0.0080 |
| Verify worker settings from recorded runs against release profiles | 6507012 | 6471632 | 0 | 9776 | 6516788 | 3.2627 | 0.0299 |
| Profile release decode across batches after watchdog recovery | 9307674 | 9210631 | 0 | 13430 | 9321104 | 4.9978 | 0.0398 |
| Connect exact short prompt and split B16 schedules to the launcher | 5898270 | 5854117 | 0 | 11698 | 5909968 | 3.1628 | 0.0421 |
| Recover 26 KiB of L1 for dispatch from nonoverlapping decode buffers | 6540904 | 6508850 | 0 | 9829 | 6550733 | 3.2531 | 0.0387 |
| Time direct activation delivery and earlier shortcut waves | 4434158 | 4411413 | 0 | 4346 | 4438504 | 2.1204 | 0.0153 |
| Verify B1 dispatch recovery and T128 lag release | 4138869 | 4124325 | 0 | 4351 | 4143220 | 1.9401 | 0.0175 |
| Verify packed 149 KiB capacity and update T128 schedules | 3489121 | 3438723 | 0 | 5962 | 3495083 | 2.0172 | 0.0417 |
| Combine B16 routing and earlier exchange, check long attention interference | 1844145 | 1819454 | 0 | 3391 | 1847536 | 1.0609 | 0.0144 |
| Integrate T4096 shared memory schedules, rerun six-worker DSA | 1799125 | 1778258 | 0 | 4361 | 1803486 | 1.0527 | 0.0181 |
| Benchmark GDP cadence and million-profile accuracy | 5909352 | 5848448 | 0 | 13795 | 5923147 | 3.3784 | 0.0299 |
| Pair GDP transport schedules across 32 layers and compare recurrent states | 8279277 | 8215791 | 0 | 16191 | 8295468 | 4.4418 | 0.0374 |
| Stage next GDP weights in shared expert workers and verify reader trials | 4801370 | 4776407 | 0 | 7747 | 4809117 | 2.4201 | 0.0237 |
| Validate B1 GDP staging and expert panel trials | 6266353 | 6218851 | 0 | 12522 | 6278875 | 3.3684 | 0.0433 |
| Select combined 149 KiB profiles and audit long-context stage costs | 4578887 | 4546557 | 0 | 6034 | 4584921 | 2.3186 | 0.0250 |
| Compare T128 production response channels and bound long decode prefetch | 4182575 | 4165785 | 0 | 6403 | 4188978 | 2.0568 | 0.0238 |
| Qualify tagged T4096 projections and million-token index prefetch | 1624358 | 1618367 | 0 | 2626 | 1626984 | 0.8003 | 0.0199 |
| Bind joint T4096 tiler, direct expansion and output schedules | 2461527 | 2452522 | 0 | 2732 | 2464259 | 1.1623 | 0.0184 |
| Qualify B16 split input and row 14 exchange with release transport switches | 7646056 | 7614570 | 0 | 7403 | 7653459 | 3.5938 | 0.0305 |
| Verify recorded validation settings and paired transfers across all expert layers | 4481928 | 4466721 | 0 | 5654 | 4487582 | 2.1345 | 0.0222 |
| Select direct expert transfers, verify paired GDP and gated attention | 3290898 | 3281767 | 0 | 3908 | 3294806 | 1.5421 | 0.0131 |
| Enable paired GDP transport and compare split W1 | 891048 | 889261 | 0 | 841 | 891889 | 0.4036 | 0.0084 |
| Qualify 64-row GDP and the next-input B1 lead | 6093921 | 6077313 | 0 | 5594 | 6099515 | 2.7875 | 0.0293 |
| Spread GDP staged reads through the active weight stream | 1844433 | 1840100 | 0 | 2589 | 1847022 | 0.8743 | 0.0141 |
| Select short late2, verify 4096-row reads and long attention history | 5611976 | 5560335 | 0 | 6297 | 5618273 | 2.8891 | 0.0529 |
| Compare 4096-row expert reads and TP history, then verify layers | 5373647 | 5305805 | 0 | 10023 | 5383670 | 3.0660 | 0.0425 |
| Validate 149 KiB release layers and teacher-forced accuracy | 1894244 | 1862350 | 0 | 3615 | 1897859 | 1.1447 | 0.0133 |
| Verify FP32 layer coverage and summarize worst residuals | 980659 | 956767 | 0 | 3494 | 984153 | 0.7136 | 0.0142 |
| Score standard FP32 logits and verify the launcher and plugin | 822527 | 796004 | 0 | 2994 | 825521 | 0.6503 | 0.0149 |
| Test first-panel normalization handoff for the 4096-row experts | 1042135 | 1001295 | 0 | 2814 | 1044949 | 0.8398 | 0.0107 |
| Measure B1 and B16 decode with unmarked controls | 2687711 | 2638520 | 0 | 8722 | 2696433 | 1.7978 | 0.0312 |
| Pipeline batched expert expansion with the second half of W2 | 3461481 | 3427837 | 0 | 13634 | 3475115 | 2.1856 | 0.0436 |
| Reproduce route unions for HTTP floors and time the release through vLLM | 2288380 | 2266764 | 0 | 4187 | 2292567 | 1.2471 | 0.0116 |
| Verify difficulty breakdown and confidence intervals during release HTTP sweep | 2409292 | 2392160 | 0 | 6329 | 2415621 | 1.3471 | 0.0158 |
| Reconcile standard HTTP, adapter and FP32 measurements in the report | 2336463 | 2320438 | 0 | 4506 | 2340969 | 1.2366 | 0.0113 |
| Prepare 16-row GDP projection experiment and verify 149 KiB control | 2089647 | 2078012 | 0 | 4453 | 2094100 | 1.1024 | 0.0193 |
| Measure wave64 GDP transport over complete prefill with state checks | 662823 | 659139 | 0 | 1536 | 664359 | 0.3546 | 0.0072 |
| Select wave64 for served prefill and verify staggered GDP input timings | 3223339 | 3150767 | 0 | 3628 | 3226967 | 1.9860 | 0.0248 |
| Monitor GPQA-10 and sweep bidirectional prefetch delays on the CPU | 7636637 | 7573516 | 0 | 15201 | 7651838 | 4.1424 | 0.0534 |
| Bound DSA projection savings with isolated work omissions during GPQA-10 | 5310363 | 5284492 | 0 | 8876 | 5319239 | 2.6758 | 0.0372 |
| Test attention projection handoff from the six retiring index relays | 2609695 | 2599951 | 0 | 2033 | 2611728 | 1.1993 | 0.0166 |
| Calibrate GPQA-198 duration and KV pressure using the live short run | 617662 | 596673 | 0 | 2226 | 619888 | 0.4956 | 0.0430 |
| SWE-short response review, verifier and audit | 187750 | 176203 | 0 | 954 | 188704 | 0.2010 | 0.0108 |
| Batch SWE audit evidence export while SWE-short runs | 74526 | 72992 | 0 | 826 | 75352 | 0.0745 | 0.0037 |
| Track SWE-short, examine captured commands and verifier results | 250298 | 241316 | 0 | 722 | 251020 | 0.1973 | 0.0067 |
| SWE-short audit and parallel studies of GDP and expert prefill | 4935430 | 4787589 | 0 | 10248 | 4945678 | 3.5077 | 0.0307 |
| Rebalance six attention shards after paired mask selection, track SWE-short | 5503285 | 5428169 | 0 | 13856 | 5517141 | 3.3264 | 0.0265 |
| Verify SWE-short submissions and review retrieval flags | 7585602 | 7521372 | 0 | 18164 | 7603766 | 4.2489 | 0.0349 |
| Model SWE-100 KV pressure and wall time from two served trajectories | 4264997 | 4225149 | 0 | 14749 | 4279746 | 2.5988 | 0.0265 |
| Set SWE-100 worker count and complete short eval audit | 3352862 | 3329828 | 0 | 10242 | 3363104 | 1.9259 | 0.0165 |
| Evaluate TP history buffers at 1048576 and W1 prefix publication at 4096 | 1779310 | 1766640 | 0 | 5555 | 1784865 | 1.0302 | 0.0112 |
| Check shared expert expansion on idle down-projection workers | 4353125 | 4324560 | 0 | 12456 | 4365581 | 2.4566 | 0.0212 |
| Enable eight historical pages on TP million-token decode and check admission | 2898743 | 2879663 | 0 | 5890 | 2904633 | 1.5401 | 0.0116 |
| Compare expert prefix transfers on 28 layers | 5114076 | 5089508 | 0 | 7638 | 5121714 | 2.5379 | 0.0197 |
| Test rolling W1 and early normalization on GDP, inspect B16 DSA | 3066191 | 3047935 | 0 | 4459 | 3070650 | 1.5436 | 0.0110 |
| Verify concurrent teacher logits at 16 users | 4953060 | 4923661 | 0 | 6324 | 4959384 | 2.4576 | 0.0157 |
| Compare expansion timing at B16 and prepare first long evals | 2065398 | 2056373 | 0 | 1931 | 2067329 | 0.9720 | 0.0071 |
| B16 expansion timing, short prefill expert study and eval launch checks | 4152893 | 4121559 | 0 | 5261 | 4158154 | 2.1097 | 0.0130 |
| Integrate distributed attention score refinement and queue replay | 2109853 | 2091318 | 0 | 2577 | 2112430 | 1.0879 | 0.0094 |
| Integrate split expert expansion for B16 decode and guard the launch settings | 4684884 | 4630129 | 0 | 5689 | 4690573 | 2.5177 | 0.0197 |
| Check T16 GDP schedule and run release suite with split expansion | 2341987 | 2325862 | 0 | 4036 | 2346023 | 1.2208 | 0.0094 |
| Run paired 16-row projection test and audit the release checks | 3279278 | 3255229 | 0 | 6073 | 3285351 | 1.7374 | 0.0146 |
| Measure host gap and prefill share in evals with every physical batch | 3609054 | 3583117 | 0 | 10393 | 3619447 | 2.0565 | 0.0235 |
| Validate current release layers, add batch-specific device timings | 4425162 | 4377816 | 0 | 11376 | 4436538 | 2.5849 | 0.0359 |
| Compare prefix32 cold runs and model larger projection tiles in DSA | 3757351 | 3705387 | 0 | 7921 | 3765272 | 2.2147 | 0.0314 |
| Integrate paired GDP read timing as an opt-in B1 adapter schedule | 3180925 | 3158327 | 0 | 6650 | 3187575 | 1.7101 | 0.0251 |
| Verify T128 quarter panels on the weighted expert output and TP links | 2487087 | 2470982 | 0 | 4303 | 2491390 | 1.2894 | 0.0176 |
| Check all 28 expert outputs with quarter panels | 1445244 | 1432015 | 0 | 2340 | 1447584 | 0.7722 | 0.0142 |
| Find when staged expert reads start to impede GDP | 1538753 | 1523873 | 0 | 2863 | 1541616 | 0.8431 | 0.0117 |
| Test six-block GDP staging across all release profiles | 1794325 | 1781442 | 0 | 3389 | 1797714 | 0.9512 | 0.0123 |
| Separate activation, weight and arithmetic stalls in adjacent DSA projections | 3872504 | 3839681 | 0 | 5053 | 3877557 | 2.0006 | 0.0210 |
| Measure later release of six DSA workers and monitor long scan replays | 2513029 | 2489874 | 0 | 3892 | 2516921 | 1.3369 | 0.0179 |
| Use idle attention workers to fetch the next expert layer in B1 | 7200150 | 7165924 | 0 | 12960 | 7213110 | 3.6586 | 0.0429 |
| Update million-token timing and bound the remaining search gap | 1976706 | 1967385 | 0 | 1846 | 1978552 | 0.9354 | 0.0135 |
| Reduce repeated DSA page table transfers and verify GDP changes | 5295608 | 5230207 | 0 | 7809 | 5303417 | 2.9277 | 0.0371 |
| Qualify the conversation profile and estimate SWE-100 timing | 4359861 | 4318333 | 0 | 5888 | 4365749 | 2.2951 | 0.0217 |
| Assemble B1 TP shortlists directly on the attention sender | 7249545 | 7129324 | 0 | 13721 | 7263266 | 4.3623 | 0.0385 |
| Correct worker capacity in auxiliary B2, B4 and B8 timing | 1429758 | 1417700 | 0 | 2867 | 1432625 | 0.7782 | 0.0065 |
| Validate the TP shortlist packet layout and semaphore counts | 2761191 | 2740026 | 0 | 4479 | 2765670 | 1.4445 | 0.0110 |
| Measure effect of six-block staging on decode and per-layer accuracy | 6114237 | 6032804 | 0 | 12209 | 6126446 | 3.5529 | 0.0228 |
| Assign staged bytes to the programs that fetch them | 13842674 | 13721215 | 0 | 27308 | 13869982 | 7.5525 | 0.0552 |
| Study T128 GDP latency and verify expert panel trials | 7905942 | 7796202 | 0 | 24045 | 7929987 | 4.9582 | 0.0436 |
| Verify six-block release accuracy and size the served interleave tradeoff | 8827924 | 8747702 | 0 | 22705 | 8850629 | 5.0491 | 0.0378 |
| Advance an active response within its remaining decode allowance | 8359493 | 8308193 | 0 | 16397 | 8375890 | 4.3896 | 0.0305 |
| Audit six-block HTTP and DSA prompt windows | 9543849 | 9493541 | 0 | 15388 | 9559237 | 4.8154 | 0.0360 |
| Prepare the long evaluation cohort and qualify DSA projection reuse | 20958991 | 20826689 | 0 | 26662 | 20985653 | 10.4556 | 0.0555 |
| Confirm DSA retained projection times and test unmarked B1 staging | 5355327 | 5330712 | 0 | 4225 | 5359552 | 2.4982 | 0.0108 |
| Run GPQA Diamond 198 on the audited standard settings | 6544391 | 6508120 | 0 | 7820 | 6552211 | 3.2062 | 0.0173 |
| Reduce T4096 residual normalization traffic during GPQA-198 | 22064811 | 21706748 | 0 | 51515 | 22116326 | 13.6078 | 0.1221 |
| Audit the W2 scatter and TP credit schedule before GPQA finishes | 2486516 | 2432888 | 0 | 10051 | 2496567 | 1.8042 | 0.0191 |
| Balance million-token attention stripes on the measured NoC schedule | 2098063 | 2066910 | 0 | 5850 | 2103913 | 1.3100 | 0.0104 |
| Bound long scan cutoff costs on real queries | 11094133 | 10959691 | 0 | 38718 | 11132851 | 7.0081 | 0.0673 |
| Count long-attention scores in independent lanes with exact saturation fallback | 10679515 | 10569946 | 0 | 29395 | 10708910 | 6.2803 | 0.0508 |
| Replay rolling projections against matched million-token attention | 2352793 | 2334153 | 0 | 5531 | 2358324 | 1.3040 | 0.0109 |
| Start DSA projections in spare GDP readers at B1 32768 | 2947455 | 2919650 | 0 | 9072 | 2956527 | 1.7532 | 0.0115 |
| Review GPQA replies, timeout headroom and streaming telemetry | 6826901 | 6769183 | 0 | 18686 | 6845587 | 3.9169 | 0.0345 |
| Stage shortcut replicas across latent and gate workers at T4096 | 2773098 | 2746740 | 0 | 11310 | 2784408 | 1.7620 | 0.0150 |
| Quantify lossless expert exponent compression and reader occupancy | 6861289 | 6813184 | 0 | 11759 | 6873048 | 3.5805 | 0.0203 |
| Check shared profile clocks and alias handoff in paired DSA preloads | 4287656 | 4261152 | 0 | 9934 | 4297590 | 2.3139 | 0.0181 |
| Prototype lossless 832-byte expert tile reads at B16 | 23511013 | 23342896 | 0 | 44851 | 23555864 | 12.4761 | 0.0878 |
| Bound B16 router preparation on spare GDP workers | 1779377 | 1732873 | 0 | 6237 | 1785614 | 1.3147 | 0.0210 |
| Stage B16 gate and latent inputs in the preceding GDP program | 4236864 | 4082949 | 0 | 17694 | 4254558 | 3.5723 | 0.0341 |
| Validate T384 DSA four-way score consumption and FIFO credits | 1378682 | 1347124 | 0 | 4539 | 1383221 | 0.9729 | 0.0122 |
| Audit GPQA cap misses and bound the 32K prefill gap | 4853592 | 4742957 | 0 | 17860 | 4871452 | 3.4967 | 0.0343 |
| Replay T4096 expert orders against observed panel deadlines | 3768584 | 3713792 | 0 | 14884 | 3783468 | 2.5192 | 0.0253 |
| Bound lookahead near W2 panel deadlines and verify all 28 layers | 4343985 | 4295889 | 0 | 11640 | 4355625 | 2.5687 | 0.0213 |
| Stage historical KV on twelve unused DSA cores | 3415226 | 3387940 | 0 | 6503 | 3421729 | 1.8336 | 0.0130 |
| Bound the 1M DSA selection and KV gather gaps from late windows | 12203488 | 12103309 | 0 | 28153 | 12231641 | 6.7689 | 0.0516 |
| Interleave exact paired SFPU mask reductions in long DSA | 9820650 | 9759233 | 0 | 21091 | 9841741 | 5.2387 | 0.0417 |
| Overlap T384 gather mapping and skip unused sparse softmax rows | 2531944 | 2517405 | 0 | 3632 | 2535576 | 1.2686 | 0.0105 |
| Load B1 expert columns directly on DSA workers after the W1 join | 2679629 | 2669528 | 0 | 2763 | 2682392 | 1.2591 | 0.0135 |
| Shrink T128 route lists and overlap W2 face reads | 1798263 | 1793632 | 0 | 3905 | 1802168 | 0.9107 | 0.0129 |
| Model GPQA output-length headroom and simultaneous KV occupancy | 4556223 | 4531138 | 0 | 6481 | 4562704 | 2.2724 | 0.0241 |
| Pin and audit the extended GPQA cohort on the conversation server | 4923177 | 4905877 | 0 | 7131 | 4930308 | 2.3860 | 0.0254 |
| Measure remaining B1 GDP critical path from the release markers | 8147358 | 8071586 | 0 | 11920 | 8159278 | 4.3116 | 0.0687 |
| Release each B1 recurrent head from its own W1 producers | 339739 | 330873 | 0 | 3099 | 342838 | 0.3272 | 0.0244 |
| Check W1 write ordering and head consumer counts on all 32 workers | 617500 | 605047 | 0 | 2397 | 619897 | 0.4375 | 0.0139 |
| Check zero-cutoff shortcut against native and all-tied sparse attention | 568941 | 561862 | 0 | 1707 | 570648 | 0.3497 | 0.0150 |
| Reduce serial W2 release among GDP projection workers | 5982231 | 5912124 | 0 | 9379 | 5991610 | 3.3009 | 0.0443 |
| Bound million-token DSA selection after the index scan | 9081137 | 8979976 | 0 | 12667 | 9093804 | 4.9080 | 0.0250 |
| Fuse final index remapping with both chronological histograms | 6103880 | 6054477 | 0 | 10583 | 6114463 | 3.2403 | 0.0236 |
| Audit remaining GPQA caps and reconcile the device and cost ledgers | 5370598 | 5278619 | 0 | 8441 | 5379039 | 3.1849 | 0.0180 |
| Account for GPQA misses and generation budget per domain | 4172104 | 4126987 | 0 | 13069 | 4185173 | 2.5345 | 0.0219 |
| Bound T128 cold TTFT outside expert and GDP work | 2752287 | 2723143 | 0 | 8067 | 2760354 | 1.6451 | 0.0172 |
| Reuse exact fused expert activation and prioritize W1 in dense prefill | 5449232 | 5404023 | 0 | 13833 | 5463065 | 3.0766 | 0.0270 |
| Halve score packet bytes and combine DSA metadata at 1M | 3487069 | 3428348 | 0 | 5527 | 3492596 | 2.0622 | 0.0140 |
| Validate the end of GPQA-198 and account for reply lengths | 8063254 | 7974461 | 0 | 21737 | 8084991 | 4.7696 | 0.0418 |
| Measure sparse page-table reads and rebalanced index work at 811008 | 9279658 | 9176752 | 0 | 16608 | 9296266 | 5.1583 | 0.0374 |
| Combine sparse page tables with five-processor index refinement | 5589721 | 5552569 | 0 | 12401 | 5602122 | 3.0143 | 0.0242 |
| Measure GDP output rotation at T4096 and review relay address reuse | 7710438 | 7654788 | 0 | 16983 | 7727421 | 4.1864 | 0.0282 |
| Check interleaved GDP output versus wave64 on all layers | 6716838 | 6681671 | 0 | 10679 | 6727517 | 3.3812 | 0.0247 |
| Pair uninterrupted 4096-row adapter runs with alternating GDP schedules | 6018891 | 5981634 | 0 | 13466 | 6032357 | 3.2293 | 0.0249 |
| Verify conversation teacher logits, then schedule T4096 input and output overlap | 5285910 | 5243159 | 0 | 14162 | 5300072 | 3.0058 | 0.0195 |
| Bound partially filled B16 decode from GPQA occupancy intervals | 9996782 | 9901686 | 0 | 24660 | 10021442 | 5.7078 | 0.0478 |
| Masked DSA twin score blend and resident proof | 2593712 | 2570230 | 0 | 4774 | 2598486 | 1.4069 | 0.0116 |
| GDP T4096 active faces for SiLU, beta and decay | 1920004 | 1902798 | 0 | 6635 | 1926639 | 1.1642 | 0.0111 |
| Staggered cold and batched output checks | 6093337 | 6018123 | 0 | 20963 | 6114300 | 3.8475 | 0.0350 |
| Check repeated greedy code continuations against CPU FP32 | 10317592 | 10190237 | 0 | 32378 | 10349970 | 6.3901 | 0.0611 |
| Measure prompt ID logging for a 100-task SWE concurrency replay | 7112455 | 7053871 | 0 | 17021 | 7129476 | 3.9711 | 0.0348 |
| Replay real task delays and cache pressure from multi-worker SWE runs | 2682167 | 2664400 | 0 | 6108 | 2688275 | 1.4522 | 0.0100 |
| GDP prompt normalization on two spare workers | 9571919 | 9504334 | 0 | 16733 | 9588652 | 5.0117 | 0.0310 |
| Group sparse attention pilot keys and score adjacent pages together | 9433604 | 9382784 | 0 | 17005 | 9450609 | 4.8399 | 0.0339 |
| Reduce NoC waits in T4096 expert projection and scatter | 4432079 | 4386404 | 0 | 9160 | 4441239 | 2.4864 | 0.0242 |
| Reconcile all eval intervals with release B1/2/4/8/16 timings | 303546 | 301747 | 0 | 586 | 304132 | 0.1585 | 0.0038 |
| Isolate a large FP32 disagreement in greedy continuation of a truncated tool result | 8401833 | 8358148 | 0 | 14072 | 8415905 | 4.2556 | 0.0589 |
| Measure propagation of one BF16 cast in a truncated tool response | 1809089 | 1802129 | 0 | 1991 | 1811080 | 0.8562 | 0.0161 |
| Generate an independent greedy FP32 continuation of stress request zero | 4600879 | 4587009 | 0 | 5681 | 4606560 | 2.1730 | 0.0494 |
| Expose preassembled TP index packets to the million-token profile | 1806504 | 1799971 | 0 | 1976 | 1808480 | 0.8513 | 0.0174 |
| Validate tall B16 GDP and DSA projection combination without timing markers | 3579072 | 3565971 | 0 | 3966 | 3583038 | 1.6898 | 0.0292 |
| Measure exposed T4096 sender and expansion stalls at the faster expert schedule | 4281505 | 4263107 | 0 | 3850 | 4285355 | 2.0064 | 0.0315 |
| Compare per-batch and persistent fabric packet headers on expert senders | 2700813 | 2660807 | 0 | 5612 | 2706425 | 1.6089 | 0.0768 |
| Check HTTP scheduling and T4096 release residuals | 481325 | 465899 | 0 | 2139 | 483464 | 0.3953 | 0.0176 |
| Carry the B16 shared W2 queue through the generator and verify scheduler IDs | 493202 | 480538 | 0 | 2597 | 495799 | 0.3974 | 0.0161 |
| Isolate precision drift on a partial tool reply and a complete chat | 1576248 | 1550243 | 0 | 4351 | 1580599 | 1.0022 | 0.0365 |
| Separate expert route changes from recurrent error on interrupted and framed inputs | 2455282 | 2433464 | 0 | 5083 | 2460365 | 1.3512 | 0.0395 |
| Measure when state rounding switches expert sets and compare layer 30 with layer 0 | 1483518 | 1469643 | 0 | 3420 | 1486938 | 0.8357 | 0.0263 |
| Establish matched all-BF16 GDP and output projection controls through the serving adapter | 2186747 | 2171558 | 0 | 3335 | 2190082 | 1.1235 | 0.0255 |
| Check complete tool responses in CPU free decoding and the live API | 2555132 | 2542832 | 0 | 4168 | 2559300 | 1.2823 | 0.0322 |
| Bound new long-index, expert and B16 decode schedules while monitoring SWE throughput | 11840733 | 11636617 | 0 | 18474 | 11859207 | 7.0265 | 0.0440 |
| Save the last whole prefix page inside the fused GDP prompt program | 19221469 | 18998380 | 0 | 48582 | 19270051 | 11.3273 | 0.0820 |
| Calibrate SWE-bench concurrency and prefix cost from recorded dispatches | 14351096 | 14168517 | 0 | 38086 | 14389182 | 8.6515 | 0.0822 |
| Bound a longer SWE conversation profile on 16 lanes | 14270852 | 14096163 | 0 | 35652 | 14306504 | 8.4621 | 0.0644 |
| Fit dispatch costs for SWE concurrency and inline checkpoints | 11362380 | 11284952 | 0 | 32675 | 11395055 | 6.4404 | 0.0589 |
| Check batch invariance at the final 245760-token page | 9290287 | 9153167 | 0 | 17664 | 9307951 | 5.4648 | 0.0403 |
| Start B16 GDP projection DMA as the preceding expert finishes | 5498346 | 5459334 | 0 | 11615 | 5509961 | 2.9604 | 0.0204 |
| Shorten ordered appends for six-way long attention masks | 3956249 | 3912882 | 0 | 7463 | 3963712 | 2.2106 | 0.0172 |
| Measure remaining T4096 expert exchange headroom and identify the limiting dependency | 7089852 | 6986880 | 0 | 18686 | 7108538 | 4.3660 | 0.0350 |
| Move local TP payloads to the expert reader NoC with unchanged release ordering | 14727914 | 14607070 | 0 | 36137 | 14764051 | 8.2551 | 0.0616 |
| Overlap early T128 expert routing and skip inactive activation rows | 7123261 | 7089661 | 0 | 13113 | 7136374 | 3.6292 | 0.0244 |
| Reuse each index query across two adjacent score tiles with four K iterations | 10126140 | 10065056 | 0 | 17751 | 10143891 | 5.2247 | 0.0296 |
| Bound increasing routed weight reuse within the T4096 dependency schedule | 23822489 | 23674262 | 0 | 49796 | 23872285 | 12.6474 | 0.1020 |
| Probe dynamic 16-row expert multiply and partial activation unpack on T128 | 767447 | 759789 | 0 | 2266 | 769713 | 0.4558 | 0.0081 |
| Try selecting sparse attention winners in the final histogram window | 1331233 | 1269226 | 0 | 3064 | 1334297 | 1.1263 | 0.0106 |
| Summarize paired trials, refresh the release checkpoint and device ledger | 2106924 | 2085120 | 0 | 6114 | 2113038 | 1.2530 | 0.0168 |
| Bound direct W1 to W2 transfers in the 4096-row prompt expert pipeline | 2289299 | 2259774 | 0 | 7145 | 2296444 | 1.4259 | 0.0152 |
| Move gated delta projection stripes onto idle workers in single-user decode | 2731774 | 2694230 | 0 | 5956 | 2737730 | 1.6163 | 0.0188 |
| Prepare paired replay for compact GDP scans and earlier TP heartbeat | 1131851 | 1119531 | 0 | 3865 | 1135716 | 0.7010 | 0.0060 |
| Identify structural limits in long-prompt DSA and allocate next kernel work | 6089083 | 6030670 | 0 | 13526 | 6102609 | 3.4206 | 0.0383 |
| Measure DSA score fidelity ceiling on common BF16 products | 2533893 | 2497469 | 0 | 4781 | 2538674 | 1.4816 | 0.0161 |
| Quantify admission and cutoff costs in the million-token scan | 8088039 | 7986072 | 0 | 17554 | 8105593 | 4.7123 | 0.0345 |
| Recover chronological order of sparse attention winners without a full sort | 1957642 | 1935176 | 0 | 3725 | 1961367 | 1.1028 | 0.0074 |
| Prepare complete, per-task SWE fetch audit and verification | 4847999 | 4784308 | 0 | 14685 | 4862684 | 2.8792 | 0.0348 |
| Evaluate candidate pressure across nine pilot sample locations | 5368700 | 5307723 | 0 | 10154 | 5378854 | 2.8102 | 0.0219 |
| Quantify long-turn context exposure, tool latency and decode resource saturation | 9144923 | 8993112 | 0 | 21704 | 9166627 | 5.6799 | 0.0481 |
| Bound RAM by streaming FP32 residual panels to disk between groups of mixers | 5248633 | 5190436 | 0 | 18192 | 5266825 | 3.2694 | 0.0314 |
| Compare capped FP32 panel replay with the 40 stored layer goldens and logits | 2225383 | 2169806 | 0 | 5425 | 2230808 | 1.5295 | 0.0106 |
| Generate 245248 + 512 FP32 conversation teacher with bounded panels | 5855228 | 5800922 | 0 | 14985 | 5870213 | 3.3542 | 0.0348 |
| Move T4096 W1 outputs directly into W2 circular buffers | 3776978 | 3751516 | 0 | 12315 | 3789293 | 2.1969 | 0.0176 |
| Check queued driver arguments against isolated working directories | 2277402 | 2256359 | 0 | 4650 | 2282052 | 1.2569 | 0.0116 |
| Review SWE100 tail tasks and stage raw verifier accounting | 6030206 | 5994340 | 0 | 11896 | 6042102 | 3.1605 | 0.0280 |
| Overlap expert selection and cache setup on partially filled and full B16 traces | 6088746 | 6052643 | 0 | 10037 | 6098783 | 3.0422 | 0.0260 |
| Check completeness of SWE client, worker and server records at the tail of the run | 2355982 | 2342288 | 0 | 3659 | 2359641 | 1.1479 | 0.0130 |
| Match terminal HTTP context errors to individual SWE requests in concurrency estimates | 6300194 | 6269582 | 0 | 11073 | 6311267 | 3.0527 | 0.0379 |
| Prepare the per-solve command review for completed SWE100 captures | 4412325 | 4330357 | 0 | 14230 | 4426555 | 2.7227 | 0.0631 |
| Bound SWE batch pressure on longer sessions and trace B1 attention | 5381739 | 5209201 | 0 | 10416 | 5392155 | 3.8247 | 0.0424 |
| Repair split UTF-8 in Mistral auto-tool replies and replay raw captured IDs | 4315593 | 4281747 | 0 | 14530 | 4330123 | 2.5647 | 0.0329 |
| Replay longer sessions under the extended profile guards | 2232823 | 2214993 | 0 | 5133 | 2237956 | 1.2340 | 0.0216 |
| Configure the single-window DSA projection test and remeasure retained down weights | 1796300 | 1786323 | 0 | 3259 | 1799559 | 0.9247 | 0.0138 |
| Move attention output weights onto preceding B1 GDP with exact route comparison | 2361089 | 2338718 | 0 | 4545 | 2365634 | 1.1411 | 0.0183 |
| Integrate exact PACK scoring in paired DSA prompt windows | 2664644 | 2600270 | 0 | 7998 | 2672642 | 1.0784 | 0.0256 |
| Check earlier second-group transfers on all 28 prompt expert layers | 2738420 | 2686332 | 0 | 7299 | 2745719 | 1.6089 | 0.0277 |
| Account for TP balance at one million and isolate verifier environment failures | 9864613 | 9576585 | 0 | 18177 | 9882790 | 6.8619 | 0.0471 |
| Validate split code points in HTTP streaming and buffered auto-tool replies | 6607309 | 6521955 | 0 | 17377 | 6624686 | 3.9867 | 0.0352 |
| Integrate rolling W1 and W2 into the million-token prompt profile | 8618676 | 8539601 | 0 | 18540 | 8637216 | 4.7900 | 0.0365 |
| Expose B1 sparse expert staging and move its useful DRAM charge to attention | 10631925 | 10559423 | 0 | 17613 | 10649538 | 5.5083 | 0.0334 |
| Measure T4096 gate and latent replication across 28 expert programs | 6468217 | 6403014 | 0 | 10763 | 6478980 | 3.5133 | 0.0315 |
| Check SWE verifier reports against the submitted patches and audit evidence | 11573259 | 11437364 | 0 | 19706 | 11592965 | 6.4503 | 0.0411 |
| Pair T4096 gate and latent columns and overlap shared W1 panels | 5829655 | 5800288 | 0 | 9421 | 5839076 | 2.9319 | 0.0226 |
| Check B16 sparse attention return packets for matched delivery and numerical equality | 4016649 | 4001934 | 0 | 4654 | 4021303 | 1.9047 | 0.0164 |
| Compare B16 shortcut staging with the early selection and W1 trials | 3486053 | 3471159 | 0 | 5923 | 3491976 | 1.7445 | 0.0169 |
| Reconcile score audit and compute release hours and device attempt totals | 4579832 | 4562493 | 0 | 4909 | 4584741 | 2.1601 | 0.0161 |
| Pin the second SWE environment after testing unmodified code against official regressions | 3675059 | 3632817 | 0 | 9082 | 3684141 | 2.1543 | 0.0535 |
| Publish audited SWE100 scores and pin the verified r2 environments | 2913459 | 2881066 | 0 | 9166 | 2922625 | 1.7782 | 0.0360 |
| Test interleaved mask arithmetic on real long DSA packets | 1084142 | 1065525 | 0 | 3755 | 1087897 | 0.7253 | 0.0305 |
| Launch the paired gate and latent helper replay | 1504395 | 1486741 | 0 | 3359 | 1507754 | 0.8703 | 0.0306 |
| Scope the GDP signal experiment to its 28 compatible projection layouts | 599922 | 595134 | 0 | 2023 | 601945 | 0.3573 | 0.0162 |
| Compare late expert reads without markers and verify routes | 1303198 | 1292890 | 0 | 2622 | 1305820 | 0.7045 | 0.0186 |
| Bound the long index stream and validate multi-lag GDP timing | 4305743 | 4123544 | 0 | 8990 | 4314733 | 3.4666 | 0.0307 |
| Check GDP lag and head exchange in uninterrupted T4096 traces | 5763628 | 5618726 | 0 | 14734 | 5778362 | 3.9961 | 0.0338 |
| Separate histogram kernel time from dispatch variation in full adjacent windows | 4276852 | 4210573 | 0 | 9645 | 4286497 | 2.6003 | 0.0204 |
| Compare four dense layers and assess a narrower short-prompt schedule | 7582162 | 7504043 | 0 | 14824 | 7596986 | 4.2195 | 0.0281 |
| Profile million-token decode selection after bitmap scans | 10573998 | 10476730 | 0 | 18977 | 10592975 | 5.7279 | 0.0381 |
| Model KV bank loads on captured long prompts and repeated source rows | 9225880 | 9136709 | 0 | 18427 | 9244307 | 5.1051 | 0.0354 |
| Prototype a reversible BF16 cache layout for periodic attention hits | 16319906 | 16191372 | 0 | 26799 | 16346705 | 8.5768 | 0.0542 |
| Validate dual-page SFPU scores on recorded masks and check PACK ownership | 14292536 | 14208479 | 0 | 23504 | 14316040 | 7.2960 | 0.0558 |
| Test GDP W1 distribution over 16 or 24 helpers and a fourth input slot | 3995188 | 3966787 | 0 | 5450 | 4000638 | 2.0319 | 0.0202 |
| Test B16 idle experts on partial and noncontiguous schedules | 3966544 | 3906510 | 0 | 12316 | 3978860 | 2.5355 | 0.0646 |
| Cross-check peer read schedules on all prompt experts | 867627 | 848575 | 0 | 3564 | 871191 | 0.6344 | 0.0157 |
| Validate 24-page score lookahead for million-token attention | 3486430 | 3312797 | 0 | 10518 | 3496948 | 3.1349 | 0.0290 |
| Check KV bank permutation on full prompt cache updates | 4447890 | 4342054 | 0 | 12009 | 4459899 | 3.0639 | 0.0210 |
| Bound sensitivity of truncated continuations to router and residual precision | 5793692 | 5696347 | 0 | 18288 | 5811980 | 3.7888 | 0.0354 |
| Optimize admission of simultaneous medium prompts at 16 users | 19008087 | 18851010 | 0 | 52547 | 19060634 | 10.8989 | 0.0918 |
| Preserve CPU expert GEMM dimensions in continuation-only diagnostics | 4464607 | 4426886 | 0 | 10728 | 4475335 | 2.5016 | 0.0194 |
| Overlap radix histograms with waiting on long attention scores | 10218856 | 10167623 | 0 | 21027 | 10239883 | 5.3180 | 0.0442 |
| Prefetch tagged expert weights while reading adjacent activations | 4875620 | 4852033 | 0 | 5421 | 4881041 | 2.3463 | 0.0239 |
| Validate three-block credits in the index relay | 2632671 | 2620386 | 0 | 4297 | 2636968 | 1.3183 | 0.0161 |
| Keep DSA input weights resident across medium prompt windows | 4447832 | 4428702 | 0 | 5875 | 4453707 | 2.1595 | 0.0249 |
| Join DSA output for 256 rows with next 384-row input | 3558667 | 3534449 | 0 | 5741 | 3564408 | 1.8372 | 0.0303 |
| Quantify matrix input, activation and weight contributions to tool-response KL | 3706888 | 3688440 | 0 | 5266 | 3712154 | 1.8336 | 0.0450 |
| Validate inline recurrent checkpoints on served stagger and recorded turns | 3169674 | 3156247 | 0 | 4557 | 3174231 | 1.5522 | 0.0333 |
| Compare single-token vs wide prefill with intermediate B1 state captures | 4125304 | 3988483 | 0 | 7501 | 4132805 | 2.9900 | 0.0321 |
| Qualify the extended conversation profile for worker and API validation | 5648705 | 5548436 | 0 | 12344 | 5661049 | 3.5153 | 0.0347 |
| Ragged 16-user full KV capacity and cold replay | 5688975 | 5573639 | 0 | 15556 | 5704531 | 3.7744 | 0.0571 |
| Exercise 245760 conversation profile through release entry points | 1980033 | 1942368 | 0 | 8777 | 1988810 | 1.4293 | 0.0157 |
| Assess ordered append in the DSA mask reader | 7198373 | 7009929 | 0 | 15225 | 7213598 | 4.9205 | 0.0351 |
| Localize expert routing errors in recorded decode states | 6766849 | 6693745 | 0 | 15586 | 6782435 | 3.8858 | 0.0324 |
| FP32 prompt state through the fused prefill layers | 6700625 | 6642516 | 0 | 15969 | 6716594 | 3.7606 | 0.0298 |
| Verify B1 replicated GDP columns against unmarked timing | 8499313 | 8438940 | 0 | 14908 | 8514221 | 4.4549 | 0.0360 |
| Account for replicated GDP columns and stage them in serving | 8159507 | 8117369 | 0 | 17683 | 8177190 | 4.2914 | 0.0485 |
| Share the long-prompt index pilot across sixteen scan readers | 2592365 | 2577574 | 0 | 3439 | 2595804 | 1.2869 | 0.0354 |
| Probe GDP sender dependencies and packet header reuse | 1874910 | 1851129 | 0 | 4876 | 1879786 | 1.1257 | 0.0276 |
| Retain DSA output weights above 256 prompt rows | 9144427 | 8786230 | 0 | 19641 | 9164068 | 7.1657 | 0.0473 |
| Measure PACK blending on real P811008 index work | 2035596 | 2009675 | 0 | 6940 | 2042536 | 1.2888 | 0.0142 |
| Compare T4096 projection timing and validate Unicode output | 16534841 | 16381062 | 0 | 37797 | 16572638 | 9.2945 | 0.0758 |
| Test ten-bit source rounding for recurrent GDP updates | 6509541 | 6438746 | 0 | 11938 | 6521479 | 3.6194 | 0.0263 |
| Validate faster full-vocabulary sampling on saved logits | 5494731 | 5461310 | 0 | 11166 | 5505897 | 2.8985 | 0.0276 |
| Test integrated sparse attention and examine prompt startup | 4368126 | 4329307 | 0 | 6255 | 4374381 | 2.2925 | 0.0253 |
| Compare short prompt gate and expert scheduling at full model width | 5403100 | 5241923 | 0 | 9363 | 5412463 | 3.7607 | 0.0267 |
| Gather and tile expert activation rows on three idle workers | 7992476 | 7800882 | 0 | 21841 | 8014317 | 5.5267 | 0.0534 |
| Measure T4096 router projections and paired transactions | 4504362 | 4432605 | 0 | 17076 | 4521438 | 3.0301 | 0.0263 |
| Compare paired gate and latent reads across 28 expert layers | 2915147 | 2879262 | 0 | 12252 | 2927399 | 1.9289 | 0.0217 |
| Validate B16 attention return and concurrent router startup | 3800970 | 3763926 | 0 | 10767 | 3811737 | 2.2326 | 0.0212 |
| Pipeline prompt residual transfers on the expert helpers | 3986877 | 3946314 | 0 | 10283 | 3997160 | 2.3143 | 0.0182 |
| Split prompt and continuation rounding on tool histories | 5481040 | 5350902 | 0 | 12681 | 5493721 | 3.6887 | 0.0322 |
| Overlap QK convolution with value projection in recurrent decode | 5600335 | 5550811 | 0 | 12704 | 5613039 | 3.1247 | 0.0329 |
| Stage sparse expert columns in two waves at key retirement | 3469151 | 3393044 | 0 | 9039 | 3478190 | 2.3276 | 0.0306 |
| Combine B16 expert startup and attention return without profiling | 2994577 | 2948815 | 0 | 9886 | 3004463 | 1.9411 | 0.0222 |
| Spend bounded decode credits before admitting a long cold prompt | 9384507 | 9201791 | 0 | 23302 | 9407809 | 6.0745 | 0.0526 |
| Validate dense FFN weight retention at all five prompt sizes | 12145127 | 12042683 | 0 | 22026 | 12167153 | 6.5177 | 0.0464 |
| Verify combined latency candidates across all 72 layers | 8680633 | 8618398 | 0 | 14133 | 8694766 | 4.5106 | 0.0316 |
| Measure lookup-to-sampler cycles on live HTTP token reads | 18282871 | 18156066 | 0 | 38402 | 18321273 | 9.8129 | 0.0658 |
| Replay page-dependent KV bank order on eight real attention histories | 9725883 | 9684536 | 0 | 15304 | 9741187 | 4.8168 | 0.0304 |
| Identify the exact sparse cutoff and final IDs in two passes | 12736456 | 12671899 | 0 | 16076 | 12752532 | 6.2283 | 0.0686 |
| Pipe 32-row GDP output through the prompt TP helpers at T128 | 876638 | 838053 | 0 | 3274 | 879912 | 0.7749 | 0.0281 |
| Match server interval clocks to the exact device step | 3271006 | 3040223 | 0 | 12840 | 3283846 | 3.5760 | 0.0373 |
| Choose prompt expert schedule and isolate the cost of cold HTTP admission | 11629940 | 11360090 | 0 | 26940 | 11656880 | 7.7804 | 0.0565 |
| Check suffix-only fp32 position maps and long agent replay | 4532570 | 4472004 | 0 | 18639 | 4551209 | 3.0189 | 0.0349 |
| Pipeline vocabulary weight fetch and readout across DRAM banks | 12238885 | 12089522 | 0 | 30732 | 12269617 | 7.2600 | 0.0675 |
| Qualify physical K and V row placement on the million-token profile | 12612186 | 12499679 | 0 | 20535 | 12632721 | 6.7213 | 0.0608 |
| Reduce expert projection rounding at the existing gate precision | 3703072 | 3636861 | 0 | 7251 | 3710323 | 2.2745 | 0.0221 |
| Start expert normalization on 64 incoming rows | 7184333 | 7109502 | 0 | 19601 | 7203934 | 4.2265 | 0.0474 |
| Verify HTTP token identity and measure stalls between streamed events | 9876073 | 9804420 | 0 | 17514 | 9893587 | 5.1956 | 0.0435 |
| Combine verified HTTP admission with faster full-prompt expert transfers | 4200830 | 4181001 | 0 | 5239 | 4206069 | 2.0406 | 0.0195 |
| Read next expert weights into three separate slots and bound shorter prompts | 8511117 | 8457540 | 0 | 13830 | 8524947 | 4.3648 | 0.0344 |
| Preserve ten fraction bits in the tensor-parallel expert partials | 3545243 | 3461905 | 0 | 8921 | 3554164 | 2.4083 | 0.0475 |
| Quantify prompt bottlenecks and verify attention overlap | 3950006 | 3761194 | 0 | 13615 | 3963621 | 3.5596 | 0.0507 |
| Expose tiled input and the first adjacent projection through the serving adapter | 6707397 | 6580495 | 0 | 17044 | 6724441 | 4.3292 | 0.0450 |
| Trace excess KL in the complete 720-token tool reply | 14887253 | 14737532 | 0 | 34937 | 14922190 | 8.4903 | 0.0924 |
| Control recurrent source rounding on the served path | 5204140 | 5170438 | 0 | 12427 | 5216567 | 2.8349 | 0.0345 |
| Find the first expert mismatch for each high-KL prediction | 4469903 | 4369292 | 0 | 11582 | 4481485 | 3.0159 | 0.0382 |
| Benchmark fused medium prompt expert schedules against per-layer FP32 | 5467682 | 5269373 | 0 | 11599 | 5479281 | 4.1582 | 0.0398 |
| Bound intermediate-context scan time from measured full admissions | 7810682 | 7697629 | 0 | 14579 | 7825261 | 4.5666 | 0.0453 |
| Try six-shard sparse attention at the native 245760-token table width | 8608047 | 8537064 | 0 | 16625 | 8624672 | 4.6477 | 0.0391 |
| Benchmark neighboring index-page transfers over six disjoint paths | 10937290 | 10883989 | 0 | 15533 | 10952823 | 5.4013 | 0.0481 |
| Select expert reads independently for 1024- and 2048-row traces | 14270555 | 14141102 | 0 | 22308 | 14292863 | 7.5844 | 0.0901 |
| Hold the FP32 prompt update in destination registers | 2523425 | 2396683 | 0 | 7655 | 2531080 | 2.2788 | 0.0375 |
| Overlap shared index reads with tiling and measure million-profile L1 | 5443957 | 5308690 | 0 | 14383 | 5458340 | 3.7809 | 0.0386 |
| Compare attention candidate ordering and refresh the measured checkpoint | 7465093 | 7383773 | 0 | 22964 | 7488057 | 4.5226 | 0.0604 |
| Widen gated activations before GDP output projection | 4892076 | 4853461 | 0 | 12932 | 4905008 | 2.7676 | 0.0344 |
| Locate first routing changes in agent suffix against exact FP32 | 3832515 | 3778123 | 0 | 8026 | 3840541 | 2.2674 | 0.0187 |
| Validate four-way score consumption at ties and across whole prompt chunks | 3439428 | 3367798 | 0 | 5713 | 3445141 | 2.1487 | 0.0140 |
| Audit complete tool and agent KL distributions on fixed teacher IDs | 4132195 | 4065379 | 0 | 10050 | 4142245 | 2.5627 | 0.0250 |
| Audit B16 expert timing, validate complete session scorer and compare long rank pilots | 7540820 | 7489535 | 0 | 19170 | 7559990 | 4.1729 | 0.0494 |
| Combine ordered candidate selection with projection overlap at long context | 6906030 | 6859752 | 0 | 12868 | 6918898 | 3.6288 | 0.0315 |
| Check prompt cost of GDP replicas and bound shared activation precision | 7102877 | 7000009 | 0 | 25067 | 7127944 | 4.6256 | 0.0503 |
| Preserve ten fraction bits inside the shared decode expert | 16759382 | 16649577 | 0 | 32891 | 16792273 | 8.8539 | 0.0684 |
| Parallelize three stream updates at the end of single-user GDP | 6007284 | 5906796 | 0 | 10545 | 6017829 | 3.5884 | 0.0330 |
| Release attention queries independently and interleave late projection reads | 6459792 | 6381167 | 0 | 13504 | 6473296 | 3.7216 | 0.0304 |
| Verify PACK scoring against MATH at seven context lengths | 4392855 | 4288602 | 0 | 7219 | 4400074 | 2.8382 | 0.0203 |
| Combine verified prompt and decode changes in both conversation pools | 5506844 | 5395232 | 0 | 16795 | 5523639 | 3.7228 | 0.0446 |
| Measure captured attention and bound dense activation traffic | 562564 | 549326 | 0 | 2729 | 565293 | 0.4348 | 0.0096 |
| Build a higher-precision dense activation trial | 4687150 | 4637214 | 0 | 14239 | 4701389 | 2.8239 | 0.0260 |
| Verify sampler rotation across user counts and penalties | 1082678 | 1069338 | 0 | 2072 | 1084750 | 0.6173 | 0.0050 |
| Check compiled dense kernels and exchange layout | 4326408 | 4274501 | 0 | 13172 | 4339580 | 2.6519 | 0.0250 |
| Move short-prompt expert selections into planner L1 and split weight traffic | 4979522 | 4930180 | 0 | 12552 | 4992074 | 2.8689 | 0.0301 |
| Integrate TP partial and dense activation precision | 6429003 | 6361304 | 0 | 15199 | 6444202 | 3.6941 | 0.0456 |
| Check million-token accuracy and precision propagation through launcher and direct probes | 5864722 | 5794025 | 0 | 16144 | 5880866 | 3.5289 | 0.0407 |
| Pass short-prompt scores to selectors in L1 and check overlap | 8275976 | 8076414 | 0 | 12733 | 8288709 | 5.3364 | 0.0395 |
| Bound GDP input precision and four-tap history error | 4387832 | 4301503 | 0 | 9828 | 4397660 | 2.8044 | 0.0273 |
| Cross-check all 512 positions at 245248 against the new FP32 reference | 5375462 | 5328908 | 0 | 11600 | 5387062 | 2.9680 | 0.0335 |
| Probe 16-bit hardware transport for GDP projections and history | 10998308 | 10920911 | 0 | 22793 | 11021101 | 5.8993 | 0.0605 |
| Validate binary16 GDP output reductions and scale the convolution taps | 13748835 | 13679342 | 0 | 18769 | 13767604 | 6.7784 | 0.0517 |
| Implement matched GDP W1, tap and history formats in the fused decoder | 8695735 | 8570497 | 0 | 15454 | 8711189 | 5.0483 | 0.0406 |
| Test three-slot handoff across adjacent long-context query groups | 8953723 | 8846506 | 0 | 20903 | 8974626 | 5.2325 | 0.0695 |
| Fix per-core argument counts in cached expert relay schedules | 3725422 | 3677464 | 0 | 8259 | 3733681 | 2.1850 | 0.0236 |
| Verify GDP history across compact, batched and ordered prompt layers | 1508573 | 1449985 | 0 | 5934 | 1514507 | 1.2861 | 0.0308 |
| Time gate splitting and batched projection startup on the release stack | 2430075 | 2367084 | 0 | 7883 | 2437958 | 1.7661 | 0.0289 |
| Bound and prototype ten-bit normalized activations for GDP W1 | 11154196 | 10967874 | 0 | 27839 | 11182035 | 6.9913 | 0.0999 |
| Check wider W1 layout and summarize paired expert and attention timings | 9628718 | 9458946 | 0 | 20548 | 9649266 | 5.9637 | 0.0462 |
| Integrate and test wider normalized GDP inputs across decode and prompt | 11305876 | 11220589 | 0 | 21179 | 11327055 | 6.0177 | 0.0614 |
| Bound direct TP sender staging for GDP at 16 users | 12510702 | 12380887 | 0 | 26471 | 12537173 | 7.0497 | 0.1178 |
| Check direct GDP sender layouts on tall B16 and measure configuration stalls | 3731725 | 3647893 | 0 | 12480 | 3744205 | 2.6290 | 0.0567 |
| Measure 173 KiB configuration ring in standard B1 and B16, unmarked and marked | 5087562 | 5022634 | 0 | 9249 | 5096811 | 2.8984 | 0.0306 |
| Test two-column activation multicasts on full prompt experts | 5905803 | 5848478 | 0 | 12533 | 5918336 | 3.2993 | 0.0336 |
| Qualify folded short prompts and idle B16 bypass with overlapping startup | 7385446 | 7329035 | 0 | 14529 | 7399975 | 3.9641 | 0.0414 |
| Combine paired GDP and expert gains and validate the million-token scoring path | 6551807 | 6402644 | 0 | 12406 | 6564213 | 4.2506 | 0.0471 |
| Measure 24-tile and single-window vocabulary reads in traced decode | 13746384 | 13575015 | 0 | 30922 | 13777306 | 8.0378 | 0.0841 |
| Assess partial batches and speculative verification on the SWE call history | 11048070 | 10972617 | 0 | 17998 | 11066068 | 5.7126 | 0.0474 |
| Check duplex GDP send progress and folded normalization in fused 4096-row layers | 16944656 | 16846500 | 0 | 30652 | 16975308 | 8.7499 | 0.0816 |
| Project vLLM watermark behavior with active decodes hidden during prefill | 2678782 | 2668452 | 0 | 2899 | 2681681 | 1.2660 | 0.0117 |
| Integrate DSA entry and TP exits into the 512-row rolling scans | 3238441 | 3168679 | 0 | 13088 | 3251529 | 2.3491 | 0.0742 |
| Protect ongoing conversation decodes at KV admission and bound headroom by remaining output | 5895864 | 5613070 | 0 | 14271 | 5910135 | 5.0784 | 0.0547 |
| Reconstruct the million-token index and sparse attention pipeline limits | 13576926 | 13371417 | 0 | 37069 | 13613995 | 8.4754 | 0.0900 |
| Reuse the decode weight staging allocation for deeper prompt index queues | 7628073 | 7574417 | 0 | 19638 | 7647711 | 4.2445 | 0.0495 |
| Measure why neighboring attention relays stall and verify ranking across full windows | 1378381 | 1369296 | 0 | 1852 | 1380233 | 0.6945 | 0.0076 |
| Refresh served, accuracy and timing checkpoints against the frozen run spec | 1364116 | 1357117 | 0 | 2373 | 1366489 | 0.6938 | 0.0057 |
| Estimate lower mean time to first token at 4096 with bounded decode groups | 2644545 | 2633243 | 0 | 2935 | 2647480 | 1.2611 | 0.0157 |
| Audit B16 expert weight and activation transfers across both on-chip networks | 8732585 | 8639347 | 0 | 15882 | 8748467 | 4.8369 | 0.0502 |
| Compare higher-precision prompt accumulation with six fixed fp32 histories | 3281629 | 3230493 | 0 | 5530 | 3287159 | 1.9225 | 0.0195 |
| Keep T128 expert projection and weighted products in L1 | 7535730 | 7435518 | 0 | 15302 | 7551032 | 4.3880 | 0.0416 |
| Share the W2 output buffer with the remote address in the dense prompt pipeline | 8833778 | 8730959 | 0 | 26846 | 8860624 | 5.3888 | 0.0717 |
| Measure long sequential ingress with progress on completed decode blocks | 3397344 | 3345248 | 0 | 11482 | 3408826 | 2.2141 | 0.0306 |
| Extend direct four-way sparse indexing to 49152 with decode scratch | 10904010 | 10800648 | 0 | 26893 | 10930903 | 6.2229 | 0.0775 |
| Test parallel expert ranking and short prefill weight packet size | 6719938 | 6672485 | 0 | 16620 | 6736558 | 3.7134 | 0.0389 |
| Check combined candidate against the serving and memory contracts | 3367286 | 3343947 | 0 | 6683 | 3373969 | 1.7916 | 0.0258 |
| Measure B1 and B16 at the full server page-table width and worker capacity | 11921754 | 11855488 | 0 | 21331 | 11943085 | 6.1256 | 0.0552 |
| Check scaled GDP history representation for prompt and decode | 13260018 | 13099653 | 0 | 30263 | 13290281 | 7.7333 | 0.0580 |
| Overlap the first selected expert weight reads with the remaining selectors at B16 | 8615968 | 8532603 | 0 | 15367 | 8631335 | 4.6946 | 0.0351 |
| Verify scaled half packing, round trip and subnormal behavior on all four chips | 18888211 | 18772421 | 0 | 38495 | 18926706 | 9.9751 | 0.0803 |
| Correct midpoint rounding and compare FPU and SFPU convolution | 8138386 | 8066572 | 0 | 14312 | 8152698 | 4.3736 | 0.0393 |
| Validate replay inputs before mesh allocation and test per-bank traffic balance | 5541289 | 5471737 | 0 | 20874 | 5562163 | 3.5801 | 0.0570 |
| Audit C4 HTTP and GDP trials | 1532205 | 1509235 | 0 | 2966 | 1535171 | 0.9061 | 0.0136 |
| Integrate column waves in release runner | 4233964 | 4096669 | 0 | 13248 | 4247212 | 3.2669 | 0.0432 |
| Align projected history rounding and convolution operand precision | 6029299 | 5848551 | 0 | 22825 | 6052124 | 4.6984 | 0.0529 |
| Study combined B1 sparse reads and 32K index overlap | 16100617 | 15917415 | 0 | 34162 | 16134779 | 9.1991 | 0.0740 |
| Measure folded GDP and bound dense causal DSA prompt cost | 2970556 | 2944680 | 0 | 4834 | 2975390 | 1.5782 | 0.0112 |
| Test high-plane prompt reads on the second NoC | 8884381 | 8817908 | 0 | 17687 | 8902068 | 4.7664 | 0.0377 |
| Share resident queries across four sparse attention readers at long prefixes | 9884578 | 9821709 | 0 | 17148 | 9901726 | 5.1176 | 0.0348 |
| Validate resident-query program and review integrated B1 vocabulary gains | 7425087 | 7383634 | 0 | 15301 | 7440388 | 3.8971 | 0.0318 |
| Refresh outcomes and compare partial expert products at T4096 | 10660827 | 10504845 | 0 | 20409 | 10681236 | 6.2662 | 0.0428 |
| Overlap neighboring projection programs for packed 128-token prompts | 18301277 | 18043033 | 0 | 44548 | 18345825 | 11.0651 | 0.0940 |
| Freeze supplemental fp32 control inputs and expose reproducible release checks | 9752270 | 9609026 | 0 | 31992 | 9784262 | 6.2692 | 0.0621 |
| Pipeline independent expert scores and send selections to the T4096 planner | 6295074 | 6199136 | 0 | 16318 | 6311392 | 3.8999 | 0.0356 |
| Balance the two NoC loaders for shared key pages | 6196820 | 6116611 | 0 | 16811 | 6213631 | 3.7608 | 0.0329 |
| Bind the fused attention entry and TP drains in the million adapter | 7280085 | 7183384 | 0 | 19041 | 7299126 | 4.4086 | 0.0407 |
| Parallelize the B1 shared rank sum and expert residual | 16018481 | 15867936 | 0 | 38723 | 16057204 | 9.1005 | 0.0762 |
| Prioritize ready expert peers and isolate their virtual channel | 4909801 | 4835949 | 0 | 10921 | 4920722 | 2.9620 | 0.0291 |
| Fit 24-page lookahead in the three-slot relay workspace | 8033684 | 7939298 | 0 | 21964 | 8055648 | 4.8094 | 0.0420 |
| Compare matching 245631-token HTTP boundaries against the fp32 teacher | 3887003 | 3845145 | 0 | 5655 | 3892658 | 2.0991 | 0.0118 |
| Accelerate B1 normalization and scale delivery | 6445742 | 6396973 | 0 | 16295 | 6462037 | 3.6007 | 0.0333 |
| Verify the rolling layout at the native 245760-token context | 9512545 | 9391793 | 0 | 17062 | 9529607 | 5.4052 | 0.0439 |
| Verify pending reruns and quantify the remaining session accuracy defect | 10975945 | 10891259 | 0 | 26017 | 11001962 | 6.0747 | 0.0524 |
| Propagate reservation and inline prefix settings to the five-turn replay | 20233110 | 20131362 | 0 | 33359 | 20266469 | 10.2009 | 0.0726 |
| Pin common serving and validation schedules for a release candidate | 13061145 | 12927729 | 0 | 29707 | 13090852 | 7.4267 | 0.0992 |
| Reduce duplicated work in the long attention pilot | 6366984 | 6286931 | 0 | 19709 | 6386693 | 3.9436 | 0.0709 |
| Compare tagged NoC paths for prompt expert weights | 12558957 | 12443001 | 0 | 24374 | 12583331 | 6.8798 | 0.1083 |
| Test alternative NoC assignment for attention readers | 2090118 | 2058127 | 0 | 3945 | 2094063 | 1.2370 | 0.0284 |
| Refresh stage gaps and precision evidence at the 37-hour checkpoint | 2250284 | 2230640 | 0 | 4605 | 2254889 | 1.2336 | 0.0258 |
| Validate B16 early rank delivery and GDP history arithmetic | 4822518 | 4782611 | 0 | 7772 | 4830290 | 2.5432 | 0.0449 |
| Expose the score-first sampler in offline and HTTP profiles | 1772829 | 1759723 | 0 | 4495 | 1777324 | 0.9885 | 0.0191 |
| Combine sparse expert waves with the served sampler and score schedule | 6637004 | 6604669 | 0 | 11695 | 6648699 | 3.3683 | 0.0590 |
| Validate native precision and reversed convolution against exact products | 7110625 | 7071038 | 0 | 11612 | 7122237 | 3.6096 | 0.0527 |
| Explain the reversed gain on the full B1 attention trace | 5337947 | 5309957 | 0 | 7853 | 5345800 | 2.6620 | 0.0373 |
| Integrate and replay the three-core B1 residual sum | 10274877 | 10240831 | 0 | 11072 | 10285949 | 4.8116 | 0.0805 |
| Verify candidate audit configuration and reject cross-profile drift | 5167390 | 5109891 | 0 | 6337 | 5173727 | 2.7574 | 0.0379 |
| Verify full-pool measurement coverage and B16 stage floors | 4230729 | 4079898 | 0 | 11512 | 4242241 | 3.2991 | 0.0684 |
| Compare B1 sparse overlap with staged and two-wave transfers | 1571046 | 1548206 | 0 | 7759 | 1578805 | 1.1124 | 0.0297 |
| Check T4096 projection conversion and audit the served SWE setup | 5186561 | 5063332 | 0 | 15198 | 5201759 | 3.6191 | 0.0509 |
| Check T128 folded GDP, carry and split vocabulary on the full pool | 10620612 | 10444282 | 0 | 24087 | 10644699 | 6.5518 | 0.0656 |
| Evaluate grouped sparse index reads at 811008 and 1044480 | 781306 | 773168 | 0 | 1015 | 782321 | 0.4150 | 0.0040 |
| Evaluate grouped sparse index reads on eight 811008-token histories | 6511804 | 6458636 | 0 | 11034 | 6522838 | 3.4502 | 0.0326 |
| Integrate fused 384-row projection timings and plan matched long scans | 4094963 | 4070614 | 0 | 7386 | 4102349 | 2.1185 | 0.0237 |
| Verify full million-token carry with KV bank rotation | 4088690 | 4047987 | 0 | 5917 | 4094607 | 2.1815 | 0.0437 |
| Check partial expert tiles, packed attention and the revised GDP simulation | 4127046 | 4089423 | 0 | 7538 | 4134584 | 2.2383 | 0.0319 |
| Test the effect of GDP input precision on the last 512 positions | 10384284 | 10211450 | 0 | 18323 | 10402607 | 6.2002 | 0.0613 |
| Increase prompt selector parallelism and measure 4096-row GDP cadence | 3620330 | 3588252 | 0 | 7952 | 3628282 | 2.0100 | 0.0284 |
| Verify projection traffic and ranking controls on 4096-row layers | 7924108 | 7865480 | 0 | 13215 | 7937323 | 4.1438 | 0.0363 |
| Compare three-block index transfers and prepare exact boundary checks | 4705341 | 4672357 | 0 | 14195 | 4719536 | 2.7006 | 0.0301 |
| Validate low-plane T128 reads, matched attention boundaries and combined HTTP flags | 3978389 | 3963479 | 0 | 5733 | 3984122 | 1.9340 | 0.0234 |
| Check fused attention edges over 1048064 tokens and combined prompt serving | 8259779 | 8219707 | 0 | 9010 | 8268789 | 3.9689 | 0.0297 |
| Defer B16 attention output reads until the index scan has consumed its keys | 3119293 | 3078324 | 0 | 8131 | 3127424 | 1.8843 | 0.0370 |
| Check twin attention projections through position 1048575 | 1105165 | 1088703 | 0 | 3190 | 1108355 | 0.6948 | 0.0173 |
| Compare medium prefill expert traffic across two chunk sizes | 2785918 | 2753549 | 0 | 6968 | 2792886 | 1.6391 | 0.0312 |
| Verify idle histogram reuse with three relay slots | 588722 | 583078 | 0 | 2211 | 590933 | 0.3668 | 0.0109 |
| Move low-plane reads to selected activation writers for 4096 rows | 1229538 | 1219259 | 0 | 4555 | 1234093 | 0.7521 | 0.0173 |
| Check long-session routing and logits with the extended scan | 2475760 | 2456885 | 0 | 5042 | 2480802 | 1.3354 | 0.0336 |
| Trace 245K KL failures to specific teacher positions | 2636513 | 2618156 | 0 | 4826 | 2641339 | 1.3872 | 0.0305 |
| Measure chained score relay with 811008 cached tokens | 956057 | 949956 | 0 | 3595 | 959652 | 0.5726 | 0.0125 |
| Test early activation gathers during expert output | 1302070 | 1291490 | 0 | 2185 | 1304255 | 0.6886 | 0.0106 |
| Choose a 2048-row expert schedule from paired traces | 2047013 | 2034615 | 0 | 4006 | 2051019 | 1.0733 | 0.0296 |
| Verify exact lane coverage and fixed KL across late prefill boundaries | 642464 | 638526 | 0 | 892 | 643356 | 0.3226 | 0.0202 |
| Compare projection return and expert transfer controls at B16 | 2298320 | 2284495 | 0 | 3097 | 2301417 | 1.1483 | 0.0320 |
| Expose B16 half-row activation delivery in the worker | 2760747 | 2744992 | 0 | 4874 | 2765621 | 1.4190 | 0.0512 |
| Measure 7680-page rolling projections at six prefill boundaries | 3344563 | 3330844 | 0 | 4326 | 3348889 | 1.6151 | 0.0426 |
| Compare six fixed teacher traces with wide GDP gates | 5846256 | 5729780 | 0 | 7806 | 5854062 | 3.5360 | 0.0555 |
| Benchmark activation hold schedules on 128-row experts | 6492834 | 6416134 | 0 | 10342 | 6503176 | 3.5937 | 0.0479 |
| Check dense L1 reuse against the million-profile control | 1464794 | 1453726 | 0 | 1402 | 1466196 | 0.7261 | 0.0117 |
| Check concurrent and solo logits for short and 32K teachers | 5258209 | 5210589 | 0 | 7864 | 5266073 | 2.7798 | 0.0342 |
| Reproduce the terminal context test from the canonical full teacher | 2255213 | 2240654 | 0 | 6564 | 2261777 | 1.2753 | 0.0278 |
| Check higher-precision shared FFNs over six fixed teachers | 4397871 | 4377763 | 0 | 6858 | 4404729 | 2.1863 | 0.0396 |
| Separate GDP gain transport and expert lookahead in single-user decode | 1919177 | 1915634 | 0 | 1647 | 1920824 | 0.8605 | 0.0140 |
| Check tied selections at the direct index cutoffs | 2479463 | 2465312 | 0 | 5301 | 2484764 | 1.3114 | 0.0145 |
| Validate the combined schedules through every release action | 3602111 | 3570534 | 0 | 5244 | 3607355 | 1.8906 | 0.0419 |
| Compare distributed expert selection at B16 C32768 | 2818962 | 2800920 | 0 | 6447 | 2825409 | 1.5226 | 0.0325 |
| Reduce long GDP edge packets and compact query rows before gate multiplication | 943591 | 940625 | 0 | 689 | 944280 | 0.4275 | 0.0143 |
| Measure gate delivery on short expert panels | 2937098 | 2912303 | 0 | 2636 | 2939734 | 1.4687 | 0.0518 |
| Check short panel read sizes and routed precision compatibility | 431744 | 414189 | 0 | 1900 | 433644 | 0.3821 | 0.0190 |
| Combine 16 KiB read packets with route and plane reuse | 209227 | 205170 | 0 | 1134 | 210361 | 0.1599 | 0.0119 |
| Qualify combined two-network short reads and dense accuracy | 1305618 | 1284361 | 0 | 3285 | 1308903 | 0.8152 | 0.0418 |
| Measure B16 decode instrumentation cost at both target contexts | 1148246 | 1131327 | 0 | 2264 | 1150510 | 0.6784 | 0.0233 |
| Measure queueing for 16 simultaneous million-context HTTP clients | 1278899 | 1261599 | 0 | 4915 | 1283814 | 0.8396 | 0.0424 |
| Validate million-client admission accounting and T128 route placement | 2569494 | 2499777 | 0 | 4445 | 2573939 | 1.7354 | 0.0346 |
| Combine pilot pooling with full rolling paired attention and projection edges | 3495516 | 3387053 | 0 | 5977 | 3501493 | 2.4616 | 0.0323 |
| Validate six-shard pilot variants and wide GDP transport | 3877235 | 3832598 | 0 | 7593 | 3884828 | 2.1939 | 0.0332 |
| Compare chained relay on exact sparse attention windows | 1895110 | 1888249 | 0 | 2344 | 1897454 | 0.9039 | 0.0135 |
| Verify paired attention packet balance and projection histories | 4782070 | 4663280 | 0 | 6144 | 4788214 | 3.0614 | 0.0234 |
| Diagnose scaled history mismatch at position 17 | 7217367 | 7144194 | 0 | 12643 | 7230010 | 3.9488 | 0.0460 |
| Restore both BF16 sources before decay broadcast in the binary16 kernel | 4536967 | 4496007 | 0 | 9616 | 4546583 | 2.5107 | 0.0300 |
| Verify history fix in B1 and B2 through B16 plus prefix alignment | 2698101 | 2677528 | 0 | 6221 | 2704322 | 1.4844 | 0.0208 |
| Check three-phase attention dispatch and all previous source controls | 5734977 | 5656289 | 0 | 10854 | 5745831 | 3.3262 | 0.0412 |
| Check B16 lane routing and ordered sparse attention replays | 4744888 | 4603832 | 0 | 11814 | 4756702 | 3.4425 | 0.0276 |
| Check five and twelve protected GDP inputs at fixed accuracy spans | 3495886 | 3441748 | 0 | 7679 | 3503565 | 2.1170 | 0.0156 |
| Check recurrent alignment and T128 gates across 28 layers | 9396440 | 9301627 | 0 | 11675 | 9408115 | 4.9462 | 0.0297 |
| Prepare reproducible acceptance run across the four deployment profiles | 4573364 | 4552080 | 0 | 8741 | 4582105 | 2.3407 | 0.0204 |
| Compare high and low plane delivery and combined activation reads | 2848454 | 2828424 | 0 | 3292 | 2851746 | 1.4233 | 0.0104 |
| Stage 32-row dense attention pages once and check all tail lengths | 10128006 | 9983798 | 0 | 18003 | 10146009 | 5.8673 | 0.0664 |
| Count candidate bins during resident attention transfers | 3239575 | 3150280 | 0 | 15067 | 3254642 | 2.5772 | 0.0394 |
| Reuse bank addresses for T4096 expert products | 5008138 | 4913652 | 0 | 21045 | 5029183 | 3.5631 | 0.0420 |
| Preserve GDP rank products in long and short prompt windows | 8000123 | 7920062 | 0 | 22645 | 8022768 | 4.7143 | 0.0562 |
| Retain sparse K and V rows across adjacent prompt windows | 8527647 | 8451503 | 0 | 22091 | 8549738 | 4.8734 | 0.0460 |
| Recover ascending attention IDs after the last shard ranks its tail | 8085272 | 8037813 | 0 | 16227 | 8101499 | 4.2439 | 0.0394 |
| Separate expert summation reads and output writes on idle movers | 6304121 | 6261578 | 0 | 14738 | 6318859 | 3.4345 | 0.0434 |
| Cache NoC coordinates while all selected K and V rows are local | 5672458 | 5641584 | 0 | 10765 | 5683223 | 2.9342 | 0.0319 |
| Route verified attention window settings through vLLM and offline commands | 9896864 | 9857587 | 0 | 16912 | 9913776 | 4.9337 | 0.0880 |
| Reuse atomic command state for eight expert readiness notifications | 2558484 | 2547988 | 0 | 4082 | 2562566 | 1.2664 | 0.0359 |
| Set one default worker schedule and reproducible eval profiles | 6369826 | 6348767 | 0 | 8137 | 6377963 | 3.0335 | 0.0825 |
| Expose resident scan timing choices for whole-prompt comparisons | 5884295 | 5867434 | 0 | 5297 | 5889592 | 2.6937 | 0.0501 |
| Trace FP32 divergences to exact scored positions | 5136697 | 5122279 | 0 | 5348 | 5142045 | 2.3782 | 0.0584 |
| Compare served expert, packed attention and sampler changes with the matched HTTP control | 1737607 | 1716936 | 0 | 1390 | 1738997 | 0.9077 | 0.0395 |
| Audit active trace allocation warning in rolling attention | 310432 | 295824 | 0 | 1304 | 311736 | 0.2874 | 0.0144 |
| Compare B16 expert tail schedules with the unmarked control | 283599 | 275628 | 0 | 1374 | 284973 | 0.2290 | 0.0115 |
| Measure B1 C32768 expert tail trials against the unmarked route log | 2017131 | 1857393 | 0 | 5269 | 2022400 | 2.2316 | 0.0272 |
| Expose three-worker B1 expert residual delivery on staggered servers | 3337559 | 3205580 | 0 | 6633 | 3344192 | 2.6034 | 0.0219 |
| Refresh HTTP comparison and precision evidence with the 17 UTC ledger | 3102500 | 3037128 | 0 | 8888 | 3111388 | 2.0933 | 0.0206 |
| Assess expert readiness and rank timing with T4096 | 474934 | 456398 | 0 | 1162 | 476096 | 0.3773 | 0.0027 |
| Reconcile release evidence and 17 UTC budget | 9345145 | 9134990 | 0 | 21162 | 9366307 | 6.1817 | 0.0472 |
| Validate the 245630-token HTTP boundary against the final 130 FP32 rows | 4475826 | 4433302 | 0 | 4661 | 4480487 | 2.3000 | 0.0143 |
| Verify GPQA prompt text and option order against pinned records before the release run | 1522260 | 1513330 | 0 | 3163 | 1525423 | 0.8033 | 0.0110 |
| Check the 245630 boundary versus both complete 245248 references | 941507 | 938829 | 0 | 1426 | 942933 | 0.4540 | 0.0033 |
| Reproduce and fix page ownership for a partial page at 245630 in physical bucket validation | 3927004 | 3868079 | 0 | 8528 | 3935532 | 2.3598 | 0.0255 |
| Retest the partial-page tail with strict prefix reuse and complete row coverage | 7485220 | 7385793 | 0 | 15647 | 7500867 | 4.3756 | 0.0347 |
| Test register RMS and separate high and low plane credits in fused experts | 10041926 | 9946145 | 0 | 19009 | 10060935 | 5.5051 | 0.0534 |
| Verify default-source identity for release jobs and quantify B16 transfer results | 2482842 | 2446982 | 0 | 8390 | 2491232 | 1.6013 | 0.0144 |
| Verify one-million seeded decode with current vocabulary, relay and packet settings | 9936677 | 9824410 | 0 | 18866 | 9955543 | 5.5825 | 0.0416 |
| Compare key read channels in the 1M TP index scan | 15901848 | 15756589 | 0 | 28926 | 15930774 | 8.6217 | 0.0692 |
| Capture HTTP teacher logits from two real SWE tasks in the vLLM sampler | 14928756 | 14734754 | 0 | 44830 | 14973586 | 9.2391 | 0.1111 |
| Establish the accepted HTTP teacher baseline and verify saved prompts | 4144380 | 4099810 | 0 | 10107 | 4154487 | 2.4008 | 0.0374 |
| Try eight-page attention selection and overlapping expert activations | 4497824 | 4463601 | 0 | 11599 | 4509423 | 2.5232 | 0.0608 |
| Test exact binary16 control transport and compare full teacher spans | 6612514 | 6517155 | 0 | 15478 | 6627992 | 3.9889 | 0.0650 |
| Separate shared tool decisions from divergent continuation errors on the six teachers | 5050862 | 4962510 | 0 | 9583 | 5060445 | 3.0751 | 0.0442 |
| Check batched GDP history alignment and nearest conversion | 6893576 | 6823153 | 0 | 13002 | 6906578 | 3.8127 | 0.0473 |
| Measure FP32 distributions directly through HTTP across all four profiles | 11883072 | 11807021 | 0 | 23658 | 11906730 | 6.2775 | 0.0869 |
| Overlap forwarding of tagged GDP reads with transfer of later weight stripes | 1674492 | 1663619 | 0 | 2155 | 1676647 | 0.8386 | 0.0119 |
| Qualify C10 short and 4096 expert schedules together over HTTP | 6555969 | 6530432 | 0 | 9970 | 6565939 | 3.2153 | 0.0483 |
| Reconcile release geometry, route counts and cumulative qualification time | 4579234 | 4559797 | 0 | 6031 | 4585265 | 2.2207 | 0.0280 |
| Fix reasoning-only replies on the unchanged pinned API suite | 4496726 | 4336080 | 0 | 14939 | 4511665 | 3.6172 | 0.1873 |
| Frozen acceptance 1009fc2c07f · pinned API repeat and standard profile | 1032374 | 1009637 | 0 | 2619 | 1034993 | 0.6905 | 0.0083 |
| Total (elapsed) | 6729655886 | 6662747246 | 0 | 13210115 | 6742866001 | 3724.9734 | 40.8514 |
<!-- cost-end -->

## Experiments from 15:00 UTC, 19 December

### 245248 extended scan failed a fixed KL bound

1797692423, .0603 h vs .08 h estimated, review .028 h. Only change from 1797683131 was extended-scan. Keep it off. The six-shard configuration adds near-threshold score refinement and canonical token order above 32768, changing the winner computation and attention reduction order relative to native compact selection. It improved admission for 245631 by 8.37 s, but the conditional mean KL exceeded .003. All 512 cold and restored predictions exactly equal, 245248 reused, and 2560/2560 exact comparisons in rotating lanes at 2/4/8/9/16 active. Independently recomputed each score in float64 on the original role mask and checked all IDs and positions. The divergence persists with the same restored prefix and repeated cold runs, outside the remap and sampler.

| Start | Count | Mean KL | p95 KL | Top 1 |
|---:|---:|---:|---:|---:|
| 245248 | 128 | .006898 | .017012 | 97.66% |
| 245376 | 98 | .003136 | .010362 | 100% |
| 245504 | 128 | .000669 | .002552 | 98.44% |
| 245632 | 128 | .003721 | .008729 | 97.66% |
| Full | 482 | .003635 | .008987 | 98.34% |
| Native full | 482 | .002615 | .008466 | 97.30% |

The sum of KL increased by .491706, of which .267337 was position 245733 and .106538 position 245267. At 245733 FP32 favors ID 1032 with .5541 vs .4451 for 157370. Native favors 157370 at .6148 and extended favors it at .8089. At 245267 both predict 34 at .8633/.9126, FP32 .7382. The same final 130 tokens at 245630 score .001383/.007860/96.15% native and .003664/.008655/97.69% extended. First top-1 disagreement between TT variants on those rows is 245738. At 245634 both favor 35787 (.49594/.50022) over 3771 (.47191/.46679). FP32 prefers 3771 (.51071 vs .45602). The next test moves the prefill boundary to the HTTP prompt end. The fast extension stays out even though top-1 improved. The standard profile, the original extended profile and the 1M BF16 profile use separate schedules.

d47fd44f06d. Dry-run C8 commands validated for standard teacher, conversation six-teacher, extended horizon, million HTTP and decode. Estimate .02 h host integration and .08/.05/.08/.16/.05 h board time respectively. Combine 2-port GDP gains and sampler region 64, half_both, carry-low, and medium_lead for 2048 and where supported 1024. Standard also uses pack-join, non-million uses sparse waves 32. For million combine KV phase, fused twin with adjacent projections, packetized TP, half protection and wave64_lag_compact_x24. Forecast first admission ~190 s from 1797691921, minus .5 s for expert reads and the remaining GDP reduction, with HTTP overhead to measure separately. Compare 8.0327 ms for seeded million decode. Verify register settings before submission.

### Early activation gathers in the expert prompt program

C8 dry runs all propagated the chosen options through launch, including both 1024 and 2048 on the conversation profiles. All model environment values equal between million HTTP and offline decode. The 245760 profile uses the original native scan. Device validation pending.

From 384 observations in 1797679950, W1 waits for PACK 2.419 µs, W2 send takes 1.891 µs. Assuming .8/.55 ready stripe fractions and .45–.65 utilization of 1.35/1.89 µs windows gives 4.1–5.45 ms/28, at .5/.3 readiness 2.56–3.79 ms. Probe early gathers into already reserved slots, issue only released stripes and leave pending reads with the existing wait and fence. Test W1 polling for up to four passes before CB16 is available, W2 latent issue right after CB25 release, independent and joint combinations with selector and low plane controls. Use wall cadence for comparisons since the early work charges different timing categories. Agent .17 h vs .25–.50 estimated. 1171 preserved snapshots, 72 full paired bindings, 18 modified signatures, 12 exact control objects, 84 saved plans, 0–592 groups, eight negative tests. Integration .04 h estimated, layer probe .04 h and full comparison .08 h.

448+8 checks passed .018 host h. 1797692641 (.0234 h) chained attention relay. Eight ordered rank and head checks pass. Compared to 1797687249, 12.587→19.323 µs per query at 811008, mesh index 8.393→15.511 and tail 5.409→12.615. Packet issue 4.195→10.814. Reject. 1797692725 (.003 h) B1 input mode 1 passed 12 comparisons ×28 shard arrays and 15/15 routes exactly. 75 rank equality checks. Await modes 2 and 3 and full timing.

Horizon verifier. Estimate .05 host h and .04 actual for implementation and testing. 450+8 CPU checks, including wrong batch order, repeated lane, wrong count, shape, dtype and position negatives. Recomputed both completed 245248 teachers against the same original reference including the shared 130 predictions. `python -m models.autoports.nemochonk.report_horizon <gold> <job> [<job> ...]` exits 1 on the comparison, as expected for the failed extension. The second pair uses exactly the same input IDs and gold rows by construction. For diagnostics, report the paired tail even if the full-session gate fails. The original fixed six-session command retains the same gates and spans.

1797692736 (.0397 h), T2048 across 28 experts at five trials. First and last 154.9078/154.8875 ms. medium_replica 117.8289 ms (37.07 ms saved vs 32.54 forecast), medium_after 118.2328, medium_lead 118.4334, medium_plan 123.6690. All layer outputs matched exactly. Replica wins 21/28 vs lead with a .6045 ms total advantage. Use replica at 2048 in C8r and retain lead for T1024. All five modified dry runs passed and every million-profile model environment variable agrees between HTTP and decode. Remaining validation includes same logits and HTTP results with these settings. Integration .009 host h.

0aef6bf7b36. B16 index isolated checks planned with and without ordered ID readback across P32768/4096/2048/511, a mixed inactive control, then all eight schedules and unmarked feedback and forward against the norm_joined routes.

### B16 activation transfer and shared projections

1797692879, b2d8499b03f, .0914 h vs .07–.13 h estimated. Unmarked 5×8 steps C32768, 13.6832 ms sampled DRAM. 20/20 matched 179200 earlier route IDs per replay, 18/18 paired comparisons of all 32 token slots, 4194304 logits and 179200 routes exact. Saved .3333 ms sampled with halves and shared expansion vs .329 ms expected from 1797687036. Forward likewise saves .4175. Benchmark used startup 3, stage 1, return 15, shared depth 3, physical B16 and full idle row execution.

| Schedule | Forward ms | Feedback ms | Feedback saving µs vs midpoint |
|---|---:|---:|---:|
| First | 16.1760 | 19.6832 | −3.5 |
| Distributed | 16.1091 | 19.5899 | 89.8 |
| Half rows | 15.8677 | 19.3931 | 286.6 |
| Down | 16.1035 | 19.6398 | 39.9 |
| Expansion | 16.0648 | 19.6125 | 67.2 |
| Both | 16.1894 | 19.6966 | −16.9 |
| Down and halves | 15.7970 | 19.3723 | 307.4 |
| Expansion and halves | 15.7603 | 19.3464 | 333.3 |
| Both and halves | 15.8651 | 19.4316 | 248.1 |
| Repeat | 16.1796 | 19.6761 | 3.6 |

C9. 70.727% isolated for mask 10. Expect up to 1.7% gain on B16 decode, no gain for B1. Validate with full bypass on inactive rows. Extend the layer sweep with 14 mask checks at each deep setting in addition to all existing patterns. Include inactive rows at the start, inside the batch and at the end. Require exact active IDs, gate weights and four-rank output, zero inactive route entries and finite activations. Both counters for a skipped row still advance when no terms are emitted. Test all eight integrated alternatives on the C8r worker, then HTTP with mask 10. 451+8 CPU checks passed, release parser and driver pass all flags through to the worker. C9 dry run differs from C7 in mask 10 and the 2048-row choice. Estimate .04 host h, actual .036, .025/.095/.07 board h for the three tests.

1a774b0df47, C9 validation chain queued at 15:15:46. 1797693209 (.0212 h), rolling adjacents at six prefixes with the 7680-entry extended cache. 42 layer comparisons and six exact cache checks. Savings per layer −5325/−2852/+1702/+1673/+1254/+1061 µs at 0, 28672, 32768, 81920, 196608 and 241664. Project .3410 s saved through 60 T4096 chunks, .6027 s if restricted to chunks 8–59. The extended-scan accuracy regression excludes that branch for now.

1797693286 (.00445 h), the originally lost T384 check with pipelined KV and per-row exponent handling, confirmed relaunched. Seven of seven exact output heads and index arrays. P0/2027/2047/8192/16384/32384/32671 including readback .508/.656/.660/.801/.985/1.441/2.691 ms. Vs .1–.2 ms larger 1797682019 at shared P16384/32384, that earlier trial used spare KV. Keep tie cases and the full 4096 paired comparison in the queue before attributing any speedup.

1797693302, .0235 board h. Chain relay plus feed-ahead, all eight rank/head checks exact at 811008. 19.393 µs/query with index readback vs 19.323 without feed-ahead, 15.511 mesh index, 14.035 scan, tail 12.621, issue 10.804. Reject both. C8r million decode and HTTP chain queued at 15:17:40, references 1797679812.

### Recurrent gate precision

1797693386 (.0442 board h), wider gates in both paths. 2770 cold rows identical to restored. Strict report recomputed every bucket and exited 1 on two failures. This isolated change cannot solve the control or the forced extension. Continue with normalized inputs, projection history and TP precision. Review .015 host h.

| History | Scored | Mean KL | p95 KL | Top 1 | Gate |
|---|---:|---:|---:|---:|---|
| Short | 354 | .0010565 | .0039576 | 98.588% | Pass |
| 32768 | 482 | .0019496 | .0055637 | 99.170% | Pass |
| Agent 33811 | 512 | .0020855 | .0076033 | 99.219% | Pass |
| Tool control | 128 | .0035346 | .0209503 | 99.219% | Fail |
| Tool reply | 720 | .0018343 | .0095705 | 98.333% | Pass |
| Clipped forced continuation | 514 | .2092568 | 1.0245909 | 89.105% | Fail |

T4096 GDP follow-up estimate 1.6–2.5 agent h, started 15:18, .02–.05 h layer, .04 h paired. 1797691446 observations suggest each wave costs ~50 µs, split W1 stripes last to write in roughly 80%, roughly 49 µs each for W1 and scan and 52 for W2 at nominal clocks. Ranks have different local cycle rates. Target 2.6–5.2 µs saved/wave ×64 ×31 layers = 5.2–10.3 ms on full prompts by reducing backpressure on multiple paths together.

1797693546 (.0439 h), T128, 11 trials. Compared all 28 layer outputs. Aggregate expert time 31.109/31.118 ms split-rows32, hold-latent 31.057, hold-products 30.688, hold-both 30.652, hold-early 30.237, hold-trim 30.186, hold-faces 30.208, hold-twin 30.310, hold-banks 31.688, hold-lanes 32.016, dot-five-all 31.983. Holding plus earlier panels saved .876 ± .033 ms (paired t interval across layers), vs ~.84 ms extrapolated on L5/27. Trimming adds .051 ms to the benefit, small compared with ~1.4 ms projected from planes-all/low. Await all-layer plane timings. 28/28 wins over midpoint for both hold-early and hold-trim.

1797693704 (.0150 h), B1 T4096 on million pool, dense pipeline 18 plus output alias. All 262144 logits at prompt end bitwise exact vs 1797681927. .433119 s vs .435887 on one sample, 18.382 vs 18.265% FPU, synchronized dense .015571 vs .015987 s. The two changes together raise minimum measured free L1 from 320 to 2368 B. CBs 737280 for dense, 739328 for attention and peak 747520 on another program. Earlier layer timings 1797687387 attribute the improvement to pipeline 18. Keep that setting, omit alias unless a measured L1 need changes. Review .009 h. Low planes and opportunistic gather probes queued on 1a774b0df47, including paired full-prompt replays.

### B16 remap and terminal accuracy checks

1797693759 (.0236 h), concurrent C1 four teacher streams with twelve independent distractors over 512 physical steps. All 1920 rows equal to 1797647910 including unscored rows, 2013265920 logit bytes and corresponding positions compared bitwise. FP32 scored counts 482/354/482/512 at short 0/128, 32768, agent 33811. Mean KL .0017361/.0010805/.0018706/.0023181, p95 .0050411/.0041242/.0060213/.0069832, top 1 98.55/98.02/98.13/99.22%. All pass. This replaces the lost prelaunch concurrent check. Follow-up candidate remains queued.

Horizon-tail release command, host .04 h estimate and .031 actual. Extract last 130 prediction rows of the original reference in memory. Require original contiguous positions and mask counts and leave the existing full command intact. Independent comparison against the saved capacity_245630 fixture matched all 245760 tokens and mask entries, 130 positions and 136314880 bytes of logits. 453+8 CPU checks. Added the reproduction commands in README. Archived the experiment record from 09:34 to 15:00 with an exact check on all 821 lines.

1797693845 (.0447 h), rotating 16 rows under pooled pilot and pilot lanes at 1M. Compared to the same pilot without rotation, savings in µs per layer at P32768/81920/196608/200704/262144/811008/1044480 of 1772/1762/1505/1451/911/1608/1565. All 49 residual and activation cases exact, all seven cache checks exact. Project 2.7757 s through the last 248 chunks. This comparison shares launch savings with other rolling designs, so use the absolute paired timing when comparing across variants. Host .006 h.

### Shared branch precision

1797694006, 1a774b0df47, .0356 h on device, .006 h review. Wide shared projections, all 2770 restored logit vectors reproduced cold. Strict six-teacher command failed on the three tool cases. KL mean/p95, top 1 in % follow in the same order as the gate study. Short .0009913/.0038142, 98.305. C32768 .0028745/.0057897, 98.340. Agent .0022613/.0090645, 99.414. Tool control .0052498/.0279546, 98.438. Tool reply .0019044/.0104323, 98.472. Clipped .2012956/.7932747, 89.494. Leave this independent change off.

1797694135 (.01945 board h), instrumented B1 C32768 3×10. Control 6.2445/6.2458 ms, one port 6.1994, two ports 50/49/48 kcycles 6.1972/6.2024/6.2133. Midpoint gain .04795 ms vs .0465 measured unmarked in 1797689449. GDP 1.8603→1.8127 ms, attention 1.07985→1.0784, MoE 2.38565→2.3876, dense .3635→.3636. 8400 feedback routes, 262144 logits and both token entries exact. 75.360% at 6.1972 using 4.6702 ms floor, different staging from the pure sparse-waves optimum. Review .008 h.

1797694205 (.0036 h), T384 direct index ties. Exact ordered IDs and heads at P32385/32768/48768/48769/49152. Stress timings with readback 5.6014/5.6699/8.0796/8.0795/6.4793 ms. Ordinary data 1797688022 at those positions 1.6491/1.6539/2.0596/3.1094/3.3513. Keep normal timings separate from adversarial ties.

Estimated .08 host h to centralize the C9 and million C8r schedules behind one release validation flag. Keep all baseline and first candidate checks, extend action coverage, compare settings independently against the queued commands. B16 transfer forecast .33 ms, B1 two-port gains .047 ms, concurrent effects still under test. No release default decision from this wiring change.

### Combined launch and long-cache controls

1797694219 (.0212 h), marked B1 using explicit attention events, no stagger and no sparse expert staging. 30 steps, 4.6702 ms floor. Control 6.4327/6.4289, late16 6.3827, early0/32/64 6.3907/6.3788/6.3822 ms. Attention time .9234→.8525 ms, GDP 2.00575→2.0309. Early32 saves .0520 ms on this baseline, 73.214%. Tokens, 262144 logits and 8400 routes matched. Retain the two sparse waves instead since 1797690233 shows a .0541 ms penalty when both are active on the faster baseline.

1797694295 (.0242 h), paired pilot lanes with three relay slots. Eight exact ranked selections and heads at P811008. Compared with 1797692335, host 12.570→12.406 µs/query, mesh index 8.741→8.381, direct 1.450→1.114 and tail 5.783→5.758. The four-group resident control (1797690784) remains faster at this prefix, 11.032 µs/query. Host review .010 h.

The --tuned launcher resolves each worker using one profile across all measurements. 454+8 CPU checks. Compared the worker environment with the previously composed C9 standard command, C8r million and C9 conversation/extended settings. The first comparison attempted to create two views with the same temporary name and stopped at an existing tekken link. Created independent views, verified all 100/96/98/98 model fields respectively including each view's burst marker. The C8r session commands lack the new transfer mask by design, the two C9 sessions include mask 10. Host integration .035 h. Approval of defaults still depends on served and precision comparisons.

In a separate GDP study, an agent's git apply --check under a scratch path returned invalid path with parent directory components. Another inspection was aborted before dispatch around context rollover. Neither was retried. No recorded automatic approval rejection on these two operations.

1797694383 (.0506 h), 179200 identical routes per replay, 8 paired checks each 4194304 exact logits, 32 token entries and 179200 route IDs. Control B16 C32768 feedback midpoint 19.66865, split 19.6585, fast 19.6698, split-fast 19.6565. The .01215 ms best gain (.062%) comes with a .0145 ms loss in forward time. Prefer the transfer experiment at .3333 ms benefit. No rank override.

### Reduce W1 edge packet count and redundant gate products

5d3ef637a36 launcher committed. GDP handoff .28 agent h vs 1.6–2.5 estimated. Owner review and integration .025 h estimated, .022 actual. Under X24, measured 454 of 576 last writes on stripes 24 and 30. Late split cost 6.84–7.11 µs vs regular 3.59–3.73. Phase medians corrected across ranks, W1/scan/TP 49.95/51.24/51.90 µs. Combining the three changes projects .76–8.45 ms, center 5.56 ms over 31 layers at T4096 if the links do not set the pace. Device estimate .02–.05 h for individual modes and .04 h full pairs.

- Bit 83 combines W1 edge stripes into 2048 B packets. 2688→2016 packet writes/wave, +86016 B.
- Bit 84 compacts four query rows from sixteen into a gate product buffer in parallel with scan. Only two products instead of eight.
- Bit 85 reuses scatter destination offsets across the four rows per token. Same packet order.

Reviewed the generated kernels and integrated the nine synthetic source files with exact before and after manifest hashes. The scratch relative-path check remains unexecuted past its initial error. Offline 49 Blackhole objects, seven controls byte-identical. 1728 scanner interleavings, 8388608 products, 16777216 normalized outputs CPU exact. 454+8 checks passed. Start with all three single modes plus edge+query, all, and all with rolling adjustment, control on both ends.

### Check short reads and routed precision

1797694566 (.0414 h). Paired against hold-early and its repeat, flow-16 wins all 28 layers, sums to 29.620 ms, saving .601 ms (.076 ms paired 95% t half-width). Flow-8 saves .468, reuse .395 and both .364. Two and four lose .323 and .052 ms, one-sided changes lose at least 3.5 ms. Compare the winner against the low-plane path for end-to-end TTFT.

1797694715 (.0028 h). Region 128 with penalties passed the exact steps, B4/8/16 47.66/249.71/366.26 µs vs compulsory reads 4.096/8.192/16.384 µs. Penalty-free timings decide the greedy default.

Routed precision review .016 h estimated, .013 actual. Both variants already passed isolated L5/27/66 at B1/2/4/8/16. The six teachers have only seen other changes to date. The lead-stripe variant precludes this experiment, and is disabled here. Bit 1 splits the latent, 2 widens expert inputs, 4 adds scaled FP16 transport. Compare 7 then 3 with the same conversation flags, .04 h board each. This tests decode, leaving the prompt fixed.

### Combine short read bursts with route reuse

Correction to the preliminary progress note. The unit of flow-16 is KiB per packet, not tiles. Per 96-tile expert read each worker fetches 55296 and 30720 bytes. The split-reader loop in plane_transfer.hpp uses twelve packets per plane when packet sizing is absent. The 16 KiB configuration uses four then three including seam handling. The .601 ± .076 ms gain and .395 ± .104 ms for slot reuse are upper estimates before overlap. Try both, separately with the existing two-network low and high plane variants, with 8 KiB as intermediate. Project 0–.60 ms over reuse alone, at most about 1.25% of B1 48.19 ms TTFT. Estimate .025 h implementation and .037 h board.

1797694726 (.0411 h). The wide dense teacher run restored all 2770 positions bit for bit against cold. Short, long and agent pass, p95 .0038424/.0062695/.0080532. Tool-control .0052272/.0262639, tool-reply .0022583/.0117906, and clipped stress .2393828/1.1278685 all fail. Reject this remedy. 1797694874 (.003 h) dense TP at L1/3/69/71 takes 98.713–99.109 µs with 74.39–74.69% DRAM. 1797694885 (.002 h) region 128 penalties again passed exact, B16 366.39 µs. Packet implementation .015 h plus tests.

67fdff4b413. 455+8 host controls passed. 1797694892 (.0259 board h) reproduced 24 snapshots at T4096. Control L5/L27 7221.467/6723.230 µs versus hop changes 7235.756/6701.494 and ranking on the peer 7230.127/6665.709. Mixed paths, including both rank variants, took 8030.797–8807.137 µs. Individual path changes cost at least 717.68 µs. Await the full sequence before retaining a ranking change. Host comparison .006 h estimated, .005 actual.

### B16 timing controls

Measure whole-program instrumentation cost at 4096 and 32768 with standard pool and seven 16-step trials. Expected timing spread within .2 ms on a 20 ms step, estimate .08 h board. Compare unmarked feedback to full sampled measurements.

1797694985 (.0375 h), pool-b16. All four replays match, each 501760 route IDs, 4194304 final logits, 32 token values. At C4096/32768 forward 15.3324/16.0582 ms. Feedback 18.9983/19.8869 ms against 13.4544/14.1114 ms, 70.819%/70.958%. Forward marker changes −.0020/−.0019 ms, feedback +.0070/−.0017. These are measured at different expert unions than the 8-step tests. No marker correction applied to unmarked times.

### Sixteen long-document arrivals

One independent million-token prompt with output budget needs 1048608 × 10240 bytes including one guard page per chip (10.0003 GiB). Sixteen require 160.005 GiB per chip before weights. The capacity substitution in the speed skill uses B1 for seeded decode. For HTTP additionally time sixteen simultaneous clients against the single-slot worker, and include waiting in TTFT. Project 16 × 190 s, .85–1.05 h on device. The server admission limit stays at one. The service cannot serve 1048576 input plus 128 output within its context. Test 1048448 plus 128 over HTTP.

Found a launch error during review. The release command for the million profile asked for a multi-row route audit which requires at least two worker slots. A pre-existing queued experimental script has this flag too. Leave the recorder's arity guard intact. Use it for standard traffic and use the known union of exactly ten distinct expert IDs at each physical B1 step for million. Independently verify each actual slot, context in order, payload length, active count, preemption, and number of physical steps. Forecast .08 h development and control replay.

458+8 CPU controls passed. The new single-slot accounting validates saved 1797629800 at T128/32768/1048448, 127 steps each, reconstructing 4.371200/4.532220/5.449407 ms DRAM time for those older weights. Missing steps, incorrect position, stale metadata, multi-row submissions, and host fallback all trigger errors in new tests. The tuned dry run for http-queue resolved 16 clients at 1048448 + 128 with a single 10737745920-byte pool per chip. .046 h host through validation. Measure the queue when release settings are fixed.

1797695121 (.0408 h), local-split delivered a .825 ± .030 ms T128 gain over dot-five-all with its repeat (paired t, 28/28 wins). Route-only .285 ± .045, 27 wins. 31.142 ms vs 31.967 midpoint control. The later flow, plane and packet probes already include local-split.

### Rolling DSA with pooled pilot reads

39d53ec7d2d. Started DSA study at 15:49:24 UTC with a strong xhigh agent. Allow 2.6 agent h for a new exact plan using CPU checks only. The owner will test hardware.

1797693845 saved an estimated 2.776 s for ordered rolling over 7 prefixes. 1797687826 separately projected 2.07 s benefit for the pooled pilot. 1797690784 estimates up to 4.78 s for four resident groups versus previous long-window controls, pending the paired result. These estimates overlap. Test pooling with the exact default candidate's twin score, six rolling scans and fused projection endpoints at full T4096. Forecast .07 h board, .06 h host. Preserve the current schedule for shorter layers.

Three combinations added off by default. pooled_twin_adjacent uses the sample lanes and pool only. resident_twin_adjacent uses four resident groups, PACK, idle counters, hit path and early feed. resident_pool_adjacent combines them. Each uses the twin scan with one-deep relay and both rolling edges, no extra decode workspace. Run all across P0–1044480. Estimate .07 h each on hardware. .029 h host implementation and review through passing 458+8 CPU controls.

1797695269 (.0664 h), B16 C32768. Reference 19.6667/19.6664 ms feedback. Earlier expansion slots cost .2272/.2320 ms. Split ranking plus earlier slots costs .1866/.1799 ms. Split fast alone 19.6507 ms, .01585 ms gain, .01135 ms forward cost. All 14 route checks against saved 179200 IDs and twelve paired exact logits, tokens and routes. Keep earlier choices.

### Relay, resident and history precision checks

defd9c9e0c7. All three one-slot combinations queued. 1797695508 (.0039 h) GDP wide gate and TP, full plus masked. B16 L2/34/70 126.216/126.179/126.287 µs. Exact replicas, 1003–1134 of 49152 output words differ from nearest BF16 diagnostic per replay. Seven nonconsecutive inactive lanes retained state at each layer.

Based on 1797690784, an earlier cutoff for the resident path could save 1.0–1.2 s at 1M under linear scaling from the 811008 result. Overlap of histogram work in the resident loops targets another .7–1.8 s (hide .12–.30 µs over 6.0 million queries). Delegated CPU studies estimated .35–.6 h and .5–1.1 h, respectively.

Queue planning .012 h host actual vs .02 estimated, using historical job lengths and active wait order to include the rest of each script. About 165 minutes at recent medians, subject to different trace and cache costs. Reserve separate trials for final acceptance.

1797695523 (.0386 h), 7 exact cache comparisons and 35 exact updates, normalized inputs and residuals. Initial summary at 15:54:06 made before the final cache check failed as designed. After completion the strict report found the chained two-page relay slower at all seven prefixes. Losses of .127/16.593/12.261/18.850/19.838/22.475/18.973 ms per layer project a 38.6866 s increase over the million-token sweep. Reject.

T4096 DSA previously used 76.192 ms against 5.683 ms FPU floor. Commissioned a complementary CPU kernel study on short prefixes with a strong xhigh agent at 15:54:40 UTC. Allow 2.4 agent h to look beyond the adjacent projection trials.

1797695662 (.0239 h) at 811008, balanced readers and blended packing. All eight exact ordered IDs and output heads pass. Mean time including readback 11.5494 µs/query, index 7.4737, scan 5.9986 and shared segment 4.5652. Four resident groups remain ahead at 11.0320/7.1749/5.6984/4.2704. Earlier timing parser used field 5 including the unit. Corrected to read the numeric fourth index and independently reproduced 1797687249 and 1797690784.

### Restore decay broadcasts after the input format changes

1797695748 (.0031 h) at L0 failed the unchanged FP32 check, despite bit equality with the compact control. First step .003188 relative update error. Position 17 .206411 with gain .853840, first four .996094/.503906/.648438/−.324219. 1797695760 (.0033 h) T512 prompt windows still pass. Protected six-teacher 1797695772 has 46.53% top-1 on the full tool reply and p95 KL 6.912, while restored and cold agree.

Hypothesis from CPU replay with saved FP32 state and convolution taps. Discarding all history gives relative error .66446, removing all state gives .70538. Halving prior state gives .20797 but misses the first four entries. Replacing the three decay operands with zero gives a constant decay of exp(−exp(0) × softplus(0)) = .5. This predicts .20530 relative error and .85559 gain, first four .9945/.5042/.6531/−.3244, close to measured within projection precision. Decay cannot affect the all-zero initial state. BF16 scalar broadcasts go through SrcB. The compact path restored only SrcA after configuring both source formats for binary16. Match the existing prefill rule and restore both in this mode before the broadcast. The release controls with BF16 history compile unchanged. Estimate .08 h investigation and repair plus .015 h isolated and .05 h per session trial. .042 h actual through diagnosis.

The strict report for 1797695772 (.0464 h) failed all six accuracy bounds. Top-1 short/long/agent 47.175/34.025/29.102%, tool control/reply/clipped 46.094/46.528/43.385%. Confirmed scalar uses B2D in tt_metal/hw/inc/api/compute/bcast.h. CPU suite 458+8 passed. Launch an unchanged test with the two-source fix before either protected or standard mixed precision teacher comparison. All failures remain in the ledger.

The earlier three-phase DSA study has a first incremental patch at .17 h, 35 offline builds. Defer integration until after submitting the history fix.

### Carry the long-window resident path into the middle range

25e8e2ebd27. After the position-17 failure the B1 correction replay is ahead of the two wide normalized input comparisons. Separate B2/4/8/16 tests and prompt alignment cover the three controls that did not run past the original assertion. Later teachers without widened normalized input will also see the new source at snapshot time.

The three-phase case applies to full windows starting at 262144–491008. The final 81920-per-shard cutoff lies at or beyond the common upper bound. Use the existing four-phase case from 524288, and the established fallback elsewhere. Preserve exact input counts, choices and outputs. The barrier target is twice the live phase count times four resident lanes plus one. Change off by default. Preflight 753666 starts, 1080 descriptors, 144 rolling assignments, 23899415 ordered key and ID comparisons, 35 offline builds. Estimate .025 h integration, .046 h comparing eight actual heads at P262144, .045 h synthetic boundary tests, .06 h for the first paired T4096 probe. Estimated .97–1.17 s at T1048576.

1797695940 (began 15:59:00 before the fix), unprotected GDP. Reproduces the same failure. Mean KL 2.1520 short, 2.8514 long, 3.5787 agent, 2.0223 tool-control, 2.4065 tool-reply and 2.5999 clipped. Six strict failures. These two faulty precision runs will never serve as speed or quality candidates.

Three-phase implementation review and checks .025 h, .025 estimated. 458+8 checks passed and the formatter condensed one constexpr function. Verified the P262144 capture files exist before launch. Paired and rolling probes use 258048, 262144, 327680, 393216, 487424, 491520, 524288, 811008, 1044480. The separate synthetic trials include 491008 and partially filled windows at transition points.

### Limit the weight cost of more precise recurrent projections

26a098225c1 queued real, tied and short-window transfers and paired six-shard traces. Also started the xhigh output scheduling study at 16:04:47 UTC. Allow 2.4 agent h for exact T4096 MoE output and TP improvements. Baseline half_both takes about 190 ms versus FPU floor 42.7 ms.

1797680600 with all 31 later GDP layers promoted reduced mean and p95 KL on the 128-token continuation of the complete tool prompt to .002789/.013100. Mean passes. P95 remains above .010. Evaluate partial protection on the same six teachers against the tuned baseline, distinct from trials changing the history format. Reuse the existing 4096-row FP32 sensitivity ordering. Preserve the five or twelve most sensitive layers, leaving other weights unchanged. With 3364 more BF16 columns instead of 1.0625-byte weights, each promotion adds 3364 × 3072 × .9375 / 512000 = 18.9225 µs to the per-chip read floor. Five, twelve and all cost 94.6125/227.070/586.5975 µs respectively. The first two move the floor by about 2.03% and 4.86% at B1 C32768. In all cases disable stagger only when the launcher requires it for the alternate weights. Dry run verified identical measurements and 67 identical weight flags, only protection and stagger differ. .02 h estimate host, .016 actual. .05 h board per setting.

1797696098 (.0877 h) per-stripe routing at B16 C32768, 20 × 179200 identical route IDs versus saved readback. 18 paired exact logits, tokens and routes. Control and repeat 19.6688 and 19.6684 ms feedback. Lanes 1–8 add 53.1/1.7/38.9/36.6/192.2/328.4/542.5/577.6 µs. Forward also regresses by 130.5–425.6 µs. No change to lane placement.

1797696414 (.0041 h) wide normalized input with mixed shadow W1, 512 rows. L0 and 34 exact on all normalized inputs, projections and history words. B1 and B16 match throughout. Prompt state versus decode relative .000389/.000378. Prompt residual relative to FP32 .003243/.002739 versus B1 .003122/.002685. This uses the original history representation. 1797696429 initial aggregation while compiling failed on an empty sample list. Require 28 layer records after job exit for any decision.

### Release pass sizing

Prepared a local command ledger for the acceptance pass in .028 h vs .04 estimated. Only the supervisor launches board jobs. It uses the same trajectory as the original served check, references the actual solo snapshot for the concurrent comparison, and records each output directory. Dry-ran both combined and original schedule resolution. An initial short preview closed stdout after the first line. The complete per-group dry runs succeeded. Based on prior elapsed times with allowances for capture and the new long-document burst, plan 35.3 device minutes for the standard group, 33.5 for long document checks, 46.2 for sessions and agentic replays, 20.5 for short evals, 64 for API plus queue and 200 for long evals. Sum 399.5 minutes excluding separate verification. No new results claimed yet.

1797696429 (.0436 h) T128. At 28 layers pulse-zero saves .486 ± .226 ms (24 wins), pulse-up .480 ± .177 ms (24), pulse-eight .235 ± .020 (28), pulse-join .228 ± .023 (28), and pulse-all costs .701 ± .116 ms (no wins). All deltas use two hold-early controls. Compare pulse-eight with the best burst plus dual-queue options after the split-plane runs.

### Dense attention page reuse

T384 DSA L5 in 1797693286 spends 179.4/187.0/330.4 µs gathering sparse projections at P8192/16384/32384. Dense at 2048 has 48.55 µs QK and PV FPU floor at HiFi4 on the last worker versus 180–230 µs inclusive of gather and softmax. Have 48–64 workers each stage a 32-token dense KV page once and read the existing tilized bytes thereafter. Estimate 1.3–2.9 ms off cold T4096 and 6–12 ms off T32768 above pipe-kv. No change to sparse ordering. Independent follow-up will use otherwise idle scratch for more local KV pages.

Estimated .6–1.1 agent h for dense pages, .255 actual to first patch. 4596957184 source bytes compared, 2129920 ordered tile MACs, 32768 modeled schedules, 1248 mock rank descriptors, 28 offline builds with seven unchanged controls. Owner review and integration estimate .03 h, .035 h isolated trial, .07 h each paired. Demand all ten additional partial-length checks from the window report.

Verified SHA256 and changed only the scheduled DSA sources and report checks. 459+8 CPU tests passed. Owner integration .022 h. Use the isolated twelve-prefix trial followed by paired T4096 at five prefixes on the pipeline, then four prefixes without pipeline. Each launch remains conditional on success of the preceding command.

* 16:14 UTC, 1797696587 (0.0439 device h). T128 planes-all took 28.872 ms across 28 expert blocks. Savings against paired hold-early were 1.343 ± 0.379 ms (95% t interval across layers, 28 wins), trim 1.125 ms and dual 1.088 ms. Retest in combination and end to end before selecting.
* Resident-bin test (CPU forecast 0.5–1.1 h, actual 0.23 agent h and integration ~0.04 h, device estimate 0.14 h). Model of feeder costs from 1797690784 and 1,024 rows at P811008 predicts saving 0.125–0.250 µs/query or 0.52–1.05 s over the last 524288 queries and eight layers. Advance the private histogram only after issuing all four score packets or both reads, retain cursor checks, reset on compaction and fall back to a fresh count on short progress. CPU cooperative simulation checked 78,336 histograms, 27,260,495 ordered key and ID pairs and 15,095,257 reused counts. Two monotonic or wide-range fixtures had no reuse, verified fallback and added separate positive checks. All 14 disabled offline objects match. Synthetic tests require real-board validation. Off by default.

### Combined schedules and product addresses, 16:16 UTC

3cc584b951d, 459+8 host tests passed. Resident-bin exact, tie, tail, paired and rolling cases queued. At T128 a four-row activation fetch with handoff conflicts with the short_eight guard. Keep the guard. Isolated four-row gain 0.235 ms is well below the 1.343 ms from handoff. Varying the handoff distance 2–4 on dual changed the 28-layer sum by just 0.016 ms. Limit the search to permitted packet and handoff choices already queued.

C6 1797696745-fca2076f12, .0556 h. Applied batch-idle 2, GDP gains 2, fold, wave64_lag_compact_x24, sample region 64, split-rows32, sparse waves 32 and split vocabulary to 1797683832. All 11904 HTTP token IDs identical. B1 T128/4096/32768 now 173.405/169.629/165.714 t/s with .045115/.389830/3.413430 s TTFT. T128 meets COMPLETE (92.19% BF16 speed ceiling and .531× TTFT limit). B16 56.008/37.243/164.262 per user, 895.790/198.081/31.948 total decode, .270231/4.511828/34.927340 s TTFT. At T32768 requests largely complete in series. Host sampling 0/4346 timed steps, 0/93 first tokens. All six speed and TTFT pairs improved.

Product addresses. Estimate .4–.9 agent h (.20 h to first patch), .04 h integration, .06 board h. Interleaved eight-bank table plus unicast state reuse saves 19 instructions per W2 output, 9 per latent read. At 26.7 rows and 1.35 GHz this prices at .55 µs/group, 3.3–5.2 ms per full prompt chunk conditional on W1 overlap. Keep the CB17 drain, acknowledgments and watermark. CPU checks covered lane lists for all 28 layers, counts and nine mutations with sanitizer and offline Blackhole compilation.

609eccfa832. Product table host 460+8 tests passed. 1797696946 B16 C32768 active mask df76 (.0454 h) unmarked controls 17.3844/17.4064 ms feedback, short 17.3673, bypass 17.2348. Gain .1606 ms feedback and .1326 forward with bypass. Six matching sets of 179200 routes, 32 IDs and 4194304 logits. Favor bypass for staggered decodes.

### GDP prompt rank products

Estimate .25–.50 h integration, .02 h isolated and .14 h paired accuracy. The four-rank CPU replay with binary16 W1 and W2 rank outputs and ten-bit normalized inputs projected .001846/.008930 on tool control and .001163/.005653 on tool reply. Existing --gdp-tp alters only decode. Cover the helper projections in the fused prompt as well. Same bytes and synchronization. SFPU costs at T4096, 32 workers, 1.35 GHz and about 20 instructions per 32 values for encoding are ~182 µs per layer, plus a four-input decode estimated at 40 instructions or 364 µs, ~17.5 ms across the 32 layers if fully exposed. Compare against unchanged prompt and decode separately. Leave disabled pending accuracy, cohort parity and throughput tests.

461+8 CPU checks. GDP prompt partials added in helper-down kernels only. The SFPU encodes all four 16×16 faces before the existing untilize and decodes before either ordered pairwise sum. Preserve BF16 for non-helper diagnostics. Test against mixed and fully protected GDP W1. Integration .031 h. T128 1797697110 (.0500 h). All 28 low-plane cases improved over hold-early, sum 28.596 ms vs control 30.217, 1.621 ± .316 ms paired 95%. High plane under the same reuse and fast rank conditions cost 1.395 ± .080 ms. Keep low pending the packet and HTTP tests. The interim report before all 28 layers were present failed its completeness check as intended.

### Adjacent K and V reuse

Use the existing 80-page early-weight allocation while decode is idle for the first 15360 rows, and CB52 for the 12288 most recent rows. Every independent prompt chunk starts fresh. 28 synthetic Blackhole builds, 5632 mock descriptors and 970 schedules per gather with partial tails passed. Disabled binaries unchanged. Agent .425 h through the first patch. Owner review and integration estimate .06 h and isolated + paired .13 board h. Sum of reads across windows assuming uniform attention, 512 selected rows per token per chip, predicts a reduction of about 62 ms at T32768 before overlap, plus 5.67 ms from carrying contiguous prefixes across 384-token windows. The latter contributes just .236 ms at T4096. Check all IDs, cache and projections. Full-prompt probe requires model-owned scratch shared with the head and each decode projection, no borrowers between windows.

1797697290 (.0253 device h) P811008, twin-pack relay depth 1 without resident-four. Eight exact heads and rank ID checks. Mean host 12.5361 µs/token and latest index arrival 8.6501. Adding resident-four alone in 1797690784 yielded 11.0320 and 7.1749. Confirm on rolling prefixes.

d0acb661cb1 accepted. Both held and whole-prompt probe patches applied with recorded SHA256s. An interpolation mistake in the local command string dropped the end quote of the unit-test discovery expression. No tests started from that line. Using the intact discovery function gave 462+8 tests passed, including all twelve mandatory extra edges in held-window reports. Estimated .06 h integration, actual .033 h.

1797697382 (.0150 h). Paired split projection over ordinary adjacent with profiling. All required edges, caches and outputs passed. The change lost 67.45/81.49/21.67 µs per layer at 0/12288/28672, estimated +3.8 ms at 32K. Do not enable.

### Recover source order after ranking

Dry-run of the original patch found three conflicting host hunks after adding the held workspace. Apply the regenerated patch against this tree. Two read-only tool calls (sum header inspection and patch comparison) aborted before dispatch as agent updates arrived. No command ran in either case.

Estimate .4–.9 agent h (.13 h to first patch) plus .05 h integration and .12–.17 device h. At P811008 the modeled instruction count on 1024 rows falls 107038→49624, including mapping, compaction and local copy. Conditional gain .082–.189 µs/query or .52–1.19 s after 262144 over eight layers. Preserve the original tail positions in the unused end of ID memory only when ≤5120 total candidates. Check order and cardinality before committing. The radix fallback still handles inversion, repeated ranks and insufficient space. P811008 proxy reproduced 8388608 IDs on 4096 rows, including the two inversions, and 57176 rescores. 311 negative configs, 26 CLI cases and 432×3 descriptors. Disabled ordinary and resident builds identical for all 14 objects.

e204d06d271 passed 462+8 host tests. 1797697436 at d0acb661cb1 (.0525 h), T4096 28-layer partial-row sums. Paired front_peer control and repeat 193.973/192.034 ms, half_both 189.974 (3.030 ± 1.054 ms saved). partial_half_dots 189.800, only .173 ± 1.320 ms ahead of half_both with 13 wins. Keep half_both. The long attention agent reports a supplemental comparison of the older fused source-order pair aborted before dispatch, unrerun. The later held layout checks cover 316 negative CLI cases, enabled binaries identical to the previous patch.

### T4096 weighted sums

Estimate .3–.6 h, first handoff .13 agent h, integration ~.05 h, isolated .02–.04 board h and full .03–.06 h. On eight sum workers move product pulls to NCRISC. Read 16 gate pages in one contiguous request and allow two buffered writes while draining both halves at the original watermarks. Replay with 20–40 µs/panel saving projects .56–1.12 ms with full exposure or .10–.56 ms accounting for the TP half-panel dependency. Test on top of the unchanged peer and product paths. 44 offline Blackhole signatures, 22 controls unchanged, 1213 unmodified launches and 72 paired bindings, 14 schedule tests, 3-thread sanitized replay and 11 mutations. No precision change.

463+8 CPU tests passed. Also bound the next resident trial using the 1024-row feeder simulation. Three relay credits rather than one with resident bins forecast .52 s additional saving (.19–.81 s) above 524288 for a 1M prompt. Estimate .04 board h. Changing R2/W2 lead with six slots would yield only .02 s and R3/W2 with seven slots .22 s at most in this model, so avoid additional allocations.

d528229eb9a. 1797697626 (.0403 h) controlled comparison of resident-four against ordinary pulls on seven prefixes, projected 5.2937 s saved at T1048576. Loses .472–.568 ms/layer per chunk on the five points through 262144. Saves 5.549 and 6.898 ms at 811008 and 1044480. Separate compiled traces under 262144 would reclaim about 0.27 s based on these measurements. Check early resident scheduling before adding trace storage.

### Reuse peer coordinates on contiguous attention ranges

Long attention agent total .66 h. Held + dense + coordinate agent .558 h at first quick handoff. Estimated .3–.55 agent h for the latter incremental change, .04 h integration and .1 h device. At P8192 in 1797693286, K delivery took ~74 µs, 27–36 scalar instructions per half-row plus spills. Hoisting 96 peer coordinates and unrolling the all-local path leaves 12 instructions/row or 16 with the larger held layout. Estimate 10–18 µs per sparse window, .45–.85 ms at T4096, 2–4 ms T32768 or 4–9 ms with held K/V. 8308 eligible and 17570 fallback rows simulated, 768 descriptors, 35 offline builds including 7 byte-identical disabled objects. Keep the sparse hole and partial tail path. Require the same 12 extra verification lengths as for held rows.

464+8 host tests. Add the 1048064-token carry trial with the new tuned flags except resident_twin_adjacent, half GDP protection and KV phase retained. Estimate .09 h device at the measured ~190 s prefill plus load. Compare all 512 rows to the previous checkpoints.

### Through the adapter, 16:32 UTC

b40f3fe0fdf. Dense, held and coordinate agent finished in .62 h. Add --window-kv for compatible standard 16-slot prefill only, .07 owner h estimate and .039 h to working integration. 465+8 CPU checks. Only T4096 binds select the changed layout. Preserve every smaller window and the packed cold path. Explicit empty env overrides stale flags. Require fresh CPU parse through server, sweep and worker. Plan .04 device h per configuration using 1797684694 with unchanged logits as a baseline.

1797697771-e204d06d27, .0731 h, unprotected GDP. 193.3263 s through 1048064. Recomputed FP32 at 482 scored positions and the strict check rejected mean KL .0048471 at p95 .0087730 and 98.96% top 1. Against the only flag difference in 1797690870, half protection, mean was .0025428, p95 .0083926 and top 1 99.17%. Gain of removing protection is only .149 s in this sample. Keep protection. The KL increase totals 1.110666, of which .904810 is at position 1048273 and .167060 at 1048083. At 1048273 the reference gives .6111 probability to token 14236, protected .3593 and unprotected .0768. Check wide and full on the same prefix before release. Estimated .02 host h, actual .012 h. A piped cost summary hit a broken pipe after four lines, use the complete ledger at the next checkpoint.

1797698035 (.0509 h). 12 independent and mixed prompt packs verified over three trials, including overwritten slots, caches, logits and layer replay on all-short sets. No reported differences. 16×128 packed 273.616 ms vs 517.648 ms at width four and 973.503 ms serial. Nine through fifteen active 128-row prompts took 271.100–274.779 ms. One 193-token row with 15 short took 378.193 ms vs 1015.215 serial. Width-16 mix with lengths 8–255 took 988.415 ms vs 1189.041 serial. Earlier queue bound confirmed. Keep the packed policy. Product, sum and fanout CPU studies finished .55 h combined.

### Reuse Blackhole unicast notification state

Estimate .25–.45 agent h, first delivery .19 h, integration .06 h, isolated .02–.04 board h and full .04–.08 h. 1797679950 measured .877 µs in W1 publication and .990 µs in W2 reorder and publication per group. One full nonposted atomic establishes address and wrap. The next seven in the same burst change only the destination coordinates and launch bit, with all original counters, sanitizer, debug, waits and barriers. 56→21 MMIO writes. 26→16 instructions per additional target, .052 µs before stalls or .13–.30 µs with 3–9 stall cycles/write saved, approximately 1–3 ms at T4096 if exposed. Register replay matched 4194304 command images with partial credit sets, late acknowledgements, busy command buffer and wraparound. 24 disabled Blackhole signatures identical, 26 opt-in, 1231 descriptor snapshots, 96 paired launches, nine variants sanitized on 28 route tables and lengths 0–592, twelve protocol mutations. Requires real pressure tests.

3cb7606e366 applied. Fanout 466+8 CPU controls passed, unchanged comparison and timing gates. 1797698218 (.0161 h). 35/35 checks T4096 L2, eight-row links. Unmarked controls 3783.916/3737.101 µs. Fold 3810.559, gains 3738.491, both 3756.075, duplex 3766.525, all 3814.315. Best improvement 22.018 µs vs control range 46.815 µs. Different winner from 1797691446. Retain prior cadence.

### Release settings, first selection at 16:40 UTC

3763399b02e queued the fanout tests. HTTP 1797698277 (.0550 h), 11904 IDs identical to 1797696745 across 93 requests, host decode 0/4346 and first tokens 0/93, no preemptions or prompt recomputations. B1 128/4096/32768 tokens/s 171.018/164.985/161.365 with TTFT 45.955/390.953/3432.924 ms. B16 55.828/37.065/161.112 with 270.527/4548.450/35229.836 ms. This was the control without 32 sparse waves, GDP gains 2 or sampler region 64 and with dot-five-all. Faster on all six points with those settings plus split-rows32 in 1797696745. 1797698475 (.0236 h) ordinary W1 vs tiled at the 8 aligned prefixes through 28672. All cache, projection and partial-length checks passed. W1 tiling won all eight by 601–748 µs/layer, saving 43.9 ms over the 32K prompt. Keep.

Schedule and audit work estimated .15 host h, .042 h through tests. The default model setting starts with the tuned combination while per-flag validation continues. Preserve the historical profile with --baseline, including all original flag expectations and failure cases on that configuration. Exercise every action and every permitted profile with each of the four schedules. Audit negative controls include substituting a different HTTP worker for a recorded baseline. GPQA now defaults to conversation (122880 budget instead of 65536, 11 capped losses previously). SWE defaults to extended (245760 context vs 131072, 13 concurrent workers in SWE100). The original comparison presets keep their original evaluation geometry. 468+8 tests passed. The dry run of qualification and both sizes of both evals estimates 399.5 device minutes, plus independent verification. No earlier result is attributed to this selection.

### Resident options and paired rank comparison

f28fa43130d. Estimate .08 h host for the scan modifier path and tests, .035 h actual. 469+8 CPU tests. Expose the three-phase start, idle count, ordered tail fallback and buffered relay to both one-user scan variants, with exactly one allocation for the latter from the previously validated decode workspace. All 30 nonempty combinations propagate through the worker. No modifier by default. Prior component projections .5–1.8 s per option need combined verification with actual prompts.

1797698561 (.0450 h) rank schedules, T4096, 28 expert layer outputs matched. half_both control 191.998/190.439 ms. Four simultaneous loads 187.352 (23 wins, paired 3.866 ± 1.465 ms). With direct planner copy 187.228 (22 wins, 3.991 ± 1.514 ms). Simple rank_pair control 190.502. Whole prompt estimate 2–4 ms saving before interaction effects. Compare direct vs half and blocked vs direct on the selected worker using 16 pairs and the unchanged exact assertions. Estimate .04 h device each. Selector gains are judged on served measurements.

### Locate distribution changes

54f0c415fbf. 1797698723 (.0244 h), 18 exact snapshot sets on 4096 rows. L5/L27 time in µs, rank-base 7229.5/6711.6, rank-sort 7203.6/6685.7, 216-row team 7124.1/6688.5, 288-row team 7161.5/6729.6, team-sort 7046.8/6694.2, team-overlap 7104.2/6664.0 and team-unroll 7061.7/6701.2. Do not infer a whole-worker improvement from these two layers. 1797698812 (.0233 h) repeated 1797697290, exact on all eight captures, 12.4633 vs 12.5361 µs/query P811008, latest index 8.6331 vs 8.6501.

Position report, .08 h estimated and .04 actual to tested CLI. 471+8 tests. Recompute FP64 log-softmax on all scored rows at the same reference positions. CLI also checks input IDs for session files. Run alongside the full role and cold-restored checks. For example from checkout root, `python -B -m models.autoports.nemochonk.report_positions "$MODEL_DIR/reference/_local/tool-control" "$MODEL_DIR"/.work/{1797672542,1797693386,1797680600}-*`. Throws on any aggregate miss.

* 1797690870→1797697771, exactly reproduced the 1.1106664 total increase at 1048064. 1797672542→1797680600, complete control, protected weights reduce the reference probability error on token 40223 at position 315 from .16635 to .05555. That row accounts for .06260 of the .27021 KL reduction. Mean .0027892, top-1 128/128, p95 .0130998 fails.
* 1797693386, wide gates. At 255 KL dropped .050337→.016038. Reply aggregate .0018343/.0095705 and 98.33% passes despite KL .067341 at position 350. The control fails .0035346/.0209503 and 99.22%. The clipped teacher p95 fell 1.48389→1.02459 but remains a failure. KL changes include −6.997 at 376 and +6.183 at 234. The masked position comparisons preserve every scored row, including these outliers. All four supplemental commands containing at least one failing run returned status 1 as required.

bc5de5429e8. First disagreement in teacher input IDs between full tool reply and control is at position 259. Positions 196–258 have identical TT logits for all three controls 1797672542, 1797693386 and 1797681748. Cross-check and bibliography update .02 host h forecast, .014 h actual. At 16:51 UTC reviewed the [current model card](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview), [Mistral 5 Nano documentation](https://docs.mistral.ai/models/mistral-5-nano) and [upstream reference results](https://github.com/mistral/Mistral5-NemoChonk-Preview#reference-results) again. Confirmed the recommended sampling. SWE-Atlas-QnA-AA and HLE-Diamond on the card are different task sets. No official GPQA Diamond or SWE-bench Verified scores found for comparison.

### Packed short prompts and edge projections

1797698896 (.0542 h), C8 vs C6 1797696745. Pack join, carry-low reads, half_both in place of front_peer and medium_lead at 2048. All 11904 token IDs identical, no preemption or recomputation. B16 T128 improved 270.231→232.324 ms, B1 T2048 256.897→225.557. B1 T4096 389.830→392.338 ms and T32768 3413.430→3408.339 ms. Keep the short and packed changes. Check medium_replica and batch transfer on C9.

### HTTP job 1797698896-54f0c415fb

| Users | Input | Output | Runs | TTFT ms | Floor ms | Share | Step ms | DRAM ms | Share | Tokens/s/user | Total decode/s | Output/s incl. TTFT | Host steps | Host first tokens |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 128 | 3 | 44.867 | 25.945 | 57.83% | 5.7642 | 4.5084 | 78.21% | 173.484 | 173.484 | 164.739 | 0/381 | 0/3 |
| 1 | 2048 | 128 | 3 | 225.557 | 44.088 | 19.55% | 5.8694 | 4.5473 | 77.48% | 170.376 | 170.382 | 131.817 | 0/381 | 0/3 |
| 1 | 4096 | 128 | 3 | 392.338 | 84.171 | 21.45% | 5.8775 | 4.5555 | 77.51% | 170.142 | 170.147 | 112.394 | 0/381 | 0/3 |
| 1 | 8192 | 128 | 3 | 794.222 | 164.506 | 20.71% | 5.9289 | 4.5719 | 77.11% | 168.664 | 168.665 | 82.725 | 0/381 | 0/3 |
| 1 | 32768 | 128 | 1 | 3408.339 | 651.260 | 19.11% | 6.0661 | 4.6702 | 76.99% | 164.850 | 164.850 | 30.631 | 0/127 | 0/1 |
| 16 | 128 | 128 | 3 | 232.324 | 20.191 | 8.69% | 17.8548 | 12.3560 | 69.20% | 56.007 | 895.726 | 818.854 | 0/381 | 0/48 |
| 16 | 4096 | 128 | 1 | 4516.978 | 676.072 | 14.97% | 26.8287 | 8.4679 | 31.56% | 37.274 | 198.071 | 191.986 | 0/282 | 0/16 |
| 16 | 32768 | 128 | 1 | 34910.018 | 5494.599 | 15.74% | 6.0876 | 4.6705 | 76.72% | 164.270 | 31.962 | 30.517 | 0/2032 | 0/16 |

T128 expert unions across layers were 6680, 6449, 6480.
The 128/128 point meets **COMPLETE**, with 92.23% of the BF16 decode ceiling (188.095 tokens/s) and 0.528× its TTFT ceiling (84.993 ms).
T2048 expert unions across layers were 11448, 11465, 11542.
Batched TTFT uses a relaxed FPU bound for mean completion, single-prompt work times (users + 1)/2 less mean arrival skew, with a minimum of one prompt.
Batched DRAM time weights measured step floors by active users in 1797698896-54f0c415fb.
Preemptions 0, recomputed prompt tokens 0.

1797699092 (.0495 h), 3-deep rolling with both edges. Exact on all eight prefixes, including scratch poisoning and four-way checks. Estimated full T1048576 saving 3.0841 s vs rolling without edges. P0/32768/81920/262144/811008/1044480 per-layer savings in ms −3.565/−.200/1.245/1.586/1.803/1.821. This supports keeping both edges for the million profile. The first-prefix penalty applies only to a fraction of prompts at this length. Validate final timing with the chosen relay depth.

Trace audit .03 host h forecast, .024 actual. This isolated attention harness prints allocator.cpp:141 once before the first replay. Its persistent buffers are built and warmed before capture. Later inputs and scratch poisoning use in-place copies, with no deliberate device allocation. The warning is per thread across traces, and by itself does not establish a live overlap. Queued a two-prefix repeat (.025 h forecast) with TT_METAL_TRACE_ALLOC_TRACKING and TT_METAL_TRACE_ALLOC_TRACEBACKS both 1 to verify before replay. Serving launch already enables the tracker.

### B1 expert residual split

At 16:56 UTC started two strong CPU-only studies, estimated 2.65 agent h for alternative T4096 MoE arrangement (190 vs ~43 ms floor) and 2.50 h to isolate further rounding error on both tool histories. No board work by agents.

1797699270 (.0550 device h), marked 112 steps, B1 C32768. Both control forwards 6.1821/6.1793 ms, feedback 6.2035/6.2023. Three expert residual workers at offsets 100/98/96/94k cycles saved 42.3/70.7/74.4/57.7 µs feedback and 42.4/67.5/72.7/53.5 µs forward. Best 6.1285 ms (76.205%), floor 4.6702 ms. All 12 route checks of 31360 IDs each agree with 1797674242, plus ten exact comparisons of 262144 logits, 2 tokens and every route.

Allow .06 host h and .06 board h for exposing this schedule for HTTP, ~1.2% B1 target based on the profile. Host .018 h actual to 472+8 checks. The --b1-tail option only applies to B1 staggered reads and BF16 shared rank partials. Also wired --b1-input for the scaler and fused normalization trials on all 72 B1 layers. Both remain off pending unmarked and HTTP checks.

1797699469 (.0278 h), 26 exact snapshots on T4096. L5/L27 in µs for ready-base 7212.2/6719.1, both 7218.7/6703.0, all 7241.3/6819.5, rank-sort 7134.3/6675.5, ready-rank 7213.7/6637.7, ready-rank-mix 7163.4/6711.6. Rank-sort saved 121.5 µs on the pair. Additional readiness signals did not beat this combined result. Leave them off. Analysis .004 h, forecast .01.

Commissioned another CPU study on the remaining T1048576 DSA gap (allow 3 agent h from 16:59 UTC). Earlier stage timing 155.37 s vs 8.95 s FPU floor, latest uninterrupted ~190 s for the entire prompt at 1048064, versus an earlier 260 s for 1048576. Compare across the same prefixes with exact ordered top-k and trace workspace.

56c3f208550. C9 HTTP with split96 queued. 1797699569 (.0289 device h), P811008, all eight layer outputs and ordered IDs exact. Relative to the same 3-deep twin-score workspace in 1797692335, 24-row score prefetch improves the index 8.7413→8.5211 µs/query and its final shared segment 5.7832→5.6022. Measured host time including index readback worsened 12.5701→12.8995. Resident-four achieved 11.032/7.1749. Leave score lookahead off. Measurement review .02 h estimated, .016 h actual. Double-checked GPQA timeouts, 1800 s is the maximum socket inactivity, not a total duration on long streamed replies. Prior capacity simulation and limit remain applicable.

### Horizon test repair and GPQA provenance

1797699673 exited 1 (.0461 h). The extended scan at P245630 matched all 130 cold/restored rows, restore 245600, initial .0018797/.0082004 KL and 96.923% top-1. The aligned-only bucket setup rejected P245630. The independent horizon summary also failed on the missing bucket results, as required. No final credit for the incomplete run. The native follow-up was not started by the chained command.

Preserve the aligned input guard and add a separate terminal-page path. Allocate the original teacher's exact page permutation from the restored full-page boundary. Check the hit equals that boundary and all 31 prompt tokens on the last page reach prefill. Each companion still owns fresh pages and supplies a contiguous suffix of 129 tokens. Four page crossings alone cannot expose all sixteen lanes, so remap at each initial step through one complete rotation before resuming the page-boundary checks. Retain the full bit equality check on every logit in every bucket, including the final prompt row. Tests reject a shortened hit, a nonmatching span, B8 capacity and unaligned input to the original planner. Forecast .07 host h and .10 device h to repair and test both layouts. Actual .022 h host, 474+8 checks.

Strengthened the GPQA audit (.035 h estimated, .014 actual). Regenerate each prompt, shuffled choices and gold answer at the pinned revision. Verify manifest order, CSV digest, settings, labels, visible final answers and scores including uncapped and capped responses. Replay against 1797644400 and 1797648519 verified 10 and 198 records. Unit cases include final-answer revision and adversarial prompt, label, prediction, score and inventory changes.

### Independent plane reads and register normalization

1797699840 (.0411 h), paired three-block relay at seven prefixes. Exact caches, updates, residuals and normalized inputs. Measured losses .683/21.097/21.792/25.755/27.703/27.730/25.055 ms/layer project 51.10 s added from 32768 to 1048576. Reject alongside the two-block chain.

1797699988 (.0022 h), L5/27/66 at 0,17,235,511. All twelve expert residual and input comparisons exact on 28 shards per case, matching gate choices and FP32 routes. 1797699997 (.0139 h), B16 integration of index modes 0/1/2/3/7, position 32768 268.32/272.36/272.09/273.42/270.00 µs. At 4096, 183.28/180.12/185.25/180.50/180.49. At 2048, 158.31/165.24/158.45/167.02/166.91. At 511, 148.67/152.31/148.63/152.17/152.29. All 20 ordered ID and 20 cache checks passed. Mode zero remains best overall.

Expert study .15 agent h to first patch (.5–1 h forecast). C4096 M32 group time ~4.4–5 ms vs 2.73 ms DRAM, ~2.33 ms busiest-lane FPU. Rank-block push L5/27 credits waited 1.22–2.22 µs per group. Split credits and retirement of dual exponent planes on the reader with separate activation transaction. Forecast 2–4.1 ms per prompt exposed benefit for 28 layers. Eight byte-identical disabled cases on synthetic Blackhole builds. .025–.05 device h probe, .05–.10 full. Allow .06 host h integration with the RMS probe.

Routed normalization: a second BF16 rounding of the 768-component sum before the FPU RMS introduced a gain bias in the CPU arithmetic model. Keep the sum, squares and reciprocal in FP32 registers and emit BF16. Preserve zero padding. Paired 100 layer/history cases, 58080 rows, 47120 scored. Default decode gain −318→−7 ppm, 387→308 scored routing disagreements. Prompt −323→−9 ppm, 410→339. Higher precision mode 7 −360→−7 ppm, 261→247. Avoid 20–24 KiB of L1 reads and writes, charge ~700–1200 SFPU cycles on the local worker, check wall cost before accepting. Forecast .01 device h isolated, .09 h for two full teacher jobs. No changes to release settings.

Integrated both default-off changes. Host .045 h including patch review through 476+8 checks. Tool-control per-layer mismatches on the three RMS path models above changed 22→15, 22→16, 14→16. Mode 7 has mixed evidence on this teacher. Disabled RMS objects unchanged in 13 Blackhole build pairs. Device checks still required.

### Release source audit and transfer controls

d094e7a66f6. Queued RMS isolated, paired six-teacher and independent credit probes against the reviewed patch set. Also commissioned a CPU bound for retaining beta and decay beyond BF16 (estimate .15 agent h plus .5–.9 if useful). Check the format reset from 25e8e2ebd27 throughout.

1797700047 (.0270 device h) six rolling extended prefixes exact, projection endpoints save .407 s projected from zero to 245760. Losses 3.585 ms per DSA at P0 and .098 at 32768. Win 1.36 ms at 196608. The extended scan remains off due to full-window precision. 1797700145 (.0069 h) T384 tied-index cases, pipe and exponential schedules. All heads, ordered ties and transport checks matched at P0/2027/2047/8192/16384/32384/32671.

1797700170 (.0200 h), B16 C short. Sixty 16/16 expert-set checks and 624 padded measurements, including bypass on inactive rows. Layer 5/66 all-active control 524.22/416.29 µs averaged across two samples, mask 2 514.77/403.37 and mask 10 515.64/402.28. Mean gains versus both local controls over all 28 bypass cases for each mask are 9.55/9.03 µs for 2/10. Subset of partial batches 9.04/8.54, full 12.6/12.0. Difference small, prefer full-model results. Other bypass cases 1/4/5/6/8/9/12/13/14 save 2.20/−3.94/−1.37/5.39/.05/3.02/−7.30/−4.72/1.85 µs per layer. Review .015 h planned, .010 h actual.

Allow .05 host h for a guard against mixed release settings and revision drift. Added --defaults to compare all tracked non-Markdown model files against each frozen job, reject experimental presets, verify the GPQA/SWE deployment profiles and compare the run specification byte for byte with bringup/run_spec.json. Failed jobs remain failures and require separate diagnostics.

478+8 checks passed at 17:11 UTC. Frozen spec byte match confirmed. Host work .035 h including tests.

### Late key reads at one million

59821a85ade. The release audit passed against HEAD and rejected the prior revision lacking routed_rms.hpp. 1797700243 (.0370 h), B1 C1048576, matched the saved 31360 route IDs per path and preserved all logits and tokens with instrumentation. Compared with 1797679812 forward 7.9992→7.9162, sampled 8.0327→7.9509 ms. Stage deltas in µs, GDP −47.01, DSA +6.00, dense −.10, MoE +3.91, head −41.49, isolated sampler −2.56. Most of the measured gains come from faster GDP residual and vocabulary work. Seeded feedback has reserved pages to advance to 1048688. This does not change the exposed context limit.

### feedback B1 C1048576, 10.00 experts per layer, marker effect +0.0024 ms

| Stage | Floor (ms) | Measured (ms) | Gap (ms) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000012 | 0.006901 | +0.006889 | 0.17% |
| GDP | 1.505787 | 2.084721 | +0.578934 | 72.23% |
| DSA | 1.389208 | 2.426734 | +1.037526 | 57.25% |
| Dense | 0.294960 | 0.363706 | +0.068746 | 81.10% |
| MoE | 2.074554 | 2.554899 | +0.480345 | 81.20% |
| Head | 0.417804 | 0.478294 | +0.060490 | 87.35% |
| Isolated sampling | 0.000000 | 0.037495 | +0.037495 | — |
| Unassigned difference | 0.000000 | -0.001850 | -0.001850 | — |
| Uninterrupted | 5.682325 | 7.950900 | +2.268575 | 71.47% |

1797700376 (.0267 h), T4096 18 exact snapshots across layers 5 and 27. Baseline rank 7226/6777 µs, low-up 7583/7226, low-down 7592/7229, both 8129/7673, fixed 7548/7216, balanced 7629/7268, team-three 7063/6670, low-team 7478/7221. Retain team-three as a probe. Drop all five plane variants and the combined low-team.

Recorded 1797661030 warm8 latest arrivals, projection 80.08, scoring 132.76, selection 28.94, TP transfer 17.74 and merge 19.16 µs, with profiling overhead. DRAM floor for all 64 MiB of index keys is 131.07 µs per DSA layer. First 8 of 128 pages overlap projection. NoC0 channels 0/2 scored in 110.6 µs vs 129.6 µs for channel 1 and 119.4 µs for NoC1. Measured score wait 3.6/22.65/12.37 µs respectively. Worker location also varies. Weighted stripes reduced scan time by 7.57 µs but consumed the saving in ranking and merge. Keep equal-size stripes and vary only the channel of each steady reader. Ideal gain bringing the 132.76 µs tail to 122.88 µs at eight attention layers ~79 µs/step. Target 20–50 µs. Measure on all 112 steps against the prior exact routes, two controls bracketing the changes. .06 h host and .11 h board forecast.

479+8 host tests passed, including all eight layer substitutions and restoration of the control. Host .028 h through the new schedule and CPU checks.

### Paired controls and forced HTTP teacher capture, 17:18 UTC

1797700473 (59821a85ad, .0500 h) C5 at standard geometry passed 504 layer checks. Minimum PCC .9998723 and maximum relative error 1.41345% (MoE 67 T128). 106 worker settings verified. 1797700653 (.0191 h) unmarked B1 C32768 30 steps, controls 6.2468/6.2402 ms, one port 6.1956, two with cutoffs 50/49/48 at 6.1885/6.2007/6.1997. Two at 50 saved .0550 ms vs midpoint, 75.466%. All twelve ×8400 route checks and ten paired comparisons of tokens and 262144 logits exact. Supports two-port gains.

92235c0e52. 1797700722 (.0065 h) spare KV transport, 11 exact ordered rank IDs and head checks at 11904, 32384, 32385, 32768, 34048, 40832, 47000, 48768, 48769, 49152, 60032. 1797700746 (.0223 h) B1 C32768 marked DSA, index read lead control 6.2741/6.2685 ms vs late16 6.2415, early0 6.2404, early32 6.2389, early64 6.2622. Same twelve route and ten paired logit and token checks. At most 32.4 µs saved, pending unmarked. 1797700826 (.0303 h) P811008 distributed pilot lanes and tiles, eight exact ordered ID and head checks. Host 12.7647 µs/query and latest index 8.4598, scan 6.3255 and shared 5.1561. Slower than 1797690784 at 11.032/7.1749/5.1401/3.6779. 1797700936 (.0206 h) GDP T4096 direct8lead8 cadence sweep, 40 exact slice checks and eight PCC controls. Measured 3608.824/3673.783/3635.768/3607.517/3657.514/3663.170/3652.329/3620.438 µs. Best gain 7.114 µs against 11.614 µs control range. Leave unchanged.

Served replay forecast .35–.60 agent h and .05–.08 device h for one HTTP capture. Host implementation and checks .11 h. Keep the frozen short SWE inputs from 1797597639 including tool results. For each task replay five calls in order, scoring up to 512 generated tokens per turn (4018 complete logit vectors, about 3.9 GiB). For this diagnostic only, run a custom V1 sampler processor, recording input before forcing the next recorded ID. Verify exact prompt and output IDs, position counts, finite logits, restoration counters, and 100% host sampling. Report each token's two argmaxes and KL against the earlier build and require byte-exact logits for equivalence. Compare to adapter teachers separately. These timings and forced outputs are excluded from scores and throughput. Normal launches have no processor option. CPU 482+8 tests passed, including duplicate, premature removal, shifted prompt, length, finite and output guards.

### Attention selection and expert activation overlap, 17:27 UTC

* Long attention (attention17, .40 agent h CPU, integration forecast .05 h, .03–.06 board h per pair). Four resident groups, hit path only. Eight-page append from the existing score masks, falling back near the guard. Measured offline compiled instruction dependency model 74.8→52.9 cycles/page at seven-cycle load dependence. Charge 30 cycles per group for the guard and allow for reader overlap. Estimated T1048576 gain .60–1.14 s at relay depth 1 or .55–1.07 s at depth 3, if not hidden by other work. 17.5M simulated pages, 245760 boundary cases with UBSan including 560 full-hit rows, 63 offline Blackhole builds and 14 byte-identical disabled objects. Enable for study with the append member of --resident-options. Compare the same prefixes with and without this single specialization.
* Expert activation gathers (expert17, .30 incremental agent h, .49 h inclusive of independent weight queues, integration forecast .04 h, .03 and .07 h board). The next group gets one early grant into a larger activation buffer. Tagged peer reads and latent reads can run under the preceding computation. Existing waits imply 1.6–4.05 ms potential T4096 savings across 28 layers. Control for the overlapping projected benefit of weight read queues by testing peer, latent, combined and buffer-only cases. CPU checks cover 1276 prior snapshots, 16 synthetic objects and eight identical disabled builds, 0–592 counts, 84 activation lists, 12 protocol faults detected.

650ffe4f86f captured the replay contract, pending device. Static replay validated 10 prompts of length 1167–20119 and all 2017 recorded Xarray teacher positions against 1797653163. Attention and gather integration .033 host h including review, 483+8 CPU tests. No schedule changes for published profiles.

### Preserve recurrent controls, 17:31 UTC

1797701010 (.0961 device h), B16 C32768 112 sampled steps per schedule, 14.0008 ms DRAM floor. Controls 20.7661/20.7735 ms. Region128 20.7229 and region64 20.7207 ms, latter saves .0491 ms vs midpoint (67.569%). All three candidate and repeat comparisons matched 14336 IDs, 501760 route IDs and 4194304 logits. Supports the C9 region64 choice.
Correction to the RMS plan at d094e7a66f6. Its first pair of session jobs replays the three stress cases with layer inspection. The six-case series with full control precision includes standard short, 32K and 33811. Both sets use the original labels and masks.

The precision17 study (.5–1 h forecast, .55 agent h through sensitivity and CPU build checks, shared with RMS, .05 integration estimate and .01 h isolated plus .05 h per six-case board test) found an extra BF16 rounding of four local GDP controls. Under --gdp-history nearest, preserve three beta coefficients and the decay input at the W1 output width. Decode on SFPU before the nonlinearities. Same physical CBs, packet sizes and constants. Estimate 21 extra instructions/vector or .024 ms B1 and up to 5 ms T4096 for the combined option if fully exposed. The study checked all 65536 binary16 words and 28 compiled objects with identical off controls. On 128 saved GDP projections, local update error .058379→.047323%, routed cutoff RMS 48.56→40.21 ppm and 72→65 changed sets. On a dynamic CPU replay of the short complete tool control, protected GDP and routed normalization together scored .002852/.008323 before widening the controls. Widening raised p95 to .011858, and three more pairs also regressed. The simulator also exposed CPU matrix grouping differences across two teacher lengths with an identical prompt, now being isolated. Do not select on these local improvements alone. The unchanged served teacher gates decide.

Host .040 h through integration and 484+8 CPU checks. The switch is off for all released profiles. Verify L0/34/70 in isolation and T512 L34 before interpreting the integrated run.

### Separate the common tool prefix and the two continuations, 17:35 UTC

1797701357 (650ffe4f86, .0611 h) routed precision 7 matched cold execution on all 2770 rows. Independent FP64 rescoring against FP32 recomputed all masks, positions and aggregates. Short, long, agent, reply mean/p95 KL .000898/.003184, .001795/.005844, .002179/.007741, .002010/.009576 and top-1 99.15, 98.34, 99.02, 98.33%. Control .005422/.028582 97.66% and clipped .233180/1.099424 89.49% still fail. Keep this precision change disabled.

The two complete conversations share 259 tokens (197 prompt and 62 generated). All 7252 shared FP32 route sets matched in the saved tensors. First disagreement is input 259. TT must give identical distributions for decisions 196–258. Compare as integers including signed zero. CPU FP32 references differed by at most .00056648 logit, RMS .000013266, all 63 argmaxes equal. Both 1797693386 and 1797701357 match bitwise between the two TT histories. In the latter the 63 shared control predictions have .004909/.029389 96.83%. The other 65 have .005920/.023790 98.46%. The full reply continuation after that shared span has .001732/.008661 98.48%, explaining the better full-reply aggregate. Control high-KL positions 315,255,258,220 and 299 also fall in the baseline's worst seven. Report both breakdowns under the original strict aggregate check. Forecast .08 h for analysis, implementation and tests, .064 actual. 485+8 checks and an independent successful reproduction of both expected failures.

1797701578 (.0036 h) dense binary16 product trial with retention mode 7, 16 exact replica and replay cases (layers 1/3/69/71 at B2/4/8/16). 98.66–99.56/100.84–101.70/105.81–106.88/136.11–136.75 µs. B16 weight utilization 53.92–54.17%, 771–872 of 49152 differs vs nearest BF16. Minimum L1 margin 198592. 1797701592 (.0022 h) sampler 24 checks passed for B1/2/3/4/8/16 across greedy, card, mixed and unbounded. B1 greedy/card 15.354/16.734 µs vs .512 µs DRAM, B16 63.155/73.306 vs 8.192.

1797701601 (ef9c5cfbf6, .0697 h) 28 expert layers T4096, exact paired outputs. Context-specific paths experiment. Half controls 190.339/190.732 ms. Hops 190.060 saves .476±.743 ms (16/28 wins), rank_peer 189.135 saves 1.401±1.097 (22/28). Other routing schedules 215.055–227.953 ms, no wins over the control pair. Neither replaces the stronger simultaneous loads candidate. Reported .473484 s for the all-layer diagnostic uses the slow first schedule. Exclude from release TTFT.

GDP B1 characterization (gdpgap17) budget 2.15 agent h. Early QK first replay remains chained behind DSA job 1895424 and retains both matched controls. The current 32-layer gap is approximately .53 ms after two-port gains, with 11.66 µs recurrence between W1 and W2 on the expert-adjacent layers.

### Direct endpoint FP32 coverage and T128 packets, 17:40 UTC

Check raw HTTP logit distributions before forcing each next ID. Forecast .15–.25 h client, tests and scorer, .04–.13 h per device job, actual .067 h host through initial checks. Independent host reconstruction from the frozen reference files passed 16 request shapes and all expected input IDs. 487+8 CPU tests passed. Invoke serving.release http-accuracy and score via serving.report_distributions, with the corresponding adapter job for independent bitwise comparison. This is the same diagnostic host sampler as the SWE replay. These runs do not supply throughput or ordinary sampled output.

HTTP scoring handles prompt ingress exactly like each adapter run. Standard and million use cold prompts of 1/128/32768/33811 tokens and score the full 512/384/512/512 raw distributions, mask counts 482/354/482/512. Conversation and extended replay 129/32769/33812 including the first prediction from the last prompt row. When capacity permits, a final forced ID 2 is only returned after the last distribution and is never fed to the worker. At 245760 and 1048576, HTTP cannot return another token after processing the final input. Preserve those full 512-row checks on the adapter. HTTP reports 511 rows, 481 scored, ending at 245758 and 1048574 respectively. No skipped rows are imputed.

1797701853 (d60241b360, .0589 h). Packet sizes on 28 T128 expert layers, paired exact outputs. Controls carry-low/low_repeat 28.605/28.616 ms. Packet-low-16 28.517, saving .093±.026 ms (26 wins). Packet-low-8 28.577. High 31.078–31.318 and joint 29.316–29.434. This bounds the potential T128 TTFT gain at ~.21% of C8. First schedule for the diagnostic 54.819 ms end-to-end, 4.46% FPU.

### Overlap earlier QK and weight forwarding, 17:45 UTC

1797702066 (56cd4e6e49, .0545 h). Six-case comparison with full GDP, wide gates on both paths and binary16 decode TP. All 2770 rows identical cold and restored. Short/long/agent/full reply .002178/.004447, .001761/.004926, .002350/.008482, .001943/.009504 KL and 98.87/98.76/98.83/98.47% top-1 pass. Control .004463/.018972 98.44% and clipped .186610/.749493 90.47% fail. The common 63 decisions are identical across both tool histories but control p95 .031033, the other 65 have .016869. Lower aggregate p95 does not resolve this.

gdpgap17 .169 agent h through first delivery vs 1 h forecast, integration estimate .05 host h, board .03/.06 h for marked/unmarked. Three to seven readers forward their weights remotely. Reading the 20 packets takes at least 12.8 µs. The 17.72 µs observed tail includes a serial ~3.79 µs remote copy. Issue all reads, forward each consecutive pair or group of four as soon as its transaction completes and retain final write barrier. Estimated remote tail 14.46 µs. With QK replica release (isolated 1797677266 11.60→7.81 µs and 1797683601 11.63→8.27 µs) projected savings .052–.079 ms at B1 C32768. Compare gains mode 2, two delays past 50K cycles to check W2 contention. Only the 28 expert-adjacent GDP layers can move QK this way. CPU 28 offline objects with 12 byte-identical disabled pairs, 27 control and 54 new placements, 81 invalid cases, 1536 ASan/UBSan mock schedules and 251658240 bytes verified. Mock clock symbol conflict fixed. Multi-file formatter hit socket path limit in scratch. Apply repository checks to the patch.

488+8 CPU checks, integration .026 h. Release profiles unchanged. HTTP candidate C10 includes the C9 schedules with the three residual helpers at 96K cycles, plus packet-low-16 at T128 and rank_block_push at T4096. Compared with the identical tail96 C9 control, isolated estimates .093 ms at 128, 3.99 ms at 4096 and 31.9 ms at 32768 if replicated. Require exact matched output IDs and no regressions on the accuracy gates. Estimate .015 h preparation, .055 h service. Offline CLI verification passed after converting optional million KV to bool for the planner. No real launch failed in this check.

80f796cbfb9 queued tagged and early projection comparisons and C10. 1797702263 (.0647 h) pooled pilot with two lanes and fused rolling edges. All eight cache and 56 update/residual/normalization checks exact. First invocation of the timing report correctly rejected the incomplete last sample. Final paired rolling comparison saves −3559/−182/+1237/+1803/+1747/+1850/+2213/+1819 µs per layer at 0/32768/81920/196608/200704/262144/811008/1044480. Projected +3.5913 s saved over all 256 chunks by linear interpolation. Rank floor comparisons must use directly measured totals because of overlap. A special first-eight-chunk trace can save at most .228 s at the observed worst difference over 64 layer invocations. Keep one trace.


### 19 December, 17:51 UTC · visible answers by default

Vladan stopped speed tuning at 17:50 UTC. Job 1797702497 received SIGINT and is excluded. The supervisor logged the unclean exit and automatic QB2 reset at 17:50:43, released the snapshot and lock and all four device nodes were idle after the cooldown. No further queued speed experiments will run during acceptance.

Estimate 0.25 h for the first fix and live suite. In the pinned renderer explicit effort sets enable_thinking. The launcher supplies false only as a default. For a new chat response without tools in that mode, append the two native empty reasoning markers to the rendered prompt. Native low, high and max requests keep the original token IDs, including both max-effort evals. The sampler, caps, stop processing, reasoning parser and upstream tests are unchanged. The expected effect is visible output within short caps without exposing reasoning. The server charges two additional prompt tokens.

### 19 December, 18:02 UTC · API fix validated and acceptance frozen

Elapsed 0.182 h including the live run. 488 CPU model and serving tests, eight SWE image checks and the pinned tokenizer and grammar checks passed. Default chat adds the exact token pair 34, 35 and all three explicit settings reproduced native IDs. The suite made 138 requests with 141 choices. Empty visible replies dropped from 62 to zero. The concurrent case had 16 identical visible seed-zero answers and 16 distinct answers for the other seeds. No generated reasoning was moved to content. All stop, penalty, deterministic and coherence cases passed.

Job 1797702989-1009fc2c07, suite 560d03fc50f80b6ddbe7870872edc37c89c18bbf. 22/22 passed in 232.36 s. Host sampling 9745/12049 decode steps.

| Upstream test | Verdict | Class | Response ID | Evidence |
|---|---|---|---|---|
| `test_n[2]` | passed | Passed | `858df3f9b411930d` | 1 response |
| `test_n[3]` | passed | Passed | `b79e99d4486c2f1f` | 1 response |
| `test_max_tokens[5]` | passed | Passed | `80afccb3ec858a6c` | 1 response |
| `test_max_tokens[10]` | passed | Passed | `9e830ad30a4b074d` | 1 response |
| `test_stop[stop_seq0]` | passed | Passed | `81a4dde85b841b30` | 1 response |
| `test_stop[stop_seq1]` | passed | Passed | `9f884cedf1ef820c` | 1 response |
| `test_seed_reproducibility` | passed | Passed | `b71a63b7066f4516` | 2 responses |
| `test_coherence_verbatim_echo` | passed | Passed | `b25cbb2180ff27a8` | 1 response |
| `test_non_uniform_seeding` | passed | Passed | `84a79949c732d33f` | 32 responses |
| `test_logprobs` | passed | Passed | `b56635a171119f40` | 1 response |
| `test_determinism_parameters[temperature-0.0]` | passed | Passed | `a448c461243e3a65` | 2 responses |
| `test_determinism_parameters[top_k-1]` | passed | Passed | `8b66351e35c038eb` | 2 responses |
| `test_determinism_parameters[top_p-0.01]` | passed | Passed | `8a4b8fe07c44178a` | 2 responses |
| `test_penalties[presence_penalty-1.2-repeat_trap-messages0]` | passed | Passed | `b90b002049fb9d75` | 10 responses |
| `test_penalties[presence_penalty-1.2-natural_repetition-messages1]` | passed | Passed | `a14cd851ef769c9b` | 10 responses |
| `test_penalties[presence_penalty-1.2-semantic_repetition-messages2]` | passed | Passed | `aadbf9b069f064dd` | 10 responses |
| `test_penalties[frequency_penalty-1.2-repeat_trap-messages0]` | passed | Passed | `b64823e58fe4d86c` | 10 responses |
| `test_penalties[frequency_penalty-1.2-natural_repetition-messages1]` | passed | Passed | `ae2be391687db1ea` | 10 responses |
| `test_penalties[frequency_penalty-1.2-semantic_repetition-messages2]` | passed | Passed | `9c344d720279a31e` | 10 responses |
| `test_penalties[repetition_penalty-1.5-repeat_trap-messages0]` | passed | Passed | `ab0433819ce43ba5` | 10 responses |
| `test_penalties[repetition_penalty-1.5-natural_repetition-messages1]` | passed | Passed | `a642bbaa04e8de70` | 10 responses |
| `test_penalties[repetition_penalty-1.5-semantic_repetition-messages2]` | passed | Passed | `a22e817afb844d3f` | 10 responses |

Response IDs omit the chatcmpl- prefix. Penalty seeds list the baseline followed by the penalized requests that exhausted the 1024-token cap without visible text. Independent two-token controls from 1797702989-1009fc2c07 used a repeated first token 29180 and an alternative 3794.
- presence_penalty 1.2 changed the second token from 29180 to 3794.
- frequency_penalty 1.2 changed the second token from 29180 to 3794.
- repetition_penalty 1.5 changed the second token from 29180 to 3794.

Diagnostic requests follow the unmodified suite and do not affect its verdicts. Low is the minimum supported reasoning effort.

The release commit is 1009fc2c07fc12b9597855a4a1b1e84efd5f0049. The plugin remains at 6b5d58c. Run the pinned suite again, then standard, million-token, agent, short and long jobs with the release defaults. Forecast 367.1 device minutes and another 0.55 h verification. The physical model and launcher stay frozen while this report and private evidence are updated. Additional public card benchmarks are being prepared separately following Vladan’s request at 17:59.

#### Additional card comparisons planned during the freeze

At 17:59 UTC Vladan requested representative scored comparisons ahead of marginal tuning and discretionary long checks. The original acceptance list remains in the queue. All new clients are staged privately until the frozen measurements complete. Their expected duration depends on completion length. They will use the same server and sampling recipe. The [pinned card](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/734979ee6f2e51b194a223139ce58b00f7a6dde2/README.md) has scores for these additional tasks.

| Benchmark | Target and scope | Estimated time |
|---|---|---|
| [AA-Omniscience v1.1](https://huggingface.co/datasets/ArtificialAnalysis/AA-Omniscience-Public-v1.1) | 19.7% accuracy and 82.4% non-hallucination, 300 public questions of 3000 | 0.45–1.81 device h at 4–16K mean output, plus blind grading. Client took 0.08 agent h. |
| [SWE-Atlas-QnA-AA](https://huggingface.co/datasets/ArtificialAnalysis/SWE-Atlas-QnA-AA) | 48.4% with Vibe Max. Plan 64 sampled repository questions with the published rubrics. | 0.6–1.2 agent h preparation, 0.9–1.9 device h at 20–40K mean output, plus grading |
| [Terminal-Bench 4.1](https://github.com/harbor-framework/terminal-bench/releases) | 25.8% with Vibe Max. Use executable checks on a CPU-compatible subset from the public v4.1.0 source. | 0.75–1.58 agent h estimated preparation, 1–2.5 device h |

The Hub task HTML pages returned HTTP 403 for 27 Terminal-Bench tasks. No retry or alternate retrieval of these pages. The independent local builds use the public upstream sources already selected. The [public Omniscience set](https://huggingface.co/datasets/ArtificialAnalysis/AA-Omniscience-Public-v1.1/blob/main/README.md) has the same domain proportions as the full set. Confidence intervals on subsets do not account for task selection, harness or judge differences.

Terminal-Bench setup also excluded sound-change-cascade after a permission denial reading the solution control inside the isolated container (exit 126). This task is excluded and will not be retried. The local preparation record is in `.work/terminal19`.

The SWE-Atlas setup excluded paperless-ngx before sampling. Its repository reset lacked permission to create the git index lock with container capabilities dropped. No retry or change in privileges.

The Atlas runtime inventory emitted permission warnings for two unrelated host apt configuration files when listing a package version. No host installs, edits or retries.

### 18:33 UTC · idle scheduler frame in the diagnostic

The initial acceptance pass ended after 1797704937 (0.059 h including reset vs .043 estimated). This was a diagnostic defect. The host sampler captured one FP32 logit row. The next scheduler frame explicitly contained zero scheduled tokens, no finished requests and no preemptions. In the pinned plugin, model_runner._update_states temporarily removes an unscheduled row even though the cached request is still live. The diagnostic rejected this removal, which stopped EngineCore. The supervisor reset QB2 and observed its cooldown. No accuracy inference from that partial file.

Estimate .1 host h for the diagnostic fix, .04–.08 device h for a targeted replay, then repeat the acceptance pass at one commit. An idle interval may suspend a partially captured row. Every resume must have the same cached request objects, matching prompt, sampling constraints and full generated prefix. Reject sampling while suspended. The original teacher state machine, HTTP token checks, file size checks and sampler accounting remain in force. No change to production behavior. In the first sweep, all 93 texts and usage records matched the separate ID run 1797704739. All 11904 IDs matched 1797698896.
