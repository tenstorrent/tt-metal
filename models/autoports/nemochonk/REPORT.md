Current item: Check million-token stage timings, update measured floors and compare replay projections | Started 2026-12-18T20:30:59Z | Next: Reduce the longer-context index and attention gap | B1 32768 decode DRAM utilization: 66.448% forward, 66.261% sampled (1797624368, split, protected W1)

# NemoChonk Nano 95B A7B on QB2

## Checkpoint at 19:46 UTC, 18 December

Validation is in progress on four Blackhole chips. These checkpoints span different commits. Each decoder block is one program. Prompt attention overlaps adjacent projections where specified. The standard and million-token profiles have different KV budgets. Final checks must use the selected defaults for each profile.

| Outcome | Evidence to date | Open work |
|---|---|---|
| Sampled decode on seeded KV | B1 4096/32768 took 6.6688/6.8826 ms (68.66/68.19%) at 12c1e392b8. B1 at 1048576 took 9.2961 ms (67.99%) with XOR page order at 983d1b067a. B16 4096/32768 took 22.7029/23.8487 ms (68.11/68.12%) at ae76703517. | Test the same weight layout at all points. |
| Cold prompt through adapter | e531c02ea8 split experts and BF16 KV with 4096 rows, T128/4096/32768 in 0.05749/0.48902/4.22613 s (4.22/16.16/15.19% FPU). 3a7444a89e compact KV with 2048 rows completed T1048576 in 395.859 s (2648.86 tokens/s, 7.00% FPU). | Close the 32K and long attention gaps. |
| Served | HTTP 1797622135 at 12c1e392b8, 128 tokens out at B1 after 128/4096/32768, 150.43/146.88/142.13 tokens/s and TTFT 0.06624/0.50599/4.30831 s. All three TTFT targets met. B16 44.73/19.17/3.58 tokens/s/user including prompt interleaving. No host decode across 2353 timed steps. | Repeat with packed GDP, check interleaving and 1M. |
| FP32 comparison | 24 W1 projections in BFP8_B, 4 in BF16, shadow V. Jobs 1797616852 and 1797618990 matched exactly across 1920 teacher rows at B1 and B16. Mean KL 0.002518 short, 0.001396 after a 128-token prefix, 0.002616 at 32K and 0.002228 on agent text. Agent p95 passed at 0.009703. | Unsorted BFP8_B on all 28 W1 projections failed agent p95 at 0.011289 (limit 0.01). Sorting by norm gave 0.009227. Check session equivalence and 1M. CPU 1M reference in progress. |
| Served evaluations | GPQA 10/10 in 457 s (95% Wilson 72.25–100%), SWE Verified 1/2 (9.45–90.55%) in 341.80 s plus 191.38 s verification, both submitted. [Setup and model card search](eval/notes.md). | Rerun on final defaults, GPQA 198 and SWE 100. |

The [board ledger](#time-and-api-equivalent-cost) links job IDs below to model commits, command lines, exit status and measured device hours. See the [experiment record through 11:29 UTC](EXPERIMENTS_01.md) for plans, comparisons, failures and remaining risks. The item ledger below includes overlapping work.

## What executes on the chips

- Decode uses one MeshProgramDescriptor per layer for each physical batch 1/2/4/8/16. A layer contains its residual read, normalization, projections, recurrent or KV update where applicable, routing and expert computation where applicable, TP reduction and residual write. The shortcut reads the preceding mixer's input in parallel with the shared branch reading its output. There is no fallback graph of primitive operators.
- The trace also includes one TP embedding lookup and exchange before layer 0 and one final residual mixture, normalization and sharded vocabulary projection after layer 71. These use their own worker layouts and exchange protocols. The projection spans 262144 logits, which must be available as a result for teacher scoring and host policies. A separate token sampler reads these shards when requested, performs the global probability calculation and updates token slots and positions. This stage varies with the requested controls. A cached prompt chunk without a final token skips the head and sampler. Device input copies, result copies, and optional recurrent snapshot save/restore depend on host admission and cache ownership, so run at request boundaries.
- Each ordinary physical prompt chunk uses one fused GDP, dense or MoE program per corresponding layer. Sparse attention has three programs per window. The first contains residual mixing, normalization and projections. The second inserts cache rows, scores, selects keys and computes sparse attention. The third contains the output projection, TP reduction and residual. The sparse stage needs the projection workers and their L1 space for query and key data, candidate lists, and exchange. Co-residency would remove over a quarter of the search grid (see early design record). The standard 2048-token chunk uses one 512 and four 384 windows. The six-shard path uses four 512 windows. At T32768 eliminating two launches per standard window at the measured 5.88 µs gap would recover ~7.5 ms. Eliminating the write and read of 3328 BF16 projected and mixed elements per row per layer would remove ~3.49 GB/chip, or 6.82 ms of bandwidth at peak. Losing a quarter of the parallel workers for a 1.41 s stage is unlikely to pay for this. A 1-token prompt continuation uses the decode stack.
- For three or four independent short prompts packed into 512 rows, the dense and expert programs span all four 128-row segments. Each recurrent and attention segment uses its own complete layer calculation, positions and slot mapping, preventing state and KV mixing. Unused segments suppress cache writes. The vocabulary projection selects each segment's final valid row. All study-only omissions are excluded from validation and serving.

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

## HTTP speed checkpoints

Computed by report_served.py from raw client timings and counted scheduler steps. Total decode/s uses all delivered tokens after first responses, divided by elapsed time from first to last response token. Output/s incl. TTFT divides all generated tokens by the entire request interval. At B1 the TTFT floor adds one decode to the larger of prompt matmul time and one weight pass. The 128-token counts were replayed on 1797587742, and both prompt hashes and counts were checked against the two timed inputs. The earlier batched checkpoint records expert IDs in the timed trace itself. Recheck both on the release setup. All times in the table are milliseconds.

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


## Served evaluation checkpoints

| Run | Raw | Audited | 95% Wilson | Wall (s) | Verifier (s) | Output | TTFT (s) | Tokens/s/user | Total tokens/s | Host steps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| gpqa10 1797592235-c4e62ee1dc | 10/10 | 10/10 | 72.25%–100.00% | 457.05 | included | 118873 | 3.021 | 60.12 | 260.09 | 0/37274 (0.00%) |
| swe-short 1797597639-429cfca01f | 1/2 | 1/2 | 9.45%–90.55% | 341.80 | 191.38 | 39169 | 0.830 | 106.84 | 114.60 | 0/33586 (0.00%) |

Wall includes prompt processing and agent tool calls. SWE verification runs separately. Per-user decode rates exclude the first token. GPQA uses client stream timestamps and SWE uses server request timings.

| Run | Workers | Prompt | Cached | Recomputed beyond misses | Preemptions | Outside HTTP (s) | Reply flags |
|---|---:|---:|---:|---:|---:|---:|---|
| gpqa10 1797592235-c4e62ee1dc | 16 | 1916 | 0 | 0 | 0 | 0.02 | None |
| swe-short 1797597639-429cfca01f | 8 | 1126765 | 1024672 | 0 | 0 | 26.78 | possible_retrieval × 12 |

SWE short used both tasks concurrently at 429cfca01f, 8 available slots, 131072 context, 524288 requested BF16 KV, 16 prefix snapshots and 2048 prompt chunks. 37 full responses matched by ID, 102093 computed prompt tokens, 90.94% cached. All 12 retrieval alerts stemmed from requests tests. Of 54 commands in 22 model turns, the relevant URLs were example.com request preparation or loopback tests. The model inspected local git history, with no external fix fetched. The patch to requests/models.py passed. Both test_integrate variants failed on xarray with an unexpected dim keyword. That patch replaced dim with coord and omitted support for dim. All 2398 pass-to-pass cases passed. The agent inspected local history, including the original 2019 declarations, with no fetch. No cap, loop or garbling flags on either task. Earlier single-task attempts passed both, in 284.42 s at 59d6729848 and 355.45 s at f7decc1889, the latter retaining the dim alias. Do not combine those runs with this one.

See [evaluation setup](eval/notes.md) and [server metrics and audits](serving/validation.md). At the checkpoint's output length and aggregate rate, 198 tasks extrapolate to 2.51 h before longer completions and the final underfilled wave. Reserve 6 h. SWE currently has 86 stock and 14 compatibility images. The manifest digest is 5740c0708b6cd60c9ba2b7c7c1e54be2522b0ecc75beddc0e6bfb79085114e14. List compatibility and strict results separately.

## Teacher-forced accuracy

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

## API checkpoint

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

The two 1M batch targets coincide at B1 under the capacity substitution in the speed skill. At 1,048,576 tokens, 8 replicated DSA layers × (544 bytes of K/V plus 256 bytes of index keys) require 6.25 GiB per chip per sequence before guard pages. Job 1797600720 had 343,058,432 bytes left at B1. Two independent users need an additional 6.25 GiB. Neither B16 nor B2 fits this pool. The 1M decode benchmark uses additional guard rows to loop the final position without overwriting existing KV. The head in 1797618726 uses BFP8_B. XOR page order keeps each position associated with the same values. The cold prompt at 3a7444a89e uses BFP8_B head. Its uninterrupted final logits match the synchronized replay exactly. The latter adds 6.327 s in aggregate. The slowest layer type is DSA at 261.400 s against the 8.952 s FPU floor. Shorter points below use BF16 KV.

The samples here use independent checkpoints. B16 uses input-group weights with two passes. B1 has 24 shared W1 matrices in BFP8_B and 4 in BF16, mixed GDP with protected V, and retained wide and expert residuals. The 1M decode uses compact KV with XOR allocation and key network 4. These decode checkpoints use 1088-byte routed weight tiles. Prompt job 1797617933 uses 896-byte split tiles with two fidelity passes per plane, even lanes and BF16 KV. The older 1M prompt measurement used 1088-byte tiles and compact KV. Stage tables include signed residuals from the separate probes.

## 1797621945-12c1e392b8

DRAM floors count actual expert unions. Layer durations are start-to-start on a separate replay, followed by isolated embedding and head probes. The signed difference includes measurement variation and sampling on feedback steps if no isolated sampler timing was recorded.

### forward B1 C32768, 10.00 experts per layer

| Stage | Floor (ms) | Measured (ms) | Gap (ms) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000012 | 0.006949 | +0.006937 | 0.17% |
| GDP | 1.355965 | 2.250173 | +0.894208 | 60.26% |
| DSA | 0.471704 | 0.984673 | +0.512969 | 47.90% |
| Dense | 0.294960 | 0.362667 | +0.067707 | 81.33% |
| MoE | 2.152804 | 2.715886 | +0.563082 | 79.27% |
| Head | 0.417804 | 0.521268 | +0.103464 | 80.15% |
| Unassigned difference | 0.000000 | 0.037584 | +0.037584 | — |
| Uninterrupted | 4.693249 | 6.879200 | +2.185951 | 68.22% |

### feedback B1 C32768, 10.00 experts per layer

| Stage | Floor (ms) | Measured (ms) | Gap (ms) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000012 | 0.006949 | +0.006937 | 0.17% |
| GDP | 1.355965 | 2.250829 | +0.894864 | 60.24% |
| DSA | 0.471704 | 0.986239 | +0.514535 | 47.83% |
| Dense | 0.294960 | 0.362097 | +0.067137 | 81.46% |
| MoE | 2.152804 | 2.717359 | +0.564555 | 79.22% |
| Head | 0.417804 | 0.521268 | +0.103464 | 80.15% |
| Isolated sampling | 0.000000 | 0.040008 | +0.040008 | — |
| Unassigned difference | 0.000000 | -0.002149 | -0.002149 | — |
| Uninterrupted | 4.693249 | 6.882600 | +2.189351 | 68.19% |

### forward B1 C4096, 10.00 experts per layer

| Stage | Floor (ms) | Measured (ms) | Gap (ms) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000012 | 0.006949 | +0.006937 | 0.17% |
| GDP | 1.355965 | 2.249670 | +0.893705 | 60.27% |
| DSA | 0.357016 | 0.771631 | +0.414615 | 46.27% |
| Dense | 0.294960 | 0.362526 | +0.067566 | 81.36% |
| MoE | 2.152804 | 2.716017 | +0.563213 | 79.26% |
| Head | 0.417804 | 0.521268 | +0.103464 | 80.15% |
| Unassigned difference | 0.000000 | 0.033038 | +0.033038 | — |
| Uninterrupted | 4.578561 | 6.661100 | +2.082539 | 68.74% |

### feedback B1 C4096, 10.00 experts per layer

| Stage | Floor (ms) | Measured (ms) | Gap (ms) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000012 | 0.006949 | +0.006937 | 0.17% |
| GDP | 1.355965 | 2.250193 | +0.894228 | 60.26% |
| DSA | 0.357016 | 0.770161 | +0.413145 | 46.36% |
| Dense | 0.294960 | 0.362024 | +0.067064 | 81.48% |
| MoE | 2.152804 | 2.716608 | +0.563804 | 79.25% |
| Head | 0.417804 | 0.521268 | +0.103464 | 80.15% |
| Isolated sampling | 0.000000 | 0.040008 | +0.040008 | — |
| Unassigned difference | 0.000000 | 0.001590 | +0.001590 | — |
| Uninterrupted | 4.578561 | 6.668800 | +2.090239 | 68.66% |

## 1797622730-ae76703517

DRAM floors count actual expert unions. Layer durations are start-to-start on a separate replay, followed by isolated embedding and head probes. The signed difference includes measurement variation and sampling on feedback steps if no isolated sampler timing was recorded.

### forward B16 C32768, 62.65 experts per layer

| Stage | Floor (ms) | Measured (ms) | Gap (ms) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000192 | 0.014335 | +0.014143 | 1.34% |
| GDP | 2.150642 | 3.696722 | +1.546080 | 58.18% |
| DSA | 0.963176 | 2.480007 | +1.516831 | 38.84% |
| Dense | 0.294960 | 0.479164 | +0.184204 | 61.56% |
| MoE | 7.102506 | 11.702825 | +4.600319 | 60.69% |
| Head | 0.417804 | 0.604917 | +0.187113 | 69.07% |
| Unassigned difference | 0.000000 | -0.147369 | -0.147369 | — |
| Uninterrupted | 10.929280 | 18.830600 | +7.901320 | 58.04% |

### feedback B16 C32768, 120.81 experts per layer

| Stage | Floor (ms) | Measured (ms) | Gap (ms) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000192 | 0.014335 | +0.014143 | 1.34% |
| GDP | 2.150642 | 3.698472 | +1.547830 | 58.15% |
| DSA | 0.963176 | 2.485694 | +1.522518 | 38.75% |
| Dense | 0.294960 | 0.479165 | +0.184205 | 61.56% |
| MoE | 12.418583 | 16.104084 | +3.685501 | 77.11% |
| Head | 0.417804 | 0.604917 | +0.187113 | 69.07% |
| Isolated sampling | 0.000000 | 0.193726 | +0.193726 | — |
| Unassigned difference | 0.000000 | 0.268307 | +0.268307 | — |
| Uninterrupted | 16.245357 | 23.848700 | +7.603343 | 68.12% |

### forward B16 C4096, 61.51 experts per layer

| Stage | Floor (ms) | Measured (ms) | Gap (ms) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000192 | 0.014335 | +0.014143 | 1.34% |
| GDP | 2.150642 | 3.696178 | +1.545536 | 58.19% |
| DSA | 0.504424 | 1.654779 | +1.150355 | 30.48% |
| Dense | 0.294960 | 0.479261 | +0.184301 | 61.54% |
| MoE | 6.998385 | 11.618406 | +4.620021 | 60.24% |
| Head | 0.417804 | 0.604917 | +0.187113 | 69.07% |
| Unassigned difference | 0.000000 | -0.114376 | -0.114376 | — |
| Uninterrupted | 10.366407 | 17.953500 | +7.587093 | 57.74% |

### feedback B16 C4096, 117.27 experts per layer

| Stage | Floor (ms) | Measured (ms) | Gap (ms) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000192 | 0.014335 | +0.014143 | 1.34% |
| GDP | 2.150642 | 3.698546 | +1.547904 | 58.15% |
| DSA | 0.504424 | 1.655500 | +1.151076 | 30.47% |
| Dense | 0.294960 | 0.479172 | +0.184212 | 61.56% |
| MoE | 12.094794 | 15.793010 | +3.698216 | 76.58% |
| Head | 0.417804 | 0.604917 | +0.187113 | 69.07% |
| Isolated sampling | 0.000000 | 0.193726 | +0.193726 | — |
| Unassigned difference | 0.000000 | 0.263695 | +0.263695 | — |
| Uninterrupted | 15.462816 | 22.702900 | +7.240084 | 68.11% |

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

## 1797600720-3a7444a89e

FPU floors use useful matmul work. Synchronized stage timings include host waits absent from uninterrupted prompt measurements.

### Cold prompt 1048576

| Stage | Floor (s) | Measured (s) | Gap (s) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000000 | 0.993677 | +0.993677 | — |
| GDP | 6.800365 | 38.467708 | +31.667343 | 17.68% |
| DSA | 8.952347 | 261.400204 | +252.447857 | 3.42% |
| Dense | 1.041204 | 4.464389 | +3.423185 | 23.32% |
| MoE | 10.932644 | 96.859760 | +85.927116 | 11.29% |
| Head | 0.000003 | 0.000580 | +0.000577 | 0.46% |
| Unassigned difference | 0.000000 | -6.326858 | -6.326858 | — |
| Uninterrupted | 27.726562 | 395.859460 | +368.132898 | 7.00% |

### Extension from a cached prefix

The two DRAM times assume maximum and minimum overlap among previously cached KV rows used by the new queries. Both include one read of the prefix index keys and the recorded expert unions. The utilization column uses the larger of the FPU and lower DRAM floors. Times are milliseconds. At maximum context the last legal full window is used.

| Prefix | New | Expert reads | FPU | DRAM min | DRAM disjoint | Measured | Utilization |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1046528 | 128 | 5195 | 4.288 | 25.502 | 27.713 | 207.022 | 12.32% |
| 1046528 | 512 | 9200 | 17.144 | 38.579 | 47.457 | 292.023 | 13.21% |
| 1046528 | 2048 | 12151 | 68.590 | 48.229 | 57.107 | 978.758 | 7.01% |

<!-- cost-start -->
## Time and API-equivalent cost

Snapshot at 2026-12-18 20:09:42 UTC using bringup/run_cost.py, including subagents. Item hours follow the status line at the top of the report. Work can overlap queued board tests and background CPU reference generation. The board log covers all 1171 completed attempts, including 124 nonzero exits. See entries [1–800](device_jobs.csv), 801–1171 in `device_jobs_02.csv` (local). Durations in that log exclude time waiting for the lock and any reset between attempts. Paths beginning with `<model>` refer to this model folder. A blank plugin revision predates separate plugin logging.

$1,745.0444 API-equivalent · 3,247,116,026 tokens

18.9653 budget hours, 0.0000 paused. Agent spans overlap. Model hours sum agent spans. Cached and write tokens are included in input.

| Model | input | cached | writes | output | total | USD | hours |
|---|---:|---:|---:|---:|---:|---:|---:|
| gpt-6.3-astra | 3238452582 | 3210770564 | 0 | 5967105 | 3244419687 | 1744.4486 | 93.8317 |
| gpt-6.2-sol | 2677559 | 2603732 | 0 | 18780 | 2696339 | 0.5958 | 0.1299 |
| Total (elapsed) | 3241130141 | 3213374296 | 0 | 5985885 | 3247116026 | 1745.0444 | 18.9653 |

| Agent | input | cached | writes | output | total | USD | hours |
|---|---:|---:|---:|---:|---:|---:|---:|
| main | 1268714666 | 1258414920 | 0 | 1925694 | 1270640360 | 662.7917 | 18.9653 |
| 01a286b5-05d4-7ac3-9a03-b418459d2a4f | 508432855 | 503826584 | 0 | 1026040 | 509458895 | 279.4224 | 18.5668 |
| 01a286b5-1d12-7180-af9a-7c87f1b0b057 | 714729804 | 708665850 | 0 | 1419549 | 716149353 | 388.7599 | 18.7987 |
| 01a286b5-3598-7c43-a6d4-994c9b179ebd | 2677559 | 2603732 | 0 | 18780 | 2696339 | 0.5958 | 0.1299 |
| 01a286bc-b8e8-7762-b6aa-ad5fe05a7f78 | 746575257 | 739863210 | 0 | 1595822 | 748171079 | 413.4745 | 18.6888 |
| 01a286b4-8929-7f20-81e3-45cb5bfdf565 | 0 | 0 | 0 | 0 | 0 | 0.0000 | 18.8121 |
| Total (elapsed) | 3241130141 | 3213374296 | 0 | 5985885 | 3247116026 | 1745.0444 | 18.9653 |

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
| Combine rolling GDP W2 and shorter recurrent SFPU operations at 4096 rows | 428008 | 426640 | 0 | 436 | 428444 | 0.1990 | 0.0034 |
| Total (elapsed) | 3241130141 | 3213374296 | 0 | 5985885 | 3247116026 | 1745.0444 | 18.9653 |
<!-- cost-end -->

## Experiments from 11:30 UTC

11:31 UTC. 1797592864 at 831cd0ce05, lossless expansion across input channels, BFP8_B head, B1 compact KV. 514.99 s cold cache population. 391030784 B per chip free after trace capture. All aggregate gates passed, including the following 384-token continuation at position 128. The 128-position slices are diagnostic. Relative to 1797587945, KL improved from 0.002872 at short positions, increased from 0.000950 after position 128, from 0.002310 at 32K and from 0.001952 in the agent test. Cold 32768/33811 prompt times were 6.165/6.531 vs 6.074/6.470 s, with other changes since that control. Hold pending BF16 KV and speed comparisons.

### 1797592864-831cd0ce05

| Corpus | Position bucket | Scored | KL mean | KL p95 | Top 1 | Gate |
|---|---|---:|---:|---:|---:|---|
| short | all from 0 | 482 | 0.0022480 | 0.0043352 | 98.96% | pass |
| short | 0–127 | 128 | 0.0045036 | 0.0047603 | 99.22% |  |
| short | 128–255 | 105 | 0.0033771 | 0.0191797 | 100.00% |  |
| short | 256–383 | 121 | 0.0008895 | 0.0037899 | 96.69% |  |
| short | 384–511 | 128 | 0.0003505 | 0.0026666 | 100.00% |  |
| short | all from 128 | 354 | 0.0012294 | 0.0048297 | 99.15% | pass |
| short | 128–255 | 105 | 0.0019553 | 0.0075538 | 100.00% |  |
| short | 256–383 | 121 | 0.0011092 | 0.0043959 | 98.35% |  |
| short | 384–511 | 128 | 0.0007476 | 0.0028272 | 99.22% |  |
| long_32768 | all from 32768 | 482 | 0.0024007 | 0.0061430 | 99.59% | pass |
| long_32768 | 32768–32895 | 128 | 0.0052758 | 0.0185503 | 100.00% |  |
| long_32768 | 32896–33023 | 98 | 0.0027626 | 0.0075723 | 97.96% |  |
| long_32768 | 33024–33151 | 128 | 0.0009431 | 0.0033915 | 100.00% |  |
| long_32768 | 33152–33279 | 128 | 0.0007062 | 0.0033615 | 100.00% |  |
| agent_33811 | all from 33811 | 512 | 0.0024013 | 0.0087133 | 99.02% | pass |
| agent_33811 | 33792–33919 | 109 | 0.0022841 | 0.0078783 | 98.17% |  |
| agent_33811 | 33920–34047 | 128 | 0.0019976 | 0.0101453 | 99.22% |  |
| agent_33811 | 34048–34175 | 128 | 0.0024240 | 0.0083229 | 100.00% |  |
| agent_33811 | 34176–34303 | 128 | 0.0030076 | 0.0082261 | 98.44% |  |
| agent_33811 | 34304–34431 | 19 | 0.0015572 | 0.0094016 | 100.00% |  |

11:32 UTC. 1797593454 at 5d75060ba8, B1 L5, selected indices, heads, residuals and cache checks pass. Window vs dual prefix times at 2047/2048/32768/65535/73727/131071 were 117.48/136.79/172.72/215.87/225.02/287.09 and 97.35/113.76/145.01/185.09/192.87/250.96 µs. Aim for 257 µs saving at a 73728-token limit. Use the concurrent full-stack comparison before selecting the default. Checked host scheduling and allocated 0.04 h to organizing the evidence. Split the long experiment and board records by date and job number. The cost table still covers the whole session.

11:33 UTC. 1797593478 on 5d75060ba8. Adopt 3211271, prefix filtering at table capacities 2048 through 131072 and page multiples of 32. All 44800 recorded expert IDs identical to 1797591487. At 4096, 7.8031 and 7.8349 ms (67.966% forward, 67.689% feedback). At 32768, 8.0572 and 8.0756 ms (67.246%, 67.092%). Measured savings 139.6/218.4 µs with sampling. At 32768 the expert portion saved 104.2 µs vs 188 predicted, DSA saved 107.1 vs 112 predicted. The larger tier still uses four-way distributed search.

11:37 UTC. 1797593596 half-index and half-attention exact on captured probes. At 8192/16384/32384 keys score medians 170/322/620 µs vs 169/322/620 control, attention 571/568/621 vs 565/576/623. No gain. 1797593639 B16 credits exact 27/27. Keep W1/W2 3/3 at 577.775 µs vs 3/2 579, 3/4 581, 3/6 592, 3/8 599, 3/10 611, 2/3 582, 2/6 594, 4/4 584.

1797593620 B1 critical path L5/L27/L61 at 17, schedule 7 → 3211271 125.10 → 119.30 µs. Rank-max averages after router start in µs. Shortcut ready 22.2, all gates 35.7, selection 50.5, activation pairs 71.2/77.2/84.1/87.1/89.4. W2 notified 51.8, read IDs 53.1, weights 91.2. W1 notified 55.2, read IDs 58.1, weights 87.5. W2 output ready 93.7, normalized 99.5, expanded 102.8 then residual and program boundary. Estimate 0.15 h to reduce up to 4.7 µs of broadcast delay by sharing semaphores and delegating notification, expected 2.5 µs/layer or 70 µs B1.

11:39 UTC. CPU suite passed 104 + 7. GDP prompt 1797593671 T2048 2322.56 µs and 1797593706 T4096 4377.80 µs, all identical including partial and empty continuations. 1797593833 isolated L0 million-token carry final state relative L2 0.002904, history 0.002098, worst head 0.005155. 1797593781 at 524288/1048064 raising multicast threshold from 32768 to 131072 reduced long DSA body time 38.93/71.81 → 32.71/49.94 µs per token on synthetic regional probes. Qualify with real traces.

1797593854 explicit ID logprobs probe returns HTTP 500 list index out of range. Estimate 0.35 h to identify and fix. Separate GPQA admission profile found 98% CPU cost in repeated drop regex compilation during parser construction. Per launch cache by config and tokenizer identity. One exact ten-request CPU replay fell from 1023 ms to 40 ms cold and 3.5 ms hot, with stream parity checks. Expected mean TTFT reduction ~0.49 s on ten concurrent chat requests pending live rerun.

11:41 UTC. 1797593957 embedding T4095/T4096 exact 3729/3728 µs. 1797593973 corrected 16-argument offset, L5/27 T128/513/2048 gates 0/8/16 on the weight reader's NoC all exact, CB audit passed. L5 T2048 6471.7/6375.3/6285.3 µs and L27 6248.3/6126.3/6025.9. L5 planner ready 1321→1051 µs. T513 saved 50/52 µs. T128 only 9/4. Enable 16 on T512 and T2048. Estimate 91.6 ms model improvement for 32K. Verify T4096 separately before changing that default. GDP direct W1 best was 2296.79 µs vs 2316, test cached inputs and a two-transfer pipeline (reference/notes.md).

1797593973 last L27 W2 lane at 5544 µs vs earliest 5272, last sum 5617, receive 5773, normalized 5794, expanded 5852, combined 5901, trace 6026. A double buffered weighted sum could hide fetch and write waits but the sum stays mostly below the critical path, 73 µs terminal gap vs ≥8 µs transfer floor. L27 expansion cadence 140 µs, W2 head start consumed by round 13. Bound combining communication with the next expansion first.

11:43 UTC. 1797594026 forced resume at chunk 512 passed both repetitions of greedy, seeded and mixed penalty/logprobs with 1 preemption each, 130 generated tokens replayed and 318 decode steps (0, 0, 223 on host by mode). 1797594145 rejected T4096 before dispatch. The host entered the 16-marker layout which asserts a maximum of 2048. Connect the 32-marker layout directly on large fused prompts with separate mode checks and retain the old assertion. Estimate 0.04 h including unit probe. GDP burst trials in tt/gdp/notes.md.

11:43 UTC. 1797594172 T384 at 8192/16384/32384 median gather 460/467/485→237/239/324 µs, attention 565/576/623→326/342/427. Integrated KV staging probe to include up to 12.6 MB local fetch (24.6 µs floor).

Bound the final residual gap. L27 1797593973 expansion ~65 µs, combine ~51 per panel in series, 128 outputs at 6144 bytes each. Release at 32 or 64 rows within the existing 128, overlapping up to 38 or 25 µs of combining per panel. All 16 expansion workers acknowledge each slice before a helper consumes it. Earlier panes can stall on W2, expect 40–100 µs net at T2048 including the final panel. Estimate 0.12 h.

11:46 UTC. 1797594189 wide forced resume passed versus cold. Two greedy and two seeded runs at 16 users, five preemptions each, 390/390/392/395 generated tokens replayed. 1797594162 GDP scatter 142.26/143.64 vs 143.32/143.49 µs on two layers. Keep collectors.

Explicit token ID diagnosis. Completion protocol clears the ordinary logprob count when IDs are set. Old input_batch consumed only that count, lost the list, and vLLM indexed the empty scores. 6b5d58c passes 63 focused tests including mixed rows and slot reuse, 377 broader tests pass, six sample_time_grammar fixture failures reproduced unchanged at 9042cc6. Original 1797593854 HTTP experiment scheduled again. See [SWE audit](eval/SWE100.md) for frozen image hashes and separate strict accounting.

11:47 UTC. Additional fp32 contiguous 4096-row trace, 3 CPU workers at reduced priority, estimated 0.10 h CPU wall and 0.04 active. Use the first 4096 IDs of gold_32768, every layer saved, score the last 512 positions for cross-checks. Prior isolated T2048 trials repeated the short 512 rows. As an example 1797594145 on L5 at T2048 recorded only 464 distinct expert IDs. Real routing skew affects traffic and progress as measured across long prompt sublayers.

11:48 UTC. 1797594392 diagonal transfers exact at T128, 513 and 2048. At T2048 baseline, staggered latent only, gate only and both gave L5 6274.6/6241.6/6303.4/6253.144 and L27 6024.2/5989.1/6060.4/5999.1 µs. The ~34 µs isolated benefit on 2048 is worth checking on contiguous prompts before choosing this mode. 1797594342 threshold 3456 bypassed enough multicast stalls to bring synthetic index and attention to 32.29/45.39 µs at 524288/1048064 with exact outputs. Request real replay and alternative threshold.

GDP paired convolution, projected 4–6 µs per B16 layer from overlap within 83–104 µs critical region. Compare with prior order and check inactive states. See tt/gdp/notes.md.

11:50 UTC. Inactive rows have position -1. The B8 and B16 route paths can replace the unused selections with ten copies of one dummy expert and weights of zero. With B9 on a B16 trace, a maximum of 69 loads per layer saved versus 160 at 1.67 MB each. Typical expectation when all padded inputs resemble one another is only 9 loads per layer, about 0.82 ms DRAM minimum per model step. Also saves skipped route selection until the next active one. One extra 128-byte read per parallel decision (each at most 16 workers), overlapped with residual fetch. Test trailing and interspersed inactive rows with all live values exact on every chip. Estimate 0.2 h. 1797594454 fifth global cutoff exact 32.02/54.52 µs. 1797594508 parity band checks match. DSA loader overlap hides ≤1.5–3 µs/token on long tables (tt/dsa/README.md).

11:53 UTC. Served routes 1797594523 (5aba3076d0), 128 in /128 out, one repeat, 127 decode steps each. Recorder enabled. No host sampling. 3556 layer-steps per point. Reconstruction via report_http.py checked every recorded step and token count.

| Users | Mean active experts | DRAM floor ms/step | Served ms/user token | Share | TTFT ms | Tokens/s/user |
|---|---:|---:|---:|---:|---:|---:|
|2|19.12|6.108|10.420|58.62%|108.46|95.97|
|4|36.29|7.702|12.975|59.36%|185.33|77.07|
|8|65.90|10.466|16.636|62.91%|337.84|60.11|
|16|110.57|14.666|23.449|62.54%|622.81|42.65|

Simulating B16 via report_reuse.reads with 3 outstanding stripes and horizon 96 gives 122.36,119.56,116.06,114.49 W2 or W1 reads with 16,18,22,28 total slots. Reuse the gate and latent input space after the last projection. Allocate one storage block with the first 96 BF16 tiles for projection weights and the rest for 8-row activation tiles. Reclaim both as BFP8_B only after all projections have reported readiness. Compare 22/18 and 24/19 vs 18/16 (dedicated W1 held at 22). Lower bound saved ~0.22 ms/step at 22/18, excluding overhead. Estimate 0.15 h. 1797594648 mixed RNG negative control reproduced 89/89/75 mismatching tokens from scored/joined/staggered compared to solo. Companion policy queued.

11:55 UTC. 1797594753 disabled resume cap. Two preemptions rather than the one assumed, A at 545 and B at 641. After the 448 shared hit A deviated from cold at generated ID 180. Keep negative control, add focused single-eviction case. 1797594850 schedule 28377095 at 589b63e6aa, B1/32K 8.0254 and 8.0482 ms (67.512/67.321%), 4K 7.7839 and 7.7926 ms (68.133/68.057%). Sampled gains 27.4 and 42.3 µs, all 44800 selected IDs preserved. Enable insertion unrolling.

T4096 initial L1 W2 scratch estimate 776512 bytes vs ~735104 available at 149 KiB config ring in the B16 model (based on 1797573092). Estimate 0.10 h. Alias the latent projection's input configuration and result with the upper 2048 rows of immutable latent columns, written only after the projection. Reuse the route scratch as the sole W2 operand once all routing is done. The single-stage W2 drains its last output before advancing so 3 tiles suffice. Predicted footprint 729280 bytes including the contiguous 120896 byte plan. Check numeric replay, CB overlap and real integrated trace.

11:57 UTC. Contiguous 4K completed in 574.86 s (0.160 h CPU). Reproduce with reference/prompt_trace.py --generate. At 28 routed layers the mean number of distinct experts is 447.86, range 365–510. T4096 vs 2×T2048 vs 8×T512 vs 32×T128 takes 1534.96 vs 1795.39 vs 3254.86 vs 7322.29 groups of up to 32 rows. Each group reads 1,671,168 bytes per chip for both projections, so 14.5% fewer groups reduces this traffic by 0.850 ms of DRAM time per layer, 23.8 ms for 4K. Extrapolating ~5 µs/group gives 36.5 ms.

1797594913 fast tail matched exactly at T512 plus 262144/524288/1048064 regional context but 23.38/38.43/71.50 vs 23.35/38.93/71.81 µs per row is marginal. 1797594980 T128/512/2048 prompt routing 0/1/9/13 exact, 0 vs 9 at 2048 6280/6269 L5 and 6019/6015 L27. <0.2% on this part. Keep the default. Reproduce prefix collision on the original two-eviction control and a separate one-eviction diagnostic measuring per-request forced spans. Preserve checks against every cold ID on both workloads.

11:59 UTC. 1797595038 alternate latent feeders completed exactly but regressed T2048 at L5 6268→6419/6421/6425 µs and L27 6022→6383/6369/6366 µs. Extra downstream NoC synchronization outweighs W2 row assembly. Drop.

Try an independent use of those workers after shortcut readout, estimate 0.24 h. The 16 paired shared workers each re-read and tile the entire W1 input. At T2048 these 201 MB start around 920 µs and end around 2480 µs, overlapping expert weights and delaying all shared reductions. 16 former shortcut workers can prepare one copy from 12.58 MB DRAM with 512 rows of staging and a local gather, retiring after 16 consumers. Saves 188.74 MB or 369 µs of DRAM time, also removes tilize setup and 96 transfer barriers per 1024 rows on each consumer. W1 math floor 583 µs/core versus 1550 µs observed. Expect 100–300 µs T2048 before W2 limits progress. Check 512/513/2048 against the existing tiler.

12:03 UTC. 1797595097 B16 BF16 KV 73728, exact grouped MXFP4 weights. On short / after-128 / 32K / agent, KL means 0.001528 / 0.001147 / 0.002300 / 0.001596, p95 0.004316 / 0.004582 / 0.006877 / 0.007198, top-1 98.34 / 99.15 / 98.34 / 98.63%. All full windows pass. Higher mean and p95 after 32K than v1, notably the first descriptive 128-token slice at 0.005539 and 0.018664. The 32K prefill was 5.591 s vs 5.570. Check step speed for the hardware transpose before choosing. Estimate 0.05 h, no weight bandwidth change, transposition can impact unpack timing in the ~1 ms routed gap.

1797595300 fanout probe. The eight W1 captains relaying on each bank (schedule 129040391) improve 116.650/116.581/117.058 to 116.196/116.216/116.058 µs on layers 5/27/61. Potentially 17 µs/step. Estimate 0.04 h for direct full route comparison. 1797595269 multicast delayed to 131072 improved 19.840 to 19.276 µs/token at 262144, eight recorded sparse layers passed. Still testing overlap with detached attention.

12:04 UTC. Parallel shared W2 estimate 0.22 h. At T2048 in 1797594392 L27 shared W1/W2 completed around 2.42/3.42 ms. The first exchange starts after W2 but has its first weighted sums available near 2.58 ms. With W2 on the 16 former shortcut workers and firing every 128 rows, the whole 0.84 ms could disappear. W2 HiFi4 math ~583 µs per worker, versus W1 interval 1.52 ms. First bound the version that retains one end barrier before the exchange. Target 0.2–0.5 ms per block after DRAM and compute overlap with experts, at most 0.38 s for 32768.

12:06 UTC. 1797595381 chunk 128 greedy preemption passed twice, one eviction each, 130 suffix tokens replayed, host 0/318 and 0/321. 1797595515 failed before launching the T4096 kernel. A buffer index list in the large W2 alias descriptors shadowed the routing ID tensor. Rename locals, repeat unchanged audit and checks. Estimate 0.025 h.

12:07 UTC. 1797595536 4096-row attention accepted exact inactive, partial and full rows, updates, residuals and cache contents. Prefix 0/2048/12288/28672 costs 2.622/3.208/4.082/5.372 µs/token vs 2.995/3.773/4.552/5.721 in 1797591447. Applied to parallel 384-row windows with BF16 KV, table span [32768,262144), expected 0.12 s saved over eight layers at 32768. 1797595573 (94733368ff) earlier release of expanded rows exact all. 0/64/32 release T2048 L5 6268/6229/6226 µs, L27 6019/5984/5990. T513 gains 9–27 µs. Choose 64 on 2048 only, expected another 16 ms saved for T32768. Estimate 0.1 h for integration and validation. Larger gains require overlapping shared W2.

12:08 UTC. 1797573532 synthetic T2048 standalone no-scatter bound 548 µs (5318→4770). Delay the W2 store barrier until after next group's CB0 fill. CB17's prior contents remain reserved through the write and CB0 is popped before CB17 reservation even in the single-slot T4096 schedule. Preserve the original per-panel release after the barrier. Expected 0.3–0.6 µs × 280 groups minus queue effects, target 70 µs net. Estimate 0.10 h.

12:10 UTC. 1797595610 HTTP selected logprobs returned precisely IDs 1009 and 37 plus sampled ID each step, overlapping scores identical to the top-k control. 1797595707 P262144 eight captured layers exact, detached attention 20.85 vs 19.28 µs/token. 1797595734 screening bands 23.26/39.00/70.46 µs per token on L48 regional 262144/524288/1048064 with exact selection, marginal vs 23.35/38.93/71.81. Test delayed multicast past 65536 per shard with detached overlap. Expect ~3% faster vs cutoff 32768 at P262144, seeking the same or better at P524288/1048064. Estimate 0.035 h.

Revisit GDP BFP8_B with one protected V stripe on layers 1+, previously tested on split K and mixed head at 1797576269 before the routing normalization fixes. Savings ceiling about 0.59 ms/step on B1 input bandwidth on 31 of the 32 GDP layers. Current BF16 setup already overlaps some output traffic with input and has faster projections, so qualify on speed as well as fp32. Estimate 0.22 h.

12:12 UTC. 1797595853 padded routing exact for all live lanes and replicas, finite on inactive lanes, cleared all inactive route IDs and weights. L5/27/61 B16 fully active 593/560/582 µs, contiguous 9 users 527/521/504, scattered 10 users 486/468/485, all inactive 345/344/346. The comparison needs HTTP controls since many padded rows normally repeat ID or input. Estimate 0.10 h, target ~0.8 ms at B9 and equal timing on full B8/B16. Also 1797595788 paired GDP convolution saved <1 µs, unchanged W2 start. 1797595350 38 cached+direct GDP windows 2264.7 vs 2293.4 µs with the extra scan pipeline. No change.

Host startup 1797595610/5381/5097/4850/0650 reached layer 71 after 46/69/95/37/31 s. At 12:11 a CPU mincore sample found 95.832 of 95.833 GB v1 expert cache resident, 36.056 GB v2. Read-ahead on the standard release layout would miss at most 1.53 MB of cold pages here. Skip. Estimated screening effort 0.02 h.

1797595805 concurrent loader detached slow consumers at 3456. Layer 48 regional 524288/1048064 costs 32.76/44.49 µs, vs 32.29/45.39 with detach alone. Candidate ingestion still peaks at 22.37 µs, compaction at 8.08. Probe adaptive compaction with screening bands together, estimate 0.035 h.

12:13 UTC. 1797595875 plugin 6b5d58c companion policy, 96 sampled IDs. Zero differences vs solo on scored, joined, staggered (89,89,75 without), exact companion and logprobs. Host sampler steps solo 0/95, scored 95/95, companion 31/31, joined 97/97, staggered 31/95. Activate for compatible device-prefill and automatic seeds. Estimate 0.04 h to wire defaults.

1797595960 B16 alias cache levels 2/3/4 L5 599/591/584, L27 557/550/547, L61 574/569/559 µs. Audited high water declined 730368→721152. At 13 µs × 28 layers expect ~0.37 ms saved. Check every recorded selection against 1797590741 in forward and sampled decode, estimate 0.06 h.

12:14 UTC. Eight adjacent scores share the same bound to avoid a third rotation and screen contiguous runs in both ingestion paths. CPU 8.59M scores, 20916 partial skips vs 5063. At the peak 22.37 µs per token for candidate ingestion in 1797595805 expect ~1–2 µs before overlap. Estimate 0.2 h. At B16, the measured HTTP union of 110.57 vs estimated ~118 W2 reads at 19 slots leaves ~0.34 ms/step ideally for just W2. Estimate 0.07 h to price adaptive admission and a fixed gap sweep on captured routes.

12:15 UTC. 1797595975 plugin 6b5d58c recovered the preemption collision in both single and long twice, 162 replayed IDs each, 0 host picks over 268/267/301/300 steps. Select device seeded companions for the supported combinations, with explicit positive and negative controls, after 35 CPU checks and 1797595875.

1797596074 physical L5/L27/L61 T4096 with two gate readers passed numerical checks and static CB audit (729408 bytes). Compared with diagonal scheduling off/on at T2048 of 6297/6266,6303/6273,6405/6367 µs, T4096 ran at 11598/11570,11606/11584,11603/11572. Rounded router choices within each configuration have to match on-device logits, different sets vs full fp32 still occur (e.g. 62 of 4096 sets at L61). Diagonal gives <0.3% at T4096. Use two readers for opt-in T4096 and test through prefill including exact final logits and static layouts. Estimate 0.08 h. Projected 27–34 ms for 4K, 220–270 ms for 32K. Additional compaction probe on crowded sparse lists, 10685 lists tested on CPU, upper bound 8.08 µs per token on single slowest owner at P1M. Estimate 0.15 h.

On all 3556 layer-steps of HTTP 1797594523, level 4 W2 (19) cache at horizons 80,96,112 and 128 predicts 119.26/118.44/118.59/118.93 loads. Holding through the next occurrence only when its gap is at most 48 times the free slot count yielded 118.64. For slots 19/22/24 offline farthest-use estimates 115.89/113.52/112.34 vs 118.44/116.06/115.17 at horizon 96. Each evictable stripe must be clear of three outstanding credits. Potentially recover 0.23 ms before algorithm overhead.

12:17 UTC. Farthest eviction implementation estimate 0.18 h. Only search the resident slot table on a miss with nothing free. In 3556 simulated B16 layer-steps, a full search occurs 5.32 times per W2 worker and 1.78–2.95 per W1. Budget about 7 µs of overhead per layer for the label and victim searches before the expected gain disappears. Keep the three outstanding DMA credits, return a free slot only when the last use retires and protect cached hits through the last credit as well.

1797596132 at a447febe31 after local KV and early release. Two prompt trials 128/4096/32768 averaged 60.741 ms/0.63959 s/5.50049 s (previous 61.31 ms/0.65928 s/5.62928 s), 129 ms gained at 32K. Audited layouts and complete prompt comparisons passed. Still 0.9 s over 32K served TTFT target even before service overhead.

12:18 UTC. 1797596074 T4096 L5 final W2 scatter at 9245 µs, weighted sum completes at 10720. Sixteen weighted rows per worker per 128 rows, >10 µs each at the tail. Overlap the next row of 10×1536 bytes with current sum and retire the previous 2KiB output during the next sum. The 62.9 MB input costs at least 123 µs/chip, amid other traffic, barriers currently serialized. Ceiling ~1475 µs at the sum, ~0.3–0.6 ms at the layer after W2 overlap. Estimate 0.15 h. 1797596217 B8/16 selectors 0,1,9,13 exact. B16 times L5 597/597/595/596, L27 558/557/557/556, L61 578/576/575/576 µs. Only ~50 µs per full step, retest alongside capacity gains.

12:19 UTC. 1797596241 intentionally disabled the resume cap. Single eviction twice, then two evictions twice, same first discrepancy on generated index 180 all four times. Replayed [448,545) on single vs [352,545) with the cap. Keep cap on. 1797596343 failed to compile the optional staged W1 path following a successful baseline. Two panel constants in one scope. Board wrapper initiated its post-unclean-exit reset. Rename only the staging constant and retest, estimate 0.03 h.

12:21 UTC. Reprice the previously slower early-panel and read-ahead mixes after replacing 32 shared readers with 16. In 1797578847 the 32-worker schedule regressed T2048 7632→7712 µs under competing traffic. For 16, W1 input traffic falls by 201 MB. A 128-row release at 55 µs instead of after the last row at 900 µs could hide 845 µs of 1520. 1797596074 first sum at T4096 L5 4833 µs, exchange waits to 7028 for shared W2 and exposed last panel gap down to 684 µs. Test T513 and T2048 before introducing a 4096-row path. Estimate 0.06 h. Guarded CPU test command passed 108 model/serving checks and seven image manifest checks.

12:23 UTC. 1797596495, dual gate readers passed L5 and L61 T512/2047/4096. T4096 L5 planner 2616→2078 µs, full layer 11675→11588, L61 full 11672→11578. Most of the benefit is hidden pending shared W2 and sum completion.

Estimate 0.16 h for packing triples on shared W2 and expansion. L5 T4096 shared W2 1.84 ms, expansion 4.29 ms including waits. Six columns × 4096 writes × 16 workers × 2 projections = 786432 64-byte packets per chip. Packing in 96-channel groups cuts 524288 packets and 1024 write barriers per worker. At the exposed ~12–18 µs per group of 32 rows in these projections, math floors are 9.10/6.83 µs. Estimate 0.25–0.60 ms per layer before competing routed work.

12:23 UTC. 1797596548 03f0c61f7a B1 schedule 129040391 passes 44800/44800 route comparisons. Forward/feedback 7.7165/7.7391 at C4096 (68.73/68.53%), 7.9678/7.9859 at C32768 (68.00/67.85%). Sampled gains 53.5/62.3 µs vs estimated 17. Adopt per-bank W1 selection relay. The speed sweep will check HTTP impact.

12:25 UTC. 1797596599 split-shared exact. T2048 L5 6218→6188 µs, L27 5975→5949. Faster at 512/513 by 25–41 µs. At L27 exchange readiness advances 3618→2922 µs but scatter and sum are now exposed. Less than expected. 1797596626 T4096 balance 0 vs 5 L5 11587 vs 11615 µs, L27 11580 vs 11624. Retain 0 at 4096. 1797596461 L48 direct compressed index selection at P1048064 exact and 45.74 vs 44.49 µs with detached multicast.

Profiling correction estimate 0.07 h. An unexecuted pass had no valid timestamp on a worker after the shortcut or W2 moved. In 1797596599 ignore wide slot 1 and, for split only, shared slots 3/4. At 4096 older expanded timestamps tracked the first 2048 rows every 128 rows. Report every 256 rows like the scatter and receive. Reserve dedicated lines 56 and 57 in the optional timeline for the moved operations. Program duration is unaffected in uninstrumented runs.

12:26 UTC. 1797596661 at 82db202254 with table 73728, 589312 KV slots, 16 users, 2048 prompt. Compared all 1920 × 262144 logits with 1797591213. Exact in all four saved tensors. KL mean 0.002324 (short), 0.001235 (after 128), 0.001828 (32K), 0.001987 (agent), top-1 98.76/98.59/98.76/98.83%. Prefilled 32768 in 5.481 s. 1M CPU reached the end of the layer 30 sparse pass at 38945.56 s and is now processing layer 32.

Sixteen short prompts per physical 2048 trace. Of fourteen bursts, ten split 1+15, two 2+14, one each 3+13 or 4+12. Can combine 14–16 inputs without waiting. Expected TTFT 497–535 ms vs ~573 ms on four-prompt groups, reserve 160 MB for trace. Estimate 0.25 h, including logit, routing and KV comparisons, see tt/packed.md. 51 CPU tests passed in that subset.

12:27 UTC. 1797596791 W2 store retirement during next W1 gather, contiguous 2048 inputs L5/27/61. 6298→6291, 6305→6309, 6397→6400 µs. Below measurement variation. Leave off. 1797596746 detaching at 2944 vs 3456 exact, 33.45/44.33 vs 32.29/45.39 µs/token at 524288 and 1048064. Keep 3456 as candidate pending overlap and intermediate prefix checks.

Run SWE short together with eight-user solver geometry 131072 context, 524288 requested KV, 16 recurrent snapshots, 2048 chunks. Native stock images as in the earlier two individual checks. Neither raw task nor prompt token policy is modified. Estimate 0.20 h device time plus 0.08 h CPU verification. Compare generated token throughput, cache restoration, response validity, verifier result and host sampling. The first run of each individual problem already passed. This also exercises the global resume and mixed sampling policies, with concurrent tool feedback.

12:28 UTC. Correction to 12:18 timing attribution. The 1475 µs gap on L5 in 1797596074 is from the representative lane 0. The 24 bank and lane timestamps put lane 1 at 10564 and lane 2 at 10650 vs sum at 10720. Only ~70 µs exposed in the sum, not 1475. In 1797596626 T4096 balance 5, lane 0 trails start by 9836 vs 10350 for lane 2. Since shared readout formerly hid the effect of rebalancing and the split schedule allows this to surface, remeasure with split shared on. Estimate 0.08 h. Perfectly balancing the unsplit 9049/10339/10400 finish times could recover ~470 µs. Measure median over chips of latest scatter from all 24 channels and their individual stall attribution.

12:30 UTC. 1797596915 07338bcae5 B16 cache level 4 all 716800 IDs match 1797590741. Feedback 4096/32768 23.8602/25.0173 ms 64.847/64.946%, gains 0.295/0.279 ms vs 0.37 expected. Forward on repeated seeded rows 19.526/20.418 ms. Adopt the larger cache on striped B16 reuse schedules. HTTP probes next.

B1 gate priority estimate 0.09 h. The original 1797593620 timeline showed gate weights ending 25.3 µs, latent 30.0, shared projection 53.7 vs 15.36 µs gate+latent and 49.15 µs total initial DRAM. Launch one or two of four shared reads per bank with the gate to recover up to 4.6 µs at the likely cost of later routing. Test every singleton, paired release and full competition against baseline. Reject if expert stalls dominate.

12:32 UTC. 1797597010 T4096 opt-in fused prompt ran two 128 trials (58.67 and 59.22 ms) and two 4096 trials (567.76 and 568.48 ms). Not validated. Extra synchronized profiling trace failed TRACE buffer allocation at 4096 (245760 needed vs 231424 free per bank at that time) and wrapper invoked reset after TT_FATAL. Ordinary capture took 74162176 B of 96010240 with 926590976 B free for tensors. Retest with a 144 MB profile budget and 589824 KV slots, estimate 0.05 h. The production capture does not retain the extra stage tracers.

1797596915 B16 head 679 µs vs 418 floor. Estimate 0.16 h. Distribute BF16 readout over 16 workers with a parallel gather into projection inputs. Expected 90–160 µs saved if the 32 consumers avoid serialization through the one common 96 KiB source. Require exact normalized scratch and FP32 logits.

1797596828 delayed multicast 65536 + overlapped loader 32.48/44.21 µs at P524288/1048064; 1797596872 adaptive compaction and screening bands + detached multicast 32768 31.20/42.07. Proceed to length 1024 with actual residual and cache checks and the eight recorded P262144 replays. Estimate 0.065 h.

12:33 UTC. Additional 0.09 h for BF16 pool measurement and teacher replay. Requesting 589824 slots with 16 users adds 512 guard slots, so that diagnostic uses compact storage. For 589824 total with BF16 request 589312 slots, as in 1797596661. Both cover 4096 prompts, and compare served-path teacher scores to the 2048 admission control. At T4096, the 568 ms provisional time saved ~71 ms vs 27–34 ms estimated for the MoE alone. Suppress redundant accessor construction only in the path that routes and sums on separate workers. This clears repeated unused variable warnings from the warmup log without touching their checks.

For opt-in 4096 admission the launcher now budgets 96, 128 or 192 MB without packing, with four prompts, or with sixteen. The extra 32 MB for each includes the observed 23 MB increase and headroom for other trace content. At 2048 the previous 64/96/160 MB budgets are unchanged. Estimate 0.05 h, 52 host tests passed.

12:33 UTC. 1797597174 cache level 4 with farthest-use eviction off/on exact on full, padded and reused B16 lanes. L5 586.27/574.45 µs, L27 546.86/543.12, L61 558.15/539.50. B9 padded essentially flat (527.4/526.9, 517.8/518.3, 506.5/507.1). Full B16 estimate ~0.23–0.32 ms per step, test against 1797596915 measured IDs and step time. Estimate 0.05 h.

12:35 UTC. 1797597191 L5/27 real T4096, sum-ahead 3 cost 10/13 µs, no sustained gain. T513 gained 14/9 µs, T2048 gained 5/5. Leave off. 1797597278 repeat T128 body to 2048 with shared activation staging saved 172/169 µs, 512 saved 29/22 µs. Allow 0.05 h to confirm real prompts.

B1 projection reader trials. Check original vs two reader schedules with identical 1212 packets, profiling at 2047 through 65535. Estimate 0.13 h.

12:36 UTC. 1797597309 stage mix 4→6 L5/27 T513 saved 47/37 µs, T2048 199/203 µs. Shared panels alone slower by 70 µs at T2048. Repurpose the existing two-row CB3 during input mixing in the 4096-row layout too, keeping the output and panel configuration fixed. Estimate 0.08 h. Project 0.25–0.40 ms savings per MoE at 4096 (0.010–0.017 s per prompt). Cross with shared staging to detect contention.

12:39 UTC. 1797597390 exact MXFP4 grouping versus 1797596548 at B1 4K/32K feedback 7.7485/7.9906 vs 7.7391/7.9859 ms. Routes change (45.34% exact ordered entries over 11200 at 32K with feedback), 32K descriptive accuracy on BF16 also worse. Do not enable.

1797597484 and 1797597496, nonfinite shared and routed outputs at 513 with opt-in triple pack. W1 produces 34 tiles, leaving CB28 at page 4 of 6. Reserving three crosses the end of the ring. Dedicate a separate six-page CB30 for triplets. Estimate 0.06 h to fix and recheck. Grouped Q and IQ trial in parallel, 0.12 h. Eight groups of eight reduce source reads by 7/8 at 198 KiB, up to 2–4 µs and fewer atomic operations.

12:40 UTC. 1797597506 b0c4755119 16,15,14 full-size short requests then 14 varied 5–127. Pure serial, groups of four, groups of sixteen in ms each 987.6/575.0/461.8, 925.5/572.5/459.9, 867.2/555.4/459.1 and 735.9/525.8/460.6. 36 packed trace replays across widths, all logits and caches agree. Trace allocation 138518528 bytes. Estimate 0.06 h to check HTTP with 16-way admission and compare bursts.

SWE replay estimate 0.17 h. CPU measurements from two tasks repeated with independently jittered tool delays predict at B8 × 524288 BF16 token slots the 16/24/32 recurrent snapshot limits restore 75.13/87.21/90.69% of total text, 466/125/28 misses over 2000 calls. Another 108.4 MiB per chip buys roughly 1985 s of avoided prompt work if these tasks were representative. Check restores under 8 concurrent sessions with feedback before using 32.

12:42 UTC. Estimate 0.13 h for weight RISC counters. For L5 at T4096, 1535 physical × 2 × 768 × 1024 × 17/16 bytes gives a 5.01 ms floor for expert reads alone. Actual routing through W2 retirement cost ≈8.57 ms. Splitting weight and activation traffic across the two NoCs by lane on T2048 previously cost at least 393 µs (1797585927), and permuting W2 alone saved at most 18 µs (1797586452). Sample CB reservation, issue and read completion per slot, bank and rank to locate the longest chains. Planning upper bound 0.47 ms for matching all lanes to the current mean. Active probe only.

12:44 UTC. Estimate 0.11 h for asymmetric expert traffic. Six 104448-byte reads per bank and round take ≥9.79 µs DRAM. At a 32-byte 1.35 GHz port the six transfers in one direction would take 14.51 µs if serialized. Actual T2048 ≈15.86 µs/round (1797585927). Moving a W1 and W2 together slowed this by at least 1.38 µs. Test moving one W1 or W2 stream instead, avoiding a full lane switch and splitting the busiest link up to 12.09 µs for five readers. Also rotate this load by bank to avoid concentrating it on one lane. Target 0.20–0.40 ms over 284 rounds. The directional link value is a hypothesis, not the reported floor.

12:45 UTC. Estimate 0.19 h. Existing teacher recordings use single-request decode after capturing all buckets at 16 slots. Compare the actual 16-row decode trace to its one-row counterpart across all 262144 scores for four teacher windows, with heterogeneous prompt lengths, pages and slots. Every fixed text replays with the same chunk boundaries. Separate opt-in B1 tagged histogram trial 0.15 h. Avoid waiting for all 24 writes and 24 increments per round by publishing a phase in the high count bits. Prior histogram stage 16.9 µs at 32768. Aim to hide 3–6 µs, requiring exact sets even for all ties.

12:47 UTC. Four independent host tests passed on page allocation and permutation coverage. Queue simultaneous teacher comparison to 1797596661 at 2048, 16 slots, 73728 context and 589312 requested KV. Score four eligible windows across physical slot moves at phases 31, 0 and 1 of every page. Diagnostic path samples no tokens. Estimate 0.17 h for the SWE short audit including verifier and served measurements.

12:48 UTC. SWE 1797597639 pydata__xarray-3993 submitted after 15 calls. Reviewed commands with corresponding response IDs. Local git history d089df385 and 492303924 matches the two original 2019 blame entries, no fix retrieved. The patch modifies DataArray.integrate in xarray/core/dataarray.py. The requests task is still generating. Prefix-enabled trace arena leaves 1564293120 B per chip free.

Estimate 0.12 h for 8-way prompt trace. Project 235–250 ms vs 287 ms with four at a time. A physical 1024 FFN bucket is internal to packed requests. For sparse attention, 4096 captured queries across eight layers averaged 2.98 digit passes. The busiest worker had 276 winners on average vs 32 with a perfectly uniform split. Estimate 0.11 h for realistic checks against 32768 actual keys.

12:50 UTC. 1797598093 36c63e8f6f higher precision recurrent V in BF16 pool, short KL .002219/.005081 (mean/p95), 98.55% top-1. After 128 .001151/.004028, 98.87%. At 32K .002635/.005228, 98.96%. Agent .002128/.008538, 99.22%. Within bounds. No consistent KL improvement, including regression versus .001828 on 32K. Keep current defaults. Estimate 0.08 h to consolidate only audited evaluation measurements into one table.

12:51 UTC. 1797597639 scored 1/2 audited. Combined agent plus verifier 533.18 s. B1/B2 28003/5583 decode steps. 23 of 67 prompt calls interrupted a continuing decode across 15 gaps totaling 8.769 s or 2.57% of agent wall. Of 37 completions, 35 had an adjacent first decode, mean gap 4.91 ms. No evidence favoring shorter chunks for this workload. The two-request result is too small to make a kernel choice.

1797598201 served padding control, five through sixteen users, 128 tokens in and out. Estimate 0.08 h for active replay and comparison. Removing an inactive lane can save up to ten unnecessary expert IDs or 0.91 ms per step over 28 layers before shared routes. Verify that all response IDs and token sequences are accounted for.

12:53 UTC. 1797598311 3d5343ba2e. Real T4096 split shared, balance 0/3/4/5 took 11235/11338/11096/11137 µs at L5, 11331/11465/11228/11217 at L27. 4 saved 139/103 µs of the 470 µs balancing bound. W2 final scatter with 0/3/4 at L5 10718/10861/10580 µs. Per-bank counters from de996433cb across four ranks put W1 lane 2 and W2 lane 1 on bank 3 at 15.0 and 14.9 µs waiting for responses per group vs the other bank-3 streams at 6.5–7.2 µs. Only 1.5/1.3 µs waiting for free space on those readers. Bank 1 and 6 on W2 lane 1 follow at 13.9/13.7 µs. Both bank-3 workers sit one row beyond their bank's selected row. Move to same-row helper cores, with an alternative on the preceding row. Estimate 0.14 h, bound by matching lane 0's 9594 µs finish instead of 10718 µs (1124 µs). Target 300–500 µs.

12:53 UTC. The model directory's exception to the repository CSV ignore rule covered only the first 800-row log. Git skipped device_jobs_02.csv during staging. No force-add. Keep that generated file local and continue writing the log from jobs.log with ledger.py. Attempt timings remain visible in the report.

12:55 UTC. 1797598362 Octets for index comparisons without adaptive compaction exact 30.583/41.434 µs per token on simulated high prefixes at L48. Difference versus adaptive with bands ≤0.64. 1797598401 B1 early shared release masks 116.024 µs baseline versus 117.216–119.854 on three layers, no gain. 1797598423 at 985fd33397 first complete T4096 diagnostic, 590336 physical slots so BFP8_B KV. T128 59.27/59.10 ms, 4096 602.142/602.149, 32768 5302.02/5300.63. Compare BF16 at 589824 before policy changes.

Estimate 0.21 h to avoid nine of ten W1 and W2 matmuls for each inactive row at B8/B16, preserving the same trace schedule for live sequences in any slot. Even with a hot stripe in cache 1797583968 took ~352 µs total (L27 B16). After ~70 µs fixed work, proportional savings bound is ~111 µs per layer at 9 live of 16. Aim 40–80 µs, particularly for the seven-user sweeps. Parallel GDP diagnostic 0.12 h. Paired W1 115 vs 72.8 µs/128 rows local FPU floor. Overlap with ~100 µs scan permits up to 0.24 ms per 2048, before scan changes.

12:57 UTC. 1797598517 bands, adaptive compaction, detached multicast at 3456, overlapped loader. T1024 exact updates, residuals and caches in 15 integrated cases from P30720 to P1047552. Prefixes 30720/917504/1047552 cost 8.577/31.560/34.379 µs per token. 1797598564 adaptive-final slowed L48 at P1048064 to 42.624 vs 42.07 µs, leave off. Queue the validated window recipe on the full 1048576-token input with the 1M profile, 2048 chunks and extra trace space for synchronized replay. Extrapolate 350–600 s cold vs the prior incomplete trial at 867.95 through 1032192. The duplicate replay checks last logits and adds stage totals. Budget 0.55 h including both passes and startup, 0.07 agent h for analysis. Account for wall independently from the queue. Concurrent recurrent scheduling variants 0.18 h. W1 scan slack under current critical path at most 240 µs per layer, test additional TP depth and early entry together.

12:58 UTC. 1797598608 at 3bf5a1fc48, 589312 requested plus 512 guard slots BF16. Direct comparison to 1797596132 2048-row BF16: every final logit identical at 128/4096/32768. Wall −69.66/−575.60 ms at 4K/32K. Independent synchronized comparisons at 32K, MoE −505.95 ms, GDP −101.44, attention −55.00, dense −9.88, embedding +0.23, head −0.02. The 4096-row layout saved 10.46% wall but 32K remains at least 325 ms above the served TTFT target. Check actual cold HTTP TTFT at each point twice. Estimate 0.11 h. Production Exchange.precise=False remains standard, compare GDP lag options on this path too (0.05 h).

12:59 UTC. 1797598699 6d64bc89f6 farthest-use eviction. All 716800 IDs agree with 1797596915. B16 at 4096/32768 forward 19.4012/20.2828, feedback 23.6360/24.7323 ms (65.462/65.694%). Savings 0.224/0.285 ms with feedback. Defer changing the default until after the served paired padding run so its control uses the same cache algorithm. Estimate 0.08 h to recompute complete fp32 bucket comparisons. Also test deferral of B16 GDP state stores to protect W2 input release. 1.57 MB stores ~3.07 µs at peak, aim to recover up to 3 µs per layer. Estimate 0.12 h.

13:03 UTC. 1797598798 passed on both L5/27. Combined input pipelining and shared staging saved 62/66, 296/298 and 774/793 µs at T512/2048/4096 respectively, up to 22 ms across 28 routed layers per 4096 prompt tokens. Try balancing 4096 readers and expanding 64 rows (estimate 0.06 h, up to another 300 µs based on split-reader and earlier expansion traces). Probe recurrent schedule at B16 (0.05 h, up to 7 µs on long reader from 480 fewer calls), small digit table at B1 and replay SWE scheduling on CPU.

13:04 UTC. Corrected the initial 69-layer extrapolation to 28 routed layers. 1797598889 passed on 513/2048/4096 after CB30 isolation. Packing by three saved 134/137 µs at 4096 vs 774/793 with the staged option, so keep packing off and enable the independent shared tiler plus input overlap on the three tested large buckets. Full prompt, concurrent fp32 and served sweep to verify (0.12 h intervention). The spread of 128-row scores calls for further precision work on the first 256 tokens.

13:07 UTC. 1797598935 at 848a42a19b, width 16 exact through HTTP across both sampling policies, 4096 IDs. B16 TTFT 511.1 vs 618.0 ms, wall 591.1 vs 574.2 tokens/s across revisions. Trace 138.0 of 160.0 MB. Prepare auto choice with capacity guards, keeping explicit overrides.

Estimate 0.24 h for combined W1 staging and separate W2 release. 1797598798 L5 T4096 shared W1 until 4090 µs, W2 until 6029. Fabric receives first panel at 6220, last active panel expansion at 10576, even though summed expert outputs are ready between 4253 and 10200. Transfer shared W2 to the 16 input tilers when W1 finishes. Stream shared output in four blocks while the prior W1 workers perform expansion. Saves at most 1939 µs before overlap or about 400 µs after the last expert arrival if the latter stays fixed. Each additional 100 µs saved at 4096 gives ~22 ms at 32768. Keep the exact accumulation order.

13:10 UTC. 1797599075 at 6712802b75 passed 40 replay pairs across eight simultaneous users. 820 generated IDs matched fresh controls. Restored 144640 prompt tokens, computed 98844, 82 saves, zero skipped, zero host sampling. 1797599227 T4096 with separate shared W2 but no staging took 11220/11323 µs. Weights W2 lane 1 bank 3 had only 1.2–1.6 µs/group idle on credit. 1797599253 isolated L5 886 groups, 4626 µs control, asymmetric network slower on all variants. 1797599288 all exact. B1 group_tags 143.29 vs dual_prefix 148.41 µs at 32768, difference concentrated in histogram reduction. Probe local IK storage, 0.15 h estimate for analysis and test. At 32K, reading once into idle scratch rather than once per consumer reduces the DRAM minimum by ~128 ms before overlap.

13:10 UTC. Estimate 0.14 h to isolate large short-window KL contributions. CPU reference.outliers compared 1797596661, 1797587945 and 1797598093. The BF16-pool default's largest KL at 227 was 0.34624 with same top 1, then 0.13377 at 214 with same top 1. Together those two account for 76% of total KL in the 128–255 slice. At 49 KL 0.07485 and a different top 1. Capture intermediates for ten rows, requiring the full logits vector on each to match normal served admission.

13:11 UTC. 1797599311 at f02fb300b6 C73728 B16 all four simultaneous teachers and 12 fillers. 1920 × 262144 logits bitwise identical to 1797596661. The two long positions, a cold step-by-step request and a 128-token prefix run shared one trace, including independently shuffled pages. Index replay 1797599399 matched every selected key in 8 windows. 1797599421 started with the original eviction policy as planned. Activate farthest-use at B16 only, expected ~0.25 ms per decode step, supported by 1797598699. Enable 16-way packing and 4096-row chunks in the standard BF16 service, selected separately by eligibility, prior capture budget and scheduler support. Estimate 0.16 h to combine and qualify. Check 192 MB trace reserve and both greedy and seeded replay before using for evals.

13:13 UTC. 1797598201 vs 1797599421, 128 in/out twice per batch. B5/8/9/12/16 step ms 15.573/16.701/21.419/22.571/23.206 → 14.970/16.601/20.971/22.010/23.238, wall throughput 295/417/377/459/574 → 306/421/385/470/574. Zero host steps of 1270 per sweep, no preemptions or replay. Keep the inactive route mask when reusing weights with parallel shortcuts at B8/16, on the evidence of these live requests and exact live row checks in 1797595853. It bypasses selection for positions below zero. Full B16 differs by 0.14% in latency. Extra dot suppression still off pending measurement.

1797599530 on 035ed8853c, L5 4096 with split-shared 1, reader swaps 0/1/2/3/7/11/15/31/47/63 gave 11211/11392/11132/11038/11093/10910/10920/11070/10933/11374 µs. W2 final scatter improved 10735→10362 µs with 11. Try the three best combined with balance 4 and staging (0.06 h, upper bound 373 µs, about 84 ms per 32K prompt). Uninstrumented B1 group_tags vs all_digits and overlapped projection next (0.05 h, ~8 µs/layer with tags and projection based on the two profiles).

13:14 UTC. 1797599603, mean 20.115 µs/token at 262144 including index readback vs 19.84 with global cutoff alone. All eight captured attention layers identical to unpruned transport including rank-local IDs. At 1048064, 1797596872 measured 42.07 vs 71.81 µs/token. Adopt detaching slow consumers at 3456, adaptive compaction, overlapped loading and screen bands on the six-shard path. 1797599586 batched vocabulary stripes exact, B2/4/8/16 saved 5/18/31/83 µs. Enable for sharded batched readout. Requalify server parameters (estimate 0.12 h to inspect differences) and persist resolved physical trace settings with each evaluation.

13:15 UTC. 1797599653 skip-inactive products at B8/B16. All six layer and batch combinations passed live output, route, replay and L1 guards. All inactive B16 238 vs 345 µs at 1797595853, 9 active 444–466 vs 504–527 µs. The latter comparison also includes caching and eviction changes. Run paired cold HTTP controls from one frozen commit (estimate 0.14 h, up to 1.7 ms per step at 9 active). Neither server shares model or KV state with the other.

13:18 UTC. 1797599699 on 0dbf16dfc8 T4096, C73728 with 589824 physical BF16 slots. All four teacher logits tensors equal to 1797596661 (1920 × 262144 values). Prefill at 128/32768/33811 in 0.06058/4.75899/5.16262 s, including about 0.166 s gained at 32768 vs 0.17 s projected. DRAM free at B16 capture 596 MB per chip. 1M fp32 at attention layer 39, forecast 00:15 UTC Dec 19 ±2h.

Estimate 0.08 h on retained B1 MoE residuals. Original B1 1797593620 W2 outputs through ~95 µs, expansion through 103.3, next layer around 116. Prepare the nine independent scale products in the idle interval after initial normalization. Upper bound 12.7 µs, expected 0.5–2 µs given stores and additions still necessary. Use the existing two dense readout variants, bitwise across each row. Try GDP directed exchanges, 0.15 h for analysis and probe. Weight stall <1 µs after first panel vs 7.35 µs on partners in 1797599631. Cyclic placement could recoup 6–10 µs per panel.

13:19 UTC. 1797599793 on 508e335423 at B1 T128/4096/32768, 128 new, two repeats, step 7.6020/7.8110/8.0497 ms. User rate 131.54/128.02/124.23 tokens/s, aggregate including prompt 123.81/82.70/22.11. No replay, host samples or preemption. At 32K adapter occupied 4.75296 of 4.76553 s. Only 12.57 ms of 165.53 ms excess is outside it. The BF16 service reserved 192.0 MB with 162.24 MB trace used, 1137 MB DRAM free per rank. 1797599896 deferred state exact, slower 145.2/145.9 vs 142.5/142.2 µs. 1797599909 packed plus split shared 11182 µs L5 T4096 vs 10819 staged, keep off.

Estimate 0.12 h for a B1 MoE tail alternative. Instead of a second fabric publication, the existing receive contains all four shared contributions at latent normalization. Reduce them after that normalization during the 3.3 µs wait for expert expansion (max 92 µs per step) and keep the three sums in registers until routed contribution arrives. Keep order and precision. Requires 6 DST tiles in full synchronization mode and one readout pack instead of three. Check both full output and expert decisions against unchanged mode 0.

13:21 UTC. 1797599967, 4096 rows. All six variants identical on L5/27. At balance 0/4/5 without early expansion, L5 10816/10841/10857 µs, L27 10826/10839/10836. Releasing expansion at 64 rows gave L5 10668/10714/10662, L27 10729/10742/10663. Enable 64 with balance 5, projecting 35 ms saved at 32K. 1797599942 B1 candidate all_digits with projection mode 2 exact, 135.88 vs 146.02 µs dual_prefix and the same projection at 32768. Verify on replay. Pair two 64-row W1 projections per DSA weight read, estimate 0.25 h, floor improvement 0.216 µs/token or 57 ms per 32K. Unchanged arithmetic and saved cache required.

13:23 UTC. 1797600079 on 5c4f90d87e got through control 512 and stopped progressing after the first stream-shared launch. CB audit high water 747648 bytes. Code inspection found one buffer with two consumer RISCs. In phase 1 BRISC retires 96 CB27 pages at T512. In phase 2 unpack still has its own zero tiles_acked counter, so it can read unwritten tiles and send stale credits to pack. Blackhole llk_io_unpack.h uses get_local_cb_interface(input).tiles_acked both in wait and in pop. Give the tiler its own CB24 on the same L1 address, protected by W1 write completion before W2. No extra L1. Estimate 0.08 h for repair and validation. Schedule remains opt-in. 1797600033 exact T4096 GDP control/38/direct variant 4385/4338/4367 µs. Gain 47 µs implies ~12 ms over 32K.

13:23 UTC. GDP peer and helper fetches serialized in the 38-worker mode expose 9.58 µs per 128 rows. Try both orderings and a parity split, expected 3–5 µs saved per panel (0.13 h estimated). Split the 30.9 ms embedding stage between two links at 32K, upper bound 15.45 ms, target 13 ms and no extra model buffers (0.12 h). Verify against serial across all valid rows and all padding.

13:24 UTC. CPU grading on 1797599793 with BFP8_B vocabulary and BF16 KV. B1 at T128/4096/32768 DRAM times 5.25631/5.30340/5.41809 ms, decode shares 69.14/67.90/67.31%. COMPLETE at 128/128, 69.93% of 188.095 tokens/s and 0.804× the BF16 time ceiling. Neither bar missed. TTFT minima at 4096 and 32768 incl. one decode 0.08433 and 0.64726 s, shares 15.17/13.58%. 128 prompt uses 6676/6467 expert unions for these two timed inputs at 1797587742. Validate those counts again on release captures. Estimate 0.05 h to reproduce accounting.

13:24 UTC. 1797600079 watchdog at 13:24:09 after 160 s, triage and exit −9 at 13:24:18, automatic reset from 13:24:19. All 64 staging cores reported 128 CB27 pages pushed, 32 popped, occupancy 96, confirming the predicted loss of 96 credits when ownership changed. The 64 original W1 workers had 1536 pushed and popped. 49e40fbb70 assigns the stage to CB24. Exclude this attempt from validation.

128 TTFT minima for the two timed prompts estimated from earlier union counts, 31.033 ms mean, 45.4% of observed. New indexer schedule trial estimated 0.18 h. QKV stragglers finish ~12 µs after index-key and query outputs in B1 DSA. Publish the index rows early and overlap scoring while the other projection workers finish, aiming for 5–10 µs per layer where scoring is active, ~60 µs per C32768 step. Check all updated cache rows, attention and layer outputs for exact agreement.

13:26 UTC. Estimate 0.07 h for testing DSA output pulls in bursts of eight. Two links carry 192 rows apiece in a standard 384-row span. Reduce 192 read barriers to 24. At 0.15 µs exposed per barrier, potential 25.2 µs/window, 17.2 ms at 32K. Measure alongside the same paired W1 control on all four prefixes.

13:27 UTC. Recovered at 13:26:02, ties passed on 1797600362. No earlier jobs resumed after the forced exit. GDP rolling T4096 queued separately following the failed shared schedule. Two-NoC dense input trial (estimate 0.14 h), currently 128.5 ms at 32K vs ~55.9 ms adjusted to 64 active workers. Target 100–112 ms by splitting 24 activation tiles across both processors once weights have loaded. Estimate 0.12 h to join measured HTTP steps, prompt hashes, recorded route unions and the tier calculation on CPU.

13:28 UTC. Rejoined raw timestamps and step counts for all 7 points across the two featured HTTP jobs. All 124 CPU tests including hash and wrong-usage checks passed plus 7 SWE tests. 1797600373 width 8 exact incl ragged, 286.33→255.85 ms at B8 vs width 4. Keep as an option pending direct serving evidence. Neither B16 nor the B8 agent setup with prompt snapshots draws from the B8-only configuration.

13:31 UTC. Served audit complete in 0.08 h, including prompt digest verification in 31487cf86de. In 1797600512 (5d3bcdfbbd) T4096 B16 width 16 with both packing policies reproduced all serial and concurrent IDs. B16 T128 3 repeats averaged 509.85 ms to first token, 22.88 ms/step in second configuration. 1797600475 local index copies exact but no benefit, 2.643/3.214/4.080/5.398 versus 2.622/3.208/4.082/5.372 at four windows, drop. Per-head GDP release bound and 0.14 h estimate in tt/gdp/notes.md. Test T4096 ~4.338 ms control, aiming to expose 4–7 µs additional early work per 128 tokens.

13:32 UTC. 1797600656 at 31487cf86d. With staging enabled, moving readers costs 531/543 µs at L5/27 T4096 (mode 11), modes 15 and 47 cost more. T2048 also loses 275 µs or more. Exclude unless a distinct schedule changes the bottleneck. 1797600720 cold C1M started. While it runs, quantify expert grouping freedom at 4096 on real fp32 routes, estimate 0.16 h. L5 1797599967 finishes the first 256 sums 1.54 ms before receipt. Final sum trails the first by ~5.25 ms, nearly exhausting that margin. At 512 GB/s, removing each duplicate pair of W1/W2 reads saves 3.264 µs of DRAM. Measure deadline constraints before implementing any reordering. Attention all_digits and projection mode 2 feedback test targets 10 µs × 8 at C32K from 1797599942, ~1% per step. Scan diagnostics in tt/dsa/README.md.

13:36 UTC. Expert reuse study (0.055 h). report_prompt_reuse.py with fp4096 and 1797599967. Across 28 routed layers, 1534.96 work tiles per layer, 236/405/617/864/1087 reloads avoidable in windows of 256/512/1024/2048/4096. Marginal gains ~36/62/94/132/166 µs, using the later suppression run 1797588221 (4504→4374 µs T2048) and ignoring planner changes and imbalance. Modeled L27 sum delivery stalls for those windows 0/0/86/746/2989 µs. Keep chronological planning for now. The largest window without a stall on either layer promises ~14 ms before overhead at 32K.

Shared W1 (0.19 h estimate). 1797599967 L5 W1 duration 2657 µs. HiFi4 floor at 16 workers 128×2×96×64/1350 = 1165 µs. Each reads 128×196608 B of input over the NoC for ≥583 µs. Currently the input is delivered as one block before either of two columns starts. Split the input into halves of 48 tiles and hold both outputs in DST, preserving each dot order, then one activation setup and a combined 128-byte write. Overlap the second half with the first half matmul for a target of ~290 µs, up to 65 ms/32K before tail effects. Test alongside staged W2 and expansion triplet packing previously measured in isolation. The cold 1M job continues.

13:38 UTC. Two-column staged W1 prototyped in 5b1d2cd742d (0.025 h, device trials queued). For long decode, test the rank-sharded tagged index selection including all-ties at 1M as detailed in tt/dsa/README.md. For cold long prefill the full FPU bound is 27.73 s of which only 7.404 s is index score matmul. Trace individual layer types on a separate pass. Estimate 0.15 h to analyze compact KV traffic and opportunities to amortize prompt expert reads.

13:40 UTC. 1797600720 at 3a7444a89e reached token 1048576, 395.85946 s cold, 2648.86 tokens/s, FPU 7.004%, top ID 22296, separate synchronized replay under way. 1032192 took 387.996 versus 867.95 s previously. First 32768 consumed 3.048 s on MoE and 1.202 s on GDP. Projection and expert work is the majority at short offsets.

Estimate 0.12 h for T4096 compact trial. T2048 B1 at 1M has 343058432 bytes free per chip with 112 MB traces. The measured 4K workspace increment of 320004096 leaves ~7 MB for the per-stage timing run with a 128 MB trace buffer, too little to snapshot suffix state with allocator gaps. Reuse three 4096×3072 BF16 activation matrices between sequential layer programs only at long context and physical 4096, saving 72 MiB per chip. B16 compact trial 1797598423 at ~590K slots and the T2048 B1 timing suggest ~500 µs per 2048 rows saved on MoE, 7.17 s at 1M. Check full logits and stage costs.

13:41 UTC. 1797600720 at 262144, synchronized GDP 9.60 s, dense 1.11, DSA 32.89, MoE 24.21, embedding 0.247. Estimate 0.11 h board time for a real eight-layer capture at P811008. The 262144 capture has L64 median 821 µs per query group in attention, 354 µs in return. TP delivery is part of this time. Estimate 0.18 h for per-path measurement and transfer bound at Q8/S6.

13:42 UTC. Extend paired senders to the Q8/S6 worker grid. Four owner cores per six participate. Alternating owners across fabric ports halves the volume from 786432 to 393216 bytes per port per direction of the operation. At two rows per owner and ~354 µs per row in the return phase including waits, a 354 µs/window upper estimate. The 384-row trial saved ~60 µs, suggesting ~80 µs or 1.31 s/1M. Estimate 0.07 h for parity checks and timing. Report mesh-wide max completion differences across attention and return phases with entry skew included.

13:43 UTC. Code review found the new opt-in FAST_TILES BF16 split-KV path waited on both writers but released only the first input credit. Restore matching SECOND_DATA release before the initial device trial. Production path unaffected. For compact attention each worker must gather 2048 keys and values per query, 2048×2×320 bytes on the current split path. At 128 queries/chip per 512-row window this is 327.68 µs/window for DRAM and the padded 1024 HiFi4 products take 48.55 µs per query per worker. In 1797599603 layer 64, attention through pre-return took about 467 µs per query (difference of medians). Estimate 0.15 h for a conversion/tilize comparison. Also trial T1024 suffix (0.06 h board) for SWE as evaluated in serving/notes.md.

13:44 UTC. Attention clipped histogram CPU comparisons over 28.28M keys passed 8192 cutoffs, estimated upside 0.4–1 µs/token per long attention layer. Compare both against full selection including the high-skew regional L48 input. See tt/dsa/README.md. Test T1024 directly on the B8/131072 profile at 4096, 32768 and 65536, measuring extension from warm state and logit identity against a profiling replay. Mock serving capacity checks include B1 1M in test_dispatch.py.

13:45 UTC. The Q8/S6 --fast-compact variant uses Blackhole fast tilization only on converted BF16 data. The BFP8_B producer pair is retired during conversion. The extra full-selection comparison is automatic. Measured attention phase before return ~467 µs per query per owner at L64, with 128 tilizations of 8 tiles per query. At 0.25 µs per setup saved, the opportunity is 32 µs per owner per query, ~1.05 s at 1M if all exposed. Try with and without --kv-pairs.

13:46 UTC. 1797600720 clean exit, elapsed board 0.238 h including initialization, cold and separate profile. Recomputed all stage sums, route counts and suffix floors. At cached 1046528, 128/512/2048 rows 207.02/292.02/978.76 ms. 125 CPU checks and 7 SWE checks passed. At L39 in the CPU 1M reference, through token 606208 with 145 GiB available on host. 1797601578 repeats the upstream API suite with 4096 enabled.

13:48 UTC. T1024 is opt-in, 16 MB additional trace space. In 1797597639 SWE replay, generated-page reuse could avoid at most 38144 recomputed rows but fails cold alignment. Keep that off. T1024 projected benefit ~55–98 s at 100 tasks, see serving/notes.md. Require all 40 cold controls to match and all requested 32 snapshots to turn over at B8. 127 CPU tests plus 7 SWE image checks passed. T512 Q8/S6 paired score experiment estimates and host simulations in tt/dsa/README.md. Check both histogram methods on high-skew regional inputs.

13:51 UTC. report_api.py regenerates the full 22-test evidence table from API JSON, raw HTTP logs, replay controls, penalty boundaries and sampling counts. Estimate 0.09 h, actual 0.028 h. 1797566697 reproduced 12/22 with all ten failures independently classified. Job 1797601578 still running. The suite revision and tests are unchanged. In future --diagnostics runs, after all suite accounting, include the greedy repetition threshold check on that server. Reject mismatched ID or divergent echo control. 128 CPU tests and seven SWE image checks passed. The supported efforts are low, high and max. An earlier HTTP request at e0ee886e95 rejected none. Keep low when the request omits effort and max in the evaluation clients.

13:53 UTC. Estimate 0.16 h CPU bound, 0.27 h proof of concept if the bound holds, ~1.5 h full-path integration if justified by measurement. Blackhole has no MXFP4 source format (tensor_types.hpp restricts it to Quasar). E2M1 magnitudes are 0, ½, 1, 1½, 2, 3, 4, 6. For a 32-input group, store sign and integer magnitude as BFP4_B with exponent scale +2, plus the signed half-unit as BFP2_B with exponent scale −1. Both halves duplicate scale per face row. This uses 576+320 = 896 B/tile with exact input-group reconstruction vs 1088 B, 17.65% fewer routed bytes. Theoretical B1 saving 5.76 µs per layer, 0.161 ms per step. At B16 and 120.84 active experts, 1.949 ms of DRAM. Additional dot products and source format changes must be overlapped. T4096 prefill reads 1535 tilesets per layer, DRAM lower by 884 µs against the extra 2.33 ms on the 24-worker W1 or W2 path, likely arithmetic-limited. Investigate a standalone microbenchmark before considering any change of defaults.

13:55 UTC. 1797601578 f97598354c unmodified parameter suite 13/22 after 412.18 s. Recomputed all classes, IDs and visible lengths. Server exited 0, suite status 1. 8320/14191 decode steps sampled on host. 1797602098 compares padded route plus skip-inactive vs padded route alone at B5/8/9/12/16 with T4096 capacity. CPU dual_format on expert 0 in W1 and W2 across all 28 routed layers, 176160768/176160768 checkpoint elements exact. Removing the low term incurs relative L2 0.1502 and changes 55.49M elements. Reject a plain integer-only representation. The two-component cost warrants an isolated test.

14:02 UTC. 1797602098 at 0c2d317653, two HTTP sweeps of 128 in and 128 out, 2 repeats, B5/8/9/12/16. ms/step 15.133/16.556/21.095/21.907/22.861 → 14.283/16.525/19.202/20.839/22.973. 0/1270 host in each, zero preemptions. Uninstrumented HTTP logs contain usage deltas only. Budget 0.04 h for separate paired ID check. 1797602440 rejected by argument validation, explicitly set --piece 128 for stage comparison.

14:03 UTC. 1797602444 0c2d317653 dedicated CB24 now passes T512/2048/4096 L5/27. At T4096 split-shared mode 2 saved 24.8 µs L5, cost 17.6 µs L27. Leave off. 1797602501 0c2d317653 distributed embedding readers, all five sizes exact, T4096 3724.96 → 1927.49 µs. Use two links for eligible sizes (~14 ms per 32K). At B16 test the same vocabulary stripe with a 16-row tile to halve unpack calls. Bound 60 µs vs measured 575.8 µs at B16, expectation 10–30 µs, estimate 0.06 h. Dual-format probe CPU buffers match fp32.unpack for all 10 selected experts, both matrices, 15,728,640 weights. 0.10 h development through first submission.

14:05 UTC. 1797602369 L5/27/61 115.918/116.119/116.275 µs baseline vs 115.026/115.163/115.023 µs MoE retain 1. Wait for independent mode 3 comparison. 1797602404 GDP depth 4 modes 0/1/2/3 142.633/140.503/142.610/142.894 µs, depth 8 168.447/164.311/165.708/162.956 µs. Same outputs. Depth 8 state reader startup delayed by ~54 µs. Rotate starts on 48 readers over eight banks and advance metadata, expect 3–5 µs at depth 4, estimate 0.08 h. 1797602424 index replay all_digits 99.02 vs 103.74 µs at 32K, all captures identical. 1797602518 early projection 3 slowed C32768 by 6 µs, leave off. 1797602542 T4096 rolling GDP 4295 µs, measure direct production control. 1797602584 second omitted --piece 128. 1797602587 alternate NoC prefetch slower on dense by 261–1175 µs, no change.

14:05 UTC. Reviewed T4096 panel constraints in 1797602444. L5 planner ~1810 µs, W2 last scatter 10031 µs, shared first receive 6453 µs and last 10436 µs. The two tails are now within 405 µs. At L27 the last sum is ~243 µs ahead of receive. No value in optimizing one past the other's tail. 1535 groups use 17% extra full tiles vs 1280 perfect. Standalone ceiling (1797588221) says math alone saved 5 µs of 4504 and cannot explain the gap. 0.02 h review. Plan to move only the congested readers on bank 3, then 1 and 6, avoiding a global lane change. ~15 µs/group measured barrier plus 1.5 µs credit on bank 3 vs 13.9 µs on next most exposed. With 480 iterations and shared path near limit, target 100–200 µs in combination with split shared. Budget 0.18 h.

14:06 UTC. 1797602621 9a7ea29a67 width 8 B16 HTTP packing 0.5672 s mean TTFT over three 128-in/128-out batches and ~43.23 tokens/s/user. Retain width 16. Enable bank-specific NoC controls in the layer test only. Compare 0, 3→W1 lane 2, 3→W2 lane 1, both, both with 1 and 6 W2 lane 1, and the latter without bank 3 W2.

14:09 UTC. 1797602749 2ef04b9ebb from-start B1 trace reproduced all logits of 1797596661 at ten selected offsets. reference/route_diff.py compared 280 expert sets including the KL outliers. At 214 the first difference from fp32 occurs at block 6 with fp32 10th–11th score margin 0.000073, at 227 it is block 40 with margin 0.003215. Recomputing shortcut normalization and gating in fp32 on the actual incoming residual changes the set vs gold in 64 of 280 cases, including all nine first divergences. Actual normalization then gate produce another 5 and 5 changes (some reversals), 62 differences overall. These deliberately selected positions overrepresent large errors. All 280 device sets match a fresh top-10 on the recorded scores plus bias. Preserve precise shortcut and fp32 internal residuals. Probe estimated 0.08 h, actual 0.045 h including comparison.

1797602830 769ffd6c06 verified all 30 B1 attention variants. At C32768 dual_prefix and projection 0 took 148.67 µs, all_digits and projection 2 took 136.05 µs. 1797602873 confirmed 44800/44800 route IDs against 1797596548. With sampling C4096/32768 7.6896/7.8900 ms (68.968/68.671%), 0.0495/0.0959 ms gains vs ~0.101 ms estimate at C32768. Default for row-major BF16 at 2048–131072. Keep compact KV on existing schedules while other comparisons run. 1797602797 per-head GDP slower, reject. Estimate 0.05 h for default and comparison. 1797602621 width 8 sweep host 0/381.

14:11 UTC. BFP8_B for three shared-reader matrices reduces per-layer reads from 32 × 264 × 2048 to 32 × 264 × 1088. DRAM floor saving 15.84 µs/layer or 0.444 ms/step. At most 0.161 ms for either shared expert projection separately, ~0.121 ms for the routed output expansion. Quantization changes token paths. Measure isolated update and residual error on the full short set before any device work. Estimate 0.08 h CPU, 0.5 h integrated trial if justified.

14:12 UTC. 1797602934 769ffd6c06 all 48 schedule/size/layer cases passed, verified static high water 729408 B. L5/27 T2048 baseline 6007/5997 µs, two W1 pieces plus W2 packing 5875/5874, four plus packing 5819/5836. T4096 baseline 10687/10684, two plus packing 10245/10344, four plus packing 10197/10305. T512 improvement small, keep the existing path. Choose four with packing for staged T2048/4096 and measure combined effect, ~97 ms expected at 32K. Budget 0.08 h analysis and application. CPU shared_sensitivity.py across 28 layers produced RMS relative update/residual errors W1 .00431/.00181, W2 .00616/.00263, expansion .00620/.00249, all .00974/.00405. Evaluate W1 alone and all on end-to-end CPU with all other operations in fp32. The worst single layer 45 shows .00748 residual error from all three. Estimate 0.08 h for CPU tests and analysis. Long-run GPQA preflight now checks the full prompt length against context before opening devices. Native template requires 68367 positions for the longest of 198. Keep 73728.

14:13 UTC. 1797603113 e9f942af8c, all eight long-cache layer checks pass. TP digit lookup vs dual filter 476.28→429.87 µs at C1048575 and 157.69→141.89 at C32768 using projection schedule 2. Predict ≥0.37 ms across eight layers at C1048576 with the projection saving. Time both configurations with BFP8_B head keeping the same sampled trajectories, estimate 0.05 h. Do not compare old sampled IDs with different vocabulary precision.

14:15 UTC. 1797603142 e9f942af8c T4096 with compact KV and 1M capacity passed profile equality and all 26 CB layouts. Cold 128/4096/32768 65.35 ms/615.58 ms/5.479 s. 32K sparse attention 1.669 s vs 1.072 s in the BF16 pool. Traces 56,434,688 bytes, 85,854,208 free per chip with 128 MB reserve. Keep T2048 on compact pending direct comparison. CPU W1-only reduced weights yielded 0.001696 mean/0.002619 p95 KL, 99.17% top-1 at short with everything else fp32. Estimate 0.09 h to emulate joint effects by rounding identical matrices in the adapter's normal BF16 buffers. No bandwidth or speed claims from a rounding-only run.

The offline C1048576 benchmark allocates 56 extra tokens to continue stepping, rounding the table to 1049600. That exceeds the tagged histogram limit. Leave the bound and use the dual filter for this exact benchmark, compare tagged lookup at C1048448 with the served 1M allocation. Already queued beyond-capacity trial is expected to reject.

14:16 UTC. CPU end-to-end shared W1+W2+expansion rounding changed KL by .002377 mean, .006051 p95, top-1 98.13% even with every other operation fp32. W1 alone lower at .001696/.002619. Time 82.72/101.31 s. Keep these changes off by default and check the latter on the served stack.

14:16 UTC. B1 worker reconstruction on 1797593620 (pre-relay) across 3 layers × 4 ranks. Mean gate score final write 35.6 µs, coordinator weight publication 50.5 µs, last shared weight 53.4 µs, last W2 response 91.2 µs, activation done 93.7 µs, expansion done 102.8 µs. A prior distributed gate test 1797583936 was slower than schedule 7. Those workers still used 23-bit iterative division after shipping the partials. Use exact corrected reciprocal also on both distributed schedules and apply the same compile-time loop unrolling variants. Replacing 512 serial fixed-point conversions by 32 in parallel at 8 instructions each has a ~2.84 µs instruction bound, or 79.6 µs/step, before contention and additional publication. Expect ≤1 µs of that per layer. Estimate 0.09 h. Require exact IDs, mixture weights and output.

14:18 UTC. 136 CPU checks and seven SWE checks passed with the capacity preflight. 1797603235 is collecting the C811008 index distribution. Estimate 0.21 h for isolating the exact scoring loop. On Q8/S6, each 512-token epoch has ceil(1048064/192) = 5459 32-key products per shard. Four HiFi4 tiles × 256 clocks at 1.35 GHz puts 8.09 µs/token under the 29.37 µs/token observed score scan (1797596872, including cutoffs and score consumption). After subtracting 11.92 and 3.54, 13.91 µs/token or 1761 cycles/page remain. A saving of 250 cycles/page gives up to 1.97 µs/token at full context, ~8 seconds over the 1M prompt. First eliminate DRAM, multicast and selection to time rank_scores unchanged on a circular four-page input with both consumers. Compare paired, fast tilize and pre-tiled pages.

14:23 UTC. 1797603235 a1a634d6b3 eight real C811008 captures synchronized times 39.84–54.17 µs/token, clean. CPU pilot estimate 0.12 h. First 32 queries per layer, simplified cumulative cutoff with a recent 8192-key sample, average 16-key bands scanned per query dropped 10219 to 6206. This overestimates savings since the sample cannot stay in the shortlist. Compare 128 rows per layer with 96-candidate margin, capped shard contributions and including the duplicate sample work. The direct startup sample of 2048 keys per shard costs at least 0.192 µs/token in DRAM (16 query groups × 6 shards × 2048 × 256 bytes per chip) and 0.095 µs/token FPU. Compare preserving score order with only a conservative threshold from disjoint recent pages. Compact resident short-prefix estimate in tt/dsa/README.md, verified 600810084 local and remote address calculations on host.

14:25 UTC. 1797603646 69b914a33a B8 T1024 extension at 4096/32768/65536 188/270/308 ms vs T2048 317/479/552 ms. Exact repeats, trace 58.36 MB. Evaluate replay and cold controls before enabling for SWE. 1797603611 and 1797603800 exact on the C262144 real capture set. 1797603831 paired comparison running.

C811008 CPU study completed in 0.037 h including the revised simulator. 128 queries × 8 layers. Realistic capped histogram, 96 replacements reserved, duplicate pilot keys counted, other local compaction excluded. Estimated candidates, 16-key groups inspected, and intervals over 2048 candidates per query were 45529/9658/4.66 control, 36116/8039/3.03 last 12288 keys, 37763/9121/3.77 last 6144, 41286/9214/3.43 half recent and half earliest per shard. Using all ends independently saved no groups. Pilot samples 6 disjoint sets of 2048 recent legal keys, uses the existing compensated global lower bound and discards all temporary scores. All causal keys are then evaluated in the original order. One pilot consumes exactly 64 extra 32-key pages per shard, so both circular queues return to the same starting slots. Phase 1 replaces the 2048-key checkpoint. Fewer heavy intervals could save ~2–5 µs/token for skewed layers near 811K. Estimate 0.19 h implementation and checking, 0.038 h to first submission. Require both replayed heads and exact selected IDs against full selection before any further integration.

14:28 UTC. Paired scoring + shortened cutoff 1797603831 L48 524288/1048064 30.94→30.65/42.62→42.03 µs/token nearly ties existing single score (31.20/42.07), leave off. TP streaming saves 80 KiB scratch per worker at 1M and could hide part of the 20–40 µs attention imbalance, with 0.16–0.32 ms/step as an upper bound. Estimate 0.14 h. CPU partition and CB checks covered 255852736 stripes and 57027 queue states.

14:30 UTC. 1797603972 1d0dfc465d. L5/27/61 with 0/1/3 retention, 116.518/115.986/113.996, 115.934/114.477/114.649 and 115.960/114.934/113.241 µs. Across 12 positions × layer combinations, selected experts, weights and outputs matched the original schedule exactly. Switch B1 MoE residual update to mode 3 (early reduction + retention). Mean saving 2.175 µs/layer would give 60.9 µs end-to-end. Estimate 0.04 h full step check, compare routes against 03f0c61f7a.

Correction to the 14:18 bound. HiFi4 has 64 peak cycles/tile, 256 for all four matmuls in an index page. The raw math floor for 5459 pages/worker is 2.022 µs/token. 8.09 µs/token had counted the four tiles twice. This does not change measured scan time or the value of a cycle saved.

14:31 UTC. Pilot review, 0.06 h estimate, 0.025 h elapsed. 2144 high scores from the same true shard can leave zero replacements when local lists are cut to 2048, even with disjoint pilot blocks. That could affect the fallback after re-scoring close winners. Before running the trial, take one block from the penultimate shard and five from the last. Require at least 96 from that first block in addition to 2144 total in both coarse and fine comparisons. This exactly enforces the per-shard cap, verified over 2049 × 10241 feasible count pairs. At C811008 on 96 rows × 8 layers the corrected pilot estimated 37445 candidates, 8401 groups and 3.21 heavy intervals vs 46002/9839/4.69 control. Using one block from each true shard gave 44707/9876/3.75. Keep this trial opt-in pending validation.

14:32 UTC. Paired HTTP 1797604014 1d0dfc465d, 5/8/9/12/16 users, 128 in and 128 out, two repeats, matched all 12800 output IDs and seeds. Step 15.051/16.776/20.931/22.070/23.040→14.652/16.675/19.375/20.878/23.084 ms with IDs recorded, host 0/1270 each, clean exit. Previous uninstrumented 1797602098 also won at all three partial buckets by 0.850/1.893/1.068 ms. Full B16 in the two studies cost 0.044/0.112 ms or <0.5%. Enable skipping only when the masked reuse pipeline is active, preserving supported shapes and leaving full rows on the original products. Near the end of concurrent evaluations a material fraction of time is spent with partially filled traces.

14:33 UTC. 1797604258 71208a7406. All four chips, isolated concurrent B1 W1 and W2 reads over ten experts. Input-group BFP8_B 53.097 µs vs BFP4_B+BFP2_B 47.073 µs high first and 48.001 µs alternating. Nominal floors 32.64/26.88 µs. Relative error 0.001668/0.001663 vs original weights with fp32 products, PCC 0.9999989/0.9999988. 1587 BF16 outputs differ after roundoff and accumulation order. The production BFP8_B layout also transposes before quantization. Compare directly on complete B1 layers, estimate 0.32 h. Keep experimental pending batch, prompt and served accuracy checks. At 28 layers × 512 experts × 2 matrices × 768 tiles × 192 B, this could also save 3.94 GiB per chip.

14:33 UTC. 1797604347 4c69bf3067 B1 early reduction complete. C4096/C32768 feedback 7.6478/7.8398 ms, DRAM 69.346/69.110%, saved 41.8/50.2 µs vs 60.9 µs predicted. Forward 7.6175/7.8057 ms (69.621/69.412%). All 44800 expert IDs matched 03f0c61f7a. Retain for HTTP testing.

14:35 UTC. CPU split layout 48.90 s for L5/27/61, 3 of every 64 experts compared across matrices and all ranks, exact. Layer checks to include additional stored weight readback from first and last chunks. GDP 1797603944 T2048 directed reads 2151.20 vs 2279.35 µs, W1 interval 116.4→106.82. Test T4096 alone and combined with rolling scan (~0.08 h, at most 2 × 128 µs × 256 = 66 ms extrapolated at 32K). 1797604274 rolling alone 4313.90 vs 4381.61 µs. Experimental early compact expansion in spare TEMP L1 (0.18 h) amortizes 128×8 per-query tile conversions for the first ~10K keys, upper estimate 25–60 ms at 32K. CPU mapping and lookup checks cover 39847936 and 57808128 cases.

14:36 UTC. 1797604442 7faf51c75c. New T4096 shared W1 staging, packed W2 and two-link embedding, standard pool. Cold T128/4096/32768 0.060110/0.556197/4.822136 s, FPU 4.04/14.21/13.31%. Saved 102.76 ms at 32K with 89.06 ms from MoE and 14.73 ms from embedding (estimated ~97 + 14 ms). 1797604400 B1 worker timeline average latest scores/decision 36.1/49.8 µs from entry, W1/W2 transfer ends 83.9/90.6 µs, last activation 92.6 µs, expansion done 101.6 µs.

14:36 UTC. Split operand cache at B16, estimate 0.18 h. At 120.84 unique experts the theoretical reduction in required read time is 1.95 ms. Two transposed multiplies and reconfigurations per expert, 17.65% fewer bytes per cache miss. Reuse the high stream for initial projection weights and low stream for initial activations so cache lifetimes match. Measured projection schedule 1 ahead of schedule 0 twice, 1797604308 schedule 1/5/9/13 139.416/140.758/140.917/139.310 µs at depth 4, 164–168 µs at depth 8. Prefer 1 at B16 with BF16 state and rebalancing.

14:38 UTC. 1797604561 46cfabe7b1 B1 C1048576 forward 10.9872, feedback 11.0247 ms with BFP8_B vocabulary and filter, DRAM shares 57.524/57.328%, down 1.16 ms sampled from 78a7ef7c41. Pinned histogram trial bound on P811008 (estimate 0.15 h). A busy worker holds up to 889 selected tokens, median busiest worker needs 1811–3862 comparisons and 716–1274 shifts depending on layer. Bitmaps could save 11–23 µs/layer of chronological ordering. 1797604413 passed full ties at 1M with 166.06 µs in distribution. Cross-check against exact ordering on saved projections.

14:40 UTC. Stage and expert-union verification updated through 1797604561 and 1797604442. At 1M attention takes 4.224 ms of 11.025 ms, 2.850 ms over its 1.374 ms DRAM floor. Accounting estimate 0.05 h. The model now reports the actual expert layout from all 28 layers in offline benchmarks. Recompute each logged floor with the measured expert union and stored tile width. Historical 1088-byte checks remain in force and split runs must match their 896-byte charge. No mixed-layer format. 1797604326 BF16 direct tilizer exact, median scan 627.55→628.04 µs and attention 443.97→439.77, within noise. Hold.

14:41 UTC. Estimate 0.08 h for fused index score blend and screening. Q8 loads two faces of 4 SFPU registers each, writes the mixed values, reconfigures the SFPU and reloads all eight values for maxima. Preserve products and accumulation order but consume both mixed registers directly, eliminating eight loads and a function setup, skip the four face bumps. At 5459 pages per 512-token epoch every 50 cycles/page saved is worth up to 0.395 µs/token near 1M, ~1.66 s over the whole prompt if critical. Test on resident pages first, including bitwise output.

14:42 UTC. Prompt split estimate 0.20–0.30 h. At 1500 groups/rank the W1/W2 overlap DRAM floor falls 4.896→4.032 ms and HiFi4 rises 2.276→4.551 ms. The expected ~10–12 ms per layer compares to ~10.3 ms at 4096 rows. Host C++ simulation and bank readback preparation in tt/moe/prompt/dual.md. Keep experimental awaiting numerical and timing comparison.

14:43 UTC. 1797604825 9e062d7efc BFP8_B shared W1 emulation passed accuracy. Short/after 128/32K/agent mean KL 0.002420/0.001888/0.002858/0.001911, p95 0.006005/0.003874/0.005777/0.008659, top1 98.96/98.87/99.17/98.63%. At 32K mean KL has only 0.000142 margin. No speed claim until actual lower-width storage and combined precision qualification.

Ranking estimate 0.12 h. In 1797604400 the B1 coordinator waited for final gate scores at 36.2 µs, then took 13.6 µs to select and weight experts. A second data mover there has no assigned work. Have it independently rank the upper half of IDs in shared L1. At best half the selection time, less unchanged final weighting and merge. Target 3–4 µs per layer (~0.1 ms per step) with unchanged tie order. Compare both direct and prepared scores.

14:44 UTC. 1797604976 60d2b3ebb8 parallel gate preparation, same exact layer outputs and weights. L5/27/61 129040391 117.047/113.803/115.211 µs and 103882759 113.977/112.687/112.715 µs. Compare each of the two best inner loops with and without separate score preparation on both halves. Uses two separate single-entry L1 queues and idle RISC on (1,1). The donor passes top ten from IDs 256–511 in descending score, ascending ID. Equal scores from the first 256 IDs always take precedence.

14:47 UTC. 1797605006 dc66a267eb resident scores vs torch relative error 0.00030436 and complete bitwise equality across variants and ranks. Measured cycles per 32 keys at 1350 MHz: plain 1198.65, pair 1044.14, fast tilizer 1275.09, pair with fast tilizer 1017.70, tiled 671.67. Fused blend + screen plain/pair/tiled 1137.84/1020.06/637.00. Fused saves 60.81 clocks against the 50-clock estimate. 1797605044 all eight P811008 trajectories exact, mean 45.38 µs/token including readback. The critical scan averaged 37.14 µs, with 18.57 in NCRISC consumption (including selection), 8.85 waiting on scores, 3.66 issuing and 4.53 on global cutoffs. BRISC/NCRISC selection 10.37/8.28. Median first barrier waiting 13.01 µs, last worker 0.16–0.20. Target selection and scoring ahead of barrier changes.

Compaction estimate 0.16 h. In 4096-entry lists a dependent load, increment and store for each candidate serialize same-bin updates. Split the first histogram into two independent 16-bit arrays using the same 8192 B, combine only while searching the crossing bucket. Keep subsequent radix passes identical including tie order. At 4096 elements × 4 saved cycles and 24 compactions per slow worker this recovers at most 0.57 µs/token plus 0.14 µs for an extra cycle on each element of first-pass copying. Test both a paired and a widened loop. Require equality to the original selector on boundary and tie sequences and all eight captures.

14:48 UTC. Both histogram variants passed all 33562624 keys each (4097 lengths, four distributions, all 2048 bins compared) with the same 8192 B allocation. 1797605156 4e6213ca2a L48 fast cutoff, 30.894→29.801 and 41.983→40.879 µs/token at P524288/1048064, exact regional controls. Verify across natural captures. Split packing of the 25 remaining layers took 475.1 s including file publication and checks. Total 28 × 2 matrices × 8 groups × 3 expert IDs × 3145728 values = 4227858432 values verified.

14:50 UTC. 1797605314 085c39407b compact paired conversion + fast tilization passed all eight 262144 replays, mean 18.230 µs/token vs control 19.876 in 1797605121. 1797605263 4e6213ca2a resident compact and third direct passed T1024 in 2.145/4.176/4.791/5.862/6.727/7.523/8.391/29.790 µs/token at 0/2027/8192/20481/31744/32123/32768/811008. Estimate 0.06 h integrated check. Combine these with dual fabric senders (3456 detach) and panel prefetch at T2048, potential 2 µs/token/layer or ~16.8 s for cold 1M. Check all residuals and updates against T128 controls.

14:50 UTC. C811008 compaction model, estimate 0.12 h. The previous simulator excluded repeated local compactions and overestimated new candidates. Include the full size-4064 rule, hardware high digit and subsequent retained thresholds, maximum of each 4-row sum. Test 5-bit vs 8-bit fractional bins, disjoint pilots, tail samples, and an oracle with the same 96 replacements. Compare the part of the 10.37 µs selection cost and 8.2 µs score consumer cost that each optimization can address. Corrected the typed mean for 1797605314 from 17.980 to 18.230 using all eight unrounded rows.

14:52 UTC. 256 real P811008 queries (32 per layer), fp32 scoring with partial end pages dropped. All 2304 simulated candidate sets match exact top-2048 scores. Mean maxima across four-query shards per eight-query cluster for candidates / 16-key groups / compactions / costly exact compactions were 59060/13415/15.1/4.7 control, 58531/13351/14.8/4.3 with eight fraction bits, 39723/11585/12.2/3.8 with preliminary 2048 per worker, 33859/10342/11.3/3.4 with 4096, 31194/9624/10.2/2.6 with 6144, 29513/9165/9.4/2.2 with 8192. The final 2144th score minus 8193 ordered units gave 6656/2738/0/0. Simulation took 0.015 h with setup. Skip larger histograms. Use all 8192 free words per row for a temporary larger pilot. The 6144 extra samples per worker take at least 192×1199 clocks = 0.33 µs/token for score generation and 96×6144×256 B for 0.576 µs/token at peak. If selection scales with observed workloads this still leaves 1–3 µs/token of potential. Estimate 0.07 h.

Pilot range check covers 3407876 size × prefix combinations from 196608 through 1048576. All 8192-entry blocks fit entirely in score scratch, and halfword histogram totals stay below 65536 even for an exact tie. Limit to 6144 samples per worker below 262144 so all five recent-key samples fit. Tiled prefill (estimate 0.25 h) targets 3.43 µs/token of the 8.85 µs critical score wait at C811008. New tiled scan path after CPU checks on 4096 shuffled refinement batches and 100000 screened pages, compare against untiled full selector.

14:53 UTC. 1797605333 085c39407b passed 40/40 warm vs cold comparisons, five waves of eight replayed SWE turns with leading-token differences, exact 820 new IDs per group. Matched 1797599075 hashes. Warm 24.675 s vs previous 26.275 s, 98844 computed and 144640 restored, 83 snapshots and none skipped, 79 resident steps, 0/132 sampled on host. Cold plus warm 342328 prompt tokens computed, 912 decode steps, all device. Choose the 1024-row continuation trace for the SWE profile, estimated 89 seconds across 100 from the extension timing study.

Two-pass estimate 0.09 h study, 0.8 h integration if justified. A maximum per 32-key page from every shard is a strict lower bound on the best 2144 available scores after capping local contributions to 2048. Upper-rounding each to BF16 for page replay while lower-rounding the quantile is conservative. A shared tiled first scan can consume 4224×637/1350/512 = 3.89 µs/token of compute at C811008 plus multicast and counting. A subsequent filtered pass costs 12.98 µs/token at full DRAM occupancy times the fraction of pages touched, plus candidate work. Compare this to the 37.14 µs average critical scan, model the highest-loaded of the six workers. Keep the same tie policy and 8193 ordered-key safety margin.

14:57 UTC. 1797605578 b69af8dba7 exact pilot reduced the eight-capture P262144 mean from 19.876 to 17.205 µs/token. Worst fell from 28.61 to 18.83. The two-pass study took 0.06 h. Across 256 queries all 1280 simulated winner sets matched, with group maxima at 32/16/8 keys yielding 17.78/14.66/12.50% mean replay traffic but 49.39/42.75/37.79% on the busiest worker. Average busiest candidate lists were 19891/15902/12885 vs 29513 for the single-pass 8192 pilot. Given the extra scan and reuse of the same score units, defer pending real pilot results. Tiled-cache TP digit indexing (0.11 h) passed 9668605 CPU cases. Model the same cycle saving as prefill subject to single-row throughput and test at exact tag boundaries. Native16 and SWE/GPQA profile decisions are in the serving and terminal notes.

14:57 UTC. 1797605713 66ce7401f7 full GPQA KV capacity B16 matched every one of 503316480 logits from 1797599699 T4096 across four windows. 1797605804 66ce7401f7 B1 split expert passes verified storage and fp32 layer checks at L5/27/61. First configuration 114.097/114.238/113.937 µs each, roughly neutral standalone. Continue for capacity and B16. Combine score blending and screening (0.07 h), est. 4224 × 61 clocks / 1350 / 512 = 0.37 µs at P811008. Also compare early stream (0.12 h), up to 2.16 µs reduction in DRAM floor, CPU passed 48980 position progressions, exhaustive 1M start alignment and 18041344 deferred score words. Require exact residuals and winners at real offsets.

14:58 UTC. Split weights end-to-end probe estimate 0.12 h plus device queue. B1 near neutral at 114 µs standalone. Full-trajectory upper bounds from 896 B reads are 0.161 ms/step at B1 and 1.95 ms at the previous B16 union. The phase split changes accumulation order, so measure the observed expert union and full fp32 KL. Preserve all the split-layout requirements at dispatch. Only 32-row partitioned experts, four phases and 4-panel projection are implemented for prompt. The 128-row served minimum satisfies the partition requirement.

15:00 UTC. 1797605836 8873dd49dd HTTP at 128/4096/32768 in, 128 out. TTFT 0.066864/0.559056/4.777459 s, decode 133.2655/130.1225/126.3474 tokens/s/user, no preemptions and 0/762 host steps. Improvement vs 1797599793 +1.73/+2.10/+2.12 tokens/s/user with TTFT change −1.46/+3.33/+11.93 ms. Keep the B1 schedule through the precision experiments. Still 177 ms over the 32K TTFT request.

Shared W1 test estimate 0.10 h. A shadow tensor solely for layer testing saves 32 × 96 × 960 / 512000 = 5.76 µs/layer of reads. The 113–114 µs step has <20 µs of remaining overlap-free time by the stage report, so test whether the saved bytes reduce critical-path duration before changing prefill or batched readers. If hardware unpack differs from the CPU rounding model, require new served accuracy checks.

15:01 UTC. 1797606010 b3e079942f split experts B16 audited exact active rows, finite inactive rows, passes all fp32 layer checks. Full L5/27/61 620.100/612.962/603.329 µs vs 584/547/559 at level 4 with BFP8_B in 1797595960. Hold off on integrated B16 until this gap is resolved. Estimate 0.12 h. Only the weight (SrcA) format changes between BFP4_B and BFP2_B. Tile shape, transpose, unpack output, pipeline and math state remain the same. Saving two full operand and two matmul initializations per pair at an assumed 150–300 cycles each of 160 pairs saves at most 71 µs/layer. Compare full reinit vs source-only changes on the same rows in one process, bitwise. Include event profiling for the slower role.

15:04 UTC. 1797606065 06bcc926b5 rejected the tagged histogram on the C1048576 offline benchmark at table capacity 1049600 as expected, before execution. Kept the limit. 1797606164 e19954dd65 captured layer 30 P811008, exact ordered IDs and attention heads for all four paths. Filter 442.167, digits 398.567, bitmap 345.176, streamed bitmap 344.715 µs. Verify bitmap through the full layer boundaries and the same near-limit route set (0.08 h). 1797605967/6035 directed GDP saves ~0.085 s on 32K assuming the 4048 µs T4096 against 4382 standalone holds. Measure before activating. 1797606010 decode fast-dual follow-up also motivates the prompt fast-dual test at an estimated saving of 171 µs/layer (0.05 h).

T4096 shortcut estimate 0.14 h. Both 16-core groups handle 128 rows × two normalizations before moving to W1 staging. At 1405 µs for this phase on 1797605650, a three-tile shortcut costs about 2470 cycles per tile. One SFPU pass can read three tiles and gamma, apply three scale factors, two additions and both products, and write the two live outputs. Avoiding five unary/binary passes at 75 cycles each saves up to 213 µs/layer before overlap. Keep only on bitwise equality to existing exact normalization on all snapshots. For the split expert prompt trial the relevant test command includes --dual --fast-dual 0 1.

15:06 UTC. 1797606226 e19954dd65 at C1048448 (the largest multiple of 128 below 1M with space for the 40-step replay) returned identical 22400 routed IDs to 1797604692, forward 10.6456 ms vs 10.9933 and sampled 10.6676 vs 11.0113. DRAM 59.368%/59.246%. Activate tp_digits and schedule 2 for B1 large tables up to and including 1048576. Leave the offline over-allocated guard row test on tp_filter_dual until the bitmap path is checked. CPU regression 137 + 7 tests passed. B16 GDP handoff estimate 0.19 h. 1797604308 second readout to W2 end 10.8 µs, 384 atomic notifications plus 768 unicast writes. Pull the 24 tiny tiles each from 12 collectors, try delaying convolution state writeback past W2. Saving bound 4–7 µs/layer after prior 3 µs paired-convolution experiment. 4915200 host half-face mappings verified.

15:07 UTC. The 1049600-padded mode uses 4128 positions per worker at most, 262400 per rank and existing 32 KiB KV_RM scratch. Keep tp_bitmap and tp_digits guarded separately. The extra positions exist only for the offline decoder. Host replay covered all guard edges and 13768832 scores, row-major and tiled vs stable sort and the original selector. Test tie policy, complete layer, and full C1048576 benchmark with identical route IDs. Estimate 0.21 h with about 8 × 53 µs further upside over the digit selector based on L30. Job 1797606332 e19954dd65 passed interleaved T384 selection at 2.2301/3.3787/4.4616 µs/token across three prefixes.

15:07 UTC. 1797606350 0d8ef64556 fused split-weight prompt passed the fp32 checks. L5 and L27 T128/512/1024/2048/4096 2630/3750/4553/7169/12320 and 1526/3095/4296/7172/12597 µs. At 4K about 15% slower than the earlier BFP8_B controls. 1797606403 third direct without resident compact 2.194/4.992/5.810/7.898/8.070/8.338 µs at 0/2027/8192/31744/32123/32768, slower at 31744 by 1.17 µs/token than resident compact.

Pilot histogram extension. Estimate 0.08 h simulation. On every one of 64 eight-query groups at C811008 the last shard had the largest selection load, ~4× shard 4. A streaming histogram can exceed 8192 samples per worker if individual counters stay below 65536. At 1M a fifth of the final shard needs at most 34944 keys. A 24576-key pilot at C811008 incurs 1.536 µs/token extra DRAM time and 1.25 µs compute before overlap. Savings must exceed this plus counting time. Compare maximum candidates per four-query worker against both the current pilot and oracle with guarded exact top-k.

15:08 UTC. 1797606422 d39af808a7 rejected the last requested schedule 2251366407 at the existing assertion. I combined split ranking with gate reduction 2 despite the requirement for 0 or 1. The L5 tests up to that point were exact. Relabel the last candidate as a new variant with gate reduction 0 (2251358215) and keep the complete three-layer check. L5 before failure 114.456 µs control vs best 113.017 for 2276528135, ~40 µs/step expected. Estimate 0.045 h. B16 GDP gather estimate 0.11 h, with measured recursive exchange time 8 µs vs 2.20 µs port floor. Try cluster sizes 2/4/8 followed by one fanout to target a 1–3 µs/layer improvement. Host checked 1024 schedules and 294912 credit arrivals.

15:09 UTC. CPU pilot_width (0.024 h including execution), 256 queries across eight captured layers, 1792 exact top-score sets. At 8192/12288/16384/20480/24576/27008 samples, average peak candidates 29513/26666/22086/20841/18433/18014. Local compactions 9.38/7.84/5.50/4.88/3.84/3.66. Spreading 8192 samples across all six shards instead of concentrating on the last raised candidates to 37250. Device 1797606436 e2857f7bcf paired compaction histogram variant 1 improved the eight-capture mean 45.38→41.876 µs (all exact), exceeding the rough 0.71 µs saving. Test integrating a similar dual histogram directly into sample intake. Max width 24576, second bank plus first combined cannot overflow a halfword. Expect ~1–3 µs from reduced compaction and avoiding redundant pilot storage at 8192 or 16384 entries. Estimate 0.14 h.

15:10 UTC. Extended direct-histogram host checks confirmed 4259845 disjoint ranges and 768 two-part histograms, including ties concentrated entirely within one bin. 1797606493 e2857f7bcf integrated compact changes passed all eight T2048 windows, per-token µs 2.249/3.966/4.593/5.638/7.239/7.641/8.069/29.448 at prefixes 0/2027/8192/20481/31744/32123/32768/811008. Keep for the next full comparison.

15:11 UTC. 1797606568 cece02ed18 larger pilot and fast cutoff P811008 averaged 37.267 µs/token with readback, all eight captures exact. Average device counters separately and compare scan, merge and external time for the same 4096 query tokens. Estimate 0.045 h analysis.

15:12 UTC. report_scan.py averages across C811008 1797605044/6436/6568/6620. Mean device through index 38.808/36.513/31.113/34.941 µs/token, compared to host 45.385/41.876/37.267/40.391 including attention and readback. The larger pilot vs control reduces scan 37.142→29.477, consume 18.566→13.583 and score wait 8.849→5.775. 1797606674 all_stream vs all_digits exact but 137.139 vs 135.711 µs at 32768, 240.544 vs 240.139 at 131071. Keep off. Combined selector estimate 0.085 h with up to 2.3 more µs from histogram pairs, 1.65 from compact and 0.37 from blending. Exercise full and partial windows across pilot transitions, 811008 and the maximum suffix.

Two-phase split expert prompt test estimate 0.18 h. Stock HiFi2 changes 1792/4096 mantissa products since the activation still needs a low phase. Both HiFi3 and phases 0,2 via the Blackhole fidelity increment give exact products on that test. At 1542 groups peak compute falls 5.26→3.95/2.63 ms against DRAM ≥4.15 ms. Host schedule simulation 513 groups × both roles and both reconfiguration modes passed. Compare all snapshots to four-phase.

15:12 UTC. 1797606686 d61cfd3c85 tiled TP digit and filter B1 passed through 1048575. At the last position 429.881/433.215 µs untiled/tiled digits and 476.945/475.538 for filter. Keep tiled off unless faster prefill justifies it. 1797606714 d61cfd3c85 passed split weights B2/4 with L5/27/61 B2 202.930/210.136/207.547 and B4 292.094/288.237/288.913 µs. The 32K prompt's 1.076 s DSA includes a 370–380 µs output per 384 against ~82 µs NoC and ~73 µs compute floors. Compare publish groups of four and 64 exit workers with the same eight-row pulls and 32-row heartbeat. Up to 0.20 s at 32K if all output gaps closed, aim 40–60 ms first. 165888 host transfer cases exact. Estimate 0.19 h.

15:14 UTC. 1797606736 804313ed5b early streaming P262144 exact 18.525 vs 17.205 µs baseline, off pending long timing. T384 interleaved intake test with two-slot prefetch or local index 4 estimate 0.06 h, 108 µs of key wait exposed vs 10 in the baseline. Local staging shrinks the P32384 DRAM floor from 393 to 16 µs plus the private NoC floor ~48 µs.

Index precision screening estimate 0.08 h. At C1048576, 256→136 B per key would reduce the TP4 index DRAM floor 131.07→69.63 µs per layer, 0.492 ms per decode step. A direct conversion must preserve >=2044 of 2048 winners on every test. Also bound lossless screening with the L2 perturbation of each key multiplied by the sum of head norms weighted by absolute mix. Even if a safe bound permits screening, exact rescoring needs BF16 keys and numerical headroom for device arithmetic. Compare real captures before writing any kernel.

15:15 UTC. key_sensitivity.py at 811008 (256 queries across 8 layers, excluding the current window) BF16 vs BFP8_B scores. Overlap mean 2025.68, range 2001–2039, 0/256 meet 2044. Exclude BFP8_B-only keys. Using the norm bound in fp32, 0.656% of keys per query (1.963% union of eight) require a second look to preserve the global result. Before considering it, measure rank-local cutoffs and the maximum worker load, including a variant storing one upper radius per page. A duplicate rank-local index would cost 272 MiB/chip at 1M with BF16 retained. Ceiling 61.44 µs/layer before rescoring. At 96 GB/s NoC the 256 B candidate reads cost ≥2.67 ns/key. Estimate 0.04 h study.

1797606761 804313ed5b split expert step at B1. C4096/32768 7.6262/7.8234 ms forward, 7.6480/7.8476 ms sampled, 67.235/66.987% vs 7.6478/7.8398 BFP8_B. The isolated 6.024 µs/layer gain did not carry into the model. Keep BFP8_B while testing faster product phases.

15:17 UTC. Local conservative lower bounds on 256 captured index queries showed the worst rank must rescore 10.37% of keys on average, sometimes 100%. Busiest core 921 keys across 80 of 99 pages on average, 3168 across 99 in the worst case. A page error envelope raised those averages to 1040 and 83. The 80 pages alone cost ~110 µs at ~1.4 µs/page from the traced scan. Individual-key reads would also require extra scoring rounds and communication to avoid the per-rank worst case. Defer. 1797606895 9410c614e3 expanded compact test at 31744/811008 6.751/29.959 µs/token, vs 6.727/29.790 control, off.

1797606969 9410c614e3 BFP8_B W1 + gate reduction 2 (103882759) passed all positions, L5/27/61 107.227/106.126/106.780 vs 113.391/112.621/112.917 µs with 129040391. Test native B1 W1 against CPU rounding used for other paths. Ensure bitwise storage checks at three layers and fp32 validation across the same four windows. Floor −0.161 ms, expected ~0.18 ms. Estimate 0.12 h. Shadow adds 93.6 MB/chip during the study and can be eliminated with native support in all readers if the change qualifies.

15:20 UTC. 1797607020 9410c614e3 directed GDP. T128/4096/32768 0.059976/0.569603/4.907811 s. At T32768 GDP −74.48 ms as predicted, offset by MoE +164.20 ms. Compare same-tree control before selecting. 1797606996 T2048 2300.614/2134.916/2153.204 µs standard/directed/directed with two credits, exact all. 1797607135 85af7e5660 B16 split operand source-only switch exact, 621.871→612.583/614.843→609.785/604.597→599.310 µs L5/27/61. L5 latent reads end at 532.66 µs, W1 at 415.31. About 40 µs/layer further improvement needed to beat current precision. 1797607181 B16 GDP 141.186/139.351/134.188/135.658 µs L0 at schedules 1/17/33/49, project ~0.22 ms sampled from 33.

1797607161 85af7e5660 failed the L5 T4096 bitwise scores check. Scores relative error 0.000160325→0.000160328 with the same routing mismatch indices. Input normalization finished 1408.42→1052.61 µs but routing ended 1783.00→1996.31 µs and layer rose 10194.069→10369.724 µs. Keep fused arithmetic off. Likely contraction of products before addition. Use SFPU sign copy to make every rounded product independently observable, then apply to either the first mix (router and latent) or second (shared) in isolation. Aim to recover half the input gain without moving shared reads over the router tail. Estimate 0.07 h.

15:21 UTC. B16 full trace paired convolution + delayed state writes estimate 0.055 h. Test every real layer's trajectory against 1797598699 after L0 exact profiling. Split expert X/Y isolation estimate 0.07 h. In 1797607135 B16 L5 routing published 81.30 µs, W1 exited 421.83, W2 540.45. The final 70 µs of the W2 tail alone is sufficient to erase most of the 17.65% weight benefit. Use standalone masks, one K or hot weights, checking IDs in every run. No masked outputs used for accuracy or speed tables. Tied positions 1048576/1049599 1797607197 passed 2048/2048 for the padded bitmap.

15:24 UTC. Pair adjacent DSA output and next input projection inside one program. Estimate 0.40 agent-hours. At T4096 there are nine eligible pairs, reducing 33 dispatches to 24. Each pair has a ~335 µs read floor and 164 and 73 µs compute floors. Against ~760 µs serial expect 550–630 µs per pair after sharing lanes, 75–120 ms saved at 32K. Check normalized inputs, scores, KV and outputs against independent launches.

15:25 UTC. 1797607296 b430f21dd7 passed six schedules on three layers with identical outputs and selected weights. Baseline 129040391 averaged 114.124 µs, best non-bisected 103882759 112.971 and bisected 2276528135 112.951. Check ~33 µs/step gain on both contexts, 0.03 h. 1797607420 1ab1a1cf1f split B8 exact, L5/27/61 padded lane checks passed. 1797607443 1ab1a1cf1f combined long selection and refinement across eight captured layers at 811008, exact heads and selected IDs in 35.318 vs 45.385 µs/token. 28.053 vs 37.142 scan, 4.916 vs 8.849 score wait. 1797607314 pilot histogram 4 36.483, 1797607366 tiled 48.271, 1797607242 paired counts 2 42.029 µs/token, each exact. For split decode estimate 0.11 h, remove the zero low weight phases as in the prompt probe. At batch 16 the high and low streams together cost 2×160×32 tiles per latent core, so even 16 cycles/tile saved could cover the observed 40–60 µs deficit. Require bitwise residuals, IDs and weights.

15:27 UTC. 1797607496 6330735a26 passed 16 exact comparisons, L5/27. T4096 four/three/custom two phases 12311/11110/9972 and 12467/11243/10061 µs, gain ~0.53 s across a 32K prompt vs split four and potential ~53 ms vs BFP8_B. Two passes T128 2049/1245, T512 2954/2433, T2048 5712/5716 µs. Combining with source-only reconfiguration (≤171 µs saving per layer) estimate 0.06 h additional integration. Full-model validation estimate 0.15 h. Prior three-pass probe on nonsplit input layout found no T2048 gain. Bound two-pass mode on that layout by ~290 µs per layer at T2048 (one-K test 1797577066).

15:27 UTC. [Batched recurrence notes](tt/gdp/notes.md). Pair solves on one worker as a block-diagonal system without combining either user's recurrent state. The sequential triangular work takes about 17 µs after W1, target 4–7 µs saving, estimate 0.13 h. 2,113,536 simulated state and output values identical. Check L0 and L70 on device. Long 1797607587 6330735a26 early stream exact 36.286 µs/token at P811008 vs 37.267 four-sample direct, 35.318 combined direct. Leave early stream off since it lost 1.32 µs at 262144.

15:28 UTC. W1 queue depths 4, 5, 6 and 7 with deferred writes, 0.04 h estimate to seek 2–4 µs of 19 µs late-metadata gap. T512 GDP 1797607682 4345b21127 exact, control 894.993 µs, directed and directed plus two credits 834.336/833.303 µs. Also test the short prompt and 1024 rows.

15:29 UTC. 1797607697 4345b21127 native W1 storage matched its shadow. Layer times 113.259→106.743, 112.901→106.511, 112.277→107.120 µs. 1797607639/7656/7668 DSA T384 all exact. Four-row publish 799/1206/1595/2079 µs, tagged interleaving 764/1164/1594/2023 and interleaved local index 4 764/1192/1520/1885 at P0/2048/16384/32384. Wait for T4096. GDP T128 shares no grouped input columns, so the directed bits are inactive. T1024 control vs directed estimate 0.02 h.

BFP8_B exact layout two-phase arithmetic, estimate 0.07 h. CPU packed test 50,331,648 weights, analytic result and product test in [split expert report](tt/moe/prompt/dual.md). FPU floor 2.63→1.32 ms vs 5.03 ms for BFP8_B reads. Expect 0–300 µs saving per layer in T4096.

15:30 UTC. Move GDP recurrence state reads to the opposite NoC at B16. Estimate 0.05 h. At queue depth eight the last state page was 50.3 µs later than at depth four in 1797604308. The 3 MiB recurrence state has a 6.14 µs DRAM floor. Seek up to this saving via deeper W1 queues on NoC0. 1797602518 0c2d317653 B1 DSA early release exact but 136.084→142.103 µs at C32768, 240.173→233.272 at C131071. Keep schedule 2 at C32768.

15:31 UTC. 1797607711 4345b21127 control 4.81208 s T32768, MoE 2.59706 s, GDP 1.10010. Repeat directed mode on current tree to test reproducibility. 1797607816 9316a6443c split B1 with worker instrumentation passed bitwise checks, mean 170.54→169.93 µs with source-only reconfiguration. This profile includes per-worker clock writes. 1797602518 B1 DSA schedule 2 C32768 input projection raw maximum 45.532 µs vs median 29.362 and normalized maximum 33.041. Input DRAM floor 27.65 µs. Early release incurs 11.5 µs more at the slowest normalized worker. Instead vary W1 queue from 4×32 tiles to 6 or 8 with 2–8 outstanding requests. Bound 12.49 µs per attention layer, expect 3–6 µs, estimate 0.06 h. Check exact KV and residuals for every setting.

15:32 UTC. Pilot histograms from sampled suffix blocks remain valid evidence until the sweep reaches the same keys. Retain 900 bytes per mover in free MASK space until Q arrives. At 811008 over 256 queries, projected peak surviving scores 29513→17471, compactions 9.4→2.2 and full selectors 2.2→0.6. Potential saving 4–6 µs/token (vs 35.318), estimate 0.20 h. CPU checks include 58,777,208 disjointness cases, 24,000 quantile comparisons and 21,318,439 concurrently processed keys. Test where just one sample remains valid too. 1797605836 B1 32K HTTP TTFT 4777.46 ms with engine prefill 4764.22, model span 4759.91, non-model 17.55. No 20–100 ms B1 scheduling opportunity.

15:33 UTC. B16 GDP partial gather, estimate 0.10 h. Original five pairwise rounds ~8 µs vs 2.20 µs floor per source. Interleaved K panels reduce sends from ten to seven and let both eight-row groups begin W1 in canonical K order. Seek 2–4 µs. Passed 1024 randomized CPU schedules. 1797607845 9316a6443c passed all ten split prompt snapshots. At T4096 source-only switching improved 12328→12317 µs on L5 and regressed 12480→12575 on L27. No change to defaults. 1797607920 3a8259d20f padded bitmap exact across eleven active lengths. L5 C32768 160.976→144.608 µs, C1048576 470.469→426.395 and C1049599 478.768→431.037. Target 0.35 ms across eight layers vs the long-table control. Relative to the 1M in-bounds digit selector performance on synthetic keys looks similar. Natural heavy stripes are the primary reason to use the bitmap.

15:34 UTC. 1797607945 3a8259d20f paired mix at T4096 now passes full bitwise check. L5/27 10195/10293 µs control, 10330/10431 both passes, 10162/10263 shortcut only, 10212/10320 shared only. At best ~7.0 ms saved at 32K. Recheck shortcut only after expert and GDP changes.

B1 tagged histogram phases in 1797602518 L5 C32768 median 7.24 µs, max 13.39 µs including straggler waits. The minimum for three exchanges of 64 counters at one load per cycle is 0.142 µs per round. Pair the checks to remove half the loop branches, and rotate sends by worker ID to stagger arrivals. All 64 counters still carry independent validity bits. Estimate 0.08 h, target 1–2 µs/layer with unchanged order and exact output.

15:35 UTC. 1797607993 3489edc2b8 at B16, paired state and gather 5/13/21/29 L0 134.747/137.078/135.630/136.505, L70 134.905/137.292/135.568/135.566 µs. Retain 5. 1797608019 on this commit matched 716800/716800 route IDs to 1797598699. Activate schedule 33 on the tiled 8-row overlap layout, no effect on smaller batches. Stage GDP C32768 feedback dropped from 4.2725 to 4.0453 ms. Step time fell from 23.6360 to 23.3569 ms at 4096 and 24.7323 to 24.4512 at 32768. Estimate 0.04 h. At 56c92035c6 CPU tests 137/137 across serving and TT helper code, 7/7 image manifest tests.

15:36 UTC. Estimate 0.10 h to price T4096 repeated expert grouping without delaying ordered sum completion. On L5 at 1797607945 the first and last sum panels started at 3999 and 9799 µs, while projection dispatch began around 1800 and W2 finished at 9573. A 32-row tile over 4096×10 routes gave 1517 groups, 510 distinct. A perfect reschedule could avoid 1007 × 1,671,168 B per chip or 3.29 ms. Need an upper bound including loss of overlap. At T2048 a window sort did not justify its delayed panels in earlier work. Recheck given the new T4096 layout and measured slack by panel.

15:38 UTC. 1797608113 56c92035c6 recent eight-block histograms 36.137 µs/token at 811008 vs 36.483 at four, ~0.35 µs improvement. 1797608165 6402bee29b paired output/input exact with normalized values, residuals and all caches at T4096 and P0/2048/12288/28672. 9948/12320/15850/21233 µs vs 10824/13163/16714/22109 for prior local-index4. Implied saving ~55 ms at 32K. Combine with interleave and local index 4.

CPU group_order.py at 28×4096 rows found 1534.96 groups per layer, mean 1087.11 repeats. Within 128 rows, 115.61 repeats potentially reusable, estimated 69 µs gain at 170 µs sum panel time. Within 256 rows, 236.07 repeats but estimated 28 µs loss after delayed delivery of the first panel. At 512, 405.18 repeats but a 267 µs loss. The full read bandwidth credit would instead allow 377/570/550 µs gains, so remeasure the exposed weight cost at T4096.

At P32768, 1797607711 T4096 suffix ~908 ms vs ~636 ms for the last cold chunk. Split the suffix selector between two movers. A 384-row window reads at least 201 MB/chip at this point, a 393 µs floor. Observed excess 8.24 µs/token/layer. Target 2–4 µs saving above 32K, estimate 0.2 h. CPU comparison 21,382,066 scores. Exercise the 32K transition within and across windows and the final 128K section.

15:39 UTC. 1797608194 6402bee29b compact T2048 P195773/196608/261923/262144/811008/1046528 exact, 15.462/15.662/18.433/18.683/29.952/34.558 µs/token. At 811008 this synthetic repeated-cache test was 1.7% slower than 1797606493 (29.448). Use real captures at all decision points. 1797608273 6402bee29b B16 split source-only, four/two/three phases L5 613.568/574.171/571.664, L27 609.397/567.686/567.481, L61 602.111/556.714/558.565 µs. All bitwise, but marginal compared with BFP8_B.

T4096 exposure, 0.08 h. Use standalone timing-only suppression on actual 4096-row expert IDs, three layers and full fused checks with no suppression and per-role stall counters. Keep the compile-time prohibition on suppression in integrated layers. Distinguish the standalone estimate from overlap in the full program. Expected weight ceiling ~1 ms standalone at 4096 using prior T2048 extrapolation. At most ~70 µs of this recoverable by sorting one panel at a time, before planner cost.

15:40 UTC. B16 short prompt admission, estimate 0.15 h. Prior 1+15 arrivals cost ~62 ms for the solo and 445–451 ms packed. Permit up to 8 ms coalescing on idle short work only with evidence of concurrent admission. Seek 31 ms mean TTFT reduction, no solo delay, check whole tokens. [Policy details](serving/notes.md). 1797608302 fa4c92be63 early streaming plus blended screening gave 36.081 µs/token at 811008, still slower than 35.318. 1797608352 same commit, 64 senders and four-row publish T384 exact but 2090.262 µs at 32384. Reject both. 1M fp32 at L48 around 15:39 UTC.

15:41 UTC. Split E2M1 trials across all 28 layers. At B16 estimate near flat (L5 −10, L27 +21 and L61 −2 µs vs BFP8_B). At B1, read floor reduction 161 µs and the extra K loop costs 5–7 µs per layer before phase suppression. Use 0.18 h to measure interruption-free decode, full cold prefill and teacher windows on the adapter before committing to the additional cache capacity. Arithmetic changes can alter expert choices. Check against fp32 with the original bounds.

15:42 UTC. 1797608460 690556a00e native B1 W1 and 103882759, C4096/32768. Forward 7.4122/7.5932 ms, sampled 7.4155/7.6268 ms and 69.343/68.925% DRAM, saving 232/213 µs sampled. Recheck under the compact KV pool, estimate 0.05 h. 1797608517 same commit T1024 directed input 1287.540→1209.671 µs, exact.

1797598093 met bounds using BF16 V stripes with other GDP input weights BFP8_B from layer 1 but required split K and T2048. Measure the achievable B1/B16 timing with current retention before designing an ordered T4096 path. Estimate 0.12 h, up to 0.515 ms read saving, expect 0.43 ms B1 and 0.16–0.40 ms B16 if mixed state overlap works.

1797608368 7ef08605e1 custom passes 0 and 2 plus source-only reconfiguration exact. L5/27 T4096 down to 9943/10052 µs. W2 finished 9288/8336/8489 and 9445/8396/8599 on lanes 0/1/2. Assign lane 0 only 6–11% extra groups vs 20% or use equal groups. Slope bound 500–600 µs per layer, expected exposed benefit 100–300 µs per layer or 22–67 ms at 32K. Estimate 0.08 h.

15:43 UTC. 1797608529 690556a00e schedule 97 vs 33 paired solve exact B16 L0 135.468→128.914 and L70 134.540→128.290 µs. Expect 0.20 ms savings. Estimate 0.05 h full trace check and compare all IDs with 1797608019. For mixed GDP, mode 212987 ordered against 128-row pieces (27). Estimate 0.03 h to bound the uncached cost. A directed homogeneous-worker schedule would add three BF16 shadows per bank, 146.28 MB across mixing layers relative to protected decode, still 196.56 MB saved vs all BF16. Estimated 0.5–0.8 h implementation, 0.3 h qualification.

15:43 UTC. In 1797602518 B1 L5 C32768 the softmax and transfer to 64 workers took 9.56 µs. Four head workers issue 128 writes of 32 bytes and 64 atomics each. Injection floor 0.095 µs per head at 43.2 GB/s, but even 18 cycles per request would cost 2.56 µs. Test reads by each consumer, eight packets and four acknowledgements per worker. Head workers 0–3 can safely use the existing reducer counter 7 for acknowledgements because the only reducers at B1 are workers 4–11. Also relay each group of eight arrivals after all four heads publish. Estimate 0.10 h, expected saving 1–2 µs/layer without changing softmax arithmetic. Validate all TP outputs and KV pages.

1797608546 690556a00e BFP8_B input-aligned two-phase T4096 saved 46/71 µs for L5/27 vs the same layout in four phases. Predicted only ~13 ms across a 32K prefill. Leave that branch experimental while timing split weights.

15:45 UTC. 1797608608 f11cd49c04 reverse-NoC reads at queues 4/6/8 exact but 157.617/156.299/152.366 µs. Keep same NoC. Protected B16 estimate 0.13 h. Schedule 32/33 retains paired delayed-state publication with optional W2 pacing and 96/97 adds paired solve. Recover the 6–7 µs observed for each of the independent delayed publication and solve changes before selecting a protected GDP path. Original BFP8_B stripe layout unaffected.

15:47 UTC. 1797608622 f11cd49c04 second directed T4096 trial confirmed the regression. T32768 4.91665 s. GDP 1.02954 vs 1.10010 s, MoE 2.77032 vs 2.59706 s. All 11 last logits and suffix tensors bit-identical to 1797607711. Both directed runs used 147456 more DRAM bytes per chip, including 18432 bytes/bank of contiguous space, than either control. Test the same operators with shared workspace and fixed allocation. 1797608730 c3083cee13 B1 projection depth/credit test all exact, C32768 4/0 136.262 µs, 6/4 134.228, 8/0 135.022. Max ~16 µs across eight layers before interacting with the rest of the step.

Shared projection preread estimate 0.13 h. 1797608368 L5 shared W2 took 1836 µs vs 1165 FPU, expansion ~250 µs per 256 tokens vs ~73 FPU. Hide 197–340 µs W2 and 146–255 µs expansion read delay by fetching into CB25 before draining stores. Most of the gain could be hidden until lane 0 gets fewer expert groups. CPU check covered 24 schedules, no storage growth. Probe paired.

15:48 UTC. Estimate 0.14 h paired diagnostics. Isolate the additional ~22 ms of MoE time per 4096, which offsets the ~9 ms saved in GDP. Bind both modes before capture, keep exactly the same other programs including every expert binding. Check final logits and individually replay each layer on identical inputs and resident weights. Repeat with allocation order reversed. Additional isolated E runs are diagnostic only and excluded from the uninterrupted and synchronized step measurements.

15:49 UTC. 1797608762 c3083cee13 standard bitmap passed C1048575 429.150 vs dual filter 478.516 µs. Padded bitmap in 1797608784 c3083cee13 at 1048576 matched all 22400 IDs from 1797604561. Forward 10.6430 ms (59.384%), sampled 10.6865 ms (59.142%), saving 338.2 µs vs 350 µs projected. At 811008 on natural scores, earlier L30 bitmap 345.176 µs vs 398.567 µs for digits.

GDP ordered shadow implementation actual 0.06 h to host guard, checks estimate 0.13 h plus integrated tests. Matched 292,552,704 copied values across 31 mixed layers in host test. Keep unchanged decode layout and copy only the rounded neighboring stripes needed for homogeneous 4-column workers. Device check includes all 31 shadows and alignment control with prompt mode 27. Opt-in only.

15:52 UTC. Long-table bitmap default at c3a55ec77c7, 0.05 h including ledger refresh. Pilot carry at 811008 in 1797608900 kept all eight layers exact and reduced attention from 35.32 to 29.34 µs/token. Pending boundary checks. The 4096-row MoE release experiment is estimated at 0.14 h. In 1797607945 L5 the last 128-row panel took 74 µs to sum and another 134 µs through receive. A 64-row release could hide half of both (~104 µs/layer, up to 23 ms/32K). Expected net ~40 µs if extra credit traffic costs ~2 µs per additional release. Retain 128-row receive retirement and isolate the 64-row credits from the shared and fabric barriers.

15:53 UTC. Early release prototype b87617615af, 0.02 h so far with device time pending. Isolated 4096 ceiling 1797609138 stopped at the production layout guard in expert_parts before launch. For this size only, measure within the fused program by masking stages after warm-up. Leave the guard intact. Estimate 0.06 h, timing only. At ~10.2 ms/layer the ~8 ms in grouped tiles includes about 1540 groups across three streams, 1540 × 2 × 96 × 8 × 1088 bytes per chip (~5.03 ms at peak and ~8.38 ms at 60%). Bound of several ms each for arithmetic or excess traffic warrants the independent masks.

15:54 UTC. Timing instrumentation a199336d62e, actual 0.02 h plus pending queue. Corrected aggregate ceiling above after checking all eight readers in each of three lanes share the 512 GB/s bus. Initial estimate incorrectly applied a further 3-way speedup. Investigate interference between expert and GDP schedules, estimate 0.12 h.

15:57 UTC. In 1797607711 and 1797608622 generated watcher paths name identical MoE binaries. The new GDP executable accounts for the 147456-byte difference, 69 pages rounded up to 9 per bank, supplied after user scratch. Alternating in one process remains pending. Runtime investigation 0.05 h. 1797608970 histogram modes 0/1/2/3 exact, 136.466/136.062/136.787/137.264 µs at C32768, 173.727/174.144/174.595/174.960 at C65535. Leave default. 1797609020 pilot histogram 12 failed to improve, exact. 1797609072 split suffix T4096 with paired projections P0/2048/12288/28672 exact 2.279/2.819/3.562/4.640 µs/token. 1797609147 coalescing 8 ms at c3a55ec77c all 5 B16 waves full in one group, all 4096 seeded and greedy comparison IDs exact. 3 repetitions each at B1/16 gave TTFT 67.73/460.12 ms and 133.096/44.592 tokens/s/user, total 133.096/713.078, including TTFT 125.23/618.71 t/s. Zero host steps in 762 timed and 254 comparison decode steps for concurrent runs. Save 50–139 ms vs split waves, enable for width 16.

B16 expert scheduling bound, estimate 0.08 h. In 1797608019 120.84 unique experts versus 160 total, a 39.16-expert difference or up to 3.58 ms/step of compulsory read time if missed. Simulate actual eviction for every forward and feedback route to determine what remains recoverable.

15:58 UTC. Farthest eviction reconstruction 0.02 h. For 1797608019 feedback 40×28 real routes and 3 outstanding credits, depth 19/22/24 required 123.762/122.079/121.412 loads against 120.839 unique, excess DRAM only 0.1750 ms/step. Forward cost 0.2839 ms. Depth alone cannot close the 4.01 ms feedback gap. 1797609298 a199336d62e B16 two-phase split C4096/32768 feedback 23.0633/24.0062 ms at 58.840/58.882%, savings 0.294/0.445 ms vs expected 1.95 ms ideal. Forward 20.8151/21.6746 ms slower by ~1.7 ms. 1797608995 L27 B16 87 experts at four phases 596.96 µs vs 535.13 no weights beyond the first, 448.90 with one K tile on both. Mask 16 (no activation) was ineffective because the newer row path still executed it. Discard all historical timing comparisons using that bit on the row path. Correct the timing implementation and measure two-phase costs. Estimate 0.05 h, up to 148 µs/layer from arithmetic, ~30 µs for W1 per-expert setup if 250 cycles of 160 repeated initializations can be hidden.

15:59 UTC. 9b4a6be7f3b probe correction 0.02 h. Checkpoint movement estimate 0.09 h. At P811008 across 256 real queries, replacing the 131072-key tail with 81920 predicts 13770 vs 17757 peak candidates and 0.2 vs 2.4 compactions, reducing 29.34 µs/token by an estimated 1–3 µs. Host proofs covered rank schedules, disjoint masks, reductions and all starts through 1M. Test at 811008 and around the new six-way threshold. New short suffix layouts split long work across currently idle readers, targeting a fraction of the exposed index scan. Validate ordinary and near-boundary starts. B16 coalescing launch and sweep controls preserve explicit 0. 87 CPU tests passed.

16:00 UTC. 1797609455 a199336d62e native B1 W1 103882759 on GPQA pool matches 1797604825 on all 503316480 logits in 4 windows, means .002420/.001888/.002858/.001911, p95 .006005/.003874/.005777/.008659, top-1 98.96/98.87/99.17/98.63%. Cold 32768 4.819 s. Compact check pending. W1 setup hoist estimate 0.08 h. Row activation on Blackhole uses address modifier 7 while matmul touches 0 through 6. Test retaining the matmul configuration, then the tanh constants too. Valid only on row activation and stable source geometry. At 250 cycles saved each for 159 setups the bound is 29.4 µs at 1350 MHz plus SFPU constants, with a likely ~5–15 µs from overlap. Check rank outputs, IDs and routing weights exactly on both layouts.

16:02 UTC. 62eef526c25 arithmetic probe prepared in 0.03 h. Blackhole dedicated NoC readers in noc_nonblocking_api.h ncrisc_noc_fast_read only set NOC_CTRL in dynamic mode. For dedicated readers, setting a VC argument alone can leave a previous layer's configuration in effect. Probe VC assignment explicitly using the state API. B1 uses 7 routed readers per bank. In 1797604347 a B1 MoE took ~115 µs including 32.64 µs of peak expert reads. If interference costs even 10% on those transfers, isolated channel assignment could save ~3 µs/layer or 84 µs/step. Estimate 0.06 h. Try a constant channel and rotating W2 relative to W1, with and without a per-bank offset. Keep the old channel argument branch as a control. For T4096 the difference to recover is 22 ms, estimate 0.15 h for separate GDP predecessor and local VC experiment.

16:03 UTC. B1 VC probe 6f331d76d4f prepared 0.02 h. 1797609602 67e7ed1144 W1 compact short / after 128 / 32768 / agent means .002859/.002548/.002220/.002393, p95 .005089/.007325/.007980/.008532, top-1 97.30/99.44/98.76/99.02%. All within aggregate limits, smallest margin short top-1 0.30 points. Do not adopt before served validation and further accuracy work. 1797609726 probability schedule 3 exact C65535/32768/4096 174.287→171.242, 136.000→132.865, 110.740→106.429 µs. 1797609586 B16 BF16 projection depths 4/5/6/7 134.060/139.557/154.254/159.363 µs, keep 4.

Server shared W1 precision experiment estimate 0.13 h. 28×3072×1024×15/16 bytes saved for B1 only (0.16128 ms ideal), predicts 130→134 t/s at C4096 based on the sampled replay. No read reduction in prompt or B>1. Charge the BF16 prompt shadow explicitly in TTFT.

16:04 UTC. Shared W1 HTTP readiness 32a5f8dd1bc, 0.02 h through 16 CPU tests and job submission. 1797609752 protected GDP L70 batch 16 schedule 32/33/96/97 129.285/128.672/123.319/120.156 µs. 1797609772 shared-ahead variants all exact but 4096 improvement ≤19.2 µs on L27 vs <2 µs L5, some 2048 regressions, keep original. Combine 6-deep weight buffers with four credits (−2 µs standalone) with probability 3 (−3 µs standalone). Expect up to 40 µs B1, check both compact and standard tables with poisoned KV and exact comparison, estimate 0.05 h.

16:05 UTC. Extend native W1 to B2–16 to save 5.76 µs/layer at peak vs the BF16 shadow used in 1797609455. Shared workers are off the critical path except for DRAM contention. Estimated 2 µs/layer net and 0.10 h to implement and validate. Test both layouts in one process with identical matrices rounded once before staging.

16:06 UTC. c439d5cf092 batched native W1 0.02 h through submission. 1797609844 32a5f8dd1b different GDP schedules in one process. Unchanged expert executables and buffers, exact final logits (all 262144). 2899390185467→5658840892669947 cut GDP 137.426→128.834 ms and moved DSA 87.967→87.502 but increased MoE 322.885→344.084. Every one of 28 expert layers was slower by 458–1050 µs, mean 757.1 µs. When replaying each expert twice more immediately the slowdown remained (786.4 µs mean). This isolates persistent effects of the preceding GDP work, ruling out different addresses or expert binaries. Investigate the prior static VC from block_read.cpp. In parallel 1797609917 a1feb754d5 T4096 L2 ordered protected V 3997.82 vs legacy 7029.53 µs, 9437184 copied values and guards exact, ~50 µs ahead of BF16. Estimate 0.06 h to confirm integrated accuracy, B1 decode gain target 0.3 ms.

16:08 UTC. 9bef8c9b666 expert VC control submitted, 0.20 agent h through qualification including 12 CPU maps. Recurrent reader VC estimate 0.08 h. At B16 depth 6 costs 20 µs more than depth 4. Isolate inherited versus assigned state reader channels to test traffic contention. For full DSA short setup T4096 in 1797608165→1797609072 at P0/2048/12288/28672, 2.429/3.008/3.870/5.184→2.279/2.819/3.562/4.640 µs/token. Overlap plus faster transfer predicts ~140 ms less at T32768. Estimate 0.07 h full benchmark. 1797609938 carry on real P262144 exact. Measured device phases 14.06 µs/token vs 14.29 for 1797605578, synchronized replay 18.15 vs 17.21. At P811008 1797609969 synthetic 2048-row windows 29.699 vs 29.952 µs/token.

16:08 UTC. 1797610058 exact T2048 paired projections, split suffix on standard tables at prefixes 0/30720/31744/32768/65536/131072 taking 1.945/5.134/7.610/9.585/12.509/17.742 µs/token. 1797609969 passed also at 1046528 in 34.295 µs/token. Preparing combined 32K run on the existing GDP layout. Keep its same 11 reference logits for comparison.

16:10 UTC. 1797610097 9bef8c9b66 split B1 ranking compared with 1797604347. All 44800 route IDs identical. C4096/32768 forward 7.5534/7.7586 ms, sampled 7.5672/7.7729 ms, gains 80.6/66.9 µs vs 33 predicted. Combined controls from 1797607296 include exact mixture weights and outputs on 12 layer/position combinations. Enable in BF16-W1 path and measure vs 1797605836 at HTTP boundary. Estimate 0.05 h. Keep separate native W1 control. Channel probe builds 0.02 h through 0c3ada1dea. Paired DSA and GDP trials pending.

16:10 UTC. 1797610175 0c3ada1dea full 128-row control 10197 µs L5. The 64-row candidate hit TT_FATAL in fabric.cpp:182 during program creation before execution. Job watchdog initiated the required reset. Each of the two sender connections needs two free semaphore IDs. Use 0–3 and 8–11 for sum arrivals, leave 4–7 for the existing local and shared protocols, 12–15 for teardown and buffer indices. Fix estimate 0.04 h.

16:12 UTC. 7a87f7f500d early release semaphore remap prepared in 0.02 h. Following automatic reset the next job 1797610293 timed full L5 at 10200.45 µs. The first nonzero mask hit the compile-time prohibition in partition_probe.hpp line 8 on timing masks with MOE_PAYLOAD. No masked estimate for 4096 rows. Keep that check, remove the invalid fused option and explicitly restrict the T4096 control to --masks 0. Automatic reset requested by job.py on TT_THROW. Cost 0.02 h for the CLI correction. Use the unmodified program in 1797610150 0c3ada1dea. W1 lane 0 took 13.60 µs/group, of which 10.02 waiting for compute to complete, while the weight RISC spent 5.01 µs awaiting credits and 8.10 in the read barrier. W2 lane 0 spent 6.39 µs/group assembling the next set of latent rows, 4.26 in input gather, 0.66 in compute wait and 1.90 on send. Weight read savings cannot displace those stalls one for one.

16:13 UTC. New expert reuse bound, estimate 0.10 h CPU and 0.25 h prototype if warranted. Instead of delaying every output panel to the end of a fixed sorting window, preserve ascending first uses except where the exact same stripe still occupies the alternating 96-tile weight buffer. Each lane can use its second-previous expert for free if present among the next W waiting groups. Track the latest group actually required for each release without rounding to the end of the window. Cap lookahead near the final 384 rows to preserve final release. Compare the schedule to the optimistic 3.264 µs/read bound and the older T2048 exposed estimate 0.595 µs/read. A serial planner pass of ~80 cycles/group costs 91 µs, likely 100–200 µs after deadline updates.

B16 direct receive estimate 0.10 h. For L70 schedule 97, readout/W2 complete at 93.2/100.8 µs, last state at 114.3, full layer 128.29. Direct delivery saves at most 1.14 µs local payload time plus up to 7 intervening barriers. Expect 1–3 µs/layer. Mode 2 reserves 44 KiB on each of the two sender cores. VC readback instrumentation estimate 0.06 h to verify routing before/after every expert layer and the same workers under independent replay. Readback timings excluded from release measurements.

16:15 UTC. Both required resets completed (104 s each, device ledger). On real T4096 routes, reference.slot_order CPU simulation 0.02 h found W=256 and final 384 groups protected saved 407.0 further reads and added ~3.3 µs of release delay. At measured short-prompt exposure this predicts 236.1 µs/layer before scheduling overhead, up to 889.3 µs with full DRAM credit. W=128 and tail 192: 364.0 reads and 215.7 µs predicted. Prototype W=256/tail=384, estimate 0.25 h, target >80 µs/layer net. Use the existing 96-tile phase and preserve every credit and result. Paired VC readback and direct release submitted at aeb5513b185. Also test implicit positions in the first short-index scan batch where the initial filter accepts every key. CPU mock checked 71.16M scores. Assuming 13 fewer instructions per score and 8192 scores, upper bound 79 µs per scan per reader at 1.35 GHz, projected 120–180 µs per T384 window. Estimate 0.09 h.

16:16 UTC. 1797610407 2e088f8e9c split two-pass B1 4096/32768 sampled 7.4596/7.6654 ms, 68.933/68.578%, forward 7.4368/7.6249 ms, 69.144/68.943%. Savings 107.6/107.5 µs vs BF16 W1 bisection, close to but slower than native W1 without split. CPU schedule test with an independent scan of each pending group vs the kernel header passed 14,208 cases covering n=1..1776, both readiness sizes and multiple routing entropies.

16:19 UTC. Wired routing order into both NoC kernels, reserving an additional 3552 B per planner/worker and using the consumed route table as scratch. Estimated 0.12 h for full integration, ~0.05 h so far. Concurrent wide residual retention probe (0.09 h est.) targets 1–2 µs of 6.15 per GDP layer by retaining four tiles across 18 operations. CPU comparison reported 188,743,680 matching fp32 results with contraction forbidden. Early stream plus 81920 pilot (0.04 h est.) targets the unshared 805 MB/chip initial scan, 3.07 µs/query theoretical cost at peak.

16:20 UTC. 1797610674 8e1bda5eb4 schedule 97 paired GDP vs 33 (1797608019), exact 716800/716800 IDs in seeded KV replays. B16 4096/32768 sampled 23.1457/24.2679 ms (66.849/66.951%) saved 211.2/183.3 µs vs 202–211 predicted. Forward 19.0191/19.7815 ms (54.510/55.278%). Trial default in tiled paired B16 only, served check vs 1797609147 (0.04 h estimate). Pilot multicast-halves transport check (0.03 h est.) may recover 2 µs issue stalls vs 0.82 µs added DRAM floor.

16:21 UTC. 1797610774 8e1bda5eb4. Explicit W1/W2 reader initial VC mode 2 (lane plus bank modulo four, shift gate by two) fastest of ten across L5/27/61 with native W1, 163.573/162.389/161.958→160.536/160.094/159.931 µs. Whole B1 0.069 ms estimate, 0.04 h test. Check also on standard BF16 schedule, where the placement is the same. Batch-16 paired solve selection 0.02 h to enqueue. 1797610541 split operands L5/L27 mask 0 561.56/553.82 µs. Suppress W1 traffic 485.57/485.99, W2 495.19/491.95, both 462.39/461.31. W1 compute alone at one term ~562 µs, W2 ~515, both ~447, bypass SFPU alone ~555. Full skip 230.55 L27 includes first terms and credit loops. L27 87 distinct expert pairs at 2.688 µs each, vs 414 µs between W1 ready and W2 done. Target ~10–20 µs of that gap from reader VC and packet tuning (0.11 h estimate). Keep existing split configuration checks. Measure 384-token local index scan counters (0.03 h).

16:23 UTC. 973006d5dd9 channel checks queued in 0.03 h. HTTP native W1 1797610803 b8fef748c2 with B1 128 output, T128/4096/32768 mean TTFT 70.098/559.772/4775.077 ms, mean step 7.26388/7.43812/7.72096 ms or 137.668/134.443/129.518 tokens/s/user, 0 of 762 host sampled. No preemptions. Await same-stack BF16 control before selecting. Need matching 128 prompt route replay for its DRAM floor.

1797610940 a02e8a95f8 B1 all_digits exact updates, outputs and cache at every schedule, T2047/2048/4096/32768/65535. 4 buffers with probability push → 6 buffers with 4 credits and probability pull plus 8-way relays. 94.44→93.67, 107.29→103.62, 109.99→104.89, 136.32→131.21, 173.68→168.73 µs. Predicted ~41 µs on 8 layers at both target contexts. Estimated 0.07 h integration and test. Limit use to tested attention configurations, maintain explicit controls.

16:24 UTC. Reversed 1797610963 973006d5dd again exact. Directed/standard GDP 127.999/137.614 ms, experts 343.835/322.852 ms, isolated expert slowdown 748.0 µs per layer after directed GDP. Both orders show all 28 layers slower. 1797611028 verified each of the 31 shadow copies, 9,437,184 elements per layer, so proceed with full windows, 0.06 h estimate to check against fp32.

16:25 UTC. Attention full-trace control 3fb3d2cfc41 0.02 h through submission. 1797611049 native W1 on B2/4/8/16. L5 Δ −5.856/−7.496/−5.922/+1.063 µs, L27 −2.277/−3.336/−9.067/−0.724, L61 −7.715/−6.180/−7.701/−8.302. Test all-batch setting with production HTTP. Initial 1797611085 W1 and W2 channel mapping for L5: inherit/gdp4/gdp5/one/bank/split/rotate 10189/11235/11981/10191/10565/12407/10729 µs. With directed GDP plus explicit channel 1, expect a 0.401 s gain at 32K from MoE (1.790 ms per layer per 4096 rows) vs 1797608622 before attention changes. Paired control and full combination 0.10 h est.

16:27 UTC. 1797611085 L27 with inherited/gdp4/gdp5/one/bank/split/rotate 10293/11355/12108/10297/10676/12520/10824 µs. Matches both orders of paired tests at the 749 µs differential. W2 last lane 0 on L5 gdp5 11297 vs one 9600 µs, other lanes all under 10 ms. 1797611154 T384 split suffix exact P32384/32768/65536/131072 4.914/8.974/11.363/17.053 µs per token. Test attention early exit on identical surviving keys (0.15 h est.). In L39 host probes with long ties, exact repeated-key detection saves up to 0.16–1.27 ms per T384 window at 4–32K, matching all proxy rows.

16:28 UTC. At 1797611085 L5, channel 1 costs ~6.4 µs/group W2 reordering 26.7 rows × 3 columns × 2 face loads on each of 24 workers. At 3–7 cycles saved per read by issuing the count once rather than on each transaction, the ceiling is 0.36–0.83 µs/group or ~210–480 µs per T4096 layer. Try also skipping remote reads on the one local column. Even ignoring all local copy costs the maximum is 2.13 µs of 6.4 before overlap. Expect <0.1 ms/layer in the full path, 0.13 h est. Paired packed GDP at 16 users (0.35 h est.) aims to improve ~210–224 ms of a ~440 ms generator call to ~68–76 ms, projecting from T4096 GDP. Existing packed path runs the recurrent layer separately on every prompt. Reduced projection traffic and launch count must preserve per-user state boundaries.

16:29 UTC. 1797611215 3fb3d2cfc4 standard GDP + projection overlap, local index 4, interleaving, pull of 8 rows and split suffix. All three final-logit tensors and eight suffix route tensors exact vs 1797607711, T128/4096/32768 in 0.059270/0.549093/4.702867 s at 4.098/14.391/13.648% FPU, T32768 gain 109 ms vs ~140 ms predicted. 1797611174 exact and idle guards passed B16 L0 at depth 4/6. Depth 6 inherited 133.40 vs VC5 124.42 and VC4 125.27. Probe depths 6/8/10/12 × VC4/5 (0.06 h est.) to recover up to 0.29 ms over 32 layers. At depth 12, projection static 421888 B vs 225280 at four, within available L1.

16:30 UTC. W2 row probe 6f39203d0c6 through submission 0.03 h. HTTP standard BF16 W1 control 1797611294 4218d67291 B1 at 128/4096/32768 with 128 out TTFT 68.031/559.260/4780.105 ms, 135.410/132.207/128.324 tokens/s/user (0/762 host steps, 0 preemptions). Native W1 1797610803 improves step by 121/126/72 µs and changes TTFT by +2.067/+0.512/−5.028 ms. Before selecting, test natively at all batches with the same rounded BF16 prompt copies. L5/27/61 project ~0.074 ms at B16 and 0.21 ms at B8. Estimate 0.12 h qualification. Compare HTTP, B16 teacher and matching T128 prompt routes. Re-evaluate after choosing the GDP weight format. Capture GDP depth and VC overrides for full B16 probe, targeting 0.10–0.29 ms.

16:31 UTC. Eleven CPU tests passed including historical B1-only W1 accounting and independent all-batch byte savings. 1797611407 6f39203d0c 128→64-row release intervals exact L5/27/61 at T4096, 10201.657/10302.251/10342.182→10133.412/10227.459/10272.208 µs. Mean improvement 71.0 µs corresponds to 15.9 ms at 32K. Include in integrated test after confirming slot reuse and explicit channels.

16:32 UTC. B16 native W1 e8fa169509a prepared in 0.02 h, device validation queued. 1797611446 6f39203d0c readback confirmed predicted channels on all 48 workers, 4 ranks, 28 expert layers and both modes, on first and isolated replays, before and after loading. Directed GDP raised post-attention expert times 11549→12275 µs and post-recurrent 11586→12308 µs. Test 16-way packed GDP segmentation at both projection schedules after 12 Python checks and 74304 host scan-write segment checks. Fresh slots at each 128 boundary include ragged final lengths and shuffled slots.

16:33 UTC. bc23d11e7c5 packed checks submitted. Estimate 0.16 h for full B1 sparse attention timing and virtual channel controls. 1797608762 compressed P1048575 L5, isolated 429.15 µs with 187.6 µs of key scan (131.07 µs DRAM floor) and 44.5/17.7/24.8 µs for local/TP/global selection. Full 1797608784 mean 486.91 µs includes other layers and different seeded KV. Quantify this difference on an instrumented whole-model run, preserving the 22400-ID check. Per-layer score bandwidth gain bounded by 56.5 µs in the isolated setup. Aim for 10–25 µs in full replay.

16:36 UTC. 1ab2668c120 prepared 1M B1 diagnostics. Added CPU aggregation of phase times, matched synthetic event records and caught six induced corruptions (0.05 h through analysis). 1797611548 e8fa169509 two-phase split prompt and decode matched fp32 within 512-window bounds. Short/after128/32K/agent mean KL .001816/.001103/.002937/.002061, p95 .005437/.004095/.006580/.007765, top-1 98.76/98.87/98.55/99.22%. Only .000063 of 32K KL margin so hold pending more evidence. T32768 4.627 s and 4.728 GB free after traces. Paired test. Incremental bytes 589824→1049600 slots at BF16 4,708,106,240 per chip. A single-user trace at T2048 also frees ~320 MB and 15 recurrent states per layer, permitting a 1M BF16 trial. A compact decode QK + softmax ~57 µs vs ~24 µs BF16 at short contexts bounds likely upside at 0.26 ms if post-index work is responsible, at 1.97 µs/chip extra KV read floor. Estimate 0.18 h trial. P811008 multicast 3→4 buffers simulation with 16 readers predicts 0.17 µs per token off straggler waits (0.11 with eight readers). Eight host schedule variants checked 49172 rank/offset combinations each. Audit 753728 B high water, 0.12 h est.

16:37 UTC. 56f443107ca fourth multicast slot queued. 1797611722 six-shard long prompt, exact across five T2048 windows. Synthetic 29.814/34.474 µs/token at P811008/P1046528 vs 29.699/34.295 in 1797609969. At real P811008, 1797610569 28.70 vs 29.34 µs/token, retain for an end-to-end test. 1797610628 and 1797611803 B16 W1 math initialization hoist variants 0/1/2, mean L5/27/61 paired difference from 0 below 2 µs for both formats versus expected 30, exact. Leave off. BF16-million diagnostic limits to split W1 and W2, single user, at most 1049600 slots, and checks both total free DRAM and largest allocation per bank before cache allocation.

16:40 UTC. BF16 million gate queued, preparation 0.05 h. Estimate 0.05 h to test blocking BF16 prompt QK across more keys, reducing setup 64 to 16 times. P16384 K,V waits and QK at 110 µs against 24.3 µs compute in 1797594172 give an estimated 20–40 ms at 32K. Early streaming 1797611834 P811008 improved 28.70 to 27.76 µs/token on eight exact rows. Mixed length packed prompt qualification for 9–13 users is opt-in. Reserving 0.2 h to bound global ordinal handling for the 24.8 µs final index merge observed in 1797608762.

16:42 UTC. In the rank merge, a worker gets 128 candidates in time order. CPU replay of the first P811008 query from eight distinct layers in 1797603235 found 110–125 winners on the busiest worker. At nine cycles per comparison, seven per shift and eight to copy each winner the worst sort per layer was 5318–9508 cycles. Budgeting 24 cycles per emitted winner and 64 fixed for a 128-bit packet mask predicts 2–5 µs saved per DSA. Built tp_ordinal retaining exact keys and masking only the final packet order. 64-thread CPU simulations of both paths matched all 65536 selected positions and independent stable top-k for 6488064 scores. Actual preparation 0.04 h. Also prepared the opt-in BF16 replay, paced protected GDP test and split-expert packed checker.

1797612064 expert group reuse at 256 slots saved 106/223/198 µs at L5/27/61 T4096 (mean 175 vs 236 predicted), ahead of 128 slots. Pending uninstrumented trials. 1797611894 split phases two vs four exact in T4096 and T2048, large advantage for two phases at both sizes.

16:43 UTC. Even assignment in 1797611894 saved 347/661 µs at L5/27 T4096 and 243/265 µs T2048 vs the 20% extra groups assigned to lane 0 with BFP8_B. Alternating the source format alone saved 29 µs on the old assignment in 1797608368. Estimate 0.10 h to test both together at fixed VC1. Prediction 0.10–0.11 s saved at T32768 beyond the channel effect, plus ~0.2–0.4 s from VC1 if the two-plane payload has the same sensitivity as BFP8_B. Compare exact outputs before enabling. Also 1797612117 exact non-expert B1 wide updates, 4.71 µs vs 6.15 across 44 layers for 63 µs projected per step, budget 0.03 h for full test.

16:44 UTC. B1 residual reductions, estimate 0.08 h. Aim for a further 0.5 µs per wide update from one SFPU loop over TP ranks rather than repeated binary setup. Preserve (0+1)+(2+3). CPU randomized checks for 132120576 expert residuals and 3145728 projection sums. 1797612128 end-to-end packed B16 TTFT 522 ms and 43.30 tokens/s/user, slower than 1797609147 (460 ms, 44.59/user) despite the isolated GDP improvement, zero host steps. Check burst composition before attributing delta.

16:45 UTC. The three measured 16-user waves in 1797612128 were dispatched as [11,5], [16], [5,11] vs three intact groups at 1797609147. The 378 full-width intervals fell from 22.2221 to 22.1118 ms, consistent with GDP gains, and all 4096 cold-vs-concurrent comparisons (greedy and seeded) matched. Mean TTFT of 522 ms includes the two split waves, intact prompt kernel wall 446 ms vs 440–441 ms. Test 12 ms coalescing vs 8 ms on the split-expert service. Four extra ms at B1 could save ~60 ms mean TTFT at B16 if it avoids these splits. Estimate 0.12 h with split cache checks and service floor accounting. Dual lanes prepared 0.04 h, integrated measurements in queue. 1797612290 direct 384-row DSA exact at P2048/16384/32384, 2.126/2.836/4.244 µs/token with ID readback.

16:47 UTC. 1797612308 12cd487da2 B1 native W1 with read channel assignment 2. 4096/32768 feedback 7.2201/7.4076 ms (71.219/70.965%), 44,800 exact route IDs across both forward and feedback. Saving 195/219 µs vs 1797608460, beyond the isolated 69 µs prediction. E alone saved 172 µs at 32K. Enable for the opt-in native W1 service. Estimate 0.07 h for HTTP. 1797612368 did not enter the DSA test, because --check-cache requires BF16 and the run requested compressed. Preserve this guard and implement packed-byte validation. Estimate 0.10 h.

GDP T4096 bit 58 convolution and bit 59 residuals queued separately and together. Projected savings from SFPU arithmetic merging 131 and 244 µs per layer before overlap. 16.8M convolution and 37.7M residual values checked on CPU. Estimate 0.12 h. Extend HTTP testing to fragmented short prompts across longer neighbors while retaining homogeneous checks.

16:48 UTC. Separate --check-packed-cache with fresh packed buffers checks finiteness and nonzero active output, every untouched exponent and payload byte (including the paired slot), active bytes across schedules and unchanged index writes. CPU harness covered 24 slot, parity and format combinations, caught 144 neighboring, unrelated and missing updates. Preparation 0.03 h. Hook for test imports saw concurrent edits despite no test imports. Staged complete files together for the usual checks.

16:49 UTC. 1797612408 169b3b11fd ordered GDP with BF16 V protection passed short, after-128, 32768 and agent 33811. Mean KL 0.002219/0.001025/0.002250/0.002065, p95 0.005081/0.005201/0.005837/0.008678, top-1 98.55/98.31/97.51/98.83%. Test the combination with native shared W1, with and without split experts. Estimate 0.14 h. Budget B1 32768 7.4076 − 0.37 GDP − 0.063 residual − 0.040 sparse = 6.935 ms, 144 tokens/s before HTTP. Precision interactions may prevent combining the independent savings.

16:50 UTC. 1797612519 38156d2983 7.5118/7.7360 ms sampled at 4096/32768, 70.601/70.037%. Explicit sparse probability reads and six-buffer depth matched all 44800 IDs, DSA alone 129.79 to 124.99 µs at 32768. Enable short BF16 automatically after checking interaction with long DSA diagnostics. Mixed teacher tests queued, 0.03 h setup.

W2 local column overlap estimate 0.21 h. In 1797612064 T4096 layer 5, W2 lane zero spends 6.45 µs reordering three columns and 0.64 µs waiting for compute per group. The weight RISC spends 8.07 µs waiting for DRAM. Move the local third to the weight RISC during that wait. At 27 active rows × 16 words × two instructions, 0.64 µs plus addressing, upper bound 2.15 µs × 569 groups or 1.22 ms. Aim for 0.1–0.4 ms after peer stalls. Need exact snapshots, schedule simulation, stall counters and mesh wall time for both expert storage formats.

16:52 UTC. W2 mode 4 uses the local weight RISC after its third reservation for k=32. The two reserved slots bound writes to the ring. Releasing i−2 implies W1 consumed its input on every bank, since every W2 input waits for all W1 outputs. The exchange RISC handles the first lead groups and still publishes only after both remote and local transfers. CPU simulation at lead 2/8/9 with balance 0/5 verified every lane and 1–1776 groups including last-use credit and face offsets. Implementation and mock 0.03 h. 1797612579 explicit VC1 isolated E after four/five-reader GDP left 3.5 µs mean difference down from 757. 1797612669 uninstrumented E measures 10194/11230/11979/10202 µs (L5 inherit/gdp4/gdp5/one). 1797612392 shadow T512 817 µs exact.

Estimate 0.09 h for BF16 row histogram overlap, P32384 ~26 cycles/key. Offload part of the bit transform to the otherwise idle SFPU for predicted 13–20 ms at 32768 (see DSA notes). 0.04 h for nearer BF16 GDP reader control. 1797611822 slowest bank ~5 µs behind bank one, reducing that by half would save 78 µs per B1 step.

16:54 UTC. Enable probability reads only on automatic B1 all_digits schedules. 1797612743 state VC reset at B16 yielded 128.495/128.801 µs inherited depth 4 and 147.517/147.053 depth 6. Explicit VC assignment 5 gave 127.204/124.743. 1797612816 depth 6/8/10/12 gave 125.546/129.830/131.569/139.708 µs on assignment 5, with all snapshots exact. Budget 0.07 h for full 32-layer comparison, projected 65–105 µs per step. Also test 4/5/8/10 buffers on the B1 protected stream (0.07 h, ~2 µs in contention). CPU checks 153 + 7 passed.

16:56 UTC. 1797612839 c8f5cfe4b2 native shared W1 across batches matches solo on all 1920 concurrent teacher rows. Service support for protected GDP uses physical shadow-panel width for T512+ fixed-weight TTFT floor (2640 useful columns ×31 vs 3364 in decode, difference 126.25 µs). Suffix reads actual KV width. Budget 0.16 h HTTP.

Single-stream BFP8_B routed decode with tiles aligned to the original 32-input scale groups, estimate 0.12 h. In 1797608546 the same arithmetic saved 46/71 µs at T4096 prefill with exact outputs. For B1 the 32-tile W2 chain costs 10 ×32×64/1350 = 15.17 µs in four phases before overlap, B16 costs 242.7 µs. Halving these dot costs changes no DRAM traffic. The input-group layout has an exact W1/W2 representation on sampled experts (1797581899). Expect 0–2 µs per B1 layer and 0–15 µs at B16 under the memory stream. Require full bitwise snapshots before any end-to-end test.

16:59 UTC. 1797612997 6c87e7e76e directed GDP segmented packing measured 326.00 ms for 16×128 versus 562.89 at width four and 989.41 serial. The final ragged case matched logits and cache bytes, but the probe read the first sequence length on every serial sample. That compared 5 rows against 128 and raised a size error. Fixed the serial readback to use the correct lengths and extended the expert-layer checks to every all-short schedule. CPU observation passed two ragged cases and 16×128. Estimate 0.05 h, actual 0.02 h preparation. Two-pass decode prepared 0.025 h. 1797612958 gives 9.028/11.604/15.038/20.693 µs per T2048 DSA token at P31744/32768/65536/131072 versus 7.142/8.342/11.310/16.630 with all suffix splits and implicit first. Checkpoint table and cost update 0.03 h.

17:01 UTC. 1797613097 f02181a943 B1 C1048576 all 22400 route IDs match, instrumented 10.6878 ms sampled (59.135%). Over 8 feedback steps × 8 layers × 4 chips × 64 workers the latest completion increments in µs were 52.39 projection, 296.84 scan, 29.76 local, 17.94 TP, 20.05 merge, 45.51 QK, 9.05 probability, 0.76 PV, 2.24 output. Full layer 488.78. All inherited VC1. The 21 NoC0 workers per chip averaged 172.59 µs scan, 65.41 waiting. The 43 NoC1 workers averaged 282.81, 175.78 waiting. Total spread 135.60. Linear pages start at physical page one, unlike the shuffled stand-alone check. Model for a balanced split at observed issue rates gives 64/(21/172.59+43/282.81) = 233.77 µs vs 296.84 observed, floor 131.07. Estimate 0.14 h to vary maps at fixed input, project 0.3–0.5 ms/step if the link split causes the gap. Test linear and random allocations independently. Also queue direct consumption from four multicast slots on long prefill, estimate 0.15 h and 0.45–1.35 µs per query saved in the active range (details in DSA notes).

17:03 UTC. 1797613215 9dc2b800cc split experts with two passes, source-only switches, directed GDP, inherited channels. T128/4096/32768 cold 0.057518/0.532079/4.612109 s, FPU 4.22/14.85/13.92%. Split model load 108.46 s. Across 1797611548, 1797610407 and 1797609298 it took 96.42–106.49 s, vs 30.96 s at 1797612308 with the existing serialized single-plane cache. Estimate 0.08 h for a host upload comparison. Transfer 448 × 176160768 bytes. With the same aggregate bandwidth as the cached format, expect ≲31 s for the model and a potential 65–77 s less startup per run. Require exact readback of every word on every device. No effect expected on steady-state tokens/s.

Also extend direct segmented GDP to 4/8-user width (expected 25–35 ms/55–70 ms saving) with all-state comparisons, estimate 0.13 h. T2048 next-panel GDP study 0.13 h, bound from 5–10 µs W1 handoff per panel, expected 96–160 µs per T4096 layer. CPU simulation 240 schedules/1021440 reads and 563472 segmented states.

17:06 UTC. 1797613424 four slots exact across eight real windows. Last index worker mean 22.26 vs 22.45 µs/token (critical scan 20.57 vs 20.80). 1797613387 with suffix splits but without implicit-first measured 7.513/8.865/11.617/16.583 µs/token. Enable the latter along with the cold prompt changes for standard BF16, leave the 1M selector separate. Project 150 ms on cold T32768 from 1797611215, 1–3 µs per DSA token on cached T2048. Budget 0.07 h for integration and exact split-model validation including VC and partition choices.

17:08 UTC. 1797613498 49205b5464 split experts with B1 physical 1048608 BF16 slots fit with 544262144 bytes free per chip after capture (largest 66593152 bytes per bank). Short, after 128, 32768 and agent KL mean 0.001816/0.001103/0.002937/0.001770, p95 0.005437/0.004095/0.006580/0.007231, agreement 98.76/98.87/98.55/99.02%. This checks 32K in the million-token layout. The full-context fp32 reference is still running.

Estimate 0.08 h to reuse both physical weight planes on T4096 prefill. CPU simulation on all 28 layers, even assignment, 1534.96 groups. Repeated slots 1.32/365.93/408.68 at lookahead 0/128/256 with protected tail 1.5× lookahead. Each saved read is 2 × 8 × 96 × 896 bytes or 2.688 µs of chip bandwidth, up to 1.095 ms for 256. At the single-plane exposure ratio (175 µs / 1.33 ms) expect 144 µs per E layer, about 32 ms at 32768. Both CBs have two slots with equivalent wraparound. Retain all synchronization including the barrier, skip both planes only on a match.

17:08 UTC. CPU slot and deadline checks 28416/28416, preparation 0.016 h. Verify both normal and 64-row panel releases with bitwise layer comparisons.

17:09 UTC. 1797613687 e89c151e04 T4096 on single-plane experts, 256 slots saved 139.4/228.7/205.1 µs at L5/27/61 vs 94 and 176 and 195 at 128, exact. 1797613656 blocking BF16 QK on the standard path saved ≤0.01 µs/token, exact, left off. Larger T4096 on 1M BF16, estimate 0.10 h integration. The 1M compact T4096 exchange consumed 257204224 bytes more than T2048 including 16 MB trace growth. Applying that difference to 1797613498 leaves ~287 MB spare. Project 20 s less MoE (96.86 s to 78 s if T4096 sustains 2.45 s/32768) plus up to 66 s less DSA from the scan improvements on real data (261.4 s at baseline to ~195 s if the 27.76 µs/token point at 811008 holds). Verify exact 512-vs-4096 windows using shuffled pages and 1M BF16 data at five prefixes. T4096 after split, directed GDP and even balance already queued in the standard model, compare 11 artifacts against 1797613215 when finished.

17:11 UTC. 1797613745 P811008 with eight multicast leaders was exact but slower (29.21 µs/token vs 27.76 for early stream, critical scan 22.73 vs 20.8). 1797613806 05296a9705 tp_ordinal matched the reference heads and ordered IDs on L30 P811008. Traced replay 343.181→335.169 µs, merge 33.98→27.52. Estimate 0.08 h for all-layer validation, project 45–64 µs at B1 1M.

T4096 W2 offloaded scatter, estimate 0.22 h kernel, 0.07 h tests. In 1797612064 W2 spent 1.926/1.961/1.981 µs per group writing 32 rows and releasing the result vs ≥4.32 µs credit waits on the other RISC. Cost bound ~1 ms per layer at 512 groups per lane, down to 0.2–0.45 ms if most of that transfer overlaps W1. Probe after submitting the next weights and on the next ring wrap. No extra CB. Each result consumes all its weights before packing, the reader drains CB17 and marks completion in the unused 4 KiB tail of the latent ring. Keep sum release after DMA completion. Check every routed row, scores and expert IDs.

17:13 UTC. CPU validation 2004 W2 dependency graphs, including one-slot pack and input CBs, two weight slots, no-op and short tails on all three schedules. Preparation 0.030 h. Compare stalls and outputs in one process. 1797613875 wide-retain 6 final reduction exact L0/70, saved 0.42 µs there. 1797613855 shadow T2048 2091.97 µs, 5.51 µs write and 2.96 µs synchronization costs inside a 104.57 µs W1 panel.

17:14 UTC. Balance multicast sources over both NoCs after 1797613745. DRAM lower bound ~0.60 µs per token for 6 sources on P811008, twice that at 12. One NoC source at ~1.19 µs for each 16 KiB pair across the tail. Try to recover 0.25–1 µs/token, with an explicit paired comparison replaying identical real inputs. Estimate 0.08 h, CPU checks 0.03 h, 900 placements, 7200 routes. Preserve the per-source RISC and original endpoint order.

17:16 UTC. 1797613888 05296a9705 split experts B1/B16 HTTP check 128+128 at 12 ms coalescing, seeded groups exact. TTFT 67.15/455.93 ms, aggregate incl. TTFT 125.57/631.99 tokens/s. Three intact groups, no host steps or preemptions, trace 162177024 bytes.

Long decode page locality, estimate 0.12 h. At 1M each of 64 workers scans 128 pages of 32 rows, each consuming 1 KiB from each bank per page. Consecutive workers begin 128 KiB apart on each bank when logical pages are physical. Compare transposing 64×128, XOR scrambling and linear and shuffled assignments with identical data. A single 64-worker stripe spans 64 KiB per bank on the transpose. The observed 157 µs standalone shuffled scan at 811008 vs 297 µs latest at 1048576 with linear pages bounds the opportunity roughly at 94 µs per layer after scaling the former. Project 0.25–0.6 ms per step if the difference comes from page collisions. Preserve page zero. Compare every layer result, attention update and cache publication in the test.

17:16 UTC. 1797614116 86d79d282d BF16 W1 VC2, 32768 7.5860/7.6285 ms and 71.423/71.024%, 4096 sampled 7.4148 ms, routed IDs exact. Same logits path saves 107.5 µs sampled vs 1797612519. CPU page-order tests 15/15 with zero and extra slots unchanged. Span across 64 workers 8065→64 KiB per bank for pure transpose. Actual preparation 0.017 h.

17:19 UTC. 1797614208 86d79d282d automatic long compact-cache B1 selector qualification, tp_bitmap_pad L5. Times (µs) for projection depth 4 default / depth 4 probability reads / 6 default / 6 probability reads. P4096 117.020/113.812/113.368/110.481, P65536 191.573/187.233/190.002/187.102, P1048575 431.391/428.519/428.945/425.525. All 12 fresh-allocation cache checks passed and output and projection updates were bitwise equal within each position. Use six-buffer and four reads in flight with probability reads for automatic long compact KV (project 36–52 µs per step). Also choose VC mode 2 on B1 single-plane weights with BF16 shared W1 after 1797614116. The E portion fell 3.047→2.929 ms at 32768, an exact-match change. Keep explicit control switches. Estimate 0.04 h including CPU tests.

17:21 UTC. 1797614323 5582b3494c combined native W1 plus ordered mixed GDP V protection failed agent p95. Short/from 128/32768/agent means .002549/.001252/.002495/.002519, p95 .007181/.005734/.006418/.011289, agreement 98.55/98.87/98.76/99.22%. Leave combination off. Paired fp32 error via reference.outliers in order 1797605713 full, 1797612839 shared-only, 1797612408 GDP-only, 1797614323 combined. At position 34218 respective KL .000245/.001091/.000407/.044454, all top predictions agree. At 34026 .023867/.016536/.067488/.086338, same agreement. This is a nonlinear precision interaction. Try protecting layers 45/32/36/41 using the independent short input reference.shared_sensitivity study. Their isolated relative residual errors .003660/.002967/.002695/.002614 together account for 39.81% of summed squared error (28 layers). Extra 4 × 3072 × 1024 × 15/16 bytes, floor +23.04 µs. Estimated 0.08 h, initial isolation and implementation 0.026 h. Require all original bounds and subsequent served checks.

1797614392 5582b3494c directed GDP, VC1, short DSA overlap in BF16, all three cold logits and eight suffix route captures bitwise identical to 1797607711. T128/4096/32768 median 0.063013/0.504752/4.502696 s. T32768 trials split 4.353 vs 4.653 s. Repeat after short variant selection. CPU tests 156 plus 7 passed for 08747415057.

17:23 UTC. Directed GDP 5658840892669947 and explicit VC1 with restoration for all compatible full prompts at 512 rows or more. 1797614472 0874741505 GDP4 VC pinned, four and five readers cost 137.01/127.16 ms for 4096. With VC1 at 1797614392 the 32768 E stage was 2.3381 s, GDP 1.0164 s and DSA 0.9224 s. Project another HTTP 0.5048 + 0.01 ≈ 0.515 s at 4096 and 4.51 s at 32768. CPU placement checks 1536/1536 and strengthen explicit channel and inherited sentinel validation. Estimate 0.06 h, preparation 0.014 h. Local W2 reorder via weight RISC in 1797614563 increased T4096 expert time to 10657/10629 µs (L5/27), leave off.

Defer multicast acknowledgement only across independent sends. Final barrier and all data-ready synchronization stay in place. Upper bound 0.46–1.04 µs per token, projected 0.15–0.5 µs in real 811008 replay, estimate 0.10 h. CPU replay of 50035200 published pairs over 115200 schedules with identical order including empty and one-pair tails. See tt/dsa/prefill/MULTICAST.md for details.

17:25 UTC. The integrated automatic expert VC default conflicted with the diagnostic's requirement for an inherited first trial. Three planned split-weight commands also needed an inherited full-arithmetic control. Keep the diagnostic default inherited. Add the joint inherited, four-phase, no reuse or store overlap control first for the split tests, while preserving every requested case. Existing guards remain, with an additional assertion at actual execution of the control. CPU tests passed 24 combinations and both explicit controls. Estimate 0.04 h, actual prep 0.017 h. Ready barrier prep 0.06 h. 1797614601 L39 tied scores retained exact order and outputs across ten comparisons. Early termination 18.17→8.24 µs per token at P32384, 5.86→4.53 at P3712 on the ties probe, no change to production yet.

GDP prep bit 62, estimate 0.12 h. Duplicate nonlinear decay rows after the last exponential instead of before softplus and all three exponentials. Two faces instead of four for those operations with all K positions retained. Bound 1.1–1.7 µs per payload, 110–175 µs/layer at T4096 before overlap. CPU 9437184 decay values exact over all active counts. Validate T4096 with four prefetch configurations. CPU reference passed layer 48 at 6000.69 s layer time and entered layer 50.

17:27 UTC. 1797614676 64914bdc1e exact 716800 IDs on B16, sampled step 23.1457→22.9789 ms at 4096 and 24.2679→24.0923 ms at 32768. Gains 166.8 and 175.6 µs vs 65–105 projected. GDP at 32768 120.37→115.54 µs/layer. Select the six-buffer, VC5 state reader only on paired, rebalanced B16 BF16. Preserve explicit diagnostic overrides. Estimate 0.05 h, actual prep 0.014 h. Stage and ledger update 0.02 h.

HTTP timing reconciliation, estimate 0.10 h. Serving proxy is for projecting savings before committing to additional hardware changes. Backtest at 1797609147 → 1797613888 using only measured adapter timing changes. TTFT/step/wall prediction errors −8.84/+0.0131/−7.06 ms at B16, −0.57/−0.0084/−1.61 ms B1. 1797612128 rejected for fragmentation. A 326 ms group would predict 354.34 ms TTFT and 652.44 wall tokens/s at 16 users, subject to measurement. Projections excluded from grading.

17:29 UTC. 1797614632 L27 activation gather mode 3 reduced W2 reorder 6.36→4.83 µs/group, but W1 wait and W2 compute grew, layer gain 21 µs. 1797614884 two phases single-plane W1/W2 at B1 exact, 159.91/161.16/159.75→159.59/158.86/158.86 µs. No default change before paired full evaluations. 1797614753 seeded HTTP 16 users native W1 at all batches, mean TTFT 0.43323 s and 45.58 tokens/s/user across three waves. CPU suite 160 plus 7 passed after 33b2d8f2884.

T4096 W1 wait 10.02 µs/group, 1797614563. At least 4.55 µs needed for matmul alone. 1797573532 activation suppression saved 141 µs at T2048 before the current packed W2 and assignment changes. Doubling to 4096 suggests ~250 µs/layer to recover at most. Estimate 0.14 h to seek 75–130 µs per layer by evaluating the same clipped activation with small relative error, subject to all gates. No additional L1 expected.

T4096 GDP markers, estimate 0.10 h. Timing against the same shape. Keep all 32 panels and intervals of 1024 rows for stall summaries. Extend the detailed probes to 38 readers, estimated +2048 B on the preparers. Twelve CPU tape geometries checked.

17:30 UTC. Rational activation fit on 1230002 synthetic positive inputs (including log spacing to 1e-6). Degree 3 maximum relative error 1.30e-5, 661 rounded BF16 differences. Degree 4 maximum 6.01e-7, 8 BF16 differences. Degrees 5 and 6 yielded no improvement. Use degree 4 for the off-by-default diagnostic. The kernel refines a hardware reciprocal, which the CPU fit did not simulate. Compare against fp32 at L5/27 T4096 and check channel changes for exactness under this arithmetic. Any integrated change would require teacher and HTTP checks against the accurate control. Preparation 0.032 h.

1797614906 33b2d8f288 packed 16×128 299.84 ms vs 544.77 ms with width 4. Also passed 15×128, 14×128 and two uneven groups including 5 then 128 rows. Five exact comparisons with all-state checks. 46 expert group replays. Project ~328 ms TTFT from the HTTP backtest. Verify without mixed prompt bucketing at 12 ms coalescing, estimate 0.08 h.

17:36 UTC. Even-assignment T4096 in 1797611894 reached the last expert sum at 9075/9074 µs vs last shared receive 9273/9222 µs, layers 5/27, total 9619/9646 µs. Adding a fourth 8+8 expert pipeline on staging workers from group 384 would remove ~96 ×14 µs of work per current lane, but the tail is already waiting on the shared path. Defer (~0.8 h implementation) until rechecking with shared W2 lookahead. Analysis 0.042 h, lookahead comparison estimated 0.09 h. In 1797615107 L5 linear pages B1 C1048575 compact, eight key NoC schedules 0/2/1/3/4/5/6/7 cost 516.56/555.12/586.83/469.26/446.71/523.19/493.99/504.10 µs with exact results. Predict ~0.56 ms per step from schedule 4 across eight layers. Validate on shuffled pages and full replay.

1797615189 793fb62605. Unsigned upload 195.13 ms with 176160768 bytes verified. Stalled before signed trial output. Watchdog at 17:36:22. No timing inferred for signed. Isolate file-cached and host-staged unsigned tensors. 0.055 h estimated. At 448 groups this can remove up to ~82 s from startup allowing a larger validation budget. Keep equivalent full bit checks. Separately c1b8264d546 added an optional CPU preflight for the serving stack and checkpoint metadata (no payload digest).

17:37 UTC. 1797615189 triage timed out, process killed by watchdog, recovery invoked. In 1797615001 B1 compact C1048576 VC1 forward and feedback were 10.4685/10.4911 ms (60.37/60.24%). Feedback DSA projection and key scoring averaged 47.95 and 292.57 µs vs 52.39 and 296.84 in 1797613097. The full 195 µs gain vs 1797608784 includes the new shared W1 channel. Do not assign this to index changes alone.

DSA striped tail estimate 0.4 h development, 0.05 h replay. Seven staggered sources sharing the last shard among 16 workers. CPU event model predicts 2.92–3.18 µs/query gain at 811008, storage and ACK conditions in tt/dsa/prefill/MULTICAST.md. CPU randomized mock checked 42614176 page reads. In 1797615172 a separate repeated-exit schedule shortened T128 at P131072 from 47.93 to 32.41 µs/token with exact output.

17:39 UTC. Recovery completed. Device lock passed at 17:38:35 to 1797615515 which exited cleanly, then 1797615525. Scheduling T256 experiment. Of 198 GPQA questions, 118 use 129–256 tokens (9/10 in the checkpoint). A 256-row trace could save 25–38 ms per eligible prompt for 16 MB of trace capacity. Estimate 0.13 h. CPU 112 checks passed. Keep off pending exact comparisons with existing schedule.

17:40 UTC. Estimate 0.16 h for parallel shortcut. 1797611894 L27 best shared W1 starts at 1415 µs after production of all 4096 × 3072 values, finishes at 3459. The 16 W1 workers can help normalize 2048 of the shortcut rows then consume the first completed 256-row panel, while the other readout is still in progress. Thus at most 708 µs saved with ideal division. Expect 250–450 µs earlier W1 after contention and serial readout on the projection cores. The extra buffers require 32 BF16-equivalent pages, for 362 total on each of the 16 cores. Equal-sided split has 148 µs headroom at L27 on the routed path. Test both layouts and compare all intermediates, with timings for each pass.

17:44 UTC. 1797615525 BF16 1048672 slots, 2b0357087d. Split routed weights loaded in 96.32 s, forward/sampled B1 C1048576 10.603/10.646 ms (58.23/57.99%). Largest-stage mean increments for attention 51.39 projection, 297.05 scan, 29.34 local, 17.68 TP, 21.95 merge, 53.71 QK, 9.02 probabilities, 0.66 PV, 2.16 output µs. Differences from compact are confounded by the alternate expert format. 1797615670 a7d642ec89 packed segmented GDP with mixed lengths. All 98 groups exact over 12 cases. T128 width 16 vs 4 at B16 took 295.76 vs 538.97 ms. 9–13 users took 290–296 ms at width 16. A 193-token prompt with 15×128 others took 399.69 vs 1021.06 ms serial. Alternating ragged lengths through 255 gave 1007.63 vs 1192.38 serial.

B16 attention, estimate 0.11 h. At C32768 in 1797584476 L5 cost 312.65 µs. Median index scan 89.5 µs, projections + table 62.6 µs. Four users per rank ×32768×256 bytes takes at least 65.54 µs at 512 GB/s, projection weights ≈27 µs. Use DSA cores before all projections arrive to prefetch 4–16 full 32-token index pages per worker. 16 pages ×8192 bytes ×64 workers at 512 GB/s takes 16.38 µs. Compute and scalar ranking may hide these reads already. Predict 4–10 µs/layer for partial overlap, test exact active outputs, all cache slots and inactive lanes.

The scheduled multi-layout diagnostic had a Python name collision between index_pages() and a local tensor binding. Renamed the tensor before the first non-random layout call. The paired test still runs all six page layouts with identical random states. 17:45 UTC, 0.017 h through implementation.

17:47 UTC. 1797615847 fdf90a97ff even split phases=2 VC1 with weight-slot reuse. On layer 5 the sum completed earlier (9062→8889 µs) with 256 lookahead, but shared receive 9224→9234 µs and total 9632→9604. Layer 27, 9670→9580 with 256 and 9566 with 128. Last three shared intervals ~220 µs. Off pending earlier normalization.

1797615934 fdf90a97ff. BF16 table, six shards with cutoff pilot and carry, early stream and block QK. Exact normalized inputs, residuals, updates and caches at 0/30720/490496/811008/1044480, valid lengths 0/1/513/4089/4096. Time per query 2.947/6.275/20.397/26.911/31.569 µs. Use for BF16 long-table T512+ windows. Use the 1797611722 compact schedule for the compressed equivalent. The measured gain of about 7 µs per token at 811008 across eight layers would save ~59 s at that prefix for 1M queries. Estimate 0.09 h for the full precision and trace capacity check. BF16 1048608 slots, target 96 MB of traces, previous capture 35.92 MB for three physical prompt shapes. At short lengths this affects only the long-context serving profile.

Dense prefill estimate 0.14 h. Existing projection waits on SFPU and 32-row output before issuing the next 12 activation tiles. With room for 16 W1 outputs and two W2 outputs the panel can defer that wait. Try moving release to the weight reader, aiming for 8–22 ms less at 32K, based on 1.7 µs overlap per 32-row group and no new storage. See tt/terminal/prompt_notes.md.

17:50 UTC. 1797616034 6d8b0d59e9 BF16 converted replay P811008 at 26.494 µs/token vs 27.757 compact, eight layers matching heads and selected identities. Latest-worker differences 22.060/0.885/0.311 µs through scan and selection, attention and return. The second interval measures only exposed tail because query groups overlap. It cannot be used to infer memory throughput. Paired checks on actual BF16 trajectories still needed.

Estimate 0.16 h. T384 Q4/S4 in 1797594172 median 237–324 µs per active query waiting through K and V transfers. K/V reservation credit stalls of 28/83 µs include waiting on tilization, softmax and matmuls. At 2048 keys a head group needs 1024 full tile products at 64 cycles, 48.55 µs FPU floor. Only six to twelve issue cycles saved per product predict 4.55–9.10 µs per worker or 3.1–6.2 ms at 32K over eight layers, 149–298 ms over 1M with 64 workers per rank and TP4. Try the ordered four-column matmul row MOP, K strides 1/8 for QK/PV and weight column strides 8/1. No added CBs. Validate exact reductions including partial K. The 1797613656 blocking experiment grouped the results but still issued every matmul separately.

17:52 UTC. 1797616177 balanced split two-phase 9630.78/9659.10 µs vs the previous weighted schedule 9971.64/10073.56, all exact. 1797616263 offloading W2 scatter from BRISC to weight reader cost 11530/11555/11723 µs vs 9629 on L5 and 11554/11583/11761 vs 9645 on L27. Leave off. 1797616250 egress gain fusion on B1 routed layers (mode 5 vs 3) saved 1.60/1.28/0.73 µs, 34 µs expected per step.

B1 residual trial estimate 0.11 h. 1797613875 GDP 6 saved about 0.42 µs/layer over 4. Its 4.29 µs from TP receive to residual includes the pairwise sum, FP32 pack, unpack, three scalar multipliers and final add. Keep seven FP32 tiles in DST and write the diagnostic sum directly. Removes three FP32 packs, three unpacks and three SFPU loop invocations per layer. Assuming 75 cycles each setup and 32 cycles saved per tile move, bound 0.31 µs per layer before any cost of full synchronization. Aim 0.01 ms beyond mode 6, whose gain over the default should be ~0.08 ms per step.

17:54 UTC. 1797616321 ec06562fe8 C1048576 B1 compact tp_ordinal. Forward and feedback matched 11200 routes each at 10.4614/10.4645 ms (60.42/60.40%). Feedback mean last-worker increments scan 290.00 and merge 16.22 µs vs 292.57/19.20 in 1797615001. 127.48 µs per worker spent waiting on scores, averaged across 16384 worker instances. This leaves scope for less fragmented key reads.

At P811008, 1024-row CPU event simulation rejected pilot-only masks (2–4 µs regression). Dynamic BF16 bounds applied at checkpoints and one shared tilization per IK group could save 2.48 µs/query with ordinary multicast or 5.05 with striping. Probe tilization first. Estimate 0.2 h on the stream and 0.35 h masks. CPU covered 928 schedules with 566 empty intervals, 7404896 deliveries and 800 pairs of descriptors. See tt/dsa/prefill/MULTICAST.md.

17:55 UTC. Estimate 0.20 h. At 32768 pages the TP4 selector consumes 128 complete 8192-byte pages per worker, 1024 packets per worker in the existing layout. An 8 KiB coalesced read removes 896 starts. At 10–30 cycles of issue overhead alone that is 6.6–19.9 µs potentially hidden by the read barrier. More important is the bank service cost. A 290 µs scan at a 131.07 µs DRAM floor has 159 µs slack, with 127.48 µs on average waiting for scores in 1797616321. Expect a 20–50 µs change if the larger burst removes significant queueing. The tradeoff is lower bank parallelism per worker. Evaluate 2/4/8 KiB as well as the original 1 KiB. Never read the current page until cache update. Preserve physical capacity, partial-page layout presented to compute, row permutation and ordered selection. Include bytewise cache checks before considering prefill support. In parallel 1797616451 initial two cases were 516 and 433 µs with identity versus transposed page order.

17:57 UTC. Host proofs, 0.033 h. On 23 page counts through 32800, each token mapped to a unique in-bounds index slot. Checked packet data and single-key updates. C++ mock of the actual reader checked all 1048672 slots at 2/4/8 KiB across eight rotations, including the last partial group. 1797616451 a19bb73d9a completed on tp_ordinal C1048575 across 6 full physical permutations. Identity 516.31, transpose 432.77, interleave 432.86, XOR 429.88, scramble 437.85, shuffled 429.05 µs for L5. All residuals and updates exact between layouts, with agreement across four ranks. Try XOR page IDs across the first 32768 pages for the full model. Preserve 0 and extra scheduler pages. Keep the seeded logical rows identical by applying the inverse permutation when initializing both caches. Project up to 0.69 ms/step vs identity. Estimate 0.08 h, plus server table upload implementation.

### Position-preserving cache permutation, 17:57–18:00 UTC

Job 1797616451 measured 429.88 µs for XOR cache page order at 1048575 vs 516.31 µs sequential, exact isolated L5 attention. Across the sparse attention layers this can save several hundred µs. The adapter remaps only page IDs below 32768, preserves slot zero and leaves the scheduler's allocation and reuse decisions intact. It adds 9 µs per changed full page table on CPU, under 6 ms over 512 chunks, and no lookups on a resident unchanged decode. Estimated 0.12 agent-hours, implementation and CPU tests about 0.10. Keep opt-in pending full timing and teacher-forced comparison.

### Batch 16 W2 startup

18:01 UTC. L5 1797616424 starts the weight queues at 83 µs, first 20 W1 projections about 130, first 20 W2 at 195. W2 can only read ahead three of ten stripes before ALL first-row activations are scattered. Reuse slots 19 leave 16 possible additional outstanding. At 28672 bytes per worker and 24 workers, increasing credits 3→12 at full bandwidth can hide 12.1 µs of the first W2 reads at a potential eviction cost. Rank the controls at fixed plane assignment first. Estimate 0.03 h. 1797616652 split + protected GDP V + native W1 agent p95 0.011825 exceeds 0.01, leave that combination off.

18:02 UTC. On B16 L5 1797616424 W1 time from selected IDs to the first 20 stripes is ~47 µs. Moving W2 readiness from ten experts to one or three could hide up to ~21 µs of W1 with only one extra 24-way notification and two reads instead of one at the start. Earlier 1797582482 half-row splitting every lane saved 5–8 µs on L5/27 at a cost of doubling synchronization. Test an independent one-time signal with both padded and real lanes, never changing summation order. Estimate 0.08 h.

18:04 UTC. 1797616973 0d7790cadf current HTTP B1 T128/4096/32768 128 out means 76.04/508.92/4327.20 ms TTFT, 137.55/134.46/130.64 tokens/s, 0 host samples and 0 preemptions. Model 60.11/501.93/4315.2 ms, eliminating all overhead buys 0.28% at 32K. No adapter change for the 32K target. 1797616951 T384 repeated-key shortcut exact all six, 2.74→2.89, 2.81→4.21, 4.44→4.18 µs/token at 2K/16K/32K. Keep disabled. 1797616852 protected W1+GDP V short/128/32K/agent mean KL 0.002518/0.001396/0.002616/0.002228, p95 0.007518/0.005256/0.006464/0.009703. Concurrent and timing pending. W2 first-stripe prototype ~0.02 h.

Long attention threshold masks, see tt/dsa/prefill/MULTICAST.md for exactness construction, bound and host tests. In 1797616034 26.49 µs/token at 811008. Remove comparisons on at most 811008−2048 rejected scores per query, no change to the screening threshold. Replay with the same carry and confirm exact positions and BF16 outputs.

18:05 UTC. Ordered expert reduction estimate 0.13 h. L27 1797616177 last group W2 8672 µs, final sum 9087. Last panel contains 16 rows per worker. Between 2978 and 9087 µs each 256-row panel takes about 383 µs (12 µs/row), including waits for W2. A sum row incurs 10 copy initializations, 10 scale and 9 add calls operating on full tiles. Fuse three scale+add pairs at a time, explicitly rounding each product and reading coefficients in the original order. At 400 cycles removed per pair expect 2.67 µs per row, ~43 µs at the tail, up to 415 µs if earlier sums crowd the queue. This is only expected to help end-to-end at T4096 once the shared side has slack.

18:07 UTC. 1797617138 GDP 4096 control 3979.96 µs then bit 62 failed relative error 0.195212. A simulated 2×16 register used the wrong element ordering. The revised 4×8 host simulation matches 9437184 values. Repeat the full control and run. 1797617077 row gather 0/1/2/3 L5 10200/10178/10243/10179 and L27 10299/10299/10348/10281 µs, leave unchanged. 1797617218 B16 exact two-pass vs four on input-group aligned BFP8_B at L5/27/61 saved 16.41/18.13/8.85 µs, expected ~0.40 ms at 28 expert layers with similar selections. Compare integrated steps next.

At 32768 the single-user index scan is 27.1 µs including 13.6 µs of stalls (L5 1797610940). Its 8 MiB of historical pages cost at least 16.384 µs from DRAM, shared with projections. A preload of 2/4/8/12/16 pages per worker while waiting for the projected query could hide up to the 13.6 µs per layer, or about 0.109 ms per step. Require an exact match of cache writes including boundary rows. Estimate 0.05 h.

18:09 UTC. First-history overlap patch 9ab76110d1d, 0.02 h implementation. Job 1797617263 ran with the old bit 62 transpose. Baseline and bits 60 and 60+61 valid 3950/3997/3989 µs, no default change, final mode failed its update comparison as expected. Paired exact BFP8_B grouping B16 test estimate 0.06 h setup, 0.05 h device. Compare 1797614676 total and the same input IDs under two and four passes. Transposition changes block alignment relative to 1797614676, so measure accuracy if it pays.

18:10 UTC. d04e31113cf single-plane full-model experiment setup 0.01 h. The 1797616034 long direct pilot consumed ~3.55 µs/query against 1.54 µs/query traffic floor. Move exact bin computation into the score kernel, bound ≤2.01 µs and project 0.85–1.25 µs gain. Estimate 0.17 h plus 0.05 h replay, see tt/dsa/prefill/MULTICAST.md. Separately estimate 0.10 h on the standard prompt profile and 0.2 h prototype. At 1797614392 DSA cost 0.922 s of a 32768 prompt, ~3.52 µs/token per layer vs ~0.21 µs matmul floor. Separate adjacent projections and selector overhead in the standard windows.

18:11 UTC. At 384 rows 1797607668 W1 358.26 µs, W2 378.24 µs. At each paired boundary the projection read floor includes W2 24 workers × 4 × 32 × 2048 B × 6 repeats, five of which are redundant. Keep the 128 tiles in CB1 (262144 bytes), retaining the order of 8-tile blocks and allowing compute to start before the entire matrix is resident. Save at most 61.44 µs of nominal DRAM time per 384 rows or 41.94 ms over the 32K prompt. Estimate 0.10 h implementation plus 0.04 h tests. 1797617318 packed B14 T128 exact width 4/16 543/299 vs 861 ms without packing.

18:13 UTC. f138c870d83 W2 residency setup 0.02 h. For the adjacent projections W1 still reads 14.16 MB per 64 rows. At 384 rows 24 LayerNorm workers have room for up to 240 of 288 tiles (96 CB52 + 26 scratch + 240 = 362 tiles). Use the idle writer RISC on each to fill local L1 once, then have one W1 worker read it via NoC. This recovers at most 115.2 µs of nominal DRAM time per pair or ~66 ms at T32768. Each remote peer needs 6 × 240 × 2048 bytes/window, at least 68 µs NoC time. Estimate 0.17 h. GDP projection rotation estimate 0.07 h. Rotating output projection helper writes may save up to ~4.4 µs per 128, likely ≤40 µs across a T4096 layer. Check with and without bit 59.

18:15 UTC. The adjacent stripe experiment 8a89ca79281 took 0.04 h implementation. Split expert loading estimate 0.08 h. 1797617605 every uint32 readback matched 176160768 bytes over four trials per method. Median warm packed cache loads projected 2.38 s per 448 groups vs 94.73 s staged. First fill was 259 ms, projected 116 s if uniform. Cache exactly one QB2 row-major tensor per group, TP4 mappings preserved. Import any existing independently packed file, without requiring it on fresh installations. Cold cache is expected to pay for itself by the second full validation. No benefit to steady-state generation assumed.

18:16 UTC. b7dc23674ce split cache code and full readback guard 0.02 h, device verification queued. Eight-row GDP transfers using 38 workers, see tt/gdp/notes.md. Estimated 0.10 h, 0.03 h implementation and host checks. At 4.79 µs W1 write cost per 128 rows vs ≥0.76 µs via wider writes, look for 35–80 µs across T4096 after gather overhead. 1797617454 four-slot multicast consumer exact but 29.21→30.39 µs, off. 1797617615 striped-tail long attention 24 exact checks, 27.76→24.11 µs per token vs 1797611834. Check in long replay. 1797617423 rational tanh too small a gain, leave off.

### Parallel expert groups after staging

18:18 UTC. 1797617767 L5/27 shortcut split off and on at shared-ahead 1: W2 done 4918/4907→4634/4624 µs but routing delayed ~300 µs and last sum 9070/9021→9278/9432, total 9555/9649→9788/9909. Leave off. 1797617535 L5/27 shared-ahead 1 plus 256 reuse slots 9419.6/9480.3 vs 9617.6/9646.7 with both off. At shared-ahead 1 sustained 245 µs/256 rows, the shared floor from the last W2 write to last receive is ~3.92 ms. A fourth lane after 384 of ~1535 groups can remove ~96 × 13.4 µs from each of the three existing lanes. Estimate 300–550 µs exposed per layer after contention and shared slack limits. Use 16 workers idle after about 3.45 ms, each for a fourth W1 or W2 stripe. Preserve complete expert order within each ordered FP32 sum, await four completion watermarks, and retain the original route planner. Estimate 0.85 h kernel, 0.18 h scheduling tests, 0.20 h device integration.

Long attention split tail 1797617615 exposes 1.87 µs local selection after the index scan. Prototype offload of four winner rows, expected 0.5–0.8 µs left plus transfer, 0.23 h estimate. Host tests 5153 rows and 800 paired descriptors. T256 1797617674 exact 86.84 vs 109.1 ms T512, only ~2.63 s over GPQA198 so keep it opt-in.

18:24 UTC. Fourth lane implementation and host count test 0.10 h. 759416 visits per cut at 192..1152 by 96 checked for unique ordered ownership across every possible group count 1280..1776. Estimated spare L1 high water 735520 B including both complete split planes in two slots, 32 input tiles and 32 output tiles, plus existing staging, plan, counters and timeline. Constrain the fourth lane to the 4096-row split setup with VC1 and uniform assignment. 1797617933 initial cold cache load 208.80 s, end to end trial with VC1/2 phases and even assignment T128/4096/32768 57.487/489.017/4226.126 ms vs 57.518/532.079/4612.109 at 1797613215, 3 cold logits and all 8 route snapshots bit exact. The change in throughput includes configuration changes, separate from load time. Full cache verification queued.

Guard GPQA198 against preemption stalls with a 1800 s read timeout. No change to score, model limits or short checkpoint. Long attention pilot-carry variant projects ~1.04 µs improvement on 811008 rows, see tt/dsa/prefill/MULTICAST.md.

18:25 UTC. 1797618247 experimental row matmul failed JIT with unused-local-typedefs at compute.cpp:628. Reset by watchdog. Keep the LeftOperand typedef in its non-row branch. Estimate 0.02 h, implementation 0.01 h. CPU suite 169 tests and 7 image mapping tests passed. Check L1 addresses under combined core ranges, estimate 0.06 h.

18:27 UTC. Audit 0.03 h. The 120864 B plan ends with a 32 B alignment gap. Revised predicted high water 713024/735552 B, CB24 offset 120896, CB16 426176 for both. Both matrices use the same ring offset. Assert these layout properties at runtime with profile enabled. All eight extra W2 lanes count toward last arrival on each rank. Estimate 0.04 h, instrumentation 0.02 h. Attention loader relocation, estimate 0.1 h, savings bound 0.2–1.2 µs/query on long prefixes. Verified all 364 placements on CPU.

### Latent normalization by half window

18:28 UTC. In 1797617535 L27 at 4096, receiving 128 tokens through normalization cost 20–23 µs. Expansion of each 64-row half then costs ~32 µs, the first overlapping with no other critical work. Release the first 64 normalized rows while the second half normalizes. Same DRAM traffic, projection arithmetic and residual order. New raw ceiling 10–11 µs per full 128 rows, 320–352 µs per layer or 72–79 ms over the 32768 prompt. Final release still limited by the last 4–5 routed reductions. Expect 20–80 µs per layer at three expert lanes, ~200 µs if the fourth lane works. Allocate different semaphores to the two halves and prevent prefetch across either boundary. Estimate 0.11 h plus 0.04 h tests. Attention split loaders 1797618376 all 48 exact, index 21.96→20.06 µs, wall 28.39→27.48. Leave off pending striped results (18.04 µs index).

18:30 UTC. Half-window code 0.016 h, with two non-overlapping counters and no cross-boundary prefetch. Shared W1 setup now explicit in the direct and served qualification commands. Estimate 0.17 h, see serving/notes.md. Report launch metadata, protected layer count, and source layout. Align split launch settings with 1797617933. 1797618487 L0/L70 mixer at 85.880/85.850 µs, no schedule change yet.

18:31 UTC. f5bfdc0059f all 171 CPU tests and 7 SWE image tests passed. The staggered lane can run hundreds of groups while the rank with the latest W2 scatter varies. Use vector clocks to check wraparound hazards and the distinct normalization counters for every valid ordering, estimate 0.10 h.

18:32 UTC. reference/check_tail.py verified 163712 ordered read and overwrite pairs across 13 lane lengths and 141312 ordered notifications (2048/4096, 32/64 release rows). Negative test catches three slots at lead four. Time 0.012 h. These are protocol checks, with device checks still required. 1797618499 shared tile path, eight exact layers at 811008, 28.55 µs/query. Does not beat the striped tail.

### B1 attention input projection

18:33 UTC. Job 1797610940: at 32768 with four pending reads, W1 last raw projection 45.16 µs vs median 29.33 and last normalized 33.16. The densest bank streams 9 × 96 × 2048 bytes or 27.65 µs at peak. Closing the raw projection gap to the next group could save 12 µs × 8 layers ≈96 µs/step. Earlier release in 1797602518 moved 136.08 to 142.10 µs, so instead test addressing the slow reader itself via DRAM VC and reader placement. Estimate 0.13 h to identify the critical workers and test VC offsets, 0.08 h to compare a second layer and sampled step. Measure transition through attention and TP output too, since dedicated read state persists.

18:34 UTC. Implemented 13 VC choices with 1248 host checks, 0.018 h. Each trial retains a leading unmodified control with mandatory KV checks, identical updates and residuals across schedules. Log per-reader W1 and W2 completion across all four chips. 1797618662 four GDP variants exact at 4021.87/4039.88/4042.38/4002.99 µs T4096, 19 µs at best, within typical variance.

### Million-token decode memory layout

18:35 UTC. 1797618726 f5bfdc0059f XOR page IDs on the compact KV model. Forward and sampled 9.7432/9.7785 ms, 64.868/64.634%, all 22400 router IDs exact vs 1797608784. Feedback scan arrival at 202.01 vs 290.00 µs/layer on 1797616321 (different merge). Index worker spread 155.10→95.94 µs and local selection rank spread 23.30→3.80 µs. 686 µs less total per token vs ~691 µs predicted from L5 for physical page remapping plus other merge/queue differences. Served and long teacher checks pending. Current split weights free 1448452992 bytes per bank before KV in 1797615525, below the 1677721600 bytes needed by two compact 1M users before guards.

1797618868 041ba23d3e measured 6.6998/6.9091 ms per sampled B1 at 4096/32768 (67.995/67.595%). Native W1 plus GDP shadow V moved the sampled goal by 498 µs vs W1 alone but failed the agent p95 limit (.011289, 1797614323). This configuration stays off. 1797616852 protects four W1 layers instead, mean KL .002518/.001396/.002616/.002228 and p95 .007518/.005256/.006464/.009703 on short/128/32768/agent. Require concurrent and served checks before adoption.

18:37 UTC. 1797618726 latest score 202.01 µs vs 131.07 µs DRAM. Per-core NoC0 113–114 µs with 6–7 µs waits, NoC1 194.06 with 87.40 µs waits. Move from 21 vs 43 readers toward even distribution first (expected 30–45 µs per layer). Then issue 2/4 complete pages before an acknowledgement in a double buffer. On the current allocation 64/96 fewer round trips per core per query, removing at most 71 µs and targeting 10–20 µs beyond NoC balance. Preserve byte order, keep the last short page on the existing path, no tagged allocation or table length changes. Estimate 0.18 h plus 0.08 h tests.

1797618928 prefix restore rejected by the standard 5 GiB snapshot limit. No 1M prefix caching. Distinguish from cold 1M served-generator validation. 1797618931 B16 expert credits 3/3 best mean 555.09 µs L5/27 vs 558.18 at 3/6, leave unchanged. 1797618980 combined --profile and --padded failed check_multi.py:273, diagnostics share scratch with padded rows. Run the checks separately.

18:38 UTC. Page issue implementation 0.018 h, host proof 0.012 h. tt.test_key_waves checks page order and point of wraparound for 1–4128 valid rows and enumerates every producer/consumer occupancy through 129 pages with a full or partial final page. 1797618990 on eeae7a4a5d protected W1 + GDP 16 active teacher lanes, comparison against 1797616852 matched all four windows bitwise. 615229440 bytes DRAM and 117137408 bytes of trace left per chip. Top-1 short/after 128/32K/agent 98.55/98.59/98.13/99.22%. Qualify full HTTP interaction.

18:40 UTC. 94111b1eaa0 two/four-page read groups ready. Recomputed 1797618990 bounds from the logits. HTTP comparison estimate 0.16 h including 16-way 32768+128. Protected W1 saves up to 24/28 of the 219 µs seen in 1797612308. Shadow GDP adds an expected 498 µs. At T128 ideal 1000/(7.270 - 0.188 - 0.498) = 152 tokens/s/user. Dry run selected the intended 24 layers, BF16 KV, 526336 slots before guards, 192 MB trace and 4096 chunk.

1797619104 16 exact checks, early readiness 28.56→29.00 µs/query at P811008. Leave off.

### W1 grouping and prefix reuse

18:41 UTC. W1 BFP8_B shares one exponent per 16 adjacent neurons. Sorting each TP shard by W1 scale may avoid saturating small neurons beside outliers. Apply the same permutation to the columns of W2, preserving which chip contributes each output and the original nonlinearity. No extra operations at runtime. With GDP shadow V and unprotected W1 the p95 KL of 0.011289 was too high on agent text. Restoring all four protected layers to BFP8_B could save ~31 µs B1 based on 1797612308. Estimate 0.15 h CPU study. Measure residuals on unmodified short references, and use only weight statistics to choose permutations.

The interval for 1797597639 includes 65/67 continued prompts. A 100-task projection with B8 and 32 snapshots yielded 37–62 misses over three simulations without retirement vs 0 with it. Estimate saving 61–93 s. Measure with a separate, fixed-geometry diagnostic adapter, preserving ordinary launcher restrictions. See serving/validation.md. Estimate 0.20 h preparation and 0.2 h for served checks. An overlapping file publication after staging interrupted a commit hook (0 API errors). Include the coordinated changes together.

18:44 UTC. W1 comparison 0.05 h CPU implementation and first test. For each layer, measured the squared relative residual error, including the original residual update, then summed over all 28. Sum 8.82122e-5 vs 5.19090e-5 for four protected layers. Sorting by W1 L2 norm / max / (norm² × W2 norm) / (norm ÷ W2 norm) yielded 91.17/96.34/92.62/92.31% of the unsorted error, respectively. Norm-only full-model fp32 comparison started. Estimate 0.08 h to test selecting one smaller exponent when its error after saturating to ±127 is lower, for the same 31 µs ceiling. Only input blocks with maximum in [128,~132] in the finer scale can benefit appreciably, each such block saving up to 75% noise power. Keep both prompt and decode copies consistent.

1797619392. Summing in triplets or reserving three tiles ahead had little effect. Mean phases-2 L5/27 times over four configurations stayed in 9.63–9.67 ms. Leave both off. 1797619220 P811008 key masks 26.40 µs/query with 24 exact checks. See tt/dsa/prefill/MULTICAST.md. Combining stripes and masks with split, aligned loading estimated 0.08 h and 4 µs/query versus 27.76. Retest C1048576 xor mapping with key-network 4 to lower the 194 µs reader maximum toward the 113 µs opposite network, upper bound 648 µs for eight DSA layers (estimate 0.06 h).

18:47 UTC. d9828fa47a8. Per-block exponent study 0.03 h, summed errors fell to 99.37% alone and 90.61% with norm sorting. Every rounded matrix was unchanged by BF16 conversion and another BFP8_B encode. Drop the exponent change. CPU full-model (134.41 s excluding score, 482 positions, only W1 reduced) norm order mean/p95 KL 0.001253/0.002182 with 98.96% agreement vs 0.001696/0.002619 and 99.17% for original order. This larger drop than predicted by isolated residuals warrants a device comparison before settling on how many layers to protect. Retain four in the candidate until validated.

Serving import audit and direct checks 0.06 h est. Upstream defaults to spawn on this host, explicit fork could inherit stale W1 flags when the CLI changed them. Refresh the launcher's CPU dispatch constants if needed. Share precision setup and checks between the direct generator comparator and HTTP. No speed claim. A real CPU fork and CLI checks across 0/1/2, including from another directory, passed. 181 host unit checks and 7 image checks passed.

18:48 UTC. Direct and fork consistency c04d44ea698 implementation and tests 0.05 h. Whole-model norm sort device estimate 0.10 h, potential 31 µs per sampled step. Reorder within each TP shard before conversion to device tiles, use identical W1 values across prefill and decode, compare via serving.accuracy. CPU original-order study does not capture the change to W2 reduction order. Trial-only.

18:49 UTC. ecb24fd1631 enables the norm trial, implementation 0.015 h. HTTP 1797619490 127b6b315d dual split weights + shadow GDP + mixed packing, 12 ms coalescing, BF16 shared W1. B1/B16 cold 128×128 TTFT 67.26/301.22 ms, sampled step 6.887/21.893 ms and 135.90/664.10 output tokens/s including TTFT. All seven packed and comparison pairs exact including a fragmented seeded fallback, no host draws. Retest with the selected W1.

### Gate and latent input pipeline

Estimate 0.13 h. In 1797619392 L5 gate routing completes by 1700 µs, last group published 1790. Each 32-row projection needs 96 tiles. At 1.35 GHz the HiFi4 matmul floor is 583 µs for the 128 outputs on each worker. Tiler reads across 16 sources to 16 gate and 24 latent readers on opposite networks need at least 583 and 874 µs respectively at 32 B/cycle. The 1.7 ms path includes waiting for the last of four 24-tile K pieces, packing, writing 32 rows and acknowledging before starting the next input. Use one full 96-tile CB27 turn for the next row while waiting to drain CB28. Test the two projections independently. Estimate hiding ~2 µs per output tile or 256 µs per MoE layer, ~57 ms over a 32K prompt if exposed. Neither panel input release nor accumulation order changes. Previously the early-pieces path was only available without split weights and dedicated gate readers.

18:51 UTC. Ring proof and implementation 0.03 h. check_projection_lead.py verified 513920 ordering pairs in 28 combinations, covering 512, 513, 2047, 2048, 2049, 4095 and 4096 rows, 16 independent tilers and all 40 input streams. Delaying the reader acknowledgements by an extra wrap in the negative control failed as intended. Only the data mover running the projection requests an early read. Gating uses the weight RISC, latent uses the output RISC.

1797619741 L2 GDP 4096 shadow V. Bits 58/59 together 3944.536 µs vs baseline 4015.763 and individually 3975.518/3951.654, same states for each recorded piece. Estimate 2.28 ms gain across the 32 GDP layers before interaction with other stages.

### B16 selected KV and score pipeline

18:52 UTC. Estimate 0.17 h. In 1797584476 B16 heads_bins 32768, medians in µs were 62.63 inputs, 89.55 scan, 36.52 select, 21.96 QK and 28.04 AV. AV includes 9.24 waiting for all score rows. The 4 × 2048 × 1024 B selected K/V entries per chip take 16.384 µs at peak. Double buffering CB21 can hide conversion behind subsequent 32-entry gathers. Starting QK per stripe and scattering each score stripe independently can hide three of four dot products and three of four logit scatters. The median ceiling is 21.96 − 16.38 + ¾ × 9.24 = 12.51 µs/layer, ~100 µs per 16-user step. First compare equal-layout controls, exact caches and residuals, inactive rows included.

1797619802 B16 single-plane input groups four-pass 22.969/24.126 ms sampled at C4096/32768. Versus 22.979/24.092 in 1797614676 this alone does not help. Two-pass comparison pending. 1797619924 --pilot-bins JIT aborted at sfpi_classes.h:118 on an SFPU spill. The board wrapper automatically reset four chips after the unclean exit. Diagnose in isolation.

18:54 UTC. KV and logit pipeline implementation 0.024 h. One control bit adds 32 KiB per active worker, one issues QK after each K/V stripe while holding all four for PV, one sends each logit stripe as soon as QK produces it and retains all four sources through the write barrier. Last QK time includes any earlier send work. No comparison thresholds changed. 1797619924 failed because the four helper functions returned SFPU vectors across a non-inlined call. Force inline and retest. Isolated links at -Os, -O2, -O3 pass (estimate 0.08 h, actual 0.018 h).

18:56 UTC. Verified cb_wait_front cumulative waits against tt_metal/hw/inc/api/dataflow/dataflow_api.h. CPU tests covered asynchronous buffers for all eight controls plus all 2049 possible valid lengths and the inactive-row finite-softmax case (0.022 h). Earlier 1797617854 BF16 history lookahead with 13 active and three inactive users, 15 exact checks. At 8192, 0/4/8/12/16 pages took 228.857/228.325/231.930/234.559/242.318 µs. At 4096, 216.361–216.889 µs. Do not enable unless 32768 benefits. Normal operation resumed at 18:54:11 after the unclean exit.

Stage update 0.02 h estimated, 0.014 h elapsed. Reported prompt tables now include split weights and the million-token sampled run uses XOR page order. The prior checkpoints remain in 9bb2c28cf87. Recomputed the stage totals from prompt trials and cumulative profile events. 1797617933 saves 0.277 s vs 1797614392 at T32768. Both used BF16 KV.

### Cold long-prompt projection

18:57 UTC. Estimate 0.09 h for a replay-based bound on T1048576. 1797600720 recorded 64 intervals of 16384 positions. Preserve its actual position-dependent DSA costs. Two matched eight-layer replays at P262144 and P811008 anchor the possible saving from newer search schedules. Use ratios of elapsed time on the same inputs, holding the speedup constant above the higher point and assuming none below the multicast threshold. Also compute absolute-difference estimates. Neither estimate includes unmeasured improvements from yet-to-be-tested flags. Scale the other stages from matched shorter-prefix T32768 measurements where chunk sizes differ. Compare to the full measured job when ready. Host controls in report_scan.py reject combining different prefixes as one timing comparison. Use independent pairs.

18:59 UTC. estimate_prompt.py 0.04 h. Replays 1797603917→1797609938 at P262144 averaged 19.59→18.15 µs/query, and 1797605044→1797617615 at P811008 45.39→24.11. Both compact. The latter includes the striped tail. For 4096-row chunks the ratio and absolute-change models predict DSA 179.61 or 169.75 s, MoE 70.90, GDP 33.25, dense 4.16 and embedding 0.56, total after residual 282.15 or 272.29 s. Forecast only. The new startup-sharing flag handled 76.3 million mock deliveries, see tt/dsa/prefill/MULTICAST.md. Limit compiler-dependent unsigned comparisons to the variant with nonzero width.

1797620266 B1 compact C1048576, layer 5 standalone on shuffled pages, 8 exact KV and index comparisons. NoC key mappings 0/1/2/3/4/5/6/7 timed 432.03/423.85/383.58/399.43/373.09/394.15/369.92/395.67 µs. Network 6 saves 62.10 µs. Test together with the XOR page permutation before adopting.

19:01 UTC. Budget 0.12 h for matching generator benchmarks to the server launcher. A shell environment is not recorded in the existing command ledger and has to match multiple precision settings. Route the same model arguments through launch.options and launch.command, exporting the resulting environment before importing the generator, and log the resolved options. Limit the driver to cold full-model benchmark, route and teacher checks with the real checkpoint. Keep the dedicated session tests with their explicit prefix protocols. No runtime change. Before the next 1M job, estimate free memory from measured 1797617933 (4727777280 bytes after capture with 589824 BF16 KV slots). Subtract 4697948160 bytes for 458784 more slots. Lower B1 trace reservation by 96 MB and recover ~111 MB of smaller per-lane states. For 31 GDP projections replacing 160 BF16 columns by 120 BFP8_B and 64 BF16 columns including copies recovers ~196 MB. Add 80 MB for 24 native shared W1 arrays. Estimated margin ~350 MB/chip before variation in large-table, staging, alignment and fragmentation. Require an actual warmup.

19:03 UTC. serving.offline 0.035 h with three CPU-only plan checks covering all supported measurements, incompatible flags and the 96 MB million-token launch. The launcher writes offline.json in the run directory. The optional striped tail changes only long-context prefill, keeping physical tables and warmup aligned. Plan BF16 parity over six windows including two adjacent to the active boundary, estimate 0.08 h. Single-layer network gain 1797620266 partially transfers to full model. 1797620395 shuffled at capacity 1M and network 4, forward 9.8034 ms sampled 9.8271 ms (64.47/64.31%), all 22400 router IDs identical. Saves 637 µs vs ordinal, 49 µs slower than XOR mapping alone. Test combination. 1797620340 at L2 4096 with shadow GDP, base / bit 36 / bits 58 and 59 / all three 3990.1/3899.0/3970.9/3891.3 µs, all exact.

### B16 expert K loop

19:05 UTC. Estimate 0.45 h to first proof. In 1797610541 the split expert path at L5/27 took 561.56/553.82 µs. Replacing W2 by one K step saves 40.95/38.90 µs and both projections by one K saves 87.44/106.37 µs. With W2 at 32 K tiles per plane and two fidelity phases the issue floor for 64 tiles at eight cycles each is 0.379 µs/worker per expert, 60.7 µs for 160 contributions, vs a measured 36 µs per 20 late contributions including stalls in 1797616424. Test whole-stripe issue on each projection independently. Expect up to 20 µs/layer from W2 if removing per-tile RISC work cuts issue by 15%. Keep exact two-phase math and use only the contiguous activation and weight streams from Blackhole's experimental custom_mm unpacker. Its math counterpart is LoFi and failed precision early in the run. The full-tile row MOP also excludes these one-row activations.

1797620557 compact striped 2048 windows passed at P0/196608/261923/262144/811008/1046528, 2.23/15.69/17.33/17.25/26.18/29.86 µs per query. 1797620646 verified all 78920024064 split-cache bytes through layer 66. Estimate 0.27 h total device for the queued 4096 BF16 million-token cold run including synchronized breakdown, compare to 395.86 s prior compact and 272–282 s forecast.

### Tiled shared expert intermediate

19:10 UTC. Analysis 0.025 h expected, 0.023 h elapsed. 1797617535 L5/27 at T4096 shows a shared W2 completion time of 5395/5400 µs or about 4920 with prefetch. The shared path releases 256-row reductions at ~245 µs per panel until stalled for the routed sums, which finish around 9 ms without the extra lane. Further savings may be hidden until the fourth lane advances that dependency. Each 16-worker W1 and W2 product has a 192 × 128 × 64 / 1350 = 1165 µs FPU floor per worker vs ~2020 µs and ~1360 µs with overlapping reads. W1 packs 2 tiles/worker each 32 rows and writes 32 fragments of 128 bytes. W2 reads 32 complete pages per worker and tilizes 4096 tiles/worker. Keep the existing interleaved 2048-byte pages and the global W1 release fence. Write two tiles directly, and let W2 read into the released 96-tile panel buffer with no tilization. Can remove at most ~195 µs of W2 time alone. Expect W1 plus W2 release 120–240 µs earlier but <50 µs exposed without a faster routed path. Estimate 0.15 h implementation and host checks, 0.06 h device.

19:12 UTC. Tiled hidden implementation and host mapping check 0.04 h. CB31 reuses the 96-tile W1 panel space with independent counters during W2. Every W1 producer has written and drained its outputs before any W2 read starts. The next expansion depends on W2 and uses the original CB27. The host check recovered all 100663296 elements, including duplicate reads, for 16 consumers at 2048 and 4096 rows and verified single-writer pages. Added --tiled-hidden 0 1 to pair the two layouts.

19:13 UTC. Shared W2 and fabric overlap estimate 0.14 h plus 0.05 h device. On 1797617535 L5 with VC one and prefetch, W2 ends 4920 µs but the first sum is ready 4319 µs. First 128 received by 5132 µs, 16-panel average ~245 µs per 256 rows where sums are ready. One link worker issues 128 × 8192 × 3 bytes over that interval (local delivery plus both directions), injection bound 72.82 µs at 43.2 GB/s. The complete path includes the cross-rank heartbeats and consumer backpressure. The receive ring holds 256 rows, so earlier W2 publication on the same workers can advance at most two panels before the expansion begins. Reuse the existing four-block counter from the separate W2 worker variant. Expect ~120 µs earlier first normalization, 0–100 µs exposed. Separately, batch local completion writes and CB release in the sender, amortizing up to 96 local barriers per 256 rows at batch four. Even 0.1 µs of exposed time per barrier would be ~154 µs/layer if sustained. Keep both switches diagnostic until tested against the exact arithmetic and two-link credit protocol.

19:15 UTC. Implementation plus host checks 0.024 h. No burst crosses a heartbeat, ring end, pull batch or 128-row window in 55296 sender rows at 2048/4096. In 1000 randomly staggered completion orders all 256000 quarter-ready tests matched the slowest producer. The puller already understands the four-byte counter used by split-shared mode 2. That mode uses different workers, so this test adds an independent W2 flag to preserve the single-worker sequence of W1, W2 and expansion.

1797621090 B16 L5 at C32768 prefetch 0/4/8/12/16 keys, 311.793/306.625/304.100/308.254/315.658 µs, best gain 7.69 µs. At 4096 215.194/214.863/215.351/216.577/215.131 µs. Matched KV checks. 1797621161 dual BF16 million KV profile with 4096-row prompts, one user, 96 MB trace reservation, 318892032 bytes free per chip and 39772160 trace bytes free after warmup. Mean/p95 KL over short, suffix, long_32768 and agent_33811 were .001816/.005437, .001103/.004095, .002937/.006580, .001770/.007231. No shadow V or W1 compression in this control. Million-position fp32 comparison pending.

### Reuse-row MOP for prompt experts

19:16 UTC. Estimate 0.20 h engineering and CPU checks, 0.06 h device. On 1797617535 with two phases and VC one, the 3 lanes take ~7.2 ms after planning to finish ~510 groups each, about 14.1 µs/group. Each worker receives a 32-row activation panel and 192 transposed tiles (96 per plane). At 32 cycles each the math floor is 4.55 µs/group, and aggregate cold weight floor is 2.688 µs × ~1530 groups = 4.11 ms. Reuse activations across all four W1 or three W2 outputs in a single MOP per K. This reduces activation unpacks and unpack-context releases from 192 to 48 or 64, without any change to weight format or K order. Removing even three exposed cycles per tile buys 0.43 µs/group, ~218 µs on routed scatter. Estimate 0–130 µs exposed with shared W2 prefetch. The full-tile only row MOP requires DEST reset to the current tile base during the skip to fidelity phase 2. Reset the weight stride separately for each plane.

1797621272 moved the final local ranking of the busy DSA shard to the reducers and matched all eight captured 811008-prefix results. The scan took 15.30 vs 16.30 and end of index 17.40 vs 18.04 µs/query. Whole attention was 24.146 vs 24.110 (1797617615). Leave off pending a repeat with the faster scan.

19:17 UTC. Dual row prototype 0.024 h through host check. All four weight traversals reproduce the 96 original addresses and per-output accumulation order. All strides fit the hardware field. Test W2, W1 and both on full real T4096 layers including the four-phase inherited-VC control. 1797621339 BF16 W1 schedule 2276528135 C4096/32768 sampled 7.3391/7.6230 ms with 22400 identical route IDs vs its control. At C32768 forward 7.5343 ms, 71.913%, sampled 71.075%.

### Concurrent cold attention

19:18 UTC. B1 1797621427 native W1 with wide retain 6 and MoE retain 5 at C4096/32768 measured 7.0739/7.2944 ms sampled (72.69/72.07%), 146/113 µs faster than the 1797612308 checkpoint, matching its own route control. Test with protected W1 and V. Status tracks the latest measured point including non-defaults.

Bound and design 0.05 h estimated, 0.029 h elapsed. B16 HTTP 1797619490 averaged 301 ms TTFT on 128 tokens with segmented GDP. The short-prompt path still invokes 16 DSA projection pairs and 16 readouts per group. 1797617933 measured 3.18 ms DSA and 0.53 ms readout across one short prompt. Thus up to 50.9 ms and 8.5 ms per group. A T512 DSA call costing 2.23 µs/row (1797620557 T2048 over four independent 512-row windows) would put DSA at 36.5 ms. Estimate ~14 ms saved, plus trace space from 96 fewer DSA triplets. Start with attention for 0.35 h engineering and 0.1 h device validation. Preserve the BF16 KV tables, start position zero and 128-position ownership. Avoid writing padded tokens even when they share a page with live ones. The readout is next with ~7.9 ms ceiling.

19:23 UTC. Prototype and CPU checks 0.042 h. Packed cold DSA reuses the full 512-row projection pair. Each eight-query worker receives an independent local valid count and loads at most four 32-token page IDs for attention. The cache population pass normalizes all physical rows and stores valid rows only. Avoid concurrent writes even at warmup by assigning distinct active pages. A C++ ASan and UBSan check exercised 33024 queries and 1543936 keys across every segment length, including grouped causal masks, shuffled physical addresses, empty segments, and the last position at 128. CPU suite 187 plus 7 image checks passed. Device check requires bit-identical snapshots against serial, including the partial and ragged groups.

19:23 UTC. Packed readout estimate 0.14 h host, 0.07 h device. Based on the serial readout bound above, target ~7.7 ms at 16 users (one B16 head costs 0.605 ms in 1797614676). Give the existing parallel readout workers the metadata of each user's last row. Stream each vocabulary stripe once for the whole group and scatter to the existing independent logit buffers. No extra gather, copy or sampling change. Test separately from grouped DSA.

1797621501 HTTP native W1 B1 128/4096/32768 TTFT 65.31/511.50/4325.56 ms and 142.08/138.46/133.92 tokens/s, no host samples or preemption. 1797621654 at C131073 1/2/4/8-page DSA bursts 196.36/201.75/204.43/204.21 µs and at C65536 177.26/178.27/177.86/178.44. Matched caches, leave single-page.

19:25 UTC. Segmented head implementation and host address checks 0.022 h. Checked all segment lengths 0..128 including dummy selection plus 458752 distinct physical output fragments across four ranks at widths 4, 8 and 16. The adapter consumes independent tensors with the old shapes, and a direct check verifies one head program and disjoint logit outputs before the serial comparisons.

1797621682 at 9d8b5b7e4a, all 32 runs exact on L5/27. T4096 3 lanes 9626/9644 µs, fourth after 384 groups 10094/10108. Despite the additional workers the last sum was ready at 8973/9118 vs 8983/9073, and final receive delayed by 481/479. With prefetch and half normalization, fourth still regressed 9568/9652→9690/9722. Keep three lanes. Half normalization alone saved 129/65 µs, below the ~32 µs per 128-row panel bound. Recheck after collective changes.

1797621848 L5 B1 DSA exact VC sweep, map 11 best at both C32768/4096, 130.749/107.176→124.472/99.983 µs. Project ~50–58 µs per step before interactions.

### Split weights at one user

19:28 UTC. Estimate 0.14 h engineering and 0.05 device. 1797621945 12c1e392b8 protected W1, shadow V, retained sums, pull keys C4096/32768 sampled 6.6688/6.8826 ms. C32768 forward 68.224%, feedback 68.190%. MoE 97.0 µs at C4096. Splitting the ten routed records saves 192 bytes per tile × (24 + 32) × 24 or more workers × 10, at least 5.04 µs/layer at peak bandwidth. At two passes, W2 consumes 640 tile pairs per worker in 10 experts. Replacing per-pair software pointer updates by a stripe unpack saves at most the exposed time over the 640 × 16 / 1350 = 7.59 µs math floor, assuming two passes with a single activation face row. At just four saved cycles per pair the projection can gain 1.90 µs, or 53 µs over 28 layers. Test full split generator and kernel independently. Require exact IDs, weights, residual and fp32 gate.

1797621868 T4096 four-row gathers cost 9780/9869 vs 9624/9645 µs on L5/27. Drop. 1797621920 first stripe modes 0/1/3/5 L5 B16 554.0/552.9/553.3/551.9 and L27 558.2/551.7/548.6/548.4. All active and padded exact, test mode 5 with stripe unpack if that wins.

19:30 UTC. Stripe prototype 0.025 h. fcb1715a15 shares a single stripe implementation, with compile-time specialization on activation geometry. 1797622039 C1048575 network 0/2/4/5, single wave 424.47/378.84/365.29/382.58 µs, two waves 425.60/381.61/379.05/382.92 and four 436.58/398.90/398.59/385.33. Keep single wave. All checks passed.

### Seeded generator and serving weights

Estimate 0.11 h plus 0.10 h device. The MoE trial CLI can request BFP8_B W1 for B1 alone, retaining rounded BF16 for larger batches. The server also provides native BFP8_B reads at B16. Resolve the standalone generator through the same launcher and verify the layout on loaded layers. Hold the benchmark's original time series, independently seeded KV plus guard and replay-step storage, and serve separately. At B16 32768 the prior L5 7.69 µs index prefetch win would save 61.5 µs over eight layers. Compare the full model and saved expert IDs.

19:31 UTC. Offline decode implementation 0.019 h. 188 CPU checks and seven image tests passed, the B16 launch plan resolves with native W1, protection, split expert layout and mixed GDP. Reserve one guard per user as in HTTP and verify the dimensions, storage and count of every split and attention layer. Keep the existing unmodified single guard for direct diagnostic commands.

### Long attention balance

19:33 UTC. 1797622135 12c1e392b8 (HTTP, protected native W1, shadow V, one plane) returned B1 128/4096/32768 TTFT 66.24/505.99/4308.31 ms and 150.43/146.88/142.13 tokens/s. B16 431.26/4404.59/37451.88 ms TTFT at 44.73/19.17/3.58 tokens/s per user including interleaved prompt steps. Full active intervals took 22.15/21.91/22.54 ms. No host decode or preemption. The 32768 result motivates scheduler work.

Bound 0.05 h estimate, 0.028 h elapsed. 1797617615 prefix 811008, mean index 18.04 µs/query, scan 16.30, of which shared 12.64. HiFi4 tiled floor 1.47 and the last shard's NoC service bound 3.36 for ~3968 shared pages. On 7/8 layers the last scan finished on shard 5. Shard 3 was also consistently late, 14.6–16.2 vs 13.4–15.1 for 0–2. Transfer 6/144 of pages above 524288 out of shard 5 and 4/144 out of shard 3 to 0–2,4 in proportions 3/3/3/1. Preserve sorted non-overlapping ranges and all pilot and cutoff conditions. At 811008 shorten the last shard by ~373 pages (0.60–1.19 µs at half to full average tail cost), keep over 122880 in that shard to reuse its five pilot samples at the 81920 cutoff. Estimate 0.15 h engineering + 0.04 h replay.

19:34 UTC. Prototype 0.017 h. C++ UBSan using common.hpp checked 3151872 shard intervals across every changed sequence length for contiguity, legal pilot reads, nonoverlap, available shared intervals, multicast pair alignment, final cutoff room and deferred score storage. Observed maximum lag 13 pages of 14. At window end 811520, shard widths 141216,141248,141248,127264,137248,123296.

### Scheduler share with simultaneous long prompts

19:36 UTC. Estimate 0.08 h replay model, 0.08 h device. In 1797622135 the first 32768-token prompt completed in 4.42 s and spent 67.88 s reaching 128 output tokens during continuous arrival of other prompts. The last waited 70.73 s for its first token and 2.66 s to finish. The TT scheduler plugin has a bounded policy, default two prompt steps then one decode. serving/interleave.py charges complete prompt service from solo TTFT and observed consecutive decode launch intervals by bucket. Baseline B16 predictions 4.35/37.07 s and 19.26/3.63 tokens/s at 4096/32768 vs 4.40/37.45 and 19.17/3.58. One prompt step to eight decode steps predicts 5.21/41.52 s, 20.00/14.64 tokens/s and elapsed 12.46/80.07 instead of 11.00/72.53 s. Test that compromise. A higher share serializes too much of the 4K batch. Plan to retain the throughput-oriented schedule unless measured progress during long prompts justifies the increased wait for new requests. CPU estimate took 0.015 h.

1797622382 983d1b067a, B1 compact KV C1048576 XOR, key network 4, matched route control. 9.2522/9.2961 ms forward/sampled, 68.31/67.99%. Sampled gain 482 µs vs 1797618726, about 60 µs per DSA layer.

### Route plan loop

19:38 UTC. 1797622523 at 215b1189c7 combined binned screening by key, local pilot, aligned loaders and shared tiles at 811008. All eight sparse layers exact. Consume dropped 6.74→3.08 µs/query, issue rose 2.17→5.84 and total host 24.11→24.23. Leave combination off.

1797621868 L5 T4096, first inputs at 315 µs, further waits 152 µs, issue and read 111 µs, record build 1207 µs or 39.8 cycles per route. Last projections released near 1706 µs and plans at 1790. At most 84 µs exposed, but the last 176 input rows alone require ~52 µs of build. Estimate 10–27 µs gain (0.28–0.76 ms per 4096 across layers). Preload five route IDs together, with an optional further gather of five independent expert entries before emitting their updates. Each row consists of distinct selected experts. Keep token and expert order unchanged. Estimate 0.1 h implementation and 0.04 h device validation.

19:39 UTC. Plan loop changes and host validation 0.022 h. Recompiled the actual route grouping section with ASan/UBSan for all five planner modes. All 104 comparisons matched the entire record array from mode 0, covering 1–4096 rows with uneven tails, repeated groups and 10–512 active experts.

1797622586 215b1189c7 short, after 128, long, agent KL mean .001800/.001027/.002792/.002420, p95 .004103/.004222/.008438/.009227 and top-1 98.13/99.44/98.96/99.22% with all W1 in BFP8_B sorted by norm, ordered GDP with V protection. Check this exact choice with full serving weight layouts. No new default from a single bucket.

19:40 UTC. 1797622720 ae76703517, B1 standalone page lookahead, control ran then an internal descriptor assertion at dsa/__init__.py:205 before the first prefetch trial. The requested all_digits selector had already lowered to the shared dual layout before validation. Preserve the exact selector and require both all_digits on input and dual, eight-query digits after lowering. All mode, tiling, block, stream and size restrictions remain. CPU check 288 mode/length/layout combinations, estimate 0.025 h, actual 0.013 h. Recheck the same scope on device.

### Native shared weights on the split expert server

19:41 UTC. 1797622586 logs confirm 28 sorted native shared W1 matrices in mode 2. This was the single-plane setup. Compare with split weights using the full launcher and the same 73728-capacity table. Estimated 0.1 h to carry the option through the server and 0.05 h device. Relative to keeping four shared projections in BF16 the 4 × 96 × 32 × 960 bytes saved give 23.04 µs/step at 512 GB/s per chip, excluding imbalances between banks. Require verified coverage and reference gates across all positions. B16 single-plane two-pass 1797622730 at 4096/32768 sampled 22.7029/23.8487 ms vs 22.969/24.126 at four passes, a gain of 266/277 µs.

19:41 UTC. Native norm-order option 0.014 h through launcher dry run. 189 CPU tests and 7 image checks passed. Sorting is local to each TP rank during load. The adapter verifies the permutation was applied on all and only the rounded layers. The ordinary defaults remain unchanged pending qualification.

### Send each lane only its own work

19:43 UTC. Estimate 0.27 h and 0.06 h device. W2 has one activation buffer for 4096 rows, blocking the next input and hiding little of the ~1.9 µs scatter. In 1797621868 L5 at two passes, up and down list reads took 11.5 and 50.9 µs for representative workers. All 48 routed workers read the same 120864 bytes, but each uses every third 68-byte record. Place each lane's records together on the planner. Send the same 33-halfword header plus up to 592 records, rounded up to 40384 bytes. This saves 80480 bytes on each worker, enough for a second 65536-byte W2 activation and 6144-byte output. Aggregate list traffic saves 3863040 bytes (44.7 µs with two 43.2 GB/s ports). Once W2 can launch one gather ahead, an upper bound on exposed savings from overlapping the final wait and scatter is ~1.25 ms over 510 groups. W1 dependency and shared expert completion constrain the expected gain to 20–180 µs. Keep the original projection and worker geometry, planner ordering and panel marks. Compare compaction alone, pipelined W2, then both gathers pipelined.

19:45 UTC. Implementation and host validation 0.026 h. C++ ASan/UBSan on the real planning loop and header offsets compared 104 inputs to the full plan, with all records and triplicated panel marks identical. Checked 5331 lane boundaries across 0..1776 groups and 21324 ring configurations. W2 publishes the next latent only after all eight W1 column reads complete. A lead of eight covers one group ahead on either side, with 10 latent and 24 W1 slots. Waiting for group g+1 cannot require an output from g+1 or later to seed the next latent. Neither compute kernel may issue a third input with two outstanding.

1797622852 d9f3a88310 repaired binned pilot linked and matched all eight proxy cases. Mean direct time 2.366 µs/query at 811008 vs 3.55 before, about 1.18 µs saved. Through index 20.921 µs/query. Test together with striping.

19:46 UTC. Evidence refresh estimate 0.05 h, elapsed 0.021 h plus the upcoming prompt-route replay, estimated 0.04 h device. report_speed.py reproduces the totals for all ten generator measurements. 1797622135 recorded active users and decode expert IDs. The prompt floor calculator still needs matching T128 and T2048 expert counts. Replay these exact prompts with the same launcher settings before generating its detailed HTTP table.

1797623013 L5 projection lead 0/1/2/3 at two passes 9628.9/9642.5/9635.3/9629.7 µs. L27 9644.5/9654.3/9658.9/9652.9. No gain, leave off. All 16 results exact.

### 16-user attention

19:48 UTC. 1797623099 B16 exact KV pipeline sweep. L5 at C32768/4096/2048 ran 312.491/214.300/189.302 µs for the control and 308.188/209.926/182.544 for all three changes, the fastest combination at all positions. The control spent a median 19.40 µs on the 4×4 histogram exchanges at 32768. Each round includes three signal exchanges after the payloads. Tag every counter with a phase bit and check receipt inside the existing sum, extending the B1 8×8 exchange to the four independent 4×4 groups. The 64 partial counts need 48 cycles per worker to receive at least 3×64 words at four per cycle, and at least 96 adds per phase over the two reductions. At seven rounds even one word/cycle and one add/cycle is ~1.50 µs before handshaking, inbox polling, L1 and routing overhead. The B1 tag measurements suggest 6–10 µs/layer recoverable. Estimate 0.18 h development, 0.06 h on device. Only use the single-wave, 16-user heads_bins geometry under its count bound.

1797623200 direct multicast consumption 29.418 µs/query on the eight replayed 811008 prefixes. At 6.792 µs before the shared interval and 14.694 µs through the shared interval, behind striped and early-stream. Keep off.

19:51 UTC. B16 phase tags implemented in 0.05 h. The initial CPU proof loop failed to reset the test tag between seeds. Restarting each matrix at its round's own tag verified all 264 count arrays, including 131072 identical digits and the post-round clear. 189 host and 7 image tests pass. Keep disabled pending exact replay.

1797623321 both row MOPs verified against the 512-row control, 2.277/2.805/2.805/3.548/4.667 µs/query at prefixes 0/2027/2048/12288/28672. 1797623260 share-startup exact. Saves 0.32 µs/query startup but costs ~0.82 on the whole operation. Leave off. 1797623365 verified BF16 4096-row striped-tail including 1044480. Measured 2.949/12.334/14.118/14.131/23.613 µs at P0/196608/261923/262144/811008. 1797623515 has started uninterrupted million prefill.

19:52 UTC. B16 ordered score ingestion estimate 0.19 h development and 0.05 h device. In 1797623099 89.46 µs in score ingestion at C32768 vs a 32.77 µs chip floor for four 128-wide BF16 index streams. 2048 scores per worker × 12 saved integer instructions / 1350 MHz is 18.2 µs, partially overlapped by compute and key transfer. Try the B1 ordered digit table on B16 with explicit two-bit lane and absolute position, then reconstruct those two fields only on first-pass survivors. Expect 0–10 µs exposed. The initial table needs 2048 stores in unused space. Prepare before Q/K production finishes.

19:53 UTC. Both lookup modes tested with ASan and UBSan on 524288 random and signed-zero scores each, all ordered keys, bins and explicit positions exact. Both endpoints of every worker lane at all counts 2049–131072 reconstructed, elapsed 0.021 h. 1797623496 dual split L61 output relative error 0.00130, exact route, final routed output relative error 0.00506. 1797623365 P1044480 27.258 µs/query.

1797623515 failed in 0.018 h during adapter initialization before prompt dispatch. The launch plan requests on-device first-token sampling. The offline helper hardcoded its warmup capability to false even when the adapter advertised true. Use the advertised capability for warmup, as the plugin does. Preserve the sampler assertion, return full logits to the offline measurement without passing sampling parameters. Estimated 0.04 h fix, actual 0.005 h, 0.27 h device retry.

19:54 UTC. 1797623581 whole-stripe unpack L5/L27 at B16 took 553.007/550.820 µs control, 514.782/512.350 W2, 562.915/553.960 W1, 500.352/482.366 both. Exact rank outputs, IDs and weights. Removing per-tile unpack work in both projections saves 52.655/68.454 µs, more than projected for W2 alone, and the gain depends on both. The 28-layer estimate is 1.70 ms/step. Launcher integration and host tests 0.09 h estimated, device checks 0.09 h including B2/4/8. Keep B1 unchanged until measured. Also expose the independent packed DSA and output projection controls to isolate cold HTTP effects. Use conditional flags with no dtype or phase change.

19:55 UTC. 0.020 h for launcher changes. The initial negative launch test inherited automatic 16-way packing. Explicitly disable packing and split mode for the rejection cases. 190 CPU checks and 7 image checks pass. 1797623598, two-phase control / tiled / shared ahead / both 9633.8 / 9533.7 / 9600.2 / 9610.5 µs L5 and 9664.8 / 9643.1 / 9681.9 / 9707.7 L27. Only tiled wins on both. Upper bound 22 ms on T32768. Combine with a faster routed path before measuring the entire prompt again.

1797623687 L5/L27 T4096 shared W2 quarters and publish groups (two phases, in loop order) 9638.8/9585.0/9545.6/9551.4 and 9657.2/9622.2/9636.1/9626.2 µs. No change over 1%. Keep for the stacked test.

### Decoder launch schedules

19:57 UTC. Estimate 0.12 h engineering, 0.12 h device. For a direct seeded and HTTP comparison use one overlap-decode option with identical weight settings in both. B1 retain modes 6/5 (1797621427, 113–146 µs benefit) plus nearby value readers with depth 10 on protected GDP (1797619380 69.107 µs vs 76.281 µs in 1797611822, upper bound 0.222 ms over 31 layers). At B16 only, pair the two GDP solves with early W2 and state channel 5 at depth 6. The protected layers currently default to 0, vs the verified 97 in 1797609752, about 8 µs/layer vs 32. Use KV pipeline 7 and prefetch eight index pages only for heads_bins. 1797623099/1797621090 put the combined attention bound near 96 µs. Keep other decode geometries and all prompt kernels unchanged. Estimate 0.1–0.3 ms B1, 0.25–0.5 ms B16 excluding the unpacker.

19:58 UTC. Implementation 0.012 h. 191 host checks and 7 image tests passed. 1797623774 whole-row MOP at two phases, L5/L27 T4096 control 9634.8/9663.6, W2 9621.3/9645.9, W1 9659.6/9668.0, both 9648.4/9655.9 µs. Only W2 consistently positive, 0.16%. 1797623833 compact KV 1M L5 ordinal, 1/2/4/8 KiB bursts 428.510/426.905/427.201/435.105 µs. Storage permutation cannot justify a 0.4% layer win at most (0.14% step). Keep the existing page order.

19:59 UTC. 1797623774 two-phase T4096 MOP variants measured only 13–18 µs improvement with W2 at L5 and L27. Both projections together cost 13.6 and saved 7.7 µs. No general gain.

SWE snapshot pressure study, launcher estimate 0.06 h with 0.12 h device. The simulated 8-user queue with 32 snapshots predicts 51 s lost to recomputation over 6484 s on the recent trajectory pair, up to 732 s over 8268 s in a longer-tail simulation. Keep all restore pins. When the cache needs a victim, prefer an unpinned snapshot already used for a later turn, then fall back to LRU. Compare exact overlap and completions on an 80-row warm/cold replay with 184320 tokens to restore. This opt-in is distinct from retiring a single-reader snapshot before its final read.

20:00 UTC. Launcher plus test integration elapsed 0.021 h. 197 host tests and 7 image tests pass including pin contention, generation incompatibility and eviction order. B8 xarray replay dry-run confirmed 80 warm and cold rows, 184320 expected restores, launch with 524288 logical slots, 32 snapshots, 4096-token chunk, 1024 and 4096 prompt traces. See [trajectory simulation details](serving/validation.md). Select combined schedule for the first pressure test. Final comparison will pin the deployment settings on both sides.

20:01 UTC. Prompt DSA ring, estimate 0.42 h engineering and 0.08 h replay, 0.27 h engineering actual. At P811008 across eight captures in 1797622523 the exposed ordinary index stream takes up to 11.5 µs/query vs 7.2 in the striped last shard. Larger groups can amortize the multicast acknowledgement over six pages and replace a local copy with pretilized data. The pilot and final stripe remain independent. Expect 1.5–3.4 µs saved/query. [CPU checks and liveness bounds](tt/dsa/prefill/MULTICAST.md) include 33 million checked transfers. Compare three-pair slots first with all other flags unchanged, then combined with handoff and the binned pilot.

20:03 UTC. 1797623867 segmented attention packed groups 98, zero differences. At 16×128 284.22 ms vs 535.38 for width four and 977.58 unpacked. B16 projection of final states remains independent.

### Run W1 activation on the pack thread

Estimate 0.18 h plus 0.05 h device. In 1797621868 L5 two-phase dual weights W1 waited 10.07 µs/group for math with a 4.55 µs matmul floor, while W2 waited 0.53 µs exposed and spent 6.43 µs reordering inputs. The accurate tanh activation after each group touches four 32×32 tiles, 128 SFPU vectors, with about 40 instructions per vector or 3.79 µs at one/cycle. The W1 duration over the FPU bound is 2.79 ms over 505 groups. At 2.06 GB in routed weights the DRAM floor already consumes 4.02 ms. The previous no-activation probe and shared path limit likely net gain to 0.1–0.3 ms per layer. The Gemma4 compute_moe_compute kernel and DeepSeek V3 B1 dram_streaming_experts_matmul both use the pack thread's configuration wait and destination half to apply SFPU while math processes the other half. Use this pattern with the unchanged FP32 operation and four tiles, then wait for SFPU before packing. No changes to W2 or decode.

20:04 UTC. PACK activation preparation 0.016 h. Require a half destination, 32 rows, four columns, FP32 and the two-pass exact dual matmul. Variant 1 initializes tanh on every W1 group. Variant 2 retains tanh constants after first use because math no longer uses the SFPU between groups. Compare both with the two-phase baseline and the original four-phase control on each layer. 1797624131 packed final projection independently passed all 98 group comparisons. Width 16 at 16×128 median 292.41 ms vs width four 532.84 ms and unpacked 974.03 ms.

20:06 UTC. 1797624300 VC11 against 1797621427, C4096/32768 feedback 7.033/7.230 ms, saves 41/64 µs with 44800/44800 exact route IDs. Native layout only. 1797624278 first stripe repeat L5/L27 at B16, 554.17/553.22 control, 552.47/551.42 mode 1, 554.62/549.66 mode 3 and 554.03/551.17 mode 5. Less than 3 µs/layer on both, lower priority than stripe unpack.

Paired generator comparisons, 0.18 h implementation estimate. C32768 native took 67 s including 45.7 s to reach layer 71, several minutes with a cold filesystem cache. Retaining the same weights and scratch across five memory schedules should avoid at least three minutes of repeated cold starts. Reseed KV for every pass, recapture after binding each changed program, compare all expert IDs, final sampled tokens and last logits from every rank for both forward and feedback. Recheck the selected schedule separately before release. BF16 C1M study estimate 0.10 h device. At best recover the 86 µs/layer page locality benefit seen on compact with VC placement and another ~8 µs/layer from projection VC11. Also check both pull policies. B16 comparison estimate 0.08 h device.

20:08 UTC. 1797624368 protected W1, split experts, shadow V and retained residuals. B1 sampled C4096/32768 6.6339/6.8396 ms vs 6.6688/6.8826 in 1797621945. DRAM floor fell 161 µs, saving 35/43 µs (22/27% exposed). 1797624442 stripe unpack control/W2/W1/both on L5 157.40/154.55/157.07/153.28, L27 157.87/154.25/156.97/153.69 and L45 164.77/162.33/165.37/161.08 µs. Expect at most 0.115 ms/step B1 further saving. Decoder paired-run implementation 0.034 h, all 199 host and 7 image tests passed. The checks include mutated and missing tensors, rank-count mismatches and restoring all overrides. Run first on a B1 single-user split layout with five controls including VC11.

20:09 UTC. Estimate 0.04 h engineering and 0.06 h on device. 1797620340 protected GDP rolling W2 saved 91 µs per T4096 layer alone, 80 µs with fused residual gains. In 1797619741 half-decay with folded convolution and gains saves 71 µs. W2 overlaps prepare, so expect 80–150 µs per affected layer or 20–37 ms at T32768. Check combinations 36, 36+62, 36+62+58+59, 62+58+59, each with no-change control, ordered 128-row state and history and fp32 residual, L2. Include per-stage timestamps. Only change T4096 if it wins.

20:10 UTC. Combining the mode bits and checking attribution took 0.011 h. report_speed.py reproduced 1797624368 and 1797624473. The latter, split expert weights plus protected shared W1 and shadow V at B16, feedback at C4096/32768 had 117.89/120.79 experts, 22.6430/23.5525 ms and 56.94/57.62% DRAM utilization. MoE alone took 15.8409/16.1035 ms against a 10.1116/10.3298 floor, more headroom than the input-group layout. The batched unpack change targets this gap.

1797624565 at 40490d6d09 L5-70 compact P811008, balancing final shard 22.331 µs/query vs 24.228 in 1797622523, end of index 16.496 vs 17.697. Keep for BF16 comparison. This is a bound from eight short captures.

20:11 UTC. Estimate 0.19 h development and 0.07 h device. In batched decode the W1 publisher waits for each 64-byte result to arrive at a remote row before releasing the next score. At 16×10 terms and 0.08–0.15 µs per write/barrier, up to 13–24 µs could be exposed. Send the next score as soon as the previous packed result is visible, when its mailbox has been consumed. Independently move row activation to the pack thread (four SFPU vectors per expert at about 40 cycles each, 19 µs times 160) while math advances. Use the same mailbox per worker for the score, the same tanh parameters, and one tile per gated contribution. Optionally flush writes but wait for acknowledgements only on the final expert of each row. Expect 4–18 µs if there is otherwise time to overlap after stripe unpack. Test combinations with unchanged IDs, scores and exact outputs before considering the presets.

20:14 UTC. Handoff implementation and simulation 0.041 h. First host harness selected the schedule with a C++ template parameter in #if, so its target-thread assertion caught the preprocessor selecting the control. Compiled the actual source segment separately with each of the eight integer defines. Under ASan and UBSan 526336 schedule/mask combinations at B8 and B16 produced the correct gated-score sequence, no mailbox overwrite and no pending writes across rows. The hardware comparison enables stripe unpack for both matrices and tests all eight schedules against control, L5 and L27.

20:16 UTC. 1797624622 completed all eight timed groups. The final two-token flush probe failed, with 1565 records on all 28 layers for a 1023-record buffer. The counters detected the overflow and stopped parsing as intended. Neither errors nor preemptions during the measured groups. Interleaving 1 prefill to 8 decode iterations delivered 14.61 tokens/s/user with 41.83 s TTFT and 80.60 s wall time at B16 32768 compared with 3.58 and 37.45 s TTFT previously. No claim for utilization pending a complete audit. Estimate 0.03 h for the fix and 0.08 h for another sweep. Size the opt-in route tensor for all 5×16 outputs of 128 tokens even if all multi-user steps are pairs. Allow two extra steps per request. Additional cost 239.5 MB/chip vs 1192.9 MB free, no change to the write volume, counters or four-way comparison. Use one source for the device and host limit.

20:18 UTC. Route capacity fix 0.015 h through host tests, 199+7 passed. 1797624887 eliminated 85 µs from list build and release at 4096 (1825→1740 µs) but L5 total 11487.5→11550.9 and L27 9670.6→9700.2 µs for planner 2→4. Keep 2. At C32768 L5 1797624953 read-ahead 0/2/4/8/12/16 yielded 130.90/138.75/139.92/142.91/148.17/152.52 µs. Leave off. All pages and outputs verified. Scheduler model from 1797624622 projects 1 prefill to 16 decode steps at B16 4096/32768 yields 28.11/28.89 tokens/s/user, 5.86/43.1 s TTFT and 13.07/82.73 s wall. 1 to 8 projection 20.06/14.72 vs measured 20.34/14.61, 5.19/41.36 vs 5.18/41.83 s.

20:18 UTC. Estimate 0.09 h to check and integrate striped BF16 long attention. Bound from P811008 compact 1.9 µs/query balancing and BF16 1.18 µs/query pilot. If fully additive and proportional to context length, up to 16.8 s saving over 1048576 tokens with 8 DSA blocks. Confirm combined on recorded BF16. Keep unsupported window shapes on existing schedules.

20:19 UTC. Long scan plumbing through two queued device checks took 0.009 h. 1797624985 ee9f44adaa, B1 in a 16-user server with split experts, mixed GDP and all 28 shared W1 matrices sorted and in BFP8_B. Means 0.001520/0.001249/0.003041/0.002416 and p95 0.004328/0.004525/0.007585/0.011365, top-1 98.34/98.31/98.34/99.41% on short, after 128, 32768 and agent. Fails agent p95 even though 1797622586 with single-plane experts passed. Reject this combination. Recheck protected W1, restoring 4 matrices (23.04 µs DRAM floor), at 73K capacity and in BF16 million geometry with the combined overlap schedule. Estimate 0.02 h to set up, 0.09 h device for both.

20:19 UTC. Protected comparison submitted (0.006 h setup). Estimate 0.07 h to model interactive latency including arrivals with mixed-length generations. Account for the rest of each decode allowance after a shorter completion. Score prompt wait, worst stall, average completion, total elapsed and user decode speed across 128, 512 and 2048 outputs and mixed lengths. 1797624622 delivered 4.08× per-user speed at the long point for about 12% extra TTFT. Measure the next share if the gain holds for more than a single output length.

20:20 UTC. Added four CPU tests to serving/interleave.py including the case where one decode finishes during a burst. All passed. Modeling took 0.017 h. For a simultaneous burst of 16 requests cycling through 128, 512 and 2048 outputs at 32768, 2:1, 1:8, 1:16 and 1:32 give mean completions 84.70/74.93/74.09/75.46 s, TTFT 37.10/42.55/47.49/55.31 s, 17.80/26.15/31.84/42.03 tokens/s/user and maximum gap 1.10/0.55/0.55/0.55 s. At 4096 completions are 23.56/24.08/24.04/24.17 s. At arrival spacing 250 ms 1:16 predicts completion times 72.21 s and 22.16 s. Compare that schedule on control and combined server. Expected gain from stripe unpack at full B16 at most 28 × 68 µs ~1.90 ms, pack projections bound 0.43 s at 16×128. Estimate 0.02 h setup and 0.17 h device, plus queueing.

Reference replay 7337.28 s (~2.04 CPU hours on a single idle thread) against 8 threads for the 33280-token reference check on long_32768. KL mean 0.00001797 and p95 0.00005349, 480/482 first choices equal. Two top-two order changes. See reference/notes.md for method.

20:21 UTC. Interleave dry run, flags and setup 0.007 h, two scheduled HTTP runs. L5 and L27 prompt 4096 at 1797625119, two-phase control 9648/9683 µs, lane-local plans 9929/10032, lag W2 9944/10041, lag both 9808/9873. Exact snapshots. Planner build time rose from 1398/1399 µs to 1870/1871, about 420 cycles per new group. Only 2–19 µs needed for copying 40 KiB locally per worker. Hypothesis: repeated division and modulo to map sorted group to lane costly on the planner. Step offsets by a rolling cursor across three lanes. Combine with planner 4 (810 µs in isolation). Bound removing 472 µs of build could save 280–310 µs per layer after lag overhead, or 63–70 ms/32K. Estimate 0.07 h engineering, 0.04 h device.

20:22 UTC. Implemented incremental per-lane cursor (0.009 h). Original C++ grouping loop compiled with ASan/UBSan, 104 paired plans matched all records in planner modes 2,3,4 with the cursor and standard addressing. Hardware comparison uses both original mode 2 and mode 4 (five IDs and counters per fetch).

HTTP reconstruction estimate 0.02 h plus 0.026 h device replay. 1797625205 (d2677dbf87) verified the six route unions from repeated HTTP prompt hashes under the same weight settings. Baseline for interleave and packing tests follows.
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

20:22 UTC. HTTP report 0.006 h, 0/2353 host-sampled timed steps. The larger shared W1 precision trial will use its own route replay. 1797625300 B16 attention histogram 1 vs 0 saved 3.001 µs at 32768 and 2.305 at 4096. Maximum gain across 8 blocks 24.0 µs, about 0.1%. B1 GDP tail design estimate 0.22 h. With split experts and BFP8 W1 protections 1797624368 B1 C32768 GDP 2.2499 ms vs a 1.3560 DRAM floor, exposing 0.894 ms of the 2.308 ms step gap. Focus on the ~26 µs after W1 reaches 43 µs in L70 of 1797619380.

20:25 UTC. GDP trial 0.041 h through host simulation. Removing two intermediate pack–unpack barriers could save 0.2–0.8 µs of the 12.444 µs serial readout. Keep matmul source lifetimes and validate full-state byte agreement on device. See tt/gdp/notes.md.

20:26 UTC. 1797617933 T4096 split experts took 274.08 ms vs an FPU floor of 42.71 ms with real routing. L5/27 in 1797617535 gained 198/166 µs with 256 slot reuse and W2 prefetch. At 28 layers and eight 4096-row windows the projection is 41 ms at 32K, plus at most ~80 µs/layer from publish and planner changes. Estimate 0.12 h to replay the same inputs and allocations on all 28 layers of a full launch with exact four-rank comparison, 0.06 h device. Measure a control before and after to expose drift. Retain only with integrated speed.

20:27 UTC. T4096 isolated comparison took 0.015 h to prepare through three host tests. Each of 28 E layers keeps both of its live input residuals unchanged, repeats each candidate three times after warmup and checks every output bit on all ranks. Reverse candidate order when layer index modulo four is 2 or 3. The check catches a signed-zero difference and a missing rank, and releases the temporary trace on failure. Final logits must match uninterrupted replay.

20:28 UTC. 1M latency curve, estimate 0.06 h to analyze the entire slope. Separate the first short attention windows, compare eight 131072-position bands with previous 1797600720, and use the measured DSA stage times and corresponding FPU floors to estimate savings from shaving 10% off position-dependent costs.

20:29 UTC. Cold 1797625358 at aceda326b5 completed T1048576 in 259.859397 s or 4035.17 tokens/s. At 27.726562 s useful FPU floor this gives 10.670%, 34.36% less time than 1797600720. Through profile collection, report_curve.py 0.013 h. First 131072 positions wall 23.32 vs 29.02 s, final 131072 38.34 vs 61.19. Preserve 1M sweeps with server weights as standalone measurements.

Estimate 0.14 h to support using native BF16 cache data for replay. Existing 1797603235 stores 272 int32 values per pair. Decompression does not restore lost bits or the actual key selection from a BF16 history. For later scheduled profiling passes copy the last full 512-row attention window of selected 4096-row chunks and its valid page IDs from the actual translated scheduler table. Keep the capture out of uninterrupted measurements. A 1M cache of K/V plus index occupies 10 GiB across all eight exported layers on one rank. At two 1M runs and one capture per run, less than 2% of 1.3 TiB free. Account for readback overhead separately. Only enable on request.

20:31 UTC. Native capture through tests took 0.025 h. --record-dsa is limited to complete 4096-token chunks in a single BF16 million-context profile. It checks that projected KV and index bytes match the newest cache window on every rank, that the first-rank cache contains finite values and no invalid, duplicate or reserved pages were requested. The original packed replay still requires explicit expansion or a packed cache. All 208 host tests and 7 SWE image selection tests passed. Test native replay in the next complete million-token profile. The extra captures will be 16.25 GiB for chunk ends 65536, 262144, 815104 and 1048576, plus eight 512-row input and output tensors per end.
