Current item: closed on c7d90386297 serving defaults, 32K accuracy below bound | started 2026-12-20 15:21:39 UTC | next: none | latest B1 32768 DRAM utilization: 37.45% repeat at 67f1856b425, 37.50% evaluated at 70c002d4a37

# Inkling 2 Mini on QB2

Text only. The supplied [run spec](run_spec.json) selects a 1×4 mesh, TP4, B1 and up to B16. The 48-hour budget began on 18 December at 15:22:31 UTC. Long evals open at 24 active hours or measured 50% DRAM utilization at B1 with 32,768 cached tokens.

## Platform

- Host qb2-120-p02t05, four p300c chips with firmware 19.15.0.0 on two cards. Slurm reports this exact node allocated in job 294137 (vk-release) since 14:43:17 UTC, before checkout preparation at 15:05. The run service uses the local ttuser account, distinct from the allocation owner. Treat the supplied whole-node target as scoped to that active allocation. Verify it remains active and check the four nodes for other holders before every device job. No scheduler or other session changes.
- At entry, 224 GiB available RAM and 1.2 TiB local free disk. All four device nodes idle. Idle AICLK 800 MHz.
- Codex 0.179.0 gpt-6.3-astra, bringup plugin 0.2.0. See the spec for stack sources and bases. Checkout after preparation 2973d14fe89e41806072a554b0c42d2a721720f7 and vLLM TT plugin 0.1.0 at 4349966094f9327d60762a6810b9216bb406ef3d. vLLM 0.32.0+empty installed by uv. Neither the installed version file nor distribution metadata gives the source commit. The SHA-256 of the installed RECORD manifest is 8adf642c1cd6bb19ec455baf71313cc6e01f91192f985e97d13dadfde3a8e438. TTNN 0.75.0rc10.dev4821+g047ade5eb65, torch 2.11.0+cpu, Transformers 5.16.1.
- No bring-up edits outside this model directory. The prepared Metal commit 2973d14fe89 is one commit past the supplied bringup-base 047ade5eb65. Its same-family removals predate the run. The scoped diff outside this port against 2973d14fe89 is empty. The plugin also remains at its prepared SHA above, with base 6f36d14c579. No replacement builds or stack changes.

## Results for the serving configuration

**Final branch state.** The 48-hour run is closed. No tested version passed both the served checks and every FP32 bound. The retained default passed served checks and still misses the matched 32K reasoning bound. No in-progress changes remain in the worktree. The final job closed the mesh normally. The post-run holder check found zero open records on device nodes 0–3. No jobs or servers from this run remain active.

SWE short, SWE-100 and the Terminal subset used 70c002d4a37. ARC-AGI-1, ARC-AGI-2, MRCR and GraphWalks used 6fa2f94e6cf. Low-effort ARC used 4b040c0134f and direct-answer ARC used 67f1856b425. Those evaluation revisions kept the same serving defaults. The earlier development scores are identified separately. GPQA and the full Terminal set have no score.

The long evaluation and main speed sweep used **70c002d4a37**. The final implementation **c7d90386297** keeps that serving configuration by default. The [B1 transfer test](#http-measurements-at-c7d90386297) is opt-in. The default settings are in [configuration.py](tt/configuration.py) and [the launcher](serving/launch.py). The clock rate used for the FPU calculations is 1,350 MHz. The useful DRAM floor charges the distinct weight and KV bytes required per chip at 512 GB/s. The [initial 50.30% result](DEVELOPMENT.md#real-32k-target-reached) opened the long-evaluation window at 20:33 UTC on 18 December. The selected build spends additional time correcting numerical error. The 50% goal remains open on the selected build. The [final repeat](#default-repeat-at-67f1856b425) reproduced the evaluated 32K logits exactly at 37.45% utilization. See the [rank and KL audit](#rank-changes-at-long-positions) for where this path still differs from FP32.

| Outcome | Measurement | Evidence and limits |
|---|---|---|
| Decode | At 32,768 cached tokens B1/B16 took **15.7504/86.0277 ms**. Floors 5.9058/28.0749 ms, **37.50/32.63%**. At 4,096 the times were 14.2343/64.7767 ms. | [Full sweep](PROFILE.md). Last legal row 67.9002/912.4612 ms. [Earlier comparison](#integrated-comparison-at-778fb43be3b). |
| Prefill | At 4,096 and 32,768, 2.31914/20.16458 s and 2.89/3.05% useful FPU. 128-row prompts took .16141 s (1.22%) in the same sweep. | [1M in 2,555.61 s at 4.14%](PROFILE.md). [All widths](#full-pool-under-the-64-row-policy-at-78d00c654d0). 32K adapter prefill 20.282 s. |
| HTTP | **76.55 tokens/s** at 128/128, TTFT .18992 s, FUNCTIONAL. B16 274.71 total tokens/s. B1 4K and 32K TTFT 2.334 and 20.288 s. | [All 2,291 steps](#full-http-sweep-at-70c002d4a37) used device sampling. [22/22 API cases passed](#api-parameter-checks). All three TTFT targets remain open. |
| FP32 | Short, 32K, 131K and [512K](#served-adapter-at-512k) reasoning top-1 was 100/97.25/98.39/98.62% over 436 matched targets. Mean KL .000353/.002988/.002244/.002112 and p95 .000350/.010572/.009349/.010145. | [Adapter comparison](#six-fixture-adapter-comparison-at-70c002d4a37). **32K missed 98% agreement by four positions**. Long KL remains above short. [HTTP SWE written top-1](#complete-http-accuracy-result) at 10K and 32K was 99.80/99.61%. All seven resumed sessions were exact. |
| Evaluations | [SWE-100](#swe-100-audited-at-70c002d4a37) raw 81, audited **55/100** (45.24–64.39%) vs 79.2%. One ungraded timeout retained as a failure. [SWE-short](#swe-short-at-70c002d4a37) raw 2/2, audited **0/2** (Wilson 95% 0–65.76%) vs 79.2%. Both agents used external solutions. [Terminal subset](#terminal-bench-21-subset-at-70c002d4a37) **7/9** (77.78%, Wilson 95% 45.26–93.68%) vs 71.6%. | GPQA anonymous dataset access denied (401). No retry. The full Terminal set includes restricted tasks. |

### Default speed by length

The [device sweep](PROFILE.md) uses milliseconds per decode step and seconds for a single prompt. Each percentage is the useful floor divided by wall time. The final row uses the last legal decode index and a full-length prefill. With 1,048,576 tokens already cached there is no legal next position.

| Cached tokens | B1 ms / DRAM % | B16 ms / DRAM % | Prompt tokens | FPU floor s | Prefill s / FPU % |
|---:|---:|---:|---:|---:|---:|
| 128 | 13.4539 / 37.28% | 54.0842 / 28.66% | 128 | .001967 | .161408 / 1.219% |
| 4,096 | 14.2343 / 36.66% | 64.7767 / 28.71% | 4,096 | .066972 | 2.319142 / 2.888% |
| 32,768 | 15.7504 / 37.50% | 86.0277 / 32.63% | 32,768 | .614650 | 20.164585 / 3.048% |
| 1,048,575 | 67.9002 / 44.60% | 912.4612 / 45.71% | 1,048,576 | 105.754759 | 2,555.607716 / 4.138% |

[Cold HTTP requests](#full-http-sweep-at-70c002d4a37) each generated 128 tokens. TTFT is client wall time to first streamed text. Per-user rates measure subsequent tokens. A cold burst includes stalls from other users prefilling. Each final row uses the largest measured independent input size at that concurrency. The B16 device measurements above share prefix pages.

| Input per user | B1 TTFT s | B1 tokens/s | Input per user at B16 | B16 TTFT s | B16 tokens/s per user | B16 total tokens/s |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | .18992 | 76.55 | 128 | 1.23585 | 17.17 | 274.71 |
| 4,096 | 2.33359 | 69.99 | 4,096 | 21.70581 | 5.41 | 86.61 |
| 32,768 | 20.28839 | 63.58 | 32,768 | 176.22461 | .78 | 12.53 |
| 1,048,448 | 2,567.38673 | 15.29 | 65,408 | 390.24743 | .48 | 7.72 |

## Evaluation summary

The [model card](https://thinkingmachines.ai/model-card/inkling-2-mini/) and [pinned checkpoint card](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/5703cc202c340ac1bfcaa761345d5fd4cfc1d21c/README.md) give the comparison scores. Binary scores use Wilson 95% intervals. MRCR and GraphWalks are mean scores with percentile bootstrap intervals. The intervals describe the sampled tasks, without adjustments for recipe differences or random generation. User rate is the engine rate between tokens. Wall rate includes any tool, queue and prefill time. All host fractions below count decode steps only. First-token sampling uses host logits.

| Evaluation | Score % | 95% interval | Card % | Hours | Mean TTFT s | User tokens/s | Wall tokens/s | Host steps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [SWE short, audited](#swe-short-at-70c002d4a37) | 0.00 | 0–65.76 | 79.2 | .472 | .953 | 58.16 | 37.39 | 0/63,471 |
| [SWE 100, audited](#swe-100-audited-at-70c002d4a37) | 55.00 | 45.24–64.39 | 79.2 | 14.014 | 1.019 | 18.96 | 60.11 | 0/993,598 |
| [Terminal-Bench 2.1, nine tasks](#terminal-bench-21-subset-at-70c002d4a37) | 77.78 | 45.26–93.68 | 71.6 | 1.287 | .696 | 62.52 | 51.36 | 0/237,904 |
| GPQA Diamond, 10 and 198 | unavailable | — | 86.6 | — | — | — | — | — |
| [ARC-AGI-1, 24 tasks](#arc-agi-1-at-6fa2f94e6cf) | 33.33 | 17.97–53.29 | 84.5 | 1.311 | 3.502 | 13.19 | 128.68 | 0/65,537 |
| [ARC-AGI-2, 24 tasks](#arc-agi-2-at-6fa2f94e6cf) | 0.00 | 0–13.80 | 49.3 | 1.507 | 6.802 | 12.11 | 144.94 | 0/65,540 |
| [MRCR v2, eight conversations](#mrcr-v2-at-6fa2f94e6cf) | 13.19 | 0–38.19 | 46.4 | 1.928 | 601.429 | 27.38 | 8.40 | 0/58,256 |
| [GraphWalks BFS, 12 tasks](#graphwalks-bfs-at-6fa2f94e6cf) | 25.00 | 0–50.00 | 69.7 | 3.037 | 255.640 | 35.86 | 25.80 | 0/282,023 |

SWE counts 26 fetched solutions as failures, plus the ungraded timeout. See the [trial-level audit](SWE100.md). The four supplemental samples used the same server with evaluation-only changes. **52/68** generations hit a cap across these four samples, including one partial GraphWalks answer. Shorter reasoning under the [8K control](#low-effort-results) did not recover a capped ARC answer. The [direct-answer control](#direct-answer-measurements-at-67f1856b425) produced visible responses for every task but no correct solutions. On [four recorded ARC tails](#arc-1-generated-tails-at-2cacbe1033c) the selected arithmetic agreed with FP32 on 2,040/2,048 top choices. These checks cover the generated tail of each selected response. They do not establish the free-generation result of FP32 or comparability with the card's budgets.

## Release assessment

The [default launch](README.md#serve) is functional on this host. **Release criteria remain open** for 32K accuracy, bandwidth efficiency and time to first token. Use the selected precision corrections. The faster earlier schedule lost more agreement with FP32. The [short and long controls](#six-fixture-adapter-comparison-at-70c002d4a37), [full profile](PROFILE.md), [HTTP measurements](#full-http-sweep-at-70c002d4a37) and [SWE trial audit](SWE100.md) separate these issues from serving stability.

- At B1 with 32,768 cached, the 50% goal requires 11.812 ms or less. Closing 3.939 ms needs more than the entire 2.028 ms excess in routing and experts. Attention plus output projection has a 4.007 ms gap to useful DRAM alone. Removing all of that gap would barely suffice, and it includes necessary compute. The [phase estimates](#next-bounds-for-b1-at-32k) do not support switching off precision to claim the goal.
- The one-user HTTP targets require saving 90 ms, 1.83 s and 16.29 s at 128, 4K and 32K. The corresponding engine times through first token were .156, 2.330 and 20.271 s. Even eliminating the client overhead would miss all three goals. At 32K the calibrated forward alone takes 20.165 s.
- B16 with 128-token inputs delivered 17.17 tokens/s per user. At 4K the cold 16-request burst gave 5.41, dropping to .78 at 32K. Use B1 for latency-sensitive long prompts. Four concurrent 4K prompts still delivered 16.52 per user. Sixteen independent 65,408-token inputs plus 128 outputs each fit the memory limit but stalled one another during prefill. One full 1,048,576-token prompt fits offline. A subsequent query would exceed the model limit. The last legal decode query has 1,048,575 preceding tokens. The sixteen-row test at that position shares earlier pages.
- The API checks establish the tested parameter behavior. They cannot guarantee benchmark completion within a reasoning cap. The anonymous GPQA dataset request returned HTTP 401. No second attempt, no synthetic score. With dataset access, 15K generated tokens per question at 145 total tokens/s would cost roughly .29 h for ten and 5.69 h for 198 before startup and batch drain. The full 89-task Terminal set includes tasks outside execution scope. The measured nine-task pace projects 12.72 h serial for 89, with substantial composition uncertainty. The specified subset is scored. The [evaluation guide](evals/README.md) records these protocol limits.

### Additional measurements and decisions

The [B1 test](#served-b1-transfer-comparison) combined two data movement improvements, yielding **83.02 tokens/s** and **.18807 s TTFT** at 128/128. At 32K it reached **14.7649 ms and 40.00%** offline, **67.96 tokens/s** served, TTFT 20.290 s. All 22 API cases, every tested generated ID and the complete 32K logit matrix matched their controls. I retained this as a separate latency experiment. Its 16-user burst was 4.9% slower and only the default has the full long-evaluation and maximum-capacity coverage. Repeating SWE-100, the seven supplemental hours and the full-capacity sweeps would take over 24 device hours at measured rates. The [separate W2 sum](#w2-trial-at-a4162134089) lost accuracy. The [long prefill experiment](#folded-prefill-transfer-experiment) did not justify switching schedules. All three are disabled by default.

One CPU test early in development triggered repository discovery of TTNN outside the device lock. The [incident record](#device-protocol-incident) covers the independent holder check. The final measurements used separate locked runs and the CPU entry point blocks device imports.

<details>
<summary>Earlier speed and accuracy configurations</summary>

| Outcome | Observation | Scope |
|---|---|---|
| Decode | 11.1386 ms at B1 with 32,768 cached tokens, 5.6024 ms DRAM minimum, **50.30%**. B16 at that context took 50.5133 ms, 45.54%. | 17e95aa29d1, scheduled decoder. Repeated at b1cc009daea with 50.15% B1. [Breakdown](DEVELOPMENT.md#real-32k-target-reached) |
| Prefill | At 128, 4096 and 32768 tokens, 0.124, 2.419 and 20.810 s. Useful FPU utilization ~1.6%, 2.8% and 3.0%. | 17e95aa29d1. The [initial 2048-row gaps](DEVELOPMENT.md#measured-wide-gaps-on-the-first-chunk) are largest in experts, input projection and attention. |
| HTTP | **87.60 tokens/s** for one user, 190.8 ms TTFT at 128/128, FUNCTIONAL. 306.85 tokens/s total for 16 users. One-user 4096/32768 TTFT 3.142/29.007 s. Host samples 0% in this sweep. | 4b7a2a12817. **22/22 API cases passed.** A staggered long-generation, batch and reuse check passed. These results precede the latest kernel experiments. |
| FP32 | Matched 436 positions at short and 32K prefix lengths gave mean KL 0.00569/0.01855, p95 0.01852/0.06314 and top-1 97.48/96.10%. Long KL remains outside the short-context bound. | Adapter, initial serving selection. [Historical substitution](DEVELOPMENT.md#prefix-history-intervention-results) and [FP32 order control](DEVELOPMENT.md#how-much-the-fp32-order-changes-results) measure possible causes. Neither changes the acceptance criteria. |
| Evaluations | [SWE smoke](DEVELOPMENT.md#served-swe-bench-verified-checkpoint-at-4b7a2a12817) 2/2 raw and audited, Wilson 95% interval 34.24–100%, card 79.2%. 1465 s total. | GPQA anonymous dataset access denied (401), no retry. Terminal-Bench subset and SWE-100 pending. The two SWE tasks cannot establish parity. |

</details>

## Program boundaries

A **visit** is one execution of a physical layer. The 24 sets of weights serve 48 visits. After layers 0–5, the core 6–17 runs three times, then 18–23 run once. The decoder restores the core entry states before visits 18 and 30 and passes the two preceding summaries to the controllers. The KV cache and both convolution histories use the logical visit, including during prefix reuse.

[Decode](tt/decoder/graph.py) issues one [mesh program](tt/decoder/program.py) per visit. Within that program the RISC kernels run block mixing, controller and QKV, the causal history update and attention, output projection, TP reduction and convolution, MLP mixing, routing, expert dispatch and both expert projections, and the second reduction and convolution. The same descriptors run during tracing and eager validation. The B1, B2, B4, B8 and B16 traces each include all 48 programs. The following work has a separate program boundary.

| Work | Reason |
|---|---|
| [Embedding and final projection](tt/tail/NOTES.md) | One lookup and weighted normalization at entry, one final block mix, norm, vocabulary projection and logit soft-cap at exit. The embedding table is replicated. The head shards by vocabulary and needs the last visit’s completed reduction and block history. Separate entry and exit programs can also project packed prompt ends without a decoder visit. The current 171,104-byte kernel configuration limit leaves little space inside the visit, as the 174,016-byte trial c059731fbf0 demonstrated. |
| [Sampler](tt/sampler/integration.py) | The plugin requests either logits or IDs. The ID path needs completed vocabulary shards. A separate device trace exchanges candidates and computes the sample, updates active IDs and advances positions. Full sampling exchanges all rows together. Filtered sampling exchanges a row at a time to bound scratch use and then filters in parallel. Distinct sampler traces for the two modes reuse the same decoder trace and the logits path supports the host fallback. |
| [Wide prefill](tt/wide/graph.py) | Running the decoder on every small slab rereads the weights. Wide programs reuse weights across prompt rows. Each stage reuses local memory and changes the worker assignment. For scale, one 2,048 × 2,304 FP32 intermediate already occupies 18 MiB, and the wide expert program’s resident team buffers alone need at least 1,232 KiB of the 1,328 KiB worker allocation. The inter-stage buffers reside in DRAM. The sequence captures the programs together. |

The wide program boundaries are as follows.

1. The front fuses block reduction, normalization, controller work and input projection. Distributed branches exchange activations in the same program. The [row exchange](tt/distributed/__init__.py) caps one launch at 1,024 rows to fit its scratch and slot synchronization.
2. Paged [attention](tt/attention/prefill.py) uses a head and query partition and needs the projected key and value rows for its causal windows. It updates the cache and computes gated contexts. The [output projection](tt/wide/output.py) repartitions by output columns and shares reads on the 108-worker grid. Its corrected products need different buffers and workers from the transport program.
3. Both [TP reductions](tt/wide_reduce/__init__.py) fuse communication with the convolution, state update and residual. Each requires the completed TP partials. Mixing for the next sublayer crosses the reduced channel groups.
4. The MLP front prepares the normalized router and expert inputs. The [expert program](tt/moe/prefill/program.py) then redistributes by selected expert. It keeps routing, gated projections, activation and weighted down projection together before returning to the reduction partition. The expert program synchronizes the complete token counts before balancing projection work.

The [generator](tt/generator.py) and [server adapter](tt/generator_vllm.py) own page tables, transfers, trace selection and the final readback. Input preparation, weight conversion and diagnostic tensor captures are excluded from the layer count.

## API parameter checks

The TTI parameter suite uses 024254b3abed6b4e428c56d08ef9e5f17a483182 throughout. The table groups server jobs by revision. Repeat runs on the same revision appear in the corresponding workload sections. Every ready engine was submitted to all 22 cases. A failure before collection has no case score. The final review found 20 server launches, four stopping before case execution and 16 complete reports across 13 revisions. Each report contained all 22 distinct cases with valid start and end times. The 13 suites from a767dbbaff3 onward that reached collection passed every case, including the recorder runs and the repeat sweeps. No waivers. The matrix lists one completed result per revision. Both repeats at 70c002d4a37 and the second run at c7d90386297 matched every status in the corresponding column.

| Revision | Outcome | Classification and evidence |
|---|---|---|
| 9ce8141f889 | No cases | [Stand-in registration defect](serving/RESULTS.md). Startup failed. |
| 9c0042dbe62 | No cases, then 18/22 | Test discovery picked up the enclosing checkout. After isolating the report directory, random weights failed exact echo and all three repetition penalties. Every penalty response was a single word. [Stand-in evidence](serving/RESULTS.md) |
| 31fee0bef95 | 14/22 | [Eight missing visible replies](DEVELOPMENT.md#tti-api-test-record) under short caps. Direct continuation and control requests isolated the chat template. |
| c80afc8a636 | 11/22 | [Sampler sentinel handling](DEVELOPMENT.md#api-regression-and-greedy-sentinel) terminated the engine on top-k one. The top-p case and all nine penalty cases then lost their connection. |
| a767dbbaff3 | 22/22 | [Async sampling](DEVELOPMENT.md#async-server-with-parallel-filtering-and-pinned-plugin-sentinel-handling), 602.68 s. |
| 4def4a1d25f | No cases | [Worker initialization defect](DEVELOPMENT.md#server-startup-failure-at-4def4a1d25f) in the sliding-window configuration. |
| 4b7a2a12817 | 22/22 | [Hybrid cache](DEVELOPMENT.md#http-checkpoint-4b7a2a1281), 440.48 s. |
| 32a3c87bc37 | No cases, then 22/22 | Harness discovery failure. [Isolated HTTP recorder](DEVELOPMENT.md#http-diagnostic-at-32a3c87bc37) passed all parameters in 590.09 s. The separate trajectory check failed. |
| 8a98e57bd17 | 22/22 | [HTTP recorder](DEVELOPMENT.md#http-teacher-run-at-8a98e57bd17), 580.34 s. All 139 teacher-forced replies replayed. |
| 3d05333c791 | **22/22** | Calibrated TP4, 437.94 s. Host 6,048 of 8,676 parameter-test steps (69.71%), full-device 2,620, filtered 8. No failures. |
| 70c002d4a37 | **22/22** | Compact K helpers, paired prompts, 128-token retention. 439.55 s. Host 6,037/8,656 (69.74%), full-device 2,611, filtered 8. No failures. |
| 6fa2f94e6cf | **22/22** | Evaluation harness only. Same model, launcher and default arguments. 359.97 s. Host 6,029/8,657, full-device 2,620, filtered 8. No failures or waivers. |
| 4b040c0134f | **22/22** | Evaluation control only. Same engine and defaults. 358.16 s. Host 6,009/8,637, full-device 2,620, filtered 8. No failures or waivers. |
| c7d90386297 | **22/22** | B1 transfer probe enabled. 353.82 s. Host 6,024/8,648, full-device 2,616, filtered 8. No failures or waivers. |
| 67f1856b425 | **22/22** | Direct-answer evaluation only. Same engine and defaults. 360.97 s. Host 6,036/8,664, full-device 2,620, filtered 8. No failures or waivers. |

<details><summary>Results by API parameter and revision</summary>

P = passed, F = failed. Each column covers one revision that completed the 22-case suite. Earlier attempts that failed before case discovery are listed above. The stand-in uses random weights.

| Parameter | 9c0042d | 31fee0b | c80afc8 | a767dbb | 4b7a2a1 | 32a3c87 | 8a98e57 | 3d05333 | 70c002d | 6fa2f94 | 4b040c0 | c7d9038 | 67f1856 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `n[2]` | P | P | P | P | P | P | P | P | P | P | P | P | P |
| `n[3]` | P | P | P | P | P | P | P | P | P | P | P | P | P |
| `max_tokens[5]` | P | P | P | P | P | P | P | P | P | P | P | P | P |
| `max_tokens[10]` | P | P | P | P | P | P | P | P | P | P | P | P | P |
| `stop[stop_seq0]` | P | F | P | P | P | P | P | P | P | P | P | P | P |
| `stop[stop_seq1]` | P | P | P | P | P | P | P | P | P | P | P | P | P |
| `seed_reproducibility` | P | P | P | P | P | P | P | P | P | P | P | P | P |
| `coherence_verbatim_echo` | F | F | P | P | P | P | P | P | P | P | P | P | P |
| `non_uniform_seeding` | P | F | P | P | P | P | P | P | P | P | P | P | P |
| `logprobs` | P | P | P | P | P | P | P | P | P | P | P | P | P |
| `determinism_parameters[temperature-0.0]` | P | P | P | P | P | P | P | P | P | P | P | P | P |
| `determinism_parameters[top_k-1]` | P | P | F | P | P | P | P | P | P | P | P | P | P |
| `determinism_parameters[top_p-0.01]` | P | P | F | P | P | P | P | P | P | P | P | P | P |
| `penalties[presence_penalty-1.2-repeat_trap-messages0]` | P | P | F | P | P | P | P | P | P | P | P | P | P |
| `penalties[presence_penalty-1.2-natural_repetition-messages1]` | P | P | F | P | P | P | P | P | P | P | P | P | P |
| `penalties[presence_penalty-1.2-semantic_repetition-messages2]` | P | P | F | P | P | P | P | P | P | P | P | P | P |
| `penalties[frequency_penalty-1.2-repeat_trap-messages0]` | P | F | F | P | P | P | P | P | P | P | P | P | P |
| `penalties[frequency_penalty-1.2-natural_repetition-messages1]` | P | P | F | P | P | P | P | P | P | P | P | P | P |
| `penalties[frequency_penalty-1.2-semantic_repetition-messages2]` | P | F | F | P | P | P | P | P | P | P | P | P | P |
| `penalties[repetition_penalty-1.5-repeat_trap-messages0]` | F | F | F | P | P | P | P | P | P | P | P | P | P |
| `penalties[repetition_penalty-1.5-natural_repetition-messages1]` | F | F | F | P | P | P | P | P | P | P | P | P | P |
| `penalties[repetition_penalty-1.5-semantic_repetition-messages2]` | F | F | F | P | P | P | P | P | P | P | P | P | P |
| Passed | 18 | 14 | 11 | 22 | 22 | 22 | 22 | 22 | 22 | 22 | 22 | 22 | 22 |

</details>

[Device job ledger](DEVICE_RUNS.md) · 518 completed jobs through 2026-12-20 15:16:56 UTC. Total 46.5814 device hours.

<!-- measured-costs -->

## Run cost at 2026-12-20 15:22:23 UTC

[Run cost script](../../../bringup/run_cost.py) usage and elapsed wall time by status. Overlapping work by agents is included in the current item. Device queue wait counts toward elapsed time.

$1,418.6995 API-equivalent · 2,665,382,696 tokens

47.9978 budget hours, 0.0000 paused. Agent spans overlap. Model hours sum agent spans. Cached and write tokens are included in input.

| Model | input | cached | writes | output | total | USD | hours |
|---|---:|---:|---:|---:|---:|---:|---:|
| gpt-6.3-astra | 2649478521 | 2628368536 | 0 | 4919456 | 2654397977 | 1417.0055 | 153.2861 |
| gpt-6.2-sol | 7801327 | 7589914 | 0 | 46673 | 7848000 | 1.6485 | 0.5996 |
| gpt-6-luna | 3121369 | 3049211 | 0 | 15350 | 3136719 | 0.0454 | 5.1051 |
| Total (elapsed) | 2660401217 | 2639007661 | 0 | 4981479 | 2665382696 | 1418.6995 | 47.9978 |

| Agent | input | cached | writes | output | total | USD | hours |
|---|---:|---:|---:|---:|---:|---:|---:|
| main | 1152329430 | 1143735685 | 0 | 1943591 | 1154273021 | 603.9879 | 47.9978 |
| 01a289bf-c0a1-7133-bf69-938e0ba7d472 | 548334456 | 543591040 | 0 | 1074417 | 549408873 | 298.3604 | 30.6351 |
| 01a289bf-de20-7943-88d3-07c960d5a0b2 | 113843865 | 112997209 | 0 | 191456 | 114035321 | 59.6304 | 2.9689 |
| 01a289bf-f5c3-7151-9fce-8b7d70ca26ae | 4620155 | 4505899 | 0 | 27880 | 4648035 | 0.9579 | 0.1805 |
| 01a289ca-11b7-7012-896e-48a6b72368d1 | 578610864 | 573655347 | 0 | 1166217 | 579777081 | 315.7550 | 30.5294 |
| 01a28a8e-aff0-7ad3-8a1f-870bad74a606 | 1663711 | 1635394 | 0 | 8427 | 1672138 | 0.3044 | 0.3500 |
| 01a28aa4-54ba-7a53-99c7-be1f012b404c | 256359906 | 254389255 | 0 | 543775 | 256903681 | 139.2719 | 10.4746 |
| 01a28d2d-f70f-7491-add0-5cf56e95cae9 | 3121369 | 3049211 | 0 | 15350 | 3136719 | 0.0454 | 5.1051 |
| 01a2904f-ef0a-7843-b631-40760f4da536 | 1517461 | 1448621 | 0 | 10366 | 1527827 | 0.3862 | 0.0691 |
| 01a289bf-6668-73f0-ad76-8c2908c195fb | 0 | 0 | 0 | 0 | 0 | 0.0000 | 30.6804 |
| Total (elapsed) | 2660401217 | 2639007661 | 0 | 4981479 | 2665382696 | 1418.6995 | 47.9978 |

| Work item | input | cached | writes | output | total | USD | hours |
|---|---:|---:|---:|---:|---:|---:|---:|
| (before first status) | 46380 | 40093 | 0 | 249 | 46629 | 0.0763 | 0.0049 |
| architecture and platform survey | 4488967 | 4210387 | 0 | 17597 | 4506564 | 3.7300 | 0.0431 |
| platform probe and runner | 6482140 | 6404674 | 0 | 31146 | 6513286 | 3.8771 | 0.0540 |
| layer graph and floor model | 5865874 | 5801794 | 0 | 16667 | 5882541 | 2.9917 | 0.0341 |
| fused projection stage | 15517081 | 15351553 | 0 | 33347 | 15550428 | 7.8703 | 0.0721 |
| residual attention and controller primitive | 45340158 | 45083156 | 0 | 77414 | 45417572 | 23.1858 | 0.1723 |
| integrate residual path with projections | 32823606 | 32673085 | 0 | 34163 | 32857769 | 15.6399 | 0.1091 |
| low rank message controllers | 14659277 | 14540570 | 0 | 30048 | 14689325 | 7.9678 | 0.0688 |
| residual convolutions | 6289023 | 6210566 | 0 | 21488 | 6310511 | 3.9714 | 0.0485 |
| integrated 72-worker decoder | 33756818 | 33490089 | 0 | 57850 | 33814668 | 17.8439 | 0.1774 |
| all visits and traced graph | 10602369 | 10539636 | 0 | 31946 | 10634315 | 5.9956 | 0.0611 |
| traced decoder sweep and profiling | 15960949 | 15834827 | 0 | 35488 | 15996437 | 8.7624 | 0.0861 |
| first real vLLM and all 22 TTI cases | 24903373 | 24761015 | 0 | 36954 | 24940327 | 12.5214 | 0.1485 |
| B1 distributed block attention and cross-pass gates | 9621020 | 9516341 | 0 | 27640 | 9648660 | 5.7496 | 0.1000 |
| wide prompt residual and projection fusion | 4773653 | 4739748 | 0 | 15699 | 4789352 | 2.7951 | 0.0452 |
| wide attention output projection | 5548447 | 5519235 | 0 | 7933 | 5556380 | 2.7587 | 0.0450 |
| API failure classification and visible text mode | 1724098 | 1716045 | 0 | 2504 | 1726602 | 0.8510 | 0.0152 |
| trace sweep and stage attribution | 9180740 | 9138378 | 0 | 11401 | 9192141 | 4.4503 | 0.0469 |
| adapter accuracy and cache resume | 5067977 | 5031665 | 0 | 7707 | 5075684 | 2.6114 | 0.0210 |
| pinpoint prefill vs decode divergence | 8824008 | 8769533 | 0 | 21124 | 8845132 | 4.7886 | 0.0363 |
| direct distribution of normalized activations | 6194784 | 6165156 | 0 | 10674 | 6205458 | 3.1300 | 0.0257 |
| direct transfers in wide prompt projections | 4574940 | 4557169 | 0 | 8394 | 4583334 | 2.3008 | 0.0204 |
| full wide prompt and per-visit checks | 11367820 | 11323610 | 0 | 15177 | 11382997 | 5.4902 | 0.0389 |
| measure activation and expert precision sensitivity | 17985684 | 17897600 | 0 | 23319 | 18009003 | 8.7965 | 0.0817 |
| integrate async device sampling, fixed splits and the direct answer template | 4207059 | 4168910 | 0 | 8457 | 4215516 | 2.3110 | 0.0237 |
| rerun all 22 TTI cases and three speed points on async vLLM | 4612685 | 4558225 | 0 | 7344 | 4620029 | 2.5527 | 0.0243 |
| trace wide prefill with ordered attention and expert accumulation | 5689394 | 5642193 | 0 | 11542 | 5700936 | 3.0962 | 0.0270 |
| measure residual and gate phase times | 4344957 | 4304275 | 0 | 8796 | 4353753 | 2.3990 | 0.0222 |
| check traced variable prompt lengths on independent physical pages | 9077753 | 8993887 | 0 | 17566 | 9095319 | 4.9711 | 0.0369 |
| distribute residual softmax rows among channel workers | 4982065 | 4932910 | 0 | 18255 | 5000320 | 3.0966 | 0.0415 |
| handle the plugin greedy sentinel and repeat all 22 API cases | 8878275 | 8818452 | 0 | 16806 | 8895081 | 4.6782 | 0.0382 |
| overlap controller work and QKV weight reads | 4078015 | 4033080 | 0 | 7351 | 4085366 | 2.2668 | 0.0183 |
| allocate comparison logits before capture and repeat dynamic replays | 16261170 | 16169202 | 0 | 29703 | 16290873 | 8.3915 | 0.0677 |
| retain the BF16 activation remainder for expert input | 603033 | 600460 | 0 | 330 | 603363 | 0.2740 | 0.0031 |
| compare scaled experts with two-term activations in the fused layer | 7898091 | 7809590 | 0 | 22032 | 7920123 | 4.7131 | 0.0436 |
| compare two-term decode and chunked prefill, then run the same weights through timing sweeps | 10228117 | 10177590 | 0 | 19046 | 10247163 | 5.2371 | 0.0483 |
| profile seven wide stages on traced real activations | 2097315 | 2091018 | 0 | 1836 | 2099151 | 0.9602 | 0.0082 |
| compare shared and uniform KV pages with eviction and prefix reuse | 5175917 | 5132381 | 0 | 9487 | 5185404 | 2.7807 | 0.0300 |
| verify 2, 4 and 8-row fabric payloads | 4605868 | 4366063 | 0 | 7065 | 4612933 | 3.9475 | 0.0256 |
| measure loading already packed expert tiles from owned memory | 5598529 | 5546778 | 0 | 7794 | 5606323 | 2.9445 | 0.0625 |
| verify wide activation correction and alignment | 1819093 | 1790876 | 0 | 5443 | 1824536 | 1.1598 | 0.0196 |
| bound frozen test storage during device sweeps | 900628 | 885992 | 0 | 1940 | 902568 | 0.5491 | 0.0092 |
| overlap wide residual fetch and controller reads with computation | 2074111 | 2052402 | 0 | 5621 | 2079732 | 1.2195 | 0.0213 |
| compare full scaled precision and overlapped attention at 32K | 4900510 | 4841024 | 0 | 13574 | 4914084 | 2.9553 | 0.0332 |
| direct TP sum into convolution and local stripe synchronization | 3651870 | 3629927 | 0 | 8877 | 3660747 | 1.9826 | 0.0278 |
| test a second BF16 input term for QKV projections | 10563856 | 10499280 | 0 | 19958 | 10583814 | 5.5146 | 0.0590 |
| bound 128 and 2048 prefill stages and record expert unions | 5465616 | 5427492 | 0 | 13172 | 5478788 | 3.0029 | 0.0262 |
| verify isolated Harbor and Docker prerequisites for short evals | 8687537 | 8657768 | 0 | 10984 | 8698521 | 4.1406 | 0.0286 |
| combine high and low attention output projections | 3406614 | 3392659 | 0 | 7848 | 3414462 | 1.7826 | 0.0198 |
| measure long prefill and 32K fp32 accuracy with six dynamic cache groups | 2128518 | 2118015 | 0 | 3878 | 2132396 | 1.0863 | 0.0170 |
| combine corrected QKV and output projections in wide prefill | 3086510 | 3072757 | 0 | 5767 | 3092277 | 1.5698 | 0.0283 |
| protect overlapped inputs until the pack RISC finishes | 1383002 | 1378530 | 0 | 4056 | 1387058 | 0.7494 | 0.0121 |
| isolate projection and expert precision on a fixed attention build | 2594739 | 2584728 | 0 | 4182 | 2598921 | 1.2813 | 0.0258 |
| fix a pack-only mailbox wait in two-plane projection | 1761760 | 1755359 | 0 | 2451 | 1764211 | 0.8514 | 0.0166 |
| multicast activation completion and specialize one-row packing | 2432883 | 2423909 | 0 | 3259 | 2436142 | 1.1717 | 0.0175 |
| verify short-eval task manifests and images | 4302324 | 4283615 | 0 | 6076 | 4308400 | 2.1062 | 0.0288 |
| send normalized controller pairs directly in matmul tile order | 10009550 | 9962312 | 0 | 12875 | 10022425 | 4.8778 | 0.0399 |
| attribute prompt traffic and eval sampling from measured counters | 10884316 | 10785799 | 0 | 22954 | 10907270 | 6.0206 | 0.0619 |
| stage hybrid adapter and 32K replay controls | 2921512 | 2792885 | 0 | 12157 | 2933669 | 2.6325 | 0.0476 |
| reduce redundant vector work in the prompt and decode controllers | 11103082 | 10994854 | 0 | 26527 | 11129609 | 6.3248 | 0.0750 |
| check attention gating precision and ordered expert reuse | 1764795 | 1748018 | 0 | 3035 | 1767830 | 0.9548 | 0.0129 |
| compare 32K output projection precision and coordinated prompt improvements | 3820808 | 3779367 | 0 | 8019 | 3828827 | 2.1640 | 0.0260 |
| remove per-worker retiling by multicasting active faces | 7911218 | 7841458 | 0 | 19140 | 7930358 | 4.4603 | 0.0381 |
| measure decode on a shared text prefix with independent page leases | 5093915 | 5054582 | 0 | 13501 | 5107416 | 2.8765 | 0.0273 |
| trace high-KL positions through attention residuals and expert selection | 10616815 | 10570661 | 0 | 14996 | 10631811 | 5.1973 | 0.0468 |
| compare the highest precision full path at 32K | 2025736 | 2016281 | 0 | 3634 | 2029370 | 1.0275 | 0.0121 |
| retain unchanged residual stripes and share query coefficients across rows | 4831669 | 4811152 | 0 | 5719 | 4837388 | 2.3174 | 0.0187 |
| measure end-to-end error with hardware-aware half-precision attention | 4057459 | 4043536 | 0 | 5734 | 4063193 | 1.9582 | 0.0244 |
| prepare one warm model for adapter accuracy and offline serving controls | 11237007 | 11180764 | 0 | 19829 | 11256836 | 5.7154 | 0.0620 |
| keep the convolution identity in FP32 and increase recent-history precision | 4631037 | 4588337 | 0 | 5608 | 4636645 | 2.4013 | 0.0526 |
| measure 32K precision with scaled FP16 attention and parallel expert products | 2330536 | 2130046 | 0 | 7502 | 2338038 | 2.7560 | 0.0326 |
| compare corrected attention alone with corrected experts at 32K | 5534693 | 5504963 | 0 | 8662 | 5543355 | 2.7863 | 0.0246 |
| pull normalized stripes from producer L1 in one-row decode | 4631201 | 4612026 | 0 | 8120 | 4639321 | 2.3230 | 0.0249 |
| track error through the down and up projections of the message controllers | 3717555 | 3693107 | 0 | 6838 | 3724393 | 1.9463 | 0.0322 |
| capture FP32 controller and attention data on the same continuation after 32K | 3222639 | 3205044 | 0 | 5740 | 3228379 | 1.6524 | 0.0229 |
| match each 32K continuation row against instrumented narrow replay | 4978630 | 4934227 | 0 | 8727 | 4987357 | 2.6780 | 0.0439 |
| test ties-to-even vector narrowing in the stripe projection inputs | 2952523 | 2914478 | 0 | 4774 | 2957297 | 1.6611 | 0.0175 |
| time one-row remote activation reads and parallel prompt experts on real text | 5436434 | 5389684 | 0 | 13596 | 5450030 | 3.0737 | 0.0337 |
| separate error in cached keys and values from downstream routing errors | 11274224 | 11225775 | 0 | 14636 | 11288860 | 5.4633 | 0.0537 |
| validate the hybrid serving candidate on short and 32K fp32 teacher logits | 4963445 | 4940444 | 0 | 5879 | 4969324 | 2.3953 | 0.0344 |
| split local attention across otherwise idle decode workers | 9419300 | 9366473 | 0 | 17835 | 9437135 | 4.8826 | 0.0526 |
| check adapter accuracy and session reuse on the exact hybrid configuration | 3804564 | 3789961 | 0 | 7561 | 3812125 | 1.9352 | 0.0187 |
| run all 22 TTI parameter tests on 4def4a1d25f and measure serving | 7829684 | 7797985 | 0 | 15740 | 7845424 | 4.0024 | 0.0398 |
| expose the sliding window through the pinned vLLM metadata reader and rerun all 22 tests | 4485758 | 4472397 | 0 | 7031 | 4492789 | 2.1771 | 0.0220 |
| evaluate SFPU controller gates offline while the parameter suite runs | 3863724 | 3718236 | 0 | 10305 | 3874029 | 3.0634 | 0.0592 |
| trace early route divergence and recover low relative logits | 6040165 | 5969015 | 0 | 16210 | 6056375 | 3.6052 | 0.0409 |
| schedule idle attention workers for the first three pages | 5158767 | 5121475 | 0 | 12619 | 5171386 | 2.8517 | 0.0348 |
| share arithmetic between paired controller softmaxes | 4426984 | 4400076 | 0 | 6710 | 4433694 | 2.2437 | 0.0225 |
| measure staggered requests and break down slow wide prefill | 6291640 | 6235620 | 0 | 9606 | 6301246 | 3.3266 | 0.0448 |
| measure SiTU and relative precision through the full graph | 7134790 | 7067771 | 0 | 17143 | 7151933 | 4.0490 | 0.0455 |
| run SWE short with frozen 4b7a2a12817 and instrument early precision | 6810299 | 6753542 | 0 | 22155 | 6832454 | 4.0417 | 0.0477 |
| verify nonstreaming evaluation timing and follow SWE short | 1551883 | 1544663 | 0 | 1773 | 1553656 | 0.7465 | 0.0082 |
| prepare all-visit precision verification and inspect SWE telemetry | 8467007 | 8420064 | 0 | 12909 | 8479916 | 4.1283 | 0.0279 |
| reuse attention reduction factors and time decode stages | 5313866 | 5274244 | 0 | 12491 | 5326357 | 2.8645 | 0.0300 |
| combine the two controller gates and output norm in one pass | 5914900 | 5874420 | 0 | 9891 | 5924791 | 3.0264 | 0.0342 |
| implement server-side teacher forcing for recorded SWE turns | 8896205 | 8749975 | 0 | 25737 | 8921942 | 5.5046 | 0.0916 |
| time cached suffixes with real expert unions | 2339485 | 2289738 | 0 | 7833 | 2347318 | 1.5335 | 0.0598 |
| shard prefill residual and controller rows across four chips | 6216084 | 6164023 | 0 | 14457 | 6230541 | 3.3097 | 0.0843 |
| reduce decode TP exchange latency with independent phase storage | 3213965 | 3192974 | 0 | 7316 | 3221281 | 1.4999 | 0.0369 |
| check relative queries and SiTU on 32K continuation | 14898553 | 14770521 | 0 | 17228 | 14915781 | 7.6216 | 0.0746 |
| combine distributed controller and SFPU attention in prefill | 7764025 | 7709424 | 0 | 13034 | 7777059 | 4.0419 | 0.0411 |
| multicast distributed activation tiles within 24-worker groups | 15535272 | 15470951 | 0 | 19030 | 15554302 | 7.4641 | 0.0620 |
| isolate full precision K and V convolution history | 14317014 | 14247511 | 0 | 23979 | 14340993 | 7.2142 | 0.0637 |
| measure Blackhole matmul error on identical BF16 operands | 4249790 | 4221450 | 0 | 10035 | 4259825 | 2.3167 | 0.0176 |
| warm all instrumentation before trace capture | 9337989 | 9223991 | 0 | 17523 | 9355512 | 5.3025 | 0.0433 |
| fit FP32 raw history beside paired KV in decoder scratch | 10659233 | 10523095 | 0 | 33627 | 10692860 | 6.6434 | 0.0629 |
| check distributed prompt stages on real history and replay served trajectories | 5697437 | 5643696 | 0 | 18724 | 5716161 | 3.4364 | 0.0368 |
| measure prefill read and compute gaps on all four ranks | 1748801 | 1733646 | 0 | 4764 | 1753565 | 1.0053 | 0.0121 |
| bound amplification using reversed FP32 expert sums | 4522421 | 4468975 | 0 | 15692 | 4538113 | 2.8428 | 0.0271 |
| replay recorded SWE sessions through the served baseline | 6187413 | 6145808 | 0 | 15539 | 6202952 | 3.4127 | 0.0273 |
| pipeline TP4 sums and causal convolution during HTTP replay | 8324196 | 8267459 | 0 | 20157 | 8344353 | 4.5672 | 0.0540 |
| test two-term matrix formats and route sensitivity during API checks | 3400037 | 3374220 | 0 | 11035 | 3411072 | 1.9976 | 0.0201 |
| measure continuation sensitivity to local and global cache history | 10310827 | 10266124 | 0 | 17446 | 10328273 | 5.1619 | 0.0461 |
| align prefix diagnostics with served per-batch scheduling | 6852613 | 6824987 | 0 | 8328 | 6860941 | 3.2841 | 0.0379 |
| gather immutable QKV input stripes with contiguous NoC reads | 1542878 | 1534950 | 0 | 4801 | 1547679 | 0.8694 | 0.0319 |
| overlap TP4 prompt row communication and controller computation | 6380192 | 6358076 | 0 | 4497 | 6384689 | 2.9000 | 0.0269 |
| handle repeated scheduling of one replay request after a passing API suite | 8856961 | 8820795 | 0 | 9923 | 8866884 | 4.2146 | 0.0308 |
| combine exact single-row controller and B16 transfer schedules | 7159998 | 7097554 | 0 | 11556 | 7171554 | 3.8008 | 0.0389 |
| test expert selection with eight separate K lanes | 11487319 | 11419747 | 0 | 15071 | 11502390 | 5.7113 | 0.0690 |
| isolate prefix sensitivity and time the multi-stage decoder | 5521329 | 5480341 | 0 | 6372 | 5527701 | 2.7749 | 0.0266 |
| validate the final legal decode position with private copies of partial pages | 8425854 | 8294621 | 0 | 19947 | 8445801 | 5.1656 | 0.0944 |
| isolate matrix precision in the first six QKV projections | 7559897 | 7490605 | 0 | 16175 | 7576072 | 4.1976 | 0.0589 |
| amortize Ethernet write acknowledgements across FP32 reduction packets | 4183392 | 4155373 | 0 | 7673 | 4191065 | 2.1932 | 0.0304 |
| pipeline the output projection into TP4 reduction and convolution | 15594684 | 15451063 | 0 | 31161 | 15625845 | 8.5758 | 0.0878 |
| measure the effect of paired attention at every visit | 8112658 | 8046869 | 0 | 15685 | 8128343 | 4.3725 | 0.0362 |
| validate the 139-reply HTTP trajectory with strict request reattachment | 4249023 | 4227867 | 0 | 6619 | 4255642 | 2.1252 | 0.0171 |
| accelerate the inner products in decode and distributed QKV | 3891940 | 3873430 | 0 | 6814 | 3898754 | 1.9700 | 0.0263 |
| add genuine SWE prompts and model-written continuations to FP32 controls | 4963320 | 4930804 | 0 | 10830 | 4974150 | 2.6656 | 0.0257 |
| reduce per-packet decode overhead and broadcast completion to worker groups | 14676834 | 14553769 | 0 | 30959 | 14707793 | 8.0444 | 0.0707 |
| verify fused WO with convolution on changing inputs and page tables | 3857606 | 3817073 | 0 | 9877 | 3867483 | 2.2462 | 0.0254 |
| split the row-distributed front end into controller, exchange, gather and projection costs | 1815201 | 1798666 | 0 | 3987 | 1819188 | 1.0112 | 0.0145 |
| pair high and low QKV rows at replicated visits | 2734536 | 2707133 | 0 | 8330 | 2742866 | 1.6353 | 0.0239 |
| combine measured prompt schedules with dynamic stage attribution | 1427372 | 1415489 | 0 | 3995 | 1431367 | 0.8211 | 0.0125 |
| align HTTP prompt and reply positions with real SWE FP32 references | 3705426 | 3655488 | 0 | 7110 | 3712536 | 2.1461 | 0.0284 |
| overlap TP4 worker reads with the two-hop transfer | 1344675 | 1332914 | 0 | 5145 | 1349820 | 0.8331 | 0.0180 |
| separate sensitivity of the long FP32 reference from hardware error | 2226022 | 2213918 | 0 | 7320 | 2233342 | 1.2752 | 0.0232 |
| rebalance projection tiles across 96 workers and prefetch full activation rows | 7172450 | 7138992 | 0 | 11976 | 7184426 | 3.6023 | 0.0543 |
| verify TTI and HTTP trajectory capture while preparing SWE100 images | 4085849 | 4060667 | 0 | 5507 | 4091356 | 2.0460 | 0.0398 |
| profile both reductions inside the full decoder including read, compute and store overlap | 1704932 | 1695183 | 0 | 4127 | 1709059 | 0.9211 | 0.0268 |
| reduce repeated WO activation reads and group four projected rows per FPU instruction sequence | 4654798 | 4630567 | 0 | 7699 | 4662497 | 2.3540 | 0.0551 |
| locate where controlled FP32 hidden replacements change subsequent routing and KL | 1832526 | 1823197 | 0 | 4728 | 1837254 | 0.9930 | 0.0412 |
| attribute complete dynamic prefill traces to stages at every requested length | 4019054 | 4007303 | 0 | 7172 | 4026226 | 1.9838 | 0.0452 |
| cross-check cumulative stage bounds, suffix windows and marker costs | 440498 | 438532 | 0 | 1595 | 442093 | 0.2549 | 0.0091 |
| measure router sensitivity on identical FP32 inputs across the 48 visits | 2923103 | 2915471 | 0 | 2590 | 2925693 | 1.3308 | 0.0247 |
| balance the two fabric directions for prompt activation exchange | 1871018 | 1863357 | 0 | 4561 | 1875579 | 0.9891 | 0.0385 |
| validate model-written outputs at 10K against independent FP32 scores | 1756624 | 1750552 | 0 | 2150 | 1758774 | 0.8348 | 0.0149 |
| share stationary QKV weight reads among four prompt groups and overlap setup | 3243599 | 3157488 | 0 | 6713 | 3250312 | 2.2204 | 0.0807 |
| locate which visits propagate FP32 prefix errors into the 32K continuation | 2269812 | 2240662 | 0 | 4827 | 2274639 | 1.3225 | 0.0336 |
| batch independent fresh prompts in a single fused prefill trace | 3459013 | 3424392 | 0 | 9999 | 3469012 | 2.0467 | 0.0683 |
| measure intermediate batch sizes and the largest cold requests through vLLM | 1678960 | 1670846 | 0 | 3304 | 1682264 | 0.8654 | 0.0242 |
| estimate evaluation throughput under the SWE-bench task deadline | 1664861 | 1657077 | 0 | 2534 | 1667395 | 0.8265 | 0.0231 |
| consolidate hardware, accuracy and evaluation checkpoints | 1881573 | 1868836 | 0 | 3359 | 1884932 | 0.9838 | 0.0168 |
| index all device timings including unsuccessful runs by commit | 2356365 | 2348414 | 0 | 3672 | 2360037 | 1.1499 | 0.0270 |
| verify complete HTTP trajectory, sampler counts and causal token alignment | 4520268 | 4493286 | 0 | 3445 | 4523713 | 2.1510 | 0.0325 |
| measure high-precision QKV on the cached 32K continuation | 3979783 | 3942970 | 0 | 5593 | 3985376 | 2.0954 | 0.0095 |
| stress partial-page padding with nonfinite KV and ring contents | 4508794 | 4471606 | 0 | 9721 | 4518515 | 2.4750 | 0.0210 |
| check grouped convolution and transport timing across all four ranks | 2637149 | 2624280 | 0 | 6179 | 2643328 | 1.3998 | 0.0101 |
| overlap the TP sum with convolution by adding the last pair in vector registers | 11763114 | 11685638 | 0 | 30330 | 11793444 | 6.5073 | 0.0561 |
| compare K grouping and transport streaming on the decoder and distributed prompt path | 4298521 | 4277803 | 0 | 8153 | 4306674 | 2.2030 | 0.0158 |
| isolate the rejected B16 K loop in individual decoder visits and establish matched short scores | 1312402 | 1308766 | 0 | 2251 | 1314653 | 0.6426 | 0.0058 |
| measure grouped completion signals and handshake fanout on TP4 | 1990607 | 1985049 | 0 | 1758 | 1992365 | 0.9088 | 0.0073 |
| evaluate paired KV and FP32 history across all 48 visits | 3843543 | 3821794 | 0 | 8786 | 3852329 | 2.0541 | 0.0113 |
| retain local TP partials on workers instead of rereading through transport | 4330195 | 4265195 | 0 | 9420 | 4339615 | 2.6029 | 0.0263 |
| check fused attention output projection and row distribution timelines | 1265746 | 1227816 | 0 | 6290 | 1272036 | 1.0462 | 0.0133 |
| close the prefill gap measured in activation gathering | 7618997 | 7463541 | 0 | 29571 | 7648568 | 5.4119 | 0.0652 |
| split projection activation pulls over both on-chip networks | 271501 | 267252 | 0 | 1530 | 273031 | 0.2021 | 0.0038 |
| group cold prompt rows using the existing trace widths | 1937946 | 1905878 | 0 | 8876 | 1946822 | 1.3739 | 0.0130 |
| analyze TP stage handoffs and long-context precision interventions | 13061299 | 12946396 | 0 | 38943 | 13100242 | 7.6555 | 0.0755 |
| move MLP controller and router reads ahead of the row release | 364702 | 362536 | 0 | 541 | 365243 | 0.1840 | 0.0026 |
| repair the dynamic stage clock tensor registration | 1509621 | 1468930 | 0 | 5000 | 1514621 | 1.1131 | 0.0109 |
| overlap MLP controller and router reads with the preceding stage | 8782034 | 8704673 | 0 | 24055 | 8806089 | 5.0630 | 0.0529 |
| forward the diagonal TP payload as soon as its half arrives | 922118 | 916907 | 0 | 1265 | 923383 | 0.4591 | 0.0049 |
| check long-context adapter agreement and eval readiness | 15549128 | 15455353 | 0 | 30033 | 15579161 | 8.1337 | 0.1092 |
| compare fp32 margins and agentic replay at 32K and 131K | 711989 | 706825 | 0 | 1660 | 713649 | 0.3904 | 0.0026 |
| bound denser prompt trace widths on the SWE smoke requests | 2996815 | 2979326 | 0 | 8245 | 3005060 | 1.6614 | 0.0297 |
| isolate large fp32 discrepancies inside the first SWE system and user prompt | 2162766 | 2152831 | 0 | 3846 | 2166612 | 1.0945 | 0.0133 |
| pipeline the prompt controller into independent QKV projection workers | 6749287 | 6723206 | 0 | 16561 | 6765848 | 3.5604 | 0.0577 |
| measure sensitivity to history depth and the first SWE prompt | 7920212 | 7897933 | 0 | 7920 | 7928132 | 3.6542 | 0.0438 |
| validate cold-prompt packs against independent requests | 682442 | 680283 | 0 | 635 | 683077 | 0.3148 | 0.0026 |
| reserve packed logits before trace capture | 7659053 | 7592480 | 0 | 11979 | 7671032 | 4.0487 | 0.0541 |
| verify two-stage expert exchange through full decoder | 1540992 | 1520703 | 0 | 5866 | 1546858 | 1.0052 | 0.0144 |
| align staged transport signals and isolate first route divergence | 3838902 | 3792491 | 0 | 10821 | 3849723 | 2.3211 | 0.0250 |
| measure full-depth high precision projections and FP32 perturbation sensitivity | 32578742 | 32366636 | 0 | 65904 | 32644646 | 17.2797 | 0.1423 |
| profile combined prefill and map FP32 route stability | 3631464 | 3618858 | 0 | 5673 | 3637137 | 1.7753 | 0.0082 |
| integrate two-network gather, fused output, row exchange and local TP partial | 11957887 | 11887757 | 0 | 21967 | 11979854 | 6.1948 | 0.0574 |
| produce isolated QKV contraction lanes in local memory | 6883044 | 6855064 | 0 | 9301 | 6892345 | 3.3379 | 0.0300 |
| size validation pages for mixed cold and resumed prompts | 9973787 | 9940438 | 0 | 15783 | 9989570 | 4.8743 | 0.0460 |
| bound whole-request two-term precision and test expert exchanges | 8521464 | 8487540 | 0 | 13220 | 8534684 | 4.1952 | 0.0315 |
| measure a byte per residual for the paired cache | 3162369 | 3153776 | 0 | 5422 | 3167791 | 1.5471 | 0.0165 |
| test local partial retention with staged peer release | 7049898 | 6892097 | 0 | 16416 | 7066314 | 4.6759 | 0.0621 |
| compare complete precision controls across packed and single-row schedules | 1736424 | 1716553 | 0 | 5726 | 1742150 | 1.0746 | 0.0236 |
| verify high precision on prompt and independent decode branches | 3736961 | 3682364 | 0 | 9104 | 3746065 | 2.2739 | 0.0448 |
| bound local QKV masks and compare the merged real history trace | 118747 | 116847 | 0 | 565 | 119312 | 0.0845 | 0.0015 |
| plan local QKV masking in the fused schedules | 4190676 | 4142987 | 0 | 9310 | 4199986 | 2.4111 | 0.0295 |
| reduce long QKV accumulation error with four FP32 sums | 10847672 | 10770415 | 0 | 29935 | 10877607 | 6.1236 | 0.0618 |
| limit truncation before expert selection on narrow and wide paths | 6864762 | 6824436 | 0 | 12906 | 6877668 | 3.5686 | 0.0392 |
| combine local QKV masks with four independent accumulators | 5169293 | 5142993 | 0 | 12726 | 5182019 | 2.7766 | 0.0319 |
| time the corrected graph at measured cache capacity | 4508473 | 4485793 | 0 | 8076 | 4516549 | 2.2988 | 0.0327 |
| fit high precision decode without splitting the program | 6963661 | 6933957 | 0 | 9661 | 6973322 | 3.3977 | 0.0332 |
| compare precision at 32K with prompt reuse and serial teacher forcing | 4602332 | 4579974 | 0 | 10257 | 4612589 | 2.4211 | 0.0293 |
| bound precision by visit on reasoning and SWE texts | 6661904 | 6593437 | 0 | 13483 | 6675387 | 3.7244 | 0.0504 |
| test short FP32 expert sums and corrected activation tails | 819961 | 808674 | 0 | 1577 | 821538 | 0.4768 | 0.0080 |
| cut repeated instruction work in local mask products | 6441718 | 6387317 | 0 | 14038 | 6455756 | 3.5517 | 0.0640 |
| separate history error from corrected decode at 32K | 3581647 | 3560834 | 0 | 5306 | 3586953 | 1.8031 | 0.0312 |
| profile 512K allocation and stages of corrected arithmetic through 32K | 2739543 | 2730037 | 0 | 4349 | 2743892 | 1.3420 | 0.0086 |
| isolate activation tail precision after the expert sum failure | 11083224 | 11013172 | 0 | 19461 | 11102685 | 5.7441 | 0.0452 |
| trace the score margin through each earlier projection on CPU | 6580914 | 6537162 | 0 | 15100 | 6596014 | 3.5689 | 0.0347 |
| measure signed device contributions to the first flipped route | 8599289 | 8540871 | 0 | 19320 | 8618609 | 4.6565 | 0.0629 |
| capture full-prefix FP32 selection margins and layer states | 4987420 | 4969873 | 0 | 5317 | 4992737 | 2.3410 | 0.0156 |
| capture every routed expert set over 32K with corrected position scaling | 11915635 | 11804297 | 0 | 22836 | 11938471 | 6.5259 | 0.0827 |
| bound projection error using separate scales for the two activation terms | 5067394 | 5042414 | 0 | 7116 | 5074510 | 2.5014 | 0.0425 |
| test scaled QKV projections on short and SWE histories | 6483561 | 6450063 | 0 | 8665 | 6492226 | 3.1946 | 0.0423 |
| compare attention schedules at both ends of a 32K trace | 2541292 | 2521395 | 0 | 4967 | 2546259 | 1.3664 | 0.0222 |
| isolate activation rounding at the first expert disagreement | 2141897 | 2125963 | 0 | 5875 | 2147772 | 1.2129 | 0.0173 |
| attribute the gap to projections, attention, TP and convolutions | 20019896 | 19728935 | 0 | 30132 | 20050028 | 11.4245 | 0.0818 |
| probe projection accuracy and cost against partial sum and operand width | 17913994 | 17830637 | 0 | 28470 | 17942464 | 8.9379 | 0.0567 |
| parallelize the sixteen independent router sums | 11650152 | 11608020 | 0 | 14862 | 11665014 | 5.5747 | 0.0291 |
| profile the local masked decoder with 786432-token capacity | 15612492 | 15384829 | 0 | 26455 | 15638947 | 9.0334 | 0.1132 |
| measure the precision boundary for a 1M pool | 3903179 | 3852927 | 0 | 11513 | 3914692 | 2.4037 | 0.0311 |
| cancel the directional error in TP projection and expert sums | 12322535 | 12187501 | 0 | 27474 | 12350009 | 7.0542 | 0.0667 |
| improve QKV accuracy with a shorter leading term | 6138713 | 6086012 | 0 | 13481 | 6152194 | 3.3953 | 0.0429 |
| separate expert partials from router transfers | 3757666 | 3732410 | 0 | 8342 | 3766008 | 2.0287 | 0.0272 |
| test parallel lane sums in spare decode rows | 4607628 | 4579153 | 0 | 8842 | 4616470 | 2.4131 | 0.0346 |
| profile the local masks and prepare the 32K sign comparison | 4200663 | 4170845 | 0 | 8808 | 4209471 | 2.2592 | 0.0216 |
| assess precision by visit and routing over the full prefix | 5702873 | 5666163 | 0 | 10406 | 5713279 | 2.9764 | 0.0268 |
| test matching expert arithmetic with sparse weight masks above one row | 10081024 | 10014606 | 0 | 28618 | 10109642 | 5.6819 | 0.0592 |
| compare two-pass single-row QKV with lane-grouped wide sums | 15024879 | 14948421 | 0 | 25397 | 15050276 | 7.6069 | 0.0515 |
| trace the signed SWE margin at visit 10 position 149 | 18054824 | 17995455 | 0 | 24250 | 18079074 | 8.6431 | 0.0684 |
| combine the validated row exchange and grouped K masks | 8767256 | 8731958 | 0 | 13979 | 8781235 | 4.3343 | 0.0509 |
| account for the 1M byte-correction pool in all graphs | 2442113 | 2394203 | 0 | 4680 | 2446793 | 1.5282 | 0.0323 |
| scale W13 and router products and isolate TRISC address loads | 7643412 | 7349139 | 0 | 17778 | 7661190 | 6.0050 | 0.0450 |
| cancel QKV bias across contraction lanes | 9034852 | 8965478 | 0 | 22412 | 9057264 | 5.0377 | 0.0787 |
| cut vector spills when forming the four QKV rows | 7464535 | 7366903 | 0 | 13911 | 7478446 | 4.2843 | 0.0600 |
| measure folded QKV and signed TP with weight-side expert masks | 5760994 | 5725956 | 0 | 10785 | 5771779 | 3.0021 | 0.0264 |
| reuse each masked QKV tile across both input terms | 6411895 | 6376093 | 0 | 14442 | 6426337 | 3.4145 | 0.0406 |
| size the 1M candidate with complete trace and sampler allocations | 5657793 | 5627825 | 0 | 8182 | 5665975 | 2.8182 | 0.0396 |
| trace the first remaining SWE divergence at visit 15 | 4057785 | 4039757 | 0 | 7359 | 4065144 | 2.0545 | 0.0240 |
| restore two-byte QKV weight pages and verify all 96 matrices | 3999454 | 3979596 | 0 | 4162 | 4003616 | 1.9172 | 0.0263 |
| reduce rounding in the gated attention output product | 5266089 | 5235463 | 0 | 9151 | 5275240 | 2.7052 | 0.0391 |
| return expansion clocks and comparison counts on distinct pages | 2720281 | 2708314 | 0 | 4712 | 2724993 | 1.3675 | 0.0180 |
| integrate tiled long prefill and the ninth correction bit | 14993753 | 14931886 | 0 | 21314 | 15015067 | 7.3203 | 0.0718 |
| measure scheduled folded projections on a 32K causal history | 1751032 | 1745479 | 0 | 3165 | 1754197 | 0.8692 | 0.0084 |
| fix FP16 tie rounding across the precision transition at visit 24 | 2454102 | 2446833 | 0 | 4758 | 2458860 | 1.2272 | 0.0131 |
| align half-word conversion and check signed halfway values | 6163417 | 6111479 | 0 | 7327 | 6170744 | 3.1532 | 0.0637 |
| reduce repeated masked QKV weight reads in distributed prefill | 2956099 | 2909069 | 0 | 5304 | 2961403 | 1.7520 | 0.0243 |
| trace the remaining signed expert margin with matching weight upload | 868069 | 854781 | 0 | 1613 | 869682 | 0.5127 | 0.0072 |
| check signed QKV against every routed set through 32K | 1334133 | 1325211 | 0 | 2026 | 1336159 | 0.6825 | 0.0087 |
| prefetch half of the grouped router while preparing its input | 4074740 | 4050995 | 0 | 9925 | 4084665 | 2.2074 | 0.0281 |
| precompute sparse QKV masks for one token | 2011440 | 1998721 | 0 | 3452 | 2014892 | 1.0393 | 0.0127 |
| evaluate corrected binary16 output projection with paired QKV loads | 943876 | 935293 | 0 | 1471 | 945347 | 0.5016 | 0.0083 |
| keep signed QKV through a switch to cheaper attention and experts | 3393583 | 3368772 | 0 | 6943 | 3400526 | 1.8237 | 0.0293 |
| profile all decoder buckets on private real continuations | 5223939 | 5192218 | 0 | 7936 | 5231875 | 2.6481 | 0.0195 |
| reduce bias in the router partial sums | 10487052 | 10421257 | 0 | 24028 | 10511080 | 5.6560 | 0.0549 |
| separate the 8-row attention layout from the incompatible instruction sequence | 173180 | 172350 | 0 | 110 | 173290 | 0.0800 | 0.0014 |
| audit real-history stage totals and timing medians | 778103 | 774234 | 0 | 538 | 778641 | 0.3622 | 0.0023 |
| compare real text stage gaps and schedule the compact workspace | 1369806 | 1365067 | 0 | 1328 | 1371134 | 0.6371 | 0.0113 |
| integrate high-only sparse expert weights and four-row loads | 2682347 | 2671449 | 0 | 2906 | 2685253 | 1.2720 | 0.0164 |
| validate the combined signed and sparse projections | 3247581 | 3236005 | 0 | 2917 | 3250498 | 1.5037 | 0.0087 |
| share the compact KV expansion across prefill widths | 8010443 | 7917851 | 0 | 15877 | 8026320 | 4.5430 | 0.0369 |
| switch tile geometry inside the fused decoder for the attention stage | 4162778 | 4133558 | 0 | 7100 | 4169878 | 2.1712 | 0.0271 |
| measure projection error and routing through the first global attention visit | 12450324 | 12373515 | 0 | 15643 | 12465967 | 6.1896 | 0.0812 |
| measure row folding at two and four users | 2575062 | 2479841 | 0 | 6926 | 2581988 | 2.0307 | 0.0321 |
| check offset nine-bit KV in the fused 48-visit model | 2040441 | 1998500 | 0 | 7400 | 2047841 | 1.4309 | 0.0298 |
| bound lossless expert packing for an expanded 1M cache | 3009377 | 2981885 | 0 | 6355 | 3015732 | 1.6669 | 0.0269 |
| audit aligned continuations and generated-only position buckets | 10097333 | 10030744 | 0 | 16968 | 10114301 | 5.2237 | 0.0594 |
| design mixed precision cache schedules for 1M | 6059804 | 5991816 | 0 | 14514 | 6074318 | 3.5212 | 0.0409 |
| validate compact middle banks and instrument expert choices | 4825844 | 4790752 | 0 | 8032 | 4833876 | 2.5183 | 0.0202 |
| forecast per-task timeouts using recorded cache hits and measured step costs | 4741473 | 4723127 | 0 | 6567 | 4748040 | 2.2987 | 0.0300 |
| isolate page-boundary feedback after independent 127-token prompts | 12950548 | 12895087 | 0 | 16190 | 12966738 | 6.2493 | 0.0523 |
| fit 40 expert pages in the full-history L1 partition | 4634643 | 4623317 | 0 | 2382 | 4637025 | 2.0352 | 0.0126 |
| fix the missing compute-core callback relocation | 4263718 | 4247179 | 0 | 5653 | 4269371 | 2.0573 | 0.0176 |
| compact two- and four-row activation exchange | 16792828 | 16726082 | 0 | 21835 | 16814663 | 8.0978 | 0.0732 |
| validate compute-core callback addresses offline before queueing variants | 3269616 | 3258883 | 0 | 3617 | 3273233 | 1.5341 | 0.0134 |
| screen signed scaled projections and compact history on both short corpora | 5541545 | 5468462 | 0 | 6555 | 5548100 | 3.0342 | 0.0652 |
| isolate 8-row SDPA geometry from scaled projection operands | 8336042 | 8285158 | 0 | 11689 | 8347731 | 4.1887 | 0.0553 |
| test dense signed scaled QKV after the paired-cache boundary | 6303625 | 6257881 | 0 | 11189 | 6314814 | 3.3167 | 0.0490 |
| share the immutable router weights across prefill rows | 8566739 | 8457141 | 0 | 13131 | 8579870 | 4.7849 | 0.0546 |
| compare transition points on real 32K histories with identical weight allocation | 5648025 | 5605529 | 0 | 11946 | 5659971 | 3.0600 | 0.0305 |
| parallelize masked router projections and selection for short prefill | 5850016 | 5800175 | 0 | 11525 | 5861541 | 3.1798 | 0.0455 |
| fold two and four short rows directly from contiguous stripe transfers | 6915753 | 6863756 | 0 | 12146 | 6927899 | 3.6473 | 0.0468 |
| audit prompt and generated precision separately over the cache sweep | 5290783 | 5247489 | 0 | 7532 | 5298315 | 2.7466 | 0.0309 |
| localize the attention completion signal to the six head reducers | 19778880 | 19671970 | 0 | 28432 | 19807312 | 9.8613 | 0.0773 |
| screen the changed MoE reduction across all visits at tight L1 | 8840400 | 8733091 | 0 | 21064 | 8861464 | 5.1943 | 0.0618 |
| check prefetch of tiny attention terms and direct B2 and B4 assembly | 9104658 | 9029259 | 0 | 17074 | 9121732 | 4.8979 | 0.0512 |
| issue eight contiguous router products at once on prefill | 4495773 | 4459967 | 0 | 10794 | 4506567 | 2.5022 | 0.0254 |
| isolate the effect of lowering precision in each stage after visit 24 | 6751483 | 6647778 | 0 | 11181 | 6762664 | 3.9360 | 0.0540 |
| measure long-context changes at fixed scaled projection weights | 1724850 | 1714196 | 0 | 1413 | 1726263 | 0.8274 | 0.0099 |
| correct the split reader cursor for sharded router columns | 3682028 | 3666996 | 0 | 6353 | 3688381 | 1.8412 | 0.0229 |
| score real-text decode on the timing traces with all five batch buckets | 6320656 | 6293692 | 0 | 8181 | 6328837 | 3.0604 | 0.0681 |
| reduce vector work in offset KV expansion during decode | 6500956 | 6478657 | 0 | 8120 | 6509076 | 3.0947 | 0.0597 |
| size additional prompt traces at 1M and compare resumed requests | 8808555 | 8775802 | 0 | 12707 | 8821262 | 4.2806 | 0.0471 |
| preflight folded experts with direct head arrivals on five decoder widths | 8160344 | 8132776 | 0 | 10054 | 8170398 | 3.8758 | 0.0365 |
| model asynchronous SWE requests and measured tool waits | 4420272 | 4404433 | 0 | 6514 | 4426786 | 2.1490 | 0.0170 |
| qualify folded expert projections against all routes and independent branches | 8559176 | 8510324 | 0 | 10107 | 8569283 | 4.1992 | 0.0261 |
| trace the first B1 divergence at position 512 | 16589798 | 16501340 | 0 | 17306 | 16607104 | 8.0004 | 0.1129 |
| verify the corrected router and time mixed cache with 1M allocated | 3709258 | 3689601 | 0 | 4257 | 3713515 | 1.8034 | 0.0662 |
| repair prefill cache accounting across mixed visits | 3561723 | 3539364 | 0 | 4810 | 3566533 | 1.7870 | 0.0330 |
| integrate exact carry on offset-nine compact visits | 4666760 | 4646737 | 0 | 5030 | 4671790 | 2.2201 | 0.0261 |
| fit additional prompt traces by measuring live state storage | 3218217 | 3196077 | 0 | 8686 | 3226903 | 1.8030 | 0.0349 |
| reserve L1 for prompt and decode semaphores on all traces | 2796102 | 2756458 | 0 | 3176 | 2799278 | 1.5468 | 0.0231 |
| validate the 1472-token scheduling boundary and cost the additional prompt traces | 10469314 | 10396432 | 0 | 14662 | 10483976 | 5.3281 | 0.0442 |
| isolate the folded QKV and tiny head interaction | 1262741 | 1248683 | 0 | 2876 | 1265617 | 0.7270 | 0.0095 |
| time mixed cache with unfolded QKV and folded experts | 3142856 | 3080237 | 0 | 8200 | 3151056 | 2.0610 | 0.0261 |
| compare cache writes across folded input and controller variants | 8980706 | 8903212 | 0 | 14279 | 8994985 | 4.7524 | 0.0372 |
| enforce one producer for folded two- and four-row input | 12197799 | 12106245 | 0 | 20809 | 12218608 | 6.4073 | 0.0528 |
| reuse captured candidate traces for teacher forcing | 3974467 | 3913980 | 0 | 9547 | 3984014 | 2.4314 | 0.0217 |
| audit all 48 prefill and decode visits on both short inputs | 12824580 | 12728863 | 0 | 25843 | 12850423 | 6.8910 | 0.0643 |
| check the full 1M pool with shared expert down weights and live residual slots | 6088846 | 6033259 | 0 | 9102 | 6097948 | 3.2221 | 0.0280 |
| integrate measured wide attention schedules for paired visits | 7172149 | 7129734 | 0 | 14720 | 7186869 | 3.7800 | 0.0294 |
| isolate the visit-10 routing error with folded experts | 22220159 | 22090976 | 0 | 38843 | 22259002 | 11.4236 | 0.1122 |
| preserve the original expert reductions in the first two banks | 12970302 | 12841963 | 0 | 24438 | 12994740 | 7.1410 | 0.0804 |
| audit served teacher buckets and resumed logits | 12478176 | 12401319 | 0 | 25434 | 12503610 | 6.5927 | 0.0623 |
| reduce wide output projection time with resident mask products | 4734738 | 4672164 | 0 | 10750 | 4745488 | 2.7995 | 0.0400 |
| distribute wide WO over 108 workers | 2476762 | 2456018 | 0 | 4809 | 2481571 | 1.3407 | 0.0212 |
| fit twelve prompt shapes and all sampled decoder traces | 3244156 | 3212219 | 0 | 4316 | 3248472 | 1.7130 | 0.0226 |
| index the API checks and precision controls by commit | 10577824 | 10512195 | 0 | 18952 | 10596776 | 5.4880 | 0.0585 |
| restore shared reads and resident scores on unpaired visits | 9095323 | 9038029 | 0 | 16203 | 9111526 | 4.7217 | 0.0419 |
| attribute prefill time by six-visit bank and verify long device clocks | 8998507 | 8952201 | 0 | 20507 | 9019014 | 4.7716 | 0.0552 |
| profile both scaled QKV and signed router on the same 32K teacher | 1826682 | 1818964 | 0 | 1952 | 1828634 | 0.8674 | 0.0074 |
| prepare the release configuration and adapter checks without changing defaults | 5257135 | 5234945 | 0 | 8729 | 5265864 | 2.6207 | 0.0231 |
| compare route changes over every 32K prefix position | 7806569 | 7771909 | 0 | 14426 | 7820995 | 3.9631 | 0.0357 |
| measure ordered expert arithmetic at six and twelve visits | 9361307 | 9332558 | 0 | 10679 | 9371986 | 4.3902 | 0.0443 |
| check ordered prefill against narrow paths at every visit | 3090183 | 3079425 | 0 | 3944 | 3094127 | 1.4756 | 0.0113 |
| reconcile per-bank prefill times with the existing stage profiles | 10907080 | 10829581 | 0 | 14283 | 10921363 | 5.5231 | 0.0702 |
| fit the 108-worker projection to the physical worker grid | 2305012 | 2284221 | 0 | 3795 | 2308807 | 1.2318 | 0.0233 |
| issue the wide QKV masks in groups of four | 4306200 | 4262964 | 0 | 14531 | 4320731 | 2.6323 | 0.0339 |
| test an intermediate cache schedule on reasoning and agent text | 12598582 | 12537698 | 0 | 21327 | 12619909 | 6.3552 | 0.0623 |
| compare long reasoning at two expert and two cache boundaries | 15613429 | 15439642 | 0 | 27357 | 15640786 | 8.6604 | 0.0697 |
| inspect compact KV unpacking and verify late attention at 1M | 2860197 | 2840506 | 0 | 7116 | 2867313 | 1.5784 | 0.0178 |
| make long adapter progress visible and check the first resumed segment | 6689085 | 6625638 | 0 | 11637 | 6700722 | 3.6233 | 0.0253 |
| account for worker prefill time and decode intervals in concurrent evaluation | 3864932 | 3812805 | 0 | 14715 | 3879647 | 2.5307 | 0.0278 |
| check staged device model and async accounting against the integrated run | 11724583 | 11594854 | 0 | 24476 | 11749059 | 6.6548 | 0.0577 |
| separate late expert precision from attention storage | 8902814 | 8826254 | 0 | 20284 | 8923098 | 4.9543 | 0.0458 |
| compare scaled and unscaled QKV on identical long prefixes | 15807945 | 15717800 | 0 | 27891 | 15835836 | 8.1239 | 0.0634 |
| test narrow attention K loops and relative-page prefetch | 9040332 | 9000479 | 0 | 17590 | 9057922 | 4.6226 | 0.0406 |
| test one expanded bank and seven paired KV groups | 8200715 | 8167426 | 0 | 13422 | 8214137 | 4.0702 | 0.0294 |
| integrate masked row distribution and the 108-worker output projection | 8155516 | 8114104 | 0 | 13286 | 8168802 | 4.1084 | 0.0450 |
| reconcile client TTFT, worker time and engine metrics near context capacity | 3225570 | 3215472 | 0 | 4327 | 3229897 | 1.5401 | 0.0228 |
| validate TTFT and decode floors and check long routing profiles | 1396713 | 1364620 | 0 | 2645 | 1399358 | 0.9084 | 0.0497 |
| compare ordered expert prefixes and projection precision on 32K histories | 2098666 | 2069512 | 0 | 4892 | 2103558 | 1.2567 | 0.0354 |
| verify every layer and decode fork on the faster 12-expanded schedule | 3106354 | 3091849 | 0 | 3962 | 3110316 | 1.5113 | 0.0310 |
| test the longest corrected KV schedule that fits 9232 pages | 7110149 | 7066662 | 0 | 11849 | 7121998 | 3.6485 | 0.0438 |
| audit the 22 named API cases across every completed server test | 1271733 | 1265942 | 0 | 1550 | 1273283 | 0.6147 | 0.0109 |
| verify CPU invariants across release layouts, sampling and reporting | 4267572 | 4244933 | 0 | 4959 | 4272531 | 2.0774 | 0.0182 |
| document TP4 launch, hardware limits and reproducible host validation | 1333607 | 1327612 | 0 | 2549 | 1336156 | 0.6810 | 0.0107 |
| compare early ordinary experts with corrected projections | 3426538 | 3411186 | 0 | 4995 | 3431533 | 1.6871 | 0.0226 |
| align diagnostic cache and replay entry points with the selected L1 and sampler settings | 1201380 | 1196279 | 0 | 2572 | 1203952 | 0.6222 | 0.0226 |
| measure unscaled signed QKV at both early expert boundaries | 3439726 | 3430475 | 0 | 4357 | 3444083 | 1.6205 | 0.0632 |
| measure corrected late projections and 42 corrected visits with scaled weights | 8117198 | 8093875 | 0 | 7148 | 8124346 | 3.7101 | 0.0420 |
| bound the memory cost of scoring the full evaluation logs | 1912891 | 1907451 | 0 | 2321 | 1915212 | 0.8993 | 0.0111 |
| measure paired attention loop and bias prefetch schedules | 2429672 | 2420877 | 0 | 3007 | 2432679 | 1.1590 | 0.0181 |
| verify the ordered-direct sampler pilot on the complete 1M cache | 1654694 | 1651253 | 0 | 2358 | 1657052 | 0.7823 | 0.0132 |
| isolate packed correction expansion on the decode critical path | 2400999 | 2383933 | 0 | 4758 | 2405757 | 1.2804 | 0.0327 |
| test saturating unsigned subtraction for tiny corrections | 2190459 | 2183141 | 0 | 4040 | 2194499 | 1.0934 | 0.0300 |
| check the 42-visit cache boundary against two full FP32 prompts | 5066500 | 5055603 | 0 | 4304 | 5070804 | 2.2816 | 0.0492 |
| measure the integrated 32K history and test router signs on the 42-visit layout | 957983 | 955157 | 0 | 1186 | 959169 | 0.4521 | 0.0148 |
| validate progress and deadline estimates from completed SWE trials | 1175191 | 1171536 | 0 | 1849 | 1177040 | 0.5718 | 0.0117 |
| check stage times at six ordered visits with the production cache capacity | 1951395 | 1947006 | 0 | 2114 | 1953509 | 0.8985 | 0.0199 |
| make SWE-10 a checkpoint within the agreed 100 unique trials | 599640 | 598104 | 0 | 1663 | 601303 | 0.3180 | 0.0108 |
| measure integrated real text throughput and trace memory at 32K | 3905982 | 3898647 | 0 | 2342 | 3908324 | 1.7118 | 0.0446 |
| verify the six-ordered path on every layer and independent branch | 3155544 | 3144514 | 0 | 3794 | 3159338 | 1.4978 | 0.0388 |
| separate router sign effects from the 42-visit precision boundary | 3780938 | 3769932 | 0 | 3230 | 3784168 | 1.7252 | 0.0174 |
| check arithmetic, memory and trace sizing for the release candidate | 8862316 | 8805707 | 0 | 10050 | 8872366 | 4.3772 | 0.0399 |
| verify worst-case hybrid page usage at the largest independent served points | 1289798 | 1277104 | 0 | 3219 | 1293017 | 0.7412 | 0.0129 |
| check the 42-visit replay and choose wide attention options | 5599024 | 5554369 | 0 | 8781 | 5607805 | 2.9302 | 0.0404 |
| bind the real-history benchmark to the serving configuration and trace size | 5383926 | 5342196 | 0 | 6904 | 5390830 | 2.7469 | 0.0844 |
| compare direct ordered experts and post-projection corrections at 32K | 2731514 | 2702032 | 0 | 5875 | 2737389 | 1.5517 | 0.0166 |
| test signed routing with twelve ordered visits and one compact input load | 796002 | 779716 | 0 | 2363 | 798365 | 0.5367 | 0.0108 |
| audit exact greedy prefixes between precision settings | 339235 | 334708 | 0 | 2275 | 341510 | 0.2611 | 0.0192 |
| measure the precision contribution of late control and output projections | 3422957 | 3389691 | 0 | 6490 | 3429447 | 1.8816 | 0.0681 |
| align single-engine replay and validation commands with serving memory | 657552 | 652856 | 0 | 1990 | 659542 | 0.3783 | 0.0115 |
| check for earlier expert cutoff effects on the first 128 decisions at 32K | 1733162 | 1724259 | 0 | 2342 | 1735504 | 0.8546 | 0.0490 |
| validate direct ordered products in the one-million-token pool | 826948 | 816643 | 0 | 1655 | 828603 | 0.4753 | 0.0092 |
| bound native PACK integration to compact decode visits | 1708442 | 1696848 | 0 | 2715 | 1711157 | 0.8801 | 0.0212 |
| prepare all nine Terminal-Bench task images and bound concurrency at 900 seconds | 1438252 | 1430736 | 0 | 2762 | 1441014 | 0.7429 | 0.0201 |
| audit the 1M allocation and five resumed fixture comparisons | 4205042 | 4192836 | 0 | 4865 | 4209907 | 1.9694 | 0.0746 |
| measure native PACK saturation on compact KV corrections | 2318731 | 2312510 | 0 | 2662 | 2321393 | 1.0813 | 0.0310 |
| integrate saturating byte corrections into the twelve-visit candidate | 2124146 | 2117344 | 0 | 1863 | 2126009 | 0.9759 | 0.0204 |
| profile signed routing and six ordered visits on a real 32K history | 3816853 | 3805867 | 0 | 3673 | 3820526 | 1.7572 | 0.0698 |
| compare signed router with twelve or eighteen expanded KV visits | 1715587 | 1709376 | 0 | 2184 | 1717771 | 0.8208 | 0.0146 |
| disable unused development routes in the release launcher | 496793 | 495274 | 0 | 1256 | 498049 | 0.2605 | 0.0085 |
| check signed routing against the 32K control and expert sets | 2634183 | 2625684 | 0 | 2093 | 2636276 | 1.2020 | 0.0451 |
| preserve expert order across the entire first recurrent pass | 3764702 | 3752535 | 0 | 3801 | 3768503 | 1.7504 | 0.0387 |
| document the fused program boundaries and link development evidence | 6073619 | 6048272 | 0 | 6137 | 6079756 | 2.8676 | 0.0285 |
| bound batch-specific projection changes and test the serving configuration | 11801191 | 11746773 | 0 | 16534 | 11817725 | 5.7954 | 0.0665 |
| align the standalone SWE drift diagnostic with production weights | 1283079 | 1279836 | 0 | 742 | 1283821 | 0.5676 | 0.0039 |
| verify the tuned wide experts and four-row pipeline before the real-history job | 5562796 | 5550778 | 0 | 3963 | 5566759 | 2.4750 | 0.0450 |
| verify the integrated prompt and decode choices on the complete 32K benchmark | 4667279 | 4650423 | 0 | 5343 | 4672622 | 2.2087 | 0.0395 |
| lock launch defaults and serving cache invariants into CPU tests | 3694421 | 3684971 | 0 | 4607 | 3699028 | 1.7339 | 0.0473 |
| compare both per-visit audits with and without the wide tuning | 1919219 | 1913734 | 0 | 2639 | 1921858 | 0.9149 | 0.0224 |
| test the error jump at visit 36 by restoring late expert and projection precision | 1109985 | 1087554 | 0 | 1134 | 1111119 | 0.6598 | 0.0438 |
| verify candidate configuration and early routed errors against the two FP32 histories | 398383 | 387345 | 0 | 1648 | 400031 | 0.3092 | 0.0190 |
| time the twelve-ordered combined schedule at every real 32K history bucket | 1573955 | 1556124 | 0 | 3789 | 1577744 | 0.9167 | 0.0685 |
| check the 32K continuation, page replay and stage times for the combined schedule | 276457 | 274369 | 0 | 744 | 277201 | 0.1562 | 0.0081 |
| compare every visit and independent fork against the untuned candidate | 541729 | 535081 | 0 | 1567 | 543296 | 0.3299 | 0.0368 |
| evaluate restored late expert and projection precision at fixed KV storage | 582518 | 578592 | 0 | 1484 | 584002 | 0.3222 | 0.0573 |
| run FP32 and cache checks through the deployed adapter | 2701191 | 2685899 | 0 | 3575 | 2704766 | 1.3397 | 0.0349 |
| audit FP32 logit margins and disagreement changes as the six adapter fixtures run | 2270460 | 2256967 | 0 | 5445 | 2275905 | 1.2285 | 0.1021 |
| validate the 131072-token reasoning continuation and generator controls | 1547397 | 1539628 | 0 | 3152 | 1550549 | 0.8041 | 0.0678 |
| check the deployed server with all 22 TTI parameter cases | 3010991 | 2996819 | 0 | 4348 | 3015339 | 1.4860 | 0.2038 |
| measure cold HTTP speed from 128 through 32768 tokens and all five decode buckets | 1176039 | 1169256 | 0 | 2009 | 1178048 | 0.6023 | 0.0238 |
| separate waiting for other prefills from decode time during the cold HTTP sweep | 3698139 | 3663374 | 0 | 6506 | 3704645 | 2.0037 | 0.0407 |
| measure 16 simultaneous 32K prompts and bound further attention and expert speedups | 6012568 | 5876213 | 0 | 18769 | 6031337 | 4.1921 | 0.0745 |
| verify staggered long generations, batched versus solo and continuation versus cold | 4099493 | 4061463 | 0 | 8985 | 4108478 | 2.2882 | 0.0180 |
| run staggered sessions and stage offline kernel probes for the two largest excesses | 6270738 | 6199012 | 0 | 25200 | 6295938 | 4.0614 | 0.0748 |
| run the two short SWE-bench Verified tasks and check reply logs on the deployed worker | 2527260 | 2510086 | 0 | 7202 | 2534462 | 1.4295 | 0.0127 |
| audit page reuse and recomputed prompt rows on the first SWE task | 7525164 | 7480940 | 0 | 19693 | 7544857 | 4.1339 | 0.0543 |
| test 128-token cache checkpoints in the pinned allocator under four-session pressure | 4694319 | 4624168 | 0 | 12959 | 4707278 | 2.9292 | 0.0370 |
| stage page retention and enforce a generated-page hit on session continuation | 5255606 | 5203689 | 0 | 16603 | 5272209 | 3.1609 | 0.0403 |
| measure the actual new prompt work on the live short SWE requests | 3381630 | 3361883 | 0 | 6358 | 3387988 | 1.7570 | 0.0191 |
| stage a key expansion timing comparison while the short SWE pair runs | 2320747 | 2310036 | 0 | 5056 | 2325803 | 1.2119 | 0.0139 |
| queue the ordered expert comparison after the standalone attention job and live evaluations | 2328443 | 2317145 | 0 | 2901 | 2331344 | 1.0709 | 0.1510 |
| check the first long SWE trajectory for progress and repeated calls | 1704329 | 1694800 | 0 | 2474 | 1706803 | 0.6635 | 0.0443 |
| audit the first SWE pass and follow the second trial | 1837764 | 1830698 | 0 | 2327 | 1840091 | 0.7900 | 0.0133 |
| measure the second SWE trajectory and revise the concurrency estimate | 2439029 | 2430784 | 0 | 3505 | 2442534 | 1.1785 | 0.0263 |
| use elapsed time from SWE-10 to set safe concurrency for the remaining 90 | 3939285 | 3929394 | 0 | 5334 | 3944619 | 1.8642 | 0.0372 |
| extend SWE fetch review to installed source and indirect downloads | 2916565 | 2911827 | 0 | 2138 | 2918703 | 1.2218 | 0.1387 |
| run the Terminal-Bench 2.1 subset and finish the second SWE audit | 2582109 | 2558864 | 0 | 4198 | 2586307 | 1.2754 | 0.0436 |
| measure serial Terminal-Bench 2.1 subset after the short SWE audit | 583040 | 547389 | 0 | 2185 | 585225 | 0.5916 | 0.0161 |
| extend long decode calibration during serial Terminal-Bench | 481087 | 475006 | 0 | 1725 | 482812 | 0.3077 | 0.0166 |
| monitor Terminal-Bench 2.1 subset limits and reply quality | 848666 | 840689 | 0 | 2020 | 850686 | 0.4809 | 0.2705 |
| account for interrupted eval streams during Terminal-Bench | 1237578 | 1222166 | 0 | 2940 | 1240518 | 0.7298 | 0.0290 |
| measure serial Terminal-Bench 2.1 task and service outcomes | 1440886 | 1424829 | 0 | 3048 | 1443934 | 0.6634 | 0.0837 |
| stage optional kernel integrations while Terminal-Bench runs | 1943186 | 1900883 | 0 | 3481 | 1946667 | 1.1962 | 0.0101 |
| add full vocabulary equality to the prospective kernel comparison | 2933666 | 2902595 | 0 | 5650 | 2939316 | 1.6356 | 0.0172 |
| monitor Terminal-Bench with the two candidate integrations staged separately | 7002676 | 6940712 | 0 | 23619 | 7026295 | 4.1087 | 0.0665 |
| triage capped replies and verify staged W13 scheduling | 7154273 | 7116101 | 0 | 9591 | 7163864 | 3.5355 | 0.0638 |
| monitor the final two Terminal-Bench trials | 6914705 | 6834397 | 0 | 15552 | 6930257 | 3.8705 | 0.1912 |
| review integrated K expansion and wait for the final task | 248700 | 247966 | 0 | 459 | 249159 | 0.1234 | 0.1501 |
| measure K helper costs and audit the completed Terminal subset | 1053596 | 1048649 | 0 | 1703 | 1055299 | 0.4226 | 0.0187 |
| verify the million-token key expansion trial and prepare integration | 647146 | 644360 | 0 | 1317 | 648463 | 0.3327 | 0.0209 |
| measure paired W13 at 2048 and integrate key helpers for comparison | 525745 | 523697 | 0 | 918 | 526663 | 0.2626 | 0.0085 |
| profile the opt-in decoder and paired prompt schedules | 1217192 | 1209344 | 0 | 1286 | 1218478 | 0.5980 | 0.0209 |
| extend the ordered W13 comparison to 64-token prompt traces | 711505 | 707386 | 0 | 1335 | 712840 | 0.3693 | 0.0131 |
| measure 778fb43be3b on real history with adapter tensor equality | 2857598 | 2845187 | 0 | 3294 | 2860892 | 1.3691 | 0.0821 |
| validate all twelve prompt widths with W13 starting at 64 | 2092748 | 2083340 | 0 | 2877 | 2095625 | 1.0237 | 0.0825 |
| validate the updated serving defaults against all six FP32 datasets | 2360788 | 2354210 | 0 | 2192 | 2362980 | 1.0820 | 0.1891 |
| measure the 22-case TTI suite, HTTP rates and session reuse at 70c002d4a37 | 1737856 | 1732952 | 0 | 2159 | 1740015 | 0.8188 | 0.2090 |
| compare HTTP speed on 70c002d4a37 after 22 of 22 API passes | 1439814 | 1432334 | 0 | 3795 | 1443609 | 0.7846 | 0.1333 |
| verify served determinism and retention at 70c002d4a37 | 928258 | 925128 | 0 | 1054 | 929312 | 0.4373 | 0.0962 |
| measure tool-turn reuse and audit SWE-short at 70c002d4a37 | 2685165 | 2650203 | 0 | 4031 | 2689196 | 1.1826 | 0.2595 |
| audit the second retained SWE task and quantify cache reuse | 2150320 | 2142033 | 0 | 3018 | 2153338 | 0.9165 | 0.2211 |
| monitor retained Terminal-Bench and reprice SWE-100 from six trials | 804294 | 801411 | 0 | 1166 | 805460 | 0.3903 | 0.0082 |
| monitor the retained Terminal subset and prepare SWE-100 auditing | 1021618 | 1017414 | 0 | 1417 | 1023035 | 0.4973 | 0.0096 |
| reconcile task-level scores with service counters and audit evidence | 1253263 | 1248542 | 0 | 2984 | 1256247 | 0.6565 | 0.0266 |
| monitor the nine Pi trials on the selected deployment | 1422645 | 1418534 | 0 | 1423 | 1424068 | 0.5588 | 0.2110 |
| surface valid graded rewards after agent timeouts | 930850 | 929215 | 0 | 843 | 931693 | 0.3775 | 0.0173 |
| monitor retained Terminal trials and investigate timeouts | 3880579 | 3871561 | 0 | 2631 | 3883210 | 1.6024 | 0.9226 |
| finish Terminal-Bench and queue the selected SWE-100 setup | 1494018 | 1488866 | 0 | 1355 | 1495373 | 0.5976 | 0.0882 |
| verify API cases before SWE-100 on 70c002d4a37 | 2841097 | 2678305 | 0 | 4631 | 2845728 | 2.5589 | 0.1916 |
| audit SWE-100 first ten and bound the next B1 decode improvements | 26642924 | 26332960 | 0 | 70849 | 26713773 | 15.5685 | 0.5708 |
| audit long trials and stage the next exact single-user probes | 1230950 | 1190838 | 0 | 5712 | 1236662 | 0.7921 | 1.6660 |
| reconcile SWE-10 timing and verifier outcomes | 644574 | 631788 | 0 | 3060 | 647634 | 0.4774 | 0.1219 |
| audit SWE tasks 11 to 20 and monitor four-worker throughput | 30673750 | 30120587 | 0 | 77322 | 30751072 | 19.5664 | 1.9513 |
| review SWE trials 25 onward with FP32 512K now ready | 430284 | 426001 | 0 | 1390 | 431674 | 0.2603 | 1.1812 |
| audit SWE trial 34 onward and investigate reply flags | 378857 | 374235 | 0 | 764 | 379621 | 0.2172 | 1.4225 |
| audit SWE trial 46 onward and investigate reply flags | 481782 | 476562 | 0 | 1043 | 482825 | 0.2741 | 1.7907 |
| audit SWE trial 59 onward and investigate reply flags | 3374698 | 3026412 | 0 | 4820 | 3379518 | 4.1897 | 1.8337 |
| audit SWE trial 74 onward and investigate reply flags | 3749071 | 3706451 | 0 | 6453 | 3755524 | 1.9496 | 0.0160 |
| prepare additional card-scored text evaluations during SWE | 12392990 | 12232942 | 0 | 41894 | 12434884 | 6.8228 | 0.2757 |
| audit SWE trial 76 onward and investigate reply flags | 1067733 | 1060577 | 0 | 2428 | 1070161 | 0.5786 | 1.7175 |
| audit SWE trial 89 onward and investigate reply flags | 314320 | 312552 | 0 | 667 | 314987 | 0.1658 | 1.4610 |
| measure 1M prefill and every decode bucket on real histories | 5385691 | 5208870 | 0 | 7564 | 5393255 | 3.8007 | 1.4925 |
| compare 512K served adapter and resumed session with FP32 | 3736818 | 3717338 | 0 | 4822 | 3741640 | 1.8357 | 0.4869 |
| time HTTP through the last full prompt at B1 and B16 | 4027361 | 4011678 | 0 | 4025 | 4031386 | 1.8911 | 1.2948 |
| run all 22 API tests then both ARC text samples | 3629034 | 3614299 | 0 | 4661 | 3633695 | 1.7500 | 1.4780 |
| ARC-AGI-2 and FP32 checks of capped, wrong and correct ARC replies | 3356022 | 3347713 | 0 | 3930 | 3359952 | 1.5628 | 1.5006 |
| measure eight MRCR v2 histories and prepare the ARC effort comparison | 915330 | 867569 | 0 | 3457 | 918787 | 0.8674 | 0.0588 |
| measure MRCR and stage an isolated W2 accumulation probe | 1052748 | 1039017 | 0 | 3512 | 1056260 | 0.6659 | 0.6983 |
| triage MRCR v2 source occurrences and measure the last four histories | 269824 | 268582 | 0 | 503 | 270327 | 0.1375 | 1.1645 |
| measure the twelve GraphWalks BFS requests | 596289 | 582870 | 0 | 1959 | 598248 | 0.4189 | 0.0174 |
| measure GraphWalks and make all CPU validation reproducible | 1038033 | 1024657 | 0 | 2708 | 1040741 | 0.6252 | 0.8118 |
| GraphWalks depths four through ten and release checks | 487641 | 482793 | 0 | 1583 | 489224 | 0.2952 | 1.1911 |
| finish GraphWalks depths eight through ten | 401590 | 397594 | 0 | 428 | 402018 | 0.2081 | 1.0132 |
| check FP32 agreement at the tail of all four selected ARC requests | 517796 | 512137 | 0 | 731 | 518527 | 0.2794 | 0.0123 |
| score the ARC tails and verify each 128-position bucket | 656755 | 651963 | 0 | 1885 | 658640 | 0.3745 | 0.0839 |
| measure ARC completion at low effort and 8192 output tokens | 817139 | 805325 | 0 | 1377 | 818516 | 0.4717 | 0.0135 |
| run ARC low effort and stage the 2048-row expert transfer benchmark | 500630 | 497524 | 0 | 1349 | 501979 | 0.2778 | 0.1330 |
| measure ARC completion and compare identical task manifests | 508048 | 506060 | 0 | 1052 | 509100 | 0.2604 | 0.3189 |
| finish the paired ARC-2 comparison | 388076 | 386075 | 0 | 696 | 388772 | 0.1983 | 0.3360 |
| compare separate W2 expert sums with FP32 on short, 32K and SWE | 526609 | 523547 | 0 | 914 | 527523 | 0.2705 | 0.0755 |
| measure W2 timing and exactness across every decode width | 537056 | 534445 | 0 | 828 | 537884 | 0.2678 | 0.0671 |
| time folded 2048-row gate and down transfers with the narrow control | 547952 | 545065 | 0 | 788 | 548740 | 0.2726 | 0.0087 |
| measure all folded controls at 1024 and 2048 rows with both signs | 845396 | 838484 | 0 | 1294 | 846690 | 0.4424 | 0.0128 |
| finish folded prompt controls and prepare B1 expert publication | 1354544 | 1344836 | 0 | 1450 | 1355994 | 0.6736 | 0.0216 |
| verify partial prefill widths with 15-row slots | 310971 | 308898 | 0 | 643 | 311614 | 0.1659 | 0.0061 |
| stage the sliding attention probe alongside the partial row checks | 630284 | 628000 | 0 | 814 | 631098 | 0.3020 | 0.0102 |
| verify the single-token folded activation multicast | 477372 | 475187 | 0 | 451 | 477823 | 0.2256 | 0.0063 |
| time all B1 activation exchanges on five visits | 1649484 | 1639991 | 0 | 1693 | 1651177 | 0.7997 | 0.0281 |
| establish an explicit-flag 32K control for attention and expert traffic | 340889 | 339221 | 0 | 684 | 341573 | 0.1764 | 0.0078 |
| measure control and integrate the compact folded unicast probe | 871344 | 866820 | 0 | 1395 | 872739 | 0.4387 | 0.0562 |
| check sliding attention timing and exact restored rows | 1249766 | 1243775 | 0 | 1392 | 1251158 | 0.6011 | 0.0671 |
| measure compact B1 unicast alone across all five widths | 1678560 | 1668979 | 0 | 2286 | 1680846 | 0.8357 | 0.0652 |
| verify combined sliding and folded unicast in the 32K decoder | 382785 | 381344 | 0 | 541 | 383326 | 0.1857 | 0.0078 |
| verify paired B1 transfers and prepare an opt-in HTTP comparison | 968972 | 965966 | 0 | 1085 | 970057 | 0.4538 | 0.0593 |
| serve both B1 changes with API, speed, concurrency and cache checks | 1187476 | 1181379 | 0 | 2391 | 1189867 | 0.6170 | 0.1613 |
| confirm concurrent outputs against the accepted serving sessions | 605316 | 603586 | 0 | 757 | 606073 | 0.2856 | 0.0907 |
| replay 139 recorded SWE replies through the HTTP teacher with evaluation defaults | 1654357 | 1644923 | 0 | 2463 | 1656820 | 0.8320 | 0.0263 |
| audit the HTTP trajectory and consolidate scored comparisons | 1720262 | 1714058 | 0 | 3535 | 1723797 | 0.8767 | 0.2021 |
| replay the SWE trajectory and prepare direct ARC completion controls | 1548318 | 1543171 | 0 | 2364 | 1550682 | 0.7530 | 0.3032 |
| measure direct ARC on both fixed task lists and audit the complete HTTP replay | 1577379 | 1572562 | 0 | 2019 | 1579398 | 0.7483 | 0.1481 |
| grade direct visible ARC-2 and ARC-1 answers | 1372268 | 1369639 | 0 | 885 | 1373153 | 0.6043 | 0.0571 |
| verify B1 transfers on ten complete teacher fixtures through 131K | 929127 | 924479 | 0 | 1452 | 930579 | 0.4651 | 0.0125 |
| verify the ten B1 fixtures and document the measured launch choices | 1419194 | 1415936 | 0 | 1317 | 1420511 | 0.6451 | 0.1867 |
| repeat the 32K baseline on the final serving code and 192 MiB trace reserve | 1930534 | 1923771 | 0 | 2086 | 1932620 | 0.9071 | 0.0185 |
| cross-check all 16 API reports and profile the default at 32K | 606895 | 573211 | 0 | 2045 | 608940 | 0.5806 | 0.0328 |
| measure ranks and score errors for 32K disagreements on saved adapter logits | 449332 | 440175 | 0 | 1955 | 451287 | 0.3275 | 0.0192 |
| compare 32K errors across arithmetic variants and reconcile device records | 379411 | 370598 | 0 | 2105 | 381516 | 0.3029 | 0.0152 |
| make the long-context rank and KL audit reproducible and test it | 431725 | 426073 | 0 | 2941 | 434666 | 0.3333 | 0.0233 |
| verify the final tables, floor arithmetic, branch limits and costs | 848947 | 837553 | 0 | 3975 | 852922 | 0.5852 | 0.0309 |
| close the 48 hour run and capture final cost | 76016 | 75107 | 0 | 421 | 76437 | 0.0542 | 0.0118 |
| Total (elapsed) | 2660401217 | 2639007661 | 0 | 4981479 | 2665382696 | 1418.6995 | 47.9978 |

<!-- /measured-costs -->

## Work log

The [development log](DEVELOPMENT.md) covers the initial floor measurements, decoder design, early accuracy controls, serving and the first short evaluation. The [precision experiments](PRECISION.md) trace the tests leading to the mixed KV layout. The [device job ledger](DEVICE_RUNS.md) gives revision, time, workload and exit status for each attempt.

### Precision experiments at full depth

[The precision appendix](PRECISION.md) contains the complete chronology, including the control sweeps, expected and observed gains, correctness defects and cost estimates from the first 32K arithmetic study through the masked projection and folded expert work.

The fast schedule at a92f48f87c6 reached 11.0032 ms and 50.92% of the B1 32K DRAM rate. Its accuracy did not qualify it for release. At 706ca7fb41b the more precise paired control reached mean KL .0090705, p95 .018778 and 97.48% top-1 over 436 long positions. Scaled signed QKV with a 24-visit paired prefix at 2d10ce94aef lowered these KL values to .0029376 and .0110902 with the same top-1. Retain the matched continuations and model-written SWE text as independent checks when selecting a candidate.

#### Mixed 1M capacity, ordinary input and folded experts

20483a46a98, .0931 device h. The 9232-page pool left 495164416 bytes per rank after capture. All 15 shared rows and all 15 restored rows passed. At 32K gate-plus-QKV setup and projection cost 7.510 ms at B1 including both mixes, an increase from 5.935 at c97e3aa884e. Experts decreased from 6.028 to 4.849 ms. At B16 the 158.165 ms total decreased to 92.096 ms, of which 50.594 ms is attention including KV and output. Prefill 32.804 s vs 34.133. Largest excess is still experts at 16.808 s. The first 462 teacher positions including the prompt tail gave 436 scored positions at mean KL .005755, p95 .02494 and top-1 95.41%. This regressed 2.07 points vs 706ca7fb41b despite the improvement in mean KL. Do not ship. All three 128-row suffix re-entries were exact.

The recorded waits and lengths simulator with 12 widths gives B1/2/4/8/16 27.783/18.388/15.360/13.176/11.550 hours for 100 runs of the two calibration tasks. The p90 time at 4 users is 2660 s. At 8 users 49 exceed 3000 seconds, all 100 at 16. Keep at most 4 concurrent until a new short calibration. This measurement predates short router columns and shared W2.

### Device protocol incident

At 03:21:59 UTC the attention agent used pytest for a NumPy-only scratch check. Repository discovery imported ttnn outside the job lock. No fixture, device request or board-opening log was reported. During the subsequent 32K replay lsof at 03:22:32 showed only PID 3123590, child of our active runner 3058684. The measurement and all state comparisons completed cleanly. CPU checks now use direct Python or unittest only. Treat timings in this sweep as developmental and rerun release measurements independently.

<details><summary>Per-part floors, elapsed time and gaps at all 30 mixed-cache points plus cold and continued prompts</summary>

## Mixed cache at 20483a46a98

The buffer pool holds 9232 pages per group. QKV is streamed. Expert accumulation uses eight folded classes over the first 36 visits.

### Shared prefixes

The second table under each decode heading gives measured time, useful DRAM time and excess time in microseconds.

| Batch | Cached tokens | Step ms | DRAM ms | Utilization |
|---:|---:|---:|---:|---:|
| 1 | 128 | 17.6722 | 5.0150 | 28.38% |
| 1 | 4,096 | 18.4685 | 5.2176 | 28.25% |
| 1 | 32,768 | 20.5466 | 5.9058 | 28.74% |
| 2 | 128 | 22.3427 | 6.8277 | 30.56% |
| 2 | 4,096 | 23.5187 | 7.7928 | 33.13% |
| 2 | 32,768 | 27.2182 | 8.2049 | 30.14% |
| 4 | 128 | 27.8495 | 9.2478 | 33.21% |
| 4 | 4,096 | 31.9780 | 10.5093 | 32.86% |
| 4 | 32,768 | 38.8492 | 11.6833 | 30.07% |
| 8 | 128 | 35.8232 | 12.7038 | 35.46% |
| 8 | 4,096 | 41.5798 | 13.2984 | 31.98% |
| 8 | 32,768 | 57.4394 | 18.0725 | 31.46% |
| 16 | 128 | 48.5349 | 15.5024 | 31.94% |
| 16 | 4,096 | 60.4107 | 18.5734 | 30.75% |
| 16 | 32,768 | 92.0958 | 28.1138 | 30.53% |

| Batch | Cached tokens | Block mixes + gates + QKV | Attention + O | TP sums + conv | Router + experts | Tail + remaining |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 7515 / 1157 / 6358 | 3718 / 361 / 3358 | 839 / 6 / 833 | 4852 / 3041 / 1810 | 749 / 450 / 298 |
| 1 | 4,096 | 7507 / 1157 / 6350 | 4489 / 563 / 3925 | 886 / 6 / 880 | 4851 / 3041 / 1809 | 735 / 450 / 285 |
| 1 | 32,768 | 7510 / 1157 / 6353 | 6587 / 1252 / 5336 | 829 / 6 / 824 | 4849 / 3041 / 1808 | 771 / 450 / 321 |
| 2 | 128 | 8627 / 1157 / 7470 | 4451 / 379 / 4072 | 910 / 12 / 898 | 7692 / 4830 / 2862 | 664 / 450 / 214 |
| 2 | 4,096 | 8622 / 1157 / 7466 | 5403 / 784 / 4618 | 885 / 12 / 874 | 7851 / 5390 / 2462 | 757 / 450 / 307 |
| 2 | 32,768 | 8605 / 1157 / 7448 | 9468 / 2161 / 7308 | 918 / 12 / 906 | 7488 / 4426 / 3062 | 739 / 450 / 289 |
| 4 | 128 | 9848 / 1157 / 8692 | 5035 / 416 / 4619 | 1273 / 23 / 1250 | 10972 / 7202 / 3771 | 721 / 450 / 271 |
| 4 | 4,096 | 9828 / 1157 / 8672 | 8671 / 1227 / 7445 | 1272 / 23 / 1249 | 11405 / 7653 / 3752 | 801 / 450 / 351 |
| 4 | 32,768 | 9844 / 1157 / 8687 | 16834 / 3979 / 12855 | 1212 / 23 / 1189 | 10176 / 6074 / 4102 | 784 / 450 / 333 |
| 8 | 128 | 11210 / 1157 / 10053 | 5228 / 490 / 4739 | 1848 / 46 / 1802 | 16748 / 10561 / 6187 | 789 / 450 / 339 |
| 8 | 4,096 | 11202 / 1157 / 10045 | 11721 / 2111 / 9610 | 1894 / 46 / 1848 | 15902 / 9534 / 6368 | 861 / 450 / 411 |
| 8 | 32,768 | 11207 / 1157 / 10050 | 27993 / 7616 / 20377 | 1886 / 46 / 1840 | 15593 / 8803 / 6790 | 760 / 450 / 310 |
| 16 | 128 | 12667 / 1157 / 11510 | 6561 / 637 / 5924 | 2980 / 92 / 2888 | 25396 / 13166 / 12230 | 931 / 450 / 480 |
| 16 | 4,096 | 12679 / 1157 / 11522 | 18133 / 3879 / 14254 | 3156 / 92 / 3064 | 25458 / 12995 / 12463 | 985 / 450 / 535 |
| 16 | 32,768 | 12691 / 1157 / 11534 | 50594 / 14889 / 35705 | 3212 / 92 / 3120 | 24658 / 11525 / 13133 | 941 / 450 / 490 |

### Restored final positions

| Batch | Cached tokens | Step ms | DRAM ms | Utilization |
|---:|---:|---:|---:|---:|
| 1 | 127 | 17.7798 | 5.0149 | 28.21% |
| 1 | 4,095 | 18.2045 | 5.2176 | 28.66% |
| 1 | 32,767 | 20.2541 | 5.9057 | 29.16% |
| 2 | 127 | 22.4265 | 6.9207 | 30.86% |
| 2 | 4,095 | 23.2079 | 7.5906 | 32.71% |
| 2 | 32,767 | 27.0366 | 8.2515 | 30.52% |
| 4 | 127 | 28.2039 | 9.7215 | 34.47% |
| 4 | 4,095 | 30.2233 | 10.5481 | 34.90% |
| 4 | 32,767 | 37.6589 | 12.3597 | 32.82% |
| 8 | 127 | 36.4748 | 13.5114 | 37.04% |
| 8 | 4,095 | 39.7758 | 13.6482 | 34.31% |
| 8 | 32,767 | 56.3787 | 19.1454 | 33.96% |
| 16 | 127 | 48.7192 | 16.9775 | 34.85% |
| 16 | 4,095 | 57.9320 | 18.1376 | 31.31% |
| 16 | 32,767 | 90.8872 | 29.4431 | 32.40% |

| Batch | Cached tokens | Block mixes + gates + QKV | Attention + O | TP sums + conv | Router + experts | Tail + remaining |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 127 | 7510 / 1157 / 6353 | 3683 / 361 / 3323 | 816 / 6 / 811 | 4854 / 3041 / 1812 | 917 / 450 / 467 |
| 1 | 4,095 | 7524 / 1157 / 6368 | 4230 / 563 / 3667 | 783 / 6 / 777 | 4841 / 3041 / 1800 | 825 / 450 / 375 |
| 1 | 32,767 | 7520 / 1157 / 6364 | 6299 / 1252 / 5048 | 817 / 6 / 812 | 4842 / 3041 / 1801 | 775 / 450 / 324 |
| 2 | 127 | 8623 / 1157 / 7466 | 4349 / 379 / 3970 | 911 / 12 / 899 | 7730 / 4923 / 2807 | 814 / 450 / 364 |
| 2 | 4,095 | 8632 / 1157 / 7475 | 5111 / 784 / 4327 | 824 / 12 / 813 | 7812 / 5188 / 2624 | 829 / 450 / 379 |
| 2 | 32,767 | 8626 / 1157 / 7469 | 9242 / 2161 / 7081 | 818 / 12 / 806 | 7499 / 4472 / 3027 | 852 / 450 / 402 |
| 4 | 127 | 9846 / 1157 / 8689 | 4947 / 415 / 4531 | 1185 / 23 / 1162 | 11426 / 7676 / 3750 | 800 / 450 / 350 |
| 4 | 4,095 | 9850 / 1157 / 8693 | 6941 / 1226 / 5714 | 1099 / 23 / 1076 | 11446 / 7691 / 3755 | 887 / 450 / 436 |
| 4 | 32,767 | 9850 / 1157 / 8693 | 15086 / 3979 / 11108 | 1163 / 23 / 1140 | 10676 / 6750 / 3925 | 884 / 450 / 434 |
| 8 | 127 | 11197 / 1157 / 10040 | 5085 / 489 / 4596 | 1760 / 46 / 1713 | 17461 / 11370 / 6092 | 972 / 450 / 522 |
| 8 | 4,095 | 11202 / 1157 / 10046 | 10065 / 2111 / 7954 | 1737 / 46 / 1691 | 15914 / 9884 / 6030 | 857 / 450 / 407 |
| 8 | 32,767 | 11206 / 1157 / 10049 | 26312 / 7616 / 18697 | 1676 / 46 / 1630 | 16254 / 9876 / 6377 | 931 / 450 / 481 |
| 16 | 127 | 12676 / 1157 / 11519 | 6165 / 635 / 5530 | 2650 / 92 / 2558 | 26266 / 14643 / 11622 | 962 / 450 / 512 |
| 16 | 4,095 | 12674 / 1157 / 11517 | 16770 / 3879 / 12892 | 2622 / 92 / 2530 | 24821 / 12559 / 12261 | 1045 / 450 / 595 |
| 16 | 32,767 | 12656 / 1157 / 11499 | 49155 / 14889 / 34266 | 2646 / 92 / 2554 | 25405 / 12855 / 12550 | 1026 / 450 / 576 |

### Tokens 0 + 128

Uninstrumented 0.200375 s, 0.982% useful FPU utilization. The second replay took 0.199813 s, with 0.198159 s between stage clocks. Maximum marker 1.451 µs. Maximum rank spread 0.2727 ms.

| Part | Observed ms | FPU ms | DRAM ms | Gap ms |
|---|---:|---:|---:|---:|
| experts | 126.7978 | 1.3107 | 34.3649 | 92.4330 |
| front_qkv | 27.3917 | 0.4723 | 1.5787 | 25.8131 |
| attention | 18.4807 | 0.0159 | 0.1111 | 18.3695 |
| mlp_mix | 9.5202 | 0.0238 | 0.5551 | 8.9651 |
| project | 6.8125 | 0.1430 | 0.3686 | 6.4438 |
| mlp_tp_conv | 4.4030 | 0.0000 | 0.2246 | 4.1784 |
| attn_tp_conv | 4.0633 | 0.0000 | 0.2062 | 3.8571 |
| other | 0.6900 | 0.0015 | 0.4513 | 0.2387 |

### Tokens 0 + 4,096

Uninstrumented 3.717388 s, 1.802% useful FPU utilization. The second replay took 3.710680 s, with 3.682475 s between stage clocks. Maximum marker 1.453 µs. Maximum rank spread 0.7388 ms.

| Part | Observed ms | FPU ms | DRAM ms | Gap ms |
|---|---:|---:|---:|---:|
| experts | 2185.4308 | 41.9430 | 83.3227 | 2102.1081 |
| front_qkv | 587.0317 | 15.1130 | 17.5343 | 569.4974 |
| attention | 490.6913 | 4.5763 | 3.6204 | 486.1149 |
| project | 173.4326 | 4.5756 | 1.8432 | 168.8570 |
| mlp_mix | 94.0549 | 0.7626 | 16.0402 | 78.0147 |
| mlp_tp_conv | 76.8841 | 0.0000 | 7.0874 | 69.7967 |
| attn_tp_conv | 72.7203 | 0.0000 | 6.4976 | 66.2227 |
| other | 2.2295 | 0.0015 | 0.9372 | 1.2923 |

### Tokens 4,096 + 2,048

Uninstrumented 1.898235 s, 1.829% useful FPU utilization. The second replay took 1.896167 s, with 1.882144 s between stage clocks. Maximum marker 1.450 µs. Maximum rank spread 0.4429 ms.

| Part | Observed ms | FPU ms | DRAM ms | Gap ms |
|---|---:|---:|---:|---:|
| experts | 1088.8185 | 20.9715 | 38.4188 | 1050.3998 |
| front_qkv | 293.5956 | 7.5565 | 8.7671 | 284.8285 |
| attention | 289.8481 | 3.5166 | 1.9456 | 286.3315 |
| project | 86.7508 | 2.2878 | 0.9216 | 84.4629 |
| mlp_mix | 47.0237 | 0.3813 | 8.0201 | 39.0037 |
| mlp_tp_conv | 38.3458 | 0.0000 | 3.5450 | 34.8008 |
| attn_tp_conv | 36.6471 | 0.0000 | 3.2501 | 33.3970 |
| other | 1.1149 | 0.0015 | 0.4686 | 0.6463 |

### Tokens 0 + 32,768

Uninstrumented 32.803990 s, 1.874% useful FPU utilization. The second replay took 32.764322 s, with 32.515042 s between stage clocks. Maximum marker 1.457 µs. Maximum rank spread 1.0657 ms.

| Part | Observed ms | FPU ms | DRAM ms | Gap ms |
|---|---:|---:|---:|---:|
| experts | 17412.5262 | 335.5443 | 604.8714 | 16807.6548 |
| attention | 7047.0080 | 115.4947 | 35.3313 | 6931.5133 |
| front_qkv | 4696.6027 | 120.9040 | 140.2741 | 4556.3286 |
| project | 1388.0716 | 36.6048 | 14.7456 | 1351.4667 |
| mlp_mix | 752.2970 | 6.1008 | 128.3213 | 623.9757 |
| mlp_tp_conv | 615.8518 | 0.0000 | 56.7173 | 559.1346 |
| attn_tp_conv | 584.8558 | 0.0000 | 51.9987 | 532.8572 |
| other | 17.8285 | 0.0015 | 7.4978 | 10.3307 |

### Tokens 32,768 + 2,048

Uninstrumented 2.301521 s, 1.921% useful FPU utilization. The second replay took 2.299996 s, with 2.282715 s between stage clocks. Maximum marker 1.446 µs. Maximum rank spread 1.0323 ms.

| Part | Observed ms | FPU ms | DRAM ms | Gap ms |
|---|---:|---:|---:|---:|
| experts | 1103.2624 | 20.9715 | 46.8246 | 1056.4378 |
| attention | 675.7192 | 13.0067 | 2.6337 | 662.7124 |
| front_qkv | 293.4591 | 7.5565 | 8.7671 | 284.6920 |
| project | 86.7176 | 2.2878 | 0.9216 | 84.4298 |
| mlp_mix | 47.0141 | 0.3813 | 8.0201 | 38.9941 |
| mlp_tp_conv | 38.7328 | 0.0000 | 3.5450 | 35.1878 |
| attn_tp_conv | 36.6939 | 0.0000 | 3.2501 | 33.4438 |
| other | 1.1155 | 0.0015 | 0.4686 | 0.6469 |

</details>

**Initial expert reductions.** The 1.01328 ppm router margin at visit 10 changed when we replaced ordered high-mask and separate-low accumulators throughout with the balanced class reduction. To compare the two arithmetics on a shared checkpoint, keep the first two complete six-visit banks on the earlier arithmetic. Retain the fast folded products from visit 12 through the paired extent. Driven by the first divergence, this is an architectural boundary, independent of any prompt or token. Based on isolated costs, expect a B16 penalty of 12 × (1.936 − .648) = 15.46 ms and B1 ~.26 ms. At 2048 this may add only 12 × (22.62 − 21.61) = 12.12 ms. Require full-depth tests and measured accuracy, including unaffected positions. Estimate .055 h agent, .13 device h long teacher comparisons.

**Early expert order.** 713dae6cc26 (.055 h agent including analysis) passes all six mixed layout unit tests, and all fifteen B1 through B16 offline kernel links at visits 0, 23 and 47 passed in .006 h wall. Ordered experts need two initial expanded banks and use the same weights as the folded version. Both layouts are in the device queue.

**Stall in an isolation trial.** fefab0992bb (.0747 device h) warmed the dense-off plan but stalled while warming the cache-off tiny-head variant. The watchdog collected triage, terminated the job and reset the mesh with the 60 s wait. The captured workers were at masked controller up, not head softmax, so cache-off is not established as the cause. No fork comparison was counted from this run. Use a projection-only check with the ordinary controller and separate input variant to isolate the first divergence.

**Adapter score audit.** Estimate .045 agent h. Cross-check per-bucket top-1 and mean KL with totals. Report all matched continuations and generated-only buckets separately from the full populations. Require exact final logits for cold prefill, resumed prefill and teacher-forced decode. Support signed router weights in the full-pool test harness before running a signed candidate.

**Adapter audit.** 3b11dc806a6, .028 h including local fixture reads. Verified positions and counts on all seven fixtures. The two CPU unit tests cover a complete first SWE sample and seven invalid inputs. Validate actual adapter output after capture. The controller stall has since been mapped to replay memory used for both matmul and the activation. The second half must restore the matmul instructions after SFPU use. The candidate already does this with separate controller inputs.

**Small-batch folded products.** At 6ca534ccf93 (.0117 h board) with folded compact inputs, B2 visit savings at 0/5/18/23/47 were 33.21/32.71/31.66/33.12/33.91 µs and B4 16.18/9.52/7.74/12.88/6.59 µs. All ten compared exactly to compact streamed QKV. Project about 1.58/.50 ms per step. All 27 offline TRISC1 images linked for mixed ordered and signed router combined tests. Keep for coupled measurements.

**Wide projection.** The 72-column resident version, full local masks and two input terms, has a 2048-row compute minimum of 64 × 24 × 8 × 2 × 64 / 1350 = 1165.1 µs per rank. The 108-worker minimum is 776.7 µs. The gap to the 1807 µs average over 36 masked and 12 plain visits exceeds 0.5 s at 32K even without balancing the workers. Group four masks in a single call, remove the second SFPU pass and the store and reload of eight partials per wave, and overlap the following wave of inputs. Estimate .035 h analysis and .04 device h for the existing isolated probe. Forecast 20–30% at 2048 on masked visits, .22–.39 s at 32K.

**Balanced projection.** 72 workers do 11 four-tile waves each at 2048. The other 36 do five waves twice, each with a second output column. Their extra weight read costs 3.46 µs at the DRAM floor. Every group of twelve sends two input tile pairs per row. 108 workers × 11 × 384 KiB of activation traffic require at least 4.125 MiB per active receiver. At 30 GB/s per worker that is 144 µs. This should fit under 801 µs of matmul, with the second mask expansion limiting the final group. Target .25–.42 ms per visit below the 72-worker overlapped projection, .14–.24 s at 32K if 36 visits use the masks. Estimate .065 agent h, .04 device h. All 56 possible widths above 256 have exactly one producer for each output tile. Nine host preprocessor checks found identical existing paths when the option is absent. No serving change.

**Trace sizing.** The 19837285b33 run (.0532 device h) warmed all 12 prefill shapes, solving the earlier L1 shortage. Weights per rank took 13,951,401,984 B, pages 19,058,393,088 B, plans 802,733,056 B. Free after eager warmup 223,088,640 B. Generator decode capture requested 136,929,280 B of the 134,217,728 B trace region and raised TT_FATAL before sampler capture. No replay, logit or speed result. Let the watchdog reset and wait. Increase the region in the full-pool test to 192 MiB. An extra 64 MiB still leaves ~156 MB per chip before capture. At a predicted .147 h for the five fixtures in one load, run the full 12 widths with scaled signed QKV, folded B2/B4, expanded/compact/ordinary 12/24/12 attention with carry and ordered/paired/ordinary experts. Use the exact two-processor W13 prefill after the initial banks, measured at 18.688 vs 21.599 ms at 2048 in isolation. Expected savings .233 s at 32K per five folded visits, ~1.12 s for 24.

**Unpaired attention.** The graph correctly suppresses the SFPU casting and resident controls on paired visits, but sfpu_exp is unconditional, so the precision study left the entire fast set off. Try it on only the late bank(s). At b98136ade14 grouped unpaired attention saved 68.729 ms per full visit at 32768+2048 and 1.359 ms per local visit. Assuming linear growth gives a potential ~1.54 s at 32K for two global and ten local unpaired visits, twice that for a 24-visit split. Repeat the original eight comparisons with FP32 previous rows and accurate tau, then check packed and maximum physical pages. Estimate .055 agent h and .05 device h. Independently, the 96-worker query order pairs early and late tasks within a wave but not across waves. At 0+2048, a full visit takes up to 52 task pages on the critical worker vs 34 if balanced. At 32768 the gap is still 18 pages out of over 1000. Bound the gain using actual page rates before changing the order.

**Dispatch bounds.** CPU enumeration (.008 h) confirms 736, 1024 and 2048 cold tokens have global critical workers traversing 10, 14 and 52 pages. Alternating directions across 16-tile waves could reduce those to 6, 9 and 34 with independent workers. The window barriers raise the 2048 value to at least 40. At ~45 µs/page the 18-page difference bounds the global saving near 104 ms for all 32K tokens. The local difference of 9 pages is confined to the first chunk, a further ~31 ms at 85 µs/page. This is below half a percent of the current prefill. Prioritize the unpaired resident path first. Estimate .025 h for the dispatch rule and source checks, .025 device h for physical maximum history under packed trace flags.

**Supplementary stage timing.** At 1M, the old unpaired full-attention slope predicts 2.62 s for one 2048-row visit, close to a 32-bit rollover at 1.35 GHz. The paired path measured 337.912/350.359 ms at 1048064+512 for expanded/compact at cdbda1243d0, projecting ~1.4 s per visit. Preserve all timestamp checks, record upper bits in spare words of the existing 32-byte marker and verify each modular delta with the full clock. Use the same stage records to locate the slowest bank, separating global and sliding attention. No extra kernel or write transaction, and no change to the timed path. Estimate .055 h implementation and .015 h for host fault tests. The next real-history profile is the validation run.

**Marker checks.** Three host tests passed in .006 s. They covered an ordinary rollover, corruption of each of the five fields on the third chip, unsupported intervals, full-bank attribution, repeated records and a missing operation. Elapsed .014 h through implementation and local checks. Shift per-visit times into eight six-visit groups and separate global and sliding-window traffic. The packed attention fallback remains under test. At 7032d04c2fa the pre-fix folded path changed 13652 out of 13824 stripe words on every chip at visit 18. This precedes QKV, consistent with the controller replay fix in 065a1c2da10. Its regression is queued.

### Folded expert arithmetic and signed router at 26bf70c7d4a

Seven cases, both fixtures, .084 device h. Each entry reports KL mean, p95 and percent top-1 against FP32. The changed sets column identifies the first changed visit and input. The token set for each SWE completion consists of the 67 model-written tokens. The mixed schedule is 12 expanded, 24 compact, 12 plain. Split uses 24 expanded, 24 plain.

| Case | Reasoning 553 | Matched 436 | Changed sets | SWE 1066 | Generated 67 | Changed sets |
|---|---|---|---|---|---|---|
| mixed12 | 0.00045965 / 0.00044041 / 100.00 | 0.00033972 / 0.00015663 / 100.00 | 79 at 36,8 | 0.004885 / 0.00061406 / 99.62 | 1.4304e-07 / 8.7047e-07 / 100.00 | 125 at 36,8 |
| split | 0.001331 / 0.0023045 / 99.64 | 0.00072773 / 0.0011038 / 99.77 | 346 at 24,346 | 0.041287 / 0.047292 / 96.90 | 8.5891e-06 / 2.0498e-05 / 100.00 | 1157 at 24,387 |
| mixed12_router | 0.00046952 / 0.00051564 / 100.00 | 0.00035119 / 0.00033397 / 100.00 | 122 at 26,293 | 0.14462 / 0.52023 / 90.53 | 0.00014772 / 0.00059929 / 100.00 | 6821 at 10,149 |
| split24_router | 0.0012864 / 0.0029974 / 99.64 | 0.0007792 / 0.0014995 / 99.77 | 372 at 24,346 | 0.15206 / 0.59121 / 90.53 | 0.0001544 / 0.00062463 / 100.00 | 6883 at 10,149 |
| mixed12_scaled | 0.00049637 / 0.00054483 / 100.00 | 0.00035057 / 0.00033723 / 100.00 | 116 at 26,293 | 0.14488 / 0.52038 / 90.71 | 0.00014645 / 0.00060533 / 100.00 | 6822 at 10,149 |
| mixed12_scaled_router | 0.0004703 / 0.00051409 / 100.00 | 0.00035241 / 0.00035475 / 100.00 | 117 at 26,293 | 0.0058708 / 0.0092491 / 99.06 | 9.6146e-07 / 3.935e-06 / 100.00 | 424 at 25,712 |
| split24_scaled_router | 0.0011048 / 0.0027741 / 99.10 | 0.00052491 / 0.0011549 / 99.08 | 393 at 24,95 | 0.041552 / 0.046529 / 96.81 | 7.0633e-06 / 1.4887e-05 / 100.00 | 1150 at 24,387 |

With ordinary BF16 projection weights, flipping only the router signs changes the last selected expert at visit 10 and input 149. Scaling QKV alone gives the same failure. Doing both moves the first changed set to visit 25 in the mixed layout. Prompt-wide top-1 recovers from 90.71% to 99.06%. All seven agree with FP32 on the 67 generated top choices, so this smaller population alone cannot distinguish these changes. Test the joint change on real 32K history. Forecast .092 h device. Relative to 20483a46a98, shared W2 and W13 save ~5.6 s, attention changes ~2 s at 32K. Expect B1 ~15.7 ms with folded input and output projections and the current controller fix. Use the new per-bank timing checks.

**Serving integration preparation.** Estimate .12 agent h to share one schedule across the adapter, launch memory sizes, accuracy runner and checked full-pool construction. No committed default is changed while comparing candidates. Use a CPU-only schedule test on every visit and every bucket. The release gate includes full teacher controls on the captured adapter, HTTP staggered, uninterrupted and resumed runs, all 22 parameter checks, and a replay of recorded agent work.

**Release configuration draft.** The two CPU-only configurations both passed all 240 per-bucket, per-visit checks. The effective schedules were unchanged when removing four always-dropped switches, CTRL_TINY and MOE_PUSH, AHEAD and CACHE. The early ordered schedule still restores CACHE and AHEAD where required. The draft generator validates page ownership on the constructor side and passes the same widths and memory sizes to the launch and accuracy entry points. .04 agent h so far. The working serving files retain their last API-tested defaults.

**Full prefix check.** Estimate .02 agent h and ~.003 CPU h for 1,572,864 routed token positions per schedule. Compare expert sets on each revisit to the saved FP32 routes and to a uniformly ordered 24-visit control, including the first position where the sets differ.

**Prefix routes.** At 713dae6cc26, using folded experts across the first 24 visits changed 161971 sets vs FP32 and 191778 vs the ordered 2d10ce94aef control. The first difference vs the ordered control is visit 1, position 14334 with only .28312 ppm between the last selected expert and the next one. Preserving order through visit 11 yields 170519 vs FP32 and 105574 vs ordered, beginning at visit 14, position 290. This improved long KL from .0140476/.0331281 to .0040277/.0133121 and agreement from 95.87% to 97.25%. Fewer total set changes need not give better suffix accuracy. Two CPU runs ~2.4 s each, .019 h including scripts.

**First expert bank.** A 6-visit boundary could save six times the order penalty on B16 (~7.7 ms), half the 25.125 ms increase at 128 and about .07 s at 32K. Decouple the expert boundary from the two physical cache boundaries by building a view of the same workspace for each bank. Check the matched reasoning and agentic samples on both sides before longer scoring. Estimate .055 h engineering, .08 device h. The baseline and candidate retain the expanded and unpaired strides.

### Paired and mixed cache with ordered experts at 713dae6cc26

All four 436-position runs agreed bit-for-bit on teacher-forced and resumed suffixes. Device time .1178 h. Prompt seconds are uninstrumented. Each run uses scaled QKV with ordinary router signs. Ordered means preserving the original expert reductions through visit 11. All other visits use the same arithmetic within each cache layout.

| Cache and experts | 128 s | 4096 s | 32768 s | KL mean / p95 / top-1 % |
|---|---:|---:|---:|---|
| split24 | 0.15267 | 2.81963 | 25.64804 | 0.014048 / 0.033128 / 95.87 |
| split24_ordered | 0.17780 | 2.83824 | 25.78253 | 0.0040277 / 0.013312 / 97.25 |
| mixed12_ordered | 0.19319 | 3.32640 | 30.41298 | 0.0029878 / 0.010572 / 97.25 |
| mixed12 | 0.16775 | 3.30761 | 30.28958 | 0.0068718 / 0.028982 / 95.64 |

The 12-visit prefix reduced mean KL 71.3% in the split case and 56.5% in the mixed case, with about .13 s extra prefill at 32K in either case. At 128 the cost was 25.13/25.43 ms. FP32 route differences on all 1,572,864 positions in the mixed case were 170144 vs 174099. The first 12 visits with ordered experts matched the previous 2d10ce94aef split control exactly, then compact pages started at visit 12. The first route difference with that control is at visit 12, position 30728. Even the two best long agreements are 2.75 points below 100% and .23 points below the paired 97.48%. Check generated SWE tokens, per-bucket KL, alternative arithmetic and launch cost before selection. At 34ec99ec03c all 20 host scheduler tests passed including independent boundaries, one formatter pass and .02 h through the last commit hook.

**Narrow consistency.** Next check the 12 ordered then 12 folded then 24 ordinary schedule using the masked, cache-enabled B1 projection and the original 16-row expert layout. Estimate .05 h device based on the previous path comparison. Test every layer on both prompts, exact resumed projections, every 16-row chunk and independent B1 page branches.

**Path harness defect.** 713dae6cc26 ended the separate narrow test before execution (.0093 device h). The optional extra control list was None after the fork diagnostics started constructing control plans eagerly. Supply an empty tuple when the option is omitted. The 16-branch, per-visit, all-logit and resume checks remain unconditional. The host parsed both omitted and explicit trial lists. Repeat the same flags on the corrected version. Estimate .025 agent h and .05 device h.

**Per-bank reporting.** Estimate .03 h CPU, actual .015 h through local tests. Reconcile the 48 visits aggregated by bank with stage totals, including both attention types and each independent 128-token or 2048-token prefill. Tests cover the cold prompt and two consecutive chunks, truncated logs, repeated chunks and inconsistent times. Prompt totals keep the entry and projection cost separate. The eight six-visit banks are indexed by logical visit to make the repeated middle layers visible.

d27c293580e, 43.8 s on device, passed 240 wide and 8 narrow checks. Fused waves took 1.365 ms vs 2.143 ms at 2048 BF16, 1.363 vs 2.135 ms in half, about 85% of the 72-worker arithmetic limit. Equivalent 32K saving ~0.6 s if used on all visits. 5c7c4b90edf failed in 11.3 s before launching the 108-way kernel. The 9-wide helper created a nonexistent eleventh row. Use 99 + 9 workers on the actual 11 by 10 layout, the same coordinates as distributed teams. Estimate 0.015 h of work and 0.018 h on device, same bound.

**QKV issue width.** At 20483a46a98 the 32K input projection and control stage took 4.6966 s across 768 visits (6.115 ms each). A 2048-row masked projection takes at least 64 × 70 × 72 × 16 × 64 / (96 × 1350) = 2548.6 µs if perfectly balanced. The controller, transfers and tail split consume some of the remaining 2.74 s. Try reducing dispatches fourfold in each two-term product using four columns, leaving expansion, ring rotation, signs and reduction order intact. Estimate 0.075 h work plus 0.045 h device, potential 0.4–0.7 s at 32K. Compare every output on all ranks to single-column replication and check the first 32 rows with fp32.

**Adapter capacity at 643740188b9.** Weights, KV and plans per rank used 13951401984, 19058393088 and 802733056 bytes. All 12 prompt widths and ten decode traces fit with 155750400 DRAM and 63430656 trace bytes free. The traces use 137895936 B. All feedback buckets passed. Packing 16 independent 128-token prompts took 1.4515 s vs 2.8582 s serial, exact next logits. Nine partial-page suffixes (96, 160, 192, 224, 736 and compositions of 480, 960, 1472, 1984 padded rows) were exact including a following decode. At 224 and 736, elapsed .2543 and .6283 s vs .4071 and .8948 s. Retain 12 widths and 192 MiB trace space.

**Intermediate cache.** The measured attention and expert cost difference from mixed12 to split24 at 713dae6cc26 is ~4.63 s at 32K. Try 18 visits of expanded KV, 12 compact and 18 ordinary, maintaining the 48-plane budget. Half the measured difference is ~2.3 s and a six-visit boundary change should also reduce B16 time. The original mixed18 trial at 98.41% on agent text used the ordinary QKV weights. Check whether pairing scaled weights with ordered early experts and the faster exact WO variant can improve on that value. Estimate .04 h preparation and .08 device h.

### Adapter at 643740188b9 with 12 ordered expert visits

Device .1297 h including capture, five full checks and replays. All 12 prefill widths, five decode buckets, feedback and final-logit comparisons passed. This uses the signed scaled input matrix and ordinary router. Each 128-row bucket uses absolute positions. The first 32K prompt took 28.063 s before decode. Scoring and replays left DRAM and trace allocations unchanged. All five cold, resumed and final decoded logits were exactly equal within their own fixture.

| Fixture | Population | Positions | Count | Mean KL | p95 KL | Top-1 |
|---|---|---|---:|---:|---:|---:|
| short | all scored | all | 553 | 0.0004710218 | 0.0005457519 | 100.00% |
| short | matched | all | 436 | 0.0003533684 | 0.0003497884 | 100.00% |
| agent_first | all scored | all | 1066 | 0.005320212 | 0.006458866 | 99.25% |
| agent_first | generated | all | 67 | 1.011293e-06 | 3.118275e-06 | 100.00% |
| long | matched | all | 436 | 0.002987795 | 0.01057237 | 97.25% |
| agent10k | generated | all | 512 | 0.0001012835 | 0.0003936131 | 99.80% |
| agent32k | generated | all | 512 | 0.0002827692 | 0.00126672 | 99.61% |

| Fixture | Population | Positions | Count | Mean KL | p95 KL | Top-1 |
|---|---|---|---:|---:|---:|---:|
| short | all scored | 0-127 | 128 | 0.0008320394 | 0.003235153 | 100.00% |
| short | all scored | 128-255 | 128 | 0.001096056 | 0.001054378 | 100.00% |
| short | all scored | 256-383 | 128 | 6.675915e-05 | 0.0003271143 | 100.00% |
| short | all scored | 384-511 | 117 | 2.980198e-05 | 1.592489e-05 | 100.00% |
| short | all scored | 512-639 | 52 | 3.167098e-05 | 0.000193659 | 100.00% |
| short | matched | 0-127 | 11 | 8.602132e-06 | 1.78068e-05 | 100.00% |
| short | matched | 128-255 | 128 | 0.001096056 | 0.001054378 | 100.00% |
| short | matched | 256-383 | 128 | 6.675915e-05 | 0.0003271143 | 100.00% |
| short | matched | 384-511 | 117 | 2.980198e-05 | 1.592489e-05 | 100.00% |
| short | matched | 512-639 | 52 | 3.167098e-05 | 0.000193659 | 100.00% |
| agent_first | all scored | 0-127 | 128 | 0.001046853 | 0.001343558 | 100.00% |
| agent_first | all scored | 128-255 | 128 | 6.353492e-05 | 0.0001166451 | 100.00% |
| agent_first | all scored | 256-383 | 128 | 0.0002871413 | 0.0003575433 | 99.22% |
| agent_first | all scored | 384-511 | 128 | 0.02424455 | 0.001668777 | 100.00% |
| agent_first | all scored | 512-639 | 128 | 0.00101162 | 0.0007961624 | 100.00% |
| agent_first | all scored | 640-767 | 128 | 0.00563094 | 0.02396855 | 100.00% |
| agent_first | all scored | 768-895 | 128 | 0.003974967 | 0.01371629 | 97.66% |
| agent_first | all scored | 896-1023 | 128 | 0.008047436 | 0.06626252 | 96.88% |
| agent_first | all scored | 1024-1151 | 42 | 1.050084e-06 | 1.516678e-06 | 100.00% |
| agent_first | generated | 896-1023 | 25 | 9.461237e-07 | 3.257484e-06 | 100.00% |
| agent_first | generated | 1024-1151 | 42 | 1.050084e-06 | 1.516678e-06 | 100.00% |
| long | matched | 32640-32767 | 1 | 0.002022589 | 0.002022589 | 100.00% |
| long | matched | 32768-32895 | 128 | 0.00731841 | 0.02298329 | 92.97% |
| long | matched | 32896-33023 | 128 | 0.0009874531 | 0.004882102 | 99.22% |
| long | matched | 33024-33151 | 127 | 0.001365502 | 0.004649107 | 98.43% |
| long | matched | 33152-33279 | 52 | 0.001232438 | 0.005632637 | 100.00% |
| agent10k | generated | 10368-10495 | 126 | 0.0002699098 | 0.001233324 | 100.00% |
| agent10k | generated | 10496-10623 | 128 | 3.145982e-05 | 0.0001464782 | 99.22% |
| agent10k | generated | 10624-10751 | 128 | 5.221575e-05 | 0.0001295327 | 100.00% |
| agent10k | generated | 10752-10879 | 128 | 5.563491e-05 | 9.55114e-05 | 100.00% |
| agent10k | generated | 10880-11007 | 2 | 8.399891e-06 | 9.498158e-06 | 100.00% |
| agent32k | generated | 33536-33663 | 54 | 0.0006218942 | 0.002594146 | 100.00% |
| agent32k | generated | 33664-33791 | 128 | 0.0004069539 | 0.00111283 | 100.00% |
| agent32k | generated | 33792-33919 | 128 | 0.0001073673 | 0.0006841769 | 100.00% |
| agent32k | generated | 33920-34047 | 128 | 0.0001327439 | 0.0007084758 | 99.22% |
| agent32k | generated | 34048-34175 | 74 | 0.0003833949 | 0.002140609 | 98.65% |

The 32K matched continuation has 12 top-1 differences from fp32 including nine in the first full bucket. The 2.75 percentage-point gap vs short exceeds the two-point goal, although reversing the fp32 expert summation alone gave 13 differences. Leave the original comparison in effect. Model-written SWE tokens differed at 0/67, 1/512 and 2/512 including the two independent longer continuations.

**Boundary measurements.** Compare 6/12 ordered visits with 18 expanded KV visits, and six ordered visits with 12 expanded. Same long reasoning reference, independent prompts and recorded sets. One ordered bank fewer could save up to 12.5 ms at 128 at the cost of more early set changes. Target a balanced trade on both prompts. Estimate .02 h setup and .094 device h based on 713dae6cc26. Compare to the 12/12 adapter above.

### Resident late attention at 7890db3d4fa

Device .0213 h. All eight output comparisons exact, including an unaligned 2039-row continuation at 32765 on both visits. Both sides used fixed dynamic reductions and Q28 tau. Six complete-page cases below are successive traced milliseconds. The baseline also omits dense-page specialization.

| Visit | Start | Rows | Resident | Original | Saved |
|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 4096 | 6.7597 | 9.4397 | 2.6801 |
| 0 | 4096 | 2048 | 3.4740 | 4.8140 | 1.3400 |
| 0 | 32768 | 2048 | 3.4865 | 4.8223 | 1.3358 |
| 5 | 0 | 4096 | 10.4343 | 20.0687 | 9.6344 |
| 5 | 4096 | 2048 | 6.8082 | 16.4859 | 9.6777 |
| 5 | 32768 | 2048 | 18.3073 | 87.0226 | 68.7154 |

**Compact decoding.** In 72e789bd457, 32K global visits cost 567.41 µs compact vs 351.09 expanded. Four such visits and 20 local ones add 1.36 ms, including read and conversion differences. Check compiled instructions for waste before a candidate change. Estimate .035 h CPU and .035 h device if promising.

**Physical late attention.** a39e15b78f1, .0118 device h. At 1048064 plus 512 rows the last global visit took 105.417 ms vs 645.457 ms. All words matched using dynamic packed metadata and 8192 physical page addresses filled with repeated history. Shared KV traffic was 17.177 GB per chip vs 51.530 GB, floors 33.58/100.68 ms. This checks the kernel and address range only. Retain the late specialization if the model path stays exact.

**Compiled correction loop.** The PACK image for 64-word carry groups contains contiguous 16-bit and byte loads, mask and shift, add, compare, widening multiply-add, select and store. No spills. Both vector-type switches are needed for the widening operation as written. Replacing it with extension and multiply-add requires another eight vector beats to save two scalar instructions, so skip that change. Actual .020 h including native compilation. The larger opportunity is to reduce how many banks require expansion at fixed capacity, subject to both accuracy controls above.

**Long adapter progress.** Estimated .02 h. A 524749-token cold replay uses 8451 physical pages across two users, within 9232. Printing progress only after the full resumed comparison would look idle for much longer than the watchdog. Emit progress for each 16384 completed cold tokens and extend the existing final-logit comparison to the intermediate 17-token append too. This path runs outside serving. No change to the watchdog.

**Worker accounting.** The smoke test estimates prefill share by summing request times, which overlaps across simultaneous clients. Measure prefill entries and returns, decode submission intervals, actual active rows and maximum cache length on the worker instead. Estimate .10 h implementation, .025 h CPU tests, up to ~180 MiB at four million steps. Forecast under 0.1% recording overhead against a 15 ms step, benchmark on CPU first. Enable only when explicitly collecting timings. No text, IDs, seeds or page tables in this stream. Export the same current counters for synchronization, also after each completed prefill. Validate end-to-end with the next serving selection and its 22 API checks.

**Worker timing validation.** The 36-byte worker record took 1.762 µs on average for 200,000 calls on this filesystem with four CPU positions and a fresh layout every 32 calls. All 193750 uninterrupted intervals were recovered using a real QB2 calibration table. Three CPU tests passed, covering incomplete files, count selection, context position after feedback and negative residuals. Estimated cost 0.012% at 15 ms, 144 MB per four million steps. Reader and writer are standalone here. No serving behavior change. The residual estimate includes sampler, queue overhead and differences between the workload and a linear interpolation of per-bucket device times at the longest active context. Prefill intervals include any time blocked on an earlier submission.

### Integrated faster mixed-cache profile at 1ba3bf043c8

Device .08745 h. At B1 32K, block mixing and QKV decreased from 7.510 to 3.795 ms and the total from 20.547 to 16.070 ms, with the same physical capacity. All 15 shared and 15 restored measurements agreed with their solo checks. All three suffix pages were exact. Signed routing and folded experts throughout gave mean KL .010238, p95 .025487 and 97.02% top-1 on 436 positions. Do not promote over 643740188b9. Timings for 128/4096/32768 prompt rows were .1604/3.0245/26.2266 s. The two-task scheduling model with 12 widths at 1/2/4/8/16 users projects 23.30/16.34/14.27/12.32/10.72 hours for 100 tasks, 4-user p90 2459 s. At 8 users 49 would exceed 3000 s. Keep concurrency 4 as the leading option.

**Late expert arithmetic.** The measured six-visit banks with folded experts at 24–29 and 30–35 cost 1.806 and 1.816 seconds each in expert work on the same 32K prefix. The two subsequent banks use ordinary high and low products and cost .591 and .586 s each. Keep attention storage and all early arithmetic fixed. Test ordinary products after the fourth and fifth banks, predicting ~2.44 and 1.22 s savings respectively. Also test retaining precise output and gate products on the last two banks independently of this change. No weight conversion. The earlier full middle-bank substitution first changed a SWE set at visit 13 and is excluded. Estimate .055 h to prepare, .07 h device, require the same accuracy checks before using it.

<details><summary>Full integrated experiment and per-bank timing at 1ba3bf043c8</summary>


## Faster mixed-cache experiment at 1ba3bf043c8

The 9232-page pool has 12 expanded, 24 compact and 12 ordinary visits. Signed scaled QKV and router, folded expert accumulation through the first 36 visits, compact head rows, pairwise input sharing, resident ordinary attention.

### Shared prefixes

The second table under each decode heading gives measured time, useful DRAM time and excess time in microseconds.

| Batch | Cached tokens | Step ms | DRAM ms | Utilization |
|---:|---:|---:|---:|---:|
| 1 | 128 | 13.2120 | 5.0150 | 37.96% |
| 1 | 4,096 | 14.0112 | 5.2176 | 37.24% |
| 1 | 32,768 | 16.0696 | 5.9058 | 36.75% |
| 2 | 128 | 20.4811 | 6.8277 | 33.34% |
| 2 | 4,096 | 21.6200 | 7.7850 | 36.01% |
| 2 | 32,768 | 25.3309 | 8.2126 | 32.42% |
| 4 | 128 | 27.1848 | 9.2478 | 34.02% |
| 4 | 4,096 | 31.2241 | 10.4860 | 33.58% |
| 4 | 32,768 | 38.1851 | 11.7222 | 30.70% |
| 8 | 128 | 35.8293 | 12.7349 | 35.54% |
| 8 | 4,096 | 41.5295 | 13.3062 | 32.04% |
| 8 | 32,768 | 57.3765 | 18.0958 | 31.54% |
| 16 | 128 | 48.9734 | 15.5646 | 31.78% |
| 16 | 4,096 | 60.8528 | 18.6201 | 30.60% |
| 16 | 32,768 | 92.5095 | 28.1138 | 30.39% |

| Batch | Cached tokens | Block mixes + gates + QKV | Attention + O | TP sums + conv | Router + experts | Tail + remaining |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 3790 / 1157 / 2633 | 3064 / 361 / 2703 | 818 / 6 / 812 | 4847 / 3041 / 1806 | 693 / 450 / 243 |
| 1 | 4,096 | 3795 / 1157 / 2638 | 3826 / 563 / 3262 | 854 / 6 / 848 | 4848 / 3041 / 1807 | 689 / 450 / 238 |
| 1 | 32,768 | 3795 / 1157 / 2638 | 5866 / 1252 / 4614 | 880 / 6 / 874 | 4850 / 3041 / 1808 | 679 / 450 / 229 |
| 2 | 128 | 6754 / 1157 / 5598 | 4377 / 379 / 3998 | 941 / 12 / 929 | 7700 / 4830 / 2870 | 709 / 450 / 259 |
| 2 | 4,096 | 6754 / 1157 / 5597 | 5389 / 784 / 4604 | 900 / 12 / 888 | 7869 / 5382 / 2488 | 708 / 450 / 258 |
| 2 | 32,768 | 6742 / 1157 / 5585 | 9473 / 2161 / 7312 | 890 / 12 / 878 | 7501 / 4433 / 3068 | 726 / 450 / 276 |
| 4 | 128 | 9169 / 1157 / 8012 | 5051 / 416 / 4635 | 1215 / 23 / 1192 | 10990 / 7202 / 3789 | 759 / 450 / 309 |
| 4 | 4,096 | 9174 / 1157 / 8018 | 8679 / 1227 / 7453 | 1218 / 23 / 1195 | 11360 / 7629 / 3730 | 793 / 450 / 343 |
| 4 | 32,768 | 9173 / 1157 / 8016 | 16778 / 3979 / 12799 | 1252 / 23 / 1229 | 10172 / 6113 / 4059 | 810 / 450 / 360 |
| 8 | 128 | 11141 / 1157 / 9984 | 5254 / 490 / 4764 | 1795 / 46 / 1749 | 16758 / 10592 / 6166 | 881 / 450 / 431 |
| 8 | 4,096 | 11141 / 1157 / 9984 | 11727 / 2111 / 9616 | 1934 / 46 / 1888 | 15921 / 9542 / 6379 | 807 / 450 / 356 |
| 8 | 32,768 | 11139 / 1157 / 9982 | 28003 / 7616 / 20387 | 1803 / 46 / 1757 | 15579 / 8827 / 6752 | 854 / 450 / 403 |
| 16 | 128 | 13053 / 1157 / 11896 | 6563 / 637 / 5926 | 3119 / 92 / 3026 | 25467 / 13228 / 12239 | 772 / 450 / 322 |
| 16 | 4,096 | 13056 / 1157 / 11899 | 18164 / 3879 / 14284 | 3221 / 92 / 3129 | 25526 / 13041 / 12485 | 885 / 450 / 435 |
| 16 | 32,768 | 13049 / 1157 / 11892 | 50598 / 14889 / 35708 | 3180 / 92 / 3088 | 24669 / 11525 / 13144 | 1015 / 450 / 564 |

### Restored final positions

| Batch | Cached tokens | Step ms | DRAM ms | Utilization |
|---:|---:|---:|---:|---:|
| 1 | 127 | 13.2403 | 5.0149 | 37.88% |
| 1 | 4,095 | 13.7193 | 5.2176 | 38.03% |
| 1 | 32,767 | 15.8117 | 5.9057 | 37.35% |
| 2 | 127 | 20.4949 | 6.9207 | 33.77% |
| 2 | 4,095 | 21.3689 | 7.5906 | 35.52% |
| 2 | 32,767 | 25.1395 | 8.2437 | 32.79% |
| 4 | 127 | 27.5611 | 9.7215 | 35.27% |
| 4 | 4,095 | 29.6564 | 10.5947 | 35.73% |
| 4 | 32,767 | 36.9573 | 12.2975 | 33.27% |
| 8 | 127 | 36.3303 | 13.5114 | 37.19% |
| 8 | 4,095 | 39.8815 | 13.6948 | 34.34% |
| 8 | 32,767 | 56.4161 | 19.1843 | 34.01% |
| 16 | 127 | 49.1284 | 16.9775 | 34.56% |
| 16 | 4,095 | 58.3434 | 18.2153 | 31.22% |
| 16 | 32,767 | 91.1867 | 29.4276 | 32.27% |

| Batch | Cached tokens | Block mixes + gates + QKV | Attention + O | TP sums + conv | Router + experts | Tail + remaining |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 127 | 3796 / 1157 / 2639 | 3016 / 361 / 2655 | 820 / 6 / 815 | 4853 / 3041 / 1812 | 755 / 450 / 305 |
| 1 | 4,095 | 3794 / 1157 / 2637 | 3538 / 563 / 2974 | 785 / 6 / 779 | 4840 / 3041 / 1799 | 763 / 450 / 313 |
| 1 | 32,767 | 3800 / 1157 / 2643 | 5625 / 1252 / 4374 | 766 / 6 / 760 | 4848 / 3041 / 1807 | 773 / 450 / 323 |
| 2 | 127 | 6769 / 1157 / 5612 | 4329 / 379 / 3950 | 908 / 12 / 897 | 7738 / 4923 / 2814 | 751 / 450 / 301 |
| 2 | 4,095 | 6767 / 1157 / 5610 | 5126 / 784 / 4341 | 863 / 12 / 851 | 7809 / 5188 / 2622 | 805 / 450 / 355 |
| 2 | 32,767 | 6767 / 1157 / 5610 | 9236 / 2161 / 7076 | 838 / 12 / 827 | 7488 / 4464 / 3024 | 810 / 450 / 360 |
| 4 | 127 | 9170 / 1157 / 8013 | 4939 / 415 / 4524 | 1142 / 23 / 1119 | 11423 / 7676 / 3747 | 888 / 450 / 437 |
| 4 | 4,095 | 9170 / 1157 / 8013 | 6994 / 1226 / 5768 | 1244 / 23 / 1221 | 11460 / 7738 / 3722 | 789 / 450 / 338 |
| 4 | 32,767 | 9174 / 1157 / 8017 | 15084 / 3979 / 11105 | 1147 / 23 / 1124 | 10618 / 6688 / 3929 | 936 / 450 / 485 |
| 8 | 127 | 11139 / 1157 / 9982 | 5127 / 489 / 4639 | 1742 / 46 / 1696 | 17452 / 11370 / 6082 | 870 / 450 / 419 |
| 8 | 4,095 | 11140 / 1157 / 9983 | 10088 / 2111 / 7977 | 1636 / 46 / 1590 | 15997 / 9931 / 6066 | 1021 / 450 / 571 |
| 8 | 32,767 | 11140 / 1157 / 9983 | 26281 / 7616 / 18665 | 1680 / 46 / 1633 | 16322 / 9915 / 6407 | 994 / 450 / 544 |
| 16 | 127 | 13047 / 1157 / 11890 | 6214 / 635 / 5579 | 2604 / 92 / 2512 | 26293 / 14643 / 11650 | 970 / 450 / 520 |
| 16 | 4,095 | 13048 / 1157 / 11892 | 16748 / 3879 / 12869 | 2649 / 92 / 2557 | 24886 / 12637 / 12248 | 1012 / 450 / 562 |
| 16 | 32,767 | 13046 / 1157 / 11889 | 49137 / 14889 / 34248 | 2619 / 92 / 2527 | 25313 / 12839 / 12474 | 1071 / 450 / 621 |

### Tokens 0 + 128

Uninstrumented 0.160418 s, 1.226% useful FPU utilization. The second replay took 0.156916 s, with 0.155167 s between stage clocks. Maximum marker 1.446 µs. Maximum rank spread 0.0512 ms.

| Part | Observed ms | FPU ms | DRAM ms | Gap ms |
|---|---:|---:|---:|---:|
| experts | 82.7020 | 1.3107 | 34.3571 | 48.3449 |
| front_qkv | 29.1503 | 0.4723 | 1.5787 | 27.5716 |
| attention | 17.9407 | 0.0159 | 0.1111 | 17.8296 |
| mlp_mix | 9.3987 | 0.0238 | 0.5551 | 8.8435 |
| project | 6.8170 | 0.1430 | 0.3686 | 6.4483 |
| mlp_tp_conv | 4.3619 | 0.0000 | 0.2246 | 4.1372 |
| attn_tp_conv | 4.1076 | 0.0000 | 0.2062 | 3.9014 |
| other | 0.6890 | 0.0015 | 0.4513 | 0.2377 |

### Tokens 0 + 4,096

Uninstrumented 3.024472 s, 2.214% useful FPU utilization. The second replay took 3.024125 s, with 2.985713 s between stage clocks. Maximum marker 1.451 µs. Maximum rank spread 1.0954 ms.

| Part | Observed ms | FPU ms | DRAM ms | Gap ms |
|---|---:|---:|---:|---:|
| experts | 1500.3507 | 41.9430 | 83.3460 | 1417.0047 |
| front_qkv | 634.4552 | 15.1130 | 17.5343 | 616.9210 |
| attention | 429.0787 | 4.5763 | 3.6204 | 424.5023 |
| project | 173.3717 | 4.5756 | 1.8432 | 168.7961 |
| mlp_mix | 93.1097 | 0.7626 | 16.0402 | 77.0695 |
| mlp_tp_conv | 78.9737 | 0.0000 | 7.0874 | 71.8863 |
| attn_tp_conv | 74.1451 | 0.0000 | 6.4976 | 67.6475 |
| other | 2.2287 | 0.0015 | 0.9372 | 1.2915 |

### Tokens 4,096 + 2,048

Uninstrumented 1.543119 s, 2.250% useful FPU utilization. The second replay took 1.541180 s, with 1.521437 s between stage clocks. Maximum marker 1.443 µs. Maximum rank spread 1.3987 ms.

| Part | Observed ms | FPU ms | DRAM ms | Gap ms |
|---|---:|---:|---:|---:|
| experts | 749.4209 | 20.9715 | 38.3410 | 711.0799 |
| front_qkv | 317.2456 | 7.5565 | 8.7671 | 308.4785 |
| attention | 244.2581 | 3.5166 | 1.9456 | 240.7415 |
| project | 86.7016 | 2.2878 | 0.9216 | 84.4138 |
| mlp_mix | 46.5810 | 0.3813 | 8.0201 | 38.5609 |
| mlp_tp_conv | 38.9923 | 0.0000 | 3.5450 | 35.4473 |
| attn_tp_conv | 37.1225 | 0.0000 | 3.2501 | 33.8724 |
| other | 1.1154 | 0.0015 | 0.4686 | 0.6468 |

### Tokens 0 + 32,768

Uninstrumented 26.226605 s, 2.344% useful FPU utilization. The second replay took 26.212334 s, with 25.864540 s between stage clocks. Maximum marker 1.509 µs. Maximum rank spread 3.4335 ms.

| Part | Observed ms | FPU ms | DRAM ms | Gap ms |
|---|---:|---:|---:|---:|
| experts | 11969.1434 | 335.5443 | 604.4826 | 11364.6608 |
| attention | 5441.9977 | 115.4947 | 35.3313 | 5326.5030 |
| front_qkv | 5075.5135 | 120.9040 | 140.2741 | 4935.2394 |
| project | 1387.4997 | 36.6048 | 14.7456 | 1350.8949 |
| mlp_mix | 744.9179 | 6.1008 | 128.3213 | 616.5967 |
| mlp_tp_conv | 630.5601 | 0.0000 | 56.7173 | 573.8429 |
| attn_tp_conv | 597.0736 | 0.0000 | 51.9987 | 545.0749 |
| other | 17.8340 | 0.0015 | 7.4978 | 10.3362 |

### Tokens 32,768 + 2,048

Uninstrumented 1.793034 s, 2.465% useful FPU utilization. The second replay took 1.791877 s, with 1.767494 s between stage clocks. Maximum marker 1.453 µs. Maximum rank spread 1.8177 ms.

| Part | Observed ms | FPU ms | DRAM ms | Gap ms |
|---|---:|---:|---:|---:|
| experts | 748.3278 | 20.9715 | 46.8480 | 701.4799 |
| attention | 490.9383 | 13.0067 | 2.6337 | 477.9316 |
| front_qkv | 317.2869 | 7.5565 | 8.7671 | 308.5198 |
| project | 86.7030 | 2.2878 | 0.9216 | 84.4152 |
| mlp_mix | 46.5814 | 0.3813 | 8.0201 | 38.5613 |
| mlp_tp_conv | 39.2797 | 0.0000 | 3.5450 | 35.7347 |
| attn_tp_conv | 37.2612 | 0.0000 | 3.2501 | 34.0112 |
| other | 1.1153 | 0.0015 | 0.4686 | 0.6467 |

### 32K bank breakdown in milliseconds

| Visits | front_qkv | sliding | project | attn_tp_conv | mlp_mix | experts | mlp_tp_conv | global | Total ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0–5 | 602.224 | 287.099 | 200.119 | 75.978 | 88.779 | 1768.180 | 78.565 | 389.709 | 3490.653 |
| 6–11 | 621.868 | 287.144 | 200.196 | 75.713 | 49.648 | 1787.232 | 79.093 | 389.620 | 3490.514 |
| 12–17 | 636.718 | 393.784 | 200.268 | 75.013 | 55.158 | 1801.627 | 79.606 | 400.997 | 3643.171 |
| 18–23 | 660.129 | 393.766 | 200.228 | 74.215 | 128.073 | 1813.272 | 79.147 | 400.922 | 3749.752 |
| 24–29 | 673.861 | 393.777 | 200.142 | 73.935 | 133.980 | 1805.865 | 79.061 | 400.922 | 3761.543 |
| 30–35 | 659.977 | 393.785 | 200.187 | 73.613 | 128.136 | 1815.920 | 79.835 | 400.900 | 3752.353 |
| 36–41 | 568.326 | 276.497 | 93.223 | 73.529 | 99.979 | 590.730 | 77.520 | 178.236 | 1958.041 |
| 42–47 | 652.410 | 276.550 | 93.137 | 75.076 | 61.164 | 586.319 | 77.732 | 178.291 | 2000.680 |

</details>

### Early ordering at 34ec99ec03c

Six schedules and both complete prompts, .0770 device h. Mean KL / p95 KL / top-1 %. Changed sets are a count then the first visit and input index. The masked mixed12 schedule preserves expanded, compact and ordinary attention for 12, 24 and 12 visits respectively. Split24 has no compact stage. The scaled cases use power-of-two scaling and binary16 QKV. The final row uses ordinary signed BF16.

| Case | Reasoning 553 | Matched 436 | Changed sets | SWE 1066 | Generated 67 | Changed sets |
|---|---|---|---|---|---|---|
| mixed12_scaled_order6 | 0.00046033 / 0.00047508 / 100.00 | 0.00034039 / 0.00020776 / 100.00 | 84 at 36,8 | 0.0052848 / 0.0059383 / 99.34 | 1.1969e-06 / 5.1322e-06 / 100.00 | 343 at 25,712 |
| mixed12_scaled_order12 | 0.00047102 / 0.00054575 / 100.00 | 0.00035337 / 0.00034979 / 100.00 | 117 at 26,293 | 0.0053202 / 0.0064589 / 99.25 | 1.0113e-06 / 3.1183e-06 / 100.00 | 351 at 25,712 |
| split24_order6 | 0.0013333 / 0.0029888 / 99.64 | 0.00083478 / 0.0015325 / 99.77 | 359 at 24,346 | 0.040005 / 0.039695 / 96.81 | 7.5521e-06 / 8.9239e-06 / 100.00 | 1058 at 24,387 |
| split24_order12 | 0.0010126 / 0.002235 / 100.00 | 0.00067772 / 0.0011389 / 100.00 | 324 at 24,346 | 0.041933 / 0.042886 / 97.00 | 7.3644e-06 / 9.9451e-06 / 100.00 | 1078 at 24,387 |
| mixed12_scaled_router_order6 | 0.00054613 / 0.00093676 / 100.00 | 0.00044844 / 0.00077585 / 100.00 | 262 at 20,485 | 0.0051987 / 0.00535 / 99.16 | 1.2036e-06 / 4.3878e-06 / 100.00 | 331 at 25,712 |
| mixed12_order6 | 0.00055938 / 0.00097651 / 100.00 | 0.00043109 / 0.00062726 / 100.00 | 217 at 20,485 | 0.0035357 / 0.00064343 / 99.53 | 1.3008e-07 / 6.3254e-07 / 100.00 | 118 at 36,8 |

For mixed12 the six ordered visits with scaling improve short top-1 on the full SWE exchange by one position relative to twelve, with all scored reasoning predictions equal. The unscaled version reached 99.53% and moved the first changed set from visit 25 to 36 on SWE but from 36 to 20 on the 553-position input. Require the long continuation and independent histories to resolve this. Estimate .015 h setup and .065 h on device to time six and twelve ordered visits using the original projection representation. Compare to the corresponding scaled sweep and check exact suffix re-entry. Both use the same 48-plane capacity. At B1 the independent fix to SFPU replay in 065a1c2da10 passed nine comparisons and 72 exact rank snapshots (.0129 device h). The staged timing and hybrid adapter passed ten CPU tests and a mock sequence of a two-token prefill, one full reload and one resident step. An initial mock returned three-dimensional logits to the host interface, fixed by giving it the generator's required two-dimensional shape.

**Narrow attention.** At 1ba3bf043c8 the 32K B16 attention and WO stage took 50.598 ms vs a 14.889 ms DRAM floor. A mixed12 decode has 30 paired sliding visits and six paired global visits. The critical worker traverses up to 30×5 + 6×129 = 924 pages at B16 and 30×1 + 6×9 = 84 pages at B1. Six four-step low-term products per page issue 24 separate math calls. Use the same non-row-MOP K loop as the eight high masks. Saving ~30 cycles per omitted call predicts .37 ms per B16 step, .034 ms at B1. On relative pages, try preparing the next QK after releasing the score ring, before PV. At B16 the window visits alone have up to 120 extra overlaps worth ~.36 ms at 3 µs each. Require separate KV read engines. Estimate .06 h development and .05 h device, no additional L1 or format changes.

### Ordered path and expanded worker grid

At c9f395b1b29 (.0451 h device) all 579 reasoning and 1066 SWE input rows produced identical routes and logits with full-width prefill and narrow chunks. Every independent B1 branch matched B16. The 24 paired plus 24 ordinary schedule still has excessive arithmetic error. Both prompts have zero differing expert sets until visit 24. The median SWE output error increases from 4.488 ppm to 558.291 ppm at that visit. Narrow B1/B16 at 512 tokens were 12.303/56.272 ms and at 1024 were 12.416/58.691 ms. This is a diagnostic using the 24-visit cache transition.

**Cache boundary at 42.** Test one expanded bank, six compact and one ordinary, with ordered experts in the first six visits only. Moving one more transition later costs about 1.8 s at 32K from the bank measurements and ~.8 ms at B1 32K. The step in residual error at the 24-visit switch and the 32K top-1 gap justify a higher-precision test. Keep the 48-plane capacity, check every bank against the physical cache and reject any ordered range that would cross into compact storage. Estimate .03 h preparation and .06 device h.

<details><summary>All 48 visits against fp32 at c9f395b1b29</summary>

Each row gives changed top-eight expert sets, median relative attention residual error, median relative
layer output error and largest relative layer output error. Errors are parts per million against FP32.
The reasoning and SWE prompts have 579 and 1066 input positions respectively. Visits start at zero.

- short mean KL / p95 KL / top-1 percent 0.0010126 / 0.002235 / 100.00
- agent_first mean KL / p95 KL / top-1 percent 0.041933 / 0.042886 / 97.00

| Visit | Sets | Residual | Output | Peak | SWE sets | SWE residual | SWE output | SWE peak |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 1.607 | 2.077 | 11.3 | 0 | 1.649 | 2.243 | 8.9 |
| 1 | 0 | 2.004 | 1.957 | 7.0 | 0 | 2.039 | 2.048 | 8.0 |
| 2 | 0 | 1.807 | 1.851 | 5.1 | 0 | 1.852 | 1.903 | 5.3 |
| 3 | 0 | 1.742 | 1.796 | 5.8 | 0 | 1.749 | 1.873 | 7.4 |
| 4 | 0 | 1.682 | 1.705 | 4.8 | 0 | 1.718 | 1.751 | 10.4 |
| 5 | 0 | 1.743 | 1.671 | 5.9 | 0 | 1.736 | 1.758 | 8.4 |
| 6 | 0 | 1.407 | 1.565 | 3.5 | 0 | 1.469 | 1.653 | 4.2 |
| 7 | 0 | 1.887 | 1.945 | 5.8 | 0 | 1.974 | 2.104 | 5.7 |
| 8 | 0 | 2.183 | 2.346 | 6.8 | 0 | 2.199 | 2.398 | 6.1 |
| 9 | 0 | 2.527 | 2.751 | 8.6 | 0 | 2.497 | 2.775 | 9.0 |
| 10 | 0 | 2.786 | 2.755 | 9.5 | 0 | 2.663 | 2.696 | 8.9 |
| 11 | 0 | 3.350 | 3.333 | 14.1 | 0 | 3.015 | 3.082 | 13.2 |
| 12 | 0 | 3.843 | 4.069 | 17.7 | 0 | 3.747 | 4.139 | 18.1 |
| 13 | 0 | 4.290 | 4.204 | 19.5 | 0 | 4.163 | 4.127 | 20.0 |
| 14 | 0 | 4.272 | 4.123 | 21.8 | 0 | 4.063 | 4.106 | 25.1 |
| 15 | 0 | 4.074 | 3.814 | 22.8 | 0 | 3.892 | 3.816 | 26.2 |
| 16 | 0 | 3.463 | 3.194 | 18.6 | 0 | 3.385 | 3.251 | 23.3 |
| 17 | 0 | 2.936 | 1.931 | 13.3 | 0 | 2.961 | 1.936 | 21.6 |
| 18 | 0 | 1.841 | 2.099 | 16.7 | 0 | 1.976 | 2.271 | 49.1 |
| 19 | 0 | 2.144 | 2.206 | 21.2 | 0 | 2.238 | 2.362 | 55.0 |
| 20 | 0 | 2.406 | 2.574 | 29.9 | 0 | 2.477 | 2.649 | 53.0 |
| 21 | 0 | 2.703 | 3.001 | 39.4 | 0 | 2.722 | 3.045 | 90.8 |
| 22 | 0 | 3.205 | 3.315 | 46.1 | 0 | 3.082 | 3.422 | 91.5 |
| 23 | 0 | 3.902 | 4.428 | 54.2 | 0 | 3.795 | 4.488 | 129.4 |
| 24 | 1 | 642.750 | 577.735 | 83524.4 | 2 | 589.651 | 558.291 | 202076.0 |
| 25 | 1 | 592.228 | 551.154 | 145829.2 | 4 | 575.747 | 551.684 | 208648.5 |
| 26 | 4 | 661.004 | 614.977 | 140754.6 | 8 | 661.662 | 653.208 | 155985.1 |
| 27 | 4 | 595.720 | 541.453 | 131433.1 | 8 | 661.136 | 621.168 | 122739.8 |
| 28 | 2 | 503.559 | 468.380 | 97162.0 | 8 | 590.633 | 562.700 | 95772.0 |
| 29 | 0 | 480.284 | 383.827 | 53854.7 | 6 | 558.796 | 442.880 | 76696.7 |
| 30 | 5 | 355.506 | 316.879 | 93220.4 | 21 | 449.413 | 417.449 | 85519.5 |
| 31 | 5 | 382.218 | 381.485 | 64862.5 | 16 | 537.241 | 539.016 | 73721.6 |
| 32 | 3 | 425.544 | 431.309 | 71656.1 | 26 | 608.640 | 618.222 | 79532.1 |
| 33 | 5 | 473.949 | 497.302 | 63833.8 | 26 | 747.497 | 814.964 | 116749.9 |
| 34 | 6 | 602.749 | 603.368 | 88826.0 | 26 | 985.229 | 1058.009 | 124955.4 |
| 35 | 6 | 977.384 | 1017.480 | 81818.0 | 37 | 1516.585 | 1647.648 | 206153.4 |
| 36 | 11 | 1416.426 | 1419.466 | 177925.4 | 48 | 2339.488 | 2634.826 | 218981.1 |
| 37 | 19 | 1984.715 | 1954.487 | 159378.7 | 55 | 3272.948 | 3354.150 | 251830.4 |
| 38 | 24 | 3734.874 | 3531.141 | 167001.3 | 53 | 3993.137 | 3939.098 | 511060.7 |
| 39 | 24 | 3746.740 | 3486.108 | 163428.3 | 65 | 3752.957 | 3559.705 | 752997.8 |
| 40 | 19 | 4609.206 | 4130.835 | 290068.5 | 73 | 3840.913 | 3570.832 | 1175959.6 |
| 41 | 28 | 4740.667 | 4063.278 | 197988.1 | 66 | 4201.511 | 3371.919 | 1220116.3 |
| 42 | 22 | 3395.578 | 4325.308 | 187427.4 | 46 | 4038.455 | 5013.104 | 1091742.6 |
| 43 | 28 | 4056.741 | 4494.128 | 215086.5 | 69 | 4916.650 | 5572.448 | 1048516.5 |
| 44 | 23 | 4382.106 | 4505.304 | 417732.2 | 94 | 5176.804 | 5782.412 | 923268.3 |
| 45 | 25 | 4670.043 | 5291.926 | 580818.1 | 102 | 5984.596 | 6792.108 | 921263.8 |
| 46 | 29 | 6263.738 | 6083.448 | 540980.5 | 98 | 6848.338 | 6488.389 | 1076385.1 |
| 47 | 30 | 6499.269 | 6156.422 | 485162.0 | 121 | 8129.039 | 8073.981 | 954897.7 |

</details>

**Balanced projection at 7d51fee3556.** In .0075 device h, all 140 wide and four narrow comparisons passed, worst relative error 4.568 ppm against fp32. Median µs over four visits. Each 108-worker result assigns the short last section of rows to 36 workers computing two columns each. Use fused wave issue with 108 workers at 512 and above, and fused waves at 72 workers on the short widths. The 108-worker saving on the 36 precise visits is ~.177 s at 32K vs 72 workers, or .637 s vs the original projection. At 2048 the minimum on the busiest worker is 11/16 of 1.1651 ms or .8010 ms. The measured wave result is 77% of that rate.

| Rows | Original | Block 72 | Block 108 | Pair 72 | Pair 108 | Wave 72 | Wave 108 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 288 | 435.76 | 316.39 | 303.16 | 325.93 | 316.10 | 330.90 | 308.37 |
| 512 | 571.42 | 403.44 | 335.24 | 410.46 | 342.33 | 398.36 | 335.00 |
| 736 | 838.36 | 566.18 | 485.12 | 572.91 | 490.30 | 550.54 | 476.52 |
| 1024 | 1090.29 | 715.79 | 598.96 | 741.00 | 595.79 | 717.57 | 582.87 |
| 2048 | 2145.23 | 1355.88 | 1031.57 | 1402.28 | 1065.87 | 1348.24 | 1040.17 |

### Grouped input projection at 5b9a526c6d3

Device .0332 h. All output comparisons passed on all four chips, maximum QKV relative error 1.737 ppm on the fp32 control rows. Each replicated grouped result was measured alongside its single-column reference. Distributed single-column trials ran first on the same seeded inputs. Times in µs.

| Rows | Visit | Replicated | Replicated four columns | Distributed | Distributed four columns |
|---:|---:|---:|---:|---:|---:|
| 128 | 0 | 427.62 | 427.42 | 420.52 | 415.15 |
| 128 | 5 | 844.17 | 832.35 | 490.7 | 490.24 |
| 128 | 18 | 1419.74 | 1405.2 | 699.85 | 704.73 |
| 128 | 23 | 1434.78 | 1442.12 | 714.32 | 747.31 |
| 128 | 47 | 910.7 | 912.07 | 524.24 | 531.25 |
| 512 | 0 | 1365.7 | 1375.7 | 1068.6 | 1070.52 |
| 512 | 5 | 2950.11 | 2954.86 | 1263.23 | 1294.99 |
| 512 | 18 | 5208.17 | 5198.03 | 1878.08 | 1883.12 |
| 512 | 23 | 5305.06 | 5296.63 | 1910.45 | 1916.53 |
| 512 | 47 | 3223.97 | 3205.38 | 1375.44 | 1381.06 |
| 2048 | 0 | 5054.3 | 5047.3 | 3871.5 | 3934.46 |
| 2048 | 5 | 11398.1 | 11347.8 | 4654.48 | 4705.1 |
| 2048 | 18 | 20378.8 | 20338.67 | 6960.75 | 7021.17 |
| 2048 | 23 | 20785.99 | 20686.66 | 7151.3 | 7214.9 |
| 2048 | 47 | 12341.36 | 12276.71 | 5052.63 | 5095.88 |

Weighting the 2048-row front by 20 single-input, 4 plain final and 24 refinement visits, the projection goes from 314.50 to 315.62 ms per chunk. The 0.4–0.7 s forecast at 32K was wrong. Reject the grouped switch. Retain the exact measurements and test distributed rows on ordinary masked visits, where masking changes the tradeoff relative to 0531c68f956. Current observed saves per 2048-row visit are 1.18 ms with one input and 6.74–7.29 ms on three. Forecast .82 s across 32K. At 128 apply it only to the three-input plain visits given the 7 µs margin for single input. Also take the balanced WO change worth .64 s. Estimate .03 h setup plus .09 h device. Compare stage clocks with 1ba3bf043c8 but expect six ordered expert visits to add some time and the ordinary router signs to change the selected experts.

**Served accounting.** Estimate .065 h engineering and testing to compute the 128/128 tier and floors and check the full HTTP table against independent per-call, sampling and engine totals. The release layout has 48 planes over eight banks. Short and long runs should give the same analytic decode bytes for a single input as 24 expanded and 24 ordinary visits, since each bank comprises five windowed and one full-context layer. The maximum valid 128-token generation prompt is 1048448 at B1. At B16 use 65408 per user plus 128 generated per user for the same total global capacity.

### Three expanded and two compact banks at 79dcf7c6ce8

Full prefill comparison, .0701 device h. Cells give mean KL / p95 KL / top-1 %. Changed sets give the total and the first visit and position. All five use interleaved WO at paired visits. The mixed12 control reproduces the earlier precision matrix and adapter scores exactly.

| Case | Reasoning 553 | Matched 436 | Changed sets | SWE 1066 | Generated 67 | Changed sets |
|---|---|---|---|---|---|---|
| mixed18_scaled_order12 | 0.00035966 / 0.00065632 / 100.00 | 0.00016894 / 0.00040803 / 100.00 | 219 at 31,375 | 0.011493 / 0.01766 / 98.50 | 9.1688e-07 / 4.3465e-06 / 100.00 | 562 at 25,712 |
| mixed18_scaled_order6 | 0.00032199 / 0.0006179 / 100.00 | 0.00013984 / 0.0002142 / 100.00 | 148 at 32,100 | 0.0087517 / 0.01709 / 98.41 | 1.2249e-06 / 9.4037e-06 / 100.00 | 587 at 25,712 |
| mixed18_order12 | 0.00034003 / 0.00067915 / 99.82 | 0.00015906 / 0.00041667 / 99.77 | 182 at 32,100 | 0.010698 / 0.011916 / 98.59 | 2.1619e-07 / 1.7121e-06 / 100.00 | 441 at 30,205 |
| mixed18_scaled_router_order12 | 0.00016866 / 0.00050897 / 100.00 | 0.00017517 / 0.00046409 / 100.00 | 217 at 26,293 | 0.14501 / 0.5741 / 90.81 | 0.00013763 / 0.00055129 / 100.00 | 6864 at 10,149 |
| mixed12_scaled_order12 | 0.00047102 / 0.00054575 / 100.00 | 0.00035337 / 0.00034979 / 100.00 | 117 at 26,293 | 0.0053202 / 0.0064589 / 99.25 | 1.0113e-06 / 3.1183e-06 / 100.00 | 351 at 25,712 |

Ordinary signed router weights outperformed the extra sign transformation on the first SWE exchange. The latter changed a set at visit 10 on input 149. None of the other three 30-paired-visit configurations reached the top-1 or KL values of the 36-paired-visit configuration on the agent prompt. The six-visit ordered version lowered short reasoning mean KL at the cost of roughly four times as many expert set changes on the complete SWE sample as with the original unscaled six-visit case.

**Reporting.** Six CPU tests check the worker journal, client consistency, rejection of incomplete counters and equivalence of the 18 mixed-cache bandwidth calculations (six input lengths and three physical layouts) to the analytical floor. For B16 at capacity the total prompt plus output limit is 1048576 global tokens, with separate room in the worker for sliding history. Report the actual per-user lengths. The TTI convention uses rounded effective-active 5.4B and physical 26.4B parameters from the pinned card.

**Long prefix check.** At 6b50464382d the first configuration with 18 expanded visits and 12 ordered expert visits scored 97.02% on the masked 436 positions (mean KL .004356, p95 .014732) in 26.864 s of prompt execution. Its first change from 2d10ce94aef split24 on the 32K prefix was visit 14, position 290. Of 1,572,864 expert sets, 171072 differed from CPU and 104533 from split24. Binned comparison of the three scheduled cases follows when all have completed. The additional CPU analysis is estimated .05 h.

**Prompt and decode agreement.** Repeat tests.path_precision with the six-ordered 12/24/12 cache schedule of 3b861876e8d. The projection grid, compact B2/4 layout, new ordered prefix, narrow reducer and shared expert input need verification in combination. Estimate .05 device h, .02 h setup. Require independent solo histories, batch branches, resumed logits and all expert sets to match the full-width path. Retained serial prompt execution for diagnostics without packed outputs in the temporary adapter draft. The revised draft passed all 240 visit/bucket combinations and ten hybrid adapter tests.

#### Ordered prefix at 6b50464382d

Device time .1115 h, route and score analysis .028 h. Signed scaled QKV, measured with expert ID recording on a 32K prefix. Every case matched cold and resumed logits at the end of the teacher-forced suffix. These bucket counts begin with the final prompt logit. There are 436 masked predictions overall.

| Schedule | 128 s | 4K s | 32K s | Mean KL | p95 | Top-1 % | 128-position buckets, matches / scored |
|---|---:|---:|---:|---:|---:|---:|---|
| mixed18_ordered | 0.1807 | 2.9307 | 26.8635 | 0.00435639 | 0.0147322 | 97.02 | 1/1, 121/128, 125/128, 125/127, 51/52 |
| mixed18_first | 0.1699 | 2.8827 | 26.5061 | 0.00429079 | 0.0157546 | 96.79 | 1/1, 118/128, 126/128, 126/127, 51/52 |
| mixed12_first | 0.1803 | 3.0830 | 28.4691 | 0.00405408 | 0.0157864 | 96.79 | 1/1, 120/128, 125/128, 125/127, 51/52 |

The six-visit ordered schedules with 18 and 12 expanded visits had 132331 and 133546 changed sets versus CPU. Both first diverged from the 24-visit ordered split baseline at visit 7, position 23963. Fewer differences cumulatively than the twelve-visit variant did not translate to better top-1. All three are below the 98% target. Agreement in the first 128-token bucket accounts for most of the deficit.

**Long test with 42 paired visits.** Keeping corrections on six more visits costs about 1.8 s at 32K, potentially recovering the early suffix misses associated with late residual error. Test a 6/36/6 layout on the 32K input, signed BF16 QKV, six ordered visits, the exact 108-worker projection grid and resident ordinary attention. Estimate .02 h setup, .07 device h. Cross-check with the short matrix before accepting any long improvement.

**API results cross-check.** Reconstruct the nine groups and all 22 distinct parameter cases from the completed TTI reports and their recorded revisions. Estimate .035 h engineering. Validate both the case names and the pass/failure counts. Preserve the earlier failure classifications and evidence, including failed startups and discovery errors that have no test report.

The seven report files for completed TTI suites contain the expected nine parameter groups with 22 distinct case names per suite, complete start/end timestamps and 154 results. Pass counts 18, 14, 11, 22, 22, 22 and 22 agree with the earlier classification index. The [API section](#api-parameter-checks) now includes a case matrix. Analysis took .012 h.

**Pre-release host tests.** Estimate .05 h for a CPU-only validation of the model's layout, metrics, reporting and scheduling tests and the independent evaluation and serving harness tests. Use explicit Python test module selection without repository test discovery. Keep all device imports inside the device runner.

**CPU checks at 75b475c1ce6.** Ran 105 tests from 26 modules including the seven compact-cache checks and the six offline evaluation harness checks. All passed in 2.308 s after imports. The guard against ttnn imports did not fire. Repeated as documented using Python unittest (92 plus 6) and the byte-cache entry point (7), elapsed .017 h total including setup. Offline GPQA cases use a synthetic CSV and local stub and contribute no benchmark score. Estimate .04 h for the model entry guide.

**Model entry guide.** The [README](README.md) records the TP4 launch command, original checkpoint, cache capacity, device checks and CPU-only test commands. All local document links resolved. Estimated .04 h, actual .013 h. The guide distinguishes independent served prompts from private-page forks.

**Serving diagnostics.** Several offline launchers still use the static L1 sizes from the first 128 MiB serving configuration. Stage matching production sizes for replay and cache regressions, account for the expanded history in the static capacity check and ensure the parallel sampler used in the served controls is selected. Preserve legacy sizing for the independent hybrid_wide kernel trial. Estimate .045 h.

**Diagnostic setup.** The staged accuracy controls use hybrid pages, a 9232-page physical pool and INKLING_FILTER_PARALLEL=1 as in the serving adapter. The older two-layout trial still reserves 512 MiB of trace space. Strengthened the independent static allocator test to account for the exact plane count and 32-bit history. At 305153b1987 the proposed full-graph attention options passed the 240 scheduling checks, ten CPU hybrid tests and worker counters test. .018 h staging and review.

#### Where to stop using corrected expert products

At 3c65a712a0b, .0639 device h. All six configurations use twelve ordered expert visits and scaled signed QKV. Each row names the first visit using ordinary expert products. The proj rows retain corrected O and controller projections on the final twelve visits. The score columns show mean and p95 KL and top-1 percent.

| Case | Reasoning 553 | Matched 436 | Changed sets | SWE 1066 | Generated 67 | Changed sets |
|---|---|---|---|---|---|---|
| mixed12_late36_base | 0.00047102 / 0.00054575 / 100.00 | 0.00035337 / 0.00034979 / 100.00 | 117 at 26,293 | 0.0053202 / 0.0064589 / 99.25 | 1.0113e-06 / 3.1183e-06 / 100.00 | 351 at 25,712 |
| mixed12_late30_base | 0.00059789 / 0.00061922 / 100.00 | 0.00048137 / 0.00049407 / 100.00 | 162 at 26,293 | 0.0056936 / 0.0076109 / 98.87 | 9.5268e-07 / 5.5244e-06 / 100.00 | 365 at 25,712 |
| mixed12_late24_base | 0.00068954 / 0.001088 / 100.00 | 0.00036494 / 0.00021607 / 100.00 | 212 at 26,84 | 0.020819 / 0.020313 / 97.94 | 3.9071e-06 / 8.9181e-06 / 100.00 | 729 at 25,669 |
| mixed12_late24_proj | 0.001172 / 0.0021168 / 99.82 | 0.0004105 / 0.00054514 / 99.77 | 231 at 26,84 | 0.020789 / 0.022098 / 98.03 | 4.017e-06 / 9.5435e-06 / 100.00 | 753 at 25,669 |
| mixed12_late30_proj | 0.00035541 / 0.00055698 / 100.00 | 0.00020749 / 0.00040291 / 100.00 | 156 at 26,293 | 0.0027015 / 0.0068441 / 98.87 | 9.5208e-07 / 1.594e-06 / 100.00 | 343 at 25,712 |
| mixed12_late36_proj | 0.00046771 / 0.00049116 / 100.00 | 0.00034985 / 0.00022002 / 100.00 | 107 at 26,293 | 0.0053313 / 0.0059167 / 99.06 | 9.858e-07 / 4.2667e-06 / 100.00 | 340 at 25,712 |

The 24-visit choice changed more than twice as many SWE sets as the 36-visit alternative and increased whole-request mean KL almost fourfold. Keeping the late projections made little difference to that regression. Moving the boundary from 36 to 30 is a closer call. The added projections halved mean KL to .00270 versus .00569 for the same cutoff, but whole-request top-1 stayed below the 36-visit control. Retain corrected experts through visit 35 pending the long comparison. No change to the serving adapter in this experiment.

**32K scale decision.** At 67a733cc382 the unscaled six-visit prefix measured 26.843 s versus 28.469 at 6b50464382d, with 95.18% versus 96.79% top-1. The campaigns differ also in the resident unpaired attention schedule (separately checked for equality). The unscaled change did not meet the accuracy goal. The first expert difference was at visit 0, position 11220, gap .5066 ppm. There were 244853 differences total, with seven in the first six visits vs none with scaling. Compiled 20 narrow variants of the unscaled schedule with the head loop and bias prefetch without link failures (.009 CPU h). This is not an acceptance test.

**Full graph attention and precision.** Estimate .04 h setup and .20 h on the device to replay the scaled twelve-visit control, two late projection variants (36 and 30 corrected expert visits), and the six-ordered prefix with 42 corrected visits. The 32K+512 global and local measurements at 1622569a969 improved from 11.613 and 1.009 to 9.313 and .773 ms. The upper estimate at 32K is 16 chunks × (6 global × 4 × 2.30 plus 30 local × 4 × .236) ms, or 1.34 s. The early global chunks are shorter so expect less. Require the same suffix logits across continuation modes in addition to comparing the precision bounds. A single ordered projection pair after the boundary costs ~.2 s in exchange for .00270 rather than .00569 whole-request mean KL in the short 30-expert test. This sweep also tests the extra attention stages with full model cache allocation.

**SWE evaluation memory bound.** The two-task smoke run logged 37 MiB of replies and approximately six million prompt IDs. At the same size per trial, 100 trials would produce ~1.8 GiB of JSON and 300 million integers. A list of 300 million Python integers and pointers can alone cost ~10 GiB. Replace whole-file splitting and decoding in the score path with a line-at-a-time scan and retain only usage and timings after flagging a reply. Do not alter the archived replies, scoring populations, audit rules or engine. Estimate .04 h. Compare the entire raw and audited JSON summaries on the existing run and measure peak resident memory.

The streaming scorer returned an identical summary on all 139 logged replies, including raw and audited intervals, flags, task results and server metrics. In separate Python processes peak RSS fell from 236560 to 25088 KiB (89.4% less) and elapsed time from .6500 s to .4314 s. Seven offline tests passed, including invalid trailing JSON after a valid response containing a Unicode line separator. .011 h implementation and verification. This changes only evaluation postprocessing.

#### Ordinary signed BF16 QKV on long inputs, 67a733cc382

Device .0765 h. Both early expert choices matched cold and resumed suffix logits exactly. The twelve ordered visits improved top-1 by ten tokens over six. They still changed 213043 expert sets against CPU and raised mean KL from .002988 at 713dae6cc26 to .010283. Prefer scaled weights.

| Schedule | 128 s | 4K s | 32K s | Mean KL | p95 | Top-1 % | 128-position buckets, matches / scored |
|---|---:|---:|---:|---:|---:|---:|---|
| mixed12_first | 0.1725 | 2.9720 | 26.8429 | 0.0100925 | 0.0248959 | 95.18 | 1/1, 115/128, 123/128, 125/127, 51/52 |
| mixed12_ordered | 0.1834 | 3.0162 | 27.1877 | 0.0102828 | 0.0210238 | 97.48 | 1/1, 120/128, 126/128, 126/127, 52/52 |

**Pilot with twelve ordered visits.** At 67a733cc382 the independent low-product path on the signed expert probe passed all 128 B16 slabs and full 2048-row products with no differences. Median 128/2048 costs were 3811/18660 vs 4795/22755 µs. The 76f96d74eed opt-in keeps cached B1. The 12-visit prefill bound is 11.8 ms at 128, .786 s at 32K. Test in the full 9232-page memory plan with the parallel device sampler, scaled signed QKV, corrected controller, 108-worker WO, local row stripes, edge and grouped attention and twelve prompt widths. Twenty-four compact-correction visits sit between twelve expanded and twelve ordinary visits. Time and check all 553/436 reasoning, 1066/67 SWE and two later 512-token populations against 643740188b9. Fifteen distinct narrow builds across the five decoder buckets linked in .0061 h and all 240 CPU schedule cases passed. Estimate .18 device h and .04 h for launcher, audit and comparison.

**Decode correction cost.** At c65629516b4 the 4K global B16 paired control took 481.54 µs expanded and 1073.31 µs compact. Four compact global visits account for about 2.37 ms added per step. Examine the B16 32K gap, expand engine, overlap and prior correction experiments before choosing another build. Estimate .06 h analysis.

**Saturating correction.** The current PACK vector loop uses shift, compare, mask, add, zero selection and widening multiply-add. Test an unsigned saturating subtraction from the exponent field with the extra code bit intact. Set the opposite sign with a masked vector addition. The encoder always writes a zero code on tiny operands. The only differences allowed after SrcA truncation are the signs of exact zeros. Exhaust the finite high words and all valid codes, then check all K/V, projection and final output comparisons against fully expanded words on the board. Saving one eight-beat operation per 64 elements in two 128 × 128 matrices saves up to 4096 cycles or 3.03 µs per page. The 12/24/12 schedule has 20 compact sliding and four compact global visits. This gives .17 ms B1 and 1.87 ms B16 at 32K. Estimate .06 h development and .06 device h.

Host validation of the saturating path covered both signs, each finite high word and every valid correction payload. All eight CPU byte checks passed, including the explicit zero payload invariant. The opt-in affects only the isolated probe. Check all seven shapes for exact cache, projection and output equality before any full-graph change.

#### Narrow paired attention at c65629516b4

Device .0746 h. Times in µs per isolated attention call. All 56 combinations matched the expanded reference in the projection, KV and output checks. The long probe used all 8192 physical page addresses with repeated content. Loop groups the four K products. Ahead overlaps the next QK with the relative page.

| Visit | Context | Batch | KV | Control | Loop | Ahead | Both |
|---:|---:|---:|---|---:|---:|---:|---:|
| 0 | 2048 | 1 | expanded | 59.65 | 58.77 | 59.24 | 59.96 |
| 0 | 2048 | 1 | packed | 99.55 | 99.75 | 93.51 | 93.67 |
| 5 | 4096 | 16 | expanded | 481.54 | 481.97 | 495.70 | 501.19 |
| 5 | 4096 | 16 | packed | 1073.31 | 1065.22 | 1070.69 | 1063.91 |
| 5 | 32768 | 1 | expanded | 255.37 | 248.40 | 248.30 | 245.44 |
| 5 | 32768 | 1 | packed | 568.63 | 568.93 | 564.72 | 568.93 |
| 0 | 2048 | 16 | expanded | 233.30 | 234.00 | 241.55 | 241.55 |
| 0 | 2048 | 16 | packed | 385.24 | 380.66 | 382.53 | 384.03 |
| 5 | 4096 | 4 | expanded | 210.35 | 205.46 | 204.86 | 200.86 |
| 5 | 4096 | 4 | packed | 369.95 | 369.13 | 369.20 | 370.45 |
| 5 | 32768 | 16 | expanded | 2749.98 | 2743.59 | 2759.31 | 2761.99 |
| 5 | 32768 | 16 | packed | 7472.86 | 7468.81 | 7463.15 | 7481.54 |
| 5 | 1048448 | 1 | expanded | 5244.57 | 5230.04 | 5229.56 | 5234.91 |
| 5 | 1048448 | 1 | packed | 14694.13 | 14686.52 | 14682.16 | 14675.99 |

Multiplying the local timings by 10 expanded and 20 packed visits, and the global timings by 2 expanded and 4 packed visits, gives these savings in µs for the corrected stages. They are estimates from the isolated program, excluding the twelve ordinary visits.

| Batch and context | Control | Loop | Ahead | Both |
|---|---:|---:|---:|---:|
| B1 32768 | 5372.76 | 17.54 | 154.68 | 133.16 |
| B1 1048448 | 71853.16 | 64.30 | 202.80 | 206.38 |
| B16 4096 | 15294.12 | 116.10 | −46.14 | −60.00 |
| B16 32768 | 45429.20 | 113.58 | −8.12 | −117.04 |

The predicted .37 ms B16 benefit did not materialize, and enabling both changes slowed B16. Keep the ordinary low-term loop for the pilot. The B1 relative-page result depends on a single 6 µs change in the compact local timing. Offset decoding has much more impact. In B16 at 32K, the four compact global visits spend 18.89 ms more than the corresponding expanded calls. Test the saturation change first. The compile and host check at 9e6325bdad0 took .026 h including hooks.

#### Extending compact corrections to visit 41

At ae24f213a50 (.05945 device h), six ordered visits with direct low products disabled, 6 expanded then 36 compact and 6 ordinary visits vs the 12/24/12 control. Mean KL / p95 KL / top-1 percent. The generated subset and matched reasoning use the same masks as above.

| Case | Reasoning 553 | Matched 436 | Changed sets | SWE 1066 | Generated 67 | Changed sets |
|---|---|---|---|---|---|---|
| mixed6_plain_first | 0.00019295 / 0.000141 / 100.00 | 0.00024354 / 0.00035887 / 100.00 | 218 at 20,485 | 0.1398 / 0.53881 / 90.53 | 0.00019549 / 0.00076884 / 100.00 | 6757 at 10,149 |
| mixed6_scaled_first | 7.4295e-05 / 4.427e-05 / 100.00 | 9.2946e-05 / 9.0077e-05 / 100.00 | 141 at 20,485 | 0.0049829 / 0.0039602 / 99.25 | 1.6962e-06 / 5.2858e-06 / 100.00 | 295 at 25,712 |
| mixed6_router_first | 5.7414e-06 / 9.962e-06 / 100.00 | 5.9577e-06 / 7.4975e-06 / 100.00 | 1 at 46,460 | 0.0051356 / 0.003882 / 99.16 | 1.6242e-06 / 3.5224e-06 / 100.00 | 298 at 25,712 |
| mixed12_scaled_order6 | 0.00046033 / 0.00047508 / 100.00 | 0.00034039 / 0.00020776 / 100.00 | 84 at 36,8 | 0.0052848 / 0.0059383 / 99.34 | 1.1969e-06 / 5.1322e-06 / 100.00 | 343 at 25,712 |

The unscaled version lost 8.72 points of agreement against the scaled run over the SWE input and replies despite matching the 67 generated positions. The signed router option dropped short mean KL from .0000743 to .00000574 with only one route difference at visit 46, position 460. The same sign option on the 18-expanded, 12-ordered layout gave 90.81% agreement on SWE and has been excluded there. At six expanded and six ordered, the signed router held 99.16% across 1066 and 100% across 67. This warrants checking the 32K input rather than carrying the exclusion across layouts. The sign compensation changes the static router weights and partial reductions, with the same tile counts. Include the exact direct ordered and three-head wide stages and the restored cache rows. The additional six compact visits should cost ~1.8 s of 32K prefill and ~.8 ms of B1 decode before the other improvements. Estimate .03 h setup, .15 device h.

The PACK object for 9e6325bdad0 compiled with the target compiler in .00047 h. Each 64-value group contains two vector loads, mask, sign compare, unsigned saturating subtraction, masked addition, widening multiply-add and store. One vector instruction fewer as predicted.

**Eval monitoring.** Estimate .04 h for an incremental, read-only progress check over the run's existing task results, logged reply counts and cached-token usage. Test with the complete smoke run, compare to the stored summary and ensure duplicate reads leave counts unchanged. This supplies a second wall-time estimate independent of the two-task launch simulation during long evals.

**Incremental eval check.** In two successive passes the temporary monitor agreed with all 139 requests, 58152 output tokens, 6482810 prompt tokens, 6312320 cached, both rewards and zero exception types for the smoke pilot. Trial runtimes summed to .403 h vs .407 h actual. Elapsed .012 h engineering and verification. The monitor stores a byte offset and numerical counts separately from the run and ignores a partial final record until it is complete. Repeated reads did not change any counts.

**SWE-10 checkpoint.** SWE-10 is the fixed first ten of SWE-100. Use a single evaluation on the same engine, first 10 then the other 90, one attempt each and a single final denominator. This allows an early scan for serving defects while avoiding re-running those ten tasks. At the calibrated ~14 h for 100 it can save ~1.4 h over a separate preliminary SWE-10, less extra drain and restart time for the second group. Preserve each task, time cap, check, verifier and audit. Estimate .06 h implementation and host checks.

The SWE-100 checkpoint launcher passed eight offline tests. The new test checks exact IDs and order across both groups, rejects duplicate trials, retains missing and unscored tasks in the preliminary denominator and leaves final score generation independent. The first checkpoint is explicitly unaudited. The earlier two-task pilot still uses one task at a time. .012 h for the change and unit tests before commit hooks.

#### Full-profile results at 3b861876e8d

Device .0982 h. Free DRAM after capture was 492248064 bytes per chip. The 15 shared and 15 restored positions matched the solo controls. Three exact page comparisons passed in the teacher suffix. Mean KL .004054079, p95 .015786439 and top-1 96.79% at 436 positions reproduce the mixed12_first scores at 6b50464382d. This six-ordered schedule misses the accuracy target.

Relative to 1ba3bf043c8 with the same paired geometry, signed router and all-folded first 36 visits, 32K prefill fell from 26.227 to 24.944 s. The 108-worker WO reduced the first 36 visits from ~1201 to ~525 ms. The first three and last bank QKV times decreased by ~1.02 s combined. Earlier ordered products raised the first six expert timings by .339 s. Experts remain the largest prefill cost at 12.307 s vs .604 s DRAM and .336 s FPU. At 128 rows the expert stage alone took 99.72 ms, consuming nearly the full .10 s TTFT target. At B1 32K attention with WO still cost 5.886 ms vs 1.252 ms useful DRAM. B16 cost 50.595 vs 14.889 ms in that stage. Keep the faster projection schedules. The isolated direct expert option is in the next integrated pilot.

With the recorded two-task waits, lengths and twelve widths, the projected wall hours at concurrency 1/2/4/8/16 are 23.37/17.04/14.92/12.74/10.99. At four the projected p90 trial is 2593 s. At eight 49 trials exceed the 3000 s limit and at sixteen all 100 exceed it. Keep four for the long evaluation for now. The time projection does not guarantee the same lengths across all 100 tasks.

<details><summary>Decode, restored-row and prompt timings with per-stage floors on the mixed corrected layout</summary>

## Six ordered visits and scaled projections at 3b861876e8d

The 9232-page pool has 12 expanded, 24 compact and 12 ordinary visits. Signed scaled QKV and ordinary router. Ordered experts through visit 5 followed by folded products through visit 35. Shared expert inputs, 108-worker WO and resident ordinary attention.

### Shared prefixes

The second table under each decode heading gives measured time, useful DRAM time and excess time in microseconds.

| Batch | Cached tokens | Step ms | DRAM ms | Utilization |
|---:|---:|---:|---:|---:|
| 1 | 128 | 13.3137 | 5.0150 | 37.67% |
| 1 | 4,096 | 14.1659 | 5.2176 | 36.83% |
| 1 | 32,768 | 16.2200 | 5.9058 | 36.41% |
| 2 | 128 | 22.8454 | 6.8277 | 29.89% |
| 2 | 4,096 | 24.0038 | 7.7850 | 32.43% |
| 2 | 32,768 | 27.7778 | 8.2204 | 29.59% |
| 4 | 128 | 31.2850 | 9.2478 | 29.56% |
| 4 | 4,096 | 35.6190 | 10.4938 | 29.46% |
| 4 | 32,768 | 41.4153 | 11.7066 | 28.27% |
| 8 | 128 | 41.6842 | 12.7038 | 30.48% |
| 8 | 4,096 | 47.0678 | 13.3062 | 28.27% |
| 8 | 32,768 | 62.0371 | 18.0881 | 29.16% |
| 16 | 128 | 56.4477 | 15.5024 | 27.46% |
| 16 | 4,096 | 68.4604 | 18.6045 | 27.18% |
| 16 | 32,768 | 98.4280 | 28.0283 | 28.48% |

| Batch | Cached tokens | Block mixes + gates + QKV | Attention + O | TP sums + conv | Router + experts | Tail + remaining |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 3794 / 1157 / 2637 | 3037 / 361 / 2677 | 804 / 6 / 799 | 4958 / 3041 / 1917 | 720 / 450 / 270 |
| 1 | 4,096 | 3792 / 1157 / 2635 | 3850 / 563 / 3287 | 871 / 6 / 865 | 4954 / 3041 / 1913 | 699 / 450 / 249 |
| 1 | 32,768 | 3786 / 1157 / 2629 | 5886 / 1252 / 4634 | 823 / 6 / 817 | 4958 / 3041 / 1916 | 768 / 450 / 318 |
| 2 | 128 | 6767 / 1157 / 5611 | 4420 / 379 / 4041 | 1002 / 12 / 991 | 10003 / 4830 / 5174 | 652 / 450 / 202 |
| 2 | 4,096 | 6758 / 1157 / 5601 | 5414 / 784 / 4629 | 920 / 12 / 908 | 10156 / 5382 / 4774 | 757 / 450 / 307 |
| 2 | 32,768 | 6754 / 1157 / 5597 | 9492 / 2161 / 7331 | 945 / 12 / 934 | 9827 / 4441 / 5386 | 759 / 450 / 309 |
| 4 | 128 | 9170 / 1157 / 8013 | 5055 / 416 / 4639 | 1255 / 23 / 1232 | 14958 / 7202 / 7757 | 846 / 450 / 396 |
| 4 | 4,096 | 9174 / 1157 / 8017 | 8650 / 1227 / 7423 | 1466 / 23 / 1443 | 15625 / 7637 / 7988 | 704 / 450 / 254 |
| 4 | 32,768 | 9186 / 1157 / 8029 | 16787 / 3979 / 12808 | 1308 / 23 / 1285 | 13308 / 6097 / 7211 | 827 / 450 / 377 |
| 8 | 128 | 11141 / 1157 / 9984 | 5297 / 490 / 4807 | 1953 / 46 / 1907 | 22435 / 10561 / 11875 | 858 / 450 / 408 |
| 8 | 4,096 | 11139 / 1157 / 9982 | 11732 / 2111 / 9622 | 1970 / 46 / 1924 | 21338 / 9542 / 11795 | 888 / 450 / 438 |
| 8 | 32,768 | 11135 / 1157 / 9978 | 27896 / 7616 / 20280 | 2040 / 46 / 1994 | 20095 / 8819 / 11276 | 871 / 450 / 421 |
| 16 | 128 | 13056 / 1157 / 11899 | 6620 / 637 / 5983 | 3053 / 92 / 2960 | 32777 / 13166 / 19612 | 942 / 450 / 492 |
| 16 | 4,096 | 13057 / 1157 / 11900 | 18129 / 3879 / 14250 | 3396 / 92 / 3304 | 32959 / 13026 / 19934 | 919 / 450 / 469 |
| 16 | 32,768 | 13051 / 1157 / 11894 | 50595 / 14889 / 35706 | 3197 / 92 / 3105 | 30549 / 11440 / 19110 | 1036 / 450 / 585 |

### Restored final positions

| Batch | Cached tokens | Step ms | DRAM ms | Utilization |
|---:|---:|---:|---:|---:|
| 1 | 127 | 13.3225 | 5.0149 | 37.64% |
| 1 | 4,095 | 13.8949 | 5.2176 | 37.55% |
| 1 | 32,767 | 15.9940 | 5.9057 | 36.92% |
| 2 | 127 | 22.7946 | 6.9207 | 30.36% |
| 2 | 4,095 | 23.8129 | 7.5984 | 31.91% |
| 2 | 32,767 | 27.4720 | 8.2359 | 29.98% |
| 4 | 127 | 32.0554 | 9.7215 | 30.33% |
| 4 | 4,095 | 33.8615 | 10.5870 | 31.27% |
| 4 | 32,767 | 40.8697 | 12.2742 | 30.03% |
| 8 | 127 | 42.6832 | 13.5114 | 31.66% |
| 8 | 4,095 | 45.4900 | 13.6793 | 30.07% |
| 8 | 32,767 | 61.9280 | 19.0754 | 30.80% |
| 16 | 127 | 57.3343 | 16.9775 | 29.61% |
| 16 | 4,095 | 65.9626 | 18.1842 | 27.57% |
| 16 | 32,767 | 98.1743 | 29.3731 | 29.92% |

| Batch | Cached tokens | Block mixes + gates + QKV | Attention + O | TP sums + conv | Router + experts | Tail + remaining |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 127 | 3793 / 1157 / 2636 | 2996 / 361 / 2636 | 852 / 6 / 846 | 4956 / 3041 / 1915 | 724 / 450 / 274 |
| 1 | 4,095 | 3799 / 1157 / 2642 | 3522 / 563 / 2959 | 818 / 6 / 812 | 4956 / 3041 / 1915 | 799 / 450 / 349 |
| 1 | 32,767 | 3803 / 1157 / 2646 | 5630 / 1252 / 4379 | 783 / 6 / 777 | 4948 / 3041 / 1907 | 830 / 450 / 380 |
| 2 | 127 | 6760 / 1157 / 5604 | 4350 / 379 / 3971 | 987 / 12 / 976 | 10006 / 4923 / 5083 | 691 / 450 / 241 |
| 2 | 4,095 | 6763 / 1157 / 5606 | 5106 / 784 / 4322 | 851 / 12 / 839 | 10219 / 5195 / 5024 | 874 / 450 / 424 |
| 2 | 32,767 | 6768 / 1157 / 5611 | 9244 / 2161 / 7083 | 906 / 12 / 895 | 9792 / 4457 / 5336 | 762 / 450 / 312 |
| 4 | 127 | 9166 / 1157 / 8009 | 4951 / 415 / 4535 | 1282 / 23 / 1259 | 15843 / 7676 / 8167 | 814 / 450 / 364 |
| 4 | 4,095 | 9174 / 1157 / 8018 | 7029 / 1226 / 5802 | 1245 / 23 / 1222 | 15564 / 7730 / 7833 | 849 / 450 / 399 |
| 4 | 32,767 | 9174 / 1157 / 8018 | 15058 / 3979 / 11079 | 1264 / 23 / 1241 | 14458 / 6665 / 7793 | 915 / 450 / 465 |
| 8 | 127 | 11140 / 1157 / 9983 | 5109 / 489 / 4621 | 1880 / 46 / 1834 | 23688 / 11370 / 12319 | 866 / 450 / 416 |
| 8 | 4,095 | 11140 / 1157 / 9983 | 10065 / 2111 / 7955 | 1848 / 46 / 1801 | 21575 / 9915 / 11659 | 863 / 450 / 413 |
| 8 | 32,767 | 11141 / 1157 / 9984 | 26221 / 7616 / 18606 | 1819 / 46 / 1773 | 21829 / 9806 / 12022 | 918 / 450 / 468 |
| 16 | 127 | 13046 / 1157 / 11890 | 6192 / 635 / 5557 | 2735 / 92 / 2643 | 34300 / 14643 / 19657 | 1061 / 450 / 610 |
| 16 | 4,095 | 13056 / 1157 / 11899 | 16771 / 3879 / 12892 | 2729 / 92 / 2637 | 32228 / 12606 / 19622 | 1178 / 450 / 728 |
| 16 | 32,767 | 13057 / 1157 / 11900 | 49119 / 14889 / 34230 | 2782 / 92 / 2690 | 32072 / 12785 / 19287 | 1144 / 450 / 694 |

### Tokens 0 + 128

Uninstrumented 0.173339 s, 1.135% useful FPU utilization. The second replay took 0.171881 s, with 0.170046 s between stage clocks. Maximum marker 1.466 µs. Maximum rank spread 0.2297 ms.

| Part | Observed ms | FPU ms | DRAM ms | Gap ms |
|---|---:|---:|---:|---:|
| experts | 99.7197 | 1.3107 | 34.3571 | 65.3626 |
| front_qkv | 27.3749 | 0.4723 | 1.5787 | 25.7963 |
| attention | 17.9219 | 0.0159 | 0.1111 | 17.8108 |
| mlp_mix | 9.3983 | 0.0238 | 0.5551 | 8.8432 |
| project | 6.4221 | 0.1430 | 0.3686 | 6.0535 |
| mlp_tp_conv | 4.3681 | 0.0000 | 0.2246 | 4.1434 |
| attn_tp_conv | 4.1525 | 0.0000 | 0.2062 | 3.9463 |
| other | 0.6886 | 0.0015 | 0.4513 | 0.2373 |

### Tokens 0 + 4,096

Uninstrumented 2.872798 s, 2.331% useful FPU utilization. The second replay took 2.866058 s, with 2.819613 s between stage clocks. Maximum marker 1.442 µs. Maximum rank spread 0.5355 ms.

| Part | Observed ms | FPU ms | DRAM ms | Gap ms |
|---|---:|---:|---:|---:|
| experts | 1545.8156 | 41.9430 | 83.3616 | 1462.4540 |
| front_qkv | 507.4186 | 15.1130 | 17.5343 | 489.8844 |
| attention | 428.9764 | 4.5763 | 3.6204 | 424.4001 |
| mlp_mix | 93.1921 | 0.7626 | 16.0402 | 77.1519 |
| project | 88.9204 | 4.5756 | 1.8432 | 84.3448 |
| mlp_tp_conv | 79.5358 | 0.0000 | 7.0874 | 72.4485 |
| attn_tp_conv | 73.5256 | 0.0000 | 6.4976 | 67.0281 |
| other | 2.2287 | 0.0015 | 0.9372 | 1.2915 |

### Tokens 4,096 + 2,048

Uninstrumented 1.461101 s, 2.376% useful FPU utilization. The second replay took 1.459400 s, with 1.436353 s between stage clocks. Maximum marker 1.446 µs. Maximum rank spread 1.3146 ms.

| Part | Observed ms | FPU ms | DRAM ms | Gap ms |
|---|---:|---:|---:|---:|
| experts | 770.1069 | 20.9715 | 38.3099 | 731.7970 |
| front_qkv | 253.8403 | 7.5565 | 8.7671 | 245.0732 |
| attention | 244.1809 | 3.5166 | 1.9456 | 240.6643 |
| mlp_mix | 46.5911 | 0.3813 | 8.0201 | 38.5710 |
| project | 44.4115 | 2.2878 | 0.9216 | 42.1237 |
| mlp_tp_conv | 39.5490 | 0.0000 | 3.5450 | 36.0040 |
| attn_tp_conv | 36.5567 | 0.0000 | 3.2501 | 33.3067 |
| other | 1.1163 | 0.0015 | 0.4686 | 0.6477 |

### Tokens 0 + 32,768

Uninstrumented 24.943590 s, 2.464% useful FPU utilization. The second replay took 24.908953 s, with 24.508075 s between stage clocks. Maximum marker 1.512 µs. Maximum rank spread 2.2662 ms.

| Part | Observed ms | FPU ms | DRAM ms | Gap ms |
|---|---:|---:|---:|---:|
| experts | 12307.0690 | 335.5443 | 604.3893 | 11702.6797 |
| attention | 5441.2464 | 115.4947 | 35.3313 | 5325.7517 |
| front_qkv | 4059.8707 | 120.9040 | 140.2741 | 3919.5965 |
| mlp_mix | 745.8211 | 6.1008 | 128.3213 | 617.4998 |
| project | 711.2083 | 36.6048 | 14.7456 | 674.6035 |
| mlp_tp_conv | 635.9236 | 0.0000 | 56.7173 | 579.2064 |
| attn_tp_conv | 589.0990 | 0.0000 | 51.9987 | 537.1003 |
| other | 17.8373 | 0.0015 | 7.4978 | 10.3395 |

### Tokens 32,768 + 2,048

Uninstrumented 1.714512 s, 2.578% useful FPU utilization. The second replay took 1.713800 s, with 1.685637 s between stage clocks. Maximum marker 1.519 µs. Maximum rank spread 1.9762 ms.

| Part | Observed ms | FPU ms | DRAM ms | Gap ms |
|---|---:|---:|---:|---:|
| experts | 772.7410 | 20.9715 | 46.7702 | 725.9708 |
| attention | 490.9118 | 13.0067 | 2.6337 | 477.9051 |
| front_qkv | 253.6432 | 7.5565 | 8.7671 | 244.8761 |
| mlp_mix | 46.5793 | 0.3813 | 8.0201 | 38.5592 |
| project | 44.4330 | 2.2878 | 0.9216 | 42.1452 |
| mlp_tp_conv | 39.2969 | 0.0000 | 3.5450 | 35.7519 |
| attn_tp_conv | 36.9175 | 0.0000 | 3.2501 | 33.6674 |
| other | 1.1143 | 0.0015 | 0.4686 | 0.6457 |

### 32K bank breakdown in milliseconds

| Visits | front_qkv | sliding | project | attn_tp_conv | mlp_mix | experts | mlp_tp_conv | global | Total ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0–5 | 364.219 | 286.971 | 87.528 | 73.435 | 88.764 | 2107.383 | 78.964 | 389.641 | 3476.906 |
| 6–11 | 371.517 | 286.988 | 87.471 | 73.826 | 49.636 | 1787.215 | 79.673 | 389.549 | 3125.875 |
| 12–17 | 377.512 | 393.743 | 87.471 | 73.268 | 55.116 | 1801.681 | 81.167 | 400.917 | 3270.876 |
| 18–23 | 660.226 | 393.734 | 87.461 | 73.730 | 128.312 | 1813.826 | 81.130 | 400.903 | 3639.321 |
| 24–29 | 673.997 | 393.790 | 87.479 | 73.453 | 134.477 | 1805.818 | 79.787 | 400.925 | 3649.728 |
| 30–35 | 660.026 | 393.830 | 87.477 | 73.659 | 128.407 | 1814.350 | 79.387 | 400.858 | 3637.995 |
| 36–41 | 568.032 | 276.496 | 93.107 | 73.886 | 99.964 | 590.949 | 77.942 | 178.260 | 1958.635 |
| 42–47 | 384.342 | 276.398 | 93.214 | 73.842 | 61.144 | 585.846 | 77.873 | 178.242 | 1730.902 |

</details>

**Paired visit boundary.** At 0c106bf5a12 on the short sample there was no route mismatch before the switch to ordinary visits. From visit 35 to 36 the median output error rose from 4.631 to 510.858 ppm. The signed router and six ordered visits at 42 corrected visits reduced the number of short set changes to one in ae24f213a50. Hold the same router and early six, and check the long 36 and 30 paired schedules alongside c5c3def23c5 at 42. This distinguishes a sign change from the effect of shifting the precision boundary. The measured 32K elapsed difference between 30 and 36 corrected visits at 6b50464382d was 1.963 s. A 12-ordered signed run with 18 expanded visits already failed SWE agreement early, before the expanded boundary, so retain six for this comparison. The shorter paired schedules may stay only with sufficient agreement and the corresponding independent controls. Estimate .02 h setup, .12 device h.

#### Per-layer replay at 0c106bf5a12

Device .0484 h. Teacher-forced logits and full expert sets were identical between wide prefill and all decode chunks for the 579 and 1066 positions. All independent branches agreed with the individual controls. Warm 608- and 1088-row prefill times were .49589 and .83608 s. B1/B16 at 512 took 13.6752/60.5871 ms, at 1024 took 13.7993/64.3861 ms. These measurements use the six-ordered 12/24/12 path.

Routing started to differ from FP32 at (36,8) on the reasoning text and (25,712) in the SWE request. There were 84 and 343 changed sets. At 36, with the switch to the ordinary tail, median layer output error rose from 4.631 to 510.858 ppm on reasoning and 9.216 to 519.453 ppm on SWE. The earlier SWE difference shows that the tail transition alone cannot explain every mismatch.

<details><summary>All 48 layer comparisons on both inputs</summary>

Each row gives changed top-eight expert sets, median relative attention residual error, median relative
layer output error and largest relative layer output error. Errors are parts per million against FP32.
The reasoning and SWE prompts have 579 and 1066 input positions respectively. Visits start at zero.

- short mean KL / p95 KL / top-1 percent 0.00046033 / 0.00047508 / 100.00
- agent_first mean KL / p95 KL / top-1 percent 0.0052848 / 0.0059383 / 99.34

| Visit | Sets | Residual | Output | Peak | SWE sets | SWE residual | SWE output | SWE peak |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 1.607 | 2.077 | 11.3 | 0 | 1.649 | 2.243 | 8.9 |
| 1 | 0 | 2.004 | 1.957 | 7.0 | 0 | 2.039 | 2.048 | 8.0 |
| 2 | 0 | 1.807 | 1.851 | 5.1 | 0 | 1.852 | 1.903 | 5.3 |
| 3 | 0 | 1.742 | 1.796 | 5.8 | 0 | 1.749 | 1.873 | 7.4 |
| 4 | 0 | 1.682 | 1.705 | 4.8 | 0 | 1.718 | 1.751 | 10.4 |
| 5 | 0 | 1.743 | 1.671 | 5.9 | 0 | 1.736 | 1.758 | 8.4 |
| 6 | 0 | 1.407 | 1.513 | 2.8 | 0 | 1.469 | 1.601 | 4.4 |
| 7 | 0 | 1.838 | 1.884 | 4.6 | 0 | 1.929 | 2.019 | 6.0 |
| 8 | 0 | 2.131 | 2.250 | 6.2 | 0 | 2.117 | 2.293 | 7.6 |
| 9 | 0 | 2.429 | 2.649 | 8.4 | 0 | 2.406 | 2.667 | 9.2 |
| 10 | 0 | 2.684 | 2.618 | 9.6 | 0 | 2.568 | 2.579 | 11.3 |
| 11 | 0 | 3.202 | 3.123 | 17.2 | 0 | 2.913 | 2.968 | 18.5 |
| 12 | 0 | 4.003 | 4.139 | 18.4 | 0 | 3.901 | 4.236 | 26.7 |
| 13 | 0 | 4.405 | 4.259 | 19.7 | 0 | 4.275 | 4.184 | 32.3 |
| 14 | 0 | 4.391 | 4.207 | 17.5 | 0 | 4.145 | 4.168 | 45.8 |
| 15 | 0 | 4.132 | 3.897 | 18.6 | 0 | 3.972 | 3.880 | 48.7 |
| 16 | 0 | 3.533 | 3.277 | 18.5 | 0 | 3.429 | 3.299 | 42.3 |
| 17 | 0 | 3.009 | 1.974 | 15.4 | 0 | 3.030 | 2.000 | 25.3 |
| 18 | 0 | 1.877 | 2.148 | 19.8 | 0 | 2.013 | 2.299 | 41.3 |
| 19 | 0 | 2.177 | 2.285 | 29.5 | 0 | 2.290 | 2.419 | 46.0 |
| 20 | 0 | 2.491 | 2.686 | 51.0 | 0 | 2.522 | 2.685 | 78.7 |
| 21 | 0 | 2.849 | 3.076 | 67.6 | 0 | 2.785 | 3.124 | 129.5 |
| 22 | 0 | 3.255 | 3.353 | 67.5 | 0 | 3.196 | 3.444 | 144.5 |
| 23 | 0 | 3.975 | 4.519 | 86.8 | 0 | 3.858 | 4.519 | 178.4 |
| 24 | 0 | 5.022 | 5.353 | 80.3 | 0 | 5.037 | 5.702 | 161.2 |
| 25 | 0 | 5.055 | 5.147 | 92.0 | 1 | 5.256 | 5.530 | 126301.0 |
| 26 | 0 | 5.244 | 5.145 | 145.3 | 0 | 7.845 | 8.537 | 95845.8 |
| 27 | 0 | 4.796 | 4.545 | 168.8 | 0 | 8.448 | 8.183 | 74013.3 |
| 28 | 0 | 4.095 | 3.851 | 156.5 | 0 | 7.368 | 7.408 | 56828.5 |
| 29 | 0 | 3.283 | 2.923 | 121.0 | 1 | 5.827 | 4.818 | 49186.1 |
| 30 | 0 | 2.221 | 2.406 | 129.8 | 4 | 3.595 | 4.266 | 94136.6 |
| 31 | 0 | 2.412 | 2.542 | 112.8 | 4 | 4.410 | 4.720 | 67575.0 |
| 32 | 0 | 2.695 | 2.859 | 107.8 | 8 | 4.890 | 5.289 | 74772.9 |
| 33 | 0 | 2.932 | 3.148 | 115.9 | 9 | 5.661 | 6.420 | 90893.5 |
| 34 | 0 | 3.256 | 3.382 | 118.6 | 8 | 6.386 | 7.323 | 120915.0 |
| 35 | 0 | 4.060 | 4.631 | 191.3 | 5 | 7.721 | 9.216 | 205891.8 |
| 36 | 5 | 587.027 | 510.858 | 124157.7 | 11 | 568.819 | 519.453 | 169912.5 |
| 37 | 7 | 620.740 | 576.048 | 126235.2 | 14 | 491.063 | 474.275 | 166658.9 |
| 38 | 7 | 888.021 | 805.306 | 121535.2 | 14 | 592.353 | 576.923 | 200677.8 |
| 39 | 8 | 840.695 | 788.245 | 104531.5 | 12 | 555.115 | 535.456 | 245071.7 |
| 40 | 2 | 858.960 | 792.126 | 88701.4 | 26 | 573.295 | 555.114 | 287782.2 |
| 41 | 10 | 942.981 | 793.685 | 101521.5 | 25 | 687.073 | 609.769 | 490459.5 |
| 42 | 5 | 824.013 | 915.666 | 81229.2 | 17 | 690.164 | 873.031 | 431469.0 |
| 43 | 8 | 889.400 | 970.512 | 110829.2 | 26 | 818.267 | 928.143 | 366338.2 |
| 44 | 7 | 912.794 | 939.413 | 180662.4 | 32 | 952.098 | 1019.025 | 269978.6 |
| 45 | 5 | 964.248 | 1046.387 | 167471.5 | 38 | 1026.149 | 1107.159 | 334922.0 |
| 46 | 9 | 1172.544 | 1086.887 | 152120.4 | 41 | 1112.821 | 1005.698 | 709957.8 |
| 47 | 11 | 1486.888 | 1311.513 | 298945.4 | 47 | 1683.062 | 1646.476 | 708994.8 |

</details>

**Constructor check.** The previous 4b7a2a12817 engine allocated exactly 9232 GPU blocks at 1048576 configured tokens. The physical 12/24/12, 6/36/6 and 18/12/18 layouts all use 48 FP16 planes per page ID across grouped banks, with 19058393088 B payload per rank including convolution rings. The constructor should compute these same values, force no extra weight copies and support every decode bucket. Estimate .055 h for independent CPU metadata and trace schedule checks across the remaining configurations.

**Production allocation dry run.** Simulated allocation and warmup in the proposed Python constructor, with the hardware-facing classes mocked. Ordered ranges 12/6/6/6, KV planes per group 88666644, 86666664, 88866444 and 88666644 with the signed router on the latter three. All 16 batch limits and both uniform and hybrid layouts matched the expected counts, page sharing, all per-visit kernel and sign selections, backbone wiring, eager and captured plan calls. Total .038 h setup and testing. The four-chip check is separate.

**Page bound.** Check that both long served points fit when all active rows need an independent global page table, each local group has a 1024-token history, the scheduler has 2048 input rows in total and the physical allocator reserves page zero. Estimate .04 h for enumeration, a tight disjoint allocation witness and rejection of a missing live lease. This is independent of vLLM's management of evictable cached prefixes.

**Independent page capacity.** Enumerated all 262144 combinations of chunk length and page alignment. For n rows the sliding window can touch at most floor((n + 1277)/128) pages per local group. Summing and bounding the floors for R active rows subject to 2048 new tokens in total gives at most floor((2048 + 1277 R)/128). All five sliding groups together need up to 125 pages with one user and 875 with sixteen. Reserving 8192 independent global IDs and null page 0 yields **8318/9232** pages for 1048448+128 and **9068/9232** for 16 × (65408+128). Both bounds have concrete misaligned witnesses. The page checker accepted both and rejected nulling the first live sliding page. This bounds live tokens. Cached prefixes may still need eviction and server metrics are checked separately. The 16-user shape evenly divides the nominal pool, leaving 164 spare physical pages. Estimated .04 h, actual .012 h through first test execution.

**Six expanded visits at 17494ae1cb5.** Device .05833 h. The unscaled 6/36/6 path measured .1781/3.0316/26.4792 seconds at 128/4096/32768. Of 436 scored positions the mean and p95 KL were .0066391/.0316482 at 96.10% agreement, with bucket matches 1/1, 115/128, 125/128, 127/127 and 51/52. Replay, resumed and cold final rows agreed. There were 233178 changed expert sets, starting at visit 0, position 11220. This version also failed the full short SWE check. Do not promote it.

**Reproduction.** Estimate .04 h to stage a real-history mode that uses the same configuration file and trace allocation as the serving engine. Keep the diagnostic CLI and pass a single explicit mode for all release benchmarks. Verify the mutual exclusion checks on the host.

The staged benchmark parser passed all eight length selections, the 32K suffix replay and the four documented commands, rejecting seven conflicting or malformed invocations. Setup and checks .04 agent h. The diagnostic mode remains available with explicit options.

**Selection run.** Estimate .08 h to align long teacher-forcing scores and router sets across post-projection corrections. Compare speed with the resident ordinary path, then check whether the direct ordered experts fit in the full pool before choosing a serving path.

The signed expert run 903cee81fd matched all 60 launches on raw products, routes and scales at B2–16, including the last controller visit. Independent low products reduced median stage time by 174/271/355/535 µs for B2/4/8/16. Board time .014 h. The concurrent 48fd816b242 attention test reduced local compact 32768+2048 from ~4.92 to 3.00 ms by staging compact inputs once, with exact agreement including the irregular tail. At 20 local compact visits over 16 chunks this could save .61 s at 32K. The separate vector update did not improve the final global chunk, so omit it.

**Signed router and twelve ordered visits.** Estimate .015 h setup + .09 device h. Isolate whether improving the precision of the earliest expert sums also helps with the signed routing transform. Test with and without the two late projection corrections. Compare to both ordinary router sweeps. Use direct low products and one-time local staging to measure the combined timing.

The signed comparison is queued at the revision recorded in the job ledger. Setup .015 h.

**HTTP comparison.** Estimate .05 h. The prior and proposed generators have different arithmetic. Keep every same-build assertion on seeds, solo control, cold prefix, cache reuse and repeated calls, then compare recorded free-running IDs with the earlier accepted engine. A token change alters later inputs, including the two 30K continuations. Record the exact common prefix for each comparable request, with an independent teacher-forced trajectory score for the entire SWE comparison.

The cross-precision HTTP report at tools/greedy_report.py checked all 21460 token IDs of 13 distinct requests on the earlier accepted build. Synthetic changes of the last token, parent output and continuation input produced the expected common prefix counts. All seven perturbed checks were rejected, including changed seeds, lengths, same-build repeat, solo and continuation mismatches. .016 h setup and test.

At 6b37d53f71f the additional late control and output projection corrections increased 32K prefill from 24.392 to 24.525 s. KL p95 improved .01057 to .00987, but agreement fell from 424 to 423 of 436. Both recovered identical final logits on a split continuation. The simpler path leads on agreement, speed and SWE. Analysis to this point .055 h including the independent report.

**Memory and reproduction check.** Reserve one production trace region for the offline trajectory replay and use separate space for the dual-engine hybrid test. The earlier single-adapter diagnostic reserved 512 MiB. This leaves 320 MiB less for the full physical pool than the proposed setup. Check the staged commands resolve to the intended files from the checkout root. Estimate .03 h.

The staged replay uses the server's 192 MiB trace size and the concurrent uniform plus hybrid test retains 512 MiB for two live trace sets. All seven shell blocks parsed, all seven module paths and the job runner resolved, and the eight serving selections, eight diagnostic controls, 32K suffix and seven invalid CLI cases passed again. .012 h including staged documentation. Changes to the serving defaults remain staged for the selected configuration.

### Late projection and expert corrections at 6b37d53f71f

Device .1624 h. The same 32,768-token prompt and 436 scored positions were used for all four runs. Each continued prompt matched teacher forcing and split resume exactly. The first three retain extra ordered expert sums in the first 12 visits. Project and project30 also correct late control and output projections. Project30 stops expert corrections at visit 30. The last row instead uses 6 expanded, 36 compact and 6 ordinary visits, ordering the first 6 expert sums. Times include recording all 1,572,864 prefix selections.

| Schedule | 128 s | 4K s | 32K s | Mean KL | p95 | Top-1 % | 128-position buckets, matches / scored |
|---|---:|---:|---:|---:|---:|---:|---|
| mixed12_ordered | 0.1837 | 2.8461 | 24.3922 | 0.00298779 | 0.0105724 | 97.25 | 1/1, 119/128, 127/128, 125/127, 52/52 |
| mixed12_project | 0.1864 | 2.8606 | 24.5248 | 0.00297616 | 0.00987098 | 97.02 | 1/1, 118/128, 127/128, 125/127, 52/52 |
| mixed12_project30 | 0.1826 | 2.7105 | 23.2892 | 0.00299016 | 0.0106267 | 97.25 | 1/1, 118/128, 127/128, 126/127, 52/52 |
| mixed6_first | 0.1773 | 2.9886 | 25.7246 | 0.00988924 | 0.0267806 | 95.41 | 1/1, 115/128, 124/128, 126/127, 50/52 |

Expert set differences vs FP32 in row order were 170144, 170194, 170151 and 186334. The first three had the same earliest change at visit 6, input 22966, FP32 selection margin .0596 ppm. At the 12-visit boundary the optimized baseline retained every expert ID in order from 713dae6cc26 mixed12_ordered, reducing 32K from 30.413 to 24.392 s with identical metrics. Relative to it, the projection-only change altered 4005 sets starting at visit 36 position 314. The earlier expert cutoff plus projections altered 7415 sets beginning at visit 31 position 634. The latter saved 1.103 s at 32K and .136 s at 4K. The first full bucket lost one and the third gained one. Agreement still misses 98%, and SWE prompt agreement also slipped from 99.25 to 98.87%. Keep the ordinary twelve-visit control as the reference for the signed comparison. The 6/36/6 layout in the last row loses eight matches at 32K with ordinary routing despite its minimal errors on short text. Do not select it on short results alone.

All 20 distinct project30 decoder images passed the static link check at B1/2/4/8/16 across visits 0/6/12/18/24/30/36/42/47, .009 h. Selection analysis .091 h across the job including the links and comparisons. Next check the direct products with the actual adapter, five populations, all widths and full pool. Estimate .13 h on the device, .04 h analysis.

**Saturating byte expansion.** Estimate .025 h for the staged integration and host checks. Test that expanded and ordinary visits compile exactly as before and that prefill keeps the same options for all banks. The isolated measurement remains the gate to enabling the change. Report the measured timing benefit together with the earlier .17/1.87 ms theoretical opportunity at B1/B16.

The staged byte expansion passed all 12 mixed-cache tests including 144 visit comparisons, with unchanged cache planes and wide attention options. The first test discovery attempted to import the same-named setup script. An explicit package marker resolved that collision. Setup .009 h through the host checks.

**Terminal-Bench images.** Estimate .06 h. Verify the nine named 2.1 task manifests, then pull only missing tags. Use the fixed Harbor run's isolated Docker client configuration, one image at a time. No containers run during preflight. Keep the original 900 s trial deadlines. Compare the available output allowance at one, two and four users before setting the launch concurrency.

**Terminal-Bench preflight.** All nine subset manifests named the expected alexgshaw task image at tag 20251031. All were absent locally and pulled once. Docker storage free 651.68 → 650.32 GiB. Actual serial pulls from 05:35:34 through 05:35:49 UTC (.0042 h). Harbor 0.29.0 assigns the agent's trial identifier before installation. Passing a synthetic endpoint through the installed Pi config builder and the model's adapter verified the chat API, session header, reasoning, 16,384 output cap, 1M context and streamed usage settings. This checks configuration only.

Use one task at a time. At the measured 3b861876e8d 32K decode latencies and 6b37d53f71f prompt rate, allow 120 s for tool calls, setup and overhead, and 30K fresh prompt tokens each. In 900 s about 46711/26472/16676 generated tokens fit per task at concurrency 1/2/4. Two 16K generations with prefill and this overhead take ~674/1075/1566 s. At the recipe's 13K tokens per task, nine serial tasks project .88 h against .66 h at two or .47 h at four before rounding partial batches. Prefer the longer timeout margin. No changes to the task timeouts. Setup and checks .023 h.

### Full-pool validation at 3310ea4c600

.1234 device h. Five inputs with independent page leases passed teacher, resumed and cold controls with zero maximum logit difference. Every bucket and overall score matched 643740188b9 exactly, including the separate matched and model-written masks. The [earlier table](#adapter-at-643740188b9-with-12-ordered-expert-visits) applies unchanged. 32K prefill 23.617 s vs 28.063, a 15.84% reduction. From the first to 385th teacher step at 32K the observed host roundtrip averaged 19.62 ms including all logit readback vs 20.49 ms.

The 9,232-page pool used 19,058,393,088 B per rank and plans added 802,733,056 B. Final free DRAM 155,127,808 B, largest free region per bank 19,390,464 B. TRACE used 141,967,360 B of 201,326,592. The 16 × 128 packed prompt finished in 1.2785 s vs 2.6345 for serial and 1.4515 packed previously. Every next-token distribution and all nine individual and combined suffix cases agreed. At 96/160/192/224/480/736/960/1472/1984 rows the combined schedules saved 64/59/68/148/167/245/164/197/194 ms vs base widths. Analysis .021 h including cross-checks while the hardware ran.

Compare expanded, compact carry and compact carry plus saturation on exactly the same K and V. Require exact output on all three and use measured local and global timing differences to project per-step savings. Estimate .02 h analysis.

**Saturating expansion result.** 9e6325bdad0 passed all 21 exact comparisons (.0302 device h). The figures below are isolated attention µs on repeated timing replays. First and last rows of the compare use the same correction bits.

| Attention | Batch | History | Expanded | Carry | Saturating |
|---|---:|---:|---:|---:|---:|
| Sliding | 1 | 2048 | 59.918 | 91.300 | 88.938 |
| Sliding | 16 | 2048 | 236.818 | 383.871 | 367.142 |
| Global | 4 | 4096 | 214.424 | 369.634 | 356.538 |
| Global | 16 | 4096 | 477.279 | 1075.927 | 1012.979 |
| Global | 1 | 32768 | 245.858 | 565.054 | 536.935 |
| Global | 16 | 32768 | 2749.160 | 7464.685 | 7021.674 |
| Global | 1 | 1048448 | 5233.862 | 14685.273 | 13810.539 |

At 20 compact sliding and four compact global visits the projected B1/B16 gain at 32K is .160/2.107 ms per step vs the .17/1.87 forecast. At B1 on the last physical page the saving projects to 3.55 ms. .016 h analysis including waiting for the edge measurements. Keep the exact faster mode in the candidate. Estimate .02 h to combine with direct ordered experts and single-load compact local prefill, .06 h hardware to compare all 48 visits and prompt logits on short reasoning and the first SWE request. Leave the production generator unchanged until the final measurements.

At 49fd36dad82 all 26 mixed and paired cache tests passed. With 157 active options the proposed schedule was validated at every visit and bucket, both storage layouts and each batch limit 1–16. The ten mocked hybrid adapter tests and separate worker counter test passed. The golden hardware run is in the queue. Integration and checks .020 h.

**Signed router at 42 corrected visits.** Measure the 6/36/6 layout on the same real history, retaining 1M capacity, then project the SWE wall time from measured step and prompt costs. The expected cost is an additional .8 ms per B1 step vs 12/24/12. Require exact restored prefixes. Estimate .03 h analysis and .10 device h.

### Signed routing on 42 corrected visits at c5c3def23c5

[Per-stage measurements including shared and restored positions](PRECISION.md#six-ordered-visits-with-signed-routing-across-42-corrected-visits-at-c5c3def23c5). Device .0888 h. All 15 restored and 15 shared checks and three resumed pages were exact. The 32K reasoning continuation matched 422/436 (96.79%, KL .0031784/.0125684). In bucket order 1/1, 117/128, 127/128, 126/127 and 51/52. First full bucket p95 .03134. The signed transform recovered six matches vs the same layout with ordinary routing at 6b37d53f71f. It remains two matches below the twelve-ordered baseline and six short of 98%.

B1 at 32K was 17.5899 ms (33.57%), +1.370 ms vs 3b861876e8d, of which +1.219 ms was attention. At B16, 110.0655 ms (25.48%), attention +12.736 ms and experts −1.801 ms. The 128/4096/32768 prompts took .1731/2.9402/25.3142 s. Experts used 13.108 s of the last, attention 4.797 s and QKV plus front 4.166 s. For 100 SWE trials at 1/2/4/8/16 users, this predicts 24.79/18.15/16.32/14.15/12.34 h using 12 widths. At four users p90 reaches 2864 s. At eight users half the scenarios exceed 3000 s. Drop this layout. Analysis and scheduling .021 h.

**Upcoming comparisons.** 910328133b9 holds direct ordered low products on the first six visits, with signed routing. Compare more expanded banks and ordinary late attention at fixed capacity, 12/24/12 or 18/12/18. Aim for the .8 ms predicted attention reduction without losing matches. Estimate .09 h device, .025 h analysis.

**Launcher review.** The earlier launcher requested development mode. In the installed 0.32.0 build this registers extra administrative routes, and its error-stack option follows the same environment setting. The earlier verifier log showed the additional registrations but no calls to the reset routes. Every cold speed request uses a distinct salt and verifies zero hits directly. The TTI suite, teacher forcing and evaluation clients do not use development routes. Stage an explicit zero with the release configuration and check the launched arguments in both production and replay modes. Estimate .025 h, plus the regular 22 TTI tests on the selected commit.

The staged default invocation, equivalent explicit engine invocation and teacher launcher passed offline on the pinned config. All three select loopback, production mode even if the environment enabled development mode, async decode, caching, P300x2 and the intended memory limits. Verified 48 logical visits, 40 sliding visits, 1024 window, and identical engine arguments except for the teacher processor. Actual .009 h after the review.

**Eighteen ordered visits.** The 12/24/12 layout can only use ordered products on twelve expanded visits, covering half the first visit to layers 6–17. A third expanded bank covers the remaining six. Compare at constant capacity by using 18 expanded, 12 compact and 18 ordinary visits. Compared with 12/24/12, moving both boundaries by six projects a B16 saving around 12.7 ms from the last attention comparison, less ~2.9 ms for six more ordered expert calls (1123 vs 648 µs). At 32K, 6 × 16 fewer masked prefill calls could save ~1.2 s. Existing 18/12/18 with ordering only through visit 11 gave 97.02%. The first selection change from the fully ordered control was visit 14. Test whether correcting through that point improves the 32K agreement. Estimate .035 h implementation and .075 h board. No extra program or change to either kernel.

At fd834ae3950 the 18-visit schedule passed 13 host tests including full rejection of out-of-range layouts on each visit. Both hybrid and uniform allocations and all 16 batch limits passed the constructor mock. Implementation and checks .021 h.

### Six ordered visits and signed routing at 910328133b9

Device .0982 h. Same full-depth QKV, direct corrections and signed router. All cold, resumed and teacher terminal logits agreed.

| Schedule | 128 s | 4K s | 32K s | Mean KL | p95 | Top-1 % | 128-position buckets, matches / scored |
|---|---:|---:|---:|---:|---:|---:|---|
| mixed12_first | 0.1659 | 2.7483 | 23.6431 | 0.0102148 | 0.0228303 | 95.87 | 1/1, 113/128, 126/128, 127/127, 51/52 |
| mixed18_first | 0.1601 | 2.5539 | 21.9456 | 0.004765 | 0.0174959 | 96.79 | 1/1, 119/128, 125/128, 126/127, 51/52 |

The two layouts differed from FP32 in 201352 and 201226 selections respectively, across 30385 and 30403 positions. The first changed decision for both was visit 2 row 14051, FP32 margin .395 ppm. The ordinary-router comparison first changed at visit 6. These signed layouts are faster than c5c3def23c5 for prefill but neither reaches 98%. Prefer the twelve-ordered ordinary router so far. Analysis .012 h.

**Report navigation and program boundaries.** Estimate .05 h. Preserve all early measurements in a linked development log and keep API evidence, costs and outcomes in this report. Check intra-document links, especially those pointing to server failures. Reconcile the calls in the generator with the fused decoder and prefill programs.

The early development log now has a separate file. Its 12 inbound evidence links, all links inside the report and log, and the program boundary source paths resolved before moving the text. The original experiment body was preserved verbatim. Actual .030 h for reconciliation, guide, navigation and checks.

**Batch-specific input projection.** 21703e10819 (.0332 h device) ran 108 launches with 90 successful comparisons. The four-option QKV pipeline saved 5.98–17.70 µs per sampled B4 visit, ~.72 ms per step, but cost another 11–17 µs per visit at B2. Stage the B4 schedule alone, check compatibility on every arithmetic layout before integration. The smaller B1 pipeline gain (~.14 ms) varied between runs. The separate 128-row controller reorganization saves an estimated 1.045 ms of ~180 ms at 36 corrected visits with down-only ceiling 2.108 ms, so skip it. Estimate .04 h for checks on the combined schedule.

At a7a29ce2fe0 the paired columns and BRISC-assisted expansion variants passed all 336 comparisons exactly with no changed routes, peak relative error 2.47 ppm. Median isolated costs at 128/256/512/1024/2048 changed from 2.000/3.348/5.542/9.965/18.680 ms to 1.906/2.468/3.880/6.986/13.251 ms. 24 folded visits and 16 chunks project 2.085 s off the 32K prompt at no arithmetic cost. Preserve the 64-row choice due to opposite results at visits 0 and 5. .0539 h device. Offline B4 checks passed 15 builds with at least 5160 bytes estimated margin to the kernel buffer limit and left the other widths alone. Host integration forecast includes a real graph replay.

**Diagnostic compatibility.** Estimate .025 h. The independent SWE activation diagnostic imports the serving defaults and constructs its own backbone. Once the new weights go live, it must share the same signed transforms, router planes and L1 reservation for its default comparison. Keep the override path for historical measurements.

Default and explicit loader branches passed a CPU selection check. The historical intervention loop, explicit diagnostic branch and reference generation remain identical by syntax tree. Setup and test .012 h. For a0ec1d78721 the final 35 RISC builds passed without PACK spills. The B4 selector reduced native text 1556/940/732 B at visits 0/18/41. Keep it at B4 only, with the new prefill dispatch from 01cdca3e00e.

At 48fd816b242 the shared reader with one-time staging passed the five single rows, 18 resumed comparisons, packed controls, local windows and physical 1M suffix in .0654 device h. Expanded/compact times for the last 512 rows were 276.968/281.203 ms vs 284.878/294.087 previously. At 32K plus 2048 global rows the new times were 37.49/38.86 ms. Include it for the 1M traffic saving, leaving the separate vector update off. The same schedule with the B4, wide expert, byte expansion and attention options passed all 16 batch configurations with both layout types, all 10 mocked hybrid tests, the launcher settings and the standalone CLI checks.

**Combined benchmark.** Measure 32K on the 9232-page layout at every batch width. Require bit-identical forks, three resumed suffix pages and reproduction of the adapter's teacher-forced metrics. The 12 ordered, 24 folded and 12 ordinary visit choices preserve the ordinary router with signed scaled QKV. From the stage trials expect ~.16 ms B1 and ~2.11 ms B16 from byte expansion, ~.72 ms at B4 from the new QKV schedule and ~2.1 s at 32K from expert load balancing on 24 folded visits. The one-load compact local attention path projects ~.61 s. Estimate .04 h host checks and .11 h device.

The integrated run 8c6959f23ad is queued. The timing harness shares the deployment switches, physical capacity, block allocator dimensions and trace budget. It allocates only the two input widths used in the sweep (128 and 2048), with extra profiling traces. Server and adapter jobs separately capture all twelve widths and the device sampler. At the earlier 1299.038 ms of other work per chunk, the projected 1M prefill with the shared reader is 2668.99 s at 12/24/12. Replace the estimate with an untimed warmup followed by the full prompt measurement.

**CPU coverage.** Estimate .035 h to make the staging checks permanent. Verify launcher defaults, decode bucket specializations, cache agreement, and internal prompt trace ownership without opening hardware.

The release CLI and 240 schedule tests passed on the staged final files, including checks for all physical KV planes, the four-row-only input pipeline, late resident attention and the two separated sampler traces. Setup and verification .016 h.

### Signed router with two ordered banks at c3c5976f4a2

.0873 device h. Shifted signs reduce the early bias in individual router matrix operations but can increase accumulated error. All cases below matched the independently replayed suffix. The second row adds corrections to the final control and WO branches.

| Schedule | 128 s | 4K s | 32K s | Mean KL | p95 | Top-1 % | 128-position buckets, matches / scored |
|---|---:|---:|---:|---:|---:|---:|---|
| mixed12_ordered | 0.1732 | 2.6945 | 23.1828 | 0.00932912 | 0.01633 | 97.25 | 1/1, 119/128, 127/128, 126/127, 51/52 |
| mixed12_project | 0.1738 | 2.7115 | 23.3364 | 0.00931501 | 0.0167491 | 97.25 | 1/1, 119/128, 127/128, 126/127, 51/52 |

The 209694 and 209744 changed sets vs FP32 begin at visit 2 position 14051 as with six ordered visits. Ordinary routing matched the same 424 of 436 positions with mean KL .002988 vs .009329 for signed. Select ordinary routing. .007 h analysis. The remaining 18-ordered choice also uses ordinary routing.

**Integrated layer audit.** Re-run the 49fd36dad82 golden comparison with the exact 8c6959f23ad options. The changes to wide expert dispatch and shared KV reads must not change a single layer's error measurements or any prompt-to-narrow replay. B4 additionally has the direct B16 fork comparisons from real history. Estimate .06 h device and .02 h analysis. The static configuration removes four unused input options only after checking the resulting schedules at every decode width.

**Final precision intervention.** The first reasoning pass on 49fd36dad82 localized a large median hidden error rise at visit 36 (21.692 to 554.747 ppm). Fix the 12/24/12 KV and ordinary signed-scaled projection layout and restore the missing corrections to all remaining experts, control and WO. The earlier late-projection-only case at 6b37d53f71f lost a top-1 match. Here the additional expert work costs up to 12 × 16 × (13.25 − 6.1) ms, ~1.37 s per 32K plus the measured .13 s for the other projections. A short unscaled mixed12 experiment had .0000718 KL with these additional corrections. Check long-position KL and agreement under the actual arithmetic. Estimate .015 h setup, .06 device h.

**Independent forks at 49fd36dad82.** 147.4 s (.041 h). On reasoning and SWE the first changed expert sets are at visit 26, position 293 and visit 25, position 712. Counts are 117 and 351. Median output error rises from 8.876 to 520.390 ppm across visits 35 and 36 in SWE, the same transition as reasoning. The 16 independent decode forks matched the prompt comparison including all logits and routes on both datasets. The combined run will supply the detailed table. Analysis .008 h.

The twelve-ordered candidate passed the host preflight against the exact schedule, including both layouts and all 16 batch sizes, validation of launch parameters, eight speed options, negative arguments, loader and counter unit tests. Twelve widths and five decode buckets. Estimate .02 h, actual .012 h.

**Eighteen-visit result at fd834ae3950.** .0471 device h. The expert set first diverges from CPU at visit 6, position 22966 (selection margin 0.0596 ppm). Total 170134 sets differ across 29459 positions. Against the split24 control, the first difference now comes at visit 20. The continuation agrees less often with CPU than the twelve-ordered case (422/436 vs 424/436), and mean KL is higher. Keep twelve. Analysis .007 h.

| Schedule | 128 s | 4K s | 32K s | Mean KL | p95 | Top-1 % | 128-position buckets, matches / scored |
|---|---:|---:|---:|---:|---:|---:|---|
| mixed18_pass | 0.1744 | 2.5106 | 21.5815 | 0.00374136 | 0.0105497 | 96.79 | 1/1, 117/128, 127/128, 125/127, 52/52 |

**Combined run at 8c6959f23ad.** 16.1072 ms at B1 32K with a 5.9058 ms floor, 36.67%. 32K prefill fell from 24.392 to 20.932 s, 3.46 s less with the tuned expert blocks and attention. 128 and 4K are .1692 and 2.4133 s. At the longest point, 2.94% useful FPU. This measurement includes trace replay through the model and excludes vLLM overhead. The post-capture free DRAM on this measurement harness was 494541824 bytes.

B16 at 32K took 94.0246 ms (29.86%). The largest decode excess was in attention and WO, 4.418 ms at B1 and 33.574 ms at B16. For 32K prefill, experts accounted for 9.518 s (8.914 s above the larger ideal floor), attention 4.117 s and input stages 4.060 s. Using the closer 23.617 s full-pool comparison gives 2.685 s saved, near the combined estimate of 2.71 s. Hardware .0760 h, analysis .012 h. All 15 shared and 15 final rows and three full suffix pages exact. All 436 scores reproduce the previous summary, mean .002987795, p95 .010572367, 424 top choices correct. Nine of the twelve misses were in the first full bucket. A 98% bound requires at least 428 correct, so the defect remains open.

Repricing the two prior SWE tasks with this schedule gives 14.158 hours projected for 100 tasks at four workers, median 1770 s, p90 2446 s and none past the 3000 s task deadline. At eight workers, 12.061 h and 49 past the deadline. Keep four. This projection extrapolates two trajectories, with unknown changes in answer lengths and tool delays on the larger set.

<details>
<summary>Integrated timing, floors and stage gaps at 8c6959f23ad</summary>


## Combined schedule with twelve ordered visits at 8c6959f23ad

The 9232-page pool has 12 expanded, 24 compact and 12 ordinary visits. Signed scaled QKV and ordinary router. Ordered experts with direct low products through visit 11 followed by folded products through visit 35. Shared expert inputs, 108-worker WO and resident ordinary attention.

### Shared prefixes

The second table under each decode heading gives measured time, useful DRAM time and excess time in microseconds.

| Batch | Cached tokens | Step ms | DRAM ms | Utilization |
|---:|---:|---:|---:|---:|
| 1 | 128 | 13.3700 | 5.0150 | 37.51% |
| 1 | 4,096 | 14.1314 | 5.2176 | 36.92% |
| 1 | 32,768 | 16.1072 | 5.9058 | 36.67% |
| 2 | 128 | 22.9780 | 6.8277 | 29.71% |
| 2 | 4,096 | 24.1071 | 7.7850 | 32.29% |
| 2 | 32,768 | 27.6044 | 8.2360 | 29.84% |
| 4 | 128 | 30.2795 | 9.2478 | 30.54% |
| 4 | 4,096 | 34.3294 | 10.5093 | 30.61% |
| 4 | 32,768 | 39.9871 | 11.7144 | 29.30% |
| 8 | 128 | 40.7810 | 12.7116 | 31.17% |
| 8 | 4,096 | 45.8217 | 13.3140 | 29.06% |
| 8 | 32,768 | 60.4501 | 18.0881 | 29.92% |
| 16 | 128 | 53.9226 | 15.5024 | 28.75% |
| 16 | 4,096 | 65.5314 | 18.5967 | 28.38% |
| 16 | 32,768 | 94.0246 | 28.0749 | 29.86% |

| Batch | Cached tokens | Block mixes + gates + QKV | Attention + O | TP sums + conv | Router + experts | Tail + remaining |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 3785 / 1157 / 2628 | 3022 / 361 / 2662 | 843 / 6 / 837 | 5062 / 3041 / 2020 | 658 / 450 / 208 |
| 1 | 4,096 | 3789 / 1157 / 2632 | 3734 / 563 / 3171 | 834 / 6 / 828 | 5061 / 3041 / 2020 | 714 / 450 / 264 |
| 1 | 32,768 | 3793 / 1157 / 2636 | 5669 / 1252 / 4418 | 850 / 6 / 844 | 5069 / 3041 / 2028 | 726 / 450 / 276 |
| 2 | 128 | 6754 / 1157 / 5597 | 4319 / 379 / 3940 | 1059 / 12 / 1047 | 10107 / 4830 / 5278 | 738 / 450 / 288 |
| 2 | 4,096 | 6755 / 1157 / 5598 | 5293 / 784 / 4508 | 1023 / 12 / 1012 | 10325 / 5382 / 4943 | 711 / 450 / 261 |
| 2 | 32,768 | 6732 / 1157 / 5575 | 9164 / 2161 / 7003 | 990 / 12 / 978 | 9935 / 4457 / 5478 | 784 / 450 / 334 |
| 4 | 128 | 8431 / 1157 / 7274 | 4980 / 416 / 4564 | 1357 / 23 / 1334 | 14725 / 7202 / 7524 | 786 / 450 / 336 |
| 4 | 4,096 | 8428 / 1157 / 7271 | 8462 / 1227 / 7236 | 1553 / 23 / 1530 | 15127 / 7653 / 7474 | 760 / 450 / 310 |
| 4 | 32,768 | 8429 / 1157 / 7272 | 16228 / 3979 / 12249 | 1339 / 23 / 1316 | 13066 / 6105 / 6960 | 926 / 450 / 475 |
| 8 | 128 | 11141 / 1157 / 9984 | 5163 / 490 / 4674 | 2074 / 46 / 2027 | 21491 / 10569 / 10923 | 912 / 450 / 462 |
| 8 | 4,096 | 11143 / 1157 / 9986 | 11453 / 2111 / 9342 | 2050 / 46 / 2003 | 20322 / 9550 / 10772 | 854 / 450 / 404 |
| 8 | 32,768 | 11136 / 1157 / 9979 | 26842 / 7616 / 19226 | 1887 / 46 / 1841 | 19526 / 8819 / 10707 | 1059 / 450 / 609 |
| 16 | 128 | 13045 / 1157 / 11888 | 6489 / 637 / 5852 | 3216 / 92 / 3124 | 30112 / 13166 / 16946 | 1061 / 450 / 610 |
| 16 | 4,096 | 13049 / 1157 / 11892 | 17584 / 3879 / 13704 | 3425 / 92 / 3333 | 30443 / 13018 / 17425 | 1031 / 450 / 581 |
| 16 | 32,768 | 13058 / 1157 / 11902 | 48464 / 14889 / 33574 | 3383 / 92 / 3291 | 27989 / 11486 / 16502 | 1131 / 450 / 681 |

### Restored final positions

| Batch | Cached tokens | Step ms | DRAM ms | Utilization |
|---:|---:|---:|---:|---:|
| 1 | 127 | 13.3691 | 5.0149 | 37.51% |
| 1 | 4,095 | 13.9138 | 5.2176 | 37.50% |
| 1 | 32,767 | 15.9092 | 5.9057 | 37.12% |
| 2 | 127 | 22.9391 | 6.9207 | 30.17% |
| 2 | 4,095 | 23.8437 | 7.5906 | 31.83% |
| 2 | 32,767 | 27.3003 | 8.2515 | 30.22% |
| 4 | 127 | 30.8950 | 9.7215 | 31.47% |
| 4 | 4,095 | 32.9869 | 10.5481 | 31.98% |
| 4 | 32,767 | 39.3973 | 12.2742 | 31.15% |
| 8 | 127 | 41.7613 | 13.5114 | 32.35% |
| 8 | 4,095 | 44.6973 | 13.6482 | 30.53% |
| 8 | 32,767 | 60.1908 | 19.0832 | 31.70% |
| 16 | 127 | 55.2341 | 16.9775 | 30.74% |
| 16 | 4,095 | 63.5426 | 18.1842 | 28.62% |
| 16 | 32,767 | 93.9965 | 29.3887 | 31.27% |

| Batch | Cached tokens | Block mixes + gates + QKV | Attention + O | TP sums + conv | Router + experts | Tail + remaining |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 127 | 3794 / 1157 / 2637 | 2963 / 361 / 2603 | 815 / 6 / 809 | 5062 / 3041 / 2021 | 735 / 450 / 285 |
| 1 | 4,095 | 3793 / 1157 / 2636 | 3455 / 563 / 2892 | 828 / 6 / 823 | 5066 / 3041 / 2024 | 771 / 450 / 321 |
| 1 | 32,767 | 3794 / 1157 / 2637 | 5456 / 1252 / 4204 | 816 / 6 / 810 | 5064 / 3041 / 2022 | 780 / 450 / 330 |
| 2 | 127 | 6758 / 1157 / 5601 | 4241 / 379 / 3862 | 968 / 12 / 956 | 10153 / 4923 / 5230 | 820 / 450 / 370 |
| 2 | 4,095 | 6758 / 1157 / 5602 | 5003 / 784 / 4219 | 975 / 12 / 963 | 10300 / 5188 / 5112 | 808 / 450 / 358 |
| 2 | 32,767 | 6755 / 1157 / 5598 | 8920 / 2161 / 6760 | 944 / 12 / 932 | 9878 / 4472 / 5406 | 803 / 450 / 353 |
| 4 | 127 | 8438 / 1157 / 7281 | 4876 / 415 / 4460 | 1318 / 23 / 1295 | 15337 / 7676 / 7661 | 927 / 450 / 477 |
| 4 | 4,095 | 8437 / 1157 / 7280 | 6865 / 1226 / 5639 | 1282 / 23 / 1259 | 15485 / 7691 / 7794 | 917 / 450 / 467 |
| 4 | 32,767 | 8427 / 1157 / 7270 | 14623 / 3979 / 10644 | 1365 / 23 / 1342 | 14134 / 6665 / 7469 | 848 / 450 / 397 |
| 8 | 127 | 11142 / 1157 / 9986 | 4992 / 489 / 4503 | 2004 / 46 / 1958 | 22589 / 11370 / 11220 | 1034 / 450 / 584 |
| 8 | 4,095 | 11143 / 1157 / 9986 | 9800 / 2111 / 7690 | 1946 / 46 / 1900 | 20771 / 9884 / 10887 | 1037 / 450 / 587 |
| 8 | 32,767 | 11146 / 1157 / 9989 | 25223 / 7616 / 17608 | 1911 / 46 / 1865 | 20751 / 9814 / 10937 | 1159 / 450 / 709 |
| 16 | 127 | 13041 / 1157 / 11884 | 6108 / 635 / 5473 | 2969 / 92 / 2877 | 31868 / 14643 / 17225 | 1247 / 450 / 797 |
| 16 | 4,095 | 13053 / 1157 / 11896 | 16278 / 3879 / 12399 | 2796 / 92 / 2703 | 30291 / 12606 / 17685 | 1125 / 450 / 675 |
| 16 | 32,767 | 13042 / 1157 / 11885 | 47077 / 14889 / 32188 | 2886 / 92 / 2794 | 29756 / 12800 / 16956 | 1236 / 450 / 785 |

### Tokens 0 + 128

Uninstrumented 0.169225 s, 1.163% useful FPU utilization. The second replay took 0.167199 s, with 0.164828 s between stage clocks. Maximum marker 1.453 µs. Maximum rank spread 0.1861 ms.

| Part | Observed ms | FPU ms | DRAM ms | Gap ms |
|---|---:|---:|---:|---:|
| experts | 96.3042 | 1.3107 | 34.3571 | 61.9471 |
| front_qkv | 27.4394 | 0.4723 | 1.5787 | 25.8608 |
| attention | 16.2352 | 0.0159 | 0.1111 | 16.1240 |
| mlp_mix | 9.3956 | 0.0238 | 0.5551 | 8.8405 |
| project | 6.4149 | 0.1430 | 0.3686 | 6.0463 |
| attn_tp_conv | 4.2066 | 0.0000 | 0.2062 | 4.0004 |
| mlp_tp_conv | 4.1448 | 0.0000 | 0.2246 | 3.9202 |
| other | 0.6876 | 0.0015 | 0.4513 | 0.2363 |

### Tokens 0 + 4,096

Uninstrumented 2.413328 s, 2.775% useful FPU utilization. The second replay took 2.412764 s, with 2.353096 s between stage clocks. Maximum marker 1.455 µs. Maximum rank spread 2.2386 ms.

| Part | Observed ms | FPU ms | DRAM ms | Gap ms |
|---|---:|---:|---:|---:|
| experts | 1195.3935 | 41.9430 | 83.2994 | 1112.0941 |
| front_qkv | 507.4730 | 15.1130 | 17.5343 | 489.9387 |
| attention | 312.6838 | 4.5763 | 3.6204 | 308.1075 |
| mlp_mix | 93.1335 | 0.7626 | 16.0402 | 77.0934 |
| project | 88.9195 | 4.5756 | 1.8432 | 84.3439 |
| mlp_tp_conv | 79.7532 | 0.0000 | 7.0874 | 72.6658 |
| attn_tp_conv | 73.5109 | 0.0000 | 6.4976 | 67.0133 |
| other | 2.2283 | 0.0015 | 0.9372 | 1.2911 |

### Tokens 4,096 + 2,048

Uninstrumented 1.229235 s, 2.824% useful FPU utilization. The second replay took 1.230666 s, with 1.199250 s between stage clocks. Maximum marker 1.498 µs. Maximum rank spread 1.9968 ms.

| Part | Observed ms | FPU ms | DRAM ms | Gap ms |
|---|---:|---:|---:|---:|
| experts | 595.7459 | 20.9715 | 38.3799 | 557.3660 |
| front_qkv | 253.8140 | 7.5565 | 8.7671 | 245.0468 |
| attention | 180.7151 | 3.5166 | 1.9456 | 177.1985 |
| mlp_mix | 46.5739 | 0.3813 | 8.0201 | 38.5538 |
| project | 44.4380 | 2.2878 | 0.9216 | 42.1502 |
| mlp_tp_conv | 40.2576 | 0.0000 | 3.5450 | 36.7126 |
| attn_tp_conv | 36.5911 | 0.0000 | 3.2501 | 33.3410 |
| other | 1.1143 | 0.0015 | 0.4686 | 0.6457 |

### Tokens 0 + 32,768

Uninstrumented 20.931995 s, 2.936% useful FPU utilization. The second replay took 20.918915 s, with 20.391245 s between stage clocks. Maximum marker 1.498 µs. Maximum rank spread 4.1361 ms.

| Part | Observed ms | FPU ms | DRAM ms | Gap ms |
|---|---:|---:|---:|---:|
| experts | 9518.0360 | 335.5443 | 604.0783 | 8913.9578 |
| attention | 4117.0260 | 115.4947 | 35.3313 | 4001.5313 |
| front_qkv | 4060.4423 | 120.9040 | 140.2741 | 3920.1681 |
| mlp_mix | 745.0265 | 6.1008 | 128.3213 | 616.7052 |
| project | 711.4394 | 36.6048 | 14.7456 | 674.8346 |
| mlp_tp_conv | 632.1652 | 0.0000 | 56.7173 | 575.4479 |
| attn_tp_conv | 589.2730 | 0.0000 | 51.9987 | 537.2743 |
| other | 17.8371 | 0.0015 | 7.4978 | 10.3393 |

### Tokens 32,768 + 2,048

Uninstrumented 1.441562 s, 3.066% useful FPU utilization. The second replay took 1.439142 s, with 1.402679 s between stage clocks. Maximum marker 1.454 µs. Maximum rank spread 1.7739 ms.

| Part | Observed ms | FPU ms | DRAM ms | Gap ms |
|---|---:|---:|---:|---:|
| experts | 599.6780 | 20.9715 | 46.8324 | 552.8456 |
| attention | 381.1160 | 13.0067 | 2.6337 | 368.1093 |
| front_qkv | 253.9092 | 7.5565 | 8.7671 | 245.1421 |
| mlp_mix | 46.5622 | 0.3813 | 8.0201 | 38.5421 |
| project | 44.4678 | 2.2878 | 0.9216 | 42.1800 |
| mlp_tp_conv | 39.1375 | 0.0000 | 3.5450 | 35.5925 |
| attn_tp_conv | 36.6936 | 0.0000 | 3.2501 | 33.4436 |
| other | 1.1148 | 0.0015 | 0.4686 | 0.6462 |

### 32K bank breakdown in milliseconds

| Visits | front_qkv | sliding | project | attn_tp_conv | mlp_mix | experts | mlp_tp_conv | global | Total ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0–5 | 364.357 | 222.502 | 87.525 | 73.967 | 88.760 | 1669.382 | 78.203 | 304.088 | 2888.784 |
| 6–11 | 371.741 | 222.601 | 87.472 | 74.606 | 49.636 | 1679.291 | 80.472 | 304.024 | 2869.843 |
| 12–17 | 377.532 | 231.821 | 87.490 | 73.264 | 55.094 | 1245.531 | 79.963 | 307.073 | 2457.767 |
| 18–23 | 660.010 | 231.778 | 87.485 | 73.226 | 128.159 | 1249.056 | 78.884 | 306.900 | 2815.499 |
| 24–29 | 674.025 | 231.609 | 87.488 | 73.236 | 134.080 | 1248.409 | 79.443 | 306.922 | 2835.213 |
| 30–35 | 660.132 | 231.635 | 87.490 | 73.198 | 128.131 | 1249.988 | 79.313 | 306.607 | 2816.494 |
| 36–41 | 568.248 | 276.579 | 93.315 | 74.025 | 100.008 | 590.609 | 77.877 | 178.236 | 1958.897 |
| 42–47 | 384.397 | 276.406 | 93.174 | 73.750 | 61.159 | 585.770 | 78.011 | 178.245 | 1730.912 |

</details>

**Combined layer comparison at 1114551c859.** 142.9 s (.0397 h) on device. Reported route counts, residual and layer errors and logits metrics matched 49fd36dad82 for both inputs at every visit. All 16 prompt and independent fork checks were exact on both inputs. B1 at position 512 was 13.715 ms and position 1024 took 13.801 ms. Analysis .006 h.

<details>
<summary>Combined per-visit comparison against the two FP32 references</summary>

Each row gives changed top-eight expert sets, median relative attention residual error, median relative
layer output error and largest relative layer output error. Errors are parts per million against FP32.
The reasoning and SWE prompts have 579 and 1066 input positions respectively. Visits start at zero.

- short mean KL / p95 KL / top-1 percent 0.00047102 / 0.00054575 / 100.00
- agent_first mean KL / p95 KL / top-1 percent 0.0053202 / 0.0064589 / 99.25

| Visit | Sets | Residual | Output | Peak | SWE sets | SWE residual | SWE output | SWE peak |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 1.607 | 2.077 | 11.3 | 0 | 1.649 | 2.243 | 8.9 |
| 1 | 0 | 2.004 | 1.957 | 7.0 | 0 | 2.039 | 2.048 | 8.0 |
| 2 | 0 | 1.807 | 1.851 | 5.1 | 0 | 1.852 | 1.903 | 5.3 |
| 3 | 0 | 1.742 | 1.796 | 5.8 | 0 | 1.749 | 1.873 | 7.4 |
| 4 | 0 | 1.682 | 1.705 | 4.8 | 0 | 1.718 | 1.751 | 10.4 |
| 5 | 0 | 1.743 | 1.671 | 5.9 | 0 | 1.736 | 1.758 | 8.4 |
| 6 | 0 | 1.407 | 1.565 | 3.5 | 0 | 1.469 | 1.653 | 4.2 |
| 7 | 0 | 1.887 | 1.945 | 5.8 | 0 | 1.974 | 2.104 | 5.7 |
| 8 | 0 | 2.183 | 2.346 | 6.8 | 0 | 2.199 | 2.398 | 6.1 |
| 9 | 0 | 2.527 | 2.751 | 8.6 | 0 | 2.497 | 2.775 | 9.0 |
| 10 | 0 | 2.786 | 2.755 | 9.5 | 0 | 2.663 | 2.696 | 8.9 |
| 11 | 0 | 3.350 | 3.333 | 14.1 | 0 | 3.015 | 3.082 | 13.2 |
| 12 | 0 | 4.101 | 4.261 | 17.7 | 0 | 3.935 | 4.296 | 17.5 |
| 13 | 0 | 4.527 | 4.349 | 19.7 | 0 | 4.344 | 4.257 | 20.2 |
| 14 | 0 | 4.528 | 4.320 | 23.1 | 0 | 4.227 | 4.250 | 25.6 |
| 15 | 0 | 4.262 | 3.947 | 24.3 | 0 | 4.029 | 3.933 | 26.2 |
| 16 | 0 | 3.554 | 3.291 | 19.7 | 0 | 3.461 | 3.324 | 23.7 |
| 17 | 0 | 3.021 | 2.000 | 14.4 | 0 | 3.069 | 2.010 | 31.8 |
| 18 | 0 | 1.868 | 2.124 | 18.9 | 0 | 2.028 | 2.314 | 74.1 |
| 19 | 0 | 2.160 | 2.245 | 22.7 | 0 | 2.300 | 2.440 | 83.3 |
| 20 | 0 | 2.475 | 2.640 | 28.2 | 0 | 2.545 | 2.745 | 80.3 |
| 21 | 0 | 2.790 | 3.079 | 41.0 | 0 | 2.834 | 3.152 | 75.1 |
| 22 | 0 | 3.268 | 3.422 | 51.2 | 0 | 3.152 | 3.508 | 74.9 |
| 23 | 0 | 3.984 | 4.473 | 62.3 | 0 | 3.890 | 4.555 | 92.4 |
| 24 | 0 | 5.087 | 5.430 | 61.6 | 0 | 5.104 | 5.766 | 112.0 |
| 25 | 0 | 5.153 | 5.291 | 57.7 | 1 | 5.312 | 5.611 | 126300.6 |
| 26 | 1 | 5.412 | 5.319 | 80158.4 | 0 | 8.027 | 8.463 | 95845.4 |
| 27 | 0 | 7.616 | 7.248 | 54425.7 | 0 | 8.314 | 8.237 | 74013.3 |
| 28 | 0 | 8.180 | 7.929 | 35728.3 | 0 | 7.130 | 7.285 | 56828.4 |
| 29 | 0 | 7.964 | 6.374 | 20532.5 | 1 | 5.787 | 4.779 | 49186.1 |
| 30 | 0 | 7.903 | 7.269 | 13509.8 | 4 | 3.428 | 4.005 | 94136.0 |
| 31 | 0 | 8.875 | 8.684 | 12061.9 | 4 | 4.081 | 4.390 | 67574.6 |
| 32 | 1 | 9.733 | 9.922 | 35322.9 | 8 | 4.707 | 5.142 | 74772.3 |
| 33 | 1 | 10.291 | 10.604 | 47744.1 | 9 | 5.346 | 5.804 | 90892.8 |
| 34 | 0 | 15.413 | 15.550 | 42043.2 | 8 | 5.984 | 6.735 | 120914.8 |
| 35 | 1 | 20.923 | 21.692 | 57364.9 | 5 | 7.547 | 8.876 | 205890.4 |
| 36 | 6 | 624.664 | 554.747 | 161515.0 | 12 | 570.558 | 520.390 | 169920.2 |
| 37 | 10 | 761.568 | 708.734 | 131581.0 | 14 | 562.803 | 532.918 | 166671.8 |
| 38 | 9 | 1141.194 | 1034.449 | 145410.6 | 16 | 692.308 | 683.114 | 200696.2 |
| 39 | 9 | 1101.329 | 983.130 | 104525.2 | 14 | 647.530 | 625.119 | 245056.1 |
| 40 | 3 | 1088.960 | 998.199 | 212496.7 | 25 | 697.612 | 655.383 | 287685.6 |
| 41 | 15 | 1358.957 | 1137.927 | 137904.7 | 24 | 793.733 | 672.699 | 490929.5 |
| 42 | 7 | 1077.057 | 1277.341 | 81221.6 | 17 | 718.445 | 912.817 | 430908.8 |
| 43 | 12 | 1267.500 | 1356.162 | 110852.2 | 27 | 859.232 | 1005.151 | 365822.2 |
| 44 | 9 | 1342.468 | 1372.135 | 180671.6 | 29 | 965.878 | 1039.201 | 269750.4 |
| 45 | 4 | 1442.165 | 1540.908 | 167487.0 | 41 | 1043.137 | 1177.104 | 335262.7 |
| 46 | 12 | 1657.327 | 1588.120 | 540716.9 | 42 | 1118.485 | 1055.685 | 709925.7 |
| 47 | 17 | 2090.073 | 1862.204 | 486049.5 | 50 | 1792.524 | 1738.546 | 708985.3 |

</details>

**Late correction result at 669b80a1832.** .0544 device h. At 128, 4K and 32K the costs were .1784, 2.6032 and 22.4576 s. The extra 1.526 s at 32K reduced mean KL by .000006 to .00298182, raised p95 to .0106052 and lost a top choice, 423/436. The suffix matched after resuming. The same first changed route at visit 6 position 22966 preceded 170170 changed sets. These late corrections do not recover the lost agreement. Leave them off. The discrepancy starts earlier than the storage transition. Analysis .007 h.

## Production configuration

The selected setup uses the ordinary eight-plane router, signed scaled QKV, signed TP sums, expanded KV for visits 0–11, compact for 12–35, ordinary for 36–47 and direct low products for the ordered prefix. Grouped expert products run with the measured width-dependent dispatch. The tuned schedules preserve the unoptimized arithmetic on the program checks. These settings, all 12 prompt widths, five decode buckets, TP4 worker limits and 192 MiB trace reservation are now defaults. The launcher binds to loopback and turns development mode off. The 50% fast configuration's accuracy was insufficient for release.

The standalone agent diagnostic uses the serving weight loader on default invocations. The replay, accuracy and allocation checks share the same memory settings. Optional worker timing records model entry and exit plus decode submissions. Its counters include the last prefills even when no decode follows. When evaluating speed, keep the production sampler active and separate host sampling in the instrumented teacher replay. No new core or plugin changes.

Estimate .08 agent h for launch, CPU checks, hooks and audit, ~.29 device h for the six adapter fixtures through 131K including independent cold and resumed controls. Start the 22-case API verifier on this exact commit after the offline controls are ready. The long CPU reference remains independent.

The first in-tree CPU-only preflight caught an import of the hardware sampler package through its shape module. The device guard stopped before importing TTNN. Load just the same standalone geometry module for the unit test so the host check stays independent. The staged test directory lacked the sampler initializer.

**Launch at 3d05333c791.** 116 of 116 guard-protected CPU checks passed, 2.638 s after formatting. The launch and hooks took .024 h. Test whether the first 32K bucket's changes occur at the same FP32 decision boundaries as the previous serving build. Compare the full unchanged masks, exact matched continuation masks and generated SWE populations. Record losses as well as recovered positions by FP32 margin. Estimate .05 h for the audit and comparison. Keep all wide-margin misses and all ties in the primary score.

The [decision comparison](tools/decision_report.py) recomputed identical scores and zero lost or recovered positions in a self-comparison on the initial served build's 553 and 436 rows. Absolute gaps are in FP32 logit units. Tests cover ties, both bin edges, masked errors, changed choice, different vocabulary sizes and nonfinite scores in the final incomplete block. 118 CPU checks passed with device imports forbidden. The tool is offline only. The deployed source remains 3d05333c791.

**FP32 decision changes.** 939318ec58f is the offline reporting change only. The first SWE prompt missed 8 of 1066, down from 153. All 67 generated targets matched and all eight misses had reference margins below .25. On the 32K reasoning continuation, 11 of 17 previous misses recovered and six new misses appeared. Of the current twelve, eleven gaps were below .25 and none was at least one logit. SWE at 10K and 32K had one and two misses respectively, also below .25. These are diagnostics, with all misses retained. Report implementation, CPU checks and first analysis .034 h, separate from board wait.

**End-to-end validation.** Run the unmodified 22-case suite on 3d05333c791 with 1,048,576 logical tokens and 192 MiB of traces. Then measure 128 output tokens with cold prefixes, compare staggered and resumed sessions to solo and offline controls, and run the two SWE and nine allowed Terminal tasks on this same worker. Budget .3 h warmup and parameters, .30 h speed and sessions (including 16 independent 32K prefills), .5 h SWE and 1.2 h Terminal. Test caps remain unchanged and every call is included in the sampling counters.

## Adapter accuracy at 3d05333c791

The 1,048,576-token hybrid adapter with 9,232 physical pages matched the cold, resumed and teacher-forced final logits exactly on all six datasets. The first resumed append checked logits after 17 positions of a partial page. The controls also ran offline with the same plans. Device job including compilation, warmup, checks and reporting took 651.4 s. First-pass 32K and 131K prefill times were 21.026 and 107.376 s. HTTP timings exclude these offline controls.

All figures compare the full 200,058-token vocabulary against the CPU FP32 reference. The matched population is the same 436 reasoning targets from the short text and the long continuations, including the next-token prediction at the prefill boundary. Agent first includes the original prompt plus the reply and also reports the reply in isolation. Both later agent samples consist entirely of model-written targets. No unpredictable tool replies are scored. The mask also excludes the ignored positions in each reasoning prompt. Positions label the previous input token.

At 32K the matched top-1 gap versus the new short score is 2.75 points. The 98% agreement target is still missed and p95 KL is higher than at short context. At 131K the gap is 1.61 points and p95 is still elevated. Both long mean and p95 are lower than the earlier serving build. The 131K result has seven misses, six of them among the first 128 targets after the boundary. The separate reversed-order CPU comparison in [the development record](DEVELOPMENT.md) also changes long predictions. It is a sensitivity test and does not change either the reference or the bound.

| Fixture | Population | Positions | Count | Mean KL | p95 KL | Top-1 |
|---|---|---|---:|---:|---:|---:|
| short | all scored | all | 553 | 0.0004710218 | 0.0005457519 | 100.00% |
| short | matched | all | 436 | 0.0003533684 | 0.0003497884 | 100.00% |
| long | matched | all | 436 | 0.002987795 | 0.01057237 | 97.25% |
| agent_first | all scored | all | 1066 | 0.005320212 | 0.006458866 | 99.25% |
| agent_first | generated | all | 67 | 1.011293e-06 | 3.118275e-06 | 100.00% |
| agent10k | generated | all | 512 | 0.0001012835 | 0.0003936131 | 99.80% |
| agent32k | generated | all | 512 | 0.0002827692 | 0.00126672 | 99.61% |
| long131k | matched | all | 436 | 0.002243678 | 0.009348786 | 98.39% |

| Fixture | Population | Positions | Count | Mean KL | p95 KL | Top-1 |
|---|---|---|---:|---:|---:|---:|
| short | all scored | 0-127 | 128 | 0.0008320394 | 0.003235153 | 100.00% |
| short | all scored | 128-255 | 128 | 0.001096056 | 0.001054378 | 100.00% |
| short | all scored | 256-383 | 128 | 6.675915e-05 | 0.0003271143 | 100.00% |
| short | all scored | 384-511 | 117 | 2.980198e-05 | 1.592489e-05 | 100.00% |
| short | all scored | 512-639 | 52 | 3.167098e-05 | 0.000193659 | 100.00% |
| short | matched | 0-127 | 11 | 8.602132e-06 | 1.78068e-05 | 100.00% |
| short | matched | 128-255 | 128 | 0.001096056 | 0.001054378 | 100.00% |
| short | matched | 256-383 | 128 | 6.675915e-05 | 0.0003271143 | 100.00% |
| short | matched | 384-511 | 117 | 2.980198e-05 | 1.592489e-05 | 100.00% |
| short | matched | 512-639 | 52 | 3.167098e-05 | 0.000193659 | 100.00% |
| long | matched | 32640-32767 | 1 | 0.002022589 | 0.002022589 | 100.00% |
| long | matched | 32768-32895 | 128 | 0.00731841 | 0.02298329 | 92.97% |
| long | matched | 32896-33023 | 128 | 0.0009874531 | 0.004882102 | 99.22% |
| long | matched | 33024-33151 | 127 | 0.001365502 | 0.004649107 | 98.43% |
| long | matched | 33152-33279 | 52 | 0.001232438 | 0.005632637 | 100.00% |
| agent_first | all scored | 0-127 | 128 | 0.001046853 | 0.001343558 | 100.00% |
| agent_first | all scored | 128-255 | 128 | 6.353492e-05 | 0.0001166451 | 100.00% |
| agent_first | all scored | 256-383 | 128 | 0.0002871413 | 0.0003575433 | 99.22% |
| agent_first | all scored | 384-511 | 128 | 0.02424455 | 0.001668777 | 100.00% |
| agent_first | all scored | 512-639 | 128 | 0.00101162 | 0.0007961624 | 100.00% |
| agent_first | all scored | 640-767 | 128 | 0.00563094 | 0.02396855 | 100.00% |
| agent_first | all scored | 768-895 | 128 | 0.003974967 | 0.01371629 | 97.66% |
| agent_first | all scored | 896-1023 | 128 | 0.008047436 | 0.06626252 | 96.88% |
| agent_first | all scored | 1024-1151 | 42 | 1.050084e-06 | 1.516678e-06 | 100.00% |
| agent_first | generated | 896-1023 | 25 | 9.461237e-07 | 3.257484e-06 | 100.00% |
| agent_first | generated | 1024-1151 | 42 | 1.050084e-06 | 1.516678e-06 | 100.00% |
| agent10k | generated | 10368-10495 | 126 | 0.0002699098 | 0.001233324 | 100.00% |
| agent10k | generated | 10496-10623 | 128 | 3.145982e-05 | 0.0001464782 | 99.22% |
| agent10k | generated | 10624-10751 | 128 | 5.221575e-05 | 0.0001295327 | 100.00% |
| agent10k | generated | 10752-10879 | 128 | 5.563491e-05 | 9.55114e-05 | 100.00% |
| agent10k | generated | 10880-11007 | 2 | 8.399891e-06 | 9.498158e-06 | 100.00% |
| agent32k | generated | 33536-33663 | 54 | 0.0006218942 | 0.002594146 | 100.00% |
| agent32k | generated | 33664-33791 | 128 | 0.0004069539 | 0.00111283 | 100.00% |
| agent32k | generated | 33792-33919 | 128 | 0.0001073673 | 0.0006841769 | 100.00% |
| agent32k | generated | 33920-34047 | 128 | 0.0001327439 | 0.0007084758 | 99.22% |
| agent32k | generated | 34048-34175 | 74 | 0.0003833949 | 0.002140609 | 98.65% |
| long131k | matched | 130944-131071 | 1 | 0.001193327 | 0.001193327 | 100.00% |
| long131k | matched | 131072-131199 | 128 | 0.003666609 | 0.01236416 | 95.31% |
| long131k | matched | 131200-131327 | 128 | 0.0007285917 | 0.003333218 | 100.00% |
| long131k | matched | 131328-131455 | 127 | 0.002810661 | 0.007918887 | 99.21% |
| long131k | matched | 131456-131583 | 52 | 0.001105969 | 0.004317787 | 100.00% |

### FP32 logit margins

The three margin columns are misses over total positions grouped by the gap between the two highest reference logits. Fixed and new count changes against the earlier adapter snapshots 4def4a1d25f for short and 32K, 76c122ccd66 for the first SWE reply, 10K SWE and 131K reasoning. A dash indicates no previous adapter logits for that population. The first 128 rows after the prefill prediction are included in all targets.

| Fixture | Targets | Count | Misses | <0.25 | 0.25 to <1 | ≥1 | Fixed | New | Both missed |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| short | all | 553 | 0 | 0/40 | 0/82 | 0/431 | 19 | 0 | 0 |
| short | matched | 436 | 0 | 0/27 | 0/64 | 0/345 | 11 | 0 | 0 |
| long | all | 436 | 12 | 11/39 | 1/55 | 0/342 | 11 | 6 | 6 |
| long | first 128 | 128 | 9 | 8/20 | 1/17 | 0/91 | 8 | 3 | 6 |
| agent_first | all | 1066 | 8 | 8/124 | 0/249 | 0/693 | 149 | 4 | 4 |
| agent_first | generated | 67 | 0 | 0/1 | 0/2 | 0/64 | 0 | 0 | 0 |
| agent10k | all | 512 | 1 | 1/22 | 0/27 | 0/463 | 2 | 0 | 1 |
| agent32k | all | 512 | 2 | 2/30 | 0/65 | 0/417 | — | — | — |
| long131k | all | 436 | 7 | 7/34 | 0/54 | 0/348 | 11 | 3 | 4 |
| long131k | first 128 | 128 | 6 | 6/18 | 0/16 | 0/94 | 5 | 3 | 3 |

### HTTP validation at 3d05333c791

TTI used the pinned unmodified suite with thinking disabled. Each of the 22 test identifiers occurred once. Server initialization took 200.41 s including 199.04 s of compilation. The scheduler reached 16 active rows and reported overlapped submissions. The API mix includes logprobs and penalties with host fallbacks. Both 128-input speed points stayed on device. The per-case matrix above includes this revision. Analysis estimate .012 h, actual .008 h.

The first three cold 128-input trials had client TTFT 224.46, 206.03 and 204.97 ms, averaged without discarding the first. A 46.60 ms difference between the client and engine means is material at this length. It cannot account for the full 111.82 ms gap to the TTFT goal. The first 16-user batch took 1.3345 s to first token on average.

At B16 with 4096 input tokens, the mean request observed 5.18 tokens/s after first text despite a model step of 65.53 ms. A batch took 142 decode submissions for 127 output intervals, with 65,536 prompt tokens arriving throughout. Audit by joining the worker events at consecutive sampling-counter boundaries. Distinguish the observed elapsed wall span, blocking prefill time and resident decode intervals. Estimate .045 h. All points run with the same server.

**Interleaved prefill accounting.** The [sweep analysis](tools/sweep_report.py) joins the API and worker counters to each forward, retiring one row after 127 decode submissions and checking the expected total exactly. For each blocking prefill, allocate its duration to requests already in decode, then average across all requests. For the model estimate, weight the interpolated time at each bucket by the active rows. It cannot represent differences in expert overlap, routing or measurement jitter. All negative residuals are retained. Engine intervals use the exact vLLM sum and count. The client times begin with streamed text, which can arrive after the first token. This is observable at B16 4K, with 22.861 vs 21.200 s first token. Of 26.212 s on the engine from first to last token, 18.166 s were spent in other users' prefills. The modeled decode time was 8.223 s, leaving −.177 s. This is a calibration discrepancy. Offline only, .029 h implementation and analysis, 120 CPU tests passed. The first offline attempt omitted the preceding counter anchor and failed its completeness check. Each window now supplies the preceding record with both absolute boundaries.

**Further floor analysis.** During the live checks, two independent CPU-only design reviews target the largest measured prefill and decode gaps. Measure the potential of changes to expert dispatch and accumulation (8.914 s excess at 32K) and paired attention (4.418 ms excess including projection at B1 32K). Estimate .13 h each. Require unchanged arithmetic and an explicit stage estimate before coding. No interference with the device job.

## Cold HTTP sweep at 3d05333c791

128 output tokens per request. Mean cold TTFT over all requests at a point. The client rate uses 127 subsequent token intervals, and the total decode column multiplies that rate by concurrency. End-to-end divides all generated tokens by trial wall time, including first-token latency. The three trials at one user and 128 inputs are averaged. All other points in this sweep had one trial, unique salt, zero prefix hits and no preemptions. Measurement wall .141 h including five concurrency points at 4K. The three priority TTFT measurements are 2.12×, 4.89× and 5.33× their targets. The tier uses the standard 560 GB/s proxy and the model card's active/total parameter counts. The separate workload floors use the requested 512 GB/s.

| Users | Input | TTFT s | Floor ms | Floor / TTFT | User t/s | Decode t/s | End-to-end t/s | Engine TTFT s | Engine ITL ms | Host steps | Preemptions |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 0.21182 | 54.796 | 25.87% | 73.19 | 73.19 | 64.87 | 0.16522 | 14.210 | 0/381 | 0.0 |
| 16 | 128 | 1.33451 | — | — | 17.17 | 274.68 | 233.51 | 1.29162 | 58.729 | 0/127 | 0.0 |
| 1 | 4096 | 2.44641 | 72.190 | 2.95% | 66.49 | 66.49 | 29.38 | 2.43526 | 15.088 | 0/127 | 0.0 |
| 1 | 2048 | 1.25939 | 54.949 | 4.36% | 68.52 | 68.52 | 41.11 | 1.23529 | 14.690 | 0/127 | 0.0 |
| 1 | 8192 | 4.98374 | 142.393 | 2.86% | 64.79 | 64.79 | 18.43 | 4.97205 | 15.471 | 0/127 | 0.0 |
| 1 | 32768 | 21.30645 | 620.556 | 2.91% | 60.98 | 60.98 | 5.47 | 21.22197 | 17.029 | 0/127 | 0.0 |
| 16 | 4096 | 22.86087 | — | — | 5.18 | 82.94 | 42.80 | 21.20012 | 206.396 | 0/142 | 0.0 |
| 16 | 32768 | 184.97371 | — | — | 0.74 | 11.88 | 5.70 | 184.73688 | 1347.882 | 0/247 | 0.0 |
| 2 | 4096 | 3.71073 | — | — | 29.63 | 59.27 | 31.95 | 3.67412 | 34.064 | 0/128 | 0.0 |
| 4 | 4096 | 6.18232 | — | — | 16.05 | 64.20 | 36.20 | 6.16124 | 62.494 | 0/130 | 0.0 |
| 8 | 4096 | 12.09299 | — | — | 9.59 | 76.70 | 40.13 | 11.10904 | 112.231 | 0/134 | 0.0 |

Host sampling covered 0/1797 steps (0.000%).

**FUNCTIONAL** at 128/128. Decode 35.29% of 207.41 t/s, TTFT 8.99× 23.571 ms. FUNCTIONAL needs ≥20.74 t/s and ≤235.71 ms. COMPLETE needs ≥103.70 t/s and ≤47.14 ms. At 512 GB/s the 13.663 ms step reaches 36.70% of the bandwidth bound (5.015 ms). The first-token floor of 54.796 ms is 25.87% of observed TTFT.

### Time from first to last token in the same sweep

All durations average over users. Engine seconds use inter-token latency counters. Other prefills and decode estimate are the two contributions described above. Remainder is engine time less those terms. Resident milliseconds average successive submissions with unchanged bucket and no intervening prefill or reload. The final column subtracts interpolated isolated step cost for those intervals, so scheduling, routing and calibration differences are included.

| Users | Input | Client s | Engine s | Other prefills s | Decode estimate s | Remainder s | Resident ms | Gap ms |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 1.7352 | 1.8047 | 0.0000 | 1.6995 | 0.1052 | 14.127 | 0.745 |
| 16 | 128 | 7.3977 | 7.4586 | 0.0000 | 6.8716 | 0.5870 | 56.561 | 2.455 |
| 1 | 4096 | 1.9100 | 1.9162 | 0.0000 | 1.7952 | 0.1210 | 15.025 | 0.889 |
| 1 | 2048 | 1.8535 | 1.8657 | 0.0000 | 1.7463 | 0.1194 | 14.592 | 0.842 |
| 1 | 8192 | 1.9602 | 1.9648 | 0.0000 | 1.8311 | 0.1337 | 15.351 | 0.933 |
| 1 | 32768 | 2.0828 | 2.1627 | 0.0000 | 2.0462 | 0.1166 | 16.834 | 0.722 |
| 16 | 4096 | 24.4982 | 26.2123 | 18.1658 | 8.2230 | -0.1765 | 60.269 | -5.332 |
| 16 | 32768 | 170.9874 | 171.1810 | 158.1328 | 10.4903 | 2.5578 | 59.662 | -10.056 |
| 2 | 4096 | 4.2857 | 4.3261 | 1.2154 | 3.0526 | 0.0581 | 24.174 | 0.059 |
| 4 | 4096 | 7.9129 | 7.9367 | 3.6442 | 4.3411 | -0.0486 | 33.129 | -1.213 |
| 8 | 4096 | 13.2471 | 14.2534 | 8.4935 | 5.7847 | -0.0249 | 44.366 | -1.489 |

The 16 independent cold 32K prompts fit the pool. After first token, 92.38% of the engine time went to other prefills. Batch 16 is practical for warm sessions and short inputs, but the 32K cold burst is poor for latency. For low interactive latency on long uncached requests, admit one at a time. Four workers are the chosen balance for SWE, which uses cached conversation prefixes. The 4K burst at that concurrency delivered 16.05 tokens/s per user with zero preemptions.

For comparison, one-user decode at 128 inputs declined from 87.60 to 73.19 tokens/s and 128-input TTFT grew 190.8 to 211.82 ms. At 4K and 32K TTFT fell from 3.142 and 29.007 s to 2.446 and 21.306 s. The more precise build cuts mean KL by 94% on the short matched set and 84% at 32K. At 16 users and 128 inputs, total decode fell from 306.85 to 274.68 tokens/s and TTFT improved from 2.028 to 1.335 s. Keep the improved long prefill and precision.

**Design reviews.** Both completed in .09 h each with no board jobs. In compact attention, the K and V correction expansion raises isolated B1 times by 29.02 µs sliding and 291.08 µs global over expanded storage. Storing all low planes expanded would take another 2.254 GiB per chip. The global proposal uses 32 otherwise free workers, each expanding K for two owners without changing persistent state. Saving one quarter to two fifths of the global excess projects .291–.466 ms at B1 32K, 4.27–6.84 ms B16, 8.58–13.72 ms B1 near 1M. Estimate .5–.8 agent h for an isolated opt-in test.

For experts, try two adjacent 16-token blocks of one expert in a single 32-row tile and keep high and low inputs separate for the first 12 visits. The main W13 and W2 reductions have projected total savings .68–.96 s at 32K. Require the same order and exact products. The schedule simulation covered 42,684 W13 and 240 W2 cases. Stage W13 first, estimate 1.35 agent h and evaluate W2 after measurements. Offline preparation only while the deployed server runs, at most two build threads per area.

### Served concurrency controls at 3d05333c791

Full profile after the sweep. The maximum simultaneous generation count was nine for ten staggered requests. The longest two finished 10,047 and 10,241 generated tokens. All six solo requests matched every ID of their corresponding staggered runs. A 30,000-input-token session reused 29,952 positions. All 97 tokens of its continuation matched a cold extension with zero prefix hits. All other cold checks had zero hits. Both 64-token controls, greedy and seeded, agreed exactly with independent offline controls and repeats. 0 of 11,318 submitted decode steps were sampled on the host. The test processed 62,935 new prompt tokens and took about .093 h. No concurrency failures.

The changed arithmetic does change greedy generations against 4b7a2a12817. The table is generated by [greedy_report](tools/greedy_report.py) from the two passing control runs after checking each run's repeats and solo replays separately. The longer teacher comparison uses the fixed SWE trajectories. Per-position accuracy against CPU, including any new losses, is in the [FP32 comparison](#fp32-logit-margins).

| Request | Outputs | Identical leading token IDs |
|---|---:|---:|
| greedy | 64 | 9 |
| seeded | 64 | 64 |
| stream-0 | 65 | 65 |
| stream-1 | 79 | 64 |
| stream-2 | 97 | 19 |
| stream-3 | 117 | 1 |
| stream-4 | 132 | 132 |
| stream-5 | 149 | 149 |
| stream-6 | 10047 | 57 |
| stream-7 | 10241 | 27 |
| stream-8 | 211 | 4 |
| stream-9 | 97 | 97 |
| continued | 97 | 97 |

Short SWE began at 07:02:09 UTC, one trial at a time. Preflight recorded usage, finish reason, time to first token, server settings and storage state. Estimate .5 h device plus .06 h to audit and summarize. Report both raw and audited with the two planned tasks as denominator.

**Eval timing audit.** The worker reports how many prompt positions it freshly executes. To count repeated work on the same session, measure the longest common prefix against all earlier logged forwards from that session. Separate reusable full pages from the last partial page and exclude the final generated token unless it is known to have executed. Verify the total against engine counters and the original 139-response trajectory. This covers serialized turns and is conservative about overlap across unrelated sessions. Estimate .065 h implementation and validation.

**Reuse audit result.** On the earlier 139 requests the [session trie](tools/reuse_report.py) accounted for all 6,482,810 prompt tokens, 6,312,320 hits and 170,490 executed. Of these 64,791 had already been seen in the same session. Full pages accounted for 56,192 positions across 116 turns and 8,599 were partial or terminal rows. Counting the final generated ID as executed would change the repeated count to 64,925. No hit exceeded the known session history. The first 17 requests of the new short run also reused exactly the previous prompt rounded down to 128 positions on all 16 continuations. Missing generated pages can increase both TTFT and device occupancy.

In the installed vLLM source, CacheConfig.prefix_cache_retention_interval defaults to 0. The sliding manager retains semantic boundaries but need not retain new pages during generation. At 128 every boundary becomes eligible. Check both policies on the recorded inputs with the pinned CPU allocator and a finite pool before deciding. Estimate .12 h. Trie implementation and first checks .034 h.

**First allocator control.** For the 139 earlier SWE prompts and completions, the vLLM CPU KVCacheManager with 9,232 pages and the deployed six-group layout reproduced observed hits on every turn at retention interval zero. At interval 128, 56,448 more positions were reusable, leaving 114,042 executions instead of 170,490. This includes two page completions assuming a final decode submission. Cache pages for all six groups are eligible for a hit on each completed page. Test concurrent eviction and hit length, including actual windows, before selecting. Estimate .065 h for a four-session stress check and a boundary condition at 1M.

**Retention pressure result.** Serial replay matched all 139 hit counts from the earlier short run. Two independent conversations produced the same hit counts when interleaved. For four simultaneous histories (two independent copies), the zero policy computed 340,980 new positions and the 128 policy 228,596 without assuming an extra terminal step or 228,084 if consumed, no hit regressions. Blocking prefill estimate falls from 295.26 to 205.77 or 205.40 s via the 8c6959f23ad timing curve. The saving is ~22 s per task, .62 h per 100 tasks before overlap. Maximum active cache use 28.71% and 28.75%. The CPU checks ran in .018 h including allocator harness setup and comparison.

In the initial stress test each of sixteen simulated requests independently scheduled 2,048 new rows. That exceeds the global batch budget sixteenfold and ran out of pages in the baseline allocator. With 2,048 total rows split evenly and 128 outputs per sequence, B1 at 1,048,448 prompt, B4 at 262,016 and B16 at 65,408 peaked at 89.98%, 91.17% and 96.54% respectively with both settings. Dense retention leaves unused entries evictable and does not increase the active pool requirement in this model. These are allocator tests. Live verification is still required.

Choose the pinned launcher option for 128-token retention in the next coupled serving test, estimate .034 h stage and guard tests. Require 30,080 positions reused from the original 30,000-input, 97-output request and still compare the continuation against cold. Test actual hit counts and replies on serial SWE. No vLLM or plugin source changes.

The [CPU allocator replay](tools/retention.py) repeats the proof with the six groups and original Request and KVCacheManager classes. Supply the two-task attempt with `--copies 2` for four histories or omit the attempt for capacity tests. Both checks reproduced the figures above with TTNN imports guarded. This is an allocator simulation with lockstep turns, not a wall-clock prediction for the scheduler.

The staged launcher test and per-bucket schedule test passed. The original scratch package missed the standalone geometry dependency, fixed by copying it into that package. Since disabling the device plugin also disables automatic platform inference, full engine CLI construction is reserved for the device job. The pinned CacheConfig parser alone returned 0 by default and 128 with the option. No running process was changed. Staging, reproduction and analysis .044 h.

**Key expansion experiment.** The isolated helper uses four 64 KiB K slots for two owners. The reader fetches the stable positions and page tables directly, waits for each owner's first publication credit and fetches each K tile once. PACK expands the compact codes in place. The writer requires owner credit and a NoC barrier before signaling CB21 readiness. V remains unchanged. No extra persistent storage. Run expanded and compact baselines and inactive and active helpers from the same binary. Require exact context and gate terms as well as raw sample pages including the reused slot. Cover 4K, 32K, a 1M endpoint with all page addresses, ragged, idle, short and 16×32K. All changes to shared headers are guarded by a standalone probe define.

Offline 20 processor compilations, 64 descriptor cases, 438 progress simulations, 231,924 addresses and 262,144 K words passed. Actual .23 agent h vs .5–.8 estimated, plus .014 h review. Estimate .02–.05 h device when available. The compact-to-expanded global timing difference is 291.077 µs per B1 32K visit. Seek 73–116 µs back on each of four visits, keeping the deployed six-plane storage.

**Paired W13 trial.** Use both 16-row halves of each expert input tile across two adjacent blocks of the same expert. Preserve the exact reduction order including the dedicated low product. W2 still consumes the original stash order. This is off by default, enabled only by the new scaled probe option. For the historical 18.660 ms baseline, W13 occupies 9.469 ms. Expected 5.95–6.90 ms with pairing, saving .49–.68 s for 192 such visits in a 32K prompt.

Offline checks covered 52 configurations, 15,080 cut schedules, 114 route matrices, 12,312 simulated workers and 2,097,152 FP32 split words. The precise SiTU callback compiled to the same 114 instructions. Disabled processor builds matched original allocated sections. Active timed object text 54,068 bytes, linked size to check on device. Estimate 1.35 h, actual .25 h plus .015 h for review. Device estimate .06 h first trial on visits 0 and 5, both sign settings, at 2,048. Require exact comparisons to the decoder and the old ordered implementation before tail checks.

**SWE runtime.** After 78 calls the first task had 50,152 output tokens and 4,541,069 cumulative input positions with 97.51% prefix hits. All 78 completed turns had one tool call and none was flagged by the automated transport, text or cap checks. This is longer than the 37,844-output initial smoke for the same task. Inspect call repetition and verification progress separately from the reply-level scan. Estimate .03 agent h. A longer sampled trajectory can affect the safe concurrency for SWE-100.

**First SWE result.** The verifier accepted psf__requests-1142 in 1,345.3 s after 87 replies with 54,169 outputs. 5,439,232 of 5,560,928 prompt rows were cached. A small-model triage of the first 80 calls found sustained debugging and compatibility detours but no obvious loops, cap or transport failures. Preliminary scan .033 h elapsed including monitoring. A separate post-verifier check will inspect every command for fetched fixes. Estimate .025 h.

**First audit.** Count psf__requests-1142 as a raw pass and audited failure. In the new run the agent inspected the newer installed Requests source in the environment. Harbor steps 31–32 read prepare_content_length in models.py, steps 36–37 read super_len in utils.py and step 42 wrote the matching target logic. Step 66 also reads the installed MockRequest in cookies.py. An open-network smoke scan restricted to fetch and installation commands missed the preinstalled source. The full audit includes this case under newer-release solution use. Reclassify any equivalent case in every set. No benchmark or reference patch is used by the serving implementation. Audit .015 h. Recalculate achievable task rates from observed uses of both tests with the measured prompts and new hit counts, estimate .05 h.

**Deadline plan.** The first task lasted 1,345.3 s. Its 54,169 outputs used all device sampling, with 136.81 s of blocking prefill and 18.54 ms between successive resident decode calls. Measured estimate 18.31 ms, residual .232 ms including sampling. Above 32K, 47,504 submissions used extrapolated or endpoint cost. Tools and per-turn waits added ~144 s.

Repriced the two prior short trajectories and this longer one using actual tool pauses, the fitted 8c6959f23ad prompt durations with 4% overhead, 2% decode overhead, 40 s setup/grading, the full eligible prefix and no reduced caps. At two workers the three-task mixture projected 19.74 h for 100 tasks (p90 1,869 s). At three workers the fixed B4 bucket projected 20.26 h and p90 3,091 s. At four, 17.26 h but p90 3,496 s, risking timeouts. Repeating only the newest 54K-output task projects 28.92 h at two and 21.82 h at four including over-cap durations. These estimates use three samples from two distinct tasks and do not estimate the full set's score. Analysis .025 h.

To limit artificial cutoffs choose two for the first ten. Prespecify a time-only rule with a 20% reserve on a tenfold extrapolation, switching to four for the final 90 only when the two-worker pace exceeds budget. No grade or answer enters the choice. Keep the original task order, agent, step and wall limits. Estimate .043 h harness implementation and checks.

The SWE-100 plan now supports the time-only choice at the existing boundary, leaving fixed-concurrency commands unchanged. With a 22 h target, ten tasks in ≤6,600 s keep two workers and a slower first ten select four. The plan and exact Harbor commands retain the actual worker counts for each group. The same 100 tasks, two groups and all agent, verifier and network settings are preserved. The CPU tests exercise both sides of the boundary, four malformed plans and the existing checkpoint. A separate rescan of the earlier two accepted trajectories did not find the newer-release access seen in the new Requests run.

**Audit follow-up.** Broadened the local review hints to include installed package locations, source introspection and indirect downloads. These are review candidates only. Every solved task still needs a verdict and evidence. The added fixture checks the original fetch case and new leads, and all five relevant source inspection steps from the first task were recovered. Estimate .025 h, actual .02 h. This is an offline report change and does not alter the model, trial artifacts or the active server. The timing rule passed 123 host checks and malformed plan tests before this addition.

### Short SWE evaluation at 3d05333c791

Both verifiers passed, raw 2/2, 100% (Wilson 95% 34.24–100%) against 79.2% for the card. 2,116.59 s elapsed, .58794 h vs .5 h planned. Task runtimes 1,345.28 and 758.13 s. 164 of 164 calls reported usage. The 75,635 generated tokens gave 54.81 tokens/s per user on the engine after first token and 35.73 tokens/s overall including tools and verification. Mean TTFT 1.4704 s. Host sampling 0/75,635 steps. No preemptions, cap hits, missing results or flagged replies. The entire suite ran on the same worker after the HTTP sweep.

8,734,848 of 8,933,242 input positions were cached (97.78%). 198,394 freshly computed positions across 195 forward calls matched usage and worker counts. Of these, 82,132 were repeated positions, 72,064 from full eligible pages in 146 requests and 10,068 partial or terminal positions. If the terminal output was also executed, 82,291 repeats. The interval change therefore has a large identified target on both measured trajectories. Blocking prefill time was 220.69 s vs 1,356.25 s calibrated decode, estimated prefill share 13.99%. Of 75,635 steps, 64,253 exceeded the last calibration point. The 75,471 resident intervals averaged 18.197 ms vs 17.932 ms modeled, .265 ms gap including sampling.

Terminal-Bench 2.1 began immediately with nine tasks selected before generation. Sequential trials use the previously prepared images and the same production worker. Estimate 1.2 h device plus .09 h analysis.

**SWE audit completed.** Audited 1/2, 50% (Wilson 95% 9.45–90.55%). Requests-1142 (<15 min) raw 1/1 (20.65–100%), audited 0/1 (0–79.35%). Steps 31, 32, 36 and 37 read the newer installed package including the fix before step 42 applied the same logic. Xarray (1–4 h) raw and audited 1/1 (20.65–100%). I corrected a preliminary suspicion about /opt by checking what Python actually loaded. Step 21 resolved /testbed/xarray/__init__.py to 0.16.3.dev94+g8cc34cb41, matching the base in step 9. Steps 13, 16 and 28–30 used earlier local history (Gradient, September 2018 and integrate, February 2019). Step 59 saw a link in the local changelog without fetching it. No pending verdicts. Review estimate and actual .01 h. Neither two-task proportion establishes agreement with 79.2%.

The completed four-trajectory simulation with observed tool pauses gives 17.88 h at two workers, p90 1,853 s, versus 15.44 h at four, p90 3,476 s and 24% exceeding 3,000 s. With only the two new traces the corresponding estimates are 20.43 h, 1,974 s and 17.91 h, 3,579 s with 49% over. Keep the two-worker start and 6,600 s checkpoint for the 22 h allowance. Timing model update .01 h.

### Long-session timing calibration

64,253 of 75,635 short SWE steps began beyond 32K. Extrapolation across the curvature of the attention cost can bias the estimated host gap. Add shared-prefix decode points at 64K, 128K and 256K to the million-token device profile using the same inputs, private pages and exact comparisons. Exclude these submissions from prefill timing. The worker timeline carries maximum position per submission, so the interpolated comparison still assumes equal positions in a bucket. Track counts and range of observations. This profiling change only estimates costs and has no production gain. Estimate .04 h host, <.02 h incremental device.

b7623beaddb adds optional --calibrate to the profile. Host controls passed 125 tests including the extra interpolation ranges and timeline checks. Actual .015 h host through commit. No serving changes. The 9 benchmark trials each have a 900 s task limit before environment and grading time. Preserve those limits across attempts.

### Terminal-Bench trial timeouts

First two trials at 3d05333c791. cancel-async-tasks passed, 292.75 s. cobol-modernization failed, 932.43 s. AgentTimeoutError after 900.005 s of agent work at 07:57:40.763 UTC. Last reply HTTP 200, first token 4.760 s, connection reset 126.092 s into the stream without final usage. No unresponsive worker. Keep the incomplete transport and missing usage flags. Latency and usage reconciliation for this evaluation cannot be certified by the original equality check. Add an offline breakdown of the engine's own independent counts and sums to report partial service without substituting for audited usage. Estimate .035 h development and checks.

Engine-only deltas matched 75,635 generated and 8,933,242 prompt tokens on the completed SWE run. Both synthetic interrupted cases preserved the missing client timing metrics. Only the internally consistent count case exposed the independent per-wall-second rate. On the first host suite the unrelated offline streaming fixture failed the 20 ms minimum after the first fragment once. Ten unchanged fixture runs, instrumented only on file readback, passed 100 replies with per-run minima between 20.923 and 25.491 ms. The mock emits fragments 25 ms apart, leaving 5 ms for scheduler delays. Keep the threshold and mock unchanged. Repeat the complete host suite and record any recurrence.

At e7f9a50ae1a all 126 host tests passed together after the unchanged repeated mock trials. Actual .028 h through hooks. No serving changes.

### Staging integrated program switches

Pre-stage optional integration of compact-global K helpers (estimate .35 agent h) and W13 paired rows (.20 agent h) in separate scratch areas. Use the previous 25–40% compact cost recovery and ≥2 ms W13 savings at 2048 rows as thresholds. No effect on current generation. Compare standalone timing and exactness before building full traces. The latter must also preserve the decoder's per-visit memory and configuration bounds. Estimate .04 h review and .10 h for an integrated profile if these pass. Terminal-Bench failure triage estimate .02 h.

cancel-async-tasks and count-dataset-tokens passed. The first two failures showed coherent agent work. COBOL stopped at step 33 with missing files and a wrong output (1/3 verifier checks). kv-store-grpc ended at step 22 with 5/7 checks passing and a schema mismatch. SetValRequest lacked the expected value field. Triage .011 h.

**Exactness before promotion.** Add an optional whole-vocabulary check to the 32K integrated profile against the prior adapter scores, including the prefill prediction and all unscored positions. Matching rounded quality metrics alone would miss small changes. No change to serving or existing precision thresholds. Estimate .02 h host plus the already planned integrated profile.

a9b90552122 adds --match-suffix for all 462 × 200,058 FP32 logits against the saved adapter tensor. Host check detected a one-bit perturbation, actual .016 h through hooks. Device comparison pending the kernel timings.

**Capped Pi reply.** largest-eigenval failed 3 of 27 checks. I verified the failing cases test_speedup[4], [6], [7] in the verifier summary. The eighth trajectory step followed six prior assistant turns and reached the configured 16,384 output tokens, with no tool call or visible final answer in reply 92. There was prior implementation and testing progress and no indication of repetition or corruption. Review .009 h. The public recipe gives no verified larger cap. Keep the preselected 16,384 tokens and all native task limits the same across both runs, and disclose the truncation. No selective rerun.

Reviewed optional W13 thresholding with two exclusive choices. Both keep the per-visit decoder schedule unchanged, select only ordered direct experts and choose by the padded width of the prompt. The check from the repository root passed. Staging and CPU checks .09 agent h vs .20 h planned, including 4,608 wide and 480 decode visits and 159 launch descriptors. Real history exercises widths 128 and 2048. Any selected threshold below 2048 also needs the full-pool test. The K-helper descriptor checks are separate. No default change.

**K helper integration review.** .27 agent h vs .35 estimated. All 95 private offline links and 824 inactive and 40 active descriptor checks passed. The candidate affects global decode visits 17/23/29/35. On the B16 profiled owner kernel the linked estimate including 4,096 bytes of metadata is 170,720 of 171,104 bytes, leaving 384 bytes. The distinct helper group is 6,816 bytes. Validate the actual link and full CB layout on hardware if the standalone gain warrants it. The 48-tile CB21 has three slots of 16. Grouped 32-tile reservations protect two slots and the two 16-tile pushes handle wraparound. The helper writes high and low before signaling completion. 7,864,320 stripe schedules and 1,015,810 simulated transfers passed. Dry-run merge with the prefill proposal verified. Actual review .011 h.

torch-tensor-parallelism reached its final response in 25 steps. Tests finished in 52.89 s, 12 failures and one pass across the column and row parallel linear tests. No tool timeout, server failure or transport symptom. Review .007 h.

The nine serial trials finished. Launch the queued K expansion and paired W13 probes only after server teardown. Compare every timed mode to its in-run controls.

### Terminal-Bench 2.1 subset at 3d05333c791

**4/9, 44.44% (Wilson 95% 18.88–73.33%)**, vs the card's 71.6% on 89. The difference of −27.16 points on nine selected tasks is inconclusive. Easy 0/1 (0–79.35%), medium 3/5 (23.07–88.24%), hard 1/3 (6.15–79.23%). No missing or unscored trials. Serial wall time 3,465.12 s, .96253 h vs 1.2 h estimated. End-to-end job 7,136 s including API cases, sweep, sessions, SWE and startup. Pi 0.83.0, Harbor 0.29.0, Terminal-Bench 2.1 revision 2, high reasoning, temperature 1, top-p 1, top-k and min-p 0, no turn limit, original 900 s agent limit, 16,384 per reply, task image networking. Prior assistant reasoning was present on 144/144 requests with history, 1,135/1,558 prior turns. This counts fields sent by the client. Exact preservation of all turns, sampling, limits, network and harness settings on the card are unknown. Full suite excluded due to restricted tasks.

| Trial | Seconds | Result |
|---|---:|---|
| cancel-async-tasks | 292.75 | pass |
| cobol-modernization | 932.43 | timeout, incomplete work |
| count-dataset-tokens | 179.54 | pass |
| kv-store-grpc | 215.56 | wrong protobuf schema |
| largest-eigenval | 326.00 | 3 performance tests failed, capped |
| log-summary-date-ranges | 75.24 | pass |
| merge-diff-arc-agi-task | 187.32 | pass |
| torch-tensor-parallelism | 661.98 | 12 test failures |
| write-compressor | 587.45 | missing /app/data.comp, capped |

write-compressor attempted five tool calls then the verifier failed all three checks on the absent output. The seven trajectory steps alone did not show the cap. Reply 153 reached 16,384 tokens without a final tool call or visible content. No garbling or loop identified. Last review .005 h.

**Service.** Host sampling 0/170,580 steps and zero preemptions. All 153 TTFT samples and 170,428 engine intervals reconcile internally to 170,581 generated tokens, giving 1.10655 s engine TTFT, 63.36 tokens/s per user between tokens and 49.23 tokens/s generated per wall second. The timeout left 6,652 generated tokens without proxy usage, so engine versus usage equality is false. Client-side TTFT averaged 1.18759 s, complete streamed calls gave 63.85 tokens/s and 163,929 reported tokens over 152 usage records (47.31 per wall second). Neither generated count is a count of tokens consumed by the agent. Prompt sources were 187,960 computed and 1,795,840 cached, total 1,983,800. Of 182,969 new positions with client usage, 129,129 repeated past work, including 120,320 eligible complete-page positions in 125 requests. 10,752 cached positions extended beyond the observed within-session history. Worker prefill took 160.912 s on 195 calls, estimated share 5.80% vs 2,613.47 s modeled decode. 170,427 resident submission intervals averaged 15.769 vs 15.322 ms modeled, leaving .447 ms including sampling. Maximum position 62,971, with 36,284 steps extrapolated beyond the 32K timing. Total analysis including per-task review ~.068 h vs .09 estimated.

### Compact K on adjacent workers at 85bfc3050dc

28/28 exact comparisons passed including ragged and inactive rows. Per global visit, microseconds, stand-alone. “Four” covers just the four compact global visits and estimates the step impact, positive for time saved.

| Case | Expanded | SAT | Standby | Active | Four, ms |
|---|---:|---:|---:|---:|---:|
| B1 128 | 48.48 | 78.87 | 78.09 | 88.17 | −.0372 |
| B1 4096 | 94.52 | 160.31 | 158.41 | 165.60 | −.0211 |
| B1 32768 | 248.39 | 536.96 | 538.55 | 433.40 | .4142 |
| B16 32768 | 2723.10 | 7015.28 | 7019.91 | 4994.31 | 8.0839 |
| B1 1048448 | 5211.09 | 13788.28 | 13798.30 | 9740.87 | 16.1896 |

Full-page expanded control uses the same numerical representation in more memory. Compact active recovered 35.9%, 47.1% and 47.2% of that gap at B1 and B16 32K and B1 final page. The 4K and 128 regressions are .15% and .27% of a measured step. Test in the fused program. No gain assumed for prefill. At 32K the projected B1/B16 steps are 15.693/85.941 ms, compared with 16.107/94.025 ms. Actual .037 h device.

**First paired results.** The first two 2,048-row controls showed zero delta and 3.99–4.00 ms gains per qualifying visit. Check all four, then 1, 17, 64, 128, 512, 1024 and 2047 live rows, including incomplete teams, before selecting any threshold. Estimate .045 h extra device time. At 16 chunks times 12 visits this would save ~.77 s per 32K prefill. The upcoming 32K integrated trial exercises 2,048 rows only above 128, independent of the 1024 choice. New switches opt in only for this trial. No change in deployed settings.

**Short traces.** The first set of W13 tails overturned the 1024-row working threshold. The plain 64/128-row savings were .332/.588 ms per applicable visit, vs a loss at 17 rows. Across the 12 ordered visits, ~4.0/7.1 ms of .169 s at 128 is material, especially on cache hits. Add a diagnostic threshold at 64 and leave the 32-row trace intact. Wait for complete controls across both signs and visits. The same ordered expert schedule applies only to wide traces. Compare serial 128 to packed 2048 prompts, all selected widths and feedback with the full pool. Estimate .035 h implementation plus .08 device h.

### Paired W13 microbenchmark at 4961402e874

All 32 cases preserved all rank-local output words, routing IDs and scales against the controls, including padded tails, two visits and both TP signs. 56.3 s (.0156 h) for the 2048 tests and 84.8 s (.0236 h) for other widths. All changes in µs saved per ordered visit, positive faster. Stage gains are from instrumented traces. Plain gain is from normal traces.

| Live rows | Min | Mean | Max | W13 mean | W2 mean |
|---:|---:|---:|---:|---:|---:|
| 1 | −7.29 | −3.54 | −1.16 | −2.12 | .01 |
| 17 | −65.36 | −45.02 | −35.53 | −35.22 | −2.92 |
| 64 | 271.05 | 304.29 | 332.06 | 317.04 | −17.86 |
| 128 | 588.25 | 621.50 | 651.09 | 612.58 | −8.21 |
| 512 | 1073.64 | 1114.43 | 1158.68 | 1044.02 | 5.11 |
| 1024 | 2068.31 | 2131.66 | 2224.86 | 1988.40 | −49.94 |
| 2047 | 4074.92 | 4127.78 | 4175.09 | 3795.26 | .90 |
| 2048 | 3939.19 | 3980.03 | 3999.51 | 3694.29 | −18.28 |

Project .7642 s saved over 32K and 7.46 ms at 128. The worst average W2 loss was 2.34% of the plain net gain at that width. The threshold test and additional checks in 78d00c654d0 passed 127 host tests. Actual .026 h through hooks. Use the full-pool comparison to test the lower threshold, including the 12 selected prompt widths. No selection until the full decoder runs.

### Integrated comparison at 778fb43be3b

With global key helpers and 2048-row ordered W13, the five decode widths passed the sharing and restored-row checks at 128, 4096 and 32768. The 462 × 200,058 full-vocabulary FP32 words matched the saved serving adapter at 3d05333c791 bit for bit. So did each complete-page prefill in the teacher-forced suffix. The 436 scored positions retained .002987795 mean KL, .01057237 p95 and 97.25% top-1. The profiled B16 decoder linked and ran on all four chips. B1/B16 gains at 32K .3340/7.9892 ms vs .4142/8.0839 expected. 32K prefill improved .74024 s vs .7642 s expected. Duration 20.19175 s vs 20.9320, 3.044% useful FPU. Real 4K prefill 2.32335 s, 2.883%. The second trial uses the same decoder with the ordered projection threshold lowered to 64 for short traces, including the packed-versus-serial 128 check.

All times in milliseconds, gain equals previous minus current. Fresh continuation pages. Both use 1M context, 9,232 physical pages. Eager setup, extra timing markers and validation replays excluded. The standalone W13 threshold of 2048 leaves the 128-input calibration unchanged.

| Users | Cached | Old step | New step | DRAM | Utilization | Gain | Attention gain |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 13.3700 | 13.4836 | 5.0150 | 37.19% | -0.1136 | -0.0119 |
| 1 | 4096 | 14.1314 | 14.2615 | 5.2176 | 36.59% | -0.1301 | -0.0360 |
| 1 | 32768 | 16.1072 | 15.7732 | 5.9058 | 37.44% | 0.3340 | 0.3754 |
| 2 | 128 | 22.9780 | 23.1393 | 6.8277 | 29.51% | -0.1613 | -0.1008 |
| 2 | 4096 | 24.1071 | 24.1914 | 7.7850 | 32.18% | -0.0843 | -0.0161 |
| 2 | 32768 | 27.6044 | 26.7566 | 8.2360 | 30.78% | 0.8478 | 0.9056 |
| 4 | 128 | 30.2795 | 30.4950 | 9.2478 | 30.33% | -0.2155 | -0.1149 |
| 4 | 4096 | 34.3294 | 34.2937 | 10.5093 | 30.64% | 0.0357 | 0.1295 |
| 4 | 32768 | 39.9871 | 38.1507 | 11.7144 | 30.71% | 1.8364 | 1.9875 |
| 8 | 128 | 40.7810 | 40.9823 | 12.7116 | 31.02% | -0.2013 | -0.0668 |
| 8 | 4096 | 45.8217 | 45.5897 | 13.3140 | 29.20% | 0.2320 | 0.3956 |
| 8 | 32768 | 60.4501 | 56.5496 | 18.0881 | 31.99% | 3.9005 | 3.9278 |
| 16 | 128 | 53.9226 | 54.1104 | 15.5024 | 28.65% | -0.1878 | -0.1235 |
| 16 | 4096 | 65.5314 | 64.8116 | 18.5967 | 28.69% | 0.7198 | 0.8781 |
| 16 | 32768 | 94.0246 | 86.0354 | 28.0749 | 32.63% | 7.9892 | 8.1307 |

At 32K the instrumented expert spans by bank were as follows. Only the first two used the new projection schedule.

| Visits | Previous | Current | Gain |
|---|---:|---:|---:|
| 0–5 | 1669.38 | 1318.00 | 351.38 |
| 6–11 | 1679.29 | 1324.77 | 354.52 |
| 12–17 | 1245.53 | 1245.94 | -0.41 |
| 18–23 | 1249.06 | 1248.67 | 0.39 |
| 24–29 | 1248.41 | 1248.19 | 0.22 |
| 30–35 | 1249.99 | 1250.26 | -0.27 |
| 36–41 | 590.61 | 591.06 | -0.45 |
| 42–47 | 585.77 | 585.74 | 0.03 |

Profile took .0873 h on device. Analysis .012 h. 128-context decode costs .114–.216 ms extra, <1% in every bucket. 32K is faster at all widths, by 2.07–8.50%. A per-request switch between two traces would need history tracking through async feedback and another set of decode programs in the trace budget. The absolute upper bound for B1 at the shortest context is .114 ms/step. Use long session performance and all-bucket scores to decide. Do not weaken the existing full-vocabulary check.

### Full pool under the 64-row policy at 78d00c654d0

287.24 s (.0798 h). All 12 prompt widths, 5 decoder widths and both feedback modes fit at full capacity, with 153,899,008 bytes of free DRAM per rank and 58,777,600 bytes free in the 192 MiB trace region. Same allocation after replay and scoring. The independent 128-row calls took 2.46973 s for sixteen prompts (154.36 ms each) and their packed 2,048-row trace took 1.09644 s. Both logits and the subsequent decode were exact. All 9 partial prefix checks (96, 160, 192, 224, 736 and combinations 480, 960, 1472, 1984) matched final and next logits and saved .069–.202 s each. All 553 short predictions and all 67 generated first SWE predictions kept top-1, with the same KL summary and exact cold and resumed control logits.

**Selection.** Use the compact global K helpers and W13 at 64 rows and above. The standalone savings, integrated profile and all selected task lengths favor this over the 2048-only choice. Preserve the model's arithmetic and 1M capacity. Enable the 128-token prefix retention interval on the actual checkpoint to reduce repeated prefill work at tool turns. Require the continuation test to use the first page completed by generation. Also mark an address used only in the vector PACK specialization as maybe unused in other processors, removing repeated compiler diagnostics. No change to the operations. The previous deployment is the exact reference for all six adapter tensors and served controls. Estimate .025 h promotion, .19 h accuracy, .56 h server warmup/API/sweep and stress, .60 h short SWE, 1.1 h Terminal subset. The next API suite on these settings must run before broader evaluations.

**70c002d4a37 adapter.** The production settings passed 127 host tests before commit and a full tensor comparison against 3d05333c791 on all six populations, including masked rows. The same numeric scores apply. Next require the same exact server controls, a repeat of every API case and extra prefix hits under the stronger check.

### Six-fixture adapter comparison at 70c002d4a37

646.7 s total (.1796 h) on device after .009 h promotion through hooks. The compiled kernels no longer emit the unused-variable warning on the other processors. On the served configuration, all six cold-prefill and continued-session comparisons passed, including the intermediate boundary plus 17 check. Saved tensors for 579, 462, 1066, 512, 512 and 462 rows in short, long, agent_first, agent10k, agent32k and long131k matched 3d05333c791 as signed 32-bit words including unscored rows, 718,808,394 values total. The full [per-position-bucket table](#adapter-accuracy-at-3d05333c791) for these six fixtures applies identically, including masks. Both generated 54-line score reports compared byte for byte. The 32K reasoning discrepancy remains, including its nine misses in the first 128 rows after the prefill prediction. First-pass prefill was 6.228 s at 10,371 agent tokens, 20.282 s at 32,768 reasoning, 21.462 s at 33,611 agent and 104.082 s at 131,072 reasoning. Previous 6.460/21.026/22.211/107.376 s. Analysis .009 h.

### Serving comparison at 70c002d4a37

Engine startup 224.65 s including 223.23 s compilation. The server reported the requested retention interval of 128. All 22 unique API identifiers passed in 439.55 s with the original pinned harness. The parameter suite deliberately exercises options that sample on the host. The parameter table and per-case matrix include this run.

First cold 128-input trials 217.31, 219.47 and 228.44 ms TTFT, engine mean 169.98 ms vs client 221.74 ms. 72.41 tokens/s per user, 63.83 including prefill. At B16 the corresponding TTFTs averaged 1.389 and 1.429 s, 17.55 tokens/s per user, 280.73 total. No preemptions or host decode samples at these two points. Vs earlier 73.19 tokens/s and .21182 s for B1 this is a small short-prefix regression. Measure the gain across long sessions before the final decision.

### Cold HTTP sweep at 70c002d4a37

The same sweep and usage checks as the previous server. The first-token floor column uses the greater of useful FPU and weight-bandwidth minima plus first output work. The tier calculation uses the rounded card parameters separately, as above. Each point produces 128 tokens per request.

| Users | Input | TTFT s | Floor ms | Floor / TTFT | User t/s | Decode t/s | End-to-end t/s | Engine TTFT s | Engine ITL ms | Host steps | Preemptions |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 0.22174 | 54.796 | 24.71% | 72.41 | 72.41 | 63.83 | 0.16998 | 14.415 | 0/381 | 0.0 |
| 16 | 128 | 1.42886 | — | — | 17.55 | 280.73 | 235.27 | 1.38890 | 57.423 | 0/127 | 0.0 |
| 1 | 4096 | 2.35144 | 72.190 | 3.07% | 66.02 | 66.02 | 29.84 | 2.34180 | 15.286 | 0/127 | 0.0 |
| 1 | 2048 | 1.19030 | 54.949 | 4.62% | 68.35 | 68.35 | 41.98 | 1.16275 | 14.759 | 0/127 | 0.0 |
| 1 | 8192 | 4.76627 | 142.393 | 2.99% | 65.84 | 65.84 | 19.12 | 4.74746 | 15.307 | 0/127 | 0.0 |
| 1 | 32768 | 20.49826 | 620.556 | 3.03% | 63.70 | 63.70 | 5.69 | 20.43797 | 16.101 | 0/127 | 0.0 |
| 16 | 4096 | 21.75220 | — | — | 5.35 | 85.61 | 44.60 | 20.31940 | 198.669 | 0/142 | 0.0 |
| 16 | 32768 | 178.35126 | — | — | 0.77 | 12.36 | 5.92 | 178.07407 | 1295.397 | 0/247 | 0.0 |
| 2 | 4096 | 3.61555 | — | — | 30.55 | 61.09 | 32.82 | 3.54011 | 33.450 | 0/128 | 0.0 |
| 4 | 4096 | 5.96913 | — | — | 16.16 | 64.63 | 36.91 | 5.94145 | 62.100 | 0/130 | 0.0 |
| 8 | 4096 | 11.66042 | — | — | 9.69 | 77.56 | 41.08 | 10.70388 | 110.914 | 0/134 | 0.0 |

Host sampling covered 0/1797 steps (0.000%).

**FUNCTIONAL** at 128/128. Decode 34.91% of 207.41 t/s, TTFT 9.41× 23.571 ms. FUNCTIONAL needs ≥20.74 t/s and ≤235.71 ms. COMPLETE needs ≥103.70 t/s and ≤47.14 ms. At 512 GB/s the 13.811 ms step reaches 36.31% of the bandwidth bound (5.015 ms). The first-token floor of 54.796 ms is 24.71% of observed TTFT.

#### Interleaved prefill and decode

Client and engine are seconds in 127 output intervals after first text and first token respectively. “Other prefills” weights blocking calls by the number of requests that have entered decode. Model times use 778fb43be3b by bucket and maximum position. The residual includes estimation error. A partially occupied bucket can finish sooner than calibration with every row active. Asynchronous submission intervals can also be shorter than device execution. Preserve negative residuals to show that uncertainty.

| Users | Input | Client s | Engine s | Other prefills s | Decode estimate s | Remainder s | Resident ms | Gap ms |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 1.7540 | 1.8307 | 0.0000 | 1.7140 | 0.1167 | 14.281 | 0.785 |
| 16 | 128 | 7.2383 | 7.2928 | 0.0000 | 6.8936 | 0.3992 | 56.295 | 2.016 |
| 1 | 4096 | 1.9236 | 1.9414 | 0.0000 | 1.8116 | 0.1297 | 15.251 | 0.986 |
| 1 | 2048 | 1.8582 | 1.8744 | 0.0000 | 1.7618 | 0.1126 | 14.718 | 0.846 |
| 1 | 8192 | 1.9290 | 1.9440 | 0.0000 | 1.8391 | 0.1050 | 15.152 | 0.671 |
| 1 | 32768 | 1.9937 | 2.0448 | 0.0000 | 2.0036 | 0.0412 | 15.970 | 0.193 |
| 16 | 4096 | 23.7359 | 25.2310 | 17.4541 | 8.1319 | -0.3550 | 58.402 | -6.462 |
| 16 | 32768 | 164.3364 | 164.5154 | 152.1574 | 9.6442 | 2.7139 | 55.161 | -9.288 |
| 2 | 4096 | 4.1576 | 4.2482 | 1.1653 | 3.0631 | 0.0198 | 23.944 | -0.253 |
| 4 | 4096 | 7.8603 | 7.8868 | 3.4973 | 4.3363 | 0.0532 | 33.808 | -0.495 |
| 8 | 4096 | 13.1000 | 14.0861 | 8.1573 | 5.7548 | 0.1740 | 44.950 | -0.665 |

At 32K B1, TTFT improved by .808 s and user rate by 4.46% against 3d05333c791. At B16 over 32K, other prefills account for 152.16/164.52 s (92.5%) of mean engine time in the 127 decode intervals. At B16 over 4K, 17.45/25.23 s (69.2%). These are simultaneous cold inputs. At 128 inputs all rows fit in one prefill, so there is no intervening prefill activity. Client TTFT still exceeds all three one-user targets. Initial sweep analysis .006 h. Check sessions and tool-loop workload with exactly this server before selection.

### Concurrent session checks at 70c002d4a37

The 10 staggered requests reached 9 overlapping generations. The two long streams emitted 10,047 and 10,241 tokens. The six solo reruns matched, as did repeated 64-token greedy and seeded controls, offline controls, the accepted 3d05333c791 streams and the salted cold continuation. The 30,000-input parent with 97 generated tokens gave **30,080 cached positions** on continuation versus 29,952 at 3d05333c791 and zero on the cold control. This reuses the completed page including 80 generated tokens. All 11,318 decode steps ran full sampling on the device. Fresh positions 62,807. No mismatches. Session validation and sweep including startup and API suite took .430 h vs .56 h estimated. SWE-short began on the same server.

### Retained SWE short run, first trial

psf__requests-1142 passed the verifier after 886 s. 78 turns, 42,061 output tokens, 3,458,048 of 3,511,899 prompt tokens cached. Of 53,851 new positions, 4,577 partial or terminal positions repeated, zero full eligible pages repeated. This supports retaining the interval at 128. The trajectory shows steps 63–67 consulted super_len and prepare_body in the installed Requests 2.31.0 identified in step 16. Step 69 implemented its current-position subtraction logic and step 78 included it in the final diff. Count this as a fetched fix. The standard-library cookiejar reads at 47–49 are unrelated. Review .018 h.

### SWE-short at 70c002d4a37

**Raw 2/2 (100%, Wilson 95% 34.24–100%), audited 0/2 (0%, 0–65.76%)**, against the 79.2% 500-task card. Both solves used external fixes. The first, Requests, is detailed above. In pydata__xarray-3993, step 34 downloaded the GitHub API file list of PR 3993 and step 35 printed those patch hunks, including integrate. Steps 40–42 then edited the corresponding files. Steps 64/66/67 read source and tests at f4b95cd. Earlier local repository history was separate. No pending verdict. Each stratum (<15 min and 1–4 h) is raw 1/1 (20.65–100%), audited 0/1 (0–79.35%). Two trials cannot measure general capability. Neither a comparison to a card with unknown fetch policy nor the change from the previous short run identifies a serving regression. Keep the verified settings and audit the larger sample in the same way.

Elapsed 1,697.42 s (.47151 h vs .6 h budget). Trial times 885.97/799.55 s. 166/166 calls with usage, no unscored or missing trials, reply flags or preemptions. Mean TTFT .95282 s. 58.16 tokens/s per user between tokens and 37.39 generated per wall second including tools. The device did all 63,471 full-sampling steps, 0% on host. All 164 calls with prior assistant turns sent some reasoning, 5,601 of 6,831 turns across calls. This measures client fields. Sampling, network and agent remained as in the [recipe](evals/README.md).

Cache hits 7,459,584/7,579,589 (98.42%). 120,005 newly computed positions, 180 prefill calls, 10,001 repeated partial or terminal positions (10,153 counting the last reply ID), **zero eligible full-page repeats** vs 72,064 previously. The conversations and generated lengths differ. 139.43 s blocking prefill vs 1,061.71 s calibrated decode (11.61% prefill). 63,305 resident intervals averaged 17.140 ms vs 16.728 ms calibrated, residual .412 ms. 45,398 steps beyond 32K, maximum 91,199, to recalibrate after long profiling. Second audit and service check .014 h. Estimate .02 h timing projection update.

### SWE-100 timing decision

Using actual pauses from all six short trajectories of these two tasks, full eligible-page reuse and 778fb43be3b timing with a 4% prompt and 2.5% decode allowance, plus 40 s setup and grading per task, projects 16.67 h at two workers (p90 1,756 s), 13.89 h at four (p90 3,106 s, 15% over the 3,000 s agent limit). The last two alone project 15.83 vs 13.23 h. The four most recent project 17.70 vs 14.78 h. All are estimates from repeated trajectories, not a claim about the other 98 tasks. Preserve the fixed 6,600 s criterion on the first ten at two workers. 619 GiB free disk and 128 GiB available memory before the long job. Projection update .007 h. No change to the model, harness or trial limits.

### Trial-level accounting

Both retained SWE answers used external fixes, and Terminal timeouts can leave incomplete usage. Make the longer evaluation auditable per task, joining Harbor's completed session to its requests, counts, flags, independent verifier outcome and reviewed evidence. Keep missing and unscored trials in the denominator. Require every raw SWE solve to carry a verdict. Publish no model reply or raw trajectory text. Estimate .06 h to implement and test the offline table.

The [trial-level reporter](evals/trial_table.py) at 3089712d703 reconciled all 166 requests of the retained SWE run and all 153 requests of the first Pi run. It preserves the 32/33 usage coverage on the timed-out COBOL trial and checks duplicate, missing and mismatched trial identities, counters and audits. 132 host tests passed, .026 h actual. No change to running evals.

**Timeout with a valid result.** cancel-async-tasks finished with reward 1.0 and Harbor reward_valid true even though the agent hit its 900 s time limit. The verifier evaluates the files present at cutoff. The final response was an HTTP 200 with TTFT .950 s and a broken pipe after 15.105 s, coincident with the agent timeout. Keep both the valid outcome and the exception visible in the table and test that neither suppresses the other. No scoring change. Estimate .02 h.

At 6072a9e8039 all 133 offline tests passed and the completed SWE and earlier Terminal tables were byte-identical. .016 h through hooks. In the first new Terminal trial all six verifier tests passed in 13.96 s including cancellation across concurrency limits. 24 trajectory steps with continued tool use and no identified corruption. Independent review .006 h.

The retained largest-eigenval attempt timed out after 18 tool-backed steps. All five failures in the verifier summary are test_dominance_eigenvalue[6] through [10], with 22 other checks passing. The final response had a reset connection after 32.106 s, first token 1.096 s. No evidence of a loop. The independent review took .006 h. Before the last task, seven of eight trials had valid rewards of 1 including torch-tensor-parallelism. 619 GiB free disk and 124 GiB available RAM. Queue SWE-100 on the same immutable 70c002d4a37, with a fresh timeline and output path. Only one job at a time.

### Terminal-Bench 2.1 subset at 70c002d4a37

**7/9 (77.78%, Wilson 95% 45.26–93.68%)** versus 71.6% on the card's 89. Easy 1/1 (20.65–100%), medium 4/5 (37.55–96.38%), hard 2/3 (20.77–93.85%). All nine trials graded, original 900 s agent limits, 4,632.12 s total. This is the same serial [Pi setup](#terminal-bench-21-subset-at-3d05333c791) on nine selected tasks, with no output cap or network changes. The sample is small and the interval is wide. Do not use the score change from the earlier 4/9 to choose kernels. 191/191 calls with prior assistant turns submitted some earlier reasoning, present on 2,075 of 2,888 such turns.

Calls show usage records / logged requests. Only calls with usage contribute token counts.
Fresh inputs exclude cached tokens. A dash indicates no measurement or no applicable audit.

| Task | Difficulty | Verifier | Audit | Seconds | Calls | Fresh inputs | Output | Reply flags |
|---|---|---|---|---:|---:|---:|---:|---|
| `cobol-modernization` | easy | pass | — | 927.8 | 45/45 | 14,422 | 52,326 | — |
| `count-dataset-tokens` | medium | pass | — | 304.6 | 30/30 | 27,617 | 12,376 | — |
| `kv-store-grpc` | medium | pass | — | 80.4 | 10/10 | 3,782 | 2,485 | — |
| `largest-eigenval` | medium | AgentTimeoutError | — | 931.3 | 17/18 | 22,654 | 50,096 | incomplete_transport ×1, missing_usage ×1 |
| `log-summary-date-ranges` | medium | pass | — | 109.9 | 10/10 | 3,219 | 5,163 | — |
| `merge-diff-arc-agi-task` | medium | pass | — | 189.6 | 23/23 | 7,159 | 9,215 | — |
| `cancel-async-tasks` | hard | pass (AgentTimeoutError) | — | 946.1 | 24/25 | 7,640 | 50,300 | incomplete_transport ×1, missing_usage ×1 |
| `torch-tensor-parallelism` | hard | pass | — | 858.0 | 37/37 | 29,027 | 36,866 | — |
| `write-compressor` | hard | fail | — | 277.9 | 2/2 | 1,000 | 16,484 | output_cap ×1 |

Harbor verified all six cancellation checks despite the agent timeout and returned reward 1 as valid. The other timeout, largest-eigenval, failed 5/27 checks. For write-compressor all three verifier checks failed because /app/data.comp did not exist. The trajectory alone did not show a cap. Proxy reply 200 reached 16,384 tokens with no final content or tool call after the first 100-token response. No stalled server, unscored trials, repetition or corrupt output identified.

**Serving.** Host sampling 0/237,904 worker steps, all full device, zero preemptions. Engine totals 237,903 generated tokens, 200 first tokens, 237,703 subsequent intervals, **62.52 tokens/s** per user and **51.36 generated tokens per wall second**, mean engine TTFT .69616 s. There is one additional worker submission relative to the engine total during a suite with two interrupted streams. These counts are independent. The proxy received usage for 198/200 requests with 235,311 output tokens (2,592 fewer than generated). Proxy TTFT .78107 s, 62.28 tokens/s on completed streams, 50.80 reported tokens per wall second. Engine versus proxy equality is false.

Of 4,666,541 engine input positions, 4,548,992 came from the local cache. 117,549 computed in 223 prefill calls. Of 116,520 new positions with request-level usage, 12,364 repeated (12,546 counting the last sampled IDs). Zero eligible complete pages repeated, compared with 120,320 previously, and 12,288 cached positions extended beyond observed within-session prefixes. Prefill 124.53 s vs 3,694.15 s estimated decode (3.26% share). The 237,704 resident intervals averaged 15.981 ms vs 15.528 modeled, leaving .453 ms. 93,018 steps beyond 32K, maximum position 65,995, pending longer calibration. Terminal runtime 1.28670 h vs 1.1 h budget. Including the other suite, checks, startup and throughput, the server ran 7,888.6 s. Last trial review .006 h, timing and score reconciliation .012 h.

SWE-100 got a fresh server at 11:12:58 UTC on the identical immutable commit, with a fresh counter log, 1M context, 1M logical pool, and 192 MiB of traces. Keep network and recipe as previously specified. The first ten trial wall time alone controls the next concurrency.

### SWE-100, same serving revision

The earlier 17e95aa29d1 result (50.30% B1 with a 32K real prompt) opened the timing gate. Retaining precision corrections on 70c002d4a37 costs bandwidth efficiency, currently **37.44%**. At this point the long-run estimate plus 1M device and HTTP sweeps and 512K validation may exceed the time left if postponed four more hours. Start the long job on the exact setup just measured. Keep device runs exclusive. In parallel review B1 attention and experts on CPU for further time savings while preserving the accepted bits, each estimated .3 agent h review and up to 1.5 h for a material standalone probe. At B1 the 32K 4.619 ms attention and 5.064 ms experts plus last down still dominate. A .25 ms reduction is ~1.6% of the step. No changes on the active server.

The fresh SWE worker passed all 22 TTI cases on the same 70c002d4a37, 439.55 s. Every individual status matches the matrix column for that commit. The test set sampled 6,021 of 8,645 steps on host (69.65%), full on 2,616 and filtered on 8. The parameter counts precede the SWE counters. Two initial workers as planned. Estimate .03 h offline task review tooling and .01–.02 h review per case.

**SWE-100 review started.** django-11163 and django-11551 passed. The former installed pytz and sqlparse, and the latter used local git history. An /opt flag on the latter was resolved by checking every matching action. All paths were interpreter discovery or bin/python. Neither used a fetched fix. The live index and independent action review scripts took .026 h to set up and .02 h for the two decisions. The 10-task checkpoint will use measured wall time including concurrent trials.

### Next bounds for B1 at 32K

- **Sliding attention.** SAT at 88.94 µs vs expanded at 59.92 across 20 compact sliding visits leaves .580 ms. The 128-token global result rules out waiting for publication to start fetching one page. Instead, 36 spare workers can expand both operands for the maximum 18 stripes during the front end. Omit the current row from all reads until publication. Then patch only the new row from the prologue and deliver both terms after credits. At most 45 MiB extra local NoC per chip per step, no new physical pages. If exposed overhead is 8–14 µs per visit, expect .30–.42 ms lower B1. Offline 19 kernels linked, 824 unaffected descriptors and 40 affected cases, 16,908,288 operand words matched the emulated transfer. Owner estimate leaves 7,936 bytes in the profiled image, hardware fit remains unverified. Actual .22 agent h in private scratch.
- **Experts.** At 1,350 MHz the eight ordered projection passes take ≥81.92 µs on their worker, vs 62.208 µs of useful weight DRAM per visit. Each wait for the router takes about 19.04 µs. Honoring that dependency and the measured projection schedule raises the conditional bound from 3.041 to 4.099 ms vs 5.064 ms observed. Average end-to-end costs were 121.51, 103.48 and 93.53 µs across 12 ordered, 24 folded and 12 ordinary visits. Receivers issue 288 reads for just 9,216 bytes. Test sending contiguous faces and expanding the folded low term at source. Expect .33–.45 ms total step savings, .14 ms under heavy contention. 95 offline builds, 15 unchanged processor images and a host check of 169,869,312 operands and 2,097,152 reductions. Actual .27 agent h.
- Both proposals are isolated offline pending a free device slot. Enable neither in the worker running the long evaluation. Verify the predicted gain and exactness after release measurements. Estimate .07 h code review and .15 h first device probes.

**Eight complete.** Six raw and six audited passes so far. Verifiers accepted two after agent timeouts. One of these (django-15563) includes HTTP 200 with an incomplete stream, TimeoutError after 968.88 s, no final usage. Keep proxy totals incomplete. django-13346 repaired both target tests but broke an existing ordering and grouping test after reading upstream code. django-14034 failed its required-attributes test. For the passing cases, a second pass through all site-packages and /opt hits found environment listings and use of the testbed interpreter. Local git show retrieved earlier changes. No solution retrieved.

#### First ten SWE tasks

The first ten finished in 8,450.60 s with two workers. No missing or unscored trials. Raw 8/10 (Wilson 95% 49.02–94.33%). Audited **6/10** (31.27–83.18%). Both Sphinx successes used upstream fixes. Sphinx-9229 read patch 4ceedc10 and the 4.2.0 autodoc method it edited. Sphinx-9281 extracted the matching enum implementation from 4.2.0 util/inspect.py before editing the same branch. Both count against the audited score. Three timed out, including two with valid verifier passes. In addition to django-15563, matplotlib-22865 had an incomplete stream. Across 850 calls, known output 448,230, known input 50,573,157 including 50,035,200 cached. Observed output per wall second 53.04, inclusive of Harbor and verification.

The checkpoint lay in a 49.37 s gap between worker forwards (23.095 s after the previous forward, 26.279 s before the next). Cumulative steps/prefill tokens 8,660/3,485 to 265,559/541,912. This covers 256,899 decode steps, 450,048 active rows, 725.24 s in 896 prefill forwards, 8,405.15 s worker span. B1/B2/B4 counts 64,594/191,461/844. Even at two workers, a generation can overlap its successor after a timeout. The predeclared 6,600 s threshold for switching to four workers was crossed. The other 90 started with four on the same model and recipe.

At 17 completed and 14 raw passes, 12 solves survived review. astropy-13977 failed eight required and four existing ufunc fallback tests. No additional reply flags. With the first hours of four-worker service available for offline analysis, recheck whether the remaining folded expert passes can save 1.2 s at 32K or 12 ms at 128 (.2 agent hours estimate, up to 1.5 h prototype). Also review the remaining four-position accuracy gap for missed sources of error (.25 h and up to 1 h). Preserve the validation data and release settings.

#### Review at 24 trials and 512K reference

At 24/100, raw 18 and audited 15. Both django-10097 (failed) and django-11433 (passed) retrieved upstream patches. The others since trial 17 had no such findings. Two incomplete streams remain the only flags across 1,892 calls. Overall 57.51 known tokens/s over 4.288 h. Estimate ~9–16 h for the remaining 76, then ~5 h of device validations.

The CPU reference at 524,749 tokens completed all 48 visits in 74,344.04 s (20.651 h in parallel, eight threads, chunk 8,192, peak 68.75 GiB). Verified finite FP32 tensors at 462 positions, 524,287–524,748, 436 scored. Logits width 200,058, hidden width 2,304, reference mean NLL 1.855184. Allow .55 h on the chips to check cold and resumed results.

- An offline review of the 32K top-1 deficit found that inactive QK clipping scales by .99999994. Restoring unity and the active epsilon in a simulation reduced the affected signal's median error .113 to .061 ppm. A larger candidate is W2, where direct ordered visits accumulate across experts inside the matrix engine. Per-expert independent FP32 accumulation reduced isolated error from 2.823 to .611 ppm in earlier Blackhole tests. A new W2-only probe keeps W13 and dot ordering unchanged. Linked 82 offline images. The simulation still has a ~2 ppm split operand floor and no guarantee of four more top-1 matches. Actual .27 agent h. Estimate .1 h for first on-device measurement.
- The 24 folded prefill visits need at least 3.125 ms saved each per 2,048 rows to gain 1.2 s at 32K. Pack 15 rows per partition when possible, combine W2 triples into nine bursts, stagger independent router reads, expand the next W13 triple early. Modeled 32K savings .63/1.03/1.28 s under constrained/central/favorable assumptions, no 128 change. 100 offline builds, disabled path byte-identical and no CB size change. Actual .36 agent h including .14 h for bounds. Estimate .15 h for first isolated device measurement. Neither proposal changed serving.

**Review through trial 33.** 24 raw solves, 19 clean after excluding 5 fetched fixes. 5 agent timeouts, counted by verifier outcome. django-13551 and django-13121 used upstream changes. The latter adapted an upstream patch by hand after git apply failed. django-12143 passed all 53 checks despite timeout. This accounted for the third incomplete stream. Overall known output 58.66 tokens/s at 5.49 h.

**Review through trial 45.** 34 raw solves, 26 clean after excluding 8 fetched fixes. 6 agent timeouts, counted by verifier outcome. All three new exclusions had upstream code and related test cases in hand before editing. Two more HTTP streams lack final usage, both on timed-out tasks. Observed throughput 59.35 tokens/s over 6.919 h, 98.55% of known input cached.

**Review through trial 58.** 44 raw solves, 34 clean after excluding 10 fetched fixes. 10 agent timeouts, counted by verifier outcome. Eight incomplete streams at the checkpoint. One capped response on matplotlib-24570, which also timed out and failed both required alignment tests. Two solves excluded for reading upstream CommandParser and migration operation fixes. Known output 60.18 tokens/s over 8.708 h.

**Review through trial 73.** 56 raw solves, 41 clean after excluding 15 fetched fixes. 11 agent timeouts, counted by verifier outcome. The new exclusions include installed Requests and xarray, a Seaborn PR and two Pylint fixes. requests-1921 passed the target checks but two existing tests failed with TLS and network errors. It remains a failure. At 72 completed 10 streams lacked usage and one hit the cap. The API suite is 22/22 without waivers on the serving revision.

### Other text evaluations with model-card scores

The serving build passed all 22 API cases. No waiver. Prioritize scored evaluations ahead of optional tuning and checks without a reference, while retaining the requested 1M prompt and 512K accuracy validations. [Thinking Machines, section 5](https://thinkingmachines.ai/model-card/inkling-2-mini/) reports 84.5% and 49.3% on ARC-AGI-1/2, 69.7% GraphWalks BFS 256K and 46.4% MRCR v2 eight-needle 256–512K. Plan deterministic samples of 24/24/12/8 from public tasks. Preserve task messages and original graders where released. Scores are estimates for these subsets. Use Wilson 95% score intervals for binary outcomes and a seeded task bootstrap for fractional scores. Never send expected answers to the model. No tools or external judge.

Offline estimates .3 h for the shared driver, .3–1 h ARC, .3–1 h MRCR and .25–.9 h GraphWalks. For ARC, 48 × 16K outputs at ~175 total tokens/s on short B12 histories projects 1.25 h plus prompt time and drains. Use cap 32,768. For long tasks 12 × 256K and 8 × 384K, the prior 32K prefill alone implies ≥1.05 h at constant throughput. Quadratic attention and decode may take several times that. Run serially at long context and monitor time spent.

**Scored sample preparation.** ARC .07, GraphWalks .07, MRCR .15 agent h. Verified 48 ARC tasks against the pinned public splits, all 12 GraphWalks answer sets by independent BFS and all eight MRCR requests against both original shards. [Protocols and reproducibility](evals/README.md#supplemental-model-card-tasks). MRCR spans 315,883–572,682 framed tokens with the checkpoint tokenizer. Two exceed 512K under that tokenizer while all are in the publisher bin. GraphWalks prompts span 252,276–252,746 before formatting and answers 4–13,277. Allow 32,768 output tokens. ARC prompt text 364–3,225. The local streaming driver passed tests for incomplete, missing and duplicate replies, answer isolation and preflight exclusion. Shared harness .25 h elapsed including dataset reviews, no changes to serving. The device build will include only evaluation and documentation differences from 70c002d4a37.

**Review through trial 75.** 58 raw solves, 42 clean after excluding 16 fetched fixes. 11 agent timeouts, counted by verifier outcome. All 156 CPU tests passed after formatting on 6fa2f94e6cf. Validated 68 task loads and zero credit for blank replies, maximum encoded request size 2,612,487 bytes before proxy fields. Compared with 70c002d4a37, only evaluations and documentation differ.

**Review through trial 88.** 69 raw solves, 49 clean after excluding 20 fetched fixes. 14 agent timeouts, counted by verifier outcome. scikit-learn-14710 exceeded both its agent and verifier time limits, 6,018 s total. No report or valid grade. Count it as unsolved and retain the harness failure status. Eleven incomplete streams and one capped response after 6,428 requests.

**Full physical history.** All 100 SWE trials returned results. Start the 1,048,576-token prefill and decode sweep on frozen 70c002d4a37 as soon as its server exits. Estimated 1.7 h including the second instrumented pass and all-bucket checks. Measure absolute times and useful operations per chip at each actual position. Reconcile the remaining SWE trials while it runs.

### SWE-100 audited at 70c002d4a37

**55/100 after audit, Wilson 95% 45.24–64.39%.** The [card's 79.2%](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/5703cc202c340ac1bfcaa761345d5fd4cfc1d21c/README.md) is 24.2 points higher. The raw result, 81/100 (72.22–87.49%), included 26 solves that used an external solution. [Each trial, all 81 audit decisions and the other 19 failure diagnoses](SWE100.md) are included. Leave all 100 in the denominator. No reattempts.

| Estimated fix time | Raw | Wilson 95% | Audited | Wilson 95% |
|---|---:|---:|---:|---:|
| Under 15 min | 32/39 | 67.33–91.02% | 22/39 | 40.98–70.70% |
| 15 min to 1 h | 44/52 | 72.48–91.99% | 31/52 | 46.07–71.84% |
| 1 to 4 h | 5/8 | 30.57–86.32% | 2/8 | 7.15–59.07% |
| Over 4 h | 0/1 | 0–79.35% | 0/1 | 0–79.35% |

**Setup and limits.** Fixed difficulty-matched 100 from 500, [recipe](evals/recipe.json) and [task IDs](evals/tasks.json). Harbor 0.29.0 Verified revision 2, mini-SWE-agent 2.4.6 with bash only, default public network, temperature and top-p 1, top-k and min-p disabled, high reasoning, 8,192 output tokens per call, 250 steps, dataset timeouts. Two workers for ten then four for 90. One attempt each. The card does not give this exact orchestration, sampling, formatting, network, verifier and image revisions, limits, concurrency, reasoning retention or treatment of external solutions. All 7,153 follow-up requests included reasoning for some previous turns, 220,461 of 295,585 assistant turns in total. The public network permits fetching an answer and also creates dependencies on external test endpoints. Removing fetched fixes changes the result by 26 points. These trials cannot establish how many of those tasks the model could independently solve on an isolated network. The score difference cannot be attributed to TT numerical accuracy from this comparison.

**Timeouts and failures.** The engine exited cleanly, code 0. The evaluation runner correctly returned 1 and retained incomplete status because scikit-learn-14710 had no valid reward after both timeouts. No missing trials. Fifteen agent timeouts, nine with valid passing solutions on disk, five with failing verifiers and one without a grade. All 12 incomplete HTTP calls were final calls on timed-out tasks (200, TimeoutError at 958.54–1,112.41 s, no usage). matplotlib-24570 also hit 8,192 output tokens on call 47 of 63. No other cap, repetition, replacement/control token or script flags.

**Service.** 14.01443 h evaluation wall time (51.069 summed trial hours), 14.211 h for the entire device job including startup and the 22 API tests. Server-only mean TTFT **1.01943 s**. **18.96 tokens/s per active user** over 3,025,655 inter-token intervals, **60.11 generated tokens/s** over the eval wall. Dedicated engine counters cover 3,032,908 tokens, exactly 7,253 first tokens plus those intervals. The client received usage for 7,241 calls totaling 3,023,910 output, 59.94 per wall second. The unresolved 8,998 generated tokens are excluded from client totals. No per-reply streaming timing was available. Device full-vocabulary sampling on 993,598 steps, **0 host**, zero preemptions. First ten sampled 0/256,899 on host, the remaining 90 sampled 0/736,699.

**Reuse.** Engine prompt input 336,907,392 with 331,867,776 cache hits and 5,039,616 computed across 7,716 forwards (5,922.94 s). For the 7,241 calls with final usage, 330,452,992 of 335,483,488 inputs cached (98.50%). The request ID comparison found 451,925 repeated prompt tokens in partial or final pages, **zero repeated full pages**. Worker counts by B1, B2, B4 and B8 were 78,598, 244,752, 667,832 and 2,416. Maximum observed position 179,334. Use the 1M sweep to calibrate timings for these positions.

#### Worker calibration across the three evaluation runs

Use normal-plan medians for all five bucket widths at 128, 4,096, 32,768, 65,536, 131,072 and 262,144 on 70c002d4a37. Each row check passed. [worker_report.py](tools/worker_report.py) linearly interpolates by largest active position in that batch. No extrapolation needed. These replace earlier short-range estimates. Time in a forward with fresh inputs is observed at the worker. Decode occupancy is estimated for all submissions. The per-step comparison uses adjacent submissions on a resident batch without intervening prefill or changes in layout. Its gap includes sampling, host, interpolation error and batch mix.

| Evaluation | Worker span s | Prefill s | Est. decode s | Prefill share of model | Steady intervals | Observed ms | Model ms | Gap ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SWE-short | 1,579.57 | 139.43 | 1,058.72 | 11.64% | 63,305 | 17.140 | 16.681 | .459 |
| Terminal 9 | 4,591.27 | 124.53 | 3,686.64 | 3.27% | 237,704 | 15.981 | 15.497 | .484 |
| SWE-100 | 50,413.47 | 5,922.94 | 42,690.82 | 12.18% | 979,808 | 43.781 | 42.959 | .822 |

Previously 939,049 of the long eval's 993,598 steps required extrapolation. That gave 39.073 ms model and an apparent 4.708 ms gap. With the longer device points the gap is .822 ms. Eliminating the entire .822 ms on steady batches could save ~806 s, or 1.60% of wall time. The larger measured costs are model decode and prefill.

At 32K B1 the repeat on the serving revision took 15.7504 ms (37.50%). At 256K B1 and B16 took 27.6022 and 270.4655 ms (41.34 and 42.11%). The first 262,144 prompt tokens took ~268 s. A linear fit to the 2,048-row chunk times projects 2,536 s for a million tokens before the extra instrumented pass. Budget for both, including capture and per-bucket checks, remains 1.7 h.

**512K accuracy start.** The complete million-token prefill and last-row checks passed. Check 524,749 positions of context with 436 scored reasoning targets against the now complete CPU reference and require cold/resumed equality. Estimate .55 h on frozen 70c002d4a37.

### Full history at 70c002d4a37

[Decode by step and stage, prefill by stage and by six-visit group](PROFILE.md). All five widths passed every exact shared and restored comparison. Seven fresh-page contexts, four restored last-row contexts, 513 prefill chunks including the separate 128 run. Time 5,362.79 s (1.490 h vs 1.7 h estimated), including capture, clocked replays and checks. No extrapolation past the context limit.

| Cached | B1 step ms | B1 DRAM ms | Util. | B16 step ms | B16 DRAM ms | Util. |
|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 14.2343 | 5.2176 | 36.66% | 64.7767 | 18.5967 | 28.71% |
| 32,768 | 15.7504 | 5.9058 | 37.50% | 86.0277 | 28.0749 | 32.63% |
| 1,048,448 | 68.0476 | 30.2821 | 44.50% | 909.4897 | 414.0992 | 45.53% |
| 1,048,575 | 67.9002 | 30.2851 | 44.60% | 912.4612 | 417.1028 | 45.71% |

1,048,576 cached plus one decode would exceed maximum context. At the final legal row attention and its output projection took 57.088 ms at B1 against a 25.631 ms DRAM bound, 868.546 vs 404.959 ms at B16. At B1 32K the largest gap was also attention plus projection, 5.258 vs 1.252 ms. Block mixing, gates and QKV followed at 3.786 vs 1.157 ms. Router and experts took 5.069 vs 3.041 ms. Reaching 50% would require recovering 3.939 ms of the 9.845 ms total gap.

| Prefill | Actual s | FPU floor s | Util. | Largest excess vs stage floor |
|---:|---:|---:|---:|---|
| 128 | .161408 | .001967 | 1.22% | Experts 56.04 ms |
| 4,096 | 2.319142 | .066972 | 2.89% | Experts 1.024 s |
| 32,768 | 20.164585 | .614650 | 3.05% | Experts 8.207 s |
| 1,048,576 | 2,555.607715 | 105.754759 | 4.14% | Attention 1,845.160 s |

The 1M measurement was within .8% of the 256K extrapolation. Attention consumed 1,934.942 s in the clocked pass, against 89.782 s useful matmul time. The entire profile took 2,556.326 s versus 2,452.620 s within the timed stages. The last prompt chunk alone took 8.843 s. Unlike the short prompts, global attention dominates the longest case. All eight global visits retain full cache history.

**Full HTTP sweep.** 512K resume and teacher controls passed on 70c002d4a37. Repeat all 22 API cases on that revision, measure cold prompts through 1,048,448 and 16 × 65,408 with 128 output tokens per user, verify overlap and continuation again. Estimated 1.6 h including 22 API tests and controls. The 1M capacity is shared across requests.

### Served adapter at 512K

Frozen 70c002d4a37. The cold prompt of 524,288 positions took 782.669 s. Followed by 461 teacher steps over 462 outputs including the prediction from the prompt, scoring the same 436 targets as the other lengths. Both scored and matched masks gave the figures below. Every comparison covers the unpadded 200,058-token vocabulary.

| Absolute position bucket | Count | Mean KL | p95 KL | Top-1 |
|---|---:|---:|---:|---:|
| All scored | 436 | .00211179 | .01014522 | 430/436 (98.62%) |
| 524,160–524,287 | 1 | .00523186 | .00523186 | 1/1 |
| 524,288–524,415 | 128 | .00421027 | .02039903 | 123/128 |
| 524,416–524,543 | 128 | .00066863 | .00346718 | 128/128 |
| 524,544–524,671 | 127 | .00164649 | .00726928 | 126/127 |
| 524,672–524,799 | 52 | .00157510 | .00561608 | 52/52 |

A separate 524,749-token cold replay with different pages matched the final teacher logits exactly. A shared prefix followed by two appends also matched, including the check after the first 17 appended tokens with the cached input IDs masked out. Peak absolute difference zero. Device time 1,742.66 s (.484 h, estimate .55 h). The reference alone took 20.65 h in parallel. At double length the quadratic work of the eight global visits alone would take over 60 CPU hours at the measured last-visit rate. No 1M accuracy claim.

The 1.38-point top-1 loss from the short continuation is within two points. All six wrong predictions at 512K had FP32 top-two margins below .218 logits (6/22 misses below .25, 0/414 above). The first 128 decode positions account for five. Three of the six also failed at 32K and three at 131K. The 32K issue remains material. It includes one reversal at .948 logits and maximum KL .2597, versus maximum .0485 at 512K. p95 KL at all long lengths remains higher than at short context. The smaller number of misses at 512K gives no basis for ignoring the 32K defect.

### Full HTTP sweep at 70c002d4a37

The fresh worker repeated all 22 API cases in 361.09 s, all passed. All case statuses again agree with the 70c002d4a37 column. API-only sampling 6,047 host, 2,608 full and 8 filtered out of 8,663. After these tests the warm server used fresh salts, 128 output tokens regardless of EOS and simultaneous cold requests at each width. The 128/128 B1 client mean covers three requests (189.655, 190.645 and 189.461 ms to first token). Other cells cover one batch. Results include request transport. Decode t/s is concurrency times the reciprocal of mean inter-token time per client. End-to-end divides all outputs by wall time. Engine ITL is the server's mean inter-token latency and can differ from the client's streaming cadence. Floors are per the single-user service convention. The multi-user rows share accelerator capacity, with [per-step floors by batch](PROFILE.md).

| Users | Input | TTFT s | Floor ms | Floor / TTFT | User t/s | Decode t/s | End-to-end t/s | Engine TTFT s | Engine ITL ms | Host steps | Preemptions |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 0.18992 | 54.796 | 28.85% | 76.55 | 76.55 | 68.22 | 0.15637 | 13.527 | 0/381 | 0.0 |
| 16 | 128 | 1.23585 | — | — | 17.17 | 274.71 | 236.51 | 1.20978 | 58.567 | 0/127 | 0.0 |
| 1 | 4096 | 2.33359 | 72.190 | 3.09% | 69.99 | 69.99 | 30.85 | 2.32972 | 14.308 | 0/127 | 0.0 |
| 1 | 2048 | 1.16861 | 54.949 | 4.70% | 71.54 | 71.54 | 43.48 | 1.15591 | 14.068 | 0/127 | 0.0 |
| 1 | 8192 | 4.72856 | 142.393 | 3.01% | 68.93 | 68.93 | 19.48 | 4.72222 | 14.543 | 0/127 | 0.0 |
| 1 | 32768 | 20.28839 | 620.556 | 3.06% | 63.58 | 63.58 | 5.74 | 20.27089 | 15.830 | 0/127 | 0.0 |
| 16 | 4096 | 21.70581 | — | — | 5.41 | 86.61 | 44.96 | 20.14961 | 197.528 | 0/142 | 0.0 |
| 16 | 32768 | 176.22461 | — | — | 0.78 | 12.53 | 6.00 | 176.00626 | 1278.219 | 0/247 | 0.0 |
| 2 | 4096 | 3.53699 | — | — | 30.27 | 60.55 | 33.02 | 3.50735 | 33.351 | 0/128 | 0.0 |
| 4 | 4096 | 5.87966 | — | — | 16.52 | 66.07 | 37.64 | 5.86640 | 60.650 | 0/130 | 0.0 |
| 8 | 4096 | 11.52954 | — | — | 9.74 | 77.92 | 41.44 | 10.60872 | 110.155 | 0/134 | 0.0 |
| 1 | 1048448 | 2567.38673 | 105761.287 | 4.12% | 15.29 | 15.29 | 0.05 | 2566.92845 | 68.221 | 0/127 | 0.0 |
| 16 | 65408 | 390.24743 | — | — | 0.48 | 7.72 | 2.76 | 389.70371 | 2076.546 | 0/367 | 0.0 |

Host sampling covered 0/2291 steps (0.000%).

**FUNCTIONAL** at 128/128. Decode 36.91% of 207.41 t/s, TTFT 8.06× 23.571 ms. FUNCTIONAL needs ≥20.74 t/s and ≤235.71 ms. COMPLETE needs ≥103.70 t/s and ≤47.14 ms. At 512 GB/s the 13.063 ms step reaches 38.39% of the bandwidth bound (5.015 ms). The first-token floor of 54.796 ms is 28.85% of observed TTFT.

The evaluation convention uses 5.4B active and 26.4B physical parameters at 560 GB/s per chip. The useful-byte and matmul estimates use 512 GB/s per chip and 1,350 MHz. For TTFT take the larger of one weight read and the FPU time, then add the step DRAM time. For one user the 128, 4,096 and 32,768 results are 1.90×, 4.67× and 5.07× the requested .10, .50 and 4 s targets. B1 at the largest input used 1,048,448 cached prompt positions and generated 128 tokens. At 16 users the full pool supports 65,408 input plus 128 output each. This fits with no preemption and is very slow under simultaneous cold load. The 32K alternative still spends most of the user interval waiting for other prompts.

**Time from first to final token.** The worker timeline is joined to the engine by exact sampling and prefill counts. Allocate each blocking prefill to clients already in decode and estimate resident decode using the 1M profile. Negative residuals reflect timing overlap and interpolation from a different routing mix. The gaps include sampling.

| Users | Input | Client s | Engine s | Other prefills s | Decode estimate s | Remainder s | Resident ms | Gap ms |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 1.6590 | 1.7180 | 0.0000 | 1.7102 | 0.0077 | 13.409 | -0.057 |
| 16 | 128 | 7.3969 | 7.4380 | 0.0000 | 6.8903 | 0.5477 | 56.979 | 2.726 |
| 1 | 4096 | 1.8146 | 1.8171 | 0.0000 | 1.8082 | 0.0089 | 14.182 | -0.055 |
| 1 | 2048 | 1.7752 | 1.7867 | 0.0000 | 1.7582 | 0.0285 | 13.945 | 0.101 |
| 1 | 8192 | 1.8424 | 1.8470 | 0.0000 | 1.8357 | 0.0113 | 14.417 | -0.037 |
| 1 | 32768 | 1.9973 | 2.0105 | 0.0000 | 2.0007 | 0.0098 | 15.688 | -0.066 |
| 16 | 4096 | 23.4608 | 25.0861 | 17.4084 | 8.1275 | -0.4498 | 59.405 | -5.423 |
| 16 | 32768 | 162.1484 | 162.3338 | 151.7404 | 9.6452 | 0.9482 | 52.914 | -11.541 |
| 2 | 4096 | 4.1949 | 4.2356 | 1.1623 | 3.0603 | 0.0129 | 24.008 | -0.167 |
| 4 | 4096 | 7.6889 | 7.7026 | 3.4851 | 4.3343 | -0.1168 | 32.881 | -1.406 |
| 8 | 4096 | 13.0391 | 13.9896 | 8.1292 | 5.7518 | 0.1086 | 45.621 | 0.029 |
| 1 | 1048448 | 8.3082 | 8.6641 | 0.0000 | 8.6425 | 0.0216 | 67.460 | -0.591 |
| 16 | 65408 | 263.2510 | 263.7213 | 253.3975 | 8.4468 | 1.8770 | 47.696 | -5.656 |

At 16 users with 65,408 input tokens each, 253.40 of 263.72 s (96.1%) between first and last tokens went to the other prefill forwards. At 32K the corresponding fraction is 151.74/162.33 (93.5%). For this workload faster standalone decode would have little effect on the cold burst. A 1-user long request has no such overlap. Its full-pool TTFT was within .5% of standalone 1M prefill, despite sending and validating 1M input IDs through HTTP.

**Additional evaluations, first two groups.** The full HTTP job and all interleaved controls passed again (0/11,318 controls sampled on host, 62,807 new prompt positions). Job duration 1.292 h. Run four samples on the identical engine in 6fa2f94e6cf after the full TTI suite. Estimated 1.3–3 h ARC, 1.5–2.4 h MRCR and 1.4–4 h GraphWalks. No changes to the engine, stack or defaults. Predeclare scores, tasks and methods from the committed driver.

The last 70c002d4a37 full interleaving test reached ten simultaneous generations and had no failed controls. TTI completed 22/22 again at 6fa2f94e6cf in 359.97 s immediately before ARC. The two revisions have no differences in model kernels, adapter, serving code or test controls. All future evaluations in this group use the same engine instance. Sampling counts start after each suite's preflight.

#### ARC-AGI-1 at 6fa2f94e6cf

**8/24, 33.33%** (Wilson 95% 17.97–53.29%) vs [84.5% on the card](https://thinkingmachines.ai/model-card/inkling-2-mini/). Fifteen capped responses reached 32,768 tokens during reasoning, with no visible answer. All count as failures. Nine returned a visible result, including eight exact solutions. The cap alone limits the observed score to at most 37.5%. The card omits its cap, prompt and attempt policy. The [fixed public sample](evals/README.md#arc-agi) uses one high-effort response with two guesses per input. No other reply flags and no preemptions. Additional CPU control, estimated 1.25 h overlapping other runs and .12 h on the chips, uses the last 512 generated positions of two capped requests (first two by ID), the one wrong completed response and the longest correct control. Keep all targets and count all 24 tasks exactly as run.

The 24 requests ran in 1.31138 h (4,721 s). 607,499 generated, 22,537 input, 379–3,240 input tokens, 3,450–32,768 output tokens. No cache hits. Engine TTFT 3.502 s, 13.19 tokens/s per user (client 5.693 s, 13.20 tokens/s). Overall 128.68 tokens/s. Host sampling 0/65,537. Preflight excluded. Across 65,513 resident intervals step time averaged 71.755 ms, calibrated 66.251 ms. Gap 5.503 ms, including sampling and differences in routing. Prefill 17.08 s, .39% of estimated model time. No repeated prompts.

#### ARC-AGI-2 at 6fa2f94e6cf

**0/24** (Wilson 95% 0–13.80%) vs [49.3%](https://thinkingmachines.ai/model-card/inkling-2-mini/). All 24 requests hit 32,768 generated tokens while still reasoning. No final answers. The score measures a failure to complete under this recipe. The single repeat alert on task 80a900e0 was a six-number pattern repeated four times, followed by 13,120 further word units including 173 distinct units in the last 1,000. No sustained repetition, missing usage, transmission failures or preemptions.

Elapsed 1.50717 h. Both ARC samples together 2.81855 h vs 1.3–3 h estimated. ARC-2 consumed 34,102 prompt tokens, range 579–3,240, zero cached, and 786,432 generated. Mean engine TTFT 6.802 s, 12.11 tokens/s per user (client 9.739 s and 12.12). Overall 144.94 output tokens/s. Host 0/65,540 decode steps. 65,524 resident intervals averaged 82.395 ms vs calibrated 75.977 ms, 6.418 ms gap. Device prefill ~25.20 s (.50% of estimated model time), zero repeated prompts.

All four ARC-1 FP32 controls finished (4,927.69 s combined, 1.369 h in parallel against 1.25 h estimated) with all 512 scored positions each and no nonfinite values. 158 CPU tests passed after adding control selection and alignment. Device comparison follows the active server run.

**Additional control.** The two public ARC samples left 39 of 48 tasks without a final answer. Test the checkpoint's low reasoning setting on the entire same 48, preserving original high-effort results and grader. Use 8,192 tokens, sufficient for the longest compact double-answer JSON of 1,597 plus over 6,500 reasoning tokens. The smaller cap limits diagnostic time and cannot rescue an incomplete response by itself. This two-setting comparison assesses completion under a bounded budget, without isolating the effects of sampling and effort. Worst case 393,216 outputs at about 140 aggregate tokens/s, plus startup, TTI and drain, around 1 h. Estimate .10 h preparation. No change to serving defaults.

### Separate W2 expert sums

The ARC control is prepared at 4b040c0134f (.057 h including driver tests, 159 guarded host tests passed). The default server remains pinned to 70c002d4a37.

During the MRCR run, stage a standalone arithmetic test for the 32K disagreement. Split only the first twelve visits' down projection into eight 288-product expert sums before FP32 addition. Leave W13, route selection, scaling, low products, later visits, TP order, storage and the deployed variant unchanged. The CPU comparison in [the MoE investigation](tt/moe/NOTES.md) and the isolated chip comparison give a reason to try this. On the same split operands the measured W2 rounding error fell from 2.823 to .611 ppm. The isolated fixed-input replay predicts only .610 to .598 ppm after convolution in the first six visits, so the effect on top-1 could go either way. Cost bound for B1 is seven extra 4 KiB reads and writes per visit, 56 KiB per core, about 16 µs across twelve visits at 32 B/cycle and 1350 MHz before synchronization and adds. Keep the reference, masks, session checks and comparison populations fixed. Compare each schedule to its own cold adapter for bit equality, and to FP32 for quality. No expectation of bit equality across arithmetic changes.

Initial investigation and offline cross compilation .27 agent h against .25 h review and up to 1 h prototyping. Estimate .10 h integration and .15–.30 h for the standalone check with warm-up. Test only after the evaluation worker releases the mesh.

W2 integration .022 h through 07:45:21 UTC. 160 guarded host checks passed, including each visit's variant across all five decode widths. Experimental adapter isolated in the test driver. No change to the serving choice.

#### MRCR v2 at 6fa2f94e6cf

Interim triage at four of eight. The first, third and fourth runs stopped with empty final answers at the cap. The second had a correct marker, with a 2,192-character continuation that exactly reproduces the eighth occurrence's response, although the request asked for the sixth. Compared against the eight messages following identical user queries, the match was at zero-based message index 1470, expected 1254. This is an occurrence-selection error.

**Final MRCR result.** Mean **13.19%**, task bootstrap 95% 0–38.19%, versus [46.4%](https://thinkingmachines.ai/model-card/inkling-2-mini/) for eight needles at 256K–512K. Six capped during reasoning with no visible answer, zero each. Both completed answers had the right marker at the initial character. The second request scored .0555, as investigated above. The eighth request reproduced the exact 2,792-character answer including marker at the longest Inkling prompt, 572,682 tokens. Verified it matches the requested fourth occurrence among eight, response message 1046. No other scan flags or preemptions. Small stratified sample and six censored outcomes limit inference. The public grader uses all eight. The interval resamples tasks with replacement, without estimating uncertainty from sampling another generation on the same task.

Elapsed 1.92756 h vs 1.5–2.4 h estimated. Serial requests, 3,488,884 input tokens (315,883–572,682, no reuse), 58,262 generated. TTFT 601.429 s engine, 601.613 s client. Inter-token rate 27.38 tokens/s for the active user, client 27.40. Total 8.40 tokens/s over wall time. Host sampling 0/58,256 steps. 1,708 prefill calls took 4,799.65 s, 69.28% of calibrated model time. 58,248 resident intervals averaged 36.510 ms vs 36.531 ms calibrated. The −.020 ms difference is within calibration uncertainty. Counts agree with server metrics.

[Protocol](evals/README.md#mrcr-v2) uses the corrected public MRCR set, one item per source-length octile with each target ordinal represented once. The benchmark bin uses o200k_base prompt plus answer. The model uses the checkpoint tokenizer and template, an 8,192-token generation limit including high effort reasoning and one sample with temperature and top-p 1. Card row selection, effort, budget, sample averaging, exact template and sampling equivalence are unconfirmed. The omissions affect this score substantially. No credit assigned for partial reasoning.

### CPU validation entry point

Expose the same guarded host validation used throughout development, including free functions and the mock streaming evaluator. Estimate .05 h. Restrict documentation to actual entry points, remove superseded pre-run statements in the evaluation guide and check relative Markdown references.

The guarded CPU entry point passed all 160 tests in 3.311 s, .02 h including preparation and commit. Local Markdown path and section checks passed. Four of twelve GraphWalks requests complete. The two shallowest answers were exact. The depth-three reply stopped with the final marker and a partial list, the first depth-four reply stopped before any answer. Zero credit in both cases. Estimate .08 h release review, including scope, serving recommendations and unresolved criteria.

Release review and link checks .04 agent h. The launch guide now uses the single guarded CPU suite command. The pre-run comparison of checkout and plugin revisions found no port changes elsewhere.

#### GraphWalks BFS at 6fa2f94e6cf

Eight of twelve requests complete. At row 101 the visible final line ended after 99 commas, with an opening bracket and no closing bracket. No salvage or normalization. At row 150 the answer had the expected marker and list syntax but only one predicted node and zero matching nodes out of 783. Of the other six, rows 124 and 152 returned both expected sets exactly and four returned no visible answer.

All four card samples completed, end-to-end worker 7.93 h with clean exit at 12:37:54 UTC. GraphWalks mean set F1 .25. Run the preselected four FP32 tail checks on 2cacbe1033c with serving defaults. Expected .12 h including warmup, 2,048 scored rows plus exact independent and shared-cache checks.

**Final GraphWalks result.** Mean set F1 **25.00%** (task bootstrap 95% 0–50.00%) vs [69.7%](https://thinkingmachines.ai/model-card/inkling-2-mini/). Three exact sets including row 140 at depth nine. Two wrong sets, rows 150 and 103, both singletons with no overlap against targets of size 783 and 1,750. Six capped before any visible answer and one in the middle of its final list, all zero. No other scanner flags or preemptions. There was no final-line whitespace issue. This is 12 stratified BFS requests only. The [sampling method](evals/README.md#graphwalks) balances depth and answer size and admits the empty target. Each prompt is original and unabridged. The exact card rows, depth mix, template, grading statistic, sampling, effort and limits are unspecified. One high-effort sample per prompt, 32,768 generated-token cap, no retries. The bootstrap resamples these twelve equally, with no adjustment for stratification or generation variance.

3.03667 h elapsed vs 1.4–4 h estimated. Serial, 3,030,043 prompt tokens (252,291–252,761, zero cached), 282,030 generated. Engine TTFT 255.640 s, 35.86 tokens/s active user. Client 255.744 s, 35.87 tokens/s. Total 25.80 tokens/s wall. Host 0/282,023 steps, all full-device. 1,488 prefill calls occupied 3,059.37 s, 28.00% of calibrated model time. Resident 282,011 intervals, 27.883 ms observed vs 27.889 ms calibrated. The −.006 ms difference is below measurement precision. Usage matched engine timing counters for all four suites.

### ARC-1 generated tails at 2cacbe1033c

Add the original four recorded windows to the offline report validator. Estimate .03 h. Use original input plus completion length minus 513 as the first absolute logit index. The final target is the final generated token. The test compares the whole vocabulary even at the capped positions and gives no credit in the task grader.

The device job completed in 327.1 s (.091 h). All four exact independent and restored checks passed. Log validation .012 h with 161 host tests passing. Total top-1 matches **2,040/2,048**. The two capped controls (256b0a75 and 42a15761) missed 4 and 3 positions. The completed wrong answer (e7639916) had zero misses and the completed pass (e9c9d9a1) missed one. All eight disagreements had FP32 top-two margins below .094 logits. None of the 1,884 positions with margins above .25 differed. These samples show no broad logit corruption at the cap. They cannot exclude an earlier divergent routing decision or establish that FP32 free generation would also hit the cap.

| Fixture | Population | Positions | Count | Mean KL | p95 KL | Top-1 |
|---|---|---|---:|---:|---:|---:|
| agent_arc_cap1 | generated | all | 512 | 0.0002734407 | 0.0008873465 | 99.22% |
| agent_arc_cap2 | generated | all | 512 | 0.0001576352 | 0.0007211914 | 99.41% |
| agent_arc_wrong | generated | all | 512 | 6.114112e-05 | 0.0003031 | 100.00% |
| agent_arc_pass | generated | all | 512 | 9.459888e-05 | 0.000426628 | 99.80% |

| Fixture | Population | Positions | Count | Mean KL | p95 KL | Top-1 |
|---|---|---|---:|---:|---:|---:|
| agent_arc_cap1 | generated | 33920-34047 | 102 | 0.0001553529 | 0.0007169929 | 99.02% |
| agent_arc_cap1 | generated | 34048-34175 | 128 | 0.0001153128 | 0.0005620799 | 99.22% |
| agent_arc_cap1 | generated | 34176-34303 | 128 | 0.0002404421 | 0.0008015364 | 99.22% |
| agent_arc_cap1 | generated | 34304-34431 | 128 | 0.0005145433 | 0.001292938 | 100.00% |
| agent_arc_cap1 | generated | 34432-34559 | 26 | 0.0004906716 | 0.001725362 | 96.15% |
| agent_arc_cap2 | generated | 32768-32895 | 4 | 1.834335e-07 | 3.388942e-07 | 100.00% |
| agent_arc_cap2 | generated | 32896-33023 | 128 | 1.509251e-05 | 5.319177e-05 | 99.22% |
| agent_arc_cap2 | generated | 33024-33151 | 128 | 0.0001774975 | 0.0008052026 | 99.22% |
| agent_arc_cap2 | generated | 33152-33279 | 128 | 0.0002046097 | 0.0007610012 | 100.00% |
| agent_arc_cap2 | generated | 33280-33407 | 124 | 0.0002408622 | 0.0009373233 | 99.19% |
| agent_arc_wrong | generated | 28160-28287 | 127 | 5.610113e-05 | 0.0003605507 | 100.00% |
| agent_arc_wrong | generated | 28288-28415 | 128 | 0.0001107798 | 0.0005258999 | 100.00% |
| agent_arc_wrong | generated | 28416-28543 | 128 | 7.717606e-05 | 8.9863e-05 | 100.00% |
| agent_arc_wrong | generated | 28544-28671 | 128 | 9.458072e-07 | 2.011149e-07 | 100.00% |
| agent_arc_wrong | generated | 28672-28799 | 1 | 3.306282e-12 | 3.306282e-12 | 100.00% |
| agent_arc_pass | generated | 17408-17535 | 64 | 0.0002164108 | 0.001257677 | 100.00% |
| agent_arc_pass | generated | 17536-17663 | 128 | 0.0002244638 | 0.0008078148 | 99.22% |
| agent_arc_pass | generated | 17664-17791 | 128 | 4.572599e-05 | 0.0002123965 | 100.00% |
| agent_arc_pass | generated | 17792-17919 | 128 | 1.161936e-10 | 4.422079e-10 | 100.00% |
| agent_arc_pass | generated | 17920-18047 | 64 | 4.108475e-10 | 2.523921e-09 | 100.00% |

### ARC completion diagnostic at 4b040c0134f

Run all 22 API cases followed by the paired low-effort samples. This is the original engine with the additional test recipe. The checkpoint template maps high and low to .9 and .2. Each task gets a fresh generation with no output forced.

### Folded prefill transfer experiment

At 2,048 tokens the 24 folded visits run 384 times per 32K prompt. A 1.20 s reduction requires 3.125 ms saved per expert program. [Prior isolated timing](tt/moe/NOTES.md) measured 13.251 ms including 1.814 ms dispatch, 6.033 ms gate/up and 5.057 ms down. The 290-triple critical worker has a 3.960 ms gate/up multiplication bound at 64 cycles per tile and 1,350 MHz. The down bound alone is 1.81 ms. Expect about 1.03 s off 32K if the combined transfer changes work, with optimistic 1.28 s. Test in the isolated program first. The 128-row case already has a .86–.94 ms weight floor and lacks this long transfer schedule.

Keep the physical 16-row slots and try packing five triples, falling back on the original plan if any partition or table overflows. Batch each down stripe into one read. Rotate the order of the independent router destinations without changing the order inside a sum. Expand the first PACK chunk of the next gate/up triple while retiring the last. Compare each against the unmodified schedule and the narrow independent control on the same inputs. No change to the deployed graph. Preparation estimate .20 h bound and 1.50 h prototype, actual .36 h total including .14 h initial bound. Offline checks covered over 16 million assignments, capacity fallbacks, both signs, router and expansion order and 100 cross-compiled native objects. Additional integration estimate .06 h and .15–.4 h on hardware.

Isolated prefill benchmark integration .017 h, 161 host checks passed. The ARC control worker passed the [full TTI suite](#api-parameter-checks) before evaluation at 12:52:30 UTC. Its run uses the same immutable serving code as the other card samples.

#### Low-effort results

**ARC-1 5/24** (20.83%, Wilson 95% 9.24–40.47%, [card 84.5%](https://thinkingmachines.ai/model-card/inkling-2-mini/)). All 24 task hashes match. Every prompt changed in exactly one token. Of the nine originally visible answers seven were still visible, including the five correct. None of the 15 originally capped answers finished. All five correct were correct in both runs. 17 caps without visible text and two complete wrong answers. The bounded recipe did not improve completion, so keep the original high-effort evaluation. Both effort and cap changed and fresh samples were drawn. These data do not establish the isolated effect of effort.

Run time .31583 h. 22,537 prompt and 171,837 output tokens. Zero cached, no preemptions or other flags. Engine TTFT 4.098 s, 14.22 tokens/s per user. Client 6.810 s and 14.30. Wall throughput 151.13 tokens/s. Host 0/16,386 steps. 17.45 s in prefill, 1.65% of estimated model time. Resident 16,365 intervals, 68.279 ms vs 63.338 ms calibrated, 4.942 ms overhead.

**ARC-2 0/24** (Wilson 95% 0–13.80%, [card 49.3%](https://thinkingmachines.ai/model-card/inkling-2-mini/)). All 24 task hashes matched and every prompt differed by one token. All 24 capped before a visible answer in both runs. .33635 h elapsed. 34,102 prompt and 196,608 output tokens. Zero cached, no preemptions or other flags. Engine TTFT 6.412 s, 13.68 tokens/s per user. Client 9.284 s and 13.74. Total 162.37 tokens/s wall. Host 0/16,388 steps. 23.73 s in prefill, 2.12% of estimated model time. Resident 16,372 intervals, 72.431 ms vs 66.705 calibrated, 5.725 ms overhead. Both low-effort suites, startup and TTI .798 h vs ~1 h budgeted, clean exit.

### W2 trial at a4162134089

Run the [predeclared arithmetic control](#separate-w2-expert-sums) on a separate adapter, preserving the measured serving choice. Three fixtures first, with the full 9,232-page allocation and all traces. Compare to 70c002d4a37 on the same masks and targets.

**Do not select separate W2 sums.** Adapter check 257.1 s (.0714 h). Three cold, incremental and resumed comparisons were exact. 32K had 416/436 agreements vs 424/436, mean KL .006920 vs .002988 and p95 .038689 vs .010572. Short agreement stayed perfect and SWE 32K recovered two argmaxes, yet SWE KL rose too. The proposed accumulation order fails the primary long-context test. The same variant's full-width replay will quantify its time cost and test for width-dependent defects on an independent page layout. The original adapter logits remain the comparison for the original schedule, and the new logits are the exact comparison for the altered arithmetic. Further population sweeps cannot rescue this result.

| Fixture | Population | Positions | Count | Mean KL | p95 KL | Top-1 |
|---|---|---|---:|---:|---:|---:|
| short | all scored | all | 553 | 0.000467947 | 0.0004951818 | 100.00% |
| short | matched | all | 436 | 0.0003501948 | 0.0003241406 | 100.00% |
| long | matched | all | 436 | 0.00692049 | 0.03868945 | 95.41% |
| agent32k | generated | all | 512 | 0.0004942646 | 0.002423987 | 100.00% |

| Fixture | Population | Positions | Count | Mean KL | p95 KL | Top-1 |
|---|---|---|---:|---:|---:|---:|
| short | all scored | 0-127 | 128 | 0.0008295412 | 0.003262545 | 100.00% |
| short | all scored | 128-255 | 128 | 0.001094374 | 0.001046238 | 100.00% |
| short | all scored | 256-383 | 128 | 6.635873e-05 | 0.0003250032 | 100.00% |
| short | all scored | 384-511 | 117 | 2.928846e-05 | 1.688991e-05 | 100.00% |
| short | all scored | 512-639 | 52 | 1.140169e-05 | 1.305105e-05 | 100.00% |
| short | matched | 0-127 | 11 | 8.32099e-06 | 1.746596e-05 | 100.00% |
| short | matched | 128-255 | 128 | 0.001094374 | 0.001046238 | 100.00% |
| short | matched | 256-383 | 128 | 6.635873e-05 | 0.0003250032 | 100.00% |
| short | matched | 384-511 | 117 | 2.928846e-05 | 1.688991e-05 | 100.00% |
| short | matched | 512-639 | 52 | 1.140169e-05 | 1.305105e-05 | 100.00% |
| long | matched | 32640-32767 | 1 | 0.06294697 | 0.06294697 | 100.00% |
| long | matched | 32768-32895 | 128 | 0.01846174 | 0.1076306 | 87.50% |
| long | matched | 32896-33023 | 128 | 0.001537116 | 0.006398616 | 98.44% |
| long | matched | 33024-33151 | 127 | 0.002600646 | 0.008712658 | 99.21% |
| long | matched | 33152-33279 | 52 | 0.001235589 | 0.004758357 | 98.08% |
| agent32k | generated | 33536-33663 | 54 | 0.0005838849 | 0.002227445 | 100.00% |
| agent32k | generated | 33664-33791 | 128 | 0.0005077302 | 0.002114145 | 100.00% |
| agent32k | generated | 33792-33919 | 128 | 0.0002585987 | 0.001323246 | 100.00% |
| agent32k | generated | 33920-34047 | 128 | 0.0003385482 | 0.00129736 | 100.00% |
| agent32k | generated | 34048-34175 | 74 | 0.00108256 | 0.003690736 | 100.00% |

Every width and shared/private check passed on a4162134089. A separate profile matched its own adapter logits, 462 × 200,058 exact FP32 words and all three complete page replays. The numerical regression reproduces with different table placements. B1 decode at 32K took 15.8225 ms vs 15.7504, 37.33% useful DRAM with the same 5.9058 ms floor. Experts took 5.115 vs 5.069 ms, +46 µs, compared with the +16 µs additional traffic service estimate. B16 took 86.3893 vs 86.0277 ms, 32.52% vs 32.63%, with a slightly different union of experts. .0618 h for profiling. Total .133 h for the two device runs. Leave the change disabled.

### Folded probe on 0b181a7e815

Start with visit 0, 2,048 rows, the original schedule and the combined four changes. Require all existing replay, route and narrow comparisons before measuring additional widths and signs.

The first two isolated cases passed, 19.0 s (.0053 h). Combined latency regressed 13.25776 to 14.32965 ms instead of improving by 2.68 ms. Blocks per row rose 63 to 72. Time after the W13 fence through result rose 5.063 to 6.117 ms. Isolate each change across visits 0 and 5, 1024 and 2048 rows, both signs and nine schedule choices before attributing the regression. For completeness the rejected W2 arithmetic trial's 32K prompt was 20.16111 s vs 20.16458 s, under .02% difference.

### B1 expert activation exchange

Each chip has 72 producers of W2 activation stripes, 72 consumers, 288 reads per consumer for 9,216 useful bytes. The B1 measurements charge 8.50 µs per exchange, of which 7.29 follows the barrier. Compare sending the active faces in two multicasts per fragment, including the sender once, with the existing pull. Also try expanding the folded W2 operands at the source, saving the duplicated receiver work. The twelve ordered, twenty-four folded and twelve ordinary visits give a previously estimated .33–.45 ms total opportunity at 32K against 5.064 ms for experts. The [dependency estimate](#next-bounds-for-b1-at-32k) allows at most .965 ms. Estimate .30 h design and up to 1.5 h total prototype. Actual .27 h CPU work so far. Additional review and testing estimate .15 h. Probe limited to B1 and disabled for all serving schedules. Preserve the same arithmetic and require each rank's raw partials, routing IDs and scales to match exactly before considering any improvement.

**Prefill component results.** 106.0 s, 72 exact uninstrumented and instrumented comparisons including the narrow reference. Median paired gains in µs across two visits and two signs, positive is faster.

| Schedule change | 1,024 | 2,048 |
|---|---:|---:|
| 15-row slots | 201.9 | 375.7 |
| Gather bursts | −861.0 | −1,793.0 |
| Router stagger | 69.8 | −32.5 |
| Early expansion | 57.5 | 79.2 |
| Slots and bursts | −538.8 | −1,145.3 |
| Slots, bursts and stagger | −465.4 | −1,138.6 |
| Slots, bursts and early expansion | −532.5 | −1,142.1 |
| All four | −477.9 | −1,157.2 |

The original 2,048-row median was 13.242 ms. The best result, 12.859 ms, came from avoiding a sixth triple. Its W2 interval fell from 5.045 to 4.673 ms even as nominal block count rose from 64.5 to 70. Bursts alone raised the W2 interval to 6.832 ms. Their extra wait and strided unpack hurt. The slot gain would save .144 s over 384 calls if representative, under .8% of 32K and far below the original 1.03 s estimate. Verify 513, 1,023 and 2,047 rows on both signs before concluding.

### B1 sliding attention test

The [32K phase estimate](#next-bounds-for-b1-at-32k) identified .580 ms in 20 compact sliding visits. A 1,024-token window covers at most nine pages per KV head. Use 18 K and 18 V helpers to read the previous rows and expand the compressed pages alongside the front end. Skip the current row and patch it from the corresponding prologue output after publication. New traffic per visit is at most 2.25 MiB of local NoC writes and 2,304 bytes of DRAM metadata. The 1.77 MB of page reads per rank already cost at least 3.46 µs at 512 GB/s. Allowing 8–14 µs of extra exposed communication and setup against the 29.02 µs opportunity gives .30–.42 ms estimated gain per step, or 38.2–38.5% at B1 32K. This is an opt-in experiment on the compact sliding path only. Global attention, other widths, prefill and serving flags stay fixed.

Offline design estimate .30 h plus up to 1.50 h implementation, actual .22 h. Checked 824 unaffected descriptors, 40 normal or profiled changed descriptors and the page and row offsets through the maximum context, and linked 19 images. Allow .20 h integration plus control and trial with shared, private, restored, width and exact suffix checks. Reject any bit change against the saved 70c002d4a37 logits.

The 24 partial-width prefill comparisons passed on 0b181a7e815, .0122 h. Slots at 513, 1,023 and 2,047 saved 69.9, 206.8 and 394.1 µs median. All 98 comparisons across the three jobs passed in .047 h. This bounds the benefit tightly at the exercised lengths and routes. A new default would require testing served gains of less than 1% and repeating the long evaluations, with over 14 hours for SWE alone. Retain the measured configuration. Begin the [B1 activation test](#b1-expert-activation-exchange) on 9062f94ffed with signed W2 and visit 0.

Visit 0 folded outputs all passed on 9062f94ffed (.0047 h). A split multicast took 271 µs in the expert stage, vs 103 µs in the original. Measure the other options and repeat across five visits for the three schedules.

**Activation result.** At 9062f94ffed all 95 timing cases across visits 0, 5, 18, 23 and 47 passed rank and routing checks. Two device runs totaled .028 h. Multicast contended heavily. Median folded stage 535.65 µs with four raw fragments, 167.90 µs with one expanded and 280.69 µs with two expanded, vs 102.72 µs original. Ordered 578.12 µs raw vs 121.98 µs. Ordinary 523.46 µs vs 92.78 µs. Time to the folded prefix rose from 76.48 to 506.32 µs for raw multicast. Reject. The existing compact unicast control ONE_SEND gave 85.46 µs stage and 137.21 µs total vs 102.72 and 153.84. This predicts .414 ms savings on 24 folded visits at the target, with the same arithmetic. CACHE_LINE offered .040 ms across 12 ordered visits, PUSH .063 ms on 12 ordinary visits. Concentrate on the larger folded opportunity.

Run the same command for all 32K comparisons with the explicit serving variants, 1M pool and the 70c002d4a37 adapter scores. First the unmodified schedule at e387119dc87, using the 128 MiB benchmark trace reserve. The serving launcher reserves 192 MiB for additional traces.

**Unicast integration bound.** Use the 800-byte direct publication from the isolated expert test only for folded B1, a single wave. The 24 × 17.26 µs opportunity would bring 15.750 ms to 15.336 ms or 38.51% at fixed traffic. A combined measurement with sliding attention is useful only after both individual candidates agree bit for bit. Estimated .10 h integration and .14 h device validation per change.

The e387119dc87 control passed all five widths, restored rows and every suffix word. Elapsed .060 h. B1 decode at 128/32K took 13.4440/15.7563 ms. B16 at 32K took 86.0246 ms. B1 attention and output at 32K were 5.223 ms, routing and experts 5.063 ms. 32K prefill 20.1562 s. Use this baseline for the individual trials. 162 CPU tests passed after the unicast integration on 0571feef093.

**Sliding result.** B1 32K fell 15.7563 → 15.1864 ms (38.89%) with attention plus output 5.223 → 4.674 ms. The measured .570 ms gain exceeds the .30–.42 ms estimate. B1 128 fell 13.4440 → 12.8098 ms. B16 32K 86.0246 → 86.0030 ms. Prefill 20.156 → 20.163 s. All 462 full vocabulary comparisons and all three pages exact. No additional math differences. The trial took .0617 h on device, the control and trial .1214 h. Begin the standalone folded unicast test on 0571feef093.

**B1 compact unicast.** 0571feef093 matched the 70c002d4a37 adapter on all 462×200,058 words, page replays and all five decode buckets including restored rows. 32K B1 15.3182 ms (38.55%), gain .438 ms vs .414 expected. Routing and experts fell 5.063 → 4.653 ms. 128 B1 13.0205 ms. B16 32K 86.0223 ms. 32K prefill 20.1604 s. Elapsed .0607 h. The sum of the separately measured savings predicts 14.748 ms at B1 32K, 40.04% DRAM, and 12.386 ms at 128. Test both together now.

### Served B1 transfer comparison

The public evaluation runs and primary sweep use the unchanged serving schedule. For a paired performance test enable the two transfer changes only on the one-row decoder bucket with `INKLING_B1_TRANSFER_PROBE=1`. Leave the launch defaults, multirow traces, prefill and all numeric choices unchanged. The observed 1.01 ms device opportunity predicts about 83 tokens/s at 128 and 68 at 32K if the host gap stays constant. No TTFT benefit expected. Estimated .05 h integration and .28 h to repeat the full TTI suite, 128/128, one-user cold lengths and the accepted sessions. Compare every output in the concurrency suite to the passing 70c002d4a37 generator and HTTP results. The full evaluation recipe and 1M measurements remain tied to the original default.

**Combined device test.** 0571feef093. 14.7649 ms, 40.00% at B1 with 32K. Gain .9914 ms against 1.008 expected. Attention plus output fell to 4.651 ms and routing plus experts to 4.637 ms. At B1 with 128 cached, 12.3937 ms vs 12.386 predicted. Unchanged B16 32K within .04 ms at 85.9911 ms. 32K prefill 20.15654 s. All normal, restored, shared, complete-page and teacher-suffix word comparisons passed. Device time .0625 h. Additional HTTP switch prepared on c7d90386297, 162 host tests passed. Run the scheduled check with the probe enabled and the original 70c002d4a37 control directory.

#### HTTP measurements at c7d90386297

With `INKLING_B1_TRANSFER_PROBE=1`, the 128/128 rate rose from 76.55 to 83.02 tokens/s (+8.45%). The 32K rate rose from 63.58 to 67.96 (+6.89%). Expected 83 and 68. Both TTFT differences were within 2.1 ms. The 16-user rate fell 274.71 to 261.26 total (−4.90%) in this single burst. The multirow programs have the same schedule. Timing alone does not attribute the change. Compare subsequent controls against the selected evaluation build. No host decode fallback during these speed points.

| Users | Input | TTFT s | Floor ms | Floor / TTFT | User t/s | Decode t/s | End-to-end t/s | Engine TTFT s | Engine ITL ms | Host steps | Preemptions |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 0.18807 | 54.796 | 29.14% | 83.02 | 83.02 | 73.44 | 0.15686 | 12.474 | 0/381 | 0.0 |
| 16 | 128 | 1.23083 | — | — | 16.33 | 261.26 | 226.83 | 1.20787 | 61.492 | 0/127 | 0.0 |
| 1 | 4096 | 2.33100 | 72.190 | 3.10% | 75.20 | 75.20 | 31.84 | 2.32713 | 13.317 | 0/127 | 0.0 |
| 1 | 2048 | 1.16787 | 54.949 | 4.71% | 77.60 | 77.60 | 45.43 | 1.15561 | 13.077 | 0/127 | 0.0 |
| 1 | 8192 | 4.72381 | 142.393 | 3.01% | 74.03 | 74.03 | 19.88 | 4.71671 | 13.551 | 0/127 | 0.0 |
| 1 | 32768 | 20.29043 | 620.556 | 3.06% | 67.96 | 67.96 | 5.78 | 20.26885 | 14.843 | 0/127 | 0.0 |

Host sampling covered 0/1016 steps (0.000%).

**FUNCTIONAL** at 128/128. Decode 40.03% of 207.41 t/s, TTFT 7.98× 23.571 ms. FUNCTIONAL needs ≥20.74 t/s and ≤235.71 ms. COMPLETE needs ≥103.70 t/s and ≤47.14 ms. At 512 GB/s the 12.045 ms step reaches 41.63% of the bandwidth bound (5.015 ms). The first-token floor of 54.796 ms is 29.14% of observed TTFT.

The enabled probe passed the full accepted-session comparison. Peak ten requests generating, zero mismatches against the generator, repeats, solo, reused, cold, and 70c002d4a37 HTTP results. Host sampling 0/11,318 control decode steps, 62,807 new prefill positions. Job .247 h including startup, API and speed, integration and guarded host tests .013 h. The primary reported setup retains the schedule used for the long evaluations. The B1 comparison is separate, with a faster single stream, no relief on TTFT and no demonstrated gain at sixteen users.

### HTTP teacher replay with evaluation defaults

Run c7d90386297 with the transfer probe off. Replay every recorded turn from the two original SWE sessions through the dedicated [HTTP teacher](tests/SERVED.md#http-teacher-forcing). Estimate .82 h plus .05 h analysis. Verify the prompt and output IDs, lengths, all 58,152 generated positions and prefix accounting. The accepted baseline at 8a98e57bd17 has different arithmetic. Its divergences are diagnostic. Use the actual CPU references for FP32 agreement. The teacher requires the host sampler to capture the entire vocabulary and feed each fixed next ID. Its throughput is excluded from the speed sweep.

**Intermediate HTTP reconciliation.** The recorder passed the 22 API tests at c7d90386297 in 370.26 s with host sampling on all 8,666 steps as expected. Each test passed in both variants of this commit. At recorded turns 0, 5 and 18 all 1,091 × 200,058 FP32 logit words matched the offline adapter for those rows, with unchanged CPU top-1 counts. Continue the comparison to 139 turns.

### Direct ARC control

Both high and low efforts reached their output limits on all 24 ARC-2 prompts. The [serving template](serving/template.py) can start directly in visible text for non-tool requests. Test that interface with the same tasks and grader, without prescribing any answer content or editing the returned text. Use the TTI direct continuation settings, temperature 1 and unrestricted sampling as before, 2,048 output tokens. This exceeds the longest compact target JSON containing both attempts (1,597 tokens). This control can distinguish inability to finish reasoning within the cap from an incorrect or malformed final grid. It is a different recipe and must stay separate from the reported card comparisons. Run ARC-2 first, then ARC-1 if the remaining time supports both predeclared samples. Estimate .05 h preparation, .15 h for startup and TTI, roughly .03 h per sample for 500 tokens per answer and up to .10 h per sample at the cap.

The HTTP replay completed after 1,903.7 s (.529 h) including startup and all API checks. All 139 turns and all 58,152 positions returned. The server exited normally. Start both direct completion samples on 67f1856b425 with the unchanged evaluation defaults and full API preflight. Driver and control preparation .023 h. 163 guarded host checks passed.

#### Complete HTTP accuracy result

[Replay](tests/http_replay.py) on c7d90386297, default B1. In the diagnostic server a custom processor records full-vocabulary scores and supplies the recorded continuation. All 58,013/58,013 decode steps were host sampled by design, plus 139 first tokens. The 6,482,810 prompt positions split into 6,368,512 cached and 114,298 computed. Cache reuse rose by 56,192 positions over 8a98e57bd17, cutting computed positions 32.96%. All reply token sequences, lengths and positions were verified, including the last input of length 68,856. The [case matrix](#api-parameter-checks) matches both independent TTI reports on this commit. The added processor changes sampling behavior and therefore this replay is excluded from production throughput.

Against the **earlier TT server** at 8a98e57bd17, top-1 57,623/58,152 (99.09%), mean KL .001301, p95 .006445. This comparison measures the effect of changed arithmetic over identical prefixes. The dedicated [CPU comparison](tests/http_accuracy.py) covers 1,091 model-written positions with the established FP32 goldens. No difference in any of the 218,263,278 FP32 words between recorded HTTP and offline adapter logits. [All per-position buckets](#six-fixture-adapter-comparison-at-70c002d4a37) match.

| HTTP prompt tokens | Model-written top-1 vs FP32 | Mean KL | p95 KL |
|---:|---:|---:|---:|
| 1,000 | 67/67 (100%) | .0000010113 | .0000031183 |
| 10,371 | 511/512 (99.80%) | .000101284 | .000393613 |
| 33,611 | 510/512 (99.61%) | .000282769 | .001266720 |

Preparation, checking every causal index and scoring took .025 h including partial triage. Independent tests check the corresponding full synthetic 32K continuation. These SWE results do not replace that failing reasoning-text comparison.

#### Direct answer measurements at 67f1856b425

All 22 API cases passed with the transfer option off. The per-test matrix includes this additional evaluation-only revision. Scripts explicitly specify direct answers for the two control subsets. The original answer criteria, task hashes, temperature and top-p remain unchanged.

Both direct samples had exactly the planned 24 task hashes and returned 24 visible answers, zero hidden reasoning and zero caps. **0/24 on ARC-2** (Wilson 95% 0–13.80%, [card 49.3%](https://thinkingmachines.ai/model-card/inkling-2-mini/)) and **0/24 on ARC-1** (0–13.80%, 84.5%). ARC-2 had one invalid JSON, five other format failures, five tasks missing a correctly sized guess and 13 with matching dimensions but incorrect grids. ARC-1 had one format failure, one size failure and 22 content errors, losing all eight originally correct. The direct recipe solved the visibility problem but made no correct predictions. Keep the primary high-effort recipe.

| Direct control | Hours | Prompt / generated | Engine TTFT s | Client TTFT s | Active tokens/s | Wall tokens/s | Host steps | Prefill s | Resident / calibrated ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ARC-2 | .03630 | 34,102 / 16,669 | 3.935 | 3.938 | 14.47 | 127.55 | 0/2,263 | 24.47 | 46.043 / 46.118 |
| ARC-1 | .01667 | 22,537 / 6,315 | 3.097 | 3.100 | 12.47 | 105.25 | 0/911 | 17.91 | 44.507 / 45.105 |

The service reported zero preemptions, no cached prompts, matching usage and no reply warnings. Total job 719.3 s (.200 h) including preflight.

### Extended B1 transfer exactness

Run the same serving adapter from c7d90386297 with `INKLING_B1_TRANSFER_PROBE=1` on all ten available fixtures up to 131K. Compare the FP32 scores, cold and resumed replies and every saved vocabulary word to the baseline outputs. This covers all four ARC tails in addition to the three reasoning and three SWE fixtures. Estimate .20–.24 h on device using the recorded 131K and ARC timings.

**Ten-fixture result.** 698.0 s (.194 h) including warm-up on the 9,232-page pool. [Adapter log audit](tools/adapter_report.py) passed for all ten original populations and all 128-position buckets. Every cold, incremental and prefix-resumed final vector matched exactly. Compared by FP32 bit pattern against the original [six fixtures](#six-fixture-adapter-comparison-at-70c002d4a37) and [four ARC windows](#arc-1-generated-tails-at-2cacbe1033c), **1,128,527,178/1,128,527,178 words identical** (5,641 rows × 200,058 vocabulary). This proves equality for these fixtures only. The same 32K accuracy defect remains. The full 1M profile and long evals used the default, so this experiment stays separate.

### Final default verification

Run the 67f1856b425 tree with the explicit `--serving` selection, full 192 MiB reserve and no test variables. Compare the identical physical-pool size, markers, five widths, private and shared pages, suffix words from 70c002d4a37 and restored rows. Expect about 15.75 ms target decode and 20.16 s prefill at 32K, .07 h job. This closes the comparison after the opt-in experiments without relying on an assumed empty diff for the selected schedule.

**Release audit.** All 163 CPU checks passed from the checkout root without device imports (4.491 s), including the direct-answer driver and controls for the optional single-token schedule. Independently parsed all 16 completed TTI case reports. The test runner elapsed time in two 70c002d4a37 jobs rounds to 439.55 s in pytest. Use that timing consistently. Verified byte equality of the committed spec and the setup spec, all relative Markdown links, the prepared plugin revision, and an empty source diff outside this model directory against 2973d14fe89. Changes after 67f1856b425 are documentation, ledgers and an offline analysis tool with CPU tests. Review estimate .10 h.

Recomputed the Wilson limits from the integer outcomes and the 97.5th percentile of a standard normal variable. Corrected the Terminal summary upper endpoint to 93.68%, as in the nine-task analysis. The 93.85% endpoint belongs to the two successes on three hard tasks. Release audit work through this calculation .04 h. For the 32K defect use the saved, unmodified FP32 and serving logits to measure how far the top choice moves, whether misses share the same suffix positions across lengths and how much of the KL comes from those misses. Estimate .04 h. This is a diagnostic only. All existing criteria and masks remain in force.

#### Default repeat at 67f1856b425

Job 518 took 220.8 s (.0613 h). With the serving selection and 192 MiB reserved for traces, the same 425,335,808 bytes per rank remained after capture. All five widths passed, including the last row and private continuation checks. **B1 15.7676 ms, 37.45%** at 32,768 cached tokens. B16 86.0222 ms, 32.64%. Relative to the full sweep these are +.0172 ms and −.0055 ms. The 32K B1 step consists of 3.788 ms block mixing, gates and QKV, 5.288 ms attention and output projection, .878 ms TP sums and convolution, 5.060 ms experts including routing, .753 ms tail. The uninstrumented prompt controls took .161363, 2.319517 and 20.173669 s for 128, 4,096 and 32,768 respectively, 1.219%, 2.887% and 3.047% useful FPU. The repeat of the original adapter logits was bit exact on **92,426,796/92,426,796** FP32 words, including all unscored rows, with each of three replayed page ends matching too. All times here are device harness measurements. Keep the paired evaluation and speed sweep for the primary results.

#### Rank changes at long positions

On the stored 70c002d4a37 adapter results, compare each chosen token to the reference vocabulary at the same input position. Rank is one plus the count of strictly greater logits. Sum double precision KL over the indicated positions and divide by the sum over all 436 masked-in positions. The first full bucket starts at input position N, where N is the prompt length. The final prompt position N−1 is included in the total. Estimate .04 h, actual .016 h including interpretation.

| N | Top-1 disagreements | TT choices ranked second by FP32 | Fraction of KL on disagreements | Fraction of KL at N through N+127 | Mean KL on agreements |
|---:|---:|---:|---:|---:|---:|
| 32,768 | 12 | 11 | 26.90% | 71.91% | .002246 |
| 131,072 | 7 | 5 | 12.24% | 47.98% | .002001 |
| 524,288 | 6 | 4 | 9.52% | 58.53% | .001937 |

Only N+2 and N+30 disagreed at all three lengths. At 32K the choice at N+2 ranked **fifth** in FP32, 1.868515 logits below its leader. The adapter placed the reference leader second by .177740. A small gap between the two highest reference logits does not in itself bound the distance to the chosen token. Even on the 424 agreements the mean KL was more than six times the matched short mean. The accuracy issue extends beyond changes to the greedy choice.

On the same 436 targets, the earlier 4def4a1d25f build missed 14 of the first full 128 versus 9 on 70c002d4a37. Mean KL on this bucket fell from .050203 to .007318. The [W2 change](#w2-trial-at-a4162134089) fixed both recurring offsets at 32K and cut KL at N+2 from .259726 to .061750. But it fixed only six positions overall and broke fourteen, raising first-bucket KL to .018462 and total misses to 20. Five offsets were wrong across all three variants (7, 20, 33, 40 and 53). The W2 change remains rejected. Comparison and ledger review .012 h. Allow .04 h for a reproducible offline report and regression tests of rank, position and KL accounting. No runtime changes.

The [offline rank report](tools/long_errors.py) at 2a35766d9e5 checks continuation identity against the short fixture and uses the existing masks. With the [reference fixtures](reference/README.md) and saved adapter tensors in the model directory, reproduce from the checkout root in the existing Python environment.

```bash
m=models/autoports/thinkingmachines_inkling_2_mini
python -m models.autoports.thinkingmachines_inkling_2_mini.tools.long_errors \
  "$m/reference/artifacts" "$m/.local/scores" 70c002d4a37 long long131k long512k
```

The three counts and mean KL values reproduced to within 1e−9. All 165 guarded host checks passed in 3.680 s including [the two new tests](tests/test_long_errors.py). Tool, test and review time .021 h. No serving changes.

### Device log reconciliation

The [ledger](DEVICE_RUNS.md) covers 518 nonoverlapping jobs on 390 distinct local revisions, all in the branch history. All 518 local logs are present. Command time was 46.5814 h. Exit 0 accounts for 398 jobs (29.9006 h), exit 1 for 105 (16.0638 h), exit 2 for two (.0018 h) and signal 9 for 13 (.6152 h). In particular [SWE-100](#swe-100-audited-at-70c002d4a37) alone used 14.2109 h of the exit 1 group. Its server exited cleanly. The evaluation runner flagged the ungraded trial. The ledger preserves that status. Remaining estimates for final cross-checks and cost capture are .05 h.

Recomputed all 55 decode percentages from the published times and DRAM floors, all four prefill percentages from [useful MAC counts](tt/roofline.py), and 56 prefill stage gaps. All match to reporting precision. The 13 HTTP points reconcile to 2,291 decode steps, all device sampled. The one-user first-token floor ratios and the user-to-total rate conversions agree within rounding. All local Markdown targets resolved and the run specification matches the input byte for byte.

### Closing checks

The new speed summary matches the underlying device and HTTP tables, including the distinct legal end positions. Reran all **165 CPU tests** from the checkout root at 9089ecad3be with the import guard, 4.195 s, all passed. Regenerating the device ledger gave byte-identical output. The prepared plugin HEAD is unchanged, the Metal diff outside this model directory is empty, and no weights, generated logits or local job logs are in the commit set. No push or release actions. Scope and floor review .029 h. Allow .02 h for the last ledger capture. In all cases the per-item time from the run cost script includes overlapping work.

**Decision at the budget limit.** Keep the evaluated default, including the precision corrections. The service is functional. The remaining 32K accuracy, default decode bandwidth, first-token latency and benchmark gaps preclude release sign-off. The [release assessment](#release-assessment) lists the limits and the [evaluation summary](#evaluation-summary) separates the available comparisons from unavailable scores. The 48-hour window ends at 2026-12-20 15:22:31 UTC. The timestamped cost snapshot excludes the closing seconds needed to commit and verify that snapshot and the final reply.
