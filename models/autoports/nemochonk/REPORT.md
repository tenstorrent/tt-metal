Current item: Measure 7680-page rolling projections at six prefill boundaries | Started 2026-12-19T15:13:59Z | Next: Check ordered selection and six fixed accuracy teachers | B1 32768 decode DRAM utilization: 75.570% unmarked at 6.1800 ms (1797690233, 112 steps), best marked 75.585% (1797683699)

# NemoChonk Nano 95B A7B on QB2

## Checkpoint at 15:00 UTC, 19 December

Validation is in progress on four Blackhole chips. These checkpoints span different commits. Each decoder block is one program. Prompt attention overlaps adjacent projections where specified. The standard and million-token profiles have different KV budgets. Final checks must use the selected defaults for each profile.

| Outcome | Evidence to date | Open work |
|---|---|---|
| Sampled decode on seeded KV | B1 4096/32768 6.0434/6.1989 ms at 75.38/75.34% (1797684828, short vocabulary stream). B16 control 20.1622/20.9528 ms at 66.74/66.82% (1797647486), newer 19.6295 ms at 32768, 69.71% (1797690636, narrow vocabulary stream). B1 1048576 at 149 KiB 8.0327 ms, 70.74% (1797679812). | B1 112-step 32768 replay with two waves 6.1832 and 6.1800 ms, 75.53/75.57% (1797690233). Verify final schedules with full server memory and selected arithmetic. |
| Cold prompt through adapter | 1797684694 B16 capacity T128/4096/32768 0.04361/0.38743/3.41382 s, 5.61/20.55/18.94% FPU. Earlier 1797633366 T1048576 260.153 s. | 1797690870 processed a near-million prefix in 193.475 s. T4096 paired 1797691506 saved 2.11 ms with exact logits. The pooled pilot saved an estimated 2.07 s alone on a 7-prefix paired trial (1797687826). Check interaction with relay depth and query grouping at full 1M. |
| Served | HTTP 1797683832, 128 outputs, 149 KiB, 16 slots. B1 T128/4096/32768 169.83/164.00/162.05 t/s and TTFT .04819/.39546/3.45286 s. All three targets met. B16 55.87/37.05/160.12 t/s/user and TTFT .27486/4.56090/35.33002 s. Host sampled 0/4346 timed steps. | At B16 T32768 most clients wait for admission. Aggregate decode 31.57 and wall throughput 30.14 tokens/s. Matched 11904 IDs from 1797678111. Opt-in profiles under validation since 266afbb4b25. Remaining checks include 1M over HTTP. |
| FP32 comparison | 1797647231 passed 504/504 layers. Standard 1797647910, conversation 1797653163 and million 1797642099 pass at 33811, agent p95 .006983/.008177/.007298. All five restored turns exactly equal cold (2017 logits). Near 1M, 1797675877 and 1797690870 bitwise identical KL .002543/.008393, top1 99.17%. Second 128-row block .005375/.023455, 98.98%. | Extended 245760 profile matched all 3425 logit rows on the 33811 and shorter prompts and all 2560 rotating rows at 32K. On a 245631-token prompt plus suffix and full-pool warm reuse, 2064 exact token IDs in 1797672700. 1797683131 at 245248 + 512, mean/p95 KL .002615/.008466 and 97.30% top-1. Warm equals cold and all 2560 remapped logit vectors equal solo. A truncated tool stress case diverges even with one BF16 cast in FP32. A complete 197-token control exceeds KL limits (.00490/.02588 on 128 continuations). Complete 720-token reply p95 .010138. BF16 head alone passes the full reply with p95 .009531 but misses the 128-token control and clipped stress continuation. Inline checkpoints reproduce all 76202 earlier HTTP tokens (1797680888). 1797688090 restored=full on all 1408 extended-profile logits. Worst four agent rows in 1797687446 show 21 route changes split across two ingress paths, all upstream of router arithmetic. |
| Served evaluations | GPQA Diamond 176/198 (88.89%, 95% Wilson 83.75–92.55%) in 4148.95 s, 10/10 in 482.24 s (95% Wilson 72.25–100%), SWE Verified 1/2 (9.45–90.55%) in 347.80 s plus 120.01 s verification, both submitted. [Setup and model card search](eval/notes.md). | SWE100 r1 62/100 audited (95% Wilson 52.21–70.90%) in 4916.34 s plus 1971.38 s verification. 54 stock solves and 8 with setup adjustments. Neither requested score was found on the card. |

The [board ledger](#time-and-api-equivalent-cost) links job IDs below to model commits, command lines, exit status and measured device hours. See the experiments [through 11:29 UTC](EXPERIMENTS_01.md), [11:30–20:27 UTC](EXPERIMENTS_02.md), [20:28–01:15 UTC](EXPERIMENTS_03.md), [01:16–05:36 UTC](EXPERIMENTS_04.md) and [05:36–09:34 UTC](EXPERIMENTS_05.md) for plans, comparisons, failures and remaining risks. The item ledger below includes overlapping work.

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

Snapshot at 2026-12-19 15:00:01 UTC using bringup/run_cost.py, including subagents. Item hours follow the status line at the top of the report. Work can overlap queued board tests and background CPU reference generation. The board log covers all 1710 completed attempts, including 157 nonzero exits. See entries [1–800](device_jobs.csv), 801–1600 in `device_jobs_02.csv` (local), 1601–1710 in `device_jobs_03.csv` (local). Durations in that log exclude time waiting for the lock and any reset between attempts. Paths beginning with `<model>` refer to this model folder. A blank plugin revision predates separate plugin logging.

$3,519.4596 API-equivalent · 6,381,428,390 tokens

37.8040 budget hours, 0.0000 paused. Agent spans overlap. Model hours sum agent spans. Cached and write tokens are included in input.

| Model | input | cached | writes | output | total | USD | hours |
|---|---:|---:|---:|---:|---:|---:|---:|
| gpt-6.3-astra | 6363634630 | 6301187379 | 0 | 12453505 | 6376088135 | 3518.1932 | 185.1270 |
| gpt-6.2-sol | 5305974 | 5099133 | 0 | 34281 | 5340255 | 1.2664 | 0.6642 |
| Total (elapsed) | 6368940604 | 6306286512 | 0 | 12487786 | 6381428390 | 3519.4596 | 37.8040 |

| Agent | input | cached | writes | output | total | USD | hours |
|---|---:|---:|---:|---:|---:|---:|---:|
| main | 2736267225 | 2715144535 | 0 | 4023060 | 2740290285 | 1415.9617 | 37.8040 |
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
| 01a28eb4-2029-75c2-9c44-87c640f4028c | 19026446 | 18618141 | 0 | 55030 | 19081476 | 12.9149 | 0.5192 |
| 01a28ec0-db13-7620-ab84-22dbf8937444 | 9090233 | 8897058 | 0 | 27000 | 9117233 | 6.1842 | 0.2137 |
| 01a286b4-8929-7f20-81e3-45cb5bfdf565 | 0 | 0 | 0 | 0 | 0 | 0.0000 | 37.7618 |
| Total (elapsed) | 6368940604 | 6306286512 | 0 | 12487786 | 6381428390 | 3519.4596 | 37.8040 |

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
| Move low-plane reads to selected activation writers for 4096 rows | 118247 | 117020 | 0 | 531 | 118778 | 0.0779 | 0.0043 |
| Total (elapsed) | 6368940604 | 6306286512 | 0 | 12487786 | 6381428390 | 3519.4596 | 37.8040 |
<!-- cost-end -->

## Experiments from 09:34 UTC, 19 December

#### 09:34 UTC • Intermediate prompt experts

CPU route alignment and negative tests passed (382 + 8 checks). The intermediate projection and planner work ran .31 agent h against 1–2 estimated. T1024/2048 routed matrix FPU floors .891/1.366 ms per layer, routed weights 1.568/2.409 ms or 1.449/1.900 ms after same-parity reuse. Predicted useful layer totals across the 28 expert calls 84–94/119–131 ms, giving 24–36 ms expected saving at T2048 vs the 155 ms estimate. Try nine opt-in schedules using ordered group records with 18624/25856-byte plans on the same 32-row panels as T4096. Explicit capacity 816/1136 groups, assigned to three lanes, rounded up independently. CPU results include 124 planner cases, 999 existing descriptor controls, 94 data movement and 42 compute builds. Estimate .04 h integration and .08 h device trials.

#### 09:36 UTC • Full extended pool and scan forecast

208bb6e8a75 passed 383 + 8 tests. 1797672700 (.0911 h) all 983040 usable KV slots, 16 requests, peak 16. 245631 and 15 × 49023 prompt tokens each followed by 129 generated tokens. Serial cold completions 161.997 s total. Longest prefill 52.2984 s and request 53.650 s. Concurrent APC hits 4.577 s with 980480 restored, all 2064 outputs matched, no preemption, 0/2220 host decode and 0/32 host first-token samples. 128 full-16 steps and 2092 B1. DRAM free 730716160 bytes per chip.

Cold admission from the first chunk to last sampled token, including earlier async chunks. Linear per-4096 cost fit to 49023 (6.331 s) and 245631 (52.2984 s) gives .4487 + .01434 × chunk index seconds. Interpolate paired six-shard BF16 times from 1797667758 and 1797661363. For .346/.370/.400 s other work per chunk that would save 16.30/14.86/13.06 s at 245631, but save .175/−.113/−.473 s at 49023. Across 1150 SWE100 chunks larger than 2048 forecast 52/24/−10 s. Gate this trial to the extended pool and compare accuracy, since canonical order above 32K can change logits. Estimate .09 h wiring and .12 h for window and full-context checks.

#### 09:38 UTC • BF16 extended scan trial

Use the same 7680 table entries and block size 32, with explicit refinement for all buckets and 8 × 512 windows at T4096. Require the 240K context, BF16 KV and six ordered shards. No table padding or capacity change. Compare with direct 512-row reference windows at P0, 28672, 32768, 81920, 196608, 241664. Then time the same cold and concurrent requests as 1797672700.

#### 09:41 UTC • Neighbor-to-neighbor attention index relay

051588d0275, 384 + 8 CPU checks. 1797673028 (.0642 h) sparse hit handling, all 35 partial and full output sets and seven caches identical. Relative to scalar hit processing, gains per layer at P32768/81920/196608/200704/262144/811008/1044480 were −5.72/−22.30/−21.45/−50.84/+15.43/+5.24/−37.17 µs. Leave it off.

Six disjoint chains, 16 readers per loader. Send six pages per group along adjacent workers. Eight groups in flight, advancing credit after retirement. Compared with the previous three-block relay this adds 245760 bytes of temporary storage and releases 131072 bytes under the single-block sum allocation. One-port lower bound 1.54 µs/query at P811008. A congestion model projects 4.20–4.65 µs for the shared interval with PACK scoring, assuming 430–600 cycles per page to feed it, vs 5.52 for the earlier MATH control. Prior loader cost may limit it to 5.1. Projection vs uncongested PACK is a .16 µs loss, congested .65–.82 µs gain. CPU implementation and verification .293 agent h vs 1.5–3.5 estimated. 4280 randomized transport cases, 1824 six-shard simulations. Both networks built with controls byte-identical. Estimate .05 h integration plus .19 h device replays and paired windows.

#### 09:44 UTC • Length-specific scheduling

7b4bb41fb4f, 384 + 8 CPU checks. 1797673260 (.0410 h) all eight P811008 replay outputs and IDs exact. Fused final ranking vs 1797663368 reduced scan 7.454→7.348 µs on 8/8 layers and index 8.949→8.746 on 5/8. Complete instrumented interval −.202 µs, host +.759 µs. Source order 1797666717 reduces the instrumented interval another .240. Wait for paired timings.

1797655417 spans 395 calls of 513–1024 tokens, 688 of 1025–2048. B16 × 128 also calls the fused T2048 path. Separate schedules can exploit the 816 and 1136 group limits independently of T4096. Estimate .04 h to wire this to the launcher and propagate it to the sweep and the worker, opt-in until measured.

#### 09:49 UTC • Prompt precision across six teachers

9adaf878658, 385 + 8 CPU checks. 1797673408 (.0424 h) FP32 compute and cross-program residuals, extended pool. All 2770 cold/restored logits identical across the two admissions. Mean/p95 KL and top-1 for the complete 720-token tool reply .001923/.009767/98.61% pass vs .001965/.010138/98.33% control. However the 128-token tool continuation remains outside .003/.010 at .004714/.025123/98.44%. Truncated stagger .215582/.887531/90.86% still fails, and agent_33811 .002204/.010655/98.83% misses p95. Short .001399/.005161/99.44%, long .001732/.005366/98.13%. DRAM free 504043520 B, down 216 MiB. Worst L1 remaining 3456 B. No default change. Separate compute-only trial will isolate storage.

Next reuse the four-tile destination across rank sum and all three gated residual writes. Saves a store/reload and register transfers, estimated 2–9 ms per 4096 under unchanged arithmetic. Exact comparison against 1797673408 required. Budget .04 h integration plus .10 h two device runs.

#### 09:51 UTC • Index loader lookahead

4c378c40df5, 385 + 8 checks. 1797673660 (.0339 h) T128 expert stack, 140 matching layer snapshots. Versus bracketing tail16-third, route-five-both wins 27/28, .955 ms saved. Dot-five wins 28/28, 1.015 ms. Dot-five-all wins 26/28, 1.086 ms. Warm control order fixed, await full-prompt comparison. 1797673783 (.0042 h) exact packets all four chips, two lengths. Scalar 692–697 cycles/page, twin PACK 411.53, K row 424.29, two-key 397.80 or 479.51 including transitions. Even with no overlap a 14-cycle difference saves at most .43 s per 1M, first test PACK with existing layout and live data. 1797673799 (.0153 h) T4096 GDP L2 direct8lead8/16/24/8 3750.0/3754.8/3769.1/3741.4 µs. No gain.

Feeder estimate .70 h development, actual .09 h + .028 h memory audit. A loader with 740 cycles per page could limit the chain to about 5.1 µs per query, versus 4.20–4.55 with 450 cycles. Pipeline two tagged bank reads within the existing SOURCE_RM allocation, then fence before each publication. 415324 simulated batches. Budget .04 h integration plus .14 h first real comparison and capacity check. B16 has 783744 B available. Old path at depth one uses 739328 B, depth three at lead 24 PACK requires 915456 B and chain PACK 1030144 B. Measure single-user before considering them for integration.

Parallel estimate 2–4 agent h to target .05–.15 ms/step inside single-user sparse attention at 32768.

#### 09:54 UTC • Single-user unmarked comparison and attention projections

ed98f656c2f, 385 + 8 host checks. 1797673855 (.0497 h) at B1 C32768, ten unmarked schedules. Feedback controls 6.3143/6.3139, stagger50 6.2582 ms (74.626%), gain 55.90 µs vs marked prediction 56.55. Forward controls 6.3026/6.3001, stagger50 6.2500, gain 51.35 µs. Ring48 costs 285 µs on feedback. All trials matched tokens, logits and route IDs. Include stagger50 in the combined candidate.

Estimated .05 h to verify timing signs and interpolate synthetic deltas only over the covered interval. Use report_windows.py on paired check_windows logs, requiring each partial-row, full-row and cache assertion. At eight layers per 4096-row chunk, integrating 1797670555 gives +7.1090 s for the KV layout, 1797673028 −.0050 s for sparse hits above 32K, 1797671948 +.0489 s for prompt W1 and 1797672005 +.0102 s for the joined projection on the first 32K. These are separate estimates with different controls. A change of plan within a sampling interval can bias interpolation. Check empirical results before enabling.

#### 09:57 UTC • GDP gate precision

840ac09328b, 388 + 8 CPU checks. 1797674034 (.0575 h) outputs exact at 35 row counts and seven prefixes including all caches. Reuse source order instead of a full chronological sort. At P32768/81920/196608/200704 changes +17/−72/−14/−72 µs. At P262144/811008/1044480 gains 1325/1412/1126 µs. Estimated saving +2.113 s after P32768, mostly in the longest traces, consistent with live P811008. Check compatibility with final scan choice.

GPQA length sensitivity, .006 h vs .03 h estimate. Use project_eval.calibrated_steps on 1797648519, gpqa() on 512 shuffles (Python seed 20261219) preserving every uncapped length and extending every capped reply. With 16 slots, medians at cap 65536/94208/122880/196608/237568 are 1.183/1.348/1.520/1.951/2.178 h, peak tokens 461K/597K/772K/1364K/1761K, over 983040 on 0/0/9/512/512 shuffles. This excludes recomputations and startup. Use conversation at 122880 for a longer test.

Widen only GDP gate to W2 with ten fraction bits. No extra DRAM or persistent history. Offline CPU .388 h through validation vs 1.42 h budget. Five layers and four histories show relative residual RMS .2525%→.2379%, versus .1772% for full W1 precision already queued. Frozen-history router margin RMS improves 6–7% across three corpora but mismatches 585→592 of 37600. No evidence yet of improved KL. 228 synthetic compiles, 57 byte-identical controls, 696 descriptors. Estimate .04 h integration and .10 h paired measurements plus teacher.

#### 09:59 UTC • Agent suffix localization

0a92267effc, 389 + 8 CPU checks. Gate work total .422 h. 1797674242 (.0348 h), 840ac09328b. All 31360 feedback route IDs exact at 32768. GDP stagger50, sparse48, 7 trials of 16 sampled steps. Versus 1797647431, 6.2186→6.0954 ms at 4096 and 6.3668→6.2474 at 32768. 74.737/74.754%, both marker effects −.0005 ms. At 32768 measured/floor in ms per stage, GDP 1.860793/1.347176, DSA 1.082227/.574104, dense .363267/.294960, MoE 2.385448/2.036153, vocabulary .520329/.417804, isolated sampler .040275. Adjusted for 10418688 B of next GDP weights read in MoE. Check served gains on combined schedule.

FP32 agent_33811 replay, .974 h vs 1.15 h estimate. Every one of 512 × 262144 logits bit-identical. Peak RSS 7.13 GiB. Saved 40 residual and routing checkpoints at positions 33811–34322. Use the four largest divergences for layer diagnosis on normal and FP32 prompt settings, estimate .17 h device. Keep all 512 tokens in the aggregate.

#### 10:00 UTC • Short sparse attention

4c915e59bfc release notes. 1797674368 (.0053 h) with four score consumers exact heads and rank-local IDs against direct full selection on six prefixes from 2027 to 32768. T384 throughput includes index readback, 1.7499 ms at P32384. 1797637019 uses different profiling, suffix and compact modes. No speed claim from comparison. Tie stress followed by matched windows at 0, 4096, 12288, 20480, 28672 and 32768 to check the proposed 16–42 ms savings, estimated .05 h device. In parallel estimate 2–4 h agent investigation of another .05–.12 ms step saving from GDP beyond stagger50.

#### 10:03 UTC • Complete session scoring and B16 startup

A dedicated report_sessions.py for the three supplementary tool continuations plus the original three fixed teachers verifies logged metrics against logits in 128-token position buckets. Enforce all prompt and teacher IDs, mask counts, expected position spans, actual prefix restoration, bitwise cold comparisons and the same .003/.010/97% limits (96% long). The standard 512-position report stays unchanged. 1797673408 independent recomputation failed agent_33811, tool-control, stagger-0, matching the original analysis. .007 h CPU and .024 h development against .05 h estimate.

1797674388 (.0483 h) batch 16 C32768, eight-step samples, three trials. Baseline feedback 19.8837 and 19.9196 ms. Selection only 19.5244. Priming only 19.7797. Both 19.5101 (68.42%), .392 ms improvement vs .3–.45 estimated. Eight DSA→E pairs contribute .1164 ms, twenty GDP→E .2734 ms. Forward marked expert improvement .3602 ms. Confirm on longer unmarked samples, because the feedback floor varies with selected expert count and this job uses a 13.3488 ms floor.

#### 10:06 UTC • Ordered long attention and staged pilot keys

28204bcd46c 391 + 8 tests. Rechecking 1797673408 through the committed report_sessions.py returned 1 for the same three failures. 1797674562 (.0389 h) eight captured P811008 layers exact against single-reader selection. Relative to 1797652907, direct span +.336 µs/query and selector +.322 µs/query saved on all eight, shared −.015 and through +.298. Host lost 1.019 µs/query on all eight. Check full-window paired measurements and rolling projections before accepting. Estimated .16 h device.

Enable the already tested ordered cutoff and fused selection together with skewed relay on the million path only by explicit option. Estimate .04 h integration plus .04 h for first paired device test. 1797674034 projects 2.11 s for ordering alone. Measure the effect of alternating projection workspaces in this configuration and check the combined outputs, ordered IDs and caches.

#### 10:08–10:12 UTC • Shared expert activation precision

76f6d64faf1 passed 391 + 8 host checks. Prompt replicas for the B1 staggered projection, 1797674703 (.0489 h), 11/11 tensors identical to 1797646190. T128/4096/32768 .049210/.424024/3.682255 s vs .046849/.419607/3.665403. GDP isolated +.63/+2.80/+20.53 ms. Other stages also slower, e.g. MoE +1.05/+4.86/+19.80. B1 .119 ms/step improvement would save 15.16 ms per 127 steps. Check actual HTTP gain.

1797674880 .0303 h. GDP L2 direct8lead8 T4096 first control 3753.3 µs, advance combinations 3746.4/3739.7/3748.9, repeat 3760.1. Other control 3702.3/3694.3 and header change 3705.1. Peak gain 17 µs/layer, .54 ms over 32 layers if transferable, smaller than the spread between runs with different existing options. Leave the header change off. Keep the advance candidate for comparison with other GDP results.

Optimistic CPU linear-only tool-control simulation, FP32 weights, nonlinearities, residuals and head. 10 fraction bits .001018/.005161, 99.22%. 15 fraction bits .000000098/.000000124 and 100%. Investigate the contribution of each activation type before combining changes. Estimate 1.15–2.15 h for seven-bit cuts in otherwise ten-bit arithmetic.

reference/shared_format.py, .009 h CPU, .02 h design vs .05 h total estimate. 64 scored token positions from each of tool-control, tool-reply, stagger-0 and short. Local residual RMS on shared FFN, input/activation/partial with 7/7/7 fraction bits .08988%, 7/10/7 .06885%, 10/7/7 .08107%, 7/7/10 .07044%, 7/10/10 .04034%, all ten .01123%. All 112 layer/corpus combinations improved at each cut. Dense .13706%→.11126% with the middle cut alone. This isolates the rounded transfer and TP split, holding all other operations at FP32. It cannot predict end-to-end KL by itself.

Decode --wide-shared, .04 h implementation vs .18 h including device check. Round live rows to ten fraction bits once and double on-chip payload only between the shared activation and W2. Increase 32 × 32 × 64 bytes per user and layer, injection floor 1.33 µs × B per step at 32 parallel sources and 32 B/cycle, unchanged DRAM. 256 host mock configurations, identical control descriptors, peak B16 shared worker buffers 735360 bytes, remaining 48384. Check live allocations and layer goldens before combining with routed changes.

10:13 UTC. First CPU suite caught a sweep serialization mismatch. A false option emits --no-wide-shared, which the one-sided flag rejected (112 errors). Added the explicit negative form to the launcher before any board test, keeping the option off by default. .009 h test attempt.

#### 10:15 UTC • Single-user residual update

17903c9cc81 passed 392 + 8 CPU checks after adding the negative argument form. 1797674990 (.0603 h, 76f6d64faf1). All nine schedules matched external routes on both legs. Feedback bracket 6.3108/6.3149 ms. Tail52, output52, both52, both48, both56, later52 and table52 changes in µs saved −62.05/−14.25/−11.05/−126.65/−46.35/−18.15/+.35. Table52 does not separate from the bracket noise. Drop all seven.

Two idle cores can update separate residual pages after each GDP rank sum. 1797674242 measured 4.325 µs from receipt to completion. Perfect three-way scaling saves .092 ms over 32 GDP blocks. At .60 µs transfers, .44 µs control and 1.35 µs arithmetic, expect .051–.062 ms including staggering. Same arithmetic and DRAM, opt-in on the measured B1 setting. CPU 360 controls, 720 variants, eight negative cases, 1024 sanitizer schedules comparing 44040192 result bytes. 38 synthetic builds including eight byte-identical control pairs. Estimate .04 h integration plus .15 h device against 1797666547 stagger50 and isolated controls.

#### 10:17 UTC • Overlap single-user index scans with projections

52255bda4b2 393 + 8 CPU checks. Parallel gains .247 agent h through offline verification vs .6–1.4 estimated at implementation. 1797675208 retained attention output weights on workers (.0331 h, 76f6d64faf1). All 11 tensors exact vs 1797646190. T128/4096/32768 .050123/.416879/3.646269 s vs .046849/.419607/3.665403. T128 path unaffected by this setting. Attention time 3.24/72.32/890.36 ms vs 3.20/76.19/922.21. T4096 stage −3.87 ms vs ~5 ms predicted. T32768 −31.85 ms stage, −19.13 ms uninterrupted. Keep in candidate stack.

1797662349 last W1 37.5 vs 37.3 µs while start of score moved from 41.42 to 61.43 under overlap. Permit query/key fanout ahead of nonessential W1 and split W2 into early and delayed packets. At 405.35 GB/s, 27 µs key stream and 5.07 µs histogram overhead, estimated 64/46 µs gain across eight layers for early 0/32 tiles. At 375 GB/s +3/−15 µs. CPU verified 1.57M ordered ID comparisons, 144 paired descriptors plus 39 invalid, 34 corruptions rejected, 256 semaphore and 17 bank states. Integrated the independent schedule lists by including both new experiments. Estimate .04 h integration and .19 h first device comparisons.

A separate trial aims to improve transmitted shared and dense partial sums without increasing wire size. Estimate 1–3 agent h. The local precision data suggest that after widening the shared activation, ten-bit partials could lower relative residual RMS from .06885% to .04034%.

#### 10:20 UTC • Conversation candidate for 128K and 240K

2167ff81575 passed 394 + 8 checks. DSA query release CPU work .450 agent h, 18 normal kernel object files identical, 1380 synthetic complete B1 histories. Estimate 2–4 agent h for a T128 expert study targeting another 1.5 ms.

1797675328 (.0608 h). PACK blend exact at every partial row count and every cache in the seven-prefix test but slower at all seven points (losses 247/54/279/297/246/1928/2122 µs per layer). Linear interpolation projects a loss of 2.1847 s from 32K to 1M despite gains on resident microbenchmarks. Do not enable this schedule.

Combine dot-five-all, front_peer, retained attention weights, tiled and joined W1, dense pipeline 18, sparse48 + stagger50, tall batch projections, early routing and priming, return 15 and inline snapshots. Based on isolated savings, estimate ~.035 s less per 4K prompt (.021 s MoE, .004 s output, .007 s tiled input and .001–.003 s joined projection and dense). Aim .10 ms and .40 ms off sampled B1/16 steps. Estimates from independent changes can double-count. Verify original three fixed sessions at full lengths through the adapter on both 983040-token profiles before conversation HTTP. Require exact logits vs accepted 1797653163 as well as cold restoration and memory audits. Keep the 240K scan change separate. Estimate .11 h for both jobs, .02 h launcher preparation.

#### 10:22 UTC • PACK on captured queries and dense activation budget

1797675548 (.0383 h) compared with 1797663368. Paired across layers, PACK added .132 ± .059 µs/query to scan, .159 ± .070 µs to scan through output, .866 ± 1.247 µs to host, consistent with synthetic prefixes. Keep off.

1797675208 (.034 h). Retaining the attention output weights gave T128/4096/32768 .050123/.416879/3.646269 s vs .046849/.419607/3.665403. 11 matched tensors vs 1797646190. Output timings 3.24/72.32/890.36 ms vs 3.20/76.19/922.21. Carry to joint serving tests.

Estimate .20 agent h for dense activation plus .06 h hardware. Increase from seven to ten fraction bits in the four dense decode FFNs only, with identical weight traffic. Idealized CPU replay projects residual RMS .137062% → .111256%, or .06456% if also improving TP. A separate 128-byte tile for each row before W2 adds 6144 B per worker per user to the existing all-to-all. Incremental 6144 / 32 / 1350 = .142 µs injection time per worker per site per user at peak, .57/9.10 µs through B1/16 all sites, excluding contention. Expect under .02/.10 ms additional time. Test separately and combined with TP precision.

#### 10:24 UTC • Rolling relay and TP sampler

1797675710 (.0422 h) skew relay, exact at all incoming cache sizes and partial counts. Six rolling waves saved 1595/1040/1326/1629 µs per layer at 32768/262144/811008/1044480 vs non-rolling in this variant. Projection 2.545 s from 32K to 1M. The integrated trial includes skew and comparison with the carried controls.

1797675862 (.0039 h). Eight groups of 16 at each of short, long, agent and tool-reply. Original and repeat 119.75/119.40, 112.86/111.48, 110.81/107.49, 100.62/99.90 µs. Rotating with region 128 took 76.38, 72.48, 71.55, 69.96 µs vs 8.192 µs data floor. Faster than both region 64 and score-first alone on all four. Exact token and position vs CPU on first and last iterations. Expect .03–.04 ms or ~.2% B16 integrated. Estimate .14 h for smaller buckets, penalties and 112 steps checked across schedules.

#### 10:26 UTC • Delivery to the short expert planner

a49a2081e3a queued sampler checks. Dense activation dry compile took .022 h for 120 Blackhole objects (all 40 disabled identical bytewise to baseline) plus 40 combined with TP. First script exited 1 because grep had no DIFFERENT lines after compiling 120. Verified counts.

Since 10:18:44, short expert estimate 2–4 agent h. Based on 1797673660, T128 dot-five-all costs 30.472 ms total, 358.2 + 9.535 × ceil(groups/3) µs/layer fit, mean absolute error 10.04. At mean 228.61 groups routed payload consumes ~730 µs/layer vs 615 µs floor. 1797666521 bank 0 waits on weights throughout, planner waits 43–46 µs on IDs. Target 1.21–2.06 ms total from 20 µs earlier overlap plus 431 → 445–465 GB/s. Try a local copy of selected routes with the DRAM mirror kept and a mix of NoCs, independently. For the new two-port schedules check the complete mapping of each core onto both movers against the per-bank mask. Original single-mover assertions retained for all existing schedules.

#### 10:28 UTC • Higher-precision projections without increasing TP traffic

4ba2fc8dc60 passed 394 + 8 host checks. New T128 paired movers reproduced all nine expected maps with and without profiling. L1 peak 725504 B. The follow-on experiment targets 5–25 µs/layer exposing the earlier selections. Estimate .25–.50 agent h.

Dense activation work 10:22:53–10:29:05, .103 h including interleaved work. All 240 dense binding trials with and without higher precision TP, two reader counts, six retention choices, BF16/FP32 residuals, and all batch sizes matched their controls with activation mode off. Enabling changes only W1/W2 exchange buffers and writer/compute flags. Worker L1 peak 609024/302592/340992/417792/573440 B for B1/2/4/8/16. Min margin 174720 B for a 783744 B arena. Independently selectable via `--wide-dense`. No extra program or additional weights.

For `--dense-tp` and `--shared-tp`, store the rank subtotal in the existing 16-bit pages as IEEE half shifted into the normal BF16 range by adding 128 to the bit pattern. Undo the shift and reduce in order at the receiver. The abs row sum times 256 of each rank's checkpoint is bounded by 52766 dense and 16695 shared vs max 65504, so no scale necessary. CPU mock compared 33937408 codec values, including deliberate overflow, 9142272 wire words and 4571136 ordered sums. Estimates +.08–.12 ms B1, +.03–.12 ms B16 with expansion overlap. Measured B1 expansion 4.43 µs, B16 31.31 µs. Check replicated words, TP sum and independent FP32 goldens on the chips at each physical batch before integrated trials. Estimate .14 h board for isolated cases, .10 h per six-teacher sweep.

#### 10:31 UTC • Million-token reference and probe configuration

1797675877 (40e7225113, 288.99 s, .0803 h). Prefix 1048064 took 194.024665 s through the adapter including recurrent checkpoints, from 236.742440 s on 1797635264. 42.718 s or 18.04% across multiple changes including ring → skew rolling, expert pipeline, wave64 and rolling GDP, five more BF16 GDP layers, router and RMS precision. No single-change attribution. Through all 512 decode steps with readbacks, 199.481 s. Same 482 scored rows, mean KL .002543 vs .001912, p95 .008393 vs .006748, top 1 both 478/482 (99.17%). Both pass aggregate .003/.010/97%. Buckets of 128, 98, 128, 128 scored rows had mean/p95/top 1 in % of .004049/.013828/100, .005375/.023455/98.98, .000844/.003175/99.22 and .000567/.003136/98.44. L0 and L23 GDP carry checked at 32768, 262144, 524288, 1048064 and 1048576. Final state relative errors .002477/.016809 and history .001877/.004953. 477845504 B DRAM free/chip, L1 static margin minimum 256 B. Final prompt speed uses the full 1048576 and no checkpoint probes.

2271a0e367e passed 396 + 8 CPU checks. 414 isolated TP builds, 138 control binaries identical. Direct probes using a trial module to set precision can lack a launcher environment. Preserve explicit direct choices unless the environment supplies an override. Add a test for absence plus both values. The launcher always exports each key and the four-chip worker still resets to its configured defaults. Estimate .025 agent h.

#### 10:33 UTC • Overlap short gate scores with selection

cbcde93e432 passed 396 + 8 checks. TP precision agent .29 h vs .6–1 estimate. Long-DSA structural study started 10:33 UTC. Target 5 s off a million-token prompt, ~.6 µs per token per DSA layer. Estimate 2–5 agent h.

1797676167 (4ba2fc8dc60, .0653 h). T128 integrated per-layer expert trace replay on real inputs, 11 repetitions, 28 layers. All four ranks byte-identical in each case. The original first/last brackets summed to 42.6693/42.4771 ms. Previously selected full64_late2 35.8542. tail16-third/its repeat 33.4778/33.4149. split-faces 32.6281, route-five-both 32.5417, split-overlap 32.5404, gate-split 32.3768, dot-five 32.3714, dot-five-all 32.2771. Last won 28/28 over full64_late2 and 27/28 over tail16-third. 1.169 ms vs tail bracket prediction 1.086. Retain dot-five-all for now.

Follow-on to local route delivery. Instead of pushing the score fragments to DRAM then gathering on a selector, put 16 × 128 B directly on the target selector and keep a full DRAM mirror. Release after 32 rather than 64 using a second credit test when the core has two rows. Estimated gain .14–.70 ms over local route delivery. Layout including profiling 739712 B, without 739456 for all eight variants. 1024 delayed gate schedules, 384 early previews, 12 deliberate faults, 147456 score rows and 8 projection cases verified on host. Agent hands-on .152 h first, .071 h second, ~.04 h final checks. Estimate .05 h board.

#### 10:36–10:37 UTC • B16 writebacks and 245248 reference

0d11289a57b, 396 + 8 host checks. Short expert agent total .262 h. 1797676403, .0347 h, 18 exact snapshots. L5/L27 tiler-mix baseline 7312.92/6836.72 µs. Best candidate among the variants on L5 lost 143 µs, L27 best gained 105 µs. The full mix lost 517/426 µs. Confirm over all 28 to test reversals. Estimate .075 h.

1797676528, .0308 h. All 36 DSA comparisons succeeded including index and KV write checks, at 11 active of 16 and L5. With pipeline 7 and tall 4, return modes 0/7/15 measured 299.169/287.506/283.100 µs at P32768, 178.462/168.815/163.265 at P2048 and 162.567/152.451/148.081 at P0. Mode 15 won 12/12 across other settings. Project .12 ms per B16 step and check the unmarked integrated run.

Disk-backed FP32 at 245248 completed 10:36:55, 16904.83 s (4.696 h in loop, ~4.70 h overall), 15c49205985. Verified 512 consecutive positions through 245759 inclusive, each with 262144 finite FP32 logits. Run extended-profile cold, restored and all physical batches. Expect similar KL to 32768 from both the 1M and 33811 checks. Estimate .08 h board.

Independent W1 precision study from 10:36:39, estimate .05 h CPU. The 128-token tool-control simulator with input and output matmuls at ten fraction bits gave KL .001018/.005161. Reducing GDP W1 alone to seven gave .002791/.015943, Wo alone .003164/.013358 and restoring the V-protected BFP8 approximation alone .003206/.017182. Prioritize GDP. A GDP rank payload study projects .2525% → .2385% local RMS by increasing just the W2 partial precision, at .16–.19 ms B1 and .20–.24 ms B16 if exposed. Agent estimate .85 h.

#### 10:39 UTC • GDP projection history representation

1797676640 (.0581 h) exact on all 28 TT layers. T4096 expert replays prefix32 first/repeat 212.875/212.608 ms vs columns_peer16 191.594, 28/28 wins vs first, projected 21.15 ms. This is close to 192.522 ms from front_peer on 1797670143. Compare against same peer and early-odd settings before deciding.

W1 CPU .071 h, estimated .05 h. Use five layers (34/32/29/25/36) from tool-control, tool-reply, stagger-0 and short, RMS across the 20 relative post-attention RMS values. Recomputed FP32 error .000017%. Mixed W1 .248914%, BF16 weights .176663%. With BF16 weights and input, increasing gate and TP precision together to ten bits leaves .131439%. Also improving W1 projection results before convolution leaves .049646%. IEEE binary16 cast reproduces this RMS. Restoring only the gate to seven fraction bits raises RMS to .090115%, only V to .088332%, and only beta to .052448%. Further improving normalized W1 input reduces the all-ten-bit result to .022049%.

Test keeping all four history taps and the projected gate in 16-bit pages to avoid 1408 B extra per head per tap. Existing raw-word format maps to A-family at both pack and unpack in this Blackhole JIT. Use pairs with matched exponent families for both arithmetic phases. Probe product packing, multiplication of known CPU words and roundtrip separately with 8192 values each at TP4. Require exact independent controls, judge both native and explicitly specified pack source. 11 synthetic objects plus nanobind descriptor built after correcting LLK namespace. Estimated .07 agent h + .01 h hardware.

#### 10:43 UTC • GDP reduction precision and convolution range

c2091b3ead1 passed 396 + 8 checks. Probe built in .026 h plus .01 h CPU cross checks. W1 operand scaling estimate .03 h. Across 32 GDP layers the largest Cauchy bound on W1 from BF16 RMS weights was 414.84, L63. Smallest nonzero convolution tap 7.28e-10, largest .90234. Across all 2162688 taps, unscaled IEEE half changes 2042, loses 10 entirely. Scaling by 4096 or 32768 preserves every BF16 tap exactly as IEEE half. If subnormal inputs are flushed, at scale 32768 one tap changes to zero (.0000000000099 relative L2). Added isolated subnormal read/write diagnostics after the original full roundtrips.

The independent GPU-free GDP W2 study tested 32 layers × 4 histories × 2 gate widths. A norm bound on each local weight shard gives maximum absolute rank value ≤287.05. Observed 245.96. All 256 local residual errors fell with binary16 TP. At 7/10-bit gate, BF16 TP RMS .081087/.057760%, half .057814/.010129%, FP32 .057360/.007166%. Of 940572672 partials per gate format, 87/106 tiny values lost with half. Verify TP replicas, decoded sums, fp32 goldens and cache equality across all batches. Estimate .04 h board plus .10 h six histories incl original 32768 suffix.

#### 10:46–10:48 UTC • Shorter long-context transfers

3a4e0f4321e passed 397 + 8 host tests. GDP TP agent .186 h. Higher precision GDP history estimated 1.5 h decoder plus .95 h prompt. W1 projection weights scaled by 64, convolution coefficients by 32768, undo 2^21 before SiLU. C++ under UBSan verified the separate beta and decay conversion on all 65536 binary16 inputs including NaN classification and both signed zeros. Estimated prompt cost 2.5–3.75 ms at T4096 before overlap.

1797676849 (.0884 h) B16 instrumented feedback at P32768/4096 mode 0,1,7,15,repeat. 20.5025/19.6279, 20.4557/19.5776, 20.4153/19.5282, 20.3918/19.5154, 20.4944/19.6182 ms. Mode 15 saves .1067/.1077 ms vs bracket, close to .12 ms projection. Logits, selected IDs and tokens identical in every comparison. Unmarked serving required. Retain mode 15 in combined trials.

1797677168 (.0269 h), 24 exact snapshots. T4096 residual delivery with pulsed data reduced 7495→7453 and 7242→7216 µs at L5/27. On the paired peer layout 7454/6716 µs control, ahead changed to 7461/6726, read to 7449/7107. Run all 28, estimate .05 h. 1797677266 (.0042 h) first early QK release passed byte comparisons against compact including state and history.

For 1M attention, replace peer pulls with a three-slot chain across neighboring groups. Credits are per link, maximum adjacent skew one page. Forecast shared scan at P811008 6.00 → 4.47–4.79 µs/token at 560 feeder cycles/page, or 4.93–5.13 at 710 cycles. With hits, possible 4.04–4.22. Modeled 739328 B fits 749824 B recorded span. 4280 UBSan transport simulations, 43.27 million ordered score/ID checks incl ties and 2/4/6 tails. Agent since 10:33:37. Estimate .17 h board for direct A/B plus paired windows.

### Dec 19 10:52 UTC · Sparse scheduling and the program cache

1797677281 compared paired selection with independent masks across seven sparse prefixes. Savings at 32K, 196608 and 262144 were 14.63, 48.39 and 135.37 µs per attention layer, but the final two prefixes cost 975 and 1458 µs extra. Interpolation gives a 0.987 s loss on the full prompt. Keep independent masks at long positions.

1797677443 stopped during the change from the original ordering to column scheduling, before producing a valid comparison. Blaze correctly reported a cached 9-word argument vector receiving 13 words. The relay has one or two 4-word records per mover. Reordering targets changes which movers get the second record. Pad the **end** after the two wait parameters to make the size constant while preserving every kernel offset and the cache check. Estimate .03 h plus .03 h device for this correction. No change to normal serving.

### Dec 19 10:56 UTC · Scaled history and W1

fe5e556bc8f took .025 h to fix and check the cache issue. The exclusive reset after 1797677443 completed before 1797677618. 1797677618 took .0217 h device. On all 28 layers at T128, gate-split, split-overlap and split-faces all beat the bracketed control in every comparison, by 1.0185, 1.0130 and 1.0831 ms across layers respectively, with identical snapshots. These are alternatives to other short-prompt kernel changes, not additive.

--gdp-history retains BF16 tensor containers and 16-bit packet lengths. CB16 and the convolution operand CBs switch to raw binary16. Use explicit pack source conversion only if the hardware probe validates it. B1 and batch share one path including the return to the W2 pack format. Prompt uses ordered W1 with separate W2 helpers. Disabled by default while testing. The decoder and checks took .160 h so far. Host checks included 176 synthetic Blackhole objects with 44 disabled pairs binary identical, 768 B1 plus 1536 multirow enabled descriptor comparisons and all finite half encodings including subnormals. Prompt CPU checks included 140 builds with 35 unchanged pairs, 1872 rank descriptors, C++ mocks on 528492 head-token rows with partial checkpoints and 541175808 pre-SiLU elements. This does not establish device correctness. 402 + 8 host tests passed.

Tool-control CPU simulation with seven-bit projection cuts yielded .002506/.010861 mean/p95 KL and 98.44% top-1. Widening both GDP projections to ten fraction bits reduced this to .001929/.007851 and 98.44%, while W1 alone gave .004066/.019646 and Wo alone .003226/.015019. Run both directions before selecting precision. Device work estimate .22 h including isolated, alignment and teacher checks.

### 11:04 UTC • Combined startup, normalized input and attention return

1797677696 (fe5e556bc8f, .0800 h), B16 feedback P32768, five unmarked trials with 8 sampled steps. Tall W1, shared ring 3, attention depth 4. Baselines 20.2411/20.2400 ms. Early selections and priming 19.8454. Attention return alone 20.1128. Together 19.7266. Adding the earlier router normalization or first tile release gave 19.6741 and 19.6890. Retain normalization in combined trials. At the fixed 13.6832 ms useful-byte floor, utilization increased from 67.60% to 69.55%. All six comparisons for forward and feedback matched 4194304 logits, 179200 routes and 32 returned tokens each.

1797677985 (fbabec48914, .0350 h), B1 P32768, 28 expert→GDP boundaries. Marked 6.4331/6.4407, group_down 6.4280, group 6.4346, write 6.4337, relay 6.4343, write_down 6.4393 ms. Largest observed saving 8.9 µs on the step versus 7.6 µs control drift. All 6 changes matched 262144 logits, 6720 routes and 2 tokens in each replay. Keep the control pending unmarked measurements.

GDP history prefill took .1714 agent h vs .95 h estimated. Next test normalized X at ten fraction bits with unchanged weight traffic. In a CPU model at ten bits for all linear boundaries, restricting only GDP W1 input or result to seven gives .001255/.008188 or .001468/.006490 mean/p95 tool-control KL. Restricting both gives .002791/.015943. FP32 delivery of X exposes an extra 32 × 6144 B from one B1 sender, 4.55 µs per layer at 43.2 GB/s or .146 ms per step before overlap. With 16 distributed senders, 98304 additional bytes per projection worker, 2.28 µs per layer at that link rate before contention. T4096 estimated sliced W1 122.88 vs 61.44 µs BF16 DRAM time per 128 rows. Decode study estimate .5 h. At .079 h the 156 synthetic builds include 52 identical disabled pairs. 384 B1 and 768 batch comparisons of program descriptors, peak 731136 B of unpinned CBs. Device margin remains unverified.

### 11:06 UTC • Admission timing and GDP normalized precision

1797678111 (fbabec48914, .0656 h) held all 11904 token IDs, text, seeds and usage fixed against 1797670917. Host 0/4431, no preemptions. Replaced single-chunk cohorts with cold completion, keeping finish bursts. B16 T128/4096/32768 yielded 51.6255/30.4441/155.9111 tokens/s/user, TTFT .2727/5.2146/37.5749 s and wall 2.7342/11.9286/72.2077 s. Median worst gap .0232/.4458/.0094 s, maxima .0448/.4509/.0111 s. At T32768 the existing 16 steps between eight chunks cover a 127-step reply. Serving those credits before the next long prompt means a response streams uninterrupted. Nearly unchanged 2032 decode steps and 29.71 aggregate tokens/s during generation. Mean TTFT still includes the wait behind earlier clients. Keep the faster 4K cohort policy for single-chunk admissions. Estimated .085 h for the combined HTTP comparison.

GDP normalized-input implementation, .134 h lead vs .5 h planned. Keep FP32 through packing at the end of normalization and round to ten fraction bits before the FPU unpack. B1 shares the batch leader's shard. Doubled input packet length, size of CB0, and gathering stride without changing the output widths or K order. Prompt sliced W1 resends weights to fit FP32 slices. Spread the input ring across the first 32 of 38 readers. Keep all diagnostic rows in one 48 MiB allocation per exchange. Mocked 1224 mesh plans, 4896 rank checks, highest W1 storage 745472 B. Synthetic Blackhole builds passed 99 objects with 18 identical disabled pairs. Compiled producer/consumer loops under sanitizers, verified 1882718208 activation lanes, 49545216 diagnostic words, 612864 tile reads and 8064 W1 math calls. Device estimate .1 h for alignment, layer and window checks before evaluating the precision bundle.

### 11:17 UTC • Decoder and prompt clocks

a87bc980002 passed 404+8 host checks. Wider GDP normalized prompt work cost .1703 agent h vs 2.15 estimated. Controls queued. In the separate CPU simulation on tool-control, the actual binary16 bundle, including wide gate, history, TP, full GDP weights and ten-bit normalized input gave .001846/.008930 and 98.44% top-1. With a seven-bit input .003150/.014022. Changing only subnormal handling changed the route history as early as L7. Retain full checks, including the 720-token comparison.

1797678348, .0332 h. The first combined trial, including front_mix16 and tail16-third, passed all 504 programs on isolated reference inputs. All four ranks agreed. Worst relative RMS 0.85653% on decode DSA30, 1.41345% and 1.26275% on expert 67 at T128 and T4096.

1797678491, .0636 h. Device clock versus 1797671216, all 11904 token IDs and responses exact across 93 clients with no host sampling in 4431 steps, all 3943 eligible adjacent steady pairs matched, none censored. B1 T128/2048/4096/8192/32768 device ms 6.1079/6.2125/6.2196/6.2479/6.3836. The gap to next device start was 7.9–8.0 µs, including the sampler tail, separate from delays due to prefill or scheduling. B16 at the three standard lengths 19.2196/13.6539/6.3826 ms on steady pairs, with variable physical batch and 19.3175/32.9213/30.2022 ms between client tokens. No sign of a material regression. Retain clock measurements for the evaluators.

1797678720, .0019 h. DSA two-face twin PACK 386.46 cycles per 32 keys, with transitions 455.46, compared with 637.73 for MATH twin, 688.79 combined metadata and 697.84/710.08 control. P811008 stream potential 4.15→2.74 µs/query if service keeps up. Exact packets at 24 and 264 rounds on every rank. Integrated comparison queued. 1797678728 (.0506 h) compares six rolling waves with nonrolling on MATH twin-score. All seven prefixes and five valid lengths per prefix matched, including cache. Interpolation gives 2.588 s saved for a cold million. Across the four shared rolling anchors versus 1797675710, .945 s projected additional gain. This last comparison is between separate runs.

### B16 GDP sender trial

1797666108 mean 95.65 µs per GDP following MoE, 55.17 to projected W1, 17.01 more to readout, 9.14 more to first TP receipt, 14.33 until the next program. Tail median 11.63. Layers 20 and 29 were consistently slow just before DSA. Their excess was 73.5 µs per step, versus six tails at +696.4 µs at 117 KiB (1797642676). Similar pattern +73.1 µs overall at B1 in 1797677985. Reserve more kernel configuration space for standard if real memory margins permit. A 24 KiB extension leaves 8576 B of 33152 in 1797675208, but would exceed the 256 B in 1797675877. Estimate .08 h per check.

Sender prototype estimate .25 h CPU and .15 h device, CPU .109 h through mock tests. For 49,152 B per sender, minimum 1.14 µs on one 43.2 GB/s NoC channel. Two 32-byte faces per projection and row, unchanged TP bytes. Compare direct deposition, header preparation, prefetching eight rows together, pushing the eight rows to the transmit core and optionally retaining the local copy directly. Saving 0.1–0.3 µs on each of seven intermediate waits gives .022–.067 ms for 32 layers, before any added contention. Placement relies on first static CB addresses on disjoint senders and projections. 34 synthetic Blackhole builds including 10 unchanged disabled pairs. 1152 TP rank programs verified. C++ simulation checked both links, 2/4/6 KiB packet caps, eight- and sixteen-row faces and both sends for every row under address and undefined behavior sanitizers. First mock kept only the leader in the row core set from a B1 fixture. Restoring all sixteen as in Boundary initialization established disjointness. No device claims yet.

0fadb66d698 passed 404+8 host checks. 1797678910, .0322 h, compared alternating KV bank phase 1 to two phase 0 controls in each of 8 recorded sparse layers at 811008. Exact ordered IDs and attention heads in all 24 comparisons against tp_filter_dual, mean trace increased 0.159 µs/layer. Scoring decreased 0.450 µs but selection increased 0.425 µs and other stages split. Keep phase zero.

### Standard configuration capacity

Estimate .05 h host and .15 h board. At 149 KiB, GDP after MoE from first TP receipt to completion shows 73.1 µs summed excess over the per-layer median on marked B1 (1797677985, 20/29/38/47) and 72.8 µs B16 (1797668425, 20/29). At 117 KiB B16 showed 693.9 µs (1797639082). Compare +24 KiB to 1797674242 B1 and 1797647486 B16 with direct equality of route arrays. Unmarked improvement may be zero if event writes cause the pressure. Smallest observed standard free L1 margin 33152 B in 1797675208 would leave 8576 B. Scope excludes the longer pools with much less space.

1797679166, .0272 h. Direct final ranking with skewed relay over the eight P811008 captures, all heads and ordered IDs exact. Versus 1797663368, mean mesh index 8.949→8.423 µs/query, of which scan 7.454→7.350 and remainder 1.495→1.073. Host 13.094→12.574, six wins. Need uninstrumented window test, especially the later layers (48/57/64 had +.27/+.21/+.29 µs after scanning).

Tool-reply CPU ablation, .2778 h. All 12 configurations within bounds on 720 tokens. Physical base .001236/.006754/98.75%, IEEE half GDP history and TP plus 10-bit input bundle .001163/.005653/98.61%. Every 128-position bucket of this configuration passed on both tool histories including the short final bucket. Check hardware separately.

### Long prompt expert multicast

1797676640 control 191.594 ms over all 28 expert layers at 4096. Per-layer averages 1535 groups, 520 reused weights, 1.397 GB routed weight traffic (2.73 ms DRAM floor), 1.408 GB routed activations, routed FPU floor at the assigned workers 2.33 ms. Use one tiler per lane and two four-worker column multicasts instead of individual transfers across eight banks on each projection. Expected injection .352 GB, same receiver volume. Estimated improvement 15 ms for 1.2 µs less per group and 8/6 µs off TP/combine per panel in the trace model. Relocation and competing reads can reverse it. Compare identical placement without multicast plus two lag depths across both layouts. Forecast .11 h lead integration and .15 h device checks.

1797679264 (.0319 h) twelve active rows, batch 16 P32768. MoE bypass inactive slots reduced measured feedback from 18.3074/18.3087 to 18.1196 ms, within .002 ms of the .187 ms forecast. Short inactive path only 18.2742. Exact tokens, 4194304 logits and 107520 routes. Next check with startup overlaps, full width and partial, plus unmarked service.

ed276a82c9a passed 405+8 tests. Both multicast depths passed instrumented C++ replays from zero to 592 groups and scheduled replays of 42979 real groups. 51 actor delay tests per depth completed and all 252 cases of omitted publication per depth stalled as intended. Hardware checks pending.

1797679379, .0069 h. T128 folded GDP at layers 0 and 2 took 366.380 and 311.865 µs. Controls 391.793/392.586 and 357.833/359.531. All 16 normalized inputs, updates, outputs, histories and states matched. Lag 367.501/312.516. Full-stack projection 1.48 ms saved if other layers resemble layer 2. Estimate .08 h to expose fold/lag and short/bypass to the adapter and test launch and sweep settings, .21 h board for dynamic prompts, uninterrupted full traces and B16 tests. Use first slot idle and scattered holes (0xdf76) as well as all active on the combined path. Need both because the initial three weight reads use the first active row.

7a6549d897c passed 406+8 tests. In .41 h the multicast study checked 979 legacy descriptors, 29 mover signatures and nine TRISCs, and extended the host simulations to 5058 schedules, 840 omitted signals and 480 premature credits. All injections detected.

### Dec 19 11:27 UTC • Paired cold prompts

Alternating order, six pairs each way after one warm pair. Timings include the model prompt through the adapter, synchronized. Exact outputs during timing, complete state compared again at the end. 95% paired t intervals summarize within-run variation.

| Job | Device h | T4096 change | Control ms | Candidate ms | Mean saved ms | Candidate first | Candidate second | Wins |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| 1797679405 | .0400 | wave64_lag_compact_x24 | 423.727 | 420.133 | 3.594 ± 1.321 | 2.935 | 4.254 | 12/12 |
| 1797679550 | .0253 | front_peer | 424.486 | 404.952 | 19.534 ± 1.584 | 20.637 | 18.431 | 12/12 |

Stage sums for GDP 119.931→115.661 ms and experts 216.166→193.362 ms. Compare against prior expected savings 4.03 and 20.97 ms. Estimate .055 h integration and .19 h device for combined T128/4096/32768 and prefix 1048064. Budget 23.13 ms improvement at T4096 before other changes, about 5.92 s per million prompt plus .945 s for paired-page score processing with rolling skew compared with 1797675877. The 24-stripe input layout needs BF16 prompt X on the helpers. Wide X uses a different layout on W1 cores, so pair that path with wave64.

555a50223b5, 406+8 host tests. 1797679641 (.0428 h), all 35 window comparisons and seven caches exact. The deeper score lead saved 10–15 µs/layer up to P200704, cost 78 at 262144 and 1742/1749 at 811008/1044480 vs two-page lead. Projected 1.778 s slower to 1M. Keep the shorter lead.

### Dec 19 11:30 UTC • Vocabulary reader on the adapter

1797679796 (.0045 h). All 22 isolated comparisons exact. B1 controls 503.510/504.168 µs, K24 at two requests in flight 458.886, K32 single 460.802. B16 657.303/656.703→642.189 and 637.232. Floor 417.804. Expected unmarked gains .045 ms per B1 step and .020 ms per B16 step before interference with the other programs. Test both independently in each width, optionally select by row count. Inactive on BF16 stripes. Estimate .07 h integration and .15 h board. B1 control uses the 48K staggered schedule, B16 includes early routing and GDP normalization staging.

The first host suite reported one error. The adapter imported the terminal head while the fixture supplied only fake dense, expert and mixer dependencies. The import guard blocked ttnn. Extend that CPU fixture to cover the head and assert every deployed vocabulary setting.

1797679812 (.0339 h), seed 1M. KV phase plus TP packets 8.0327 ms unmarked, 70.740% of 5.6823 ms floor. Marked 8.0356, .0029 ms overhead. Matched all 31360 forward and 31360 autoregressive expert IDs against 1797646932 on both traces. Versus that control, .2403 ms saved of which .2366 in DSA. TP packets alone previously saved .0205 marked, so combined result agrees with isolated forecast .222+.0205. 1797678910 on real captures showed no speed win. Estimate .085 h to repeat the actual 1048064 prefix and carry checks from 1797675877 with only KV phase changed.

409+8 tests passed with the head fixture. First commit hook stopped when an ignored Python file under .work/proj-long10/base/prefill/__pycache__/bins disappeared during the repository-wide scan. No broken Python links remained on inspection. Keep scratch paths stable and rerun the same hook.

1797679935 (.0042 h), B1 routed precision 3 at 5/27/66 and positions 0/17/235/511, exact local and FP32 decisions in all 12. Max relative error .006149 routed output and .002507 layer output. Isolated profiled median 161.99 µs, L1 margin ≥366464. Measure the accuracy change at full sequence lengths.

2a0a886216d passed all checks after the file scan completed. Vocabulary trial queued. 1797679950 (.0317 h) T4096 half-panel expert transfers, all snapshots exact against all_late2. L5/L27 half-peer-base 7313.314/6773.143 µs. Pull and receive together saved 96.707/51.025 µs. Pulse saved 90.796/83.808. Expect 2.44 ms across the model if representative. Compare within all 28 layers (.06 h).

### SWE concurrency bounds

Estimate .07 h CPU. For 1797655417, 168347 of 214901 accounted decode steps at 9–12 active slots. B16 bypass at 12 suggests ~32 s saved over those steps. The current release candidate uses 13 workers on the larger context pool. Check remaining benefit of further specializing 12 slots. Separately price a two-token verification step. A history-only n-gram predictor can only improve latency if its fraction of successful verifications pays for the extra work. Compare against measured 2/1 and 16/8 batch ratios and count only matches usable on nonoverlapping steps. Do this before designing a kernel.

1797680065 (.0411 h), all 504 layer checks passed, B1 through B16 and T128/4096, minimum decode PCC .9999626. 1797680213 (.0269 h), idle bins and 24-page lead, all eight recorded P811008 queries reproduced. Versus 1797652907 the scan improved .109 µs/query, postprocessing .044, instrumented span .111, but the full interval increased .261 µs. No standalone gain.

History-only forecasts took .012 h plus .014 h for integration review. Look back through up to 64 occurrences of the preceding token for the longest matching suffix (1–16 tokens), most recent tie break. Draft one, advance by two only on a match. Price each attempt as B2 instead of B1 and charge nothing for proposal, rollback or waiting. In the three 128-in/128-out trials of 1797671216 (381 post-prefill steps), best minimum match length four, 47/49 attempted continuations matched. Proxy saving (47 − 49 × (9.8962/6.0954 − 1))/381 = 4.32%. All 13 single-user prompts, 407/428 on 1651 tokens, 8.49%. These prompts reuse the same 512-token source. SWE 1797655417, 2116 calls, 2035704 post-prefill tokens. At four, 222283/317255 matches, proxy saving .18% at 32K using B2/B1 10.5526/6.2474. At eight 118469/140222, 1.07%. Independent optimistic single-row projections only. Even one proposal for every user would exceed the 16-row trace at nine users. No proposed change to the server. The plugin SPEC_DECODE_CONTRACT requires consecutive verification and acceptance, forbids logit_bias and restricts min_p. Device ID verification would also lose logprobs. Keep existing API coverage and ordinary async overlap.

### GDP progress and normalization

Rechecked 1797669939 lag and X24. Earlier W2 release is hidden by ~7–10 µs of previous sends and 19–29 µs to the heartbeat. Instead issue to whichever of the two links has space while keeping independent FIFO order, persistent headers and existing barriers. Sender active ~41 µs worst rank vs 28 best. Recovering 60% of spread could permit .16 ms/layer before W1 limits it. Separately fold entry normalization and residual gains, rounding both products before the sum. Estimate .9 h design and checks, .06 h integration and .14 h board. CPU evidence includes 66 synthetic Blackhole objects with 21 unchanged controls, 1296 sender trials, 720 unmodified and 1680 opt-in rank layouts and 1216 paired-mode cases. Static standard X24 shadow and first BF16 layer audit 737280 B per worker leaving 12544 at 1M, no extra activation buffers.

ea241852e62 CPU checks 409+8 passed. GDP supplementary testing took .367 agent h of 1.05 estimated. 3670016 bitwise arithmetic checks included 22333 FMA-sensitive values. 120 complete randomized four-rank schedules, 25406400 events and 60 deliberate omissions caught. 78 synthetic Blackhole objects including 27 identical disabled pairs.

1797680311, T4096. Triple queues matched all 26 snapshots. At L5/27 the three wins in µs against 7288.555/6756.945 were 31.829/−99.179 (same), −159.260/−333.375 (ahead), 13.881/−157.880 (high). Drop all three. 1797680427 routed precision 7 vs 1797679935 precision 3. Same 12/12 selected IDs. 161.99→164.09 µs. Maximum routed error .006149→.005126 and layer .002507→.001981. 1797680440, three relay credits with idle bins and 24-page score lead, 35 exact snapshots and seven caches. All seven prefix timings improved versus one credit, projected 2.099 s at 32K–1M. Since lead alone lost 1.778 s, separate it before deployment (.04 h device).

### Prompt entry and TP exits inside the rolling DSA program

1797648181 P811008 W1 and entry 462.268 µs, W2 and TP 491.497 µs and scan 7213.142 vs 7293.907 µs overlapped. Forecast saving 4.79 s gross less 1.64 contention and .38 short prefixes, 2.77 s at 1M. Design and simulation .25 agent h vs .90 planned, integration .04 h, .05 h device estimate. Use 11 programs instead of 19, +3 MiB temporary. In scan i put entry i+1 on six spare cores and exit i−2 on the two query senders after exchange, with an extra dense-path barrier. First W1 and last W2 standalone. Two banks of eight BF16 rows per link, two fragments from three peers plus local credit, release only after DMA. 9024 rank programs, 192 cooperative skew replays (1179648 fragments, 24576 barriers and 2359296 rank tiles), 32 FIFO simulations, 15 synthetic Blackhole builds, disabled sender unchanged. Peak CB bytes 739328 scan, 735232 entry and 471040 sender. Require all existing row counts, caches, projections and both dense and sparse prefixes.

### Conversation decode headroom

Partial batches. At 13 workers the measured inactive-row bypass projects 4622.96→4593.71 s for 24 SWE orders. Even another .74 ms saved at B12 scaled by missing rows would yield 4513.57 s. GDP already skips inactive state work, active pairs need a solve, attention still has a longest query, 12 still uses two panels of eight or a tile of 16. Four dense blocks could save at most .089 ms. No dedicated B12 trace for now (.07 h estimate, .025 h investigation).

Measured workload replay (1797655417, 100 tasks, 2116 admitted calls, five terminal rejects counted separately), 16 shuffle orders, 245760 context, 983040 usable tokens, inline restore, observed service fit and .188 ms per four missing rows above eight. Wall estimates in seconds. At 13/14 workers 4592.90/4464.95 with 0/2 preempting runs. Adding 8% prompt and output gives 4998.68/5032.59 and 2/4. The vLLM watermark alone misses the first admission while TTScheduler hides active decodes, same 2/4 at 49152 tokens. Including those decodes, 49152 reserve projects 4592.86/4457.68 at recorded lengths and 4995.33/5037.92 with growth, all zero preemptions, versus 5325.55 and 6117.47 with growth and 15/16 workers. 24576 also avoided preemptions in these samples. Choose 49152 as margin against uneven growth, capping it by remaining output page demand on admitted rows so short bounded replies still fit. No changes to the scheduler outside this model. Keep 13 for growth risk until pressure tests. Estimate .09 h code, .08 h board.

3d87499e6e3, 410+8 CPU checks passed. Two follow-up speed estimates to prioritize further work once the current schedule comparisons finish. T128 routed experts 1.3 agent h, target ≥3 ms off full TTFT. B16 expert decode 1.35 agent h, target ≥.5 ms off the 19.674 ms step. Require a bound before kernel work.

1797680600 (.0386 h) full GDP, 512 limit. Fixed short/long/agent means .0018595/.0021763/.0018685 and p95 .0050993/.0050509/.0071356 pass. Tool control .0027892/.0130998 fails p95 despite 128/128 top-1. Stagger-0 truncated to 512 of 514 .20687/.84898. No tool-reply, not a six-case validation. 1797680740 (.0411 h) BF16 head, six full spans, strict check failed. Short KL .0011882/.0035349, 98.870%, long .0019914/.0042835 98.548%, agent .0022346/.0080225 99.023% pass. Control .0050070/.0265888 98.438% fails, reply .0019498/.0095315 98.333% passes, stagger-0 .2402494/1.4812604 89.300% fails. Keep investigating.

0941429e85e passed 414+8 CPU checks. Reserve logic .046 h host vs .09 estimated. 1797680888, .1325 h device. All 45 stagger, solo and replay records, 76202 output IDs exact vs 1797653528, including 53792 cache hits. 138127 prompt tokens computed, 44 saved snapshots, none skipped, peak 16, 0/49144 host decode and 0/45 host first tokens. Sum of request intervals (overlap included) 789.726→785.381 s. This confirms the prefix-inline path, before adding admission headroom. Both precision diagnostics still count as failures.

### Longer relay queues in existing decode scratch

At P811008 on 1797679166 the 8.423 µs/query mesh index comprises 1.467 direct, 5.872 shared and 1.084 overhead (parts and total independently averaged). HiFi4 32×32×128 floor ~256 cycles per page for Q8 × four heads, 1.57 µs/query shared before screening. Repriced the chain event model on 1024 proxy queries (eight layers, 32 total timing and hit scenarios per tile cost). At 390/504/695 cycles per page the shared interval projections for five single-block credits are 4.251/4.233/4.916 µs, three credits of two blocks 4.228/4.217/4.913, two credits of three 4.260/4.247/4.932, five credits of three 4.044/4.040/4.837. The compact six-block variant saved at most .023 in these means. Drop it. Full projected gain .08–.21 µs at 811K, roughly .4–1.0 s for 32K to 1M with linear scaling, prior paired 2.099 s included a different score lead.

1797675877 minimum free 749824 B with all decode bindings, 256 B worst margin across the prefill traces, 10496 B on the 739328 B index scan. Adding 131072 B CB20 for the deeper rings cannot fit. Instead map 15×8192 bytes per core in the 80 BF16 page sharded workspace that passes immutable weights between adjacent programs in decode. A decode trace and a 512-row scan use separate invocations on the same ordered queue. No weight staging survives the final head. The pilot and suffix stay in the original allocation. All payload publication fences, peer notifications, credit intervals, table refresh, final read barriers and arithmetic stay unchanged. Estimated .12 h design, .12 h integration and .15 h device. Initial model and source investigation .074 h.

1797681366 (.0166 h) T2048 expert trial, all 20 layer/variant snapshots exact. L5 and L27 control 5484.340/5465.154 µs, medium_lead 4496.952/4128.384. Project 32.54 ms less over 28 blocks. Verify integrated traces including replica, gate and stream controls. Estimate .075 h board. 414+8 tests on preceding commit.

047b04a70ae 414+8 passed, 160 CPU program descriptor comparisons using the model's shim stubs. Integrated workspace at CB58, 122880 of 163840 B on 102 readers and loaders per rank. Unchanged static CBs and semaphore sets. Integration and review .049 h vs .12 estimated. Device test queued.

1797681427 (.0126 h), 7680-entry extended scan verified 30 windows plus six caches with no layout change to KV. P0/28672/32768/81920/196608/241664 took 10.829/23.530/25.460/29.869/37.844/38.879 ms per 4096 rows. Full-pool HTTP comparison with 1797672700 queued.

1797681472 (.0297 h), eight-slot chain, 8/8 exact head and ordered-ID captures. At P811008 compared to 1797671809 the shared phase increased 5.523→13.579 µs/query, mesh index 8.444→16.483, host 13.887→20.587. Loader data over 48 streams show why. The feeder fell from .861 to .022 and payload 1.894→1.099, but waiting on the first reader's credits rose 1.657→11.451 µs/query. Reader issue cost including blocking rose 4.244→11.888. Drop the long chain. Keep the queued shorter version as a comparison against the original two-page score lead.

1797681580 (.0436 h). Fused-window selector compared to local with rank window and skew. Exact at 35 row sets and seven caches. Losses at all seven prefixes, 476–1382 µs/layer. Projected loss 1.609 s. Drop this option. Reporting while the last prefix was still running correctly failed for missing timing, then passed after exit.

Single-chunk scheduling .022 h of .05. Simulate B16 T4096, 127 remaining steps, .397 s prompt and measured 6.10/9.9/12.28/15.93/19.68 ms by bucket. The two groups of eight project 4.528 s mean TTFT, 3.389 s mean generation time and 10.659 s wall. Annealed insertion counts under constraints on last-start, active and wall time found 4.478/3.389/10.602 at best. Bound seen ~1.1% TTFT, .5% wall, no meaningful generation gain. Keep uniform within-group steps instead of tuning this queue to one length.

### Distributed expert terms and concurrent shared reads

Observed 1797666975 and 1797668425. W2 readers consume 24×20480 B on one hot source per row (11.38 µs injection at 43.2 GB/s). Rotate storage across 10 of 16 lanes by term and release whole or half rows, still consume in original order. Event model on 1120 feedback layer rows in 1797677696 estimated 5–9 µs/layer net, .14–.25 ms per decode. Also move shared W2 and/or expansion reads to idle BRISCs after X. Current split 20.45 MB NoC1 and 4.72 MB NoC0 before routed reads. Possible ~12 µs/layer more against 53 µs floor at 475 GB/s. 1.35 agent h estimate design, .04 h integration, .12 h board. 21384 synthetic programs, 702720 or 702848 B static, 64 Blackhole object builds with 10 identical controls, 15 invalid CLI cases rejected. ASan/UBSan simulations of 256 producer schedules, 4096 masks, 2359296 notifications and 264145920 stripes. Require exact rank outputs, routing, token IDs and full-step gain.

326c9d7203d 415+8 passed. Isolated B16 weight and activation moves queued with an all-model paired comparison conditional on success. 1797681737 (.0028 h), synthetic resident four-head index scan A/B/C/B/A with all query low bits zero. HiFi4/3/2/3/4 682.20/609.35/535.17/609.63/688.07 cycles per page and 4.106/3.667/3.221/3.669/4.141 µs/query projected P811008. Packets exact on all four ranks on these common products, relative error .000324. No change to real scores. The actual query LSB matters for the selected set (EXPERIMENTS_05.md 05:43), and twin PACK at full fidelity already measured 386.46 cycles.

1797681748 .0495 h with --prompt-precision compute, BF16 residual storage. Restored and cold logits match on all six. Short/32768/agent mean KL .0014376/.0024084/.0021266, p95 .0043490/.0063975/.0086713, top-1 99.435/98.340/98.438%. Tool reply .0019856/.0092297 and 98.056% passes. Strict report failed tool-control (.0044472/.0218244, 96.875%) and clipped history (.2215366/.8627177, 89.689%). Insufficient as a fix.

### Keep T128 latent and products on chip

Initial bound 1797673660. 30.472 ms expert total and 172 repeated groups, perfect reuse alone <.55 ms. 431→475 GB/s alone ~1.90 ms. Need to recover ≥39.5 µs/layer beyond that for 3 ms. Model predicts 3.23 ms at 55 µs startup saving and 470 GB/s, 1.98 at 40 and 450. Retain packed latent rows on the W2 workers in CB28, send ordered products directly to eight sum workers through CB1. Saves 3.93 MB/chip and 10240 DRAM writes. Trim live activation faces (113.8→77 MB with original packet count or 41.5 MB with 1.88× packets). Keep old schedule assumptions for all controls. Design budget 1.3 agent h, .05 integration and .11 board. CPU 76 synthetic data movement objects, 208+1018 legacy snapshots unchanged, seven groups of 47 schedules, four negative probes. 743808 B per marked worker at peak.

e16ef97935b passed 416+8 tests. T128 latent path trial queued. 1797681927 (.0197 h), original 1M profile T4096 prompt .435887 s, 18.265% FPU, single sample. B1 trace allocated 58400768 B of 96010240 B, DRAM free 482220032 B per rank. T512 dense layout 11, 17 static CBs, high water 749568 B, minimum remaining L1 320 B. The 149 KiB kernel ring is unchanged.

1797681998 (.0056 h) L2 marked GDP at T4096, mode 59957577149168189435, 3914.112 µs, 737280 B static. All five comparisons exact, 9437184 native shadow entries identical. FP32 normalized/update/residual relative deviations .002356/.004972/.002357. Rank 2 last entry W1 scan W2 output at 3377.9/3433.4/3516.4/3641.0/3723.6 µs. 1797682019 (.0072 h) layer 5 T384, implicit first and spare KV. Eight out of eight exact outputs and IDs. P11904/11905/16384/19584/19585/24576/32384/32385 took 1.043/0.983/1.191/1.238/1.257/1.305/1.555/2.823 ms including readback. Crossing 32768 cost 1.268 ms in this path.

### Reuse the address of dense W2 output storage

The dense W2 input is always read remotely. On those 32 workers, CB52 is only a base address for 32 W1 workers, but reserves 3 × 16 BF16 tiles alongside six output tiles in CB16. Alias the six output tiles with an independent CB52 pointer before allocating weights on the two grids. The 32 helpers and 32 W1 workers still have 3 × 16 tiles. All three regions start at the same address. Peak total then falls from (288 + 24 + 48 + 6) × 2048 to (288 + 24 + 48) × 2048 = 737280 B (12288 B saved). DSA at 739328 B then sets the expected whole-model peak. No expected speed change. Estimate .04 h integration and .05 h validation. Test both packet schedules, including trace replay and ordered comparisons at all four dense layers.

The first CPU validation of the flag stopped before any device job. The generic option forwarder emits --no-dense-alias for an explicit false, which store_true did not parse (119 test errors including a dependent mock). Use BooleanOptionalAction with the same default behavior as the other switches and test both spellings.

### Sequential long teacher replay progress

The 1797682045 restored and cold 33,811-token agent teacher matched (512 scored, KL .002291/.008177). The independent token-at-a-time history then made no visible progress for 200 s and hit the idle watchdog at 12:12:19, SIGKILL 12:12:28 and automatic QB2 reset. No replay comparison from this attempt (.084 h). At 6.25 ms × 34k, over 212 s of silent work is expected even before readback. Print progress after each completed 1,024 actual replay tokens to distinguish lack of logging from a stall. Keep both watchdogs, observations and bitwise checks unchanged. Estimate .025 h engineering + .10 h board. The preceding dense alias candidate passed 417 + 8 CPU tests and is queued for exactness and capacity checks.

1797682451, .0039 h, resumed after automatic reset at 12:14:11 UTC. Existing direct and compact T384 forced ties checked against full selection, every ID and output head equal. 3be516c1b98 passed 417 + 8 CPU tests. Replay progress implementation and validation .027 h, requeued.

### Direct parallel selection through 49,152

Estimate .22 agent h, .03 board h. 1797682019 one-token crossing of 32768 costs 1.268 ms/window. Four ranks compute in parallel, an affected full 4096 prompt has 10 T384 windows per DSA layer. SWE100 1797655417 steps.jsonl has 465 prefill steps ending in (32768,49152], 955365 tokens, 190.63 s. With 8 such windows per 4096, proportional to these tokens alone, reclaiming 1 ms/window would save about 1.87 s per DSA layer across the run. Check measured gain vs control including unaligned crossings before deciding. No promise of gains near 1M, or on the standard <=32K sweep.

Reuse the dormant 160 KiB decode buffer (CB58), store a 96 KiB list of 16-bit tie positions plus the fourth raw 48 KiB row. SORT retains two rows, SUMS above the 8 KiB IQ at +16 KiB stores the third before the release barrier and IDS publication. CUTOFF holds original histograms, the full 192 KiB score vector and four histogram copies. No change to ranking, stable handling, synchronization or the number of static L1 pages. Restrict to full four-row groups on 384-row windows with four-way scatter. Partial groups above the old boundary retain compaction. CPU .work/wide12/host.py checks the extra alias, same static CBs, semaphore descriptors and defines on 120 mocked launches plus row, scratch and transfer bounds at 16,384 lengths.

Wide direct design and mocked validation .041 lead h, commit tests 417 + 8. First patch check for the independent rank trial incorrectly prepended model directory twice, fixed working directory and verified both patches from repository root.

1797682466 .0283 board h, P811008, exact all eight captures. Rank window with pilot lanes, pool and band cutoff against 1797679166. Direct part 1.467→1.110 µs/query, scan 7.350→7.078. Complete index instead rose 8.423→8.592 and complete attention host 12.574→13.020. Reject combination.

1797682568 .0344 board h, rolling 16 with fused window, rank, source order and relay skew. Exact at 28 row counts and four KV caches. Savings 2992/1344/2520/3015 µs per layer at P32768/262144/811008/1044480, estimate 4.328 s on that interval. Values compare with the same selector and table. Test the edge gains separately. The slower fused-window selector from 1797681580 remains excluded from release.

### Parallel expert selection at B16 and packet lengths for T128

Independent CPU development for the B16 split .40 agent h within a 1.35 h estimate, integration .025 h, device .1 h estimated. In 1797666975 start 3 L5/66 gate done 55.44/55.75 µs, latent 66.72/66.61, join 72.93/73.16. Even halving 17.5 µs after gate exposes only ~6.4 µs × 28 = .179 ms before overlap and synchronization. Divide 512 scored IDs across two movers, then stably merge the local tens. Preserve complete sigmoid and Q25 bias, tie by global ID. 15,552 descriptors, 40 kernel objects with 8 byte-identical controls, 110 recorded sigmoid rows and 98,304 adversarial/synthetic rows, 38,032 tied boundaries, 18,895,488 record words exact under sanitizers. Compare masks 0 and 9, repeat control and check full route feedback.

T128 extra .3–.5 agent h planned and .02 h board. At 15 groups of separation the actual planner captures 155 of 172 available repeats on 28 short FP32 routes, saving 213.3 MB/chip of weight reads. Gross .305–.493 ms bound across all 28 before planning. Also split the 21 × 4096 B payload into 2/4/8/16 KiB packets and test lane assignment. 806 sanitized plans, 12 delayed weight reader paths, three 56-actor transfers with four signal faults per case, 64 offline Blackhole DM builds, 226 T128 and 1018 T4096 prior layouts checked. Device comparisons keep the full tensor checks.

### B1 index and recurrent reduction measurements

1797682693 .0036 h is **B1** wide shared at positions 0/17/235/511, fast dual stripe unpack 3. 75/75 same comparisons, L5/27/66 162.045/162.294/162.019 µs. Retain as a precision option pending fixed teachers. 1797682706 .0042 h two-port GDP gains. At L70/36/7 without replicas 67.146/67.201/67.260 and with replicas 64.207/63.777/64.005 µs. Bitwise control snapshots passed in all 24 cases. Both timed variants have the parallel reduction, so these differences measure replicas only. The isolated floor for the helper's TP/residual bytes is .5215 µs vs 4.3253 µs measured serial stage on 1797674242. No more than .122 ms/step possible from the 32 layers. Check no helper vs one and two ports, then tune offset with the identical routed outputs.

1797682721 .0042 h. Concurrent B1 key/query index reads L5, VC0. Checked all ordered IDs and KV writes for each mode. At C32768 serial 130.774 µs, overlapping 16 KiB packets 116.078 and 4 KiB with 0/32/64 early W2 tiles 117.164/116.284/116.513. At C2048 102.418→93.414, 93.821/93.808/93.999. At C2047 93.103→92.331, 92.944/92.500/93.376. Upper estimate .118 ms across eight DSA layers at C32768. Test complete uninstrumented sampled step with the expert reads live. Allow .08 h for two six-way integrated probes plus .02 h analysis.

8946b8e5d36. Expert schedule integration .037 h, 418 + 8 CPU checks. Both isolated comparisons and their dependent full replays are queued. 1797682737, .0364 board h, combined standard optimizations on the conversation pool with inline restores and wave64. All 1408 restored and cold logit vectors equal accepted 1797653163. On scored positions short n354 mean/p95 KL .001265/.003938, top-1 98.87%. C32768 n482 .002027/.004116, 98.13%. Agent n512 .002291/.008177, 99.02%. Lowest measured L1 margin 28,032 B. Aggregate checks pass. Agent 33920–34047 mean .003271, p95 .009437, 97.66% remains the highest mean of its full buckets.

1797682868 .0467 h. The report script rejected the incomplete run while the last timing was still in flight. Completed with 35 exact row checks plus seven caches. Compared with MATH blend the alternative lost 1689/2324 µs on P811008/1044480, estimated loss 1.6385 s at 1M. Retain MATH blend.

### Standard worker allocation during seeded decode

Estimated .07 lead h and .10 board h. No kernel change or predicted speedup. Existing decode-one sizes the worker for one request, standard decode sizes the worker for sixteen but shrinks both page tables and DRAM to the measured length plus step and padding allowance. New pool-b1 and pool-b16 retain an active batch of 1 or 16 with the standard sixteen-way placement, GDP state slots, 589312 usable KV tokens plus 16 page guards, width 2304 and server weights. Enforce both context and physical page limits. Use these for the primary single and multi-user decode numbers upon validation. Existing comparisons and aux replays remain available. Seeding the additional physical rows changes random draws for subsequent layers. Do not use a different arena size as an exact-ID control. The within-run instrumented and plain variants share identical cache contents. HTTP remains the measure of time under scheduling, including the other traced batch buckets.

7cffc7d200e. Full-pool harness changes took .048 h through validation. 419 + 8 CPU tests passed. C4 pool probes queued. For long-index throughput, independent CPU kernel study started 12:28 UTC, estimate 1.5–2.5 h. Target the largest remaining synchronized stage, 155.37 s DSA vs 8.95 s of useful math on 1797633366. Retain exact ordering.

### Results through 12:26 UTC

- 1797683037 .0047 board h. Pack rounding both paths on L0,32,70. All normalized, projected and convolution history values matched across B1, B16, T512. B16 vs B1 matched later fields too. The chunked recurrence still differs from sequential. T512 state relative deviations .000324/.000293/.000322 vs B1 and residual .002538/.001393/.001306. T512 residual vs FP32 .003025/.002529/.002407, B1 .002966/.002523/.002377. Rounding alone leaves those differences.
- 1797683054 .0031 h. Four groups each, exact sampler token and position checks. Score-first with page rotation and 64-value region on B1/B4/B8 short 21.104/37.459/65.917 → 18.214/28.181/46.836 µs and agent 19.155/35.053/56.163 → 16.055/25.245/40.797 against .512/2.048/4.096 floors. Region 128 faster on prior B16 trials. Compare both via integrated trace, penalties and eager checks, .13 h estimated.
- 1797683066 .0081 and 1797683111 .0053 h. The whole-network comparison parser found no records on the two isolated layers. Read the fused prompt timings associated with verified snapshots. All 22 + 24 snapshots exact. Dot-five-all 1545.132/926.814 µs L5/27, local-split 1503.629/892.325. Switching W1 gate placement loses over 49 µs on both. Second trial 1542.625/926.249, split-rows56 1501.776/889.160 and split-rows32 1502.928/888.262. Estimated 1.06 ms across all 28, compare both and local delivery via adapter. Achievable lead is smaller if the expert counts at those other layers are lower.
- 1797683095 .0017 and 1797683102 .0025 h. Dense L1/3/69/71. Wide hidden 94.841/94.973/94.825/94.836 µs, traced outputs pass. Wider TP separately 99.937/100.122/100.104/99.994 µs, traced outputs pass. Compare with the original only at equal precision budgets.

### Independent CPU precision follow-up

3.99 agent h total for accuracy_root5 including 2.35 h of 2.5 estimated for extension. Reconstructed 134217728 agent logits bitwise at 33811 and read back 40 layer files. Matched tool-control and reply gate in 17/44 common cases and every scored bucket in seven. Inverse widening GDP alone in the ideal model .001929/.007851 and .001176/.005623 respectively. Four-rank projection simulation (exact checkpoint, FP32 residual and output head, ten-bit normalized input, binary16 W1 and rank results, BF16 beta/decay) .001846/.008930/98.44% and .001163/.005653/98.61%, vs .003816/.019295 and .001236/.006754 at seven-bit cuts. Do not infer measured TT behavior from the surrogate. Paired DSA trial corrected for CPU GEMM grouping differences on the common prefix. No prompt state, ID or weight drift after sharing. Scaled half DSA TP only improves 720 reply .001820/.008990 → .001682/.007817 but fails to generalize to the other histories. Leave off. On stagger-0 even ideal 15-fraction-bit non-router projections had 403 continuation routing changes, .008745/.007278. At 18 bits all routes match and 512 mean/p95 KL 5.76e−10/1.86e−9, 100%. This is diagnostic, the repetitive history remains outside bounds.

1797683131 .0689 board h. Extended C245248 482 scored of 512, mean KL .00261485 p95 .00846644 top-1 97.303%, cold and restored equal. Remapped through all lanes of B2/4/8/9/16 active, 2560/2560 complete logit vectors bitwise equal to solo at positions 245248 through 245759. BF16 pool (983552 total slots), B16 trace allocated 86679552 B, 25321472 free, 730716160 DRAM free/chip. This validates the original extended settings. The combined extended candidate has a separate test.

### Start B16 expert reads using first selector result

CPU design and verification .64 agent h within 1.35 h for this stream, .03 h integration and .12 h board estimated. First eight users receive gate results on completion of tile 1. Selector 0 sends its top three IDs in one 32-bit atomic. After both gate tiles drain, prefetch the first three cold experts into the high cache slots while waiting for the remaining selectors and latent join. No early credit to compute. One cold read of expert 0 on inactive row 0. At most 8.1 µs DRAM for three reads, expected 3–6 µs per layer or .084–.168 ms per active B16 step. Test normal and tagged with ordinary and bisected selection. 48 offline BH objects including 12 byte-identical control pairs. 6912 descriptor programs. All 65536 masks, 2240 recorded routes, 65536 randomized coordinator schedules. Identical 32,532,480 credits, 54,062,146 ordered requests and 98,414 ranking inputs. No added CBs or semaphores.

334d88e02d4. Lead implementation and related CPU probes .77 agent h for all four B16 candidates vs 1.35 estimated. Integration .033 lead h through 420+8 checks. A subsequent audit found an inadmissible combination if transfer bit 8 were enabled manually with untiled tails and no split expansion. 24 CB5 pages cannot accommodate 72 posted pages in that configuration, which would stall. Add a pre-launch assertion. All scheduled probe descriptors use tiled output.

1797683379 .0442 board h. Compared output bytes on every rank for all 28 expert layers, T4096. Two front_peer totals 193.152/192.684 ms. Tiler_single 192.429, paired mean saving extrapolated over these 28 layers .488 ± 1.063 ms (descriptive 95% t interval across layers, not independent prompt trials), 16 wins. Tiler_pair 192.907, up2 192.991, far 193.026, ahead 194.476, full 202.581. Retain front_peer pending end-to-end data.

1797683538 .0022 h. Unmodified IEEE half arithmetic probe failed the original strict equality assertions. All four chips agreed. Of 8192 ordinary values, 64 BF16 and 343 native half pack differences vs torch round-to-nearest-even. Replaying the same seeded operands on CPU, adding half an ulp then truncating reproduces both counts and relative norms .00018337629/.00004809464. With torch-packed IEEE half operands, truncating the first input from ten to nine fraction bits reproduces 3336 convolution differences and .00025375769 relative norm. Explicitly overriding pack source with Float16_b is wrong (7973 mismatches, .999036 relative). Subnormal sweep native lost all 7168 nonzero values below the smallest normal. Keep all checks, including original unmodified mode. Probe two new implementations with SFPU nearest-even before pack. Reverse operand order so the BF16-derived tap occupies the shorter input or use SFPU multiply directly. Estimate .10 lead h and .012 h device. Do not promote either without normal-case exactness and model qualification. Subnormal flushing needs separate analysis. Offline compiler .work/half12/bh built all 27 TRISC objects using the device job's CB formats.

1797683547, full GDP BF16 W1 with scaled TP, L0/34/70 98.078/98.066/98.074 µs, checked compact snapshots. 1797683556 B16 C245759 return modes 0/7/15 at L5 took 1039.519/1027.726/1023.541 µs. KV and index writes verified on 16 lanes. 1797683601 early QK 2 without/with replicas L70 68.868/62.521, L36 68.723/62.457 and L7 68.756/62.574 µs. 1797683612 three-slot chain P811008 exact heads and rank-local IDs, shared scan 9.585 µs vs 5.523 in 1797671809 and 13.579 on eight-slot chain. Host 15.941 vs 13.887. Discard.

1797683699 .0203 h marked sparse expert wave launch C32768. Baseline 6.2431/6.2441 ms. Original32 6.2020, column24/32/40/48 6.1875/6.1884/6.1867/6.1788 ms. Best 75.585% of 4.6702 ms DRAM bound. 8400 expert IDs identical in each feedback and forward comparison. Allow .03 h for unmarked repeat.

8124ffa260d 420 + 8 CPU checks. Midpoint correction probes took .086 h through hooks. 1797683773 .0164 h first paired_late_unmarked replay failed loading a recorded route path with the checkout prepended twice. That reference also had 30 steps against 112 requested. Correct to the accepted 112-step trajectory 1797674242/unmarked. Found another pair (index_lead_unmarked and parallel_gains_unmarked) still queued with 50 steps against 30. With the system Python's pidfd support (absent in python_env), verified my waiting command and its shell, PID, ownership, exact command, pending lock at queue position >30 and no device child. Retired only that unstarted pair before lock acquisition, scheduled 112 steps with the same accepted reference. Preflight both trajectories across all measured contexts by path and dimensions before mesh allocation. All eight queued comparisons with saved reference routes passed this preflight at 12:39:37. Original exact per-step checks remain mandatory. Estimate .02 h implementation and .08 device h. Two rotated sampler region 128 checks were queued via separate command lists. Treat the second as a repeat.

### Balance expert transfer traffic on the two networks

B16 lane variant estimated 8.6 µs/layer for 385→450 GB/s when a projection streams alone, falling to 2.9 µs at 2% aggregate loss. Move one W1/W2 stripe pair per bank across physical NoCs, and optionally reverse odd banks, retaining 768 tiles total in both directions. Same compiled programs with new disjoint placements. Validated 6912 synthetic rank descriptors, 24 layouts, 19 invalid inputs. Included in the .77 agent h noted above. Estimate .12 board h.

T128 pulse study estimated .3–.5 agent h and .04 board h. Keep first gate reads on the original route and move only nongate traffic on the busiest banks. Target 9.7→9.0 µs per group or 1.49 ms across 28 layers at 76 groups. Also test earlier eight-row release and exact routing shortcut. 72 offline DM builds, 244 prior short and 1018 long layouts unchanged. 806 plans ×4, 122880 exact Q25 rows, 188 complete transfers between 56 actors, 8144 delayed pulls and 48 intentional missing signals verified.

### Candidate C4 through HTTP and cold prompt controls

1797683832 (.0571 h) on 334d88e02d with the full standard pool, front_peer, dot-five-all, staggered input, dense depth 18, folded route reads, packed mixed prompts, tiled up, join first, finish burst, cold finish and cohort decode. 93/93 returned strings match 1797647996 for the same prompts and seeds. That earlier checkpoint did not retain token IDs. The table reports means across all repeats. Zero of 4346 timed steps sampled on host. Earlier medians for B16 T128 were 276.011 ms and 55.96 t/s/user. B1 T128 mean improves by 6.77 t/s and 2.145 ms. B16 T32768 users see 160.12 t/s after admission because requests complete mostly one at a time. Time to first token and wall throughput still reflect queueing. B1 prompt unions are replays from 1797625205 checked by input digest and recomputed from recorded traces, so the earliest two TTFT floors are estimates for this candidate.

### HTTP job 1797683832-334d88e02d

| Users | Input | Output | Runs | TTFT ms | Floor ms | Share | Step ms | DRAM ms | Share | Tokens/s/user | Total decode/s | Output/s incl. TTFT | Host steps | Host first tokens |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 128 | 3 | 48.186 | 25.945 | 53.84% | 5.8882 | 4.5084 | 76.57% | 169.831 | 169.831 | 160.788 | 0/381 | 0/3 |
| 1 | 2048 | 128 | 3 | 258.216 | 44.088 | 17.07% | 6.0927 | 4.5473 | 74.64% | 164.130 | 164.130 | 124.022 | 0/381 | 0/3 |
| 1 | 4096 | 128 | 3 | 395.464 | 84.171 | 21.28% | 6.0976 | 4.5555 | 74.71% | 163.998 | 163.998 | 109.405 | 0/381 | 0/3 |
| 1 | 8192 | 128 | 3 | 802.562 | 164.506 | 20.50% | 6.1156 | 4.5719 | 74.76% | 163.517 | 163.517 | 81.047 | 0/381 | 0/3 |
| 1 | 32768 | 128 | 1 | 3452.857 | 651.260 | 18.86% | 6.1709 | 4.6702 | 75.68% | 162.052 | 162.052 | 30.212 | 0/127 | 0/1 |
| 16 | 128 | 128 | 3 | 274.858 | 20.265 | 7.37% | 17.8975 | 12.3560 | 69.04% | 55.874 | 893.621 | 803.466 | 0/381 | 0/48 |
| 16 | 4096 | 128 | 1 | 4560.902 | 676.002 | 14.82% | 26.9918 | 8.4529 | 31.32% | 37.048 | 196.747 | 190.533 | 0/282 | 0/16 |
| 16 | 32768 | 128 | 1 | 35330.023 | 5494.865 | 15.55% | 6.2454 | 4.6705 | 74.78% | 160.117 | 31.569 | 30.143 | 0/2032 | 0/16 |

T128 expert unions across layers were 6680, 6449, 6480.
The 128/128 point meets **COMPLETE**, with 90.29% of the BF16 decode ceiling (188.095 tokens/s) and 0.567× its TTFT ceiling (84.993 ms).
T2048 expert unions across layers were 11448, 11465, 11542.
Batched TTFT uses a relaxed FPU bound for mean completion, single-prompt work times (users + 1)/2 less mean arrival skew, with a minimum of one prompt. Batched DRAM time weights measured step floors by active users in 1797683832-334d88e02d.
Preemptions 0, recomputed prompt tokens 0.


1797684038 (.0233 h) front_mix16 and tail16-third control, standard 16-user pool. Cold T128/4096/32768 .044637/.408389/3.578904 s, 5.48/19.49/18.07% FPU. Last 4096 rows with 28672 cached took .471968 s. 1797684123 (.0023 h) wide GDP decode input, L0/34/70 each passed four positions 0/17/235/511 with zero differing bytes against compact, 92.345/92.272/92.390 µs.

Column waves launcher (.04 h estimate, .021 h implementation) exposes 24/32/40/48 first-wave pages only with the tested 48k sparse delay. Upper estimate .065 ms from marked trial. Still off until the unmarked comparison and integrated checks.

T128 planes experiment after pulse (.35 agent h estimated, .05 board h). Move selected low-plane expert traffic from weight workers to activation workers after the initial five groups. Estimated 0–1.3 ms at 460 GB/s. 75 offline builds, 262 short and 1018 long snapshots, 953 worker bodies and 2016 mappings preserved. 112 actors, 47 plans and five dropped signals per candidate tested the new handoff.

### Native exponent history with corrected projection rounding

423 + 8 CPU checks on a36d1a3625f. Reuse the 10-fraction-bit SFPU nearest-even operation on each active W1 destination tile before binary16 packing. Swap convolution operands, retaining ten significant fraction bits of the W1 signal while multiplying by an exact BF16 tap. Checkpoint bounds and exponent rescaling unchanged. No weight, tensor or packet growth. Expected precision gain conditional on the normal probe in both directions. Tiny binary16 inputs can still flush, so the model also needs direct validation. Expect an added 32 vectors per projection tile, about 0.15–0.30 µs per tile at 6–12 instructions per vector and 1.35 GHz, roughly 20–50 µs across 32 GDP layers at 4–5 W1 tiles apiece in decode before overlap. Estimate .12 h CPU. 72 Blackhole builds passed in 24 pack/math/unpack triplets, including cached, unpaired, short, B1, B16 and the paired history reader. Off by default.

1797684131 (.0247 h) twin-pack on recorded 811008, eight layers, all heads and rank-local IDs exact versus single-sender full selection. 6.9617 ms per 512 rows including index readback. Mesh last index arrivals 4.502–5.391 ms dominate. 1797684248 (.0386 h), paired direct rank windows T4096 split at 512, 35 exact update, residual and normalized comparisons across seven prefixes 32768–1044480. Continue long-window checks.

1797684220 (.0076 h) B16 sender releases L70 and L36 with exact controls and unchanged inactive lanes. Staging (2) 100.103/100.119 µs vs 101.322/101.543 before and 101.693/101.469 after. Direct (1) 100.972/101.113, gather (3) 100.492/100.698. Push (4) 110.481/110.523 and replicate (5) 114.175/114.595 lose. Projected .045 ms gain per step, test unmarked against the 40-step route snapshot.

### Standard B1 overlap and prompt controls

fd287a2b029, 423+8 CPU passed. History rounding implementation took .060 h through commit. Trial conditional on the strict native controls. The later comparison of 1797683832 with the prior ID-retaining 1797678111 matched 11904/11904 sampled tokens over 93 requests. The planned expert study for 4096-row chunks targets another 10 ms over 193 ms against 42.71 ms useful matmul floor, 2.4 agent h estimated.

1797684387 (.0397 h) 173 KiB configuration ring costs .0204 ms in unmarked sampled B1 at 32768, 6.2678 vs 6.2474 ms. At 4096 costs .0174 ms, 6.1128 vs 6.0954. Marked 6.2642/6.1116. All 31360 routes in each forward and feedback trial matched the respective inputs from 1797674242. GDP and DSA totals at 32768 1.870/1.083 ms, MoE 2.400 ms vs 2.385 previously. Keep 149 KiB.

Bring the sparse index lead into automatic dispatch for standard BF16 capacity only. Exposure estimate .118 ms using L5. Keep benchmark overrides strict, suppress lookahead for B2–B16 sharing the same module as B1, and test interactions with the 48-page two-wave expert transfer. Integration estimate .066 h. 63 CLI tests passed. An initial unittest invocation used the package-local report module prefix and failed import before tests, then used the standalone unittest module.

1797684531 (.005 h) GDP depth-eight short W1. L0 control 391.429/391.585 µs, prep 377.353, compact 368.541, fold 365.935, lag 366.029. L2 357.455/356.677, 317.283, 311.867, 310.008, 310.372. Five tensors identical across the 12 snapshots. Projected .0256 + 31×.0471 = 1.49 ms T128 saving from fold before any contention.

5015c0ec29b, 424 + 8 CPU checks. Integration .061 h. 1797684549 (.0322 h) multicast at T4096. All 28 snapshots matched exactly on L5 and L27. Controls bracket 7272–7310 / 6738 µs. Placement alone 7690/7025 or 7770/7072. Moving activation traffic to multicast increases time to 8030–8282 / 7812–8248 µs. Drop.

1797684666 (.0078 h) T128 folded recurrence, 81 dynamic windows on L0/2/70, all three state, history, live update and output comparisons exact, including count zero and changes of physical bucket. 1797684694 (.0314 h) standard mixed T128 dot-five-all, T4096 front_peer plus wave64_lag_compact_x24. Cold median 43.612/387.427/3413.816 ms, FPU 5.61/20.55/18.94%. Synchronized T128 measured GDP/attention/experts 13.407/3.184/31.955 ms. At T4096 115.889/65.130/192.485 ms. At T32768 933.057/838.355/1553.249 ms. Suffix 4096 at 28672 453.214 ms. The change from 1797684038 is −1.025/−20.962/−165.087 ms. The two TTFT speedups should not be added to that of 1797683832, which already has the expert schedules.

Dense causal attention investigation .025 h vs .05 h. Window groups of eight already fill 32 rows with four heads, and the key/value loads span the active prefix. Halving the group would double KV bytes per window with unchanged causal length and worker-pair critical path. Even eliminating 512 local 32-byte transposition reads at an estimated 10 cycles/issue and 43.2 GB/s delivery would yield at most ~.17 ms on the first five dense windows over eight layers. Focus on expert and GDP throughput.

1797684808 (.0056 h), routed precision 3 at B2/4/8/16, fp32 checks passed for L5/27/66, isolated smallest CB margin 67136 B. B16 times 602.552/494.975/490.418 µs. Need session accuracy.

### Prompt plane ownership

T128 carry experiment .35 agent h estimate, .050 device h. No numerical change. During steady state, the high plane accounts for 64.3% of the payload (60.1% including fixed startup). Move those packets to NoC1 after five groups. Compare with low planes, four KiB bursts and five-slot reuse with exact rank selection. Same 0–1.3 ms envelope as planes. All 20 options passed 112-actor simulation with 47 plans and five dropped-signal controls each. 165 synthetic offline builds, 392 bindings, 4480 worker maps, 1018 prior long and 280 short layouts passed.

### Resident index queries at long prefixes

f8fa8020760 passed 424 + 8 CPU tests. Resident-four integration estimate .05 h plus .1 h for recorded captures. At P811008, score each key page against four adjacent resident query groups on a single reader. Keep the existing six-shard mapping and all pilot and suffix boundaries. Over eight pages, each lane takes two key pages and sends three other groups their scores. Per page the key pulls fall from 8192 to 2048 B and the score incurs 1536 B remote + 512 B local transfers. At 43.2 GB/s each port needs at least 64 cycles. The model with loaders costing 560 cycles/page estimates 4.3–4.6 µs per query against 5.5–6.0 observed, or 4–7 s off 1M above P524288. The earlier 740-cycle loader could consume all of the improvement.

CPU study began 12:28:31 UTC with 1.5–2.5 agent h planned, .44 elapsed through first validation. Checked all starts 524288–1049088 on 96 workers by four TP ranks and three layouts. Cross-built five enabled and two disabled versions on both data movement and three compute processors. Disabled objects identical. 1080 synthetic layouts, 144 rolling assignments and 56265219 ordered synthetic score and ID pairs passed, including 36 simulations and three undefined-behavior sanitizer replays. The new path uses two additional worker semaphores and aliases the inactive data and table regions. Test the first full-score replay in isolation before any timing conclusions.

12:58 UTC. CPU checks passed 424+8. The first commit attempt failed in check-models-do-not-import-tests. During the full models/ scan, a CPU experiment removed the temporary __pycache__/geometry/orig_trial.py it had just copied into .work/expert4096_13. Confirmed a stable directory, no dangling Python links, changed the scratch copy procedure and reran the same commit checks with no exclusions.

1797684828 (5015c0ec29b, .0678 h), unmarked B1 vocabulary streaming. T4096 control/short/narrow/control 6.0854/6.0434/6.0409/6.0853 ms, T32768 6.2431/6.1989/6.2003/6.2414. Short saved .04335 ms at 32768 vs .045 ms projected. Short and narrow within 2.5 µs of one another. All 16 route comparisons (31360 choices each) and 12 repeated logit comparisons (262144 values each) exact. Favor split (short on B1, narrow for multiple rows) given isolated 1797679796 and the longer context. Await integrated B16 and served sweep.

### Partial groups at T4096

1d0edec9169 completed all hooks and retained all existing checks. 1797685073 (.0456 h) T4096 all 28 layer snapshots matched for each variant. Release the first 64 partial sums and start normalization on the first 64 arrivals. This changes scheduling only. Front_peer 193.178/192.199 ms, half_pull 190.488 ms, half_receive 191.832 ms, half_both 189.761 ms. Half_both won 24/28 with a paired saving 2.927 ± .919 ms (t interval on layer contributions). Test on both cold insertion orders.

The 28 FP32 group lists yield a mean 275.8 of 1535 routed groups with at most 16 live rows. Omit unused lower activations on both calculation and peer reads. Estimate 5.8 ms less FPU work across the model and 126.5 MB less peer traffic per chip and layer. Target 3–7 ms combined with half_both. CPU .18 h vs .35–.60 estimated, integration estimate .05 h and board .03/.07 h. Offline SFPI validation includes 45 data mover and 60 compute variants and 21 + 12 identical controls. 1018 existing layouts preserved. Sanitizer checks covered all group counts 0–592 and all 84 measured lanes per variant and detected six injected faults.

### Joining packed attention projections

98f43b1b321, 425+8 checks passed. 1797685237 (1d0edec9169, .0553 h) cold completion plus cohort scheduling with front_peer and tail16-third, all 11904 HTTP IDs match 1797683832. Host 0/4346 steps. B1 128/4096/32768 169.777/163.903/160.523 t/s and 48.919/401.826/3488.515 ms TTFT. B16 55.731/36.754/160.052 t/s/user and 271.226/4626.845/35785.594 ms. B16 T128 .0036 s faster on first token but slightly slower decoding, 4096 and 32768 full-path TTFT regress. Keep the newer attention and expert schedules from 1797683832.

Packed B16 T128 has four groups with their own lengths, slots and page tables. Twenty-four boundaries (three × eight DSA layers) can run one fused previous W2 plus next W1. The 384-row plan projected 130–210 µs per boundary for comparable weight streams. At 512 rows the W2 matmul floor alone on 24 workers at HiFi4 is ~97 µs. Target 3.1–5.0 ms saved per group of sixteen before contention. Same 512-row producer and consumer arithmetic as ordinary adjacent DSA, shared projection scratch, separate attention calls. Preserve each per-group completion boundary and the four-user fallback. Check every attention residual in the packed-vs-serial harness in addition to both expert layers, full cache and logit comparisons. Estimate .11 h CPU, .075 h board. 66 focused CPU checks passed.

### Reproducible control teachers

c753d616044, 428+8 CPU checks. Pinned prompts and continuation IDs from 1797653528 row 0 (first 514 output tokens) and the two 197-token tool controls including 1797665298 (full natural stop). Fixture covers teacher-forcing past the truncation and common prompt, independent of subsequent free generations. CPU control verification matched every token tensor, all 514 + 128 + 720 positions and finite fp32 logits with the original local goldens. The original stagger run forced continuation regardless of stop. Use reference.controls, serving.release tool-replay and horizon per README. Implementation and verification .030 h vs .06 h estimated. No serving path change.

1797685437 (.0397 h) idle histograms exact over 35 checks. T4096 at prefixes 32768/81920/196608/200704/262144/811008/1044480 took 25.636/30.006/38.317/38.323/39.310/62.569/71.277 ms vs 25.639/29.993/38.234/38.253/39.518/63.699/72.214 ms. Favor for long prefixes. 1797685580 (.0164 h) seven direct8lead8 controls and variants 3.609–3.629 ms at T4096, spread exceeds improvements. 1797685640 (.00556 h) routed precision 7 at layers 5/27/66 B2/4/8/16 gives exact top sets on all 180 reported rows including repeats.

### Shorten T4096 top-ten selection and hand off directly to the planner

429+8 checks at the previous commit. 1797685660 (.0459 h) rolling W1/W2 in the six-shard BF16 path with score-ahead 24, three relay slots, idle histograms. 49 activation comparisons plus seven full cache comparisons exact. Controls at prefixes 32768/81920/196608/200704/262144/811008/1044480 took 25.638/29.990/37.721/37.753/38.834/58.735/65.940 ms. Rolling 23.874/28.212/36.208/36.242/37.293/57.187/64.104 ms. Consistent savings 1.51–1.84 ms per layer and chunk. Across 2048 attention passes, project about 3.2 s.

At T4096 plan completion 1.46–1.50 ms vs latent ~1.15 ms, ~.33 ms/layer available. Four parallel integer keys, threshold rechecked in ID order, push 64 B/row from selector to planner L1 after ranking to avoid 4096 DRAM reads. Full IDs and weights still written to DRAM. Bracket using half_both and rank_repeat. Estimate 5.1–8.5 ms saved across 28 experts assuming .225–.325 ms earlier planning and shared finish 2.85–3.02 ms. Offline 1051 unchanged descriptor snapshots, 68 SFPI mover builds, sanitizer replay of 16384 adversarial plus 114688 recorded routing rows with synthetic scores in eight configurations matched including the 121152 B lane plan. Seven injected faults caught. Cost .16 agent h vs .35 estimated plus integration .04 h and device .03/.06 h estimates.

### Split long-page loads over both NoCs

430+8 CPU tests. 1797685825, full GDP and BF16 vocabulary, .0373 h. All 2048 teacher rows matched exactly on cold and restored sessions. The 512-limit short/long/agent KL mean .001783/.002142/.001836, p95 .004677/.005234/.007347 and top-1 98.31/98.76/99.22% pass. Compared with 1797680600 the short control improves slightly, but complete tool-control p95 .01310→.01449 still fails (mean .002805, all 128 top-1 exact), truncated stagger 512 mean .20677 p95 .85127 and top-1 90.04%. The BF16 vocabulary by itself does not resolve these. Continue tracing GDP precision. Keep original sharded vocabulary.

Dispatch four of sixteen shared page reads on NoC0 on even shards on streams of at least 2048 pages. The existing NoC1 loader takes the other twelve. Use 64 KiB alias of the SUMS CB before the W2 phase on each loader. Project .54 µs/query at P811008 based on 1797684131, ~2.18 s across T1M, possibly nil with a well-balanced tagged loader. Verify against its own control first. No additional persistent or static L1. 49 offline object builds, 43658475 key and ID pairs in 30 integrated host simulations, 132 traces with 12305152 reader pages and 144 rolling layouts. Host work .230 agent h vs .58–1.08 estimated, integration .04 h, board estimate .11 h.

### Fused attention entry and TP exit in the million-token profile

430+8 checks. 1797685960 (.0517 h) used MATH twin score, short packet, sparse table, relay skew and tail 16. All 56 activation comparisons and eight KV caches exact. Control → fused both, ms per T4096 on one layer, at P0/32768/81920/196608/200704/262144/811008/1044480. 16.508→20.104, 23.750→23.929, 27.979→26.729, 36.319→34.740, 36.397→34.852, 37.952→36.452, 57.720→56.374 and 65.208→63.680. Piecewise linear interpolation over chunks 8–255 for eight layers gives 94.099→91.351 s, plus ~.135 s penalty on the first eight chunks. Project 2.61 s net vs 2.77 estimated. Eleven launches replace nineteen on full chunks. Only the million profile amortizes the P0 cost. Also test in combination with three relay slots and idle histograms, using the decode workspace. Integration estimate .04 h. Budget .06 h paired windows and .1 h for the full teacher.

### Rank reductions and the B1 expert residual

Previous edge commit 430+8 checks. report_windows.py validated every recorded value and projects 1.1885 s for idle bins (1797685437), 3.1753 s for rolling (1797685660) from P32768, and 2.6145 s for both edges from P0 (1797685960). Different controls, no addition.

1797686146 (.0236 h) prefix32 / full64_late2, all 11 saved tensors (last values plus suffix routes) matched both 1797684038 and 1797684694. T128/T4096/T32768 took .047877/.409365/3.584954 s with 5.11/19.45/18.04% FPU, slower by 4.27/21.94/171.14 ms than 1797684694. Use front_peer and dot-five-all pending further trials.

B16 T4096 traffic model with 397 ms per prompt, 128 outputs. Enumerate all ordered partitions of 16 into up to five groups and fixed intervals 1,2,4,8 between admissions, holding all waiting at entry. Require no worse first, active, wall or last start than plain 16-step insertion. Two groups of eight, two-step insertion gives 4.529 s mean TTFT, 10.661 s wall and 37.48 t/s/user. Groups of 8,1,7 at one step give 4.805 s, 11.321 s and 40.31 t/s. Keep 8,8. Forecast exploration .012 h vs .03 h estimated, no added device trial.

B1 schedule. Three idle workers start from one retained tile each, wait for shared sums, and preserve the order of the three contributions before the original join. Expected negligible gain at 100k cycles because the following GDP weight load is on the critical path, .055–.076 ms saved at 96k, .072 ms at 94k pending contention. 30 offline Blackhole objects, nine identical old/new controls. 216 old and disabled and 864 opt-in layouts. 1024 sanitizer runs, 44040192 exact host bytes. Host work .207 agent h vs .6–1.5 estimated. Integrate .04 h and verify exact layer and external route reference .005–.01 h plus .045–.07 h per sweep.

1797686232 (.0708 h), inline restore and active decode reservation together. All 983040 KV slots used, 245631 and 15 × 49023 prompt tokens plus 129 per response. All 2064 cold output IDs matched warm and matched 1797672700 on the same input hashes. Serial cold total 161.9970→160.4093 s, longest 53.6499→53.3991 s. Concurrent completion 4.5774→4.3274 s, mean 4.2662 s. 980480 restored, 240 snapshots, 0 skipped, 0 preemptions, peak 16 users, 0/2176 decode steps and 0/32 first tokens on host. Exactly 2048 solo and 128 full steps. Retain this combination pending serving/evaluation confirmation. B1 tail controls and both 112-step external replay references checked before dispatch.

### Peer-read scheduling and 1024-token verification

B1 expert-tail integration 431+8 CPU checks and route shape validation. 1797686487 (.0122 h), T1024. All 20 layer snapshots exact on L5 and L27. Dual 3979.067/3637.348 µs, medium_plan 3214.400/2854.034, medium_lead 3167.729/2821.863, medium_replica 3173.523/2823.423, medium_stream 3269.248/2924.699. Project 22.78 ms saved over 28 layers vs dual, just .10 ms vs medium_replica. Test T1024 integrated, .07 h estimated.

B1 decode remains above the 50% utilization target. T4096 W2 tagged peer responses cost 2.61/1.97 µs vs .92 µs expected for transmission and routing. Writers wait 2.40/2.07 µs. Keep the DRAM channel while shifting the tagged channel for peer traffic and serving ready peers first. Model with 384 bank/rank samples yields ~0–2 ms from polling. Recovering one quarter of excess tagged response time projects .20–.45 µs per group, ~2–5 ms over 28 layers after overlap. Use half_both and rank_sort controls. 1075 unchanged descriptors, 40 offline Blackhole builds, 12 unchanged controls, delayed replay on 84 lanes, 396 delayed graphs each, eight negative cases caught. Host cost .20 agent h vs .30 estimated, integration .04 h, device .04/.08 h estimated.

### Compact attention score queues in decode staging

432+8 CPU checks. No changes outside the model in tt-metal since bringup-base. Confirmed the plugin uses model capabilities, including device_sampler_full_vocab which the bringup-base model tree did not declare. Retain original stack plus six opt-in commits above.

At 811008, rolling 16 with three relay slots, idle histograms and 24-page lookahead took 13.962 µs/query, vs 14.230 with twin scores. Unpaired, ~1.4 s potential at 1M. An additional .32 µs at the pilot stage seen twice projects at most ~2.0 s. To fit both at 739328 B, stage 15 relay blocks in decode CB58 and use the vacated 64 KiB SUMS allocation for both short score aliases, retired before attention. Move the 8 KiB index query and suffix above it to OUT. Keep prior checks for other layouts and require the short format, three relay slots, 24-page lookahead and disjoint aliases. Check real 811008 replays, then T4096 at seven prefixes. 56 offline object builds, seven disabled and five active controls byte exact. 1296 descriptors plus 144 rolling plans, 10.8M host schedule cases, maximum 17 suffix entries and 31 score pages. Design and simulation .109 agent h vs .2–.4 h estimated. Integration estimate .04 h, measured captures budget .16 h.

### Check numerical changes under the extended scan

786f8b0f916, 432+8 CPU checks. 1797686532, .06946 h full pool, same 983040 usable KV entries, 980480 restored and zero preemptions. All 2064 warm IDs matched cold. 0/2176 decode steps and 0/32 first tokens sampled on host. Cold serial 155.1040 s, longest 45.2768 s, warm concurrent 4.3187 s. Against 1797672700, −8.3731 s at 245631 and +.0987 s (SD .0077) over fifteen 49023 prompts. Fit difference per 4096-row chunk .04209 − .00616 × (prefix / 4096) seconds, using 12 and 60 chunks, equal decode cost. For the 1150 SWE100 prefill calls above 2048 tokens in 1797655417 this gives 12.38 s saved, 8.08–16.68 s allowing ±50 ms per-request overhead uncertainty. Applying only at profitable positions gives 26.25 s projected savings. Limited evidence for other buckets.

Across these two schedules, the token comparison failed on 5/16 requests, rows 0/7/10/11/12. First disagreement at zero-based output 4/119/52/16/18. Prompt hashes identical. Greedy long row shared teacher history through the first four outputs. At 245634 the teacher predicts 3771 then 35787 with p=.5107 and .4560. The earlier HTTP run chose 3771, extended chose 35787. Even 1797683131, earlier schedule with a shorter prefill boundary, predicts 35787 first here (.4959 vs .4719). Investigate the dependence on that boundary without changing any scored token, role mask or threshold. Full 245248 reference plus a second replay with prefill ending at 245630. To prepare capacity_245630 use long_245248/tokens.pt unchanged and clone the last 130 rows of positions and logits from its logits.pt. Verified all 130 scored, finite. Estimate .04 h investigation plus .17 h hardware with every decode bucket.

### Shorten B1 normalization and scale delivery

1797686782, .0253 h. Three credits with lookahead 24, pack blend, idle bins and short packet on recorded prefix 811008. Eight exact head and rank-local ID comparisons. Mean T512 6.50651 ms (range 6.3737–6.7221) with index readback. Separate twin pack trial 1797684131 6.9617 ms. Require a comparison with all decode buffers allocated before choosing.

100 scale fills, ~3072→572 issued instructions per fill in the relevant mover, then reuse folded one-row wide and gate computation with an optional register RMS at the gate. Project .02–.06 ms beyond the residual schedule, joint .09–.13 ms for 96k/94k timing. 648 identical defaults, 1944 E and 256 wide bindings. 3145728 scalar sanitizer checks including fills, 102 offline Blackhole objects and 32 identical disabled controls. Preserve the existing five outputs and add the shortcut and router scores to the exact comparison in all three new isolated checks. Host effort .14 agent h vs .3–.7 estimated, integration .04 h, .005–.01 h per layer trial then .06–.10 h per combined sweep.

### Native 245760 context with 512-row rolling projections

The 7680-entry table uses 32-token pages, 512-wide BF16 cache, 4096 physical rows, six shards with explicit refinement and sparse rank tables. Give it its own layout predicate, preserve the existing large table requirement on the million path. Compare against ordinary adjacents with the same rank and score settings, then interleave entry and exit. For a 245631 cold request, P32768 and up accounts for 52 chunks. From 1797685960 and 1797678728, 1.5 ms less per layer for projections plus up to 1.5 ms for fused edges gives an upper estimate of 1.25 s. Evaluate the first eight chunks separately given the ~3.6 ms penalty per layer for edges at zero prefix. Against 1150 SWE100 chunks the equivalent upper estimate is 27.6 s before the short-prefix penalty. Estimate .05 h development, .04/.04 h isolated tests.

62c62396c60, 433+8 tests passed. B1 expert tail and input studies .42 agent h total including documentation and independent reruns. Extended rolling layout integration and dispatch tests 434+8 passed. 1797686874 .0450 h, three credits versus one in the served decode buffer, exact all eight prefixes and complete KV. Per-layer savings 2.90/27.33/44.53/567.02/542.41/130.34/1601.30/1414.19 µs at 0/32768/81920/196608/200704/262144/811008/1044480. report_windows.py estimates +1.7391 s from 0 to 1048576. Keep in combination trials.

### Verify comparison queue and direct FP32 residual delivery

The host reached its 64-session limit. Before lock acquisition two waiting processes disappeared, 763329 (T384 pipe-kv and row-exp) and 907904 (early QK B1). Neither appeared in the device ledger or opened the mesh. Confirmed the earlier lock queue snapshot against the original payload scripts, all 38 and 47 arguments, before restoring both with the other comparisons. Hold new jobs until space clears. No device restart.

1797687036 (.0120 h), B16. All 60 comparisons had 16/16 matching expert sets. L5/L66 deep control 523.316/416.210 µs (mean of brackets). Transfer 2 513.848/402.172 µs and transfer 10 515.651/401.801 µs. Splitting in halves projects .329 ms across 28 layers. Unmarked full trace queued against the same routes.

1797687080 (.0470 h), direct fp32 prompt update vs 1797673408. All 2770 teacher rows bitwise equal to cold replay and earlier fp32 delivery. Independent report_sessions.py correctly returned failure. Mean/p95 KL and top-1. Short from 128 .001399/.005161 and 99.44%, 32768 .001732/.005366 and 98.13%, complete 720-token tool reply .001923/.009767 and 98.61%. Failing 33811 agent .002204/.010655 and 98.83%, complete 128-token tool control .004715/.025123 and 98.44%, clipped 514-token stress .215582/.887531 and 90.86%. Reject this change to default precision. Replaying the same rows with a new delivery method leaves the errors unchanged. Audit and reconstruction .025 h vs .04 h estimated.

### Reservation parity between replay and serving

155c6c970a4 direct comparison failures above. Restored both missing comparison payloads through the job supervisor, with the DSA tie and paired windows and the early QK unmarked test conditional on their respective isolated successes. The new scanner waiter is present in the lock queue. Follow the jobs through execution before taking credit.

The turnover harness carried inline and consumed options explicitly but lacked the active decode reservation. Forward the shared feature list including the reservation flag. Tests parse the actual replay arguments and the same server flags in both conversation profiles with both options independently on and off. Check each flag count and resolved values. 435+8 passed. .025 h vs .05 h estimated. No default policy change.

1797687249 (.0249 h), feed-ahead with pack blend, all eight rank and attention comparisons exact. Mean T512 at P811008 6.44464 ms vs 1797686782 6.50651 ms, .06187 ms saved. 1797687339 (.0047 h) normalized W1 cadence T4096 4.0217 ms, window agreement through 511 and the next empty tail. 1797687356 (.0083 h), T128 24 exact expert snapshots. Hold-early 1475.569/857.432 µs vs dot-five-all 1544.602/924.982 on layers 5/27. Estimate 1.91 ms across 28, requires full measurement.

1797687387 (.0164 h), 48 dense outputs with identical replay. Pipeline 1→18 T128/T512/T4096 four-layer means 373.15→337.01, 704.43→672.80, 4035.51→3886.78 µs. At depth 18 alias increased total time .74, 5.74, 42.32 µs respectively. Keep depth 18 and decline alias.

### One candidate for serving and validation

2971b50dc77 fixed reservation propagation. The process-session limit also displaced the older C1 concurrent accuracy waiter (937289) before obtaining the lock. Preserved its complete command and verified absence of a launch against the job ledger. Holding new submissions until the queue drains. No interruption to an open mesh.

The validation option in serving.release builds the prior HTTP combination from the four profile definitions. Keep previous parser, range and opt-in checks and exercise every action and profile pair twice. The standard launch has the same set of model arguments as the queued HTTP comparison. 437+8 passed including scheduling, resolution, unique options and consistency between HTTP, validation, eval and serving. Engineering estimate .08 h, actual .036 h through tests. The changes below are conditional on the pending performance and accuracy results.

- All profiles use front_peer at T4096, dot-five-all at T128, wave64_lag_compact_x24, pipeline 18, short folded GDP and the split vocabulary stream. Project an additional 1.49 ms off 128-token prefill from 1797684531 and about .044 ms per B1 decode from 1797684828 vs HTTP 1797683832. Check interaction with the reserved pool and full traces.
- Standard B16 includes the prompt and decode overlaps of 1797683832 plus the partial batch skip. The two conversation profiles use the same layer choices with consumed prefix preference, inline checks and active decode reservation as verified in 1797686232. Keep the existing conversation attention order while the alternate layout is under numerical investigation.
- Million uses the three-credit workspace with fused TP and normalization and the existing GDP weight protection. No stagger at that precision. Based on the paired tests 1797686874 and 1797685960, expect ~4 s from combined overlap and relay depth if independent. Check the horizon and memory use before selection.

1797687446 (.09335 h) compared 34322 sequential admissions with chunked prefill on fixed agent text. Range 33811–34322. Chunked mean/p95 KL .002291/.008177 vs single .001881/.008513, both 99.023% top-1. Replayed chunked logits exact on all 512 positions after instrumenting 72 residual boundaries and 28 gates at the four highest cold KL positions. The comparison below selects those four, so the lower single KL there is not an unbiased performance measure.

| Position | KL chunked / sequential | Changed expert sets vs FP32, chunked / sequential | First FP32 margin on chunked path |
|---|---:|---|---:|
| 34001 | .12502 / .00862 | 42 58 62 / 42 62 | .002828 |
| 34293 | .04933 / .02354 | 24 37 60 / 24 26 60 | .000120 |
| 34099 | .04577 / .01353 | 35 40 42 49 55 / 35 | .001022 |
| 34003 | .03365 / .00718 | 17 19 58 67 / none | .000085 |

Top predictions agree on all eight. reference.ingress_report reproduces every expert set using the observed scores. All 15 + 6 changes already occur with FP32 gate and normalization on the device residual. Zero additional set changes at normalization or final scoring. Relative residual L2 error through layer 15 below .0038 in both. Chunked final relative error at these four .0750/.0330/.0756/.1130, sequential .0373/.0261/.0367/.0589. Continue investigating the earlier residuals. 1797687782 (.0120 h), four consumer layout loses at five of six prefixes, projected 8 ms slower through 36864 tokens. Drop.

266afbb4b25, common opt-in schedules .098 h through commit, 437 + 8 CPU. C1 waiter resubmitted from the saved arguments. The coverage check on the lock queue at 13:46 UTC showed no additional missing commands.

- Paired check 1797687826 (.0444 board h) ran the rank window with shared pilot lanes and pool vs original using exactly the same KV. All residual and normalized input checks passed, including sparse and tied inputs. At 262144/811008/1044480 saved 1176/1452/1190 µs per layer of 4096 tokens. Below the 262144 switch P32768/81920/196608/200704 gave +13/−59/−45/−10 µs. Trapezoid projection +2.072 s over a million tokens. Retest with the chosen relay and score pipeline before adoption.
- Router replay 1797687985 (.0058 h) on L5/27/66 B2/4/8/16. All 12 diagnostic rows match the FP32 expected top ten in order, including device sorting. Saved 12 gate tensors. 1797688007 (.0043 h) B1 parallel gains with near values. All 24 device snapshots matched compact, three-layer means 66.95/63.84 µs without/with a mixed replica. Timing includes the replica difference. Compare at fixed placement in trace. 1797688022 (.0096 h) local KV and implicit first assignment. All 11 T384 output and rank index checks through P60032 exact. With index readback 1.033–3.913 ms.

### Convert the common pilot stripes once per shard

Estimate .45–.80 agent h, .185 h CPU implementation plus .05–.10 h integration, .07 h per device leg. Sharing BF16 pages still converts them once per query. Let each reader fetch and convert fifteen pages to tiled layout into its existing table, then issue eight at once to consumers. Reuse the old pilot FIFO, preserve out-of-interval reads and pair boundaries. Avoiding the duplicate conversions could save a further .95–1.63 s per 1M, possible regression .84 s for congestion. Compared 2.53M shared pages and 481M histogram, mask and carry words in 150 simulations with 288 actors. All exact, 56 BH object checks including seven unchanged disabled cases. Verify the real cache and the combined rolling path on hardware.

bdeb56ce097, 437+8 host tests. Integration through commit .068 h.

- 1797688057 (.0092 h) B1 sorted IDs and cache verified on all 80 layer checks. With projection VC 11, W2 lead of 32 tiles and later 4096-byte packets gives 92.735→93.290 µs at 127, 97.738→95.310 at 4096, 122.340→114.174 at 32768 and 157.116→144.337 at 65536. Forecast .0653 ms saved across eight layers at 32K relative to VC11. Verify in the sampled trace.
- 1797688090 (.0350 h), 245760 context and 983040 KV with extended-route both14. Prefix reuse matched fresh prefill bitwise on all 384/512/512 rows. Short KL .001265/.003938 at 98.87%, 32768 .002027/.004116 at 98.13%, agent .002291/.008177 at 99.02%. Passed the explicit reference comparison to 1797653163.
- 1797688217 (.0070 h), B16 two-mover rank. 28 checks at 16/16 matching sets. Deep L5 mean of controls 525.713 µs, split 522.686, rank 9 and split 523.878. L66 416.620/415.712/415.537. Up to .055 ms on 28 layers. 1797688242 (.0062 h) T128 exact all 24 snapshots. Early issue L5/27 1477.34/860.14 vs 1544.02/928.48 µs dot-five-all. Additional flow-8 1459.38/866.80, flow-16 1456.18/879.39, mixed 1486.90/864.78. Check across layers before adoption.
- Region 128 sampler repeats 1797688265/1797688300 (.0047 h combined). Four policies passed for each of B1/2/3/4/8/16. Card policy B1 17.342/17.454 µs vs .512 floor, B16 76.946/76.962 vs 8.192. 1797688274/1797688288 (.007 h combined) dense wide only / TP only, four layers, maximum relative output errors .002495/.002435. Mean B2/4/8/16 93.630/95.663/100.977/132.435 µs vs 98.852/101.103/106.407/130.142. Carry both to the six teachers.

### Spread T4096 expert traffic across virtual channels and reader ports

Estimate .42 agent h, implementation .19 h plus integration .05 h and .09 h board. Use fixed per-lane reader masks for both projections inside the fused layer. On 329 maps with four routing assumptions, predicted peak 443.4→351.4 KiB and eighth busiest link 359→301.1 KiB for unrestricted port choice. At wire speed 2.18 and 1.37 µs per group. Expect 3–7 ms per 4096-row prompt for 20–40% realization. Other links may get worse. Keep half_both, rank-peer and repeated controls. No change to bytes or arithmetic. 8640 simulated placements against an independent model, 1108 legacy snapshots, 32 identical per-port SFPI controls and eight negative checks. Host suite 438 + 8.

1797688308 (.0494 h) score-first sampler with rotation at B16 32768. Region 128/64 took 20.1910/20.1817 ms vs 20.2245/20.2412, 67.80% best vs 13.6832 ms DRAM. Identical 4194304 logits, 5120 draws and 179200 route IDs. Marginal .0511 ms gain at 64. Include in serving comparison.

### Projection precision at the original 514 clipped reply positions

Agent feasibility study .42 h of 2.4 h ongoing. One source of error alone suffices to miss this stress gate. In FP32 with the two expert activation operands rounded at each routed layer, simulated mean and p95 KL are .10336/.46044 with BF16, .02128/.04277 with ten bits and .03506/.18455 with two block planes. Three block planes gave zero expert set changes and below 1e-10 mean KL. This isolates a single cause. With all other layers at device precision the benefit could be much smaller. Raising only the first 20 mixers to 18-bit cuts with the remainder at ten leaves .00667 mean KL, vs .0000164 through the first 30. These are estimates, with ideal accumulators and no intermediate rounding beyond the indicated cuts.

Estimate .03 h for the independent L1 check, .015 h actual. At 48 B per 32-element vector per block plane, the three-plane option costs 80 B extra per W2 activation vector. For 320 vectors and 24 readers that adds .398 ms of B1 sender work across the stack at 43.2 GB/s if fully exposed. Worker CB2 increases 25600/51200 B at B1/B16 with separate planes and B16 pipelining. B16 cache level six LATENT projection at 22×32 weight tiles uses 630784 B split, activation queue 92160 B, up to 8192 B of temporary vectors plus credit and auxiliary queues. The row scratch growth is more critical. In 1797688090 measured span 783744 B, high water 770048 B, 13696 B slack. Three planes need 46080 B, beyond the reused 16 pages by 13312 B or seven more full pages. The naive rounded allocation therefore exceeds available space by 640 B. Two planes fit in the existing shared mixer output and the third fits in 15360 B of the 18432 B endpoint, disjoint because the first and last model layers are not routed. Check liveness and address layouts on both profiles if the complete arithmetic model warrants a trial.

305d96d4ae1, 438+8 tests, .107 h integration of expert reader choices through commit including wait for a free launcher.

### Reassign reader networks at one million

Estimate .3 agent h for design and .05 h for integration. Actual attention studies 1.44 h total vs 1.5–2.5 estimated. In 1797687249 one shard took 725 cycles per relay page. Model six harvested layouts with four axis orders. Redistributing the same 96 workers 51:45 cuts peak link load 9.6–29% in simulation. If half the variable service time scales with that pressure, save about .4 µs/query at eight layers for later prefixes, roughly 1.6 s total, less if the reader or compute is limiting. Check separately from split-feed. 720 semantic launch pairs, 48 rolling schedules, unchanged seven compiled objects and 174 rejected invalid launches. 438+8 CPU checks passed. Compare 1797687249 and 1797685960 using the saved real and rolling inputs and change just the reader assignment within a paired invocation.

### B1 sampled stage breakdown with the standard pool

1797688487 (.0397 board h), matched the unmarked stream to the instrumented stream at both contexts, 7×16 advances and 31360 route IDs at each. The 32K stage gap of 1.5734 ms contains .5141 ms GDP and .5089 ms attention, 65.0% together. Continue testing the index read overlap and GDP W2 return against these gaps.

Sparse attention reads 52,428,800 B/chip of the following expert weights.
Per chip, GDP reads 131,072,000 B of the next expert weights. Expert programs read 135,571,968 useful B of the next GDP input (138,313,728 B including padding). The stage floors charge useful bytes to the program that reads them. The total is unchanged.
Uninterrupted timing excludes layer markers. The marker effect compares the medians of the profiled and unmarked replays with identical routes.

### feedback B1 C32768, 10.00 experts per layer, marker effect +0.0041 ms

| Stage | Floor (ms) | Measured (ms) | Gap (ms) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000012 | 0.006899 | +0.006887 | 0.17% |
| GDP | 1.347176 | 1.861268 | +0.514092 | 72.38% |
| DSA | 0.574104 | 1.082994 | +0.508890 | 53.01% |
| Dense | 0.294960 | 0.363213 | +0.068253 | 81.21% |
| MoE | 2.036153 | 2.385328 | +0.349175 | 85.36% |
| Head | 0.417804 | 0.532942 | +0.115138 | 78.40% |
| Isolated sampling | 0.000000 | 0.040722 | +0.040722 | — |
| Unassigned difference | 0.000000 | -0.029767 | -0.029767 | — |
| Uninterrupted | 4.670209 | 6.243600 | +1.573391 | 74.80% |

### feedback B1 C4096, 10.00 experts per layer, marker effect +0.0046 ms

| Stage | Floor (ms) | Measured (ms) | Gap (ms) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000012 | 0.006899 | +0.006887 | 0.17% |
| GDP | 1.347176 | 1.861336 | +0.514160 | 72.38% |
| DSA | 0.459416 | 0.926713 | +0.467297 | 49.57% |
| Dense | 0.294960 | 0.363336 | +0.068376 | 81.18% |
| MoE | 2.036153 | 2.385360 | +0.349207 | 85.36% |
| Head | 0.417804 | 0.532942 | +0.115138 | 78.40% |
| Isolated sampling | 0.000000 | 0.040722 | +0.040722 | — |
| Unassigned difference | 0.000000 | -0.033107 | -0.033107 | — |
| Uninterrupted | 4.555521 | 6.084200 | +1.528679 | 74.87% |

1797688630 (.0523 h) all 28 T128 expert layers, 11 trials per schedule with reversed order on alternate layers. Verified intermediate outputs on the fixed activations. Cumulative dot-five-all 32.006 ms. Local route control 31.679/31.685 ms, split rows 32/56 took 31.135/31.163 ms, respectively, faster than the local midpoint in all 28 layers. Project .871 ms gain relative to dot-five-all before the additional early weight changes. Solo scores rows32 31.567 ms, gate and edge variants above 33 ms. The 54.690 ms uninterrupted prompt includes the original 42.33 ms expert path.

1797688819 (.0081 h) B16 all 36 checks 16/16 expert sets. At L5/66 deep controls 523.63/416.32 µs, standard lead 1 and 2 both above 530/419. With two movers and rank 9, 521.42/416.00 before lead vs >532/422 with lead. Reject extra overlap here. 1797688849 (.0064 h), GDP TP precision. 12 snapshots identical with scheduling on vs off, maximum relative update error .004928 against FP32. Mean B2/4/8/16 114.29/119.45/130.30/167.18 µs. 1797688872 (.0276 h) hit-path attention at 811008 exact on all eight layers. With rank readback 6.593 ms per 512, 12.877 vs 12.587 µs/query in 1797687249. Issue 4.195→2.190, wait .036→1.103, consume .784→1.229, scan 6.938→7.122. Reject this combination.

### Serve the score-first sampler

Estimate .10 h CPU and .07 h board. Bound from 1797688308 .051 ms per B16 step at 32K, less at B1. Use a single option to set the region and rotation policy on the existing device sampler before capture. Each runtime has its own instance. The baseline remains the control until HTTP, exact trajectory and penalty tests.

439 + 8 host checks passed after integration of the sampling option, .042 h. 1797688972 (.0212 board h), B1 C32768, 3×10 steps. Unmarked controls 6.2510/6.2448 ms. Original two waves 6.1941. Column-first 24/32/40/48 pages 6.1880/6.1839/6.1864/6.1895. Best saved .0640 ms vs .065 projected. 8400 expert IDs and 262144 logits identical. Select 32 within this group and verify with index lookahead and the full-width prefill profile. 4.6702 ms floor, 75.522%.

The first two dry-run sweeps could not resolve split-rows32, then only exposed in layer probes. Registered this and hold-early in the model-wide list and tested round-trip parsing. CPU checks again passed 439 + 8. HTTP trials proposed with the same 589312 KV, 149 KiB ring and verified return IDs as the candidate. T128 gain estimate .87 ms. B1 32768 decode .064 ms before combining with index overlap, B16 .051 ms. Preserve all earlier profiles.

e0a77e70502 exposed the reader and sampler changes. B1 C32768 1797689048 (.0731 h) old mixed layout, 32896 KV without stagger. Unmarked 112-step controls 6.3062/6.3035 ms, paired 52K tail 6.3107/6.3098, late direct 6.2785/6.2806, split 48 6.2961. 31360 identical expert IDs, 262144 logits. Tail plus direct saves .0253 ms here. Prioritize the alternative 32-page sparse waves which gave .0640 ms on stagger.

### RNE projection storage and the four-tap convolution

1797689312 (.00278 h) matched all 8192 values of each normal-range pack, source product and roundtrip on all four chips for both the BF16 control and native binary16 candidate with reversed FPU operands. This removes the 64 and 343 rounding differences in the old pack, plus 3336 native input differences. Explicit pack still wrong on 7973. Native binary16 subnormal case still loses 7168/8192. Keep exponent scaling, do not assume gradual underflow. 1797689322 (.00250 h) with an SFPU multiply failed the strict assertion. Native unpack and roundtrip differ at 2727/8192 values, relative error .00001562. Exclude this alternative. Proceed to check nearest with reversed operands in the existing programs across B1–B16 and physical prompt chunks.

### Activation arithmetic, mixed-path controls

Estimated primary benefit near the expert matmuls. CPU arithmetic checked 30 native expert matrices, 94371840 weight values all represented exactly. On 256 output coordinates per matrix with aligned partial products, simulated relative RMS after W1/W2 at BF16 .001620/.001427, ten-bit .000248/.000205, two block planes .0000271/.0000153, three .000000576/.00000223. The last result is local to one projection.

Across the clipped 514-token diagnostic with optimistic ten-bit dense layers, BF16 routed inputs gave .064074/.23612 KL at 93.39% top-1. Three planes alone .082195/.30329 and 92.80%. Widening the normalized input and up projection with three activation planes .061724/.23694, 95.91%. Ten-bit activations with the same widening .045294/.14740, 95.91%. All seven variants first disagreed on an expert set at L5 position 3. On the complete-prompt tool control baseline .001336/.005688. Ten-bit activations alone .001694/.006793, widening the input and up projection alone .000809/.004204. Reject three planes as a standalone solution given the simulated KL regression and added .398 ms sender traffic. In five histories a BF16 pair with one product per group of eight brought isolated dense errors from .0002004 to .000001656. Achieving comparable error on prompt with a three-plane weight expansion would cost at least another 503 MB/chip through 30 mixers, .982 ms B1 DRAM time and 39.4 ms FPU time per T4096. These estimates exclude the recurrent, attention and expert changes needed to achieve this accuracy end to end.

### 112-step B1 overlap checks

- 1797689332 (.0325 h). Projection VC11 with sparse expert staging starting at 48k cycles. Unmarked C32768 controls 6.2407/6.2409 ms. Late 16 KiB, late 4 KiB, early 32 and early 64 gave 6.3030/6.2965/6.2989/6.3204. All 31360 routes and 262144 logits identical per replay. This reverses the .065 ms forecast from 1797688057. The full trace adds 6553600 B/chip of early expert reads inside the DSA program, 12.8 µs/layer minimum service. Competing with the index and W2 is plausible, not established by the end-to-end timing. Compare the alternate handoff markers after key reads and KV gather. Do not use early32 for now.
- 1797689449 (.0364 h) identical outputs, same 31360 routes. B1 GDP residual, controls 6.2411/6.2445 ms. Helpers sharing one port 6.1989, two ports with expert delay of 50/49/48k 6.1963/6.2002/6.2103. Choose two ports at 50k, .0465 ms reduction. The three helpers including the original output worker handle disjoint tiles. No change to rank reduction order.
- 1797689581 (.0092 h) B16 exact expert sets on 48×16 rows. Every lane swap lost. L5/66 means of controls 524.006/416.114 µs, best new 529.082/422.164. 1797689614 (.0042 h), overlapping ten-bit normalized decode inputs. Twelve mixer snapshots equal to their scheduling controls, FP32 update relative error ≤.004875, means B2/4/8/16 109.82/116.23/129.38/171.05 µs. 1797689630 (.00584 h) 26 prompt comparisons exact, pulse-zero L5/27 1431.217/863.655 vs 1478.649/858.901, pulse-join 1468.324/851.416. Await the 28-layer comparison.
- The 896 captured router sites on 16 high-KL positions matched the expected top-ten sets at the TT residual using FP32 for the gate on the corrected device shortcut. Device scoring itself disagreed with that high precision replay twice, both at clipped position 237. The FP32 reference trajectory changes 256 sets before the last gate arithmetic. No change to gate policy.

1797689651 (.0120 h) T128 planes-all 1386.328/847.568 µs at L5/27, matching 26 snapshots. 1475.926/860.140 µs for early issue controls. Carry to the paired all-layer check. Keep split-rows32 in the first HTTP run while waiting. Gains launcher estimate .08 h, implementation and test .04 h. 440 + 8 CPU checks passed. For the combined HTTP comparison, use split-rows32, gains 2, score region 64 and sparse waves 32. An additive forecast of the changes to decode is .11 ms at B1 C32768, less with shared resources. Compare returned IDs including both B16 prompts at 4096 and 32768.

9b9f43e267e, integrated the B1 gains configuration. Combined C6 HTTP test queued. The release audit had reconstructed the original serve settings even when the action explicitly named the candidate. Retain the schedule choice through the audit, check both workers and the full vLLM command, and reject an original run posing as the candidate. Estimate .05 h, actual .016 h to passing the full suite (441+8). A new fixture needed its own temporary launch view per invocation to avoid trying to recreate the same tokenizer symlink.

1797689674 (.0825 board h) B16 32768, 179200 route IDs and 4194304 logits exact per comparison, 13.6832 ms DRAM. Control 19.6823/19.6698 ms, direct 19.6694, staged 19.6596, gather 19.6772, push 19.9609, replicate 20.0524. Best improvement .0165 ms, .084%, close to control spread. Retain current choice pending a stronger separation.

Activation and route study .80 agent h total vs 2.4 estimated. 43 comparisons, 256 tensor checks, five exact prior controls. Independent short control, 354 scores. Optimistic mixed baseline .000755/.002112 KL, top-1 98.59%. Three planes .000574/.001701 at 98.87%, ten-bit widening .000383/.001152 at 100%. Tool control degraded with three planes alone from .001336/.005688 at 100% to .002089/.009559 at 99.22%, consistent with rejecting isolated widening on clipped KL. Keep probing upstream GDP changes. New standard-prompt study estimate 1.5–2.5 agent h. Target at least 5 ms of the 59.45 ms T4096 attention gap in 1797684694 via the adjacent 384-row projections. Measured ablation prior to retaining W2 and tiling W1, job 1797646683, exposed 203 µs per boundary or 14.6 ms through nine equal pairs in eight layers.

### 173 KiB ring on the B16 full pool

1797689972 (.0722 board h), 589312 KV tokens and the 1797647486 row12 schedule, changing 149 KiB to 173 KiB, leaving 62912 bytes of L1 margin. Both 7×16-step feedback tests reproduced 501760 routes of 1797647486 per context. The profiled replays also matched all routes, end tokens and 4194304 logits each. Reductions in total times were .0341 ms at 32768 and .0331 ms at 4096 across commits. The 32768 GDP reduction of .0620 ms was offset by .0688 ms more in MoE. Keep 149 KiB with more L1 for the new schedule. The MoE share of the gap at 32768 is 48.0%, GDP 23.8%, DSA 18.6%. Residual includes gaps between programs and variation in separately measured stages.

### feedback B16 C32768, 124.67 experts per layer, marker effect +0.0260 ms

| Stage | Floor (ms) | Measured (ms) | Gap (ms) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000192 | 0.014349 | +0.014157 | 1.34% |
| GDP | 1.564045 | 3.209096 | +1.645051 | 48.74% |
| DSA | 0.963176 | 2.251784 | +1.288608 | 42.77% |
| Dense | 0.294960 | 0.471633 | +0.176673 | 62.54% |
| MoE | 10.760644 | 14.083714 | +3.323070 | 76.40% |
| Head | 0.417804 | 0.603132 | +0.185328 | 69.27% |
| Isolated sampling | 0.000000 | 0.186926 | +0.186926 | — |
| Unassigned difference | 0.000000 | 0.098066 | +0.098066 | — |
| Uninterrupted | 14.000821 | 20.918700 | +6.917879 | 66.93% |
### feedback B16 C4096, 123.53 experts per layer, marker effect +0.0143 ms

| Stage | Floor (ms) | Measured (ms) | Gap (ms) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000192 | 0.014349 | +0.014157 | 1.34% |
| GDP | 1.564045 | 3.209135 | +1.645090 | 48.74% |
| DSA | 0.504424 | 1.544483 | +1.040059 | 32.66% |
| Dense | 0.294960 | 0.471609 | +0.176649 | 62.54% |
| MoE | 10.674484 | 13.936157 | +3.261673 | 76.60% |
| Head | 0.417804 | 0.603132 | +0.185328 | 69.27% |
| Isolated sampling | 0.000000 | 0.186926 | +0.186926 | — |
| Unassigned difference | 0.000000 | 0.163308 | +0.163308 | — |
| Uninterrupted | 13.455909 | 20.129100 | +6.673191 | 66.85% |

1797690233 (.0294 board h). Sparse waves 32 and early index reads compared on a 112-step B1 32768 replay, unmarked. Control 6.1832/6.1800 ms (75.530/75.570%), late16 6.2407, early0 6.2392, early32 6.2357, early64 6.2418. Identical 31360 route IDs per comparison. Two waves saved .0592 ms vs mean unmodified 1797689332 controls across commits. Under either expert schedule the isolated index win did not survive full decode. Retain waves in C6 and the original index read order.

SWE audit estimate .05 agent h. Ensure the release audit checks both harnesses against the actual worker and the saved generation policy. In particular reject an r1 job offered as r2 even with unchanged weights, and require the actual task order, bridge network, server URL, prompt tool settings, generation cap, retry count and agent steps.

SWE release audit .025 h implementation, all 442+8 CPU checks pass. Accepted saved launch policy for 1797644933. Correctly rejected 1797655417 as an r2 job due to its r1 image tag. The report retains the actual r1 score.

1797690339 (.0570 board h), T4096 four-worker multicast on all 28 expert layers with unchanged output bytes. Controls 192.318 and 193.402 ms. Layout alone 198.967 and 200.834 ms, neither won on any layer vs the bracketing mean. Best actual multicast 219.332 ms, worst 231.676. Reject all. Follow-up structural worker study estimate 1.5–3 agent h, aim for 5 ms total versus half_both's 189.76 ms (1797685073) by overlapping the routed stream, shared and TP phases. Standard DSA projection study revised target 365–400 µs per pair, 5.2–8 ms off T4096 subject to validation.

7147cb7f1f6. 1797690545 (.0192 board h), T128 depth-eight GDP fold, row12 standard pool and full64_late2 expert control. All 32 recurrent outputs on every rank, 28409856 recurrent bytes and final logits matched. Median 46.2753 → 44.7799 ms in alternating whole traces. Mean of 12 paired differences 1.4965 ± .0495 ms (95% t interval, range 1.3855–1.6078) vs 1.49 ms expected. Retain folded path for HTTP comparison.

1797690614 (.00583 h), isolated T128 L5/27, all 26 comparisons exact. µs, hold-early 1474.767/858.108 and 1476.448/857.649. Split-rows32 1502.778/889.653. Planes-all 1388.562/845.191 vs carry-low 1386.910/839.724. Carry-reverse 1400.500/869.220, -first 1419.692/872.504, -mix 1408.045/867.980, -full 1536.751/925.515, -all 1534.206/935.320, -four 1551.967/930.792, -trim 1516.029/914.849. Only low beat planes on both. Use 28-layer comparison to distinguish them. A full 28× average saving of 3.56 µs is .1 ms.

B16 vocabulary weights 1797690636 (.0411 board h). 5×8 sampled steps at C32768, 13.6832 ms DRAM. Control 19.6640/19.6843 ms, short 19.6413, narrow 19.6295 ms (69.707%). All 4194304 logit comparisons and all 179200 route IDs per path exact. Narrow saved .04465 ms vs bracketing mean, comparable to .04335 ms for short at B1. Keep the split in C5/C6, short on one row and narrow otherwise.

1797690784 (.0236 board h) four resident query groups with PACK twins, real cache at 811008, eight layers. Every output head and local ID matched the full selector. Average host/index/scan/shared segment 11.032/7.175/5.698/4.270 µs per token vs 12.587/8.393/6.938/5.409 on 1797687249 and 12.877/8.613/7.122/5.649 on 1797688872. Different feeder, depth and PACK schedules, so isolate resident grouping. At 1.139 µs difference in shared work over only the upper half of 1M × eight layers, maximum saving at this rate 4.78 s, ~2.4 s if half translates. Estimate .06 board h paired and .07 h for the rolling combination.

T4096 adjacent projection integration estimate .08 h host, .03 h isolated trial and .06 h per paired prompt. Agent .24 h to first patch vs 1.6 h forecast. Bound 18.09 MB of redundant W2 reads per 384-row window, 35.33 µs at peak DRAM, and 14.16 MB W1 warmup competing with W2. Reuse TP headers in eight-row writes, stage one 4-row span per W2 worker in each of four groups, prefetch W1 concurrently and vary NoC assignments. 1440 CPU descriptor checks, 96 interleaved layouts with undefined behavior checks, 497664 symbolic MACs and 21 offline kernel objects. Compare four schedules and the old program with the same accumulating order and exact checks.

Adjacent host validation .277 agent h vs 1.6 estimated, including 31 final offline kernel builds, six unchanged binaries and 297 incompatible combinations rejected. Integration .025 agent h through 442 + 8 CPU tests. Begin with three prefixes, marked and unmarked split comparison under the standard memory layout.

419fb5a7c34, isolated adjacent timing pending. 1797690870, 7147cb7f1f6, .0722 board h vs .085 estimated. Prefix through 1048064 on skew_rolling_adjacent and smaller TP packets, now with KV bank phase, 193.474890 vs 194.024665 s in 1797675877. Saved .1965 s through 524288 and .5498 s through the prefix. Total with 512 readbacks 198.102 vs 199.481 s, or 9.037 vs 10.657 ms per forced readback. This includes host synchronization. Both logits files matched in all 536870912 bytes, all 512 positions identical, all 10 carry snapshots have identical relative errors. FP32 gate 482 scores .0025428/.0083926 KL, top-1 99.17%. The second block still has .0053748/.0234552 KL on 98 decisions. No change to earlier bounds. Unlike the 811008 isolated study, both the integrated replay here and the seeded decode showed a benefit. Include KV phase in the million HTTP trial.

1797691131 (.0283 h), all 24 T4096 MoE pipeline snapshots match, L5/27 controls 7349.812/6869.152 µs. Two-face up 7401.731/6826.908, both 7512.847/6789.626, partial-faces 7429.290/6739.969. With half transport 7237.481/6795.895 vs up 7244.820/6738.390, both 7411.492/6693.367, faces 7376.401/6728.707. Contradictory between layers, use full-stack check. Paired resident key comparisons scheduled, then rolling depth three with pilot pooling.

### Arithmetic at 1048064

Estimate .03 host h, .08 board h per configuration. 1797690870 has 477845504 B/chip free, 55562624 B largest block per bank. Per additional BF16 GDP input, 3840×3072 low-plane scalars × 960/1024 additional bytes and 768×3072 shadow scalars at 2 bytes freed. Net 6340608 B per chip per layer. With the physical padding counted, relative to the five-layer addition, wide (+7) and full (+26) need 44384256 and 164855808 B/chip, adding .1512 and .5616 ms to the peak B1 weight transfer time. Keep KV phase. Also test the mixed control with no extra protected layers, saving .108 ms physical traffic. Earlier 1797635264 had .001912/.006748 KL and 99.17% agreement with other changes. Hold scalar precision, TP packets, skewed six-shard rolling reads and prompt expert settings fixed against 1797690870. All three worker options passed CPU resolution. Planning .024 agent h.

a4db20fecd7 queued the 1048064 precision controls after the commit. B16 DSA study estimate 1–2 agent h with .025 h isolated and .07 h paired device. Target .10 ms lower by bringing forward the second group's index reads and rescheduling W2. In 1797621090 prefetch 8 reduced latest score duration 102→89 µs but delayed latest start 68→76 µs. W2 reads 6 MiB per chip or 12.29 µs peak.

1797691233 (.0592 h), 12 packed cases all exact with the eight attention layer outputs and first and last expert intermediates checked on the ten short cases, plus all logits and cache tensors on all twelve. T128 B16 median of three, serial 973.971 ms, four groups of four 518.428 ms, joined width 16 268.530 ms. B9–15 range 265.675–269.699 ms. Earlier width 16 without joined boundaries 284.593 ms (1797626012, two trials). Need matched revision since this difference exceeds 3.1–5.0 ms estimate. Control without joins queued. Mixed 128 and 193 lengths 372.581 ms, mixed 8–255 took 982.921 ms.

Selector parallelism. Reassign the idle reader processors of 16 TP helpers to select rows and signal the planner, retaining all original routed lanes and arithmetic in the fused program. From 56 to 72 selectors with 216/288-row releases. Target 5.23–6.21 ms off T4096 versus half_both, 2.86 ms versus the estimated sorted control. CPU design .26 h vs .35–.60 estimated, integration estimate .06 h, device .04 h plus .06 h full trace. 1138 unmodified descriptor cases, 131072 rows under five selection modes and six negative controls under address and undefined behavior checks, 51 offline candidate builds and 28 control objects unchanged.

443 + 8 CPU tests passed. 54 full-configuration selector bindings across two layers and three coordinate maps, including gate fraction 3 and scalar RMS in both phases, correct helper IDs and matching descriptors for gate fraction 0. Selector integration .022 h through CPU tests. First report and integration command was interrupted before dispatch by a concurrent completion. Verified a clean tree before starting it.

1797691446 (.0164 board h), L2 T4096 direct eight-row links with cadence markers, 35 comparisons passed. Control 3629.637/3610.246 µs, fold 3612.976, gains 3637.045, fold and gains 3627.380, duplex 3676.934, duplex and fold and gains 3619.880. Peak apparent gain 6.97 µs relative to a 19.39 µs control spread. Keep the previous cadence.

1797691506 (.0219 h), standard capacity T4096 with exact logits. The two half-panel transfers at expert entry cut mean cold time 405.5515→403.4425 ms, 11/12 paired wins. Paired mean difference 2.1091 ± .8902 ms (95% t interval). Synchronized expert stages 196.668→194.893 ms. The earlier five-repetition projection from 1797685073 was 2.93 ms. Include half_both in the next combined sweep pending selector and reader changes.

1797691585 (.0089 h) T1024/T2048 expert baseline controls. Six exact dual comparisons. L5 3974.098/5474.167 µs, L27 3635.641/5456.448, L66 3742.080/5540.620. 1797691618 (.0206 h), 18 exact selector snapshots L5/27. Rank-base 7222.446/6714.858 µs. Peer 7230.515/6688.632, pair 7229.676/6722.237, sort 7214.782/6677.385, unroll 7170.240/6726.580, block 7087.427/6710.888, push 7227.461/6698.596, block-push 7089.273/6699.065. Mean of these two layers suggests 2.08 ms saving across 28 with block-push. Verify with all layers. First selector commit hook trimmed a trailing space in this report, preventing dependent device launches. Keep hook edits and run full checks again.

997fa8b680a, 72-worker selector harness committed, measurements queued. 1797691692 (.0390 board h) T4096 three-block depth, seven matched prefixes, all 35 updates and seven cache comparisons exact. Layer savings 22.86/3.66/570.20/503.33/59.48/995.16/1081.75 µs at prefixes 32768/81920/196608/200704/262144/811008/1044480. Interpolating the differences across all layers for chunks 8–255 gives 1.1468 s. Keep depth three pending the combined rolling test.

HTTP C7 estimate .04 h host and .07 h board. Relative to C6, use half_both for 4096 rows, medium_lead at 2048, joined projection groups and carry-low for one T128. Forecast .0021 s benefit per 4096 rows from 1797691506, .0325 s at 2048 from the isolated 1797681366, .003–.005 s from the packed joins. Two isolated T128 layers improved 115.9/49.9 µs versus split-rows32. Expect 1–2 ms single-user T128 gain before overheads. Test all flags and verify identical IDs, include a distinct plane assignment for the comparison. Adjacent projection report must verify all eleven valid lengths in each prefix, including six checks at window boundaries. Estimate .02 h.

1797691834 (.0242 board h), 811008 prefix with both loader ports. Eight exact heads and ordered selections. 12.493 µs/token incl readback, of which mesh index 8.483, scan 6.972, shared segment 5.494, vs 11.032/7.175/5.698/4.270 with four resident groups in 1797690784. Keep resident groups ahead of this combination for full-chunk trials. One-port control queued.

445 + 8 CPU tests passed. Three HTTP command dry runs accepted, worker settings independently reconstructed with the full launch environment, including PACK_JOIN which is outside weight_environment. Shared controls use half_both and medium_lead, joined attention, two GDP gates, 32 sparse pages and region 64. Compare carry-low with the C6 schedule for the combined trial. Host .023 h through verification.

1f8dee3880d. C7 queued with carry-low. Additional B16 index work estimate .50–1 agent h plus .04 h integration, .03–.05 h isolated trial and .07–.13 h paired replay. The last W1 credit normally waits on the first W2 issue. Use a final tagged barrier to release W1 independently. Hold 6 MiB W2 per layer until each of 24 index workers releases a dedicated reader, and test initiating the second group’s lookahead before key normalization, on immutable history only. Project 11–19 µs/layer reduction (.088–.152 ms) from 12.29 µs peak read time plus recovery of delayed scan start. Check ordered winner IDs independently on all user and rank slots. Skip IQ sharing alone at a 1.47 µs upper bound. 1024 cooperative CPU launches, 2304 plans and 21 offline Blackhole objects.

### Million-token twin projection teacher and expert tail

1797691921 (.0714 h) vs 1797675877. Twin-score kernel with both adjacent projections, same TP packet plan, half carry protection and 256 blocks. 189.5893 vs 194.0247 s through 1048064 (4.4354 s or 2.29% saved vs 2.61 projected). At 786432 the gain was 3.241 s, at 917504 it was 3.835. Through 1048576 including forced readbacks, 194.198 vs 199.481 s. All ten carry comparisons and all 536870912 bytes of fp32 logits identical, as were the position arrays. 482 scored, .0025428/.0083926 KL, 99.17% top1. Same sub-block limitations. 474.37 MB free per chip after capture (474372096 bytes), largest free extent per bank 55521664. Promote to HTTP testing at this length. Same numerical result as 1797690870 which separately tested the KV rotation. Host verification .014 h.

1797692179 (.0049 h), expert tail 12/12 exact L5,27,66 × P0,17,235,511 each with 20 shard comparisons. All 15 logged route checks exact including repeat. 75 rank-equality checks passed. Wait for full trace comparisons. B16 index prep actual .217 agent h + .038 review and integration. 446+8 CPU tests.

1797692196, .0384 h vs .07 h estimate, T1024. 28 expert layer comparisons on the same prompt with five-trial timing. Dual before/after 106.280/106.191 ms, medium_lead 83.224, medium_after 83.334, medium_replica 83.358, medium_plan 84.585. All exact. 23.01 ms improvement relative to midpoint vs 22.78 projected. Lead saves .683–.927 ms per layer vs first. Target conversation and extended prefill suffixes with 1024-row buckets. Standard profile does not enable this bucket. Host review .009 h.

### Low-plane transfers on the activation writer

Estimate .45–.75 agent h, .04 host h integration, .03–.06 h isolated, .07–.13 h integrated. Instead of moving whole workers, keep 54 KiB on the reader and put 30 KiB on the activation writer, for 24 selected lane-bank pairs per rank. UNPACK consumes CB2 before CB0 so two CB0 slots bound outstanding issues to the two CB2 slots even across parity reuse. Gate with compile time masks. No changes to activations, dequantization or arithmetic. Peak directed link estimate on 329 placement maps with 66.2% misses and three stripes moves 443.4→338.1 KiB and the eighth busiest link 359.0→291.5. At 43.2 GB/s and 20–40% exposure this gives .32–1.00 µs per group or ~3.6–7.7 ms through 28 layers. Extra writer traffic can delay TP and scatter. Probe W1, W2, both, fixed, balanced and with team-three. Agent .17 h, 1153 unchanged snapshots, 54 bindings, offline 40 signatures plus 16 controls and 24 paired equivalences, ASan/UBSan on 0–592 groups, 84 saved lane plans, 9 negative tests.

Low-plane controls 447+8 CPU tests passed. .018 host h. Keep disabled pending timings. 1797692335, .0245 h, twin-score with idle histogram, three relay slots and decode workspace at 811008. Earlier summary attempt just before completion failed its eight-result assertion. All eight complete, ordered IDs and heads exact. 12.570 µs/query with readback, mesh index 8.741, scan 7.246, shared tail 5.783 and wait 1.737 vs 11.032/7.175/5.698/4.270/.314 for the four-resident plan. Departing from the paired-depth result at younger contexts needs evidence over the full prefix. 245248 scan under test against 1797683131.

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
