Current item: Time gate splitting and batched projection startup on the release stack | Started 2026-12-19T10:56:28Z | Next: Validate scaled GDP history on device and resume context ablations | B1 32768 decode DRAM utilization: 74.754% best unmarked at 6.2474 ms (1797674242), latest scheduling trial 73.984% at 6.3125 ms and repeat 73.955% (1797674990)

# NemoChonk Nano 95B A7B on QB2

## Checkpoint at 09:59 UTC, 19 December

Validation is in progress on four Blackhole chips. These checkpoints span different commits. Each decoder block is one program. Prompt attention overlaps adjacent projections where specified. The standard and million-token profiles have different KV budgets. Final checks must use the selected defaults for each profile.

| Outcome | Evidence to date | Open work |
|---|---|---|
| Sampled decode on seeded KV | B1 4096/32768 6.2186/6.3668 ms at 73.26/73.35% (1797647431). B16 20.1622/20.9528 ms at 66.74/66.82% (1797647486). | B1 1048576 at 149 KiB now 8.2730 ms, 68.69% (1797646932). Candidate B1 4096 and 32768 6.0954 and 6.2474 ms unmarked (74.74% and 74.75%, 1797674242), B16 20.4082 ms unmarked (68.604%, 1797664549). Verify together on HTTP. |
| Cold prompt through adapter | 1797646190 B16 capacity T128/4096/32768 0.04685/0.41961/3.66540 s, 5.22/18.97/17.64% FPU. Earlier 1797633366 T1048576 260.153 s. | Check 1M after paired windows and relay changes. |
| Served | HTTP 1797647996, 128 outputs, 149 KiB, 16 slots. B1 T128/4096/32768 163.06/160.08/155.84 t/s and TTFT .05033/.42230/3.66220 s. All three targets met. B16 51.68/30.63/33.31 t/s/user and TTFT .26700/5.17106/37.46814 s. Host sampled 0/4431 timed decode steps. | B16 T32768 trial 78.06 t/s/user with 37.47 s TTFT. In a separate comparison, cohorts with finish bursts reached 77.50, 11904 IDs exact (1797670917 and 1797671216). Run million-token profile over HTTP. |
| FP32 comparison | 1797647231 passed 504/504 layers. Standard 1797647910, conversation 1797653163 and million 1797642099 pass at 33811, agent p95 .006983/.008177/.007298. All five restored turns exactly equal cold (2017 logits). Near 1M, 1797635264 mean .001912, p95 .006748, top1 99.17%. | Extended 245760 profile matched all 3425 logit rows on the 33811 and shorter prompts and all 2560 rotating rows at 32K. On a 245631-token prompt plus suffix and full-pool warm reuse, 2064 exact token IDs in 1797672700. Final-page FP32 pending. A truncated tool stress case diverges even with one BF16 cast in FP32. A complete 197-token control exceeds KL limits (.00490/.02588 on 128 continuations). Complete 720-token reply p95 .010138. FP32 prompt state helps the complete reply but regresses agent p95 to .010655. |
| Served evaluations | GPQA Diamond 176/198 (88.89%, 95% Wilson 83.75–92.55%) in 4148.95 s, 10/10 in 482.24 s (95% Wilson 72.25–100%), SWE Verified 1/2 (9.45–90.55%) in 347.80 s plus 120.01 s verification, both submitted. [Setup and model card search](eval/notes.md). | SWE100 r1 62/100 audited (95% Wilson 52.21–70.90%) in 4916.34 s plus 1971.38 s verification. 54 stock solves and 8 with setup adjustments. Neither requested score was found on the card. |

The [board ledger](#time-and-api-equivalent-cost) links job IDs below to model commits, command lines, exit status and measured device hours. See the experiments [through 11:29 UTC](EXPERIMENTS_01.md), [11:30–20:27 UTC](EXPERIMENTS_02.md), [20:28–01:15 UTC](EXPERIMENTS_03.md) and [01:16–05:36 UTC](EXPERIMENTS_04.md) for plans, comparisons, failures and remaining risks. The item ledger below includes overlapping work.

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

Snapshot at 2026-12-19 10:31:49 UTC using bringup/run_cost.py, including subagents. Item hours follow the status line at the top of the report. Work can overlap queued board tests and background CPU reference generation. The board log covers all 1558 completed attempts, including 152 nonzero exits. See entries [1–800](device_jobs.csv), 801–1558 in `device_jobs_02.csv` (local). Durations in that log exclude time waiting for the lock and any reset between attempts. Paths beginning with `<model>` refer to this model folder. A blank plugin revision predates separate plugin logging.

$3,115.3438 API-equivalent · 5,673,623,135 tokens

33.3339 budget hours, 0.0000 paused. Agent spans overlap. Model hours sum agent spans. Cached and write tokens are included in input.

| Model | input | cached | writes | output | total | USD | hours |
|---|---:|---:|---:|---:|---:|---:|---:|
| gpt-6.3-astra | 5657344906 | 5602921160 | 0 | 10937974 | 5668282880 | 3114.0774 | 164.5490 |
| gpt-6.2-sol | 5305974 | 5099133 | 0 | 34281 | 5340255 | 1.2664 | 0.6642 |
| Total (elapsed) | 5662650880 | 5608020293 | 0 | 10972255 | 5673623135 | 3115.3438 | 33.3339 |

| Agent | input | cached | writes | output | total | USD | hours |
|---|---:|---:|---:|---:|---:|---:|---:|
| main | 2388708330 | 2369787600 | 0 | 3550444 | 2392258774 | 1241.2986 | 33.3339 |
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
| 01a28d6a-980d-7401-a4ae-186ceffae457 | 33134087 | 32744263 | 0 | 91200 | 33225287 | 19.8643 | 2.0110 |
| 01a28d6e-4044-7542-920a-357125929cba | 8277705 | 8095742 | 0 | 28012 | 8305717 | 5.8145 | 0.2072 |
| 01a28d7f-272c-7623-b6ad-0f177c8e42da | 30568222 | 29907951 | 0 | 87208 | 30655430 | 20.7337 | 0.6885 |
| 01a28d7f-b67c-7dc2-9535-4250901ab82a | 18915134 | 18552118 | 0 | 53064 | 18968198 | 12.4475 | 0.4123 |
| 01a28d9a-02cc-7242-b4ef-fa271c31b959 | 17418759 | 17030240 | 0 | 51461 | 17470220 | 11.9787 | 0.4664 |
| 01a28da5-b67c-7b92-9928-229139a68bbc | 18331620 | 17985009 | 0 | 45793 | 18377413 | 11.7986 | 0.4262 |
| 01a28db6-228d-7313-92cf-476389cbf448 | 18929494 | 18570419 | 0 | 59131 | 18988625 | 12.6660 | 0.4571 |
| 01a28dbe-9969-7932-991d-11b1ca457f2f | 11889326 | 11670399 | 0 | 35985 | 11925311 | 7.8590 | 0.2514 |
| 01a28dcc-afe2-7561-bf77-d50a72d0217d | 12001690 | 11734590 | 0 | 33564 | 12035254 | 8.1732 | 0.2691 |
| 01a28dcf-871f-7c62-9c66-e32a3688849c | 9918478 | 9698420 | 0 | 31007 | 9949485 | 6.8801 | 0.2175 |
| 01a286b4-8929-7f20-81e3-45cb5bfdf565 | 0 | 0 | 0 | 0 | 0 | 0.0000 | 33.2695 |
| Total (elapsed) | 5662650880 | 5608020293 | 0 | 10972255 | 5673623135 | 3115.3438 | 33.3339 |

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
| Check million-token accuracy and precision propagation through launcher and direct probes | 1035300 | 1009986 | 0 | 2947 | 1038247 | 0.7244 | 0.0066 |
| Total (elapsed) | 5662650880 | 5608020293 | 0 | 10972255 | 5673623135 | 3115.3438 | 33.3339 |
<!-- cost-end -->

## Experiments from 05:36 UTC, 19 December

Preparing per-commit timing and identity summaries for the next device queue. Estimate .08 h.

05:37 UTC, .016 h. Updated costs and archived the prior experiment block. Local .work/digest.py recovers commits, exit status, times, exact-match markers and schedules from the serialized jobs.log and output.log, spot-checked against 1797654917, 1797655316 and 1797640911. After both new kernel trials were compiled synthetically the combined CPU suite passed 320 + 7. SWE100 partial 63 submitted, 2 context failures, no preemptions in 1454 requests, no host sampling in 123359 steps.

05:38 UTC. T4096 W2 activation transfers cost ~2.1 µs exposed/group in 1797654917 or up to 30 ms across 28 layers at 512 groups/lane. Direct sends would add ≥.76 µs serial data per W1 at 64 B/cycle for 65536 B before acknowledgments, perhaps fitting in the 2.4 µs idle interval. Check lag, release order and CB feasibility before hardware. Planning .016 h plus .6–1.2 estimated CPU design.

#### 05:39 UTC • GDP idle columns B1

Move 12 W1 columns into the 13 unused slots of the projected weight tensor in paired probes. The thirteenth slot remains zero. Control ignores the padding. Avoid 38019072 physical bytes per step. For stagger and ring attribute an extra 10418688 B of useful work to E from GDP vs control. Keep total floor unchanged. The bank queue model estimates 37.82→31.90 µs W1. With 22 µs serial after W1 and E launch +17.72 µs, 20 interior and 8 last edges, the 54/52/50/48k E delays should save 56/86/115/132 µs before collisions. Earlier 1797647790 found a regression at <3 µs work margin. Forecast .07–.12 ms net with ring. Test paired routing vs 1797648419 early48_80 on all 28 edges, both directions of the step. Agent .374 h vs .60–.85 estimated. 25 CPU checks, 1728 B16 program descriptors, synthetic Blackhole builds and sanitizer traversal of 61440 peer packets, 246016 W1 packets and 2522112 matmuls. Ring static allocation 498944 B vs 409856. Integration .01 h. Estimate .05 h on device per sweep.

05:40 UTC. 6160541de8b passed 321 + 7 CPU tests. Prepare paired 32-layer GDP replays for Compact, Gate and Raw Gate after isolated equality. Independent direct8lead16/24 checks against bracketing 8s preserve the same alternating sender barriers, issue one or two packets earlier, restrict new modes to T4096 direct 8-row inputs and outputs. Rank delays .82/3.04/5.88/9.31 µs in 1797647006 bound the lag-one gain to ~4.6 µs/wave, ~8.8 ms per 4096 prompt, before other dependencies. Included in the prior .65 h agent estimate reconciliation, .01 h extra integration and .025 h expected hardware. Do not change the first layer or release.

#### 05:42 UTC • DSA matrix fidelity bound

1797652907 at P811008 cost 13.010 µs/query, with 8.974 until index completion, 7.457 for the slowest scan worker and 5.990 in the shared stream. Four K tiles require 256 matrix cycles/page. Dropping a phase could save 64 cycles/page (.197 µs/query at 4160 pages/worker, roughly 2 s at a million tokens with linear scaling) unless another pipeline stalls. A two-phase probe bounds the gain at double that.

CPU proxy, .035 h vs .05 budgeted. Masked the BF16 significands using the non-Quasar LLK convention (keys in SrcA, queries in SrcB) on 256 historical prefix rows across 8 layers at P811008 from 1797603235. HiFi2 omits query LSB × key. Mean loss 4.668 winners of 2048, worst 13. Substituting FP32 scores within 8192 ordered score units of the provisional threshold (at most 96 candidates) lost up to 28 winners. Reject. HiFi3 omits query LSB × low three bits of key. Mean raw loss .246 winners, worst one. With refinement 255/256 exact, one lost one. This ignores hardware accumulation differences, not a device result. Probe the isolated timing on exactly common input products before further precision work (.04 h code, .02 h board). No changes to actual model inputs or checks.

05:43 UTC. Resident --common-products AB C BA probe added in .009 h. Generate synthetic BF16 queries with the low bit zero before the common CPU and chip calculation. All 65536 entries verified and remaining input bytes identical in host check. Compare packets, masks and rotations across all five trials with unchanged gates.

05:45 UTC. Keep all three scan exchanges. Rechecked the prior model in EXPERIMENTS_04.md, skipping one exchange costs .123–1.255 µs/query. Relocating the 8192-key secondary pilot sample could cut up to ~1.36 µs/query of candidate work in 1797652907, but must not count overlapping samples twice. At most .1–.2 µs/query likely. Budget .06 h on a CPU proxy. Correction above to the GDP padding count, 12 active relocations and one untouched padded slot. Traffic accounting unchanged. Also allow .8–1.5 agent h for the structural B1 DSA decode study, 1797647431 gap .449 ms at C32768. Target .07 ms net.

#### 05:45 UTC • Chronological winner order

Before local trimming the score sources are already chronological. Detect repeated ranks and inversions and use the original sort if needed. Otherwise mark the winners in the dead score buffer and read back in sequence. Projected saving 59031 instructions per 3001-item list at cost of an 8 KiB copy, ~.5–1.1 s at 1M. Agent .17 h vs .12–.25 forecast, .82 h total for this sweep, .01 integration, .05 h board forecast. 10000 complete simulated merges and 3600 Blackhole interpreter cases, 1152 rank descriptors and eight synthetic builds. Require exact replay and paired-order windows.

05:47 UTC. 321 + 7 tests after source-order. SWE100 77 Submitted, 2 context failures, 1750 captured replies as of 05:47. Verification pending, budget .3–.6 h depending on timeouts. Audit indexing .025 h vs .06 planned. Run serving.review JOB --details --chars 0 then serving.fetch_index DETAILS SUMMARY. This cross-checks all trajectory response IDs and all harness retrieval candidates, retains every tool command including extra HTTP turns, records result codes and indexes lines mentioning transfers. It never assigns verdicts. SWE-short 1797644933 verified 44 turns, 100 commands, no missing response IDs or candidates. Each terminal submission has no subsequent tool reply. The one output transfer flag was a requests docstring about downloading the response body, consistent with the prior audit.

05:49 UTC. .065 h wall for secondary sample locations including CPU replay vs .06 estimated. .work/origin models nine positions for the 8192-key block from the penultimate shard. FP32 proxy over the historical part of 1024 queries at P811008. Every final top-2048 score multiset matched across all nine (9216 rows). Restore only samples still disjoint from the processed prefix of the actual shard. Compared with sampling the end of shard 4, moving to its beginning, the end of 3, the end of 2, the end of 0, or the start of 0 increases projected µs/query by .071/.250/.600/1.432/1.534 at 695 cycles/page. Three other early positions add 2.02–2.24. All eight changes lose across six cost settings. Retain the original.

72cc20ec886 passed 324 + 7 CPU tests. SWE triage gpt-6.2-sol low, .04 h vs .08–.15 estimated. Both overlong tasks showed continued progress. sphinx-doc__sphinx-9229 had 33 successful calls, 42558 completion tokens, 100 tool outputs totaling 352537 characters. It restored the alias documentation and observed 171 tests passing before extended probes. sympy__sympy-13091 recorded 30 replies with 38073 completion tokens and 74 tool outputs totaling 339369 characters. Patched and pristine core suite both reported 1382 passes and 45 exceptions. Probes outside core included unresolved overrides. Both inspected local history. Neither fetched a fix, looped or hit a reply cap. Both have empty submissions and count as failures. Errors at 134734/132266 input tokens. Preserve the full denominator.

05:54 UTC. Partial 1797655417 had ~2964 s in the 16-row trace in 2993 s of decode intervals, with 390/1019/1446 s at 10/11/12 users. Stable B12 C96–128K 19.913 ms across 24301 intervals, page-only updates +.147 ms in submissions but −.002 ms between submissions across 11220 more. B9–12 C64–128K update shifts −.018 to +.044 ms. No observed issue to address on that path. Earlier .74 ms physical B12 opportunity would mean ~110 s at 150k steps. Revisit after the SWE concurrency projection. Analysis .022 h vs .04 planned. Estimate .9–1.6 agent h to reduce B16 expert waits (.315–.346 ms nominal select overlap in 1797655303) with direct controls and in combination with staged GDP.

#### 05:54 UTC • Bounded reference panels

The 96 GiB initial requirement of reference/stream.py still holds, with ~90 GiB RAM available and the new job waiting since 05:11. Budget .15 h for a separate out-of-core runner. 245760 × 3 × 3072 FP32 entries occupy 8.44 GiB. Hold 16384 rows at once (576 MiB). Keep the residuals in one shared scratch file, cleared with the temporary directory after completion. Process consecutive panels through groups ending on a sparse mixer. This allows one attention history, ≤600 MiB for 128+256+256 FP32 elements per token. Limit the data segment to 24 GiB and require the full 48 GiB block headroom in addition at startup. Check memory again before every block. The first short run failed before scoring, as the safetensors PyTorch mappings of the four weight files were charged to this 24 GiB limit. Use the installed library's positional reads for this runner, retaining the cap and all original checks. Implementation .034 h. Estimate .02 h short comparison, 3.5–5 h for the longer trace given disk traffic.

05:55 UTC. Panel replay matched all 40 layer outputs, file readbacks, positions and logits exactly at 512, 34.55 s inside worker, 290 MiB anonymous between stages. Additional synthetic 2560-row causal carry and embedding test matched every layer and suffix at 512, 768 and 1024 panel sizes including partial final panels (5.2 s). Stopped my idle stream.py process at 05:55:03 after checking command line, output file, process start time and continuing wait. It spent .73 h waiting, produced no reference. Started the capped 5-thread calculation at 05:55:08 UTC.

#### 05:56 UTC • W1 writes the next W2 input

Correction to the optimistic .76 µs planning bound. The sender endpoint at 43.2 GB/s has a 1.517 µs floor for 8 × 8 KiB before acknowledgments. Observed 2.48/2.59 µs W1 idle and 2.08/2.17 W2 barriers in 1797654917 support at most ~1 ms raw savings per layer, ~.1–.3 ms after shared and TP cadence, 3–9 ms per 4096. Direct writes do not reduce network traffic. Try lag two, direct CB0 credit at g+6 and g+7, and fence after the following gather. Delay all publication until the NoC fence. Three W2 slots replace two by borrowing 64 KiB from the retired projection. Maintain exactly 32-page CB0 increments, with one nonadvancing free-space check at 64.

All 439 T4096 and 174 T128 control layouts and 244 preprocessed worker bodies unchanged. 40 synthetic Blackhole builds plus six controls. 16260 simulated progress traces on 10 schedules, 0–592 groups plus all 42979 captured groups across 84 lanes. Additional actual CB metadata check through four counter wraps. .30 agent h through the validation handoff vs .6–1.2 h planned, integration .012 h. Hardware estimate .05 h on L5/27.

05:58 UTC. Direct W1 trial integrated at bf8d79af68d, CPU 324 + 7. The final schedule calculation gives 1.8–4.6 ms/28 layers per 1 µs worker improvement. Actual agent effort .32 h. Queue preflight .02 h vs .03 h estimated. Four of 58 scheduled commands used relative goldens which would disappear under the frozen working directory. Verified each had no child and was sleeping on job.lock with matching start and arguments. Cancelled those four waiters (four-consume, spare-kv, pipe-kv, native ties) before device launch and placed corrected commands at the end with absolute paths. All 55 outstanding job.py commands then passed the absolute-path scan. No job failure, reset or lost inputs.

#### 06:00 UTC • B16 expert startup

At 05:59:03 UTC queued verification to start on clean exit and successful agent timing, with all 100 trajectories present and 12 workers matching the run manifest. The run has 89 submissions and two context errors at the last count. Verification wall time is separate. Docker space 1.2 TiB free, host RAM ~87 GiB available.

1797655303 depth3 shows gate scores at 54.6 µs vs last latent at 67.8–67.9. Start selection after 16 gate writers, join 24 latent and 16 selection completions before consuming aliases. Predicted .315–.346 ms gross over 28 layers. Clear the directory before final route handoff and copy the first three misses during the next-use scan, retaining only one for masked rows. Lower bound on directory setup 3.63 µs vs 8.064 µs for the stripes. Potential .07–.13 ms additional. Combined forecast .30–.44 ms before interaction with staged router work. Agent .15 h through handoff vs .9–1.6 estimate. 51200 join simulations, 9837 latent-last, 32102400 cache credit offsets, 52378390 ordered packets, every 16-bit mask. 3888 rank programs, 28 Blackhole object builds. Integration .01 h, device .04 h isolated and .05 h per schedule. Test both placements of 12 active users and 0/1/9/10/11/15/16 active.

06:04 UTC. 28a209d800d passed 325 + 7 checks, .20 agent h total B16 expert study. New projection accounting passed 326 + 7 CPU tests, .026 h vs .06 planned. Four HTTP requests already returned only an input-length error, with no generated response ID. Preserve all HTTP attempts in scan, verification, client metrics and task denominators. The optional project_pool --account-rejections records these separately for hypothetical scheduler timing. Require an exact 400 error message, asserted counts and context, a unique timing pair, a unique matching user prompt and recorded empty submission after all prior replies, plus all the original joins on admitted work. It cannot estimate unrecorded continuations.

Additional SWE failure triage, gpt-6.2-sol low .045 h vs .08 forecast. pylint-dev__pylint-8898 used all 131072 positions on 130433 + 639 and 130486 + 586 calls. The next reply ran a tool with 153 passing tests, a later request was rejected at 131243. django__django-16819 reached 131479 after 49 replies, including 38 passing focused tests and three broader failures. Both still progressing, no submissions. sphinx-doc__sphinx-8548 hit RepeatedFormatError. A malformed tool call ended at 127027 + 4045. Later replies on 130109, 130162 and 130213 prompts all ran out of context before a tool call, 963/910/859 tokens despite 16384 requested. No evidence of a repetitive loop. The agent installed the roman dependency, no fetched Sphinx solution observed. All three are failures.

#### 06:07–06:12 UTC • SWE100 generation and byte integrity

1797655417 generation completed, exit 0 in 4916.337 s agent wall. 94 submitted, five rejected, one repeated format error. The final rejection was django__django-14725 at 131109 after 40 calls, 66290 generated tokens and a local unsubmitted patch. Two successful test runs covered 1127 and 760 examples. No network recovery of the answer. The harness recorded all 100 trajectories. 2116 successful calls, 2037820 output tokens, 78725440 cached of 84023232 input tokens, zero preemptions or corrupt requests, zero host samples in 215086 decode steps. Final triage .01 h. Docker verification started after job completion.

Timing fit held-out errors −1.66% decode, −2.95% prompt on 69271 and 355 intervals. Twelve randomized task orders with measured tool delays predict 4889/4575/4799 s at 12/14/16 workers with 0/1/4 runs preempted. Inline checkpoint estimates 4775/4460/4690 s with 0/1/6 runs preempted. Twenty-four orders with inline at 12/13/14 estimate 4788/4616/4479 s with 0/0/2 preempted runs. The 13-worker peak averaged 941664 tokens, close to 983040. Longer conversations can exceed this. An 8% length stress attempt hit the standard simulator context guard, which remains intact. Do a separate extended replay before selecting workers. Estimates exclude rejected calls and possible future continuations. Cost .045 h vs .06 h estimate for review, fit and planning.

1797660440 B1 marked 32K/4K sampled 6.4357/6.2678 ms. Latest sparse worker projection, score, local selection and QK-through-output 41.34/28.91/13.93/18.19 µs at 32K, 41.36/9.02/11.39/16.82 at 4K. Score wait on average 13.93/4.07 µs. 32K NoC0 VC1 vs NoC1 VC1 waits 14.70 vs 13.61. Even matching the fastest channel would buy at most .020 ms across eight layers. 1797660531 all four ranks exact packets at 24/264, relative error .00032331. Paired control 694.78 cycles/page, PACK 504.05, switching 537.24. Passed the 540 gate. Live integration .3–.45 agent h estimate, .5–.6 µs/query expected, 1.15 µs/query ceiling at 811008. No retained accumulators.

The SWE scan found brief phrase repetition on django__django-13794 followed immediately by tests and submission. Four replies contained U+FFFD in reasoning. None reached patch, visible answer or tool calls. Small-agent triage .03 vs .06 h estimated. All 12426 sampled IDs of those four replies decoded correctly together. On CPU the pinned incremental vLLM non-skipping branch replaced six code points (∈ three times, ∩, ⋊ and ⁶) with twelve replacement characters by decoding each partial byte token in isolation. Example IDs 4445,1136 produced two U+FFFD. Only the model's launcher now uses vLLM's Tekken byte fallback when keeping special tokens, as required for auto tools. Incremental replay of all four ID sequences matched raw bytes at each emitted prefix and through all text before EOS. Pinned grammar and streaming text tests passed with both skip settings and split four-byte characters. First synthetic test incorrectly assumed a 1024 byte-token offset, corrected to the tokenizer's actual special-token count. .04 h vs .10 h planned. Confirm in HTTP and next full eval. No change to recorded evals.

06:14 UTC. Extended pool replay (estimated .04 h, actual .025 h) enforces a 245760 limit on the separate guard-checked B16/983040 arena, maintains the 16384 output limit and the default 131072 bound. For 8% more prompt and generation, 12/13/14 workers project 5180/5016/5016 s and 0/2/9 of 24 orders preempted. At 15% more, 5583/5536/5830 s and 3/10/20. Prefer 13 given 3.6% projected time saving at observed lengths and lower risk than 14. These are sensitivity cases, not predictions of quality or the exact number of additional turns.

1797660547 unmarked B1 sampled, C32768. All logits matched. 48k delay 6.3176, 28k 6.3151 vs 6.3777/6.3699 controls. 16k/52k both slower at 6.3990. Compare 48k with DSA output staging. 1797660808 returned before timing with AttributeError in the retained down validation. 128 and 512 each bind a single triplet, on which the harness had requested adjacent pairs. Request single-triplet execution explicitly at these widths and assert the three programs, keeping the positive adjacent-pair check intact on the two multiple-window shapes. Estimate .04 h fix plus remeasurement.

06:15 UTC. 2cbd9f9f188 passed 327 + 7 CPU tests, .025 h configuration and check. B1 projection experiment, .49 agent h against .8–1.5 h, expected .025–.08 h for device comparison. On eight GDP to sparse attention edges, move all 128 BF16 output tiles per projection stream into the preceding command (6.29 MB/chip/layer, 12.29 µs service) and optionally the last 32 up tiles. At 52k producer delay, projected .054 ms/step, upside .090 ms. Preserve 48k early expert loads to isolate interaction. Untimed projection code +672 B, static CB high water 664000 B, measured markers add 2048. Passed 156 synthetic builds, 27 negative cases, 14 model dispatch checks and sanitizer interleavings. Verify against exact saved 1797648419 routes.

06:16 UTC. 29e8d0c9576 passed 329 + 7 CPU tests. PACK integration .10 agent h vs .3–.45 estimated. Initial bound refined from ideal stream gain to 2.8 s at 1M vs 5.8 s arithmetic ceiling. Keep the pilot and odd pairs on MATH. Only complete consecutive shared pairs change owner, using the exchanges validated in 1797660531. 8614 ownership cases, 1152 plans, 12 synthetic builds with identical 544 expanded instructions. Compare all four chips' outputs and selected IDs in expanded replay before seven T4096 paired windows. Real and window runs estimated .06 h. No controller-path default change.

06:18 UTC. Preliminary SWE audit covers 61 solves, all clean across 2584 calls, no missing IDs or unmatched candidate commands. Independent alternating assignments .10 agent h vs .16 estimated. Check remaining two tasks and final index once the harness exits.

1797660814 and 1797660937 validated 20 + 16 snapshots. Register RMS 20 vs prefix32 L5/27 is 7742/7568 vs 7805/7562 µs. Other configurations show mixed or negative results. Starting second-group transfers 16 positions earlier cuts average second heartbeat wait from 15.93/17.09 to 4.03/2.86 µs on windows 1–31. Net sender savings 2.81/4.53 µs per window, layer wall savings 54/75 µs. Fencing and short leads give less. Test the two candidates and their combination at T4096 across all 28 real expert layers with same-input exact comparisons and repeated control. Upper bound from wait about 11 ms, estimate 1.8 ms per prompt for early transfer and <.8 ms more for RMS. .03 h coding and .06 device h planned. 8f176c26efa passed 329 + 7 before this change.

06:19–06:23 UTC. 2fed0ebf724 passed 330 + 7 checks. 1797661030 C1M sampled control/repeat 8.2596/8.2576 ms vs 8.2560/8.2588 partial/full TP rebalancing. Forward 8.2481/8.2499 vs 8.2344/8.2202. Full reduces score span 132.76 → 125.19 µs while local rank and merge grow 28.94 → 34.51 and 19.16 → 21.02 µs. No consistent sampled gain, drop it. 1797661244 lane cutoff P811008 exact all eight layers. Scan 7.828 vs 7.847 µs/query and index 9.772 vs 9.788 (1797639473), cutoff .648 vs .701. Small gain .016 µs/query, less than .14 s even scaled to every query of 1M. Ignore this standalone variant in favor of faster 1797652907, index 8.974. Host replay wall 15.317 includes diagnostics and concurrent CPU verification.

SWE triage .06 h against .12 planned. Seven Sphinx failures with missing roman. Further environment, network, fixture and package incompatibilities deserve isolated checks alongside coherent but incorrect patches. Matplotlib 25122 has PytestRemovedIn10Warning for class fixtures. Estimate .75–1.5 h to reproduce clean setup failures and isolate minimal dependency-only repairs. Keep tags, tests and original scores intact. Launch a buffered and streamed auto-tool check of the four affected Unicode characters against strict token bytes (.04 h implementation and .04 h device estimate). The pinned tokenizer gives four split characters in 13 IDs and both parts of each code point occur in this run's SWE replies.

06:25 UTC. 1797661363 rolling projection trial, 149 s device. At P32768/262144/811008/1044480 rolling with 16 tail blocks saves 1647.7/1713.4/1476.4/1437.8 µs per T4096 DSA layer against adjacent 25368.5/42384.1/63004.1/70151.9. All four KV comparisons passed, as did byte comparisons at 0/1/513/3584/3968/4089/4096 valid rows after poisoning alternating scratch and outputs. Expected 3.2 s/1M if gains extend across layers, within the .54 ms loss to 2.10 ms gain estimate per layer. 3.25 MiB scratch vs 460 MiB available. Integrate full T4096 only, smaller buckets retain adjacent. Check initial windows and the 81920 and 196608 boundaries, then time on the faster sparse-table/relay-skew configuration before comparing whole prompts. 330 + 7 CPU checks. .026 h vs .06 estimated for integration, .04–.10 h each for two followup device probes.

Additional structural studies initiated at 06:19 and 06:21. Paired reads for the gate and latent W1 with separate early activation gathering, expected 9–12 ms/T4096 vs ~212 ms for the expert layers, 1–1.8 agent h. On B16 C32768 the sparse output waits 10.68 µs for 16 gathers and has 11.61 µs for probability and output sends. Parallel delivery and transpose could recover .08–.128 ms/step, .8–1.4 agent h estimate.

06:28 UTC. dd5091438ea enabled two guarded rolling trials. 1797661512 at B1 32768, sampled control/repeat 6.4340/6.4297 ms. Staging the two trailing attention chunks on GDP at 48/52/56k costs 6.5167/6.5144/6.5182. Earlier slice and raw also lose (6.5635/6.6006). Aggregate sparse time falls 923 → 881–885 µs, GDP rises 2007 → 2124–2131 µs. Reject standalone staging. Require the combined output trial to offset this cost.

Separate sparse-to-expert transfer. --sparse-experts 48 starts 40 × 80 BF16 tiles on each of eight attention layers, 52428800 bytes/chip, .1024 ms of useful traffic moved from expert to sparse attribution with no total change. Median of the unmarked controls vs 48k showed .0562 ms at B1 32768. Require exact route IDs from 1797647431 across 112 samples per point, reported stage gain and served confirmation. Also retain the 28k timing probe for comparisons. CPU 331 + 7 passed, .036 h vs .06 planned. Device .04 h estimate.

06:29 UTC. 1797661648 T4096 replication study, 130 s device, 24 snapshots exact. L5/27 prefix32 7812/7551 µs, extra marker control 7776/7624. Combined front-all-mix 7492/7268 µs. Last gate and latent at 1317/1357 and 1325/1357 vs 1635/1776 and 1636/1775. Planner ready 1482/1480 vs 1770/1763, first sum 3181/2565 vs 3518/2849 and shared W1 end 3048/3097 vs 3459/3529. Mixing alone costs 46/73 µs. Releasing gate and shortcut panels earlier and replicating them saved 172/114 µs before mixing. Expected benefit .30 ms/layer = 8.4 ms per T4096, compare uninstrumented across all 28 before adopting. Also test use of the same replicas for gate weights and earlier second-group reads. 332 + 7 checks. Additional integration .018 h vs .03 h estimated, board .06 h forecast.

06:32 UTC. 54d412f87d9 replica comparison queued. Corrected the earlier front marker description. The wide timestamp is the first sum, the end of shared W1 is timestamp three on the shared worker. 1797661779, 150 s, B1 C32768 sampled. Controls 6.4983/6.4368, early expert alone 6.3251, W1 tail alone 6.5174, paired 6.3685, late paired 6.3216, raw paired 6.4763. The 3.5 µs advantage for late paired lies well inside 61.5 µs control spread. Keep the lower-traffic schedule unless the W2 trial shows more.

Compared predictions, recorded patches, application inputs, tool coverage and task IDs. 94/94 patch files exact, 6/6 empty match failed status, 12 extra captured replies confined to these six. Added serving.validate_swe to fail on duplicate keys or reviewers, missing solves, missing tools, divergent patch bytes and inconsistent per-task results or counts. Replayed 1797644933, 2/2 patches, 44 turns and 100 calls, 57 on the solve. Two new tests pass. .03 h vs .05 estimated. Separate setup diagnostics found 146/146 Sphinx P2P after adding roman and all eight F2P still failing on clean source. Matplotlib 25122 requires a compatible pytest to collect historical class fixtures. Qualified clean probe at 8.4.2 passes 2476/2476 P2P with 12 F2P still failing. The original run remains scored on r1.

06:33 UTC. 1797661929 B16 exponent choices, 22 s, exact checks. For L5/27/61 release control 560.5/486.3/446.6 µs (repeat 558.1/487.8/446.5). Share scale 1 costs 746.5/632.5/583.1, scale 2 costs 799.5/676.6/620.6. Tags reduce that penalty but still 633.1/566.1/562.5 and 667.0/595.1/556.4. Tags alone 568.5/493.0/468.7. Drop.

Paired columns extension, .24 agent h vs 1–1.8 planned, .04 h device estimate. Share gate/latent activation data between two column workers partitioning 32-row blocks. About 503 MB less NoC read traffic/rank. Keep FP32 K order. Separately use W1 input panel slack. Project 1.28–1.36 ms planner and 2.90–2.95 shared W1, additional 3.4–5.7 ms/T4096 against front-all-mix. Actual host replay passed 40 readers and 491520 ordered tile products with sanitizer checks on the formatted code. Mock high water 747648 B with profiling. 334 + 7 CPU tests. Next model 24+24 activation sources on freed bandwidth for another .20 ms per planner. Estimated up to 10.2 ms over front-all-mix if the two effects combine.

06:34 UTC. 4a0dfa9d3f2 recorded paired prompt columns after 334 + 7 checks. New B16 return trial masks 1/2/4/8 for dual-mover head transposes, paired TP reads, W2 stripe delivery, persistent projection packet state. Current 16 barriers and 1024 hotspot reads cost ~10.68 µs/layer on W2, PV and probability sends ~11.61 µs. Refined expected savings .096–.152 ms per step. 123992 sanitized events, 10000 randomized schedules, 4608 rank descriptors, 20 synthetic builds. Old control objects unchanged. .23 h vs .8–1.4 agent h planned. Allow .03–.06 device h per standalone sweep and .09–.15 h in stack. Check full and inactive batches, cache bytes, exact replay and profiler roles.

06:36 UTC. 01403d408e5 validated 335 + 7 checks. B16 C32768 routing 1797661952, 205 s. Forward 17.4977/17.4185 control brackets, 17.3647 normalization, 17.3222 tiles. Sampled 20.6245/20.4987 control, 20.4305 norm, 20.4200 tile. Savings .194/.204 ms vs first control but .131/.142 ms vs midpoint. Program events show .058/.085 ms saved, including .034/.061 ms across 20 GDP→E and .017/.016 ms lost on 8 DSA→E. Compare both with early selection and weight startup on row12_tall plus attention depth4 and shared depth3. Bound .085 plus .315 ms, likely shared savings. .08 h forecast.

#### 06:37–06:42 UTC • r1 and r2 separation

1797655417 verifier completed all 94 submissions without timeout or error. The final scikit-learn 14710 solve used 26 replies and 54 local calls, including local git history, indexing the train/validation classes and single-thread pytest. The timing was close to the verifier's 1800 s timeout, leave limits unchanged. R1 audit and pin .08 h vs .10 estimate plus concurrent image preparation .32 vs .75–1.50 h. The ten no-patch controls recovered 2651 PASS_TO_PASS with all 22 required FAIL_TO_PASS still failing. R2 strict checks, separate inventories and tests in eval. 335 CPU checks, eight image checks and 13 combined harness checks passed. R2 is the default for the next SWE100.

#### 06:42 UTC • Interleaved DSA masks and paired direct reads

1797662338 resident paired masks measured 660.45 cycles/page between controls 694.74 and 693.64. 24 and 264 rounds exact packets on all ranks with the same 0.0003233 relative score error. This clears the 670 cycle gate. At P811008 the stream saves .203 µs/query, up to 1.1 s for a 1M prefill across 8 DSA layers if proportional to prefix length and fully exposed. Test --fold-mask with real replay and paired fused layers at seven prefixes. Estimated .06 h to connect the real path, actual .015 h. Keep release off pending output and speed.

1797662158 T4096 all 28 expert layers. Draining at 6/5/4 groups took 213.220/212.985/213.042 ms vs 212.367/212.406 ms controls on the same hidden states. Drop. 1797662349 direct_ahead 60.04–60.07 µs GDP, 85.66–85.74 MoE, 134.93–138.52 DSA, 6.323–6.375 ms vs 6.436–6.439 controls. 1797662490 paired_direct shifted cost to GDP (60.79–61.93), 85.58–85.81 MoE and 124.55–135.52 µs DSA, unsteady 6.292–6.420 ms. Keep direct for unmarked comparison with the relay baseline. Analysis .014 h vs .02 estimated, device time in ledger.

#### 06:44 UTC • Prompt MoE worker sharing

The previous log conflated GDP and DSA markers. Recalculated the 1M mask bound using 8 DSA layers. In 1797662490 the late direct path measured 5341 µs over 32 GDP, 28 expert and eight DSA programs vs 5380 µs on relay. Net measured step advantage .011 ms. Check unmarked.

1797662614, L5/L27 T128, full64-late2 1695/1048 µs, tail16-third 1592/957, lane-list 1589/957, active-list 1593/951, gate-split 1558/927, split-faces 1560/919, split-overlap 1563/919. Byte exact all 28 trials. Bound for 28 layers ~.9 ms further gain over tail16-third. Test all layers unmarked with that control on both sides. Estimate .045 h on device, preparation .007 h.

T4096 add 8 W1 workers each to shortcut and mixed input so 24 workers per side. Stage 24-tile expansion rows with the same ring and preserve the time for the two W2 turns. Given measured planner 1482 µs and W1 3048–3097, the route simulator puts the gain at ~.07 ms if only W1 moves to 2700 µs. Paired columns and 24-way W1 can reach 3.44–10.20 ms over front-all-mix if planner reaches 1360–1120 µs and W1 reaches 2950–2600. Compare components at L5/27. 120 delayed schedules, 511 unchanged descriptors, 384 worker assignments, 27 compute and 64 mover test compiles plus 16 control binaries. Design .40 h including columns, integration .02 h vs .04 h estimate.

06:46 UTC. 1797662652 direct_notify and 1797662721 gdp_release exited 1 at the original Mixer.bind layout checks for 32-layer changes. Four full-precision layers have replica columns and a different owner mapping. New em_notify and em_release probes require all 28 EM edges in the protected layout and leave all other layers untouched. Legacy modes and kernel assertions retained. At most 28/32 of the prior forecast, .025 h extra setup estimated, .014 h actual. Test restoration and invalid layout on CPU. Add a separate unmarked late-direct probe with paired controls and exact routing. Forecast .011 ms advantage over paired from 1797662490, ~.04 ms upper bound by captured stages. Estimate .02 h, preparation .008 h.

#### 06:48–06:53 UTC • GDP and histogram validation

7913dd76879 passed 336 + 8 CPU tests. 1797662793 T4096 repeated cold wave64_mix measured mean −.213 ms saving, median −.073, six wins in 12 against wave64. Drop. 1797662882 GDP L2 T4096 release 3746.670/3736.512 µs, lag 3735.656, pull 5916.389, lag-pull 5880.498, lag-heads 3727.307, lag-pull-heads 5908.424, lag-even-heads 4302.289, lag-pull-heads-scan 5970.761. Exact including split writes at 511 and 513. Do not adopt pulls. Bound for lag-heads ~.40 ms over the 28 shadow layers, run 12 uninterrupted pairs. Analysis and plan .025 h vs .04 h.

1797662978 pair-digits P811008 exact ordered IDs, caches and output across eight layers. Relative to 1797652907, scan +.005 µs/query and index end −.108. Post-scan selection alone saved .113 (sample SD .022), all eight ahead. Total through last measured output −.065, seven of eight ahead. Host measurement +.483, leaving +.549 (SD .421) outside those counters. The single dispatched replay is distinct from both the first instrumented launch and an integrated trace. No attribution to CPU without evidence. Hypothesis .065 µs × 8 × .786M ≈ .41 s on the long windows. Test seven T4096 prefix positions, same mesh and weights, rank-wise byte checks. .026 h vs .04 h estimated.

1797663094 short dense L1, 90 exact comparisons. Pipeline 18 T128/512/4096 times 341.1/675.6/3891.3 µs vs 372.5/701.6/4056.6 and 373.6/699.7/3989.5 µs controls. Nine schedules plus repeated control. At T4096 pipeline 9 slightly faster 3883.0, narrow separation. Investigate 18 at all four dense layers and remaining production sizes, ~.128/.100/.527 ms potential per prompt. Analysis .006 h vs .01 h.

New CPU work at 06:48–06:52. Long scan lead and credits estimate .5–.9 h, .48–.51 µs/query potential at 695 cycles/page before grouping, earlier 5.99 measured vs 4.28 µs residency. GDP tile fan-out 1.8 h budget, ~3–8 ms nominal per 4096 by balancing eight helper reads over 16–24. Partial occupancy B16 cost study 1.4 h budget, .74 ms optimistic. See separate studies below as results arrive.

#### 06:53–06:58 UTC • Long DSA checks

1797663146 and 1797663256 sparse table + parallel rank without and with skew, exact 35 output triples and seven cache comparisons each. Prefix 262144/811008/1044480 throughput cost 9.523/14.704/16.629 and 9.534/14.738/16.662 µs/query vs 10.277/15.421/17.289 on 1797640911. Gain .717/.683 at 811008 against ~.4–.7 expected. Earlier four positions within −.081 to +.026. In 1797663368 vs 1797652907 the sparse table itself moved last index 8.974→8.949 and sum through attention plus return 10.357→10.359 on recorded P811008. No persuasive skew advantage in synthetic windows, prefer skew for the earlier real-data benefit pending full measurements. .028 h analysis vs .03 h estimated.

1797663489 short packets in isolation 691.60 or 684.77 with combined metadata vs 694.09 and 693.28 cycles/page, only .051 µs/query potential on P811008. Six-page pull 1797663501 vs corresponding non-skewed 1797639473 gave 6.373 vs 6.395 streaming, 9.780 vs 9.788 last index, 14.754 vs 13.777 dispatched. Both exact. No standalone adoption. 1797663625 twin-score 632.90 vs 677.28 combined metadata vs 698.80/695.00 full controls with exact packets. Next test on real inputs. Analysis .012 h vs .025 h expected.

#### 06:55–07:01 UTC • Million-token decode bank pressure

1797654405 assembled sampled DSA. Latest-worker incremental times per layer in µs 79.98 to first score loop, 132.52 to end scan, 28.75 local, 15.13 TP, 19.18 merge, 30.96 to QK, 5.54 probabilities, .66 PV, 2.33 output. Across 64 workers and four ranks completion spread went from 5.04 after merge to 27.56 after QK. A single-bank gather of 2048 × 1024 B at 64 GB/s takes 32.768 µs. The benchmark extends real 512-row histories with per-channel noise, so corresponding keys can recur at the same bank offset.

CPU reference/kv_balance.py on 1797603235, 64 query rows from each of 8 layers at 811008, FP32 score proxy. For comparison use these same queries against periodic, noisy keys projected from the 512-row short inputs. This is a distribution estimate. The actual benchmark tokens, positions, data and sampling stay fixed. On periodic data 1930.8 mean rows at busiest bank, p95 2048. After XOR with the three low bits of the physical page and of page shifted by four, 259.2 mean and p95 273. At 64 GB/s per bank 30.892→4.147 µs, maximum nominal reduction .214 ms over eight layers. Captured keys give 274.8→275.7 rows, 4.396→4.410 µs. Check the real serving cost before enabling. Allocation, logical page ownership, physical index keys and arithmetic order unchanged. Test a physical-page involution on read and write with exact checks of the unpermuted rows after poisoning. All 1048608 addresses including the final page checked and 338 + 8 host tests pass. Profiling .042 h, proxy .019 h, implementation .038 h vs .15 h combined estimate. Allow .06 h for the device probe.

#### 07:01–07:04 UTC • Twin scores and GDP ablations

a9b9feff6b4 queued the KV permutation. The new cache-layout switch required defining KV_PHASE=False in the CPU-only descriptor stub. Twin-score integration included the independent PACK and MATH cases, exclusive with the prior PACK blend and fold-mask. 15 synthetic Blackhole builds passed, three compute roles and two movers per case. See [probe design](tt/dsa/prefill/MULTICAST.md#one-sfpu-traversal-per-score-pair). At ~64 cycles saved on 4160 pages vs 1797663625 controls, benefit before overlap at P811008 is .385 µs/query. Test exact real scores and masked IDs on the original layout. Check PACK transitions separately before its integrated launch. Integration and verification .045 h vs .08 estimated, excluding original probe design.

1797663635 compact scanner L2 T4096 with bits 58/59 took 3699.882 µs vs 3743.592/3752.502. This result has no extra W2 lag. 1797662882 separately found lag plus heads 3727.307. With both lag and input pulls active, compact 6012.987 vs 5983.785/5982.304, or 5953.951 vs 5972.040/5962.960 including head remapping. 1797663728 remote gate 3749.921 and raw gate 3754.843 vs 3724.164/3723.996, or 5969.605/5958.577 vs 5958.151/5958.574 with pulls and compact. Keep local gating. Compare compact without pulls, including the effect of lag and new helper assignments. Estimate 1.34 ms per T4096 if 28 layers gain 48 µs each. Analysis .012 vs .02 h planned.

#### 07:06 UTC • Input stripes on GDP prefill

67e89b00740 passed 338 + 8 CPU checks. Commit hook detected an unresolved scratch copy of the twin descriptor. Updated that copy with the already resolved version. No test changes. Pilot burst plus paired score 1797663807 vs 1797639473 exact, measured first part 1.391 vs 1.442 µs/query, vs estimated .30–.55 saving. Through selection 9.712 vs 9.788 and separate host call 14.283 vs 13.777. Run alternating windows to bound the net gain.

GDP T4096 1797662882 W1 49.34/49.54 µs steady period. Each of eight sources serves 38 × 6144 B → 5.40 µs floor at 43.2 GB/s, per 4.55 µs math block. Test 16 sources at 3072 B each and 24 at 2048 B each to lower this to 2.70 or 1.80 µs. Simulated gain 2.7–7.2 ms per 4096 tokens before overlap. The separate K2 mode adds 49152 B to preload the third slice, potentially another 2.6–4.3 µs per wave with overlap between the gains. Profiled W1 747520 B. Include the pure compact scan, compact with lag, and original as controls. All 39 sanitizer sweeps pass and six disabled objects match. Wider helper study 0.28 agent h vs 0.45 + 0.15 estimate, integration .023 vs .05 h. The automatic approval review rejected the subagent's rm -f cleanup command because rm -f was forbidden. Both scratch .orig backups remain in .work/gdp-tile2/dry. The scratch diff reported only those files. No retry. Neither file is in the applied source.

#### 07:07 UTC • Inactive expert work

8825a765a1f GDP host validation 338 + 8 checks. 1797663927 T4096 join64-late L5/L27 7783/7564 µs, peer3 7564/7203, peer-guard 7628/7188, batch14 7797/7595, batch44 7821/7666, peer3-batch44 7632/7183. Byte comparisons passed. Forecast 8.13 ms saving over 28 layers at peer3, with the earlier startup improvements to combine. Analysis .012 h vs .02 h estimated.

SWE100 used 168347 B16 decode steps, 9/10/11/12 active on 9382/24122/56685/78158. Even with skip_inactive, each idle row can use 10 cache credits per matrix and gather 24 × 20 KiB, 11.38 µs at 43.2 GB/s. Prior all-idle 1797628744 ~237.50 µs each including ~135–165 fixed, 4.53–6.41 µs per row effective. At 50–80% exposed forecast .254–.574 ms faster at 12 active, .190–.430 at 13, ~51–116 s per SWE100. Test reduced W2 and complete bypass separately. Require identical live weights, routes and residuals after arbitrary holes. For the whole model compare all rows including inactive logits and token/position sentinels. 65536 masks, 1344 saved route arrays, 16373760 credit offsets, 51082630 addresses, 393216 sanitized streams, 6912 rank programs, 55 synthetic compiles and 88 negative checks. Study .20 h vs .5–1 h, integration .017 h vs .03 h. Estimate .025–.05 h isolated plus .04–.06 h/full run.

#### 07:11 UTC • Replay and peer reads

1797664016 restored 96 prompt tokens. All 512 greedy outputs replayed identically to HTTP 1797653528 row zero. Against fp32 on exactly those prefixes KL .24123 mean / 1.49171 p95 and 457/512 top-1, 28 reversals by over one logit and worst 16.6751 at output 198. Mismatches by 64-token span 9,12,5,14,10,1,2,2. This rules out HTTP token corruption as an explanation. The deliberately cut tool reply remains an accuracy failure on these positions. Full tool control and precision isolation pending. Replay .0253 board h + .014 h analysis. Idle checks 339 + 8 passed, formatting hook fixed indentation before committing 49d32a21bba.

T4096 test 7 schedules × 28 layers × 5 timings. Check if the ~8 ms peer read bound adds to replicated front-end gains with mixed inputs. Implementation .012 h vs .02, board estimate .05 h.

#### 07:12 UTC • Deeper score queue

856cbe866db host 340 + 8 passed. DSA long replay 1797652907 with 24 extra scores before reader drain. At 695 cycles/page estimate .28–.37 µs per query on late chunks from independent timing simulation. About 1.7–2.3 s over 8 layers after 262144. Earlier cutoffs retain their original boundaries. Required allocation verified for both packet sizes including original short 16 KiB. See tt/dsa/prefill/MULTICAST.md for host and synthetic Blackhole tests. .34 agent h plus .01 integration vs .6–1.0 estimated. Estimate .02 + .04 h board for expanded replay and 7 cache windows.

#### 07:14 UTC • Paired bank order

e92d988cb95 CPU 340+8 passed. Preserve the segmented and full-width controls for KV permutation, and test the candidate on the same physical allocation sizes, random page table, garbage page 0 and staggered valid rows. Reverse the new physical layout on readback. Require byte agreement across all 4 ranks for residuals, updates and normalized input and both full caches, including unused tails. The .214 ms seeded decode opportunity would save at most 27.4 ms on 128 outputs at 1M. Extra address operations may cost more in prefill. Test 10 prefixes including an unaligned start. Estimated .03 h, .019 h spent on code and inspection. Board estimate .04 h.

New agent work at 07:13 UTC. T4096 experts take ~212 ms against 43 ms FPU, including ~116 ms compressed expert traffic. Study planning and cross-group reuse, aiming at 15–35 ms. DSA ~76 vs 5.68 ms at 4096, study short-context arrival and exit for ≥10 ms saving. Estimates 1.5–2.5 h each. Both independent of the long score pipeline.

#### 07:15 UTC • Unmarked decode check

1797664108 (361 s, .1003 h). At B16 C32768 on row12_tall, markers off, controls 20.7709/20.7916 ms sampled, 16.9365/16.8875 forward. Queue depth 4 yielded 20.6897 (67.670%)/16.8035. Depth 6 yielded 20.6941/16.8122. Estimate .073 ms from marked DSA times, observed .09155 sampled and .1085 forward at depth 4, which uses less L1. Each variant reproduced 32 IDs, 4194304 logits, 501760 routes per direction. Carry depth 4 into combined validation. 45f66abe4e9 host suite 340 + 8 passed.

Single-cast BF16 breaks the stress case even with FP32 elsewhere. Measure an optimistic compute budget by rounding only the block boundaries, and separately rounding the prefix or continuation. If 10 fraction bits suffice, consider one paired residual plane. Extra 18432 B per row per full residual, 32 such reads plus 32 writes per 4096 would cost 9.44 ms/chip at 512 GB/s without overlap. If 14–16 bits are needed even with ideal math then residual widening by itself cannot repair this drift. Scope is the same 514 decisions with no filtering. Estimate .04 h implementation and .03–.07 h CPU per replay.

#### 07:17 UTC • Weight sender and response scheduling

1797664469, .022 h. 14 exact pipeline snapshots. L5/27 prefix32 7834/7576 µs vs headers1 7781/7562, headers2 7752/7551, headers2 with fence8 7736/7545. On join64-late 7797/7538 vs header2 7763/7571. Last case means 115/128 vs 114/131 µs per sender window. Publication work falls from 77.84/78.66 to 62.23/62.38, but second heartbeat stalls rise from 10.83/12.49 to 21.05/22.99 µs. Overall below 2–5 ms/28 forecast, keep off by itself. Analysis .011 h. Boundary code .015 h, running the CPU control first.

T4096 B16 TTFT 5.17 s, aggregate decode 178/s and 30.63/s/user. With ~.42 s/prompt and 15.93 ms per step at B8, two groups of eight each given up to 127 steps would take about 10.8 s total with mean TTFT 4.58 s and 36.3/s/user. Compare a general medium-context burst policy with the current interleave by replay on 1797655035 timings. Include heterogeneous output limits and quantify waiting time. Estimate .12 h design and .12 h validation for a viable candidate.

#### 07:21 UTC • Admission trial

Small response caps must not automatically trigger larger groups. Simulating a fixed target of eight rows and a two-step interval while filling it harms shorter responses. At 32 output tokens, one-step intervals drop from 44.82 to 15.84 tokens/s/user with first-token mean 4.69→3.90 s. Use a comparison against the actual 1/16 schedule using observed physical trace times for B1/2/4/8/16. Forecast using max_tokens, which can overestimate actual response length. Only consider comparable, cold, single-chunk queues, 1024–4096 prompts and ≤160 decode steps. Vary group size 2/4/8 and allowance 2/4/8. Require lower mean active duration by at least 3%, no increase in mean TTFT, final TTFT or total wall time. Preserve in-order waiting and plugin cleanup, placeholders and KV pressure handling. Bound the added wait at 160 steps between admissions, up to about 2.55 s with eight users. New arrivals, EOS and preemptions can invalidate forecasts. No change to eval traffic with large generation caps.

Predictions at B16 4096/128, 4.738 s, 36.55 tokens/s/user, 11.05 s overall, last TTFT 9.08 s vs 10.20 s control. At output lengths 32/64 expect 60.73/45.15 per user vs 44.82/33.89. Check all requests including IDs, throughput, wall and preemptions. 344 CPU checks (including independent step simulation of 360 queues) + 8 passed. .076 h estimate refinement, implementation and tests vs .12. Queue for .06 h.

CPU residual replay ff957b04c42. 23 fraction bits exact 514/514 and all layers 79.80 s. 7 bits .102174/.482018 and 92.22% (66.29 s), 10 bits .073648/.27938 96.30% (52.69), 14 bits .038944/.188068 95.53% (54.41). BF16 residual only on the 127 prompt tokens .114049/.519059 92.02% (55.87). Continuation-only stopped at layer 9 on the strict CPU prefix equality assertion. Investigate CPU GEMM group sizes before continuing.

#### 07:23 UTC • CPU prefix stability

A continuation-only perturbation changed 17, 42 and 14 expert group sizes at L5,7,9. The 127-token prompt remained identical through L9 router inputs, selected IDs and weights. At L9 a single prompt row (100) changed by up to 9.54e−7 in routed output, 2.38e−7 in the residual. Holding L9 expert group sizes and order to the unperturbed values recovered all affected bits. CPU GEMM rounding varies with M even for earlier tokens at the same K. In this diagnostic only, run the routed MLP twice. Keep the prefix computed using the original clean group dimensions with suffix padding, and use the live MLP call for every continuation row. Assert prompt input and routing equality, exact control routed_output, and still require exact prompt output. The ordinary FP32 reference and scoring path are unchanged. .018 h diagnosis and code vs .04 h, .005 h for stopped trial plus targeted reproducer. Estimate .06 h for repeat and .04 h for additional 18/20 fraction-bit probes, still below FP32 storage.

#### 07:24 UTC • Radix histograms during relay waits

1797664549 B16 C32768 controls 20.7731/20.7673 ms, shared W2 depth 2/3 measured 20.6587/20.4082 ms, 68.604% at depth three. Unmarked .3620 ms faster vs .3445 ms marked difference. Forward 16.8819/16.8838 vs 16.8682/16.6560. All six output, route and token comparisons exact. Board .1267 h. Include depth three in joint validation.

DSA prefill P811008 six-shard histogram trial. Use only time already waiting for score credit. Invalidate partial counts on compaction. At 695 cycles/page forecast .33 µs/query alone, .59 with score lead 24 and .75 including hit path, can fall to zero with faster score math at 504 cycles. About 2.1 s/1M from .33 µs after 262144. Matched threshold, tile and candidate state on 22.9M entries, plus 30 mock builds, 2304 rank programs, 288 rolling cases, see MULTICAST.md. Agent .15 vs .38 h estimated, integration .012 vs .02 h. Estimate .08 h combined board. No release flag until bitwise equivalence on real candidates and output windows.

#### 07:26 UTC • Precision results and expert read overlap

1797665006 (167 s) high precision control with full GDP protection and BF16 vocabulary. Short start 0 KL .002211/.003683 98.55%, short from 128 .001484/.005637 98.59%, 32768 .001585/.004149 98.96%, agent at 33811 .002137/.007204 99.22%. All four pass. Compared to 1797647910 the short mean rises by .000475, long mean falls .000286. No change in short from zero or agent top-1. Additional ~384 MB/chip and DRAM, hold for the tool-response results. Review .012 h. CPU continuation-only BF16 514 outputs .079177/.405712 93.58%, exact 127 prompt throughout, 99.72 s. 18 fraction bits throughout the residual with *all other math FP32* recovered 100%, KL 9.63e−11/3.38e−10, 78.44 s. Even 14 bits in that favorable setup failed. Doubling the BF16 residual alone cannot supply that arithmetic precision throughout the device model.

Gates and top-k occupy the routed workers until ~1.36 of the 1.48 ms setup. No material overlap from streaming task IDs alone. Instead lead the tagged high or both weight planes by one group, issue W2 scatter while waiting for g+1 peer gather. Existing peer fences cost 2.1–2.6 and scatter ~1.9 µs/group. Expect .4–1.6 µs/group relief or 4–9 ms/T4096 over 28 layers before combining projection work. 40.17M groups tested with sanitizers and 4752 liveness replays, 529 T4096 and 174 T128 prior descriptors matched, 96 synthetic Blackhole objects built. A separate 3068-policy cache order search gave only .37–2.46 ms projected on T4096. Keep the original 96/64 horizon. Study ~.25 h vs 1.5–2.5 h initial allowance. Estimate .04 h device for two representative layers.

#### 07:28 UTC • Index relay capacity

9a36fa8f588 20-bit fraction control KL 4.76e−11/1.18e−10 100% in 96.08 s. This diagnostic isolates storage rounding. It cannot restore FP32 math by widening the residual. ee6e830e03d 345+8 host checks. Expert streaming agent actual .230 h.

Optional three blocks per counter, 15 instead of five physical buffers. Additional 128 KiB keeps the W2 alias aligned. Depth alone saves a projected .09/.22 µs/query at 695/504 cycles. With lookahead 24 and idle histogram work project .66/.64 vs base. Three separate probes compare the real replay, seven full windows with/without extra relay credits, and rolling projection alias. Peak CB estimate 980992 B/rank worker at lead 24. Retain original slot and interval assertions as well as the deeper queue limits. CPU 9198 schedules, 155284032 deliveries, 3456 rank descriptors, 288 rolling, 26 synthetic Blackhole builds. Full geometry sweeps 786945 prefixes. Agent .63 h total on these three options, .09 h depth vs .20 estimated, integration .012 h. Estimate .08 h device.

#### 07:29 UTC • Medium DSA projections

1797665173 full framing, restored 192, all 128 rows and terminal state exact vs cold. FP32 teacher target text 126/128 (98.44%), KL .004900/.025881 above .003/.010. Divergent token indices 62 and 115. 18 individual KL above .01, maximum .06977 at output 119. Unlike the truncated case this has valid framing, so confirm with served history and isolate compression, even though top-1 passes. .0345 h device. Estimate .12 h CPU investigation plus .05 h device per configuration.

At P0 nine adjacent W2/W1 launches per layer account for ~44/76 ms (1797646683,1797648161). 609 µs control to ~406 with both omitted, ~67 µs available from W2 retention alone. Keep 288 BF16 W1 tiles per worker in L1, 48 activation tiles at a time, with entry and norm helpers placing input tiles. Target 110–165 µs per pair, 8–12 ms at T4096, preserving K order. 1296 rank mock descriptors, 712704 B maximum, 169.9M BF16 gathers, 497664 ordered tile MACs and 1.03M semaphore checks with UBSan, nine synthetic Blackhole objects. First candidate .15 h agent plus .014 integration vs original 1.5–2.5 h allowance. Estimate .025 h board smoke and .06 h full validation.

#### 07:30 UTC • Mixed-width boundary

d28afab69f0 345+8 checks passed. A 4096 prefix begins with 256 rows and then ten 384 windows on the short-context path. The first W2 can publish eight rows per helper concurrently with W1 consuming twelve, reducing the count to 23 programs without changing attention chunk sizes. Given 349–364 µs W1 and 368–381 µs W2 in 1797605626 at width 384, estimate another .12–.225 ms per layer, 1–1.8 ms/4096. Require all reference outputs and untouched tails. 144 rank descriptors, 48 bind_wide schedules, 256 splits, 3328 helper transfers under UBSan, four synthetic builds. Agent .14 h vs .30 h forecast for follow-on. Integration .01 h, estimate .02 h board. Separately running boundary rounding on the complete CPU tool exchange for a control, BF16 and 10/14 fraction bits, estimate .07 h CPU.

#### 07:32 UTC • Complete tool response

1797665298 (163 s). Both ordinary HTTP replies stopped at token 720, all IDs exact after 192 cached rows. 0/1440 host decode and 0/2 host prompt samples. FP32 free continuation prefix 62 tokens before first divergence, consistent with 1797665173. Run reference/tool_control.py with --reply pointing at this job to build a separate FP32 teacher using its exact response, then score the whole reply through the adapter. Estimate .04 h CPU and .06 h device. 128-decision CPU teacher at 23 fraction bits KL 0, 53.18 s, and 7 fraction bits only on combined block outputs .001749/.006841, 99.22%, 67.85 s. Thus unlike the truncated case even BF16 block storage alone can pass. Probe the actual two residual writes, projection operands, intermediate round trips and BFP8_B separately. A complete BF16 vocabulary adds 188743680 bytes/rank, .36864 ms at peak and restoring all mixed GDP adds a useful 3364 × 3072 × (2−17/16) × 31 = 300337920 bytes per chip for decode (.5866 ms), before subtracting any redundant stored copies. Determine impact before moving more bytes. Estimate .07 h implementation and .12 h CPU. No release decision from these CPU approximations.

CPU teacher for HTTP 1797665298. All 197 prompt IDs and both copies of the 720 output tokens checked by tool_control.py. First 719 output IDs become inputs. On all 720 target decisions including EOS, 708 match fp32 (98.33%). 132.35 s FP32 plus startup. Run unmodified model with session --limit 720 to measure served KL and cold/warm identity. 128-token CPU control with ten fraction bits at combined block outputs .000474/.002202, 99.22%, 75.90 s. error_budget.py CPU sensitivity series reuses only pinned checkpoint weights and the same fixed histories. One full FP32 comparison verifies every block and all logits exactly. CPU approximations do not reproduce the TT arithmetic between storage boundaries. .018 h code.

#### 07:35 UTC • Inline prefix state

1797665462 (.0531 h, includes loading). All 31 suffix lengths exact under 128/512/1024/2048/4096 traces including a continuation from 128. Every full, restored and split logit matched. Recurrent state and history of the inline checkpoint matched the corresponding explicit aligned stop, 31 × 32 × 4 × 2 rank-tensors. Extend the recorded-turn check to pass the launcher flag. Compare the prior 53.26 s warm and 104.638 s cold, all 80 generations and cache counters. The long stagger reference is 1797653528, 45 cases, 37269 solo/batch tokens. Estimate .02 h implementation and .25 h combined device. Check for any regression in previously verified terminal state, prompt cold/warm identity or host sampling.

Precision study clarification. Only the prompt uses BF16 residual buffers between layers (tt/prefill.py and tt/gdp/mixer.py). The actual decoder has FP32 intermediate residual buffers since the earlier wide precision work. The CPU BF16 perturbations on the continuation model sensitivity to a perturbation, not the current decode storage. On the complete CPU reply, 14 fraction bits on combined residuals give .00000227/.00000683 mean/p95 (69.71 s). With unmodified reference residuals, a BF16 head input alone produces .00000170/.00000800, and BFP8_B weights .00003861/.00015690. Neither isolated head approximation explains the measured adapter KL. Compare forced single-token ingestion from the first prompt token with ordinary prompt chunking.

#### 07:37 UTC • Ingestion comparison

For three exact prompt and response histories, compare the original prompt ingestion with a one-token prompt then traced B1 decode for each subsequent token. These are diagnostics only. Select the four largest divergences from the original scored decode rows, with the original unfiltered aggregate over all outputs. Capture each physical layer on replay, all four ranks, using the same bound programs without trace launch for those individual steps. Require bitwise equality to the ordinary full trace on every logit after capture. Estimate .05 h implementation (actual .035 h), .09 h device, additional ~20 s for the forced token prefix and 6912 rank readbacks. BF16 alone on both residual writes in all stages produced .002098/.012179 and 126/128. With head rounding .002167/.013028. Rounding matrix operands alone plus head .001932/.008048 and 128/128.

#### 07:39 UTC • Conversation capacity

56b49480182 and 70e153ba549. Ingestion host checks 347+8 passed. 1797665654 (.0742 h) 245760-token geometry with 983040 physical slots. All 3425 positions bitwise exact against 1797653163 and cold, 2017 on five recorded turns with restored lengths 0/1312/2208/7744/11776. Short 354 scored, KL .001265/.003938 and 98.87% agreement. Long 482 .002027/.004116 98.13%, agent 512 .002291/.008177 99.02%. After B16 capture 86679552 trace bytes per chip, free 25321472, free DRAM 730716160, largest per bank 90407296, minimum observed L1 margin 13696. 72 distinct static layouts. Final page and rotating companion traces pending. Aim to recover five rejected SWE tasks by letting prompts continue to 245760 instead of 131072. Cap stays 16384 per model call. Separate profile until all checks pass. Estimate .14 h harness changes and sizing. No release flag changes during the pending schedule comparisons.

Parallel efforts. T4096 pair and unequal boundary agents took .317 h combined. At 07:38 UTC start a pilot optimization for long index queries (1.5–2.5 h estimate) aiming to recover >.5 µs of 1.447 direct and 5.990 streamed at P811008, and investigate FP32 prompt residuals given the isolated BF16 write sensitivity (2–4.5 h). Each will need independent liveness, accuracy and speed verification.

#### 07:41 UTC • HTTP KV limit

Use one 245631-token request plus fifteen 49023-token requests, each allowed 129 outputs. With prompt + output exactly 983040 positions, every usable page must fit. Cold serial baseline, then all together using one saved recurrent boundary per prompt. Expect 980480 restored positions and 496 newly computed rows on the warm wave. Check counts, 2064 output IDs individually, preemption counter, all sixteen active, device samples and residency. No synthetic allocation beyond the release arena. At .11–.16 ms per token expect 108–157 s of cold prefill plus 16–21 s decode and 2–4 s warm after startup. Forecast .10 h device. Host dry run checks all sixteen first pages distinct and lengths per request. Host .04 h vs .14 for setup and calibration.

GDP BFP8_B alone with protected V plus BF16 head input and BFP8_B weights .001954/.007913 KL 128/128. Two writes and projection operands plus head approximation .002718/.011689 126/128, with GDP compression .002909/.012707 128/128. These component effects are non-additive. CPU studies leave live full protection controls necessary.

#### 07:44 UTC • Extended sessions and expert handoff

349 + 8 host checks. 1797665924 at 32K, extended pool with 16 slots active in the largest bucket. 512/512 complete logit rows equal accepted and cold. KL .002027/.004116, top1 98.13%. Also all 2560 rotating positions exact across 2/4/8/9/16 active users. Expose opt-in extended profile on the session entry points for validation. Keep the 131072 profile unchanged. Estimate .06 h including host tests, expect no direct speed change except admitting longer queries. SWE100 with this geometry admits 13 workers per prior sizing.

1797666108 (70e153ba549), .041 h elapsed. For B16 32768-marker comparison with row12_tall and depths 4/3, feedback control/stage4/stage6/repeat 19.9001/19.8813/20.0320/19.8884 ms. Exact logits, IDs and route histories across all comparisons. Paired sums saved 4.26/−133.19 µs for depth 4/6 across 28 edges versus .237 ms upper opportunity at 6. Forward alone lost 13.07/212.12 µs. Drop both early GDP schedules. No change to attribution of useful bytes.

CPU perturbations 07:33:24–07:42:16 .148 h elapsed for seven, .019/.019/.018/.022/.018/.020/.027 h individually. All three rounding modes plus GDP and head compression, .002277/.010458, 126/128 on tool-control. Same internal approximation with exact head .002303/.010976. In isolation BF16 inputs and BFP8_B head .000039/.000157. Prioritize upstream. No relaxation of accuracy requirements.

07:45 UTC. 350 + 8 host tests passed, .017 h. Extended profile exposed for explicit sessions and SWE, existing defaults unchanged. Additional GDP prompt structural study in parallel, estimate 1–3 h, aim at least 6 ms per T4096. For ordered append, measured 5.990 µs/query stream of which up to 1.17 µs/query in candidate service, near 1.27 µs with faster scanning and larger credits. Forecast .2–.5 µs/query at 811008 depending on burstiness. Compare 1797652907 and 1797666257.

#### 07:47 UTC • Router observation

1797666257, .033 h. At P811008 --hit-path got 7.396 vs 7.457 µs/query scan, 5.967 vs 5.990 in stream, last worker 1.347 vs 1.356 consume on the 8 real layers. Host 13.390 vs 13.010, below projected gain. Deferred paired run checks integrated effect.

Add exact selection readback at the four highest KL positions per control, estimate .05 h. Measure switches at the actual input with the same gate evaluated on CPU versus the device's top ten. The CPU route oracle on TT activations is diagnostic only. Count all expert selection errors against original FP32 IDs. No speed gain expected from observation itself. Prior isolated CPU residual perturbation went from .077671 KL to about .000005 when the original FP32 expert choices were held fixed.

1797666378, .025 h. All 16 T4096 sender snapshots exact. L5/L27 in µs, prefix32 7772.803/7548.746 to local delivery 7792.440/7597.680. Headers2 7748.826/7561.193 to 7839.755/7545.436. Join64-late 7829.736/7566.480 to 7832.159/7596.053. Fence8 delivery 7755.412/7613.411. Local delivery reduced one of the sender waits (75.31/75.37 to 54.99/57.28) but lost end-to-end. Keep control.

#### 07:49 UTC • Prompt state precision

085877e3be7 passed 351 + 8 CPU checks, .03 h observer. The readback now includes the high and low parts of the shortcut, all 512 device scores and 10 IDs checked on four replicas. Use reference.route_diff on each saved file. The recorded observation is outside timed serving.

Opt-in --prompt-precision compute for internal arithmetic and fp32 to also widen all three residual streams. BF16 token embedding and hidden operands, same TP collectives. Fused writes. A 4096 row prompt adds 216 MiB of workspace per chip, streaming at least another .03613 s of transfers at peak across the model if serialized. Expect a measurable cost versus .42 s plus a chance of passing tool-control, given the FP32 residual sensitivity above. Initial .18 h implementation against estimated 2–4.5 h including device work and tuning. Host mocks of 51 descriptor configurations across three modes, 81 SFPI object builds. Test extended physical arena with six complete teachers on all four chips. Estimated .06–.12 h for first comparison once admitted.

Short expert probes 1797666468/1797666521 at T128 (.009/.007 h). 20/22 matching snapshots respectively across L5 and L27. Paired tail16-third control 1595.62/958.27 µs on first, 1590.35/957.63 on second. Five-way route plus both 1557.00/935.72. Dot-five 1557.73/934.96 and dot-five-all 1545.30/929.40. Estimate .6–1.1 ms saved per 128 tokens if similar across 28 layers. Queue whole sweep. Resident row score 1797666502 .005 h, 702.0/699.9 cycles/page before/after versus 694.5 for K row, 697.6 paired. Under .04 µs/query, much smaller than the prior twin schedule. Exact packets, test row-pack before judging further.

#### 07:53 UTC • B1 column replicas

1797666547 (079e8b8808c), .0472 device h. Baseline and repeat at 6.3124/6.3109 ms, 32768 sampled. At lead 50k staggered interior staging measured 6.2520, 74.699%, forward 6.2425. 27/28 wins both, 56.55/57.54 µs summed program gain. Feedback W1 over these edges 36.63 to 34.27 µs, vs modeled 37.82 to 32.81. W2/TP 5.34 to 5.67. Controls with the old 54k lead, plain replica 6.2810, stagger 6.2811, ring 6.2977, no replica interior 6.3131. Ring50 went to 6.3756. All IDs, logits and selections checked. Unmarked trial queued. Estimate .09 h to integrate an opt-in setting, no change to model defaults yet. Aim 50–60 µs reduction versus sparse staging alone. No extra storage. Of 160 input columns only 147 hold data. Replicate 12 unrotated low precision columns in unused slots on the last bank, skip 13 columns including the final padding slot. Physical reads decrease by 38019072 B/step. Over 28 transitions move another 10418688 B of useful reads from GDP to the preceding experts. Identical whole-step floor.

352 + 8 host checks f7939319c88. CPU diagnostic tool-control without residual rounding but with operand and activation casts plus head compression did worse with GDP compression (.004041/.021655 126/128) than without (.002506/.010883 125/128). .018/.020 h approximately. Testing these perturbations on all 720 normal-stop reply tokens as well, estimate .2 h. The four replays took .1420 h combined. Actual FP32 prompt-state job pending.

First host sweep rejected --no-stagger-input, propagating 100 failures. Corrected the flag to use the same BooleanOptionalAction as its peers. No accelerator job used that revision. 1797666717 over P811008, .040 h. All eight layers match full selection and direct outputs. Ordered winners cut .114 µs/query from scan and .331 from post-scan. Index, attention and return together saved .440. Readback-included wall grew 1.701 (σ 2.485), so check integrated windows.

#### 07:56 UTC • Share long-prompt pilot reads

e109e061528. Staggered B1 integration .043 h, 353 + 8 host checks passed. 1797666861 (.0314 h) all 14 pipeline snapshots and both dual controls exact. T4096 L5/L27 µs, prefix32 7788.605/7590.294, lag2 7783.510/7539.019, push7 8033.279/7867.146, push6 8033.910/7851.557, overlap 8052.278/7929.372, lag2 overlap 8092.161/7937.006. Drop all push modes.

Pilot design .28 agent h vs 1.5–2.5 estimate. 1797652907 direct span 1.447 µs/query, pilot DRAM lower bound .768 at 8192 rows × 96 readers and 512 queries. For full windows from 262144 onward stage 240 of the 256 pages across the sixteen readers of each shard. Keep all original histogram contributions. Use storage at byte offset 131072 of CUTOFF until reduction completes, semaphores 8/9 separate loading and last use of these slots. Reader and multicast loader cores are disjoint. One-shot synchronization and no added L1. Interleave eight lane increments. Optional narrower exact cutoff histogram. Estimate .32–.56 µs/query for pilot, .4–.7 combined with band, .10 device h trial set. CPU 302186880 plans, 1080 reader simulations, 765001728 increments, 2160 half-reductions, 26 Blackhole builds. Retaining half the samples cost an estimated extra 1.67 µs/query in the stream, reject. Require eight real layers and seven paired windows before considering production.

#### 07:58 UTC • GDP publication at T4096

390fc4c3871, host 353 + 8. 1797666975 .0093 h isolated B16 L5/L66 startup. With network 14 depth 3 controls 539.43/433.81 and 539.25/435.91 µs, gate early 529.65/417.30, prime 535.33/426.79, both 526.40/417.56. Gate early restores route milestone from 67–68 µs to 55 and advances W2 end to 449/348 vs 463/362. Physical all layer check pending, estimate .3–.45 ms gain.

1797667009 .0178 h. Retain DSA down weights, 54 exact outputs and 12 exact caches over P0/12288/28672. Savings per layer in µs by T128 −5.68/−64.78/59.11, T512 47.18/50.82/52.71, T2048 253.29/304.80/219.33, T4096 578.09/657.22/627.17. Expect ~5 ms per 4096 from eight layers. T128 regresses at two positions, test T512 and up separately. Check L1, throughput and exactness against accepted profile, including new replica placement separately.

GDP publication .163 agent h vs 1.2 estimate. Latest sender model 6.1–8.1 ms potential for dropping repeated global synchronizations, 9.7–11.9 with 10% lower active issue for persistent headers. Predicted after overlap ~3–6 ms per T4096. Keep registration, first rendezvous on both links, local credits and CB15 dependencies. Wave p needs 32 local W2 workers. Each consumed all ranks through p−d, d=2 or 3. Those arrivals require remote W2 and therefore remote consumption through p−2d. The receive and notice rings wrap at eight waves. Retain every other schedule's original full protocol, including one-link plans. Separate option reuses packet headers after a 512-row period. An earlier T256 one-link stall was corrected with several concurrent changes so test two-link modes independently for liveness. 288 sanitizer launches, 384 synthetic four-rank schedules, 5184 positive and 5184 rejection cases, 42 SFPI builds with twelve identical disabled objects. Estimated .04 h device trial. No active production changes.

#### 08:00 UTC • Retain DSA output weights in the adapter

Estimate .06 h integration and .04 h measurement. The standard schedule selects 512/1024/2048/4096 token capacities for this trial. No retained weights at 128 or 256, no command change for the long-index profile. The 1024-row shape is relevant for conversations so check it with the extended arena as well. Projection workers hold each weight stripe for their entire assigned set of rows within the fused program. Test the 5 ms estimate from 1797667009 with the existing schedule and compare all prompt and extension artifacts. No projection weights held across programs.

First retain-down CLI test omitted the separate session options when reconstructing a conversation. The arena check rejected the missing prefix settings. The test now forwards them like the release harness and verifies the restored slots and consumption setting too. Parallel new investigations starting 08:00 UTC. Device stochastic sampler .5–2 h, GDP arithmetic 1–3 h, larger T4096 MoE change 2–4 h. Target the active time for real sampling controls, fewer expert selection changes against fp32 and >10 ms T4096 reduction respectively. No device concurrency.

#### 08:03 UTC • Latest precision and staging checks

45278a9a1dc. 354 + 8 tests passed, .034 h including the failed round trip and fix. Reference tool-reply exact 720 positions reproduces all CPU logits. With an approximate head alone KL .0000278/.0001346 and 99.58%. FP32 residual with operands, activations, GDP and head casts .001500/.007338, 98.89%. Removing GDP compression .001636/.008483, 98.61%. Also approximate the two residual writes in BF16 and KL reaches .002303/.012446, 98.47%. These are simulations using the same precision throughout. The serving path already retains more precision in decode.

1797667074 .0625 h, marked B1 C32768. Feedback control/repeat 6.3124/6.3450 ms. Staging W1 tail/W2/both on earlier GDP after 52k cycles gave 6.3126/6.3230/6.3320, and after 48k/56k for both 6.4402/6.3396. Later52 and table52 6.3320/6.3130. Eight GDP, attention and expert triplets saved 18.51/15.70/1.45/−107.39/−.25/2.48/19.53 µs respectively against control midpoint. With table52, QKV projection 37.67→32.68 µs. Stage savings ≤ control spread on whole step. Unmarked rerun queued. All compared logits, IDs and external routes matched.

PACK blending. Resident sample 1797660531, 694.78 cycles per page for MATH vs 504.05 for PACK and 537.24 changing ownership. 4160 pages save at most 1.15 µs/query at P811008. Expect .55 after credits, 2.8 s over a million tokens. Require same readback across 8 real layers against direct reference, then compare 7 paired windows.

1797667299 (84b3fec54e4) .0331 h, eight P811008 layers exact. PACK vs MATH 1797639473 scan 7.684 vs 7.847 µs/query, stream 6.231 vs 6.395, index 9.677 vs 9.788. Last scanner issue 1.776→2.305, wait 1.743→1.420, consume 1.897→1.541. Only .163 of .55 projected scan gain. Readback wall 14.330 vs 13.777. Run paired windows and repeat on the faster skewed reader with sparse table, team refinement and rank window before deciding. Tool-reply CPU exact/fp32/full/live cases .0379/.0353/.0358/.0330 h respectively.

1797667419 (45278a9a1dc) .0592 h. All 28 T4096 routed layers exact across four chips. Prefix32 brackets 212.738/212.334 ms. Earlier odd group reads by 8 or 16 gave 211.264/211.879. Register shortcut alone 212.553. Together lead16 and register 210.567 ms, 23 wins, paired sum gain 1.969 ms with approximate 95% half-width 1.022 ms from between-layer variation. Compare to the remaining projection schedules on the same aggregate metric.

#### 08:08 UTC • GDP source precision

GDP precision study took .122 agent h including .056 h CPU sensitivity, estimated 1–3 h. Use Blackhole packer's rounding to ten fraction bits on intermediate sources. Keep full state and carry. Compact V shares its activation tile with Q, K and gate, so V would also round before innovation. For the 32 GDP layers with protected V, tool-control/stagger-0/tool-reply CPU estimates for update RMS .005494/.005634/.005435 to .005184/.005333/.005110. 31/31/32 layers improve respectively. Estimated .28–2.84 µs step cost for 12 pack updates per compact head. CPU mocks 145 descriptors, 4 negative tests, 17 C++ configurations × three builds and 3043 packs per build. Estimate .02 h to test on layers 0, 32 and 70 at positions 0, 17, 235 and 511, comparing FP32, B1, B16 and T512 with BF16 weights. Test different serving paths only if it has a measured effect. Off by default.

1797667633 (45278a9a1dc) .0345 h confirmed the Unicode fix over the API. Tool mode both buffered and streamed matched the exact 51 sampled IDs, 52 streaming events. The text was x∈I∩J ⋊ C y⁶ and all 102 decode steps sampled on device.

#### 08:10 UTC • B16 sampling costs

c1f99e3bd57 host 354 + 8 passed. Sample decode is already entirely on device during both large evaluations. GPQA198 187257 physical B16 steps, SWE100 r1 168347. B16 single-logit-read lower bound 8.192 µs vs 88.96 greedy, 106.11 stochastic fixture and 186.93 on frozen benchmark logits at temperature .8. Compute region score first and recover the first tied ID only in the winning region. Rotate pages per pair of rows with an XOR permutation. Preserve page order at reduction and exact seed, transformed score, min-p mask and vocabulary order. Estimate 20–35 µs reduction per physical B16 step, 7–12 s in aggregate in the two large runs. Host simulation covered B1/2/3/7/16 and penalties. First live run .01–.02 h estimate, four corpora at T=1 and min-p .005, eight groups each. Compare smaller batches, penalties and actual B16 trace if beneficial. Budget .1–.13 h for the trace. Use the unmarked setting inside the sweep while preserving the launcher's paired profile check.

#### 08:11 UTC • Integrated sparse attention

9a90381e6fc, 355 + 8 CPU tests. Sampler work .177 agent h against revised .45 estimate. Simulated 47185920 logit and history entries, decisions and positions. Disabled scan/reduce objects byte-identical. GDP route study .057 h against .18, simulated one GDP update on each of 20 edges and recomputed shared FFN. Rounding reduced rank-10/11 score gap RMS across all three CPU cases. Selection disagreements tool-control 98→104/6480, stagger-0 214→209/12800, full reply 273→234/18320. Actual TT replay needed.

1797667758 .0303 h. Six prefixes, 42 exact results and six exact caches. Additional rolling projection cost per 4096-row attention layer at P0/4096/28672 5516/3065/3049 µs. At P81920/196608/200704 the savings are 1544/1551/1480 µs. The scan switches to multicast at P32768. Over one million rows the first 8 chunks cost an estimated extra .215 s, against ~3.0 s saved across 248 later chunks. A dedicated early 4096 trace would recover <.1% of that prompt, using the same trace arena as the BF16 KV pool. Keep ordinary short buckets and test a single T4096 trace with skewed relay, sparse lookup and team refinement, plus the tested TP index packets. Forecast .10–.14 board h for full prefix with carried recurrence checks and 512 teacher steps against FP32.

#### 08:13 UTC • Full T128 schedule

The 28-layer sweep 1797647647 established 35.7316 ms for the full64_late2 control and 33.1604 for tail16-third. In 1797666521 the two layers tested improved by a further 45/28 µs on dot-five-all. Test active-row read, gate splitting and combined schedules against both controls, including all TP replicas, with 11 iterations in both forward and reverse order across layers. Forecast further .6–1.1 ms if both endpoint layers are representative, estimate .05 h preparation and .06 h on device. Share exact definitions between isolated, whole-model and serving configurations.

1797667867 preliminary unmarked sampled 6.1509/6.3100 ms at 4K/32K, 74.062/74.013%. Against 1797647431 this saves 67.7/56.8 µs. At 32K forward alone 6.2860. Earlier DSA expert staging only, B1. All 31360 selections match in each unmarked leg.

#### 08:15 UTC • T4096 expert tiling

ffc300bb9d7 short variant table passed 355+8 host tests. 1797667867 .0358 h passed. Marker effect 32K feedback −.0019 ms and 4K +.0032 ms. Feedback 32K marked slices against useful floors in ms, GDP 1.918085/1.367525, DSA 1.086509/.574104, dense .363432/.294960, MoE 2.385147/2.015804, head .519450/.417804, sampler .040099. The DSA floor includes 52428800 bytes moved from the next expert. Additional parallel design and bounds for remaining B1 GDP and DSA gaps, each estimated 1.5–3 h and aiming at ≥.05 ms/step.

On T4096 the fused expert program has 107 active workers. Use the other three to gather a latent row in one 1536 B transaction instead of eight 192 B reads, convert layout and send each of eight stripes into the corresponding W2 worker's retired storage. Notify only after the write fence. Credit every four groups. The measured L5/L27 W2 reorder and publish cost .98/1.06 µs per group. At .8–1.2 µs/group saved on real routes expect 11–17 ms raw, 5.5–8.1 ms exposed at T4096. Stage one .23 h of 2–4 h estimate. CPU checks include 619 prior T4096 descriptors and 174 T128, 140 data mover and 30 TRISC compiles, ASan/UBSan on 84 real lanes and 42979 groups across five schedules. Predicted L1 unchanged at 747648 bytes profiled. Test L5/L27 against matched front_mix and three peer requests, then full-layer checks. Estimated .04 h and .08 h on the board.

#### 08:18 UTC • Prompt expert projections

1797667997 .0639 h. A/B 28 expert layers at T4096. Prefix32 and repeat 212.862/212.154 ms. Front mix with 16 rows of lead took 202.223 ms, saving 10.284 ±1.094 ms, 28/28 wins. With replicated columns 202.473 ms. Front mix at the original lead 203.720 ms, 202.574 with replication. No clear evidence for replication here. Check earlier launch, then measure T4096 on the selected projection and helper schedule.

1797668227 .0288 h. L5/L27 T4096 matched 18 sets of intermediate snapshots. Paired column reads with early half plus gate notification and input mix finished at 7483/7218 µs against 7583/7239 for front-all-mix. Replicated input and shared overlap at 7598/7295. Full early overlap 7545/7249. Upper opportunity implied by 162/182 µs earlier completion of the gate inputs is 4.8 ms with no hiding. Endpoint extrapolation 1.69 ms more than front-all-mix. Trial all 28 layers including a no-replica control, lead16 and three peer reads. Estimate .03 h host and .07 h board.

#### 08:21 UTC • B16 attention return

1797668330, .0261 h. All 32 sets passed KV, index writes, output replicas, reference and schedule checks. Single L5 B16 mask 0→15 at C511 179.765→164.787 µs, C2048 188.958→173.524, C4096 213.987→198.603, C32768 311.647→296.346. At C32768 duplex alone saved 6.417 µs, double buffers 1.671, scattered return 3.427, sender state 2.107. Expect .12 ms for the eight attention layers combined when not hidden by adjacent programs. Test inactive rows, integrated full stack and final address on extended profile. Synthetic 16 × 245760 tokens of history need 3.75 GiB/cache tensor plus .9375 GiB for the index. Allow 48 GiB host including replicated uploads. Latest MemAvailable 81 GiB, check again at launch.

T4096 column sweep code passed 357+8 host checks, .021 h through hooks.

#### 08:22 UTC • T4096 expert residual transfers

Use spare NCRISC on all 16 helpers for hidden reads into the same two slots, or prefetch on the primary mover. Signal TP midpoint after the first four-row group at lead 28, preserving all 64 waits and checking that no pulse may race inside the window. Baseline L5/L27 peer3 early/middle receive to combine 96.6/96.4 µs, expansion to combine 34.54/34.58. A four µs reduction alone saves <.2–2.1 ms. Joint TP and helper improvement 3/4 µs with 1.2 µs/group from tilers forecasts 10.1–10.7 ms vs front_peer before accounting for resource contention. No launch or buffer growth. Stage two .12 h vs estimate .25–.5, including descriptor comparison with 715 existing T4096 plans, 192 new helper cases, 60 data movement builds, 576 ASan/UBSan delayed transfers and 48 sender/link/rank/chunk tests. Board estimate .04 h for endpoint layers, .09 h for all 28 if exact.

#### 08:23 UTC • Route sensitivity by input region

A BF16 cast after block zero alone was sufficient for .07767 KL on the truncated history. Identify when precision matters by casting just the prompt or just the subsequent rows. Keep full sequence lengths, use all FP32 products and state thereafter, report changes to the rank-10 sets separately by region. One region's new expert counts can change the other region's BLAS reduction order, so count those effects too. Two regions × cut prompt 127 or normal 197, estimated .15 h CPU and .025 h scripting. All 27 synthetic region splits passed including first/last nonempty, whole-tensor and unchanged out-of-range bits. This experiment does not replace a TT measurement.

Helper work .376 h in total, 358+8 host checks passed. During the first commit the import hook observed concurrent edits to REPORT.md and reference/perturb.py after reporting no test imports. Stage those changes together and run all hooks again against the stationary tree.

#### 08:25 UTC • B16 startup and B1 recurrent overlap

1797668425 .0745 h on tall projection with attention depth 4 and shared depth 3. All five comparisons exactly matched forward and feedback IDs, 4194304 logit and 107520 route elements per leg. C32768 sampled medians in order control/norm/norm+both/tile/tile+both/repeat 19.8971/19.8696/19.4757/19.5920/19.4777/19.8894 ms. Norm+both saved .41755 ms against bracket median average. 28 expert markers account for .3990 ms (.1121 after eight attention layers and .2869 after GDP). Forward advantage .4039 ms averaged across trials. Flag interaction substantial, with tile alone saving .259 ms inside E vs .381 combined. The route sets here imply 13.3488 ms useful DRAM and 68.54% for the winner, distinct from 14.0 ms on the original sweep. Compare startup on its own before selecting a default and measure unmarked. Long attention remaining .4–1.2 µs per query between streamed selection and KV fetch at P811008 suggests 3.35 s potential at 1M. Separate CPU design, 1.5–3 h estimated.

On B1, 28 GDP programs can begin normalization and Gram products once the 512 Q,K channels arrive, repeating the temporal convolution for the other channels on the same 6 heads. Reuse three history entries, add 2048 B to CB22 to distinguish the QK-only and full current entries, all 5 popped after second pass. Compare V computation either side of Gram. Eight FIFO models give 2.025–5.022 µs window, median 4.546. Allowing 1.8 µs extra work forecasts .054–.077 ms net per step. Estimate .6–1.3 h, spent .169 h on implementation and checks including 20 synthetic Blackhole builds, 81 layouts, 2592 writers and 576 sanitized head schedules. Budget .005–.01 h per isolated test, .025–.04 per integrated test. Target byte identity of all updated states before timing.

#### 08:27 UTC • B1 sparse expert staging

Split CPU trial, 514 decisions including the two sentinels, cast only prompt after block 0 .050849 mean, .200837 p95 KL and 96.11% top-1. 160 prompt changes of expert set from L5 on, 1703 changes on subsequent inputs beginning at L12. Cast only continuation .060278/.214059 and 95.33% with no prompt route changes and 2059 continuation switches. Widening just the prompt will not address both effects. The QK latency trial passed 360+8 host checks.

At 32768 earlier uncoordinated staging in 1797662349 displaced the last score from 70.34 to 86.85 µs. Instead use one cohort of 3–4 scan readers and two completion counters per relay. After the last key read retires on each cohort, 18 relays stage 24/32/40/48 of 80 tiles. Delay the remainder through KV, preserve old timer for dense or inactive. Near-column mapping reduces estimated peak 7–9 to 4–5 stripes/link. At 340 GB/s and 4 µs drag, estimate .122/.099/.072 ms saving per step at C32768, .120/.093/.065 at C4096. With the original map just .023 ms. CPU validation included 60 descriptors with 60 rejected combinations and 24 prior schedules, simulations of 18 complete decodes, 10 byte-identical disabled kernel objects, sanitized playback of 77549445 ordinary events and 2952000 expert packet addresses and barriers. Board estimate .035–.06 h per paired sweep.

#### 08:29 UTC • Joint B16 bound

b915ce44ede CPU 361+8 tests passed. B1 expert staging study spent .217 h against .5–.9 estimated, including 3515 prefixes with 5013 pairs of mover phases. CPU region perturbations .084 h elapsed for all four. The complete framed prompt shows .000688/.003252, 99.22% when only prompt is cast and .000941/.005739, 98.44% continuation-only. Pass for the diagnostic single cast. Real TT full framing remains open. A separate CPU investigation (1–3 h) will examine which hardware summation or conversion boundaries matter most.

1797668693, .0423 h, exact 8 sparse heads and ID sets. Folded score mask vs 1797652907 at P811008 adds .066 µs to scan, removes .043 µs from selection after scan, adds .120 µs total to device panel. CPU timings unstable (+6.28 µs/query, including L57 +29.33 versus −.024 on the device). Require the queued paired time before a decision.

The isolated 8 × 15 µs from attention and .418 ms from the combined B16 router startup suggest .54 ms net at C32768. Measure each and the combination against bracketing controls without profile events, including with and without pre-staging. Compare exact routes, logits and tokens through the same adapter. Expose opt-ins on HTTP and the sweeps for verification. Target .04 h host and .09 h board.

#### 08:31 UTC • Admission of long prompts

0f668190b06, 363+8 tests passed, .038 h. 1797668847 .032 h, 20 exact snapshots. Assist-early L5/L27 7509/7263 vs 7584/7221 front-all-mix and 7524/7235 columns-full-early. Starting the gate earlier had little effect after the remaining shared work. Other assist schedules 7543–7581 and 7235–7317. Existing column, peer and helper comparisons will decide. 1797668962 B1 32K measured .0297 h with markers, feedback 6.4434/6.4388 control vs 6.4574 heads and 6.4287 split. The 28 expert→GDP notifications save only ~11 µs.

Current --finish-burst leaves two prefill chunks inside the first-to-last response interval of a long 16-request queue. With no prefix reuse, each waiting 4096-token chunk already allows 16 steps before that prompt's first token. Borrow these credits from a cold prompt only when a single running reply can complete within them, at most 128 steps, skipping partial, preempted and KV-held queues. Same 16-step default, 96 maximum when prefill has started. Using 1797655035 solo durations, T32768 × 16 at 128 outputs predicts 76.06→157.37 tok/s/user, 39.014→38.151 s mean completion, TTFT 37.344 and wall 71.814 unchanged. T4096 and 160/512/2048-output projections unchanged. Potential cost of deferring the start of a prompt that gets canceled or preempted while waiting, bounded here at about .81 s. This changes neither outputs nor the decode graph. Check exact IDs, TTFT, aggregate and per-user response times on HTTP before adoption. Estimate .045 h host, .12 h server.

#### 08:36 UTC • Dense FFN and integrated candidate

27754774de1 365+8 checks passed. Scheduler planning .026 h and .022 h in tests and hooks. New T128 GDP handoff study in parallel aims for .96–1.57 ms across 32 layers by sending 32-row blocks through W2 and TP, estimate .45–1 h. 1797669070 .0339 h. Lagging particular heads saved only .972 ms across the 32 GDP layers in isolated measurements (two orders). For 12 uninterrupted T4096 pairs alternating first trace, control 425.2215 ms, lag 430.6323 ms, mean benefit −5.4107 ±6.4694 ms at 95%, median −.977, three wins. Identical logits. Leave off.

1797669193 .0467 h. All 300 intermediate comparisons exact, 100/100 replay checks. Sum of four dense layers for T128/512/1024/2048/4096, µs. Pipeline 1 bracket means 1505/2812/4725/8443/16235. Whole panel reads 1492/2834/4565/8147/15590. With fused activation, full packets and a 72k-cycle W1 lead 1376/2716/4452/8162/15636. W1 lead won both orders against control at all five sizes. Whole panels without fusion were .014/.046 ms ahead at the two longest sizes on one measurement, <.02% of total. Use the repeated schedule for integrated checks. Layout high water 749568 B. Host implementation about .025 h vs estimated .03.

Stack first measured candidates at fixed precision. T128 tail16-third, T4096 front_mix16, retained attention W2, faster dense, B1 staggered projections and sparse lead 48, B16 tall projections and queues, duplex return, early routing and priming with normalization staging. Run all layer comparisons, fixed-precision prompt and concurrent teacher replays against previous verified logits. Relative to 1797646190 expect ~2.7/16/128 ms for T128/4096/32768 if benefits add, including 5 ms still to verify for retained W2. Estimate .03/.05/.05 h on device. These flags are explicit throughout the queued runs. No default or precision changes while the comparisons are in progress.

#### 08:39 UTC • Same-step timing

44a91d0f6fe host 366+8 checks passed. Earlier evaluation host-gap estimates were negative, −.835 ms GPQA198 and −1.211 ms SWE100. Their reference timings see the same bucket and comparable KV positions but not the active expert unions or the same initial tokens. Add opt-in hardware timing to real sampled steps for higher-quality accounting and direct identification of dispatch gaps. In the lookup reader, issue a 32-byte write to the unused final eight of 32 token words after the token read barrier. This is the only reader of that tensor before the sampler. The existing write barrier is after the TP exchange. In the sampler reducer, read the low wall-clock register immediately before the existing token and position stores. This preserves all 16 live IDs and adds no new program, host transfer, synchronization or buffer. Ideal 32 B/512 GB/s .063 ns, one 32 B payload cycle, plus instructions to read and place the stamps. Assume <2 µs incremental device cost, ≤.04% of a 6 ms step. Check that the timestamp and batch survive async transfer, wrap and slot reuse. Relate end minus start on one chip to observed cadence on long runs, allowing for dispatcher, launch and tail excluded from that interval. Compare identical decoded tokens, prefill and host throughput. Estimate .10 h host and .08 h server. No model change when disabled.

#### 08:42 UTC • Real KV bank distribution

Decode clock 367+8 CPU checks passed including signed low word, wrap, changed padding, count mismatch and delayed token read. 1797669364 .0589 h paired digits, 35 exact output sets and seven cache matches. Single minus paired at P32768,81920,196608,200704,262144,811008,1044480 +.007/−.071/+.102/+.104/+.103/+.161/+.044 µs/query. This is about .8 s per million before competition with rank and order optimizations.

1797669576 .0167 h, full seeded DSA at L5 C1048575. Control 409.162/410.334 µs vs KV phase 382.044. Projected saving .222 ms, vs prior .214 estimate. At 32768 only 131.187/131.375→130.646. All cache and output comparisons passed. For real correlations use eight 811008-token traces from 1797603235 with exact captured BF16 index keys and queries. Historical KV for this replay was recorded in compact form, decoded into BF16. Timing depends on the selected IDs and physical placement. Use the one-million BF16 arena with arrival-ordered page numbers and XOR layout. Compare ordinary versus phased versus ordinary, with packet indexing and the earlier TP control still present. Test every cache element including NaN sentinels, every ordered selected ID, heads and FP32 comparison. Estimate .04 h host, .08–.15 h device.

#### 08:44 UTC • Exact sparse rank

1797669637, .0392 h. Joint pair scoring and short packet versus 1797639473. Eight captures passed, scan .175 µs/query earlier on average, post-scan .031 later and entire device panel .162 earlier. Across layers panel stdev .127. Host readback 1.196 µs/query later. Compare through the integrated window timing with sparse table, skew, team and rank.

Direct rank uses two coarse counts and a certificate on the whole list and tail, repairs near ties, emits chronological winners and falls back to the original selection on failed repair. Keep all exact thresholds, IDs and ordered outputs. Estimate 1.5–3 h for design and trials. CPU implementation and checks .25 h. Maximum opportunities .226–.460 µs/query vs rank-window and .048–.090 vs fused-window with chronological source order. At 1M the first estimate gives 1.42–2.89 s on 786432 positions × 8 layers. See tt/dsa/prefill/MULTICAST.md for the 4096 captured-query and 30000 synthetic cases. Real 8-layer plus paired 7-prefix check estimated .12 h on the board. A separate .029 h within .06 estimated adds scan markers on two spare groups of words in the profile-only row, preserving the zero count indicator. Mocked 512 records and 1536 corruptions and compared non-profile mover objects. JIT text size is a risk.

Direct rank code passed 367+8 tests. First commit hook trimmed one trailing space in this report. 1797669779 .0445 h pilot burst and pair. Rolling saved 1931/2065/1701/2038 µs per 4096-row layer at 32768/262144/811008/1044480, exact 28 outputs and 4 cache checks. Unrolled 15.326 µs/query at P811008 vs 14.738 on 1797663256 with sparse tables, team and skew. Keep the latter as the comparison point.

#### 08:45 UTC • T128 GDP

The serving path uses depth 8. A first GDP layer and mixed layer in 1797633297 required about 395 and 361 µs each. 1797655009 mixed 349 vs 358 for two extra preparation options. Trial a 32-row scan through W2 with two-link TP handoff, paired entry and earlier interleaved reduction. Reuse current CB layout and keep the weighted intermediate at the original precision. Estimate .96–1.57 ms improvement over 32 layers. Preparation .20 h vs .45–1 h estimated, including 432 control and 2592 trial mock descriptors, 43 synthetic device objects and six byte-identical disabled objects, 24768 sanitized scans and 3072 randomized four-rank schedules. Verify FP32 layers plus all control state, history, residual and update bytes. Next dynamic sizes, carried state and all-layer paired timing if favorable. Board estimate .04–.10 h.

#### 08:49 UTC • Served timing

The task benchmark can overestimate the step when a particular batch routes to cheaper experts. Pair wall clock registers with the same step instead. Join adjacent steady sampled submissions to each readback by adapter start timestamp. Reject inconsistent physical buckets and overlap, count missing readbacks, exclude ≥3 s submit gaps to guard the 32-bit clock period. Report both the submit and device periods to test 1.35 GHz and the portion of the latter outside lookup through sampling on one rank. No direct speed gain intended. CPU checks include wrap, missing and corrupt records, host exclusion and idle periods. Reader .03 h vs .06 h estimate, board test pending.

GDP 1797669939 took .045 h. Direct eight with lag, compact local reads and x24 measured 3629.914 µs vs 3769.966 and 3749.924 control, compact alone 3712.827/3693.895 and x24 alone 3810.939. Adding k2 to the winning combination gave 3708.866. Follow up with 12 cold pairs, up to 4.16 ms potential saving (.03 h). Expert inactive-lane test 1797670101 (.012 h) passed all four layers and masks. For twelve active users, short vs bypass saved 1.41 vs 6.67 µs/layer on average, bypass won 11/12, at nine users 14.12 µs in favor of bypass, at sixteen just 1.57. Expect .187 ms at twelve, check on complete 16-lane schedules.

#### 08:52 UTC • T4096 peer reads

1797670143 across all 28 expert layers at 5 repetitions. Prefix32 bracket 213.581 and 213.400 ms. Replica with mixed reads 204.373, peer only 202.092, front + guarded peer 193.694, front + three-way peer 192.522, all 28 faster by a combined 20.969 ms, nominal cross-layer 95% interval ±1.942 ms. All expert output comparisons passed. Device .067 h. Next hold every non-expert program, data and workspace fixed in two full traces, check history/state and terminal values, and measure 12 cold pairs in both orders. Bound 21 ms, estimate 12–21 ms. Combine with 16-row early release to check a further ~1 ms. Tooling .027 h vs .06 estimated, device estimate .044 h each. In parallel estimate 1–2 agent h each for pipelining reductions and improving routed latent precision, .12 h for suffix support.

#### 08:55 UTC • Long agent position isolation

At 33811 the original reference retained only logits and tokens. Extend the ingress and router check to accept per-layer FP32 goldens saved only on the final 512 rows. Map the actual high-KL observations by absolute position, require a strict one-to-one match and fail on missing positions. Retain all earlier checks. Recompute the same input under a 9.5 GiB anonymous memory limit. Before using the new goldens check exact equality to the existing FP32 result. Estimate 1.2 h reference + .12 h device for prefix length one vs full ordinary admission. Position checks and wiring .03 h.

#### 08:57 UTC • Vocabulary bandwidth

B1 projection 519.715 µs at C32768, of which 417.792 µs would suffice to read the 213,909,504 B of BFP8 weights at 512 GB/s. The demonstrated machine throughput near 475 GB/s would take 450.34 µs, leaving about 69 µs for launch, startup, normalization, writes, reader imbalance and saturation loss. A 32-tile window takes four 8704-byte requests on Blackhole. In 48 tiles four requests can each move 13056 B. That is 512 versus 768 issues per reader. At 8–16 issue cycles each, expect 1.5–3 µs from loop work alone. Reducing load bubbles by a quarter would be worth an additional ~15 µs. Also check shorter queues given potential for contention with 32 readers. Retain exact accumulation, placement, full logits and live FP32 checks. Estimate .10 h implementation, .025 h board.

1797670386 (.047 h) on eight real P811008 panels. All heads and rank-local IDs exact. Against 1797652907 the shared stream took 6.005 vs 5.990 µs/query, complete index 8.976 vs 8.974. Score wait 2.221→.073 and consumption 1.356→.856, but issue including reservation rose from 1.029 to 4.636. No benefit vs the simulated .28–.37 µs. Paired replay pending. DSA TP partial CPU experiment, 99 SFPI objects and unchanged disabled builds, 386M measured values and scaled FP16 fit. Mixed tool-control KL .003003/.01171 vs .003041/.01398, cut stagger .20498/.96106 vs .22530/1.04867. The local error improvement did not carry through the complete model, leave off. Routed latent operand simulation L5/27/66 .00199/.00194/.00190 relative error → .00029/.00025/.00024. Investigate after the projection tests.

01e647dd7e0 vocabulary pipeline tooling .065 h before board timing, 372+8 host checks and five additional standalone Blackhole DM builds passed. d87f99d86e5 suffix checks 371+8, reference started 09:00:29.

#### 09:01 UTC • Million-token KV pages

1797670555, .100 h. Physical bank XOR of bits 5–7 with 9–11 applied to low row bits, K and V only. No additional DRAM. Matched 50/50 partial and whole updates, residual and normalized inputs. All 10 full caches bit-exact after inverse permutation. Against the matching 4096-row trace, savings by prefix in µs per layer were 0 +17.9, 2027 +22.5, 28672 +407.0, 32768 +597.2, 81920 +1583.6, 196608 +3767.9, 200704 +3868.8, 262144 +2796.7, 811008 +4638.6 and 1044480 +3948.8. P262144 was 39040.691→36243.958. An early status compared with 43142.114 which splits the same problem into separate 512-row trials. Linear interpolation over 256 chunks × eight layers gives 7.11 s saving on the seeded distribution. Real bank concentration and projection overlap may differ. Compare on captured inputs and check all expert routes against 1797646932 in complete decode. Test only on the one-user million profile with 32-row pages, BF16 KV, page XOR, TP history 8 and assembled packets. CLI .021 h vs .04 estimated, device .08 h estimate. Retain only if full-path benefit.
First CPU run caught an unmocked DSA import from the adapter before any device package loaded. Added its cache to the other mock components and test the phase switch off, on, off through configure_weights.

#### 09:04 UTC • Decode routed projection

FP32 trajectories show that small residual perturbations can change the tenth selected expert and then amplify over subsequent layers. Reuse the gate's two BF16 activation components for the latent projection, independently send the projected result to W1 as FP32 rounded to ten fraction bits. Retain the existing gate calculation. Extra FPU floor per latent worker B1/16 1536/3072 cycles, concurrent with the gate. Extra 2 KiB persistent and 24 KiB on W1. No extra weight traffic. Projected B1 +.05–.18 ms, B16 +.12–.35 ms. Test against all FP32 layer checks plus require exact gate scores, ID sets and mixture weights relative to control across ranks. Hardware estimate .04 h per probe. CPU preparation and compiler validation ~.22 agent h with .04 h launcher budget. Control pilot reproduced 24,576 captured B16 gate logits. Mode three with rounded TP and activation stages at 20 boundaries reduced RMS errors in the 10th–11th score difference from 248/252/228 to 200/203/190 ppm (framed / cut / generated) and changed expert sets on 52/99/127 rows vs 54/104/152. This is a local error test. Teacher divergence and served replay decide whether any new precision is justified. Paired diagnostics tested with mocked tensors, 15 passes and 75 corruption rejections.

991d10babd3 passed 373+8 host tests, 223d57e0476 374+8. Successful disabled-mode compile checks on the routed paths. Mode 3 queued at one and multiple users. The alternative scale to be tested for TP partials has its own 16-bit range requirements.

#### 09:06 UTC • Early expert reductions

1797670917 (.083 h) first HTTP cohort trial. All 93 responses identical to 1797647996 by text, seed and usage. At T4096, B16 TTFT 4.8768 vs predicted 4.74, per-user 35.482 vs 36.55 predicted. Total wall 11.385 vs predicted 11.05 and previous 11.845. T32768 per-user 77.496, TTFT 37.746, wall 72.503. Faster than simple 1:16 in user stream cadence, similar total wall. All timed steps device sampled. An exhaustive CPU check (.008 h vs .025 h) of single-chunk response groups with either one or two steps per insertion forecast up to 39.57/s for groups of eight, seven and one vs 36.61/s for two groups of eight, but 11.80 vs 11.03 s wall and 4.85 vs 4.73 s TTFT. Keep equal-width cohorts pending exact HTTP token review and the comparison with the fixed-policy runs.

At T4096 the front_peer schedule moved completion toward the last expert group. Initiate a 64-row TP pull after half a sum panel, optionally permit normalization on the first 64 arrivals. The original link ordering, credits and packet counts stay intact. Expect 1.7–3.25 ms over 28 layers in isolation, up to 9.3 ms when combined with a .5 µs per-group faster lane. Agent preparation .20 h vs 1–2 h budget for both this and the next weight-stream trial. ASan, UBSan, 48 transport cases, 1344 helper schedules, 2.62M packet arrivals, 79 compiled kernels, 859 unchanged descriptor cases. Estimate .05 h device for the two-layer isolated trial and .09 h for the matched 28 layers.

#### 09:09 UTC • Exact HTTP comparison

985bc4800b0 passed 375+8 CPU checks. Add a release HTTP validation switch and serving.compare_sweeps to verify every token, seed, text and usage record against the matching control, and report timing including the median worst client gap and maximum gap. Estimated .06 h analysis tooling, .034 h to implementation. Exercises 93 clients and 11904 output tokens per server. For B1 T128 the first-event latency on 1797670917 was 63.05 ms, 49.31 ms inside adapter prefill and 13.75 ms elsewhere. The ID option echoes prompt IDs on event one. Exclude these diagnostic sweeps from release TTFT.

#### 09:12 UTC • Combined fixed-precision candidate

44d0ffa1535 passed 377+8 host checks. Paired controls 1797671216 and 1797670917, .083 h each. On both --verify-ids runs, eight sweep points, 93 clients, all 11904 IDs, text and usage identical. The fixed control timed 16-user T128/4096/32768 at 51.609/29.933/32.829 tokens/s/user. Cohorts and finish bursts measured 51.580/35.482/77.496. TTFT .2925/5.3175/38.1957 vs .2852/4.8768/37.7461 and wall times 2.758/12.152/73.312 vs 2.752/11.385/72.503 s. Median of worst per-client gaps 32.6/457.7/496.4 vs 26.3/453.7/453.4 ms, max 50.7/460.0/500.0 vs 56.9/456.0/462.3 ms. Host 0/381, 0/367, 0/2032 vs 0/381, 0/282, 0/2032. The 4K gain comes from larger decode groups. At 32K the number of steps stays constant and scheduling moves most prompt work outside active generation. Runtime variation accounts for part of the total difference.

Stack the fixed-precision candidate from 08:39 with front_peer (+10.7 ms per 4096 rows projected vs front_mix16), --cohort-decode and --cold-finish. Expect T128 prompt −2.7 ms vs control, T4096 −26 ms, T32768 −.20 s. B1 decode aim ~6.25 ms (32K), B16 ~19.4 ms, cohort-assisted T4096 ~37 tokens/s/user. At 32K the waiting-cold limit should shift the remaining two prompt chunks outside of streaming, for ~156/user, leaving total throughput near 30/s. Run layer checks followed by independent HTTP IDs and full throughput accounting. Planning and dry run .024 h, board estimate .15 h.

#### 09:13 UTC • Three activation and weight slots

1797663927 W1/W2 waits 1.84/1.24 µs per group L5 and 1.47/.92 L27. Isolate 4224 bytes and move two replica stripes to retired projection memory. Three slots allow reads of the next group to overlap peer transfers. Hit count buys ~.25 ms over 28 by itself. If lead saves .4–.8 µs/group, expect 4–5 ms faster than front_peer, 8–12 ms with half-panel TP. Validation 931 prior descriptors, 14 control binaries, 82 new synthetic device objects, 0–592 groups and 84 real lanes replayed six times with sanitizers. No increase to 747648 B profiled peak CB storage. Second study .16 h vs .35–.60 estimated, board estimate .04 h.

1797670917 adapter-only T2048 mean 256.32 ms. The 1797655417 log includes 688 prefill rows of length 1025–2048 and 395 of length 513–1024. A hypothetical 20 ms saving for the former alone could remove ~14 s from SWE100 and aid 16 simultaneous short prompts. Check T1024 and 2048 against FP32. Estimate ~1–2 agent h to target similar reuse of route lists at the smaller sizes and .02 h to establish the layer baseline.

#### 09:15 UTC • Routed partial precision

1797671516 (.044 h) idle-bin accumulation at P811008. All eight layers matched full selection. Against 1797652907 cutoff fell 1.093→.799 µs/query but issue rose 1.029→1.421. Shared stream 5.990→5.965, total index 8.974→8.922 (7/8 earlier), complete device interval .024 earlier, SD .054. Host replay with readback +1.781. Leave off pending complete paired tests.

For the 16-bit exchange between four ranks, use a separately encoded scaled binary16, preserving word size, arithmetic order and zero padding, with FP32 scratch at reduction. Analytic ceiling of one partial 333×256×3.2 following the scan of 14336 W2 scale tensors, below the 524160 limit. Largest measured absolute partial 74.77. No extra bandwidth, 2 KiB static on boundary, estimate +.06–.20 ms/step beyond mode three. In CPU simulations over 20 boundaries each on complete / cut / generated tools, the combined changes reduced cutoff RMS error 248/252/228→148/151/143 ppm, count of expert changes 54/104/152→35/68/73. Standalone TP mode 202/215/189 ppm. Verify actual TP buffers as part of the layer comparisons. 512 mock descriptors, 17,265,665 codec cases, 35 valid and 275 corrupt wire observations, 216 offline Blackhole objects including 92 unchanged controls. Prototype ~.16 agent h before final repeat vs .5 h estimate, launcher estimate .03 h, device estimate .04 h each.

#### 09:18 UTC • Critical path across prompt shapes

1797671676 (.037 h) completed seven weight overlap variants against stream-mix-base. At 4096 rows the best noncontrol reduced layer 5 by 21.6 µs (7349.7→7328.1), but cost layer 27 154.8 µs (6777.0→6931.7). Other schedules slowed both. Leave the stream changes off. CPU routed replay across nine rows and three layers found relative RMS .004466/.003588/.003853/.002710 in modes 0/3/4/7 with .41 agent h implementation and replay including both precision patches. The initial full GDP teacher lock waiter disappeared before starting a board job. Requeue it with fewer concurrent waiting shells. Estimate .08 h to consolidate outstanding tests and isolate remaining prompt gaps.

#### 09:21 UTC • Adjacent DSA projection integration

1797671809 (.038 h) combined score lead 24, idle bins and relay depth three. Exact all 8 layers vs direct and full selection. Against 1797652907 shared interval 5.990→5.523, full index 8.974→8.444 (8/8 wins), index through output −.477 µs/query, host +.877. Require paired traced windows to select. Further DSA study targeting >5 s saved at 1M estimated 1.5–3.5 agent hours.

At T4096, 1797671948 (.015 h) retained W2 plus tiled W1 550.46→468.46 µs on the middle pairs. Against retaining W2 alone the eight-layer projections for P0/12288/28672 save 5.789/6.280/6.127 ms. 1797672005 (.016 h) asymmetric first boundary 556.24→438.69 µs isolated, another .669/1.500/1.428 ms over those prompts. Each passed 33/33 full and partial residual and normalized results and three complete caches. Implementation and CPU verification .317 agent h. Estimate .04 h integration plus .05 h for uninterrupted comparison vs retaining W2. Restrict to the 4096-row BF16 standard windows tested.

#### 09:23 UTC • Complete HTTP tool continuation

38254e1966f passed 379 + 8 CPU tests (.040 h with hooks). 1797672063 (.0445 h) replayed the complete response from 1797665298. Exactly 720/720 IDs match HTTP, 192 tokens restored, all 720 logit rows bit-identical cold vs warm. FP32 top 1 agreed on 708/720 (98.33%). Mean KL .00196462 passed. P95 .01013786 exceeds the .010 limit by .00013786 and fails. Token indices of FP32 disagreements were 62, 141, 238, 270, 422, 423, 444, 448, 461, 496, 550, 570. Estimate .10 h CPU to compare positions, distribution shifts and first layer changes across interventions.

09:26 UTC. CPU vocabulary estimate .026 h. Fit actual TT hidden inputs from 8192 logit columns, then test the fit on a different 8192. Relative RMS .0002915 for the 720-token case. Restoring BF16 at these fitted inputs projects mean/p95 .001951/.009518, top-1 98.33%. Raising only the first 1280 of each 8192 output channels yields .001967/.010450, 98.19%. The separate 128-output FP32 continuation gains nothing from BF16 alone (.005008/.026516). This still needs earlier-layer diagnosis. Estimates omit device accumulation changes. Check the entire head in isolation across six corpora (.09 h device, at least .369 ms extra reads/step) before choosing it.

#### 09:29 UTC • Controlled source rounding and inline state

968038517ea passed 380 + 8 tests. CPU common-prefix split took 8.5 s. The tool-control and tool-reply teachers predict the same first 62 tokens. TT logits are identical through all 63 common inputs. FP32 maximum absolute difference .0005665 between the two different lengths. The first 63 have mean/p95 .004879/.027304, 9 over .010. Positions 63–127 of the served continuation .001881/.009688, 4 over, and 128–719 .001664/.008557, 25 over. The other 65 inputs of the FP32 continuation .004920/.019110, 9 over. Keep the complete-window gates unchanged.

1797672224 (.088 h) versus 1797653286. With inline snapshots, all 80 warm and 80 cold prompt digests, lengths, cache counts and 6480 tokens identical, peak 16. Warm 53.273→51.073 s (369152 cached tokens), cold 104.678→102.573 s. No host draws among 3424 decode steps, vs 0/3425 in the control. 346 saves each. Retain for further stagger and full conversation trials.

For GDP nearest pack rounding, CPU residual trials reduced tool-reply cutoff RMS .00095420→.00088740 and routing changes 273→234 of 18320. Stagger-0 214→209 of 12800, but near ties there 178→182. Add an explicit launcher setting to isolate prompt from decode and ensure an inherited diagnostic variable cannot enable the experiment in a normal launch. Projection and DRAM work unchanged. Estimate .04 h integration plus .09 h per full replay.

#### 09:31 UTC • First expert switches at high KL

e4e3a3bc2e6, 381 + 8 host tests and launch wiring .037 h. 1797672542 .0436 h. New CPU diagnostic first tried to match the KL-ranked keys to chronological observation keys in insertion order. Added a chronological check, map by absolute position, then verify the resulting order, including negative tests for missing, repeated, unexpected and out-of-order captures. No change to the measurement.

| History | Cold mean / p95 / top-1 % | Only first token prefilled | Cold layer from first differing route, four worst positions | Changes at residual / normalization / score |
|---|---|---|---|---|
| Complete prompt, FP32 continuation | .004900/.025881/98.44 | .004422/.024557/97.66 | 31, 35, 37, 44 | 24/0/0 |
| Complete prompt, HTTP continuation | .001965/.010138/98.33 | .001952/.010694/98.75 | 53, 35, 37, 67 | 22/0/0 |
| Truncated tool result | .240306/1.483885/89.30 | .198332/.971924/89.88 | 28, 26, 19, 26 | 72/0/2 |

All 1362 cold rows exactly reproduced under instrumentation. At each observed row use FP32 gate calculations starting from either the true residual or the measured one, then substitute normalized shortcut, then actual scores. The changes column counts transitions at each substitution over 4 × 28 expert decisions. For the shared inputs 255 and 258 the layer residual feeding the first different expert set already differs by 3.496% and 3.989% respectively. At the expert output this grows to 8.289% and 9.040%. First changed routes remained at layers 35 and 37 even with one-token prefill. The earliest large errors usually predate the local switch and can include other positions through recurrence. Higher precision for the gate alone cannot fix this. Analysis .026 h after first complete capture.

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
