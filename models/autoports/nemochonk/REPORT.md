Current item: Try selecting sparse attention winners in the final histogram window | Started 2026-12-19T05:36:10Z | Next: Build digest for paired trials and review ledger while SWE100 runs | B1 32768 decode DRAM utilization: 73.590% forward, 73.353% sampled release (1797647431). Trial 74.327/74.102% (1797648419 48k cycles)

# NemoChonk Nano 95B A7B on QB2

## Checkpoint at 03:59 UTC, 19 December

Validation is in progress on four Blackhole chips. These checkpoints span different commits. Each decoder block is one program. Prompt attention overlaps adjacent projections where specified. The standard and million-token profiles have different KV budgets. Final checks must use the selected defaults for each profile.

| Outcome | Evidence to date | Open work |
|---|---|---|
| Sampled decode on seeded KV | B1 4096/32768 6.2186/6.3668 ms at 73.26/73.35% (1797647431). B16 20.1622/20.9528 ms at 66.74/66.82% (1797647486). | B1 1048576 at 149 KiB now 8.2730 ms, 68.69% (1797646932). Measure the effect on HTTP decode. |
| Cold prompt through adapter | 1797646190 B16 capacity T128/4096/32768 0.04685/0.41961/3.66540 s, 5.22/18.97/17.64% FPU. Earlier 1797633366 T1048576 260.153 s. | Check 1M after paired windows and relay changes. |
| Served | HTTP 1797647996, 128 outputs, 149 KiB, 16 slots. B1 T128/4096/32768 163.06/160.08/155.84 t/s and TTFT .05033/.42230/3.66220 s. All three targets met. B16 51.68/30.63/33.31 t/s/user and TTFT .26700/5.17106/37.46814 s. Host sampled 0/4431 timed decode steps. | Improve long concurrent prompts. Run million-token profile over HTTP. |
| FP32 comparison | 1797647231 passed 504/504 layers. Standard 1797647910, conversation 1797653163 and million 1797642099 pass at 33811, agent p95 .006983/.008177/.007298. All five restored turns exactly equal cold (2017 logits). Near 1M, 1797635264 mean .001912, p95 .006748, top1 99.17%. | Recheck concurrently and with session snapshots after schedule selection. |
| Served evaluations | GPQA Diamond 176/198 (88.89%, 95% Wilson 83.75–92.55%) in 4148.95 s, 10/10 in 482.24 s (95% Wilson 72.25–100%), SWE Verified 1/2 (9.45–90.55%) in 347.80 s plus 120.01 s verification, both submitted. [Setup and model card search](eval/notes.md). | Run SWE 100. Validate final defaults including the longer GPQA comparison. |

The [board ledger](#time-and-api-equivalent-cost) links job IDs below to model commits, command lines, exit status and measured device hours. See the experiments [through 11:29 UTC](EXPERIMENTS_01.md), [11:30–20:27 UTC](EXPERIMENTS_02.md) and [20:28–01:15 UTC](EXPERIMENTS_03.md) for plans, comparisons, failures and remaining risks. The item ledger below includes overlapping work.

## What executes on the chips

- Decode uses one MeshProgramDescriptor per layer for each physical batch 1/2/4/8/16. A layer contains its residual read, normalization, projections, recurrent or KV update where applicable, routing and expert computation where applicable, TP reduction and residual write. The shortcut reads the preceding mixer's input in parallel with the shared branch reading its output. There is no fallback graph of primitive operators.
- The trace also includes one TP embedding lookup and exchange before layer 0 and one final residual mixture, normalization and sharded vocabulary projection after layer 71. These use their own worker layouts and exchange protocols. The projection spans 262144 logits, which must be available as a result for teacher scoring and host policies. A separate token sampler reads these shards when requested, performs the global probability calculation and updates token slots and positions. This stage varies with the requested controls. A cached prompt chunk without a final token skips the head and sampler. Device input copies, result copies, and optional recurrent snapshot save/restore depend on host admission and cache ownership, so run at request boundaries.
- GDP, dense and expert prefill each use one fused program per ordinary physical chunk per layer. Sparse attention splits a 4,096-row chunk into windows. The standard and conversation profiles run 256 rows followed by ten 384-row windows. The million-token profile runs eight 512-row windows. Each window needs an input projection with normalization, a cache insertion and attention pass, and an output projection with reduction and residual. Equal neighbors fuse the output and next input projections. This gives 24 launches per standard chunk per attention layer, or 17 for the million-token profile. A one-token continuation uses the decode stack.
- The attention pass uses the projection workers and their L1 for key and query data, score selection and exchange. Keeping full projections resident would cost over a quarter of the search grid. A single program per 4,096 rows at T32768 would at best save the 23 extra launches per chunk × 8 chunks × 8 layers × 5.88 µs, about 8.66 ms, plus 6.82 ms at peak for the avoided 3.49 GB/chip of intermediate BF16 reads and writes. The measured DSA stage alone took 914 ms. Even on six spare workers the long-context projection test in 1797642851 delayed attention by up to 1.05 µs per query. Keep the ordered window split and fuse adjacent projections.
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

| Run | Calls | Cached tokens/call | Prefill calls (s) | Share of wall | Share of dispatch time | Steady steps matched | Served ms | Device ms | Est. gap ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| gpqa10 1797644400-183e0deff3 | 10 | 0.0 | 0.97 | 0.20% | 0.20% | 47759/47759 | 10.0676 | 10.5458 | -0.4782 |
| swe-short 1797644933-bb5a63c5ef | 44 | 35634.2 | 23.52 | 6.76% | 6.88% | 40661/40661 | 7.6889 | 7.4641 | 0.2248 |
| gpqa198 1797648519-111915076a | 198 | 0.0 | 19.31 | 0.47% | 0.54% | 220372/220372 | 18.6483 | 19.4828 | -0.8345 |

Prefill calls measure adapter wall time. Dispatch share estimates device occupancy from step starts, including any waits before the next dispatch. The estimated host gap subtracts the nearest measured seeded decode at the same physical batch and sampling path from steady server intervals. The signed difference includes context, routing, padding and overlap effects. Missing matches are excluded.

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
three runs now has a matched physical bucket. The seeded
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

Snapshot at 2026-12-19 04:25:10 UTC using bringup/run_cost.py, including subagents. Item hours follow the status line at the top of the report. Work can overlap queued board tests and background CPU reference generation. The board log covers all 1435 completed attempts, including 149 nonzero exits. See entries [1–800](device_jobs.csv), 801–1435 in `device_jobs_02.csv` (local). Durations in that log exclude time waiting for the lock and any reset between attempts. Paths beginning with `<model>` refer to this model folder. A blank plugin revision predates separate plugin logging.

$2,508.8708 API-equivalent · 4,623,636,809 tokens

27.2232 budget hours, 0.0000 paused. Agent spans overlap. Model hours sum agent spans. Cached and write tokens are included in input.

| Model | input | cached | writes | output | total | USD | hours |
|---|---:|---:|---:|---:|---:|---:|---:|
| gpt-6.3-astra | 4612277822 | 4570585991 | 0 | 8662648 | 4620940470 | 2508.2750 | 136.8006 |
| gpt-6.2-sol | 2677559 | 2603732 | 0 | 18780 | 2696339 | 0.5958 | 0.1299 |
| Total (elapsed) | 4614955381 | 4573189723 | 0 | 8681428 | 4623636809 | 2508.8708 | 27.2232 |

| Agent | input | cached | writes | output | total | USD | hours |
|---|---:|---:|---:|---:|---:|---:|---:|
| main | 1922450027 | 1906676209 | 0 | 2874907 | 1925324934 | 1003.8573 | 27.2232 |
| 01a286b5-05d4-7ac3-9a03-b418459d2a4f | 515381890 | 510757739 | 0 | 1031294 | 516413184 | 282.5481 | 21.6975 |
| 01a286b5-1d12-7180-af9a-7c87f1b0b057 | 740431463 | 733838134 | 0 | 1473913 | 741905376 | 405.2384 | 20.9810 |
| 01a286b5-3598-7c43-a6d4-994c9b179ebd | 2677559 | 2603732 | 0 | 18780 | 2696339 | 0.5958 | 0.1299 |
| 01a286bc-b8e8-7762-b6aa-ad5fe05a7f78 | 1047525796 | 1037805500 | 0 | 2247005 | 1049772801 | 582.7648 | 27.0704 |
| 01a28b0f-3e0e-70d1-b1ad-7e9341c310dd | 35237341 | 34589322 | 0 | 80329 | 35317670 | 22.2330 | 1.6613 |
| 01a28b59-2bc3-7bf3-a4c8-ce43187e800a | 15868607 | 15655173 | 0 | 34591 | 15903198 | 9.3532 | 1.0610 |
| 01a28b70-0c55-7cc3-a7f6-57949817474f | 185976697 | 183785638 | 0 | 498206 | 186474903 | 110.9710 | 5.1467 |
| 01a28b86-9687-72b0-b997-82e781701f34 | 149406001 | 147478276 | 0 | 422403 | 149828404 | 91.3092 | 4.7570 |
| 01a286b4-8929-7f20-81e3-45cb5bfdf565 | 0 | 0 | 0 | 0 | 0 | 0.0000 | 27.2024 |
| Total (elapsed) | 4614955381 | 4573189723 | 0 | 8681428 | 4623636809 | 2508.8708 | 27.2232 |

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
| Group sparse attention pilot keys and score adjacent pages together | 6181559 | 6149318 | 0 | 7627 | 6189186 | 3.0227 | 0.0216 |
| Total (elapsed) | 4614955381 | 4573189723 | 0 | 8681428 | 4623636809 | 2508.8708 | 27.2232 |
<!-- cost-end -->

## Experiments from 01:16 UTC, 19 December

01:16 UTC. 1797642851 2973b6850e, 64 s. Exact isolated and coupled
projections on six unused workers. DSA at P32768/262144/811008/
1044480 slowed .285/.871/1.053/.965 µs per query vs necessary
≤.25 for the projected gain. Defer until the loader finishes its
high-traffic pilot. Current production plan stays adjacent.
CPU budget .05 h to extend release audit to API and session probes.
Check exact server command, TT plugin commit, all worker settings,
diagnostic mode and logging. Refresh the release record for H24.

01:17 UTC. Audit work .02 h, 274+7 CPU tests. Three initial
fixture errors from recreating the tokenizer symlink in one
directory. Allocate an independent view per test, reject each
induced change to server diagnostic mode. Updated current prompt
program counts. Prior attempts in EXPERIMENTS_03.md.

1797642916 195b4fccb9 126 s. T4096 hidden4_pack 223.942 ms,
reader 218.359, reader + direct 215.569, reader + gain 216.251,
reader + both 213.937. All checks exact. Combined vs reader
alone saves .158 ms/layer vs .12–.30 expected. Select reader
with both and PACK, saving 10.005 ms through 28 layers, all
won. Six-core gate variant estimates .05 h CPU, .025 h board.
First projection requests wait for the pilot, goal ≥1.6 µs
per query after accounting for slower attention and before
edge costs. 512 placements, 1M CPU registrations and 384 C++
schedules checked.

01:18 UTC. 1797643042 195b4fccb9 39 s. Across all 32 GDP layers
in forward/reverse order, T4096 control M 123.754/124.571 ms vs
direct8lead8 121.824/121.328. 57/64 layer pairs won vs .059 ms
expected per layer. E times 226.244/225.688 vs 226.784/226.143.
Net 1.39–2.79 ms saved in M+E. Same final logits and 28,409,856
bytes of state, repeated in reverse. Select direct8lead8 with the
rolling trace. Validate with the shorter schedules in the served
stack. Prior 274+7 CPU checks passed with direct expansion.

01:18 UTC. 1797643081 977a18d601 29 s. All three projection and TP
schedules exact. Control 3831.496 µs, one and two possible next
slices 3787.154 and 3720.075. Best gain 111.42 µs vs 50–120
projection. Estimate .04 h code + .015 h board for second paired
transfer trial. Expected maximum .00357 s per T4096 if this holds
on every layer. Check the actual state and total expert overlap.

01:20 UTC. 1797643110 977a18d601, 67 s. Every variant exact.
B1 32768 sampled control 6.4594 ms. At depth 6 and delay
80/86/92/98k cycles 6.7349/6.7443/6.6809/6.5491, at depth 4
92/98k 6.6120/6.5256. Reject these. Staging at 98k depth 4
cost 1.66 µs on the expert and .34 µs on the GDP stage. W1
reached the projection barrier .57 µs later. Hypothesis: all 32
workers start with their peer reads, so the 3.29–4.94 MB moved to
the local network serialize before DRAM. Stagger per bank, 0–8–16–
24 chunk starts or pull the final chunks from the peers. At 43 GB/s
the largest 156672 B L1 read takes 3.64 µs vs 9.65 µs removed at
DRAM peak, and we have to cover the following layers' loads too.
Try 100k cycles with a 59 or 64k next gate. Target 1–3 µs net at
28 pairs after overlap. Budget .055 h CPU, .035 h board.

01:21 UTC. 1797643178 b3ea973901, 88 s. Full64_late2 at 149 KiB
35.599 ms beats full64_one 35.886 (24 of 28, 10.25 µs/layer vs
8–26 expected), gate64_late2 36.095, gate64_one 36.329, lag
39.178. Choose full64_late2. Staggered peer implementation .016 h,
192 packet descriptor combinations and 274+7 CPU checks. The
layer replay keeps the unchanged control on both measured paths.

01:24 UTC. 1797643266 b3ea973901, 75 s. All 18 snapshots
matched. At T4096, untagged both readers 7856/7611 µs at L5/27,
transaction tags 1/2/3 took 7890/7602, 8104/7830, 8098/7848.
RMS overlap saved 283/285 µs on normalization, 227/219 µs on W1
but delayed planning 193/168 µs. Net 7922/7611, leave off.
Check this on all 28 layers. Next hypothesis for the W1 path
(.12 h coding and .03 h board) is notification after 32 rows.
TP receipt trails last sum by 537/592 µs. Starting expansion
during the 20–29 µs of normalization has a 14–16 µs/panel upper
bound. Replaying the panel arrival times with a 125 µs minimum
delay from sum to receipt projects 124–248 µs/layer if we can
save 4–8 µs/panel.

01:25 UTC. TP history 1797643341 c1df5e9c63, 149 s. All variants
match terminal logits, tokens, positions and routes. B1 at 1048576,
instrumented sampled 8.3546 → 8.3431/8.3383/8.3376/8.3399 ms at
4/8/12/16 pages. The initial projection is 31.81 µs later at
12 pages, consuming almost all the scoring gain (160.15 to
126.99 µs). The 17 µs net trails the expected 40–100 µs.
Check uninstrumented 84 steps each, repeat control at end. Allow
.02 h coding, .05 h board. Select only if clear of the control spread.

01:27 UTC. 1797643490 c1df5e9c63, 135 s. At T4096, 28 layers,
all responses exact. Existing schedule 213.604 ms. Untagged shortcut
mix saved 0.131 ± 0.743 ms (16 wins, normal 95% across layers),
shared lost 0.248 ms, both lost 0.533 ms. Tag 1 lost 1.385 ms
with 6 wins. Deeper tags lost on every layer. Keep the current
hidden4_reader_both_pack for 4096 rows. Unmarked TP history trial
implementation .013 h, 274+7 CPU tests. Allow .08 h for release
layer and teacher-forced tests, .15 h for decode and prompt checks,
.13 h HTTP. Short evals .32 h and conversation replay .04 h.

Allow .04 h to turn per-layer results into a reproducible CPU check
of the exact paths, checkpoint symbol at every layer, four-chip
agreement and extrema on each path. Keep the device thresholds.

01:28 UTC. Standard 1797643626 at 0772d752bc took 88 s.
504/504 passed with the selected launch parameters and plugin
6b5d58cb06a. CPU report implementation .014 h. Its check rejected
the in-progress log at 484/504. Both capacity profiles pass the unit
test with malformed, missing and duplicate rows rejected.

01:29 UTC. Normalization handoff prototype .08 h CPU, verified
32 schedules and sanitizer checks. Use semaphores 5/6 for the
32 or 64 row prefix and complete 128-row group. Retain the CB14
destination in semaphore 7. Project 124–248 µs/layer on real
routes. Test L5/27 with the selected reader and then all 28
layers at fixed weights and routes. Budget .05 h for full sweep.

01:30 UTC. 1797643714 0772d752bc, 78 s. All 1920 teacher-forced
positions match 1797641535 exactly across the vocabulary. Cold,
after T128, T32768 and agent KL p95 .0050411, .0041242, .0060213,
.0069832, top1 98.55%, 98.02%, 98.13%, 99.22%. Launcher audit
passed both release jobs. 276+7 CPU checks after registering the
prefix variants. Batched GDP W1 trial estimate .35 h. T16 with
BF16 inputs measured 3.45 µs/column in 1797583076 vs 6.8–7.8 µs
now, but ~50 µs sustained DRAM at current mixed precision vs 61.6
µs measured end in 1797642676. Target 0.31–0.34 ms for 32 layers
by starting mixed W1 earlier while retaining the measured state VC.

01:32 UTC. 1797643792 c7c9d85ebe (56 s). Uninstrumented
forward/sampled at C4096 6.2785/6.2974 ms, C32768 6.4354/6.4627,
sampled utilization 72.339/72.264%. 112-step trajectories. B1 GDP
2.128 vs 1.356 ms floor, DSA .919 vs .472, expert 2.506 vs
2.130, dense .363 vs .295 and head .520 vs .418 ms.

B16 expansion trial estimate .16 h CPU, .05 h board. The first
eight rows finish roughly 180 µs before the last. Currently W2
waits until all activations arrive to begin TP. Each row's partial
is independent. Send rows 0–7 while W2 is active on 8–15, exchange
the normalized vectors and complete their 24 × 3 expansion on
the 32 shared workers. At 1797642676 the expert program ended
44.34 µs after first receipt on row zero. The mean expansion
and return took ~13 µs. Relative to the early TP control this
can only save half the computation, 72 tiles at 64 cycles plus
1536 B per row × 8 × 32, ~3.41 µs compute, .29 µs ideal local
delivery at 43 GB/s per receiver, plus 8 return scatters and
the last 7 row-pair scatters. Aim for 4–8 µs/layer net (.11–.22 ms).
Use disjoint group and return counters. Keep W2 matmul order and
pairwise summation unchanged and reject on any logit or route change.

01:34 UTC. 1797643848 1413d4534e (107 s). B16 C4096 and
32768 sampled 20.3532/21.1445 ms at 66.112%/66.215%.
C32768 124.67 unique routes per layer. GDP 3.272 vs 1.564,
DSA 2.255 vs .963, MoE 14.189 vs 10.761 ms. 1797643955 same
commit (53 s) cold T128/4096/32768 .046847/.423767/3.706754 s
or 5.22/18.79/17.44% FPU. Exact final logits and all eight suffix
route tensors vs 1797641474. Saved 7.4/19.4/159.3 ms with
full64_late2 and hidden4_reader_both_pack at 149 KiB. The
expert portion alone removed 6.70/19.52/159.26 ms.

Expansion trial integration .034 h. ASan/UBSan with 90,112
reordered deliveries across complete and half-panel sends passed.
The first eight normalized rows use counter 2 on row zero, the
remainder use 1. Shared input tilers use separate counters 2 and
3, the first after the original FFN exchange. Every CB holds both
panels. The last return still requires all 32 columns.

01:34 UTC. 1797644008 1413d4534e, 62 s. Starting the six spare
workers at relay registration saved at most 1.599/1.355/.969/.835
µs/query before integration overhead at prefixes 32768/262144/
811008/1044480. Corresponding concurrent intervals 5.389/9.951/
15.312/17.267 µs/query. All projection, normalization, residual
and cache comparisons matched. Leave off. Moving projection
reads later to reduce interference estimated .3 h agent work.

01:35 UTC. 1797644070 1413d4534e 30 s, ordinary prompt route
unions with trace-logit checks. Verify all six by hash against
1797644100. Allow .04 h CPU to check the reported per-level
confidence intervals against archived short runs, require raw and
audited subtotals and task denominators to reconcile with totals.

01:36 UTC. Difficulty checks .014 h. Raw and audited subtotals
match both archived short runs. The test rejects missing levels,
incorrect counts and rates, invalid intervals and increases in
audited solves. 277+7 CPU checks pass. Checkpoint refresh estimate
.04 h. Offline measurements audited against 6b5d58cb06a, reused
across commits that add only CPU reporting or inactive trials.

01:37 UTC. In 1797642676 the control used 117 KiB. The fresh
149 KiB control 1797643848 reaches W1 at 61.69 µs per layer,
recurrence at 78.47 and first TP at 88.66. GDP total falls from
122.73 to 102.24 µs. [T16 projections](tt/batch/tall.md) study
and host checks .17 agent h vs .55 estimated. Project .2–.3 ms
over 31 mixed layers by processing 16 rows at once, deeper W1 ring or
both. Static peak with markers 529408 to 618496 B. Repeat control
at 149 KiB. Board estimates .01 h isolated and .03 h paired.

01:38 UTC. 1797644100 f58415b9fa (174 s), 16-slot HTTP sweep.
Six prompt hashes match the traced route job. B1 128/128 improves
153.37 to 161.46 t/s, .05772 to .05132 s TTFT. B16 128/128
48.35 to 51.30 t/s per user. T32768 B1 TTFT improves .175 s.
B16 T32768 mean 37.897 s still 6.90× its relaxed floor. No host
draws in the 4431 timed steps. Checkpoint refresh .033 h, 277+7
CPU tests. The standard profile audit covers all seven jobs.

01:38 UTC. 1797644274 f58415b9fa (39 s). 64-row W1 halves win
61 of 64 layer-pairs. Over T4096 direct8lead8 took 123.469 and
123.741 ms of GDP vs wave64 119.567 and 119.597 ms. Saving
3.902 and 4.144 ms vs 3.57 ms predicted. Identical final logits
and 28,409,856 history/state bytes. Select wave64 for the next
HTTP comparison, with an expected .032 s gain at 32768. The
01:38 standard profile audit was recorded before this change.
Budget .02 h for integration and .18 h for adapter and HTTP replay.

01:40 UTC. 1797644313 f58415b9fa, 87 s. All variants identical.
Control B1 32768 sampled 6.4654 ms. Staging at 100k, four/six
chunks, expert lead 59k cycles. Spread 6.4122/6.4390 ms. Tail
6.4095/6.4266 ms. Four chunks with 64k lead took 6.4812 ms and
59k lead alone 6.6193 ms. Tail4_59 improves 2.00 µs/pair vs 1–3
target. The input read occupies 1.84 µs extra in E to start GDP
compute 4.29 µs earlier. At depth 6 it cost 2.91 µs, starts 6.38
µs earlier but cuts GDP time by only 4.31 µs. Bound a 2 µs/pair
opportunity for deeper transfers by moving the expert read ahead
2.07 µs × 1350 cycles/µs and using later staging. Target .02–.05
ms extra on B1. Allow .035 h design, .04 h board. Recheck control
without instrumentation. 1797644400 GPQA-10 on the wave64 release
at 183e0deff3 budget .13 h based on the prior 457 s.

01:43 UTC. Estimate .12 h for a DSA timing probe, .025 h
device. At T32768 DSA 921.6 ms vs 55.1 ms peak. Each of 576
adjacent pairs uses 384 rows. W1 BF16, 2304 output columns
on 24 workers, is 164 µs at HiFi4. Six reads of 14.16 MB cost
166 µs at 512 GB/s. Retaining the weights would save at most
138 µs per pair or 79.6 ms total. Remote staging of 192 tiles
cost 3.460 vs 3.380 µs/token at P12288 and 4.547 vs 4.479 at
P28672 (1797620520 vs 1797620232). Before further work, time
independent omissions of weight reads, matrix work and input
transfers in the actual pair with its concurrent W2. Exclude
all altered outputs and restore the correct program and verify it.

01:45 UTC. DSA projection diagnostic .029 h implementation.
Test all four credit slots on both BF16 stripes in 384 and 512
rows. The 384-row device trial restores unaltered projection,
update and residual tensors after the diagnostic. All modified
computations are isolated after the normal correctness suite.

01:45 UTC. Split worker schedule for long-context attention.
CPU study and implementation .17 h vs .30 h planned, allow .03 h
hardware. W1 on spare cores starts 40 blocks before the end of
the relay. Each of the six loaders begins W2 after draining. At
P811008/1044480 expect 1.639/1.611 µs gross per token before
integration overhead. Require >1.6 for both and full exactness.
See tt/dsa/prefill/MULTICAST.md. The earlier diagnostic added
arguments to the same parser, so the new argument and
guards were merged with the existing checks by hand.

01:46 UTC. Long eval planning allowance .05 h CPU. Calibrate the
GPQA timing projection with server step intervals. Use the measured
B1 and B16 HTTP sweep plus the intermediate batches occupied as
the short evaluation drains. Compare to the earlier estimate using
the older service times. Resample 198 requests for KV pressure.

01:49 UTC. GPQA-10 1797644400 (183e0deff3) 10/10 Wilson
72.25–100%, all ten stopped, no scan flags, 61 worker parameters
checked. 137647 outputs in 482.24 s (285.43 total, 71.69/user,
1.011 s TTFT), host 0/47792. No recompute or preemptions.
At 16 users with HTTP 1797644100 and this run, context-normalized
service intervals B1/2/4/8/16 are 6.0781/9.6150/11.4003/15.9593/19.4678
ms. For 512 resamples of 198 calls the projected p10/median/p90
wall is .97/1.07/1.17 h vs 1.16/1.28/1.40 with the old costs.
Median final drain 594 s. Peak live tokens 338356/377227/433697.
None exceeded 589312. This small sample cannot bound unseen
long replies. Retain full concurrency, watch preemptions.
Calibration .043 h actual including response check, CPU 278+7 pass.
SWE-short 1797644933 in flight. Allow .20 h including verifier.

01:50 UTC. Allow .04 h for a single-pass SWE audit export.
The last two-task reply archive was 6.2 MiB. At the same rate
asking for full evidence individually on 100 tasks would read
about 30 GiB and repeat all joins. Target one scan and one
detail pass. Keep the per-task output and verdict process.

01:50 UTC. Full export .006 h elapsed. On 1797597639, 57 ms
including interpreter startup. 37 turns (22 and 15), 12 retrieval
flags, both patches and all capture IDs accounted for. CPU 279+7
pass, including exact evidence equality with individual exports.

01:50 UTC. In parallel with SWE-short, budget .5 agent h each
for GDP and expert prefill feasibility and experiments under
the wave64 schedule. At 32768 the measured stage gaps are
.76 s GDP and 1.38 s experts. Recovering 10% of either gap
would reduce single-user TTFT by .076 or .138 s and the
last of sixteen cold TTFTs by 1.2 or 2.2 s before interleave.
Require a schedule bound before implementation.

01:52 UTC. On paired relay job 1797639473 the means of last
scan across eight captures were 7.047/7.149/7.253/7.236/7.277/
7.847 µs/query at 811008. Reassigning .6 µs from shard 5 to the
first four equally would predict 7.536 instead of 7.847 for the
average maximum, holding each other cost fixed. Allow .18 h to
study bounded shifts preserving the pilot, checkpoints, relay
credits and stable ordering, .04 h for board validation. Also
budget .35 agent h for optimizing the 1.94 µs/query from final
scan to index arrival. Aim to recover .35 µs of that.

01:54 UTC. Relay study .025 h design through CPU checks.
Start at 524288 keys. One extra page in 24 moves from the
last shard to the first four, capped at 384 pages. At 811008
this moves 373 pages with a score time of .375 µs/query at
695 cycles per page. The boundary grows no faster than 7/8.
Host UBSan verified 3148806 shard ranges including every total
523776–1048576. Max skew 448 keys fits the existing 15-page
relay allowance. Longest span 177856 keys. All four cutoff
points fit. Local pilot disjointness at and above 811008 and
all six sample ranges verified. No new L1, no change to the
SOFTMAX order or per-query KV addresses. CPU 279+7 passed.
Require the exact winner and attention checks on all layers.

01:56 UTC. 1797644933 at bb5a63c5ef completed the two
concurrent SWE tasks on the conversation profile, 401 s board
including launch. Both submitted, no preemption and 92.80%
prompt hits. All 44 captured responses accounted for. No sign
of external fixes after 57 requests and 43 xarray commands.
15 alert turns all on requests. Xarray patch exactly matches
1797597639. Verifier in progress. Both wave64 short eval
launch settings match, 61 and 59 worker parameters.
Estimate .06 h to simulate SWE-100 at 983040 requested tokens,
using short-run decode intervals and suffix measurements.
Assess preemption and cache churn before committing concurrency.

01:57 UTC. SWE wall and page study .023 h through CPU 280+7.
Replay 100 tasks at 983040 KV, 32 consumed snapshots,
4096-row chunks. Suffix costs from 1797617933 with the extra
1024 bucket from 1797603646. Decode curves from 1797644100,
1797644400 and 1797644933. For the last two trajectories alone,
12/14/16 workers project 1.776/1.623/1.635 h, 842880/943232/
1016608 peak reserved tokens and 0/0/17 overcommitted turns.
Across both short runs (4 trajectories), 12/14/16 imply 1.619/
1.460/1.383 h, 727072/778240/846208 peak. At 25% longer inputs
1.684/1.531/1.663 h with 0/0/58 overcommitted turns and at 50%
even 12 workers can overcommit (92 turns). Overcommit estimates
exclude time for real scheduler preemption and recovery. The
four trajectories cover only two tasks. Start at 12 clients for
SWE-100, 16 physical slots unchanged, and monitor actual pressure.
Compared to 8 workers, expect .32 h saved on the latest pair.
Implementation and launcher checks allowance .03 h.

01:58 UTC. 1797644933 solved requests only, raw and audited
1/2. See checkpoint. SWE verification and audit overlap other work,
.156 h elapsed since launch. The first concurrency implementation
read an SWE-only argument for GPQA clients. The long socket
timeout test caught both cases before deployment. Read the field
only for SWE. Added direct harness checks for the 12/16 choices.
CPU 281+7 pass, implementation .019 h.

Conversation 1797645334 at 112cad059a, 124 s (.034 h). All
five logged turns (2017 positions) and three reference suffixes
match cold logits. FP32 short, long and agent mean KL
.0012651/.0020268/.0022905, p95 .0039381/.0041155/.0081773,
top-1 98.87/98.13/99.02%. All buckets pass. No shift in
accuracy on this profile with the 64-row transfers.

01:59 UTC. Shared expansion CPU study .14 h vs .24–.35 h
estimated. After the last hidden panel, use idle W2 workers
for alternating 32-row output blocks. Keep the K traversal.
Additional weight traffic 4.72 MB/chip, ~9.2 µs peak, no L1
growth. Replay 1797643266 predicts 357–362 µs per layer saved
at 7 µs extra contention, 219–222 at 10 µs. See
[projection pipeline](tt/moe/prompt/pipeline.md) for the
schedule and validation. Budget .03 h stand-alone and .05 h
28-layer board, .04 h to integrate paired trial.

01:59 UTC. Split-expansion integration .010 h. The 192
slow-worker schedules passed and deliberate count errors
were caught. CPU 282+7 pass. Compare 0/256 row delay with
full-panel or 64-row prefix publication against the current
28-layer control with matched allocations.

02:00 UTC. 1797645458 112cad059a (168 s). Unmarked B1 C1048576
decode sampled 8.3612/8.3559 ms controls. Prefetch 12/8 historical
pages per worker ahead of IQ gives 8.3438/8.3426 ms (68.11%).
Forward 8.3261/8.3211 controls vs 8.3118/8.3102. All token,
logit and 23520 routing entries identical on forward and feedback.
Agreement with the marked 1797643341 test at eight pages,
8.3546 to 8.3383. Choose eight for smaller active CBs and
.016 ms paired gain vs .04–.10 ms expected. This applies only to
TP bitmap scans including history longer than the switch. Budget
.04 h integration, .05 h decode and .1 h fp32 checks. Verify on
full 1M HTTP before final selection. Additional .02 agent h for
shared expansion sanitizer recheck (152 total builds).

02:01 UTC. Eight-page history prefetch integration .011 h.
Only the single-user million-token profile sets the switch.
Old worker groups clear inherited overrides. 282+7 CPU checks
pass. Remeasure cold and seeded decode before keeping it.

02:02 UTC. GDP prefill host work .193 agent h vs .50
estimate. For 1797643081, TP ranks 2/3 are limiting cadence
at 52 µs per 64 rows. Reorder normalization between the
previous TP output halves and pipeline W1 release. If the
scan keeps up at 47–49 µs, the estimated saving over 32 layers
is 6.02–9.19 ms per chunk. Allow .03 h isolated, .05 h paired.
B16 DSA experiment budget .30 agent h and .03 h board.
At 1797639051 W1/W2 cost 20.62/9.25 µs of math. Halving
the tile count with one 16-row operand could save up to
14.94 µs per layer before weight contention and taller tile
cost. Aim for 6–10 µs/layer.

02:03 UTC. 1797645626 at 1aa250219a (50 s), exact snapshots
on L5 and L27. Prefix32 saves 60.885/78.311 µs over reader4-both,
prefix64 −7.324/+59.958. 1797645677 same revision, 101 s.
Paired all 28 MoE layers on T4096. Exact outputs, aggregate
control 214.430 ms vs 212.512 prefix32 (22 wins) or 212.546
prefix64 (24 wins). Gains of 69 or 67 µs/layer below 124–248
estimate. Project .015 s for 32768. Compare against the shared
expansion measurements before choosing a prefix length.
GDP paired replay integration .006 h plus the host study. 400
randomized four-rank simulations, 17.7M events, 96 paired
bindings, CPU 282+7. Keep activation slot n+7 unread until
W1 completes n−1 by dependency through the first TP receipt.

02:04 UTC. 1797645778 3a185810ea 57 s. Sixteen concurrent
teacher rows through 512 steps vs 1797643714 solo controls
have zero mismatched logits rows on all four checked suffixes.
At 128/32768/33811 KL mean .001081/.001871/.002318, p95
.004124/.006021/.006983 and top-1 98.02/98.13/99.22%.
All pass after the wave64 change. Expansion trial 1797645835.

02:04 UTC. Budget .5 agent h for the next short prompt study.
T128 experts 35.599 ms with 1797643178 vs about 20–21 ms for
the full weight pass on the HTTP prompts. At 75 µs/layer a
saving of 2.1 ms would trim ~4% from single-user TTFT. Require
the gain on a matched 28-layer comparison and the routed HTTP
points. Earlier fourth-lane idea lost in full replay despite
good isolated results, so use the full64_late2 baseline.

02:05 UTC. Final attention ranking and rescore study .20
agent h vs .35 planned. Rescore candidates on five processors
per worker, use two histograms and an exact small sort before
the unchanged tie repair and chronological sort. Fall back for
oversize groups. Across 4096 proxy queries, simulated maximum
33.75 rescored keys per mover to 11.38. Estimate .315 µs/query
saved plus .10–.18 from shortlisting before communication.
Host 7168 schedules matched including 1825 fallbacks.
See [long attention](tt/dsa/prefill/MULTICAST.md). Allow .04 h
for eight-layer replay. CPU binding and launch tests 282+7
plus five strict summary tests. Image manifest digest unchanged.

02:06 UTC. Integration estimate .04 h. With TP mask 5 and
the first send after 16 or 10 rows, B16 C32768 sampled
20.4780 or 20.4840 ms vs 20.6516 in 1797645835. Mean expert
486.41 to 480.51/480.38 µs. Add a guarded switch only for
16-row programs on the measured batched route. No behavior
change for smaller decode buckets. Await remaining comparisons.

02:07 UTC. 1797645835 at 0cb6df5c11 179 s. 36 exact comparisons
(tokens, 4194304 logits and 107520 routes for each of forward
and sampled at six settings). Mask 5 after 16/10/12/14 rows
20.4780/20.4840/20.5014/20.5009 ms, masks 1/7 at 10 rows
20.5880/20.5099. Control 20.6516. Select mask 5 at 16, also
best forward at 17.4036 vs 17.5737 ms. Hardware gain .174 ms.
For prefill use prefix32 (.034 ms ahead of prefix64 over 28
layers) on the next accuracy and HTTP checks. Reconsider if the
new expansion trial wins. CPU 283+7 pass, integration .020 h.

02:07 UTC. 1797646014 061c5cfc34, 21 s. Mean B16 GDP layer
over L70/36/7 row12 108.093 µs, deeper 107.536, 16-row tile
101.485, both 103.897. Expect .205 ms across 31 mixed layers
from the single 16-row tile, near the previous .2–.3 ms estimate.
Queue paired 149 KiB test with the selected split expansion.
The queued layer job 1797646036 took the prior commit immediately
before 150c04e8f2 landed. Keep the numbers separate and repeat
with the active profile.

02:08 UTC. Eval wall time accounting, estimate .14 h CPU
development and .06 h board for B2/4/8 combined. The two
prescribed seeded batches leave intermediate occupancy
unmatched against the device. Use the same physical decode
traces at 4096 and 32768 and additionally 65536 for these
three buckets. Pair these with the unmarked prescribed B1
and B16 measurements. Differences in context, active expert
unions, inactive rows and asynchronous dispatch make this
a host gap estimate, with signed residuals.

02:10 UTC. 1797646036 061c5cfc34, 100 s. Prior controls
all 504 layer points passed, minimum PCC .9998723 and maximum
relative residual error 1.41345%. Repeat on selected prefix32.
Interval measurement and accounting changes .022 h through
285+7 CPU tests. With B1/B16 only, 18066/47759 GPQA steady
intervals matched, −.164 ms estimated gap. SWE 29820/40661
and +.222 ms. Dispatch time share from prompt calls .20%
and 6.88%. Use the unmarked passes of timing pairs to avoid
including the cycle-counter overhead. These are preliminary
controls until the missing buckets are measured.

02:12 UTC. 150c04e8f2 1797646136, 54 s. Selected prefix32,
early TP 5 and split expansion 16 reproduce 1797643714
bitwise across all 1920 teacher logits vectors. Agent mean
KL .002318, p95 .006983 and top-1 99.22%. 1797646190,
~100 s, cold 128/4096/32768 46.849/419.607/3665.403 ms,
FPU 5.22/18.97/17.64%. Three cold outputs and all eight
extension route tensors exactly match 1797643955.

02:12 UTC. Estimate .30 h, .145 agent h to design and
test B16 DSA projection tile height 16. Keep K order,
use 4/6/8 blocks of 32 tiles in the weight FIFO. At
59.375 GB/s/bank with two tags per reader, model predicts
control 59.61 µs (observed 59.44 max). At 2/3 cost per
pair of T8 slices expect 3.21/9.84/10.16 µs saved per
layer, before contention. ASan/UBSan confirmed product,
packet and row order. 286+7 CPU checks. Budget .10 h
to check on device including paired replay if it gains.

02:14 UTC. 1797646248 route replay and 1797646281 served
sweep, d051d0b671, 33+163 s. Relative to 1797644100, B1
TTFT changed by −.603/−3.332/−36.640 ms at 128/4096/32768
and B16 by +2.171/−34.536/−321.270 ms. B16 short decode
51.303→51.763 t/s/user. B1 short 161.462→161.523. Keep the
new schedules. The four most recent standard checks match
all 61 worker parameters. No host sampling.

### HTTP job 1797646281-d051d0b671

| Users | Input | Output | Runs | TTFT ms | Floor ms | Share | Step ms | DRAM ms | Share | Tokens/s/user | Total decode/s | Output/s incl. TTFT | Host steps | Host first tokens |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 128 | 3 | 50.720 | 25.990 | 51.24% | 6.1911 | 4.5084 | 72.82% | 161.523 | 161.523 | 152.916 | 0/381 | 0/3 |
| 1 | 2048 | 128 | 3 | 259.717 | 44.088 | 16.98% | 6.3152 | 4.5473 | 72.01% | 158.349 | 158.349 | 120.543 | 0/381 | 0/3 |
| 1 | 4096 | 128 | 3 | 422.801 | 84.171 | 19.91% | 6.3227 | 4.5555 | 72.05% | 158.159 | 158.159 | 104.415 | 0/381 | 0/3 |
| 1 | 8192 | 128 | 3 | 861.515 | 164.506 | 19.09% | 6.3505 | 4.5719 | 71.99% | 157.468 | 157.468 | 76.734 | 0/381 | 0/3 |
| 1 | 32768 | 128 | 1 | 3666.256 | 651.260 | 17.76% | 6.5109 | 4.6702 | 71.73% | 153.590 | 153.590 | 28.487 | 0/127 | 0/1 |
| 16 | 128 | 128 | 3 | 269.638 | 20.388 | 7.56% | 19.3189 | 12.3560 | 63.96% | 51.763 | 827.947 | 751.815 | 0/381 | 0/48 |
| 16 | 4096 | 128 | 1 | 5188.754 | 676.228 | 13.03% | 32.7435 | 7.9577 | 24.30% | 30.540 | 177.509 | 172.414 | 0/367 | 0/16 |
| 16 | 32768 | 128 | 1 | 37575.912 | 5494.796 | 14.62% | 30.1344 | 4.6705 | 15.50% | 33.185 | 29.616 | 28.321 | 0/2032 | 0/16 |

T128 expert unions across layers were 6689, 6475, 6496.
The 128/128 point meets **COMPLETE**, with 85.87% of the BF16 decode ceiling (188.095 tokens/s) and 0.597× its TTFT ceiling (84.993 ms).
T2048 expert unions across layers were 11469, 11479, 11558.
Batched TTFT uses a relaxed FPU bound for mean completion, single-prompt work times (users + 1)/2 less mean arrival skew, with a minimum of one prompt. Batched DRAM time weights measured step floors by active users in 1797646281-d051d0b671.
Preemptions 0, recomputed prompt tokens 0.

02:14 UTC. Budget .04 h to expose the 100k/59k overlap
(1797644313, 55.9 µs gain at depth 4). Candidate is opt-in
pending the unmarked sweep and HTTP checks. Launch,
recording, round-trip and negative tests .009 h. 287+7
CPU tests passed.

02:15 UTC. 1797646444 c0569c3cc1, 51 s. Streaming,
visible answer, tool invocation and JSON probes passed.
Host sampling 115/345 across deliberately mixed controls.
Allow .03 h board to check 32-row TP and 16-row weighted
release on T128. See [pipeline](tt/moe/prompt/pipeline.md)
for bounds 65–82 µs/layer plus ~25 µs from deeper DMA,
host work .18 h of .20–.30 estimated within .5 h study.
ASan and UBSan, 64 arrival schedules and three plane modes
passed locally as well as 287+7 CPU regressions.

02:16 UTC. Final host verification of TP publishers .01 h.
Share one trial table with full-model replay, .03 h estimate,
.009 h initial work, 287+7 CPU checks. Include all twelve variants
in the 28-layer comparison to expose expert-load sensitivity.
Layer 5 is unusually heavily loaded. Estimate 12 × 11 paired
timings in 28 layers with 13 ms/schedule setup per layer, ~.04 h
including trace construction and loading. 1797646496 first
control 6.4624 ms, four-block variant 100k/57k at 6.3918 ms.

02:17 UTC. At six blocks and delay 100k, advancing the
gate and latent read 59→56→54k saved 44.6 then 12.1 µs.
Both planes leave <17 KiB/shard, too little for another
paired block. Try 46–52k and 96–100k, expecting up to
8k × 6.05 ns/cycle = 48.4 µs per step if that slope
continues. Anticipate regression once the new requests
impede the prior program. .02 h estimate implementation,
.005 h initial changes through 287+7 CPU checks, .05 h
estimate board. In parallel allow .40 agent h for a
new exact attention study targeting >1.5 µs/query.

GPQA-198 planning. The ≥50% trigger has been met.
512 resamples of GPQA-10 1797644400 with HTTP 1797646281
steady intervals give median 1.06 h, p10–90 .96–1.16 h.
Median peak 377227, p90 433697 tokens within 589312.
A 592 s underfilled tail and 24.68 s prefill are included.
Reserve 4 h given the variance in answer lengths and
additional board setup. Cost of projection .003 h.

02:18 UTC. 1797646496 78b66af8d6, 187 s (.052 h).
All 72 token, logit and expert route comparisons exact
(B1, 262144 logits, 16800 expert IDs per case). Sampled
controls 6.4624 and 6.4600 ms. At four blocks, 100/59,
100/57, 103/58 and 106/58 thousand cycles, 6.4134, 6.3918,
6.4004 and 6.4092 ms. Six at 100/59, 100/56, 100/54, 102/56,
104/56, 104/54 and 106/56, 6.4278, 6.3832, 6.3711, 6.3979,
6.4200, 6.4033 and 6.4489. Select six at 100/54, 90.1 µs
improvement vs mean control, 38.4 µs better than 4 at 100/59
within the 20–50 µs estimate. Forward 6.3471. Integration
.01 h estimate and .004 h through 287+7 CPU tests. Allow
.09 h for accuracy and HTTP before relying on it.

02:19 UTC. 1797646683 505076a1b7, 22 s. T384 adjacent DSA
projections in µs. Controls 609.516/609.393, all 12 rank
tensors restored. W1/W2/both when eliminating most reads
571.501/542.691/530.366, activation copies 572.651/564.105/
547.522, all but the first K block 618.151/600.155/612.713,
all three omissions 470.919/509.257/406.418. Compute-only
savings are negligible. The combined effects are nonadditive.
Bound W2 read reduction at 66.76 µs/pair × 576 = 38.45 ms
at 32K. Test existing retained W2 under four-scatter, .01 h.
Timing implementation and board check within .12+.025 h.

02:19 UTC. 1797646705 505076a1b7, 68 s. Releasing W1 at
40 blocks left with W2 on retired relays. Exact projections,
gross savings 1.763/1.654/1.532/1.560 µs per query at 32768,
262144, 811008, 1044480. Just below the 1.60 threshold at
long prefixes. Try 16, .02 h device. If interference scales
with lead this recovers .203/.178 µs, but leaves ~2.04 µs
for W1 at selection (1.55–2.58 µs measured before KV).

02:21 UTC. In 1797646773 1fcd34ab94, 89 s, skewing the relay
reduces 811008-prefix mean 13.777→13.424 µs/query, index
9.788→9.422, stream 6.395→6.000 and issue 1.776→1.155 on
eight captures. Meets .3 estimate. Repeat on 35 windows
and seven complete caches before enabling.

B1 DSA overlaps. Each of eight attention layers precedes an
expert. The 110 workers less 24 projections, 2 normalization,
64 scan, one leader and one optional fabric endpoint leave 18
free. Move 40 × 80 × 2048 bytes (12.8 µs peak) per expert
into the previous 115 µs attention block. Target 4–8 µs
per pair after contention, 32–64 µs per step. Both NoCs
transfer at most two columns apiece from private CBs to
the existing pinned expert workspace. The chip-wide limit
on static CBs is unaffected if 4 × 80 × 2048 bytes fit.
Only delay the start of these independent reads, and rely
on program completion for readiness. Budget .12 h engineering
and .05 h for a full paired replay.

02:22 UTC. B1 attention to expert relay implementation and
287+7 CPU checks .019 h. Share the two-NoC dispatcher with
the batch trial. Its host checks cover all spare worker counts
10–64, both NoCs, with unique destinations and full coverage.
Try 48k–88k delays at 80 pages plus 64k and 80k at 64 pages.

1797646862 fe22798253, 70 s. T4096 join64-late 7716.113
and 7542.074 µs vs prefix64 7785.024 and 7552.650 on L5
and L27. Marginal gains 68.9/10.6 µs, below idealized
contention model. Project 1.11 ms at 4096 across all
experts. Compare all layers before selecting, .04 h device.

02:24 UTC. 1797646932 fe22798253 at 1M, 74 s, 8.2730 ms
sampled vs 8.4510 earlier. Stages updated above with guard
size and exact-position timing. Refresh .011 h of .02 h.
Largest gap 1.26816 ms in DSA. 1797647006 a2a3fa7cea, 35 s,
exact across all 20 comparisons. T4096 GDP layer 2 wave64
3759.152 µs, rolling 3722.602, mixing 3723.959, joint
3752.734. Expect ~1.1 ms over 31 layers for either change
alone. Measure both against wave64, .04 h device together.

The [sparse table trial](tt/dsa/prefill/MULTICAST.md) reduces
initial scanner mapping traffic 9.74→.15 MB per chip at
811008 with an estimated .29–.43 µs/query saving. .11 h
agent time vs .12 h estimate, .08 h device budget.
287+7 CPU checks passed. Compare against skewed full reads.

02:25 UTC. The full-file formatter twice deindented an
unrelated pilot call while the repository hook restored
the original indentation. Keep the hook's result. Split the
sparse-read fallback out of an if crossing a preprocessor
boundary. No device execution between these edits.
1797647042 a2a3fa7cea, 87 s. Eight 811008 replays with
parallel refinement and shortlisting show 13.364 vs
13.777 µs/query, index 9.339 vs 9.788, scan 7.845 vs 7.847.
Expect an additional .35 µs/query from relay skew if
independent. Budget .03 h replay plus .03 h window tests.

02:26 UTC. First long GPQA run queued after the release
checks. Keep the current standard defaults stable for this
evaluation. Earlier changes and opt-in trials will be tested
in the next cohort. Timing estimate .96–1.16 h above.
SWE-100 projection at 12 workers, 32 consumed-first snapshots,
983040 KV, nominal/1.25×/1.5× prompt lengths 1.765/1.921/
2.942 h. Peak estimates 824352/1026981/1237943 tokens.
Based on SWE-short 1797644933 and step samples from that run,
1797646281 and 1797644400. The latest standard extension test
uses a 28672 prefix for a full legal bucket so it cannot supply
an exact 32768 baseline. Use the older 1797617933 and 1797603646
extension timings in this forecast. Allow at least 4 h and
additional verifier time. Projection .01 h, .02 h planned.
Before SWE-100 allow .2 h for saved-turn replay, stagger
and teacher checks with the selected B1 staging.

02:28 UTC. 1797647129 a2a3fa7cea, 102 s. All 18 paired
comparisons exact. B16 at 32768, GDP average µs and sampled
step ms for row12 102.18/20.4812, ring 101.83/20.4913,
tall 95.96/20.2911, tall with ring 100.11/20.4332.
Candidate tall saves .1901 ms vs .205 projection. Check
in HTTP and accuracy after this evaluation cohort.

Million B1 TP selector plan, .12 h host and .05 h device.
1797643341 warm8 used 17.99 µs reaching the last TP peer.
Existing sender gathers 4 × 256 B 16 times, each with a
round-trip barrier. At 300–550 cycles apiece this costs
3.56–6.52 µs. Assemble the existing 16 KiB by absolute
shortlist offset on the sender as workers complete the
local reduction. The ready semaphore already requires all
64 local workers. Only the final merge consumes a gather
row, so skip local gather credits in that arm. Retain the
original source until both directions finish. Separately
measure releasing all 16 local packets together. Expect
4–9 µs/layer (32–72 µs over 8 layers).

02:30 UTC. 1797647324 47a3c855e2 B2 auxiliary host gap
timing stopped at reserve_mixed during construction because
I passed active rows as total worker capacity. Drivers closed
cleanly. The serving worker always has 16 slots. Keep that
capacity in the auxiliary benchmark and seed KV for the
measured rows. Keep the arena check unchanged. Estimate .02 h
to fix, .08 h to rerun. 1797647231 same revision, 92 s, all
504 layer checks passed, minimum PCC .9998723, maximum relative
residual error 1.41345%, outputs equal across four chips.

02:31 UTC. 1797647389 and 1797647409 47a3c855e2 (20+21 s)
had the same worker-capacity error before the corrected
commit 665d4ae4c6. All three requeued, initial fix .009 h.
Direct shortlist transfer implemented in .031 h through
mocked sender verification. All 4096 partitions per mode,
including each possible single worker owning 2048, passed
ASan/UBSan on address arithmetic, complete single ownership,
32-bit slot alignment, source bounds, rank routing, both
broadcast and local release. The local wave writes into
16 distinct CB slots. Even the one-worker extreme is
exactly 16384 B, within a single burst. Each writer drains
before signaling TP_READY. The final gather still waits for
32 positions. The TP path omits one local prefix credit
epoch since it has no initial gather. Check via paired full
replay before retaining. SWE-100 queue follows conversation
checks and the intermediate profile reruns.

02:34 UTC. 1797647431 47a3c855e2 (55 s) and 1797647486
d1b8a33272 (105 s), 4096/32768 sampled on the release.
B1 6.2186/6.3668, B16 20.1622/20.9528 ms. B1 vs 1797643792
at 32768 improves 95.9 µs. GDP time 2128→1952 µs although
expert time rises 2506→2584. B16 improves 192 µs vs the
earlier 117 and 149 KiB transition's 1797643848. Attribute
useful staged weights to the fetching programs, including
shadow precision, column rotation and the 5 extra protected
layers at 1M. Total unchanged, standard B1 net shift 11.56 µs
from expert to GDP, 1M 55.21 µs. CPU estimate .05 h, elapsed
.035 h including report refresh, 288+7 checks. Separate studies
of B16 timing .50 agent h, T4096 W2/TP .60 agent h in progress.

1797647591 d1b8a33272 31 s. B16 DSA T16 at depths 4/6/8
saves 6.72/4.94/7.31 µs on L5 at 32768, 4.75/3.52/7.93
at 4096, 7.86/6.15/5.82 at 511. All 12 cache checks passed.
At depth 8 W2 math 9.25→4.80 µs and median normalized W1
math 20.62→10.60 µs, but W1 completion 59.12→58.81.
Check all 8 layers, estimated .058 ms saved at depth 8.

02:37 UTC. T128 expert output, 1797647622 d1b8a33272
25 s, exact on 26 comparisons. L5/27 full64_late2
1688.920/1046.043 vs tail16-deep 1567.628/959.505 µs.
Estimated 2.3 ms saved. At the same commit 1797647647
143 s, total of 28 trace times 35.731→33.221 ms for
tail16-deep, 33.160 for tail16-third with all 28 ahead.
Try tail16-third in the next full release comparison.
T128 GDP .40 h estimated. Of 361 µs for mixed (1797633297)
W1 takes 99, another 42 until W2 starts. Two bank passes
at peak 88.32 µs. Keeping all 384 low tiles, i.e. 417792 B
in shared-format L1, saves 19.58 µs of bank time at peak
but does not reduce the 72.8 µs math bound. Look for
10–20 µs/layer including earlier prefetch across 64 rows.
T4096 MoE sender diagnostics opt-in, .12 agent h to date
including host tests, allow .04 h device. Measure which
of heartbeat, credit and waiting for the next W2 rows can
explain the gap before committing to scheduling changes.

02:38 UTC. T128 GDP trial codes 32–34 reuse 32 low slices
and prefetch 0–2 X slices. Enter the second panel only after
32 helper arrivals in each of the first two bytes. Keep the
8-slot reader on protected layers. Also probe bits 58 and 62
from longer scan trials since the 42 µs first panel wait can
absorb savings on W1. Expect up to 5 µs preparation gain given
the prior 90.68 vs 96.51 µs scan window. Corrected bank saving
to 3 × 384 × 1088 / 64000 = 19.58 µs. Implementation and
analysis about .038 agent h, allow .05 h for the paired job.

02:42 UTC. B1 32768 timing offsets 1797647790 6f14f0dc96
120 s, exact all. Control/repeat 6.4585/6.4664 ms, (100,54)
6.3660. At 100/52–46 measured 6.3910/6.6254/6.6695/6.6778.
98/54–50 6.3646/6.3946/6.6187, 96/52–50 6.4038/6.6265 and
102/52 6.4057. Keep 100/54. Accuracy 1797647910 6b9712ce20
53 s, all four saved arrays identical to 1797646136. Short
and suffix, long and agent p95 .005041/.004124/.006021/.006983.

Model-only admission trial. Estimate .08 h design plus .09 h
HTTP. At 1797646281 the active reply pauses through seven
later prompt chunks at B16 32768 with 128 outputs. Median B1
step 6.401 ms. For an already started partial prompt the
remaining token count divided by 4096 rounded up gives a
lower bound on remaining prompt iterations. Multiply by 16
to bound the decode work ahead of prompt completion. When
a lone response has that many or fewer tokens left and fits
in 96 steps (about 615 ms), give it those steps together.
Count already issued work against the allowance, deduct
async placeholders and preserve plugin handoff and progress
on empty steps. The existing scheduler subclass selection
allows this in the model without changing the plugin.
serving/interleave.py --finish-burst predicts 33.24→75.95
tokens/s/user, 41.08→38.93 s mean completion, 37.26 s TTFT
and 71.67 s total unchanged. Same throughput at 512 and
2048 outputs and at 4096 inputs. By contrast a fixed 32
steps extends mean T4096/128 TTFT 5.19→6.29 s. CPU time
.055 h including forecasts, 292+7 checks passed. Opt-in only.

02:43 UTC. Six-block update, routes 1797647964 (32 s) and HTTP
1797647996 (165 s) 6b9712ce20. Single-user 128/2048/4096/8192/32768
decode improves 6.191→6.133/6.315→6.239/6.323→6.247/6.351→6.274/
6.511→6.417 ms against 1797646281. B16 128/4096/32768
19.319→19.351/32.743→32.646/30.134→30.026. No preemptions,
no recomputed prompts. Keep six. Strict release audit found
1797646190 has a different NEMO_STAGE_INPUT (the B1 decode
setting). Keep those prompt numbers labeled until the identical
worker configuration completes. Review .02 h.

1797648161 10602953fa 20 s exact at 15 DSA endpoints and
3 KV comparisons, retained down rows 2.112/3.356/4.397 µs
at prefixes 0/12288/28672 vs 2.272/4.559 at 0/28672 in
1797646683. Implied saving 42 ms at T32768. Check all lengths
before adopting.

B16 shared W2 depth small trial. 1797640534 shared reads
8.91 MB with 31–32 µs slack, estimate 13.82–15.24 µs/layer
or .387–.427 ms/step at B16 C32768 before gate contention.
CPU .189 agent h vs .50 estimate. 864 rank descriptors,
54 static layouts, 1728 sanitizer schedules, 5557248 ordered
products, 702848 B high water with markers. Isolated .02 and
paired .04 h planned. Parallel DSA score FIFO feasibility
.356 h vs .40 including sparse table. Allow .38 h for
PACK probe, predicted 0.94–1.15 µs/query with deeper FIFO
and faster issue if 480–540 cycles/page at P811008.

02:47 UTC. Tail-six 16 1797648181 at 10602953fa (55 s)
gross 1.658/1.705/1.677 µs at P262144/811008/1044480 and
all reference comparisons exact. Meets the integration gate.
Estimate 1.3 agent h to wire the rolling projections.
Relay skew 1797648237 892d155bf1 (83 s) 35 endpoints and
7 cache pairs exact but +.072/.067/.058/.049/.101/.145/.226
µs vs 1797640911 across increasing prefixes. Hold for
real-capture and combination checks, do not enable from
the first index-only gain. Isolated PACK blend engineering
.14 h vs .22–.35 estimate. Synthetic -O3 builds, 14 mocks,
70 rejected corruptions and 320 ownership schedules pass.
A diagnostic -Os non-LTO build failed at the existing LLK
datacopy in the control. Use the standard JIT for device
probe, budget .03 h. B1 DSA decode study next .55 agent h
and .025 h device to capture index timing at 4K/32K.

1797648320 892d155bf1, 99 s. T4096 28-layer sum in ms
213.946 reader plus gains and direct expansion. Join,
join64, join_late, join64_late 212.582/211.960/212.621/
211.855. Join64 late beats this control on 24 layers, only
.657 ms ahead of separately timed prefix32 212.512.
Use the same control in a later timing before replacing it.

SWE-100 queued at 02:45 after release session checks. At
02:44 matched all 26 environment and 100 instance IDs with
the frozen image manifest. Docker 29.2.0, one bridge, 1.2 TiB
free and 93 GiB available RAM for 12 concurrent agents.
Image summary suite passed 5 tests. Check .02 agent h.

02:49 UTC. 1797648419 892d155bf1 99 s, stage 80 expert
pages per reader during sparse attention, B1 C32768. 54
exact route/logit/token comparisons. Sampled ms control
6.3686, repeat 6.3690, times at 48/56/64/72/80/88k cycles
6.3024/6.3105/6.3176/6.3033/6.3173/6.3151. 64 pages
6.3529/6.3482 at 64/80k. Best vs control 66 µs vs expected
32–64. Attention 114.74→135.61 µs while all experts average
92.31→85.17 µs, GDP 61.02→59.97. Net improvement and
need for unmarked validation. Earlier launch could avoid
about 2 µs of final KV conflict per sparse layer (16 µs total)
but also contend with key fetch. Allow .05 h to compare.
Paired down timing test for all four standard physical
prompt sizes, .04 h board. Both implemented with 293+7 CPU
checks in .02 h vs .05 budget. T4096 W2 overlap study
.35 agent h actual vs .60. Updated estimate .14–.35 ms per
layer at 1 µs faster per group and 10 µs per TP interval
depending on helper contention. Sender measurements pending.

GPQA-198 job 1797648519 started 02:48:39 UTC at 111915076a.

### Prompt residuals in registers, 02:49 UTC

Earlier combined mix removed 283/285 µs of normalization at
T4096 in 1797643266, but added 193/168 µs of planner cost on
L5/27. Both layers together lost .533 ms over 213.604 ms
end to end in 1797643490. Try keeping the work on the original
24 helpers per side, at most 171 rows each. Mode 1 eliminates
one 4096-byte tile round trip per row, equivalent to 32.4 µs
of traffic at 43.2 GB/s. Mode 2 removes four such round trips
and associated register waits (129.7 µs of traffic). Expect
50–180 µs shorter normalization, with possible regression
in the gate if full register synchronization hurts it.
Estimated .18 h, actual .12 h plus .04 h projected device.
All nine processor/variant cross-compiles passed. Host
arithmetic under ASan/UBSan matched 1,048,576 comparisons.
199 prior descriptor snapshots unchanged, 24 additional
layouts checked, 293+7 tests passed. Preserve FP32 reciprocal,
round each square before addition and measure each side alone
before combining.

Long seeded KV caution from the CPU index replay (.work/b1-index-next).
For 128 queries against the 512 repeated noisy keys, on average
1920 of 2048 winners hit the busiest bank vs 275 for 811008
real keys. At 64 GB/s per bank for 1024 bytes per winner this
amounts to a 30.72 vs 4.4 µs single-bank lower bound. Keep the
seeded benchmark unchanged and compare to real served prompts.

### Expert output and TP overlap, 02:57 UTC

Bound and agent hours above. Integration estimate .025 h,
actual .012 h. Allow .04 board h for a marked comparison
using prefix32 and the production reciprocal. Keep the
scatter in flight during the next gather, separate the
tilizer notification from the latent slot credit, and
announce the midpoint barrier 8 or 16 rows early. Both
cross-rank waits and all slot credits remain mandatory.
Sem7 is initialized by the program. No remote signal can
reach it until all ranks have sent the initial heartbeat
on the persistent word. Host integration reran all 199
prior schedules, 209760 dependency events and eight
asymmetric rank simulations. 499 arrivals before local
initialization touched only the persistent word. Both
links and four ranks passed the three sender chunk sizes
in the C++ harness. 593 group counts × 24 worker slots
checked under each scatter policy. 293+7 unit tests pass.

### Long decode stripe balance, 02:58 UTC

The real 1M warm8 scan spread was 36.73 µs. Five measured
classes separate worker start time and NoC/VC cost. Replay
of the second eight samples and warm4/warm12 jobs after
fitting the first eight predicts a 212.91→199.75 µs latest
finish, up to .105 ms per step. Compare 75% and 100% of
the page shift with matched control and repeat. The order
of keys is preserved and each rank with fewer than 131072
keys retains the old split. Largest bitmap fits the existing
32 KiB KV staging. Host verification checked 94,471,168
stripe-depth combinations per schedule and replayed
46,520,327 scores, 516,096 local pairs and 129,024 merged
indices per mode including ties, concentrated winners and
partial pages. 294+7 unit checks pass. CPU investigation
.18 h against .55 planned including short contexts, another
.01 h for integration against .025 h, board estimate .02 h.

### Long attention cutoffs, 02:59–03:05 UTC

Estimate .08 h for modelling and .15 h for implementation,
actual .067 and .043 h. 1797647042 spent 9.339 µs/query
through the index, 1.156 applying attention and .248 returning
it. Last scan worker charged .697 to cutoff, with additional
skew appearing as ring waits on other workers. Approximate
FP32 scoring on 128 queries per layer in 1797603235 estimates
2089/2465/8751 scores on the busiest mover at 8192, 32768
and 81920 keys. The .work/cutquant event model charges
695 cycles per page, 21 cycles per key and a 24500 cycle
histogram setup per mover. Dropping those exchanges costs
.123/.231/1.255 µs/query due to extra candidates. Moving to
one early exchange at 12288 costs .222. Omitting final
contributions from shard five or both four and five costs
.364/1.104. All six options lose across two score speeds
and three candidate service rates. Offloading the last
shard's four histograms to the four reducers at the final
checkpoint saves .067–.116 before synchronization variance
and conflicts with remote readout. Keep all three exchanges.

Instead use two counters per bin in the upper half of each
row. Clear the scratch by local NoC. Fold each sign into
512 buckets and expand into the original 2048 fine and
32 coarse counts. Any score outside the two intervals forces
a full recount with the original saturating code. The pilot
and the number, order and payloads of exchanges stay fixed.
Blackhole assembly for four entries drops from 58 to 54
instructions, avoiding four range branches and separating
loads from dependent increments. At 2–6 cycles per entry
plus 1–2k cycles of reduced clear work per row, estimate
.06–.15 µs/query if not hidden. Board allowance .03 h
for eight layers. 32768 histograms with 74575869 scores
matched byte for byte including saturation under ASan and
UBSan. Six simulated cooperating workers retained all
thresholds, score lists and selected indices across 110 cases,
3003520 pages. 294+7 CPU tests passed.

### Rolling million-token projections, 03:06 UTC

The [long-attention notes](tt/dsa/prefill/MULTICAST.md)
give the bounds and conditions. Start W1 on the six spare
workers 16 blocks before end of scan, then W2 on the six
retiring relay workers. Keep projected and mixed pairs in
distinct buffers. Shared preparation and TP exit reuse a
single partial in order. On the two long prefixes the
projection estimates range from 1.11–2.02 ms saved per
4096-row DSA layer. The 262144 point could lose .54 ms.
288 mocked schedules covering 10080 rank descriptors and
1536 C++ relay replays with UBSan passed. Agent .27 h vs
.65–1.0 estimated. Integration .006 h vs .025 h. 294+7 CPU
tests passed. Allow .04 h board for checks with partial
lengths, NaN scratch and both caches. Also compare each
with the ordinary adjacent-window control in the same trace
session. Use absolute paths to the external oracle.

### Preload attention W1 on the previous GDP, 03:06 UTC

B1 32768. In 1797647431 median GDP W1 is 36.98 µs in a
59.52 µs interval. Use spare workers for 44 × 64-tile shards
(5.77 MB per rank) starting 48/52/56k cycles in. At
475 GB/s plus 1 µs setup expect completion at 52.76 µs for
52k and the heaviest W1 bank floor to fall 31.81→19.52 µs.
Alternative 56 shards, 7.34 MB, finish 56.42 with a 15.36 µs
bank floor. After 6.07 µs of residual NoC budget expect 6–12
µs per attention layer before GDP contention. Program order
ensures completion. On the overlapping expert→GDP edges the
32 live input shards are excluded. For this test reject
overlap with attention→expert staging because 21–30 output
shards can alias the attention input. Of the .55 h total
estimated study, .33 h elapsed through this patch. Integration
.004 h vs .025 h, .04 h board estimated. Synthetic descriptors
covered 24 edges, including 21 with previous shared workers.
ASan and UBSan covered 18432 producer bursts, 7272 consumer
chunks and 9216 peer reads. 296+7 CPU tests passed.

### GPQA-198 timeout and anomaly check, 03:07 UTC

Read-only spot check, .02 h estimated, .032 h actual. At
03:07:45 UTC 63 complete with normal stops (subject to
completion-order bias). Two ordinary wrong answers, Physics
5392 tokens and Chemistry 35705. One repeated 24-word
passage flag in recDDxpS9s8cwkqfq Chemistry 18907, correct
309-character final. The last 512 words had 489 unique
24-grams, and 61 of 124 normalized characters in the most
repeated passage match a contiguous span of the prompt.
No terminal loop. Two active streams over 56k tokens showed
all 489 last-window grams distinct too. Minimum completed
throughput 48.303 t/s implies 1357 s at cap against 1800 s
timeout. 16 active streams at 03:08:35, 282348 SSE chunks
(~48% of KV capacity before accounting for prompts, padding
and non-token chunks). A scratch JSON inspection using
splitlines split U+2028 within a string. Confirmed the
tracked analyzers read physical lines and parsed every task.

### Replicate T4096 shortcut stripes, 03:09 UTC

Matched prefix32 controls in 1797645626 show 570–581 µs
of planner stalls after the ~315 µs first gate interval.
Allow .31 ms/layer of potential improvement, conditional on
the front end remaining on the critical path. Early panels
hold 128 rows. On each of 16 stripes a distinct W2 replica
serves 12 of 24 latent readers, optionally also 4 of 16
gate readers. The 11×10 placement heuristic lowers directed
hop counts 5388→3514 including writes, and 16.4% for
the gate. Contention and timing have to be measured. In
particular, compare prefix32 with front-control to quantify
the timestamps in otherwise idle stall words. Agent .33 h
vs .5 h expected to integration, .006 h integration vs .02 h,
.05 h board forecast. Checked 271 unchanged configurations,
151 placements, nine ASan/UBSan host C++ replays with
15 schedules each. Maximum 747648 B with profiling,
747520 without. 296+7 tests pass.

### Reconstruct expert scale headers, 03:10 UTC

Each 896-byte pair includes two sets of 64 shared exponent
bytes. The low exponent is exactly three less than the high,
and in each operand two 16-byte scale groups are repeated
across the left and right faces. The CPU cache traversal
(.work/exps/verify.cpp) compared each byte and both packed
arithmetic directions on all 88080384 tiles in 448 original
bank files, completed at 03:11:51. All matched. 832 bytes
would save 7.14% on the routed planes, 0.670 ms of peak
time at 124.67 active experts on each of 28 layers. The
price is issuing one 256 or 512 byte packet per tile on the
abbreviated plane and restoring 16 header words from eight
loads plus eight packed adds per tile. At 32 instructions
per tile, 24–32 tiles cost at least .57–.76 µs per miss
per reader vs 2.688 µs per full expert at peak. Compare
pipelining and which header to omit. No change to packing,
B1 or prompts. .05 h study estimated, .021 h actual.

### Paired B1 lookahead, 03:11 UTC

Control, sparse alone, projection alone and three combinations.
To avoid overwriting live W1 source shards, each input reader
sends one release per distinct aliased relay after draining
all tags. Relay writers wait only on ports that actually
overwrite an input, using private scratch for preceding reads.
No reader waits on a relay. At most three extra increments
per reader (about .05 µs at 20 cycles each). Hope to retain
the prior 66 µs gain plus 48–96 µs from earlier projection.
Agent .09 h vs .22 h, integration .008 vs .03 h, device
estimate .04 h. Host replay covered 96 descriptors, 9888
subsets, 384 C++ launches with sanitizers and 9216 handoffs.
Also split the new front-only profiling flag on shared_io.cpp
from the expert flag because the same translation includes
both bodies. Corrected before any board execution. 297+7
host tests pass.

03:12 UTC. First GPQA length stop rec5rjeLsEq5Fg7Oj, 65536
generated tokens with no final answer. 38091 words and no
24-word sequence occurring three times. A visible output cap
miss, scored wrong. Retain the predeclared limit.

03:12 UTC. Estimate .18 h to build paired isolated schedules
and .15 h host verification. Target .2–.5 ms across the 28
B16 experts if sufficient reader slack, .04 h board.

03:14 UTC. Expert scale trial, .014 h implementation plus
.021 h host validation against .18 and .15 h estimated.
At each cache miss, transfer one stream in full and issue
fixed-stride packet reads skipping the other stream's header.
Fill that header after the barrier before credit. With
tags, issue the next request first. CPU ASan and UBSan
replayed the reader with out-of-order return within each
tag, 224 batch routing matrices from 1797647486 plus four
high-reuse cases. Both planes were byte-identical at every
publication (145920 W1 and 109440 W2 per setting). W1
payload 1689612288→1568925696 B, packets 471432→1964300.
W2 1718857728→1596082176 B, 479592→1978317 or 2038266.
297+7 tests, checking all eight isolated B16 plans including
release and repeat via the host parser separately.

Final correction to preceding estimates. Paired handoff
investigation .135 h including 4096 randomized layouts,
61314 relays and 407600 signal subsets. Shortcut replica
agent .39 h total, serialized destination floor 619 µs vs
874 original source, revised target .10–.20 ms through
planner. Timing notes in .work/moe-front4096/STUDY.md.

### GDP workers prepare B16 router rows

Study 03:17:58–03:19:08 UTC (0.12 h estimated, 0.020 h used).
In 1797640534 the last route timeline shows 21.77 µs to normalized
shortcuts, 55.63 to both projections, 73.01 to selection. Gate traffic
finishes the two input stripes at 45.55. Over the 20 GDP→expert edges,
hiding normalization alone bounds a 0.435 ms gain. Hiding also the
transposes could save up to 0.911 ms before the remaining reads. Gate
activation pulls of 192 KiB/worker need at least 4.55 µs per 43.2 GB/s
endpoint. DRAM contention from ahead-of-time weights slowed B16 in
1797637751. Try only L1 activation preparation plus 8 × 6 KiB gamma
per edge (<0.1 µs peak DRAM). Eight otherwise unused workers handle two
rows each. For the tiled case each issues 1,152 short writes. Even at
40 cycles/issue this adds 34 µs to two ~22 µs normalizations, within the
~100 µs predecessor. Estimate 0.5 h development, 0.2–0.5 ms net per
step if peer traffic leaves GDP and shared FFN timing intact. Require
paired route and sampled ID equality and count the predecessor cost.

Development 03:19:08–03:20:54 UTC (0.030 h actual). Host replay
checked all 9,216 unique 32-byte writes, then 196,608 bytes on each of
16 gate destinations and 98,304 on each of 24 latent destinations in
exact legacy face order. CPU suites 297 + 7 pass. The experiment
preserves the original bias and inactive-row handling, router join,
top-ten, and split streams. Awaiting paired device replay.

### T384 DSA index distribution

1797637019 and 1797642290 put the paired score consumers near
316–321 µs per 16,384 keys versus a 48.55 µs HiFi4 product floor.
Try four consumers. Move two rows to PACK and UNPACK one page behind
and hold their source ring via an aliased credit queue. No extra tile
storage. Bound 158 µs/window at fixed per-key mover cost. Expect
50–130 µs on late windows or 16–42 ms per cold 32K prompt.
Combined DSA work estimated 0.7–1.2 agent h. The index path took 0.24
agent h and 0.005 h integration. The CPU FIFO mock matched all
35,515,768 scores under UBSan, with equal histogram and ring state.
MATH binaries matched. Require exact device transport before window
timing. Details in tt/dsa/prefill/MULTICAST.md.

03:24 UTC. Mid-eval review and floor audit, estimated .08 h,
actual .033 h. At 103/198 two capped chemistry answers had
no final response and no duplicate 24-word subsequences.
Two repeated passage flags both answered correctly. The second
(recYA3LPsCvF1fTMI) quotes the question, with all 489 trailing
24-grams unique. Count both cap misses as wrong.

The T32768 projection, recurrence and expert gaps in 1797646190
are 0.867, 0.731 and 1.368 s for DSA, GDP and MoE respectively.
Investigate when the MoE W2 lane order delays output. The 4096
FP32 lists average 1535 groups, 520 local parity-slot hits,
~2.73 ms of expert weight transfers at peak DRAM, ~2.34 ms
busiest-lane FPU floor. Measured cadence near 9.3 µs/group
puts 512 groups at 4.76 ms ignoring startup and tail. Another
1 µs/group saves at most .512 ms per layer and only .106 ms
in the calibrated replay with fixed panel timing. Test if smaller
early lookahead and a wider middle can advance critical panels.
Estimate .15 h host study. Require net release gains, including
the effect of lost cache hits on per-group cadence.

03:25 UTC. Route ordering study .15 h estimated, .025 h actual.
Calibrated panel replay on the 28 FP32 lists reproduces the control
at 519.8 parity hits/layer. Opening the last 64 records to reuse
increases hits to 610.6 but delays panel 26 by 21.46 groups and
the modeled completion by 26.1 µs. At lookahead 128 this becomes
684.6 hits and 90.6 µs slower. A different limit keeps the next
candidate within 96, caps the pending displacement at 32 records
and contracts it as the actual backlog divided by 4 or 5 with an
8-record tail. Predictions 563.1/547.7 hits, 35.3/45.8 µs saved
per layer. 9.1/10.1 µs if workers get .75 µs/group faster and TP
10 µs/panel faster. Test those schedules and a 40-record cap on
actual routes. Setup .12 h expected, .04 h device.

03:26 UTC. Bounded displacement prototype took .013 h. ASan
and UBSan on lane_reuse.hpp matched all 32 panel marks, slot
orders and group maps for 2,412 lane schedules including every
FP32 layer's routes. 298 + 7 CPU tests passed. Queue the
prefix32 control on both sides of the paired device test.

03:27 UTC. T384 historical KV. 1797637019 at prefix 32384
spent 362 µs gathering versus 237 µs on local rows. Two
eight-layer traces project a 37.46%→9.84% miss rate with
7,680 additional historical rows. This avoids ~109 µs peak
DRAM traffic at ~15.4 µs of additional staging. Aim 25–65 µs
per eligible window, 10–26 ms total at T32768. Conditional
on end ≤32768 and available helpers. UBSan verified
209,725,440 positions and 51,613,624 gather addresses,
including short gaps. Existing CB0 address packets end
before the independent PACK mailbox. .15 agent h within
.7–1.2 estimated combined work plus .005 h review and
.025 h expected device. Paired trace gate follows exact
isolated transport. No release change.

03:30 UTC. Million DSA review estimated .12 h, actual .048 h.
Earlier cold million run 1797633366 spent 155.37 s on DSA,
8.95 s useful FPU floor. The later paired 1797640911 trace
at 811008 takes 15.421 µs/token for a complete DSA layer.
On real keys 1797646773's replay consumes 13.424 µs/query,
9.422 in index, 7.448 through scan and 6.000 in its stream.
The last worker spent 2.130 µs waiting for scores, 1.367
consuming and 1.061 updating cutoffs. After moving pages off
shard 5, mean scan across shards lies between 7.182 and 7.394.
The direct pilot and private part cost 1.427. Sharing pilot
pages saved .096 and lost .08 overall earlier. Attention and
output cost 1.102 and .242. Prioritize index arithmetic.

Paired HiFi4 score generation took 695.53 cycles/page including
256 FPU cycles. The BH disassembly of the mask blend has ten
bubble instructions per SFPU row from the shift/add dependency
chain and four redundant loads of weights duplicated across
the two column faces. Interleaving two independent mask reductions
and sharing each weight bounds 56 cycles/page at four rows.
At 4160 pages per 512 queries, peak .337 µs/query; cold million
mean 2509 masked pages, up to 1.70 s. Expect .5–1.0 s exposed.
Allow .18 h to code and inspect, .02 h to time. Require
unchanged arithmetic and exact 4-rank records and masks.

03:32 UTC. .034 h spent. First probe build hid add_shift
from the unchanged inverted path, so leave that helper visible.
All six synthetic Blackhole objects now compile. PACK and
UNPACK are binary identical. Expanding SFPU replays gives
272→244 instructions per page. Loads 76→60, nops 40→28
because shuffles remain padded. All 32 ReLUs, 8 multiplies,
24 MADs, 8 comparisons and 28 shifts retained. Revise the
ideal gain to .168 µs at P811008, .85 s cold 1M. Compare
unchanged control on both sides of --fold-mask. PACK blend
and this probe are independent and off by default.

03:33 UTC. The T384 P8192 gather in 1797637019 costs 238.2 µs,
41.6 beyond credits, issue and barriers. Issue 16 translations at
a time alongside K reads. In sparse groups only 16 heads are
active. Skip 128 unused exponential faces, 25,600 SFPU instructions
or 19 µs. Expect 20–45 µs joint per window if exposed. Host DMA
mock matched 52.58 million events, 1,024 descriptors unaffected
without the options. The 3 control compute objects matched. Time
.08 agent h and .004 h integration, .025 h device expected.
Total short DSA trial engineering .47 h vs .7–1.2 estimated.

03:34 UTC. Load 28 of the next 40 expert columns directly in
B1 DSA. Prior 1797648419 spent 20.85 µs of expert savings in
the DSA stage. The busiest bank needs 12.8 µs to read its
five local 80-page columns. A 48/32 split needs 7.68/5.12 µs
at peak within 13.66 µs of selection and 8.64 µs estimated
tail slack. Expect .05–.10 ms over relays if these reads
overlap. The W1 join orders writes to each active scanner's
L1 shard. The 12 other destinations keep explicit handoffs
when paired with projection reads. ASan/UBSan replay verified
40,874,168 prior events, 1,126,400 new packets, 192 paired
launches and 384 descriptor cases. Time .29 agent h vs .60
estimated and .007 h integration. Budget .07 h device. Keep
disabled until the unmarked trace and accuracy checks.

03:35 UTC. T128 shortlist against tail16-third. In
1797647622 the worker-zero W2 list read took 20.43/21.15 µs,
with 17.47/29.54 further µs until eight latent groups on
L5/27. Per-layer planner fanout 2,474,496 bytes shared across
48 reads, down to 589,824 with three lane lists and ~253,366
for populated records. The 28 FP32 panels average 228.68 groups
and 614.7 µs of routed weights at peak. Splitting gate and
latent responses onto both networks lowers the 45.51 µs busiest
tiler bound to 27.31. Test with early gather, overlapped faces
and a separate tilize path. Expect 25–65 µs/layer, .7–1.82 ms
at T128. Checked 506 synthetic and 28 recorded panels, 816
delay schedules, 215 older bodies and all legal latent counts
0–536 on 24 workers. Agent .35 h vs .50 estimated, integration
.006 h, board budget .04 h. Prior direct B1 host tests 301+7.

### GPQA generation headroom

At 133/198 completions in 1797648519, 7 of 14 misses consumed
65,536 tokens with no final answer. All seven had zero repeated
24-grams. The pinned card specifies Max effort for its score
tables but no GPQA cap. Do not replace answers or recompute the
first score with retries. Freeze an additional full run at
122,880 output on the conversation profile, which is BF16 with
983,040 KV tokens and 131,072 context. The maximum of 198 input
lengths in the native template is 2,831, so no clipping is
required. Apply the same recipe to its paired GPQA-10. Keep
the original fixed setup available with the standard profile.

Sizing study .05 h estimated, .018 actual. First 135 completed
jobs, including 18 ≥32K and 7 capped. Bootstrap 400 complete
sets with replacement, seed 22171. Extend censored lengths
using an exponential tail of mean 32768/ln(18/7) = 34,695
tokens. This extrapolation excludes the unfinished requests
and is for allocation only. Wall replay uses 1797647996 and
1797648519's full-occupancy steps. With 16 users, median time
1.12→1.29 h, p95 1.30→1.53 h. Peak live tokens p99 583,623
→843,966. The extended load exceeds 589,312 in 154/400 and
983,040 in 0/400. Estimated mean clipped count 10.4→2.0.
The new comparison includes a server profile difference. Report
both full sets independently with the actual cap counts and
intervals. Allow .06 h engineering and 1.8 h for the full run.

03:38 UTC. Extended GPQA wiring .017 h. Re-tokenized all
10/198 prompts, maxima 263/2831. Existing manifests agree
with both standard recipes. Two CPU tests initially failed
because the helper sent an explicit cap with the standard
task. Preserve that original command and only pass the new
cap with the conversation pool. Tests now check both commands,
including the cap and context guard. All 302 + 7 CPU tests
pass. A synthetic manifest test rejected six individual
corruptions to the recorded configuration. For the final
extended runs use serving.release gpqa10 or gpqa198 with
--profile conversation. Run all questions once at each cap
on release settings and keep these runs distinct.

#### Recurrent head release, Dec 19 03:42 UTC

1797647431 B1 32K shows mean GDP events at 8.51, 38.04,
49.73, 55.09 and 55.15 µs with 4.336 µs to residual
and 1.584 to the next program. 61.01 vs 42.74 µs across
32 GDP layers leaves 0.585 ms. The 11.69 µs W1 completion
through recurrence includes a central join across all 32 workers
and six serialized head starts. Each head needs just five
or six writers. Signal those reads from their producers after
the BF16 writes drain, leaving the layer-wide join for timing
and the second projection. Only 35 increments vs six at the
leader, now spread over 30 senders. At most 374 µs per step
can be hidden here, expect 1–2 µs/layer (32–64 µs per step)
from earlier starts, less if the tail waits for one slow
writer or the extra atomics delay W2. Estimate 0.15–0.35 h.

03:44 UTC. Preparation took 0.09 h including the marker
inspection. Compare whole-stripe signals and splitting the
five crossing stripes after a head's last rotated tile.
C++ simulation under ASan and UBSan checked both writer
variants across 32 stripes. Every increment observed all
its head's inputs behind a completed write barrier, exactly
5, 6, 6, 6, 6, 6 increments. All 303 + 7 CPU tests pass.
Device gain pending.

#### Four-way zero cutoff, Dec 19 03:44 UTC

Layer 39 had a tie of size 1913 in 1797631551. Measure
short-circuiting the terminal radix passes when the crossing
bin is proved entirely zero, preserving input order. See
tt/dsa/prefill/MULTICAST.md for the counts, fallback proof
and physical byte floor. Optimistic 74 ms per 32K prompt
against ordinary selection, ~10 ms vs repeat-exit. New
384-row check compares the tail to native outputs including
the earlier rows in history. The mock reproduced 8,388,608
IDs including 1,617 low-bit fallbacks. 303 + 7 CPU tests
pass. Estimate 0.7–1.2 h across four short-path trials,
actual 0.65 h including 0.15 h on the zero case plus
0.01 h integration. Time on real, tied and synthetic
data before any decision. Defaults unchanged.

#### Projection activation delivery, Dec 19 03:45 UTC

Measured W2 interval 5.36 µs per GDP layer in 1797647431
includes 32 serialized increments before the last worker
starts reading the 768-byte activation on the boundary core.
At 43.2 GB/s one port takes ≥0.569 µs to serve these 32
copies. The ceiling for eliminating other work here is
153 µs per step before mandatory W2 math. The measured
~95 cycles per increment and barrier share in the GDP
prompt study (tt/gdp/notes.md) suggests saving up to 21
such sends with eight independent groups of four workers
(1.48 µs at 1.35 GHz). Allowing for the extra hop, aim
for 0.4–1.0 µs/layer. Try both W2 alone and W1 too, and
a direct 32-way write of the phase number in place of
the atomic increment. Each phase has just one sender
per receiver and W1 globally drains before W2. Estimate
0.12–0.2 h.

03:47 UTC. Implemented five phase delivery variants with
atomic increments or a nonposted four-byte semaphore write
from the stable source word. The local word on the boundary
core remains private. Receivers use a single producer per
phase and the first W2 signal requires all 32 W1 arrivals.
The relay source therefore cannot change during a copy.
The C++ host simulation exercised both kernels on 200 shuffled
placements per mode, 64,000 worker-phase deliveries with
exactly one sender each. ASan, UBSan and 303 + 7 CPU tests
clean. Preparation 0.04 h plus device comparison pending.

#### Chronological sparse attention merge, Dec 19 03:49 UTC

1797646773 P811008 takes 13.424 µs per query including
7.448 through the scan and 9.422 to index arrival. The
remaining 1.974 µs between these events includes transport,
ranking, refinement and two stable 10-bit passes over
2,048 selected positions per owner row. Focus on the last
operation. Remapping offsets to absolute positions and two
histogram sweeps load 8192 words of IDs or counters plus
two TOP loads of the positions being counted. Fuse both
histograms with remapping to remove 4096 reads and two loop
branches per winner. Bounding 20 cycles per winner at
1.35 GHz and 512 queries per program gives 0.059 µs/query
or 0.43 s over 917,504 rows × 8 layers (ceiling for this
assumption). Expect .02–.05 µs per query. Reuse CUTOFF
above the still-live IDs. Apply only at 131072–1048575,
retaining the bitset path below 131072. Estimate .10 h
engineering plus .02 h on-device. Study of selection,
transport and earlier results took .022 h.

03:50 UTC. Host ASan/UBSan comparison matched 8,388,608
positions across 4096 rows, 4 and 6 shards. Includes exact
collisions in both histograms, repeated positions, endpoints,
partial last bins, preservation of original candidate IDs
and scratch canaries. All 303 + 7 CPU tests pass. 0.016 h
implementation after the study. Compare to the paired
mask, skew, team-refine and rank-window trace unchanged.

#### Evaluation coverage, Dec 19 03:52 UTC

Reviewed 187 responses in 1797648519, .013 h of .03 h
estimated so far, plus ledger refresh including 1424 completed
device jobs. Two more repeat flags in completed solutions
(recnTTKdBzfuoZ7w7, recwW1A85nfyQpReG) both reproduce prompt
material, have 489 distinct 24-word spans in their final 512
words and score correctly. New caps reck4G4xxv3YnpbtQ and
recl1UtgTVKishAq4 have no final answers. The former has no
triply repeated 24-word span, the latter revisits the prompt
and ends with 489 distinct spans. No evidence of looping.
Estimate .05 h to add per-domain accounting and verify task
IDs, score reconciliation, cap hits and missing answer counts
before comparing two budgets. No changes to grading.

03:53 UTC. Added report_eval GPQA rows per subject and
in total with 95% intervals, output totals, tokens spent
on capped responses and disjoint miss counts. The report
verifies task list, recorded answer, token budget, output
totals and overall and difficulty results before printing.
Six independent corruption tests and correct capped and
request-error precedence cases pass. Reproduced 137,647
outputs in 1797644400 and regenerated its comparison with
1797644933. 304 + 7 CPU tests pass. Actual .015 h.

#### Dense prompt, Dec 19 03:54 UTC

1797617888 L1 mode 1 377.019 / 3999.742 µs for
128 / 4096 rows. Mode 9 with full 64-row input panels
373.752 / 3904.068 µs. Each up/down pair reads
2 × 3072² BF16 weights per chip for 73.728 µs at
512 GB/s. Give W1 the first 24k, 48k or 72k cycles,
saving at most 36.864 µs at that rate. W2 starts only
after 64 rows of W1, at least 27.31 µs at HiFi4 on
32 workers, and the down read can overlap this work.
16 KiB packets take 12 vs 16 issues per column. The
arithmetic path spends 7,864,320 SFPU vector visits
across 4 layers × 32 W1 cores at 4096 rows on five
SFPU walks per activation. Use one pass through all 32
register groups/tile as in the shared expert, preserving
FP32 arithmetic. At 16 saved issues per group that is
145.6 µs/layer before overlap. Aim for ~25–55 µs/layer
at T128 and 150–350 at T4096. Estimate .13 h CPU and
.025 h device. Inspection took .015 h.

03:56 UTC. Implementation and CPU checks .021 h.
Modes 12 and 13 use the exact shared activation on top of
modes 1 and 9. Modes 14 and 15 add 16 KiB weight packets
to those. Modes 16–18 further delay W2 in 15. Both decode
weight layouts and packet sizes visit all 2,304 distinct
tiles per bank exactly once. Synthetic T4096 Blackhole compile
yielded identical UNPACK and PACK objects and MATH text
2876 → 2440 bytes. 304 + 7 tests passed. Require all ranks
and eager vs trace to agree, bitwise normalized inputs,
updates and residuals vs the ordered control on the device
and the original FP32 thresholds.

#### Two-face FP32 score packets, Dec 19 03:56 UTC

Earlier masked score cost 695.53 cycles including a HiFi4
floor of 256. The 2,509 mean shared pages use ~30.45 ms
per saved cycle across one million tokens and eight layers.
Saving 8 s would require ~263 cycles/page before overlap.
Halve the local PACK output traffic from 4096 to 2048 bytes
per score tile and double the queue depth within the original
32 KiB. Try the two metadata payloads in opposite faces of
one BF16 tile, avoiding an unpack. Test the serial cases first
and the PACK processor only after validating its separate
probe. Keep all output and mask checks. Aim for 25–65 cycles
(~0.8–2.0 s) as part of a larger study of the score loop.
Estimate 1.5–2.5 h total agent work, first stage .13 h and
integration .006 h so far. 22 synthetic Blackhole objects
compiled, including all 441 identical SFPU words in serial
vs PACK and exactly 56 expected address differences vs
control. All 304 + 7 CPU tests pass.

03:59 UTC. Audited 1797648519 GPQA-198, 0.036 h for reply
review, comparison and planning vs .05 h expected. 29 replies
used at least 32768 output tokens, 19 at least 49152 and 11
hit the cap. Refit the continuation projection on all completions
using seed 22171, 500 resamples. The estimated mean excess
above 65536 is 33802 tokens. Standard median/p95 1.17/1.34 h
vs 1.15 h measured. The 122880-token sensitivity run projects
1.34/1.56 h, median/p95 peak 580316/751088, two caps on
average. 234/500 exceed the standard token pool, none exceed
983040. Use the 16-user conversation profile, keep the original
question order and report both runs. These are planning estimates.

#### 04:01 UTC. Sparse page-table replay

1797652723 vs 1797652818, P811008, 8 layers, identical
all-rank IDs, cache and attention. Both use the rebalanced
ring. Average median-worker table and cache-to-barrier
timings dropped .1931/.1842 → .0219/.0540 µs/query.
Average max-worker table .3316 → .0257, consistent with
the saved 9.59 MB at 64 GB/s. Overlap absorbs much of
this change. Host 13.2864 → 13.2373 including readback,
5/8 faster, mean gain .0491, median .139. Compared with
earlier control 1797646773, 6/8 faster and mean gain
.1866. Last scan 7.448 → 7.443 and last index within
.002 of the new control. Actual board .026 and .025 h,
analysis .036 h. Keep as a candidate only.

Team refinement in 1797647042 improved all eight captures
vs 1797639473 by .413 µs/query mean including .446 in
post-scan merge. Try the two improvements together with
adjacent projections, both with and without relay skew.
Skew alone reduced host mean 13.778 → 13.424 on captured
long keys but cost .049 to .226 µs/query in every 1797648237
synthetic window vs 1797640911. Combined expectation ~.4–.7
µs/query at P811008, ~2.5–4.4 s at one million if sustained
over the last 786432 positions. Budget .03 h CPU and .09 h
device. Compare full windows and check tails and cache
before considering release.

04:02 UTC. Added three explicit opt-in schedules to the million
launcher. The team alone, team with sparse startup, and both
with skew preserve adjacent projections and the original six
shards. No default changes. 304 + 7 tests pass, .008 h CPU.

04:03 UTC. 1797652907, .025 h device. The skewed
team-refine and rank-window combination passed all 8
transport checks and full recorded outputs vs 1797652818,
13.2864 → 13.0097 µs/query. Mean/median gain .277/.270,
7/8 faster. Last index .439 µs/query sooner, post-scan
merge .449 sooner. The parallel work again saved time
even with different shard boundaries. Tentative until the
complete prompt, accuracy and HTTP tests.

04:04 UTC. Six-page relay pull. 1797639473 spent 1.740 of
6.395 streamed µs/query on DMA issue including credit waits.
The 16 readers, five generations and six packets yield a
240-request repeating schedule. Precompute it into 2880 dead
bytes in SUMS. Synthetic compile shows ~302 → 172 instructions
per six pages excluding setup. Upper projection along with
short packets .26 µs/query at P811008 or ~1.3 s over cold
million at 2509 mean pages. Try the pull alone before combining.
See tt/dsa/prefill/MULTICAST.md for packet and address checks
(36.54M pages, 3066 schedules). Total of .25 h agent work
so far of 1.5–2.5 estimated plus .01 h for integration.
304 + 7 CPU tests clean. Both switches default off.

04:05 UTC. 1797652997 at 9517dd0df9, 89 s, identical T4096
logits and 28,409,856 state/history bytes. GDP control
119.405/118.951 vs wave64_roll 119.348/119.310 ms. Pairing
each layer across both orders gives 15/32 wins and median
-0.84 µs saving. The trial adds 151 µs per prompt overall
vs anticipated 1.1 ms saving from the earlier isolated layer.
Drop the rolling variant. Analysis .005 h, board .025 h.

04:06 UTC. 1797653087 at 0e1267c0a7, 76 s. Wave64_mix matched
logits and state, 118.930/120.210 → 119.108/118.511 ms for
32 GDP layers. Mean saving 760 µs across the layers vs
1.1 ms expected. 24/32 wins averaging over both orders,
median 29 µs per layer, but one of the two pairs regressed.
The first 16 layers saved 793 µs, the others cost 33.
Try 12 full pairs timed in ABBA order, for the same cold
adapter run with no profiling or inter-layer synchronization.
Use both steady traces in the same process, keep the cold
logits check and compare the full recurrent state again.
Expect <0.2% at 4096 and ~6 ms at 32768 if sustained.
Budget .08 h coding, .04 device including model load.

04:07 UTC. The optional --cold-pairs measure uses the same
prefill admission and request release as the cold adapter
benchmark. One unmeasured warmup and one final pair with
all history and state reads surround the balanced ABBA
interval. Compare every output to the cold reference and
retain the earlier per-layer synchronized checks. 305 + 7
tests including order, final verification, rejected counts
and error cleanup passed. Implementation .019 h.

04:08 UTC. Conversation 1797653163 at 0e1267c0a7, 122 s,
60 launch parameters verified. All three FP32 gates pass.
Recomputed every position bucket. All cold/restored session
logits agreed, including five consecutive agent turns with
0/1312/2208/7744/11776 restored tokens. Also compared every
input, position and logit in all eight session files against
1797639862. Zero differing logits. Review .015 h of
.03 estimated. Corrected earlier issue accounting to 1.740
µs/query for streaming plus .036 for direct reads.

#### Additional direct W2 delay and W1 overlap

At 1797647006 W2 cadence was 53.5 µs per 64 rows,
consistent with (77 µs transport + 29 response and norm)
over two iterations. Trade one of the six entry leads for
another panel of reduction lag. This would give ~35 µs
at three iterations with independent sender work around
40 µs. Entry n+8 still requires all helpers to have retired
n, as entry lead plus lag stays seven. Also try using the
idle BFP8 weight reader for activation pulls and notifying
each head from its W1 workers. 184/220 slowest W1 sends
were resident BFP8, 107/220 crossing head boundaries.
Include the padding worker in the last head's wait.
Improving ~53 to ~47 µs over 62 intervals in 31 layers
would save 11.5 ms before drain. Initial estimate .85 h,
actual .31 agent h so far plus .01 h integration. 400
randomized four-rank schedules with 20.8M events, host
W1 address checks, sanitizer and synthetic Blackhole
compilation passed. 305 + 7 CPU tests clean. Require
isolated checks and uninterrupted paired replays.

**Partial batches, 04:09 UTC.** Estimated .025 h, actual .045 h.
In 1797648519, excluding the first four intervals per steady run,
B16 means at 9 through 16 active rows were 17.836, 18.174, 18.458,
18.806, 19.275, 19.542, 19.802 and 20.156 ms. Inactive expert work
is already skipped. Only 9,151 intervals had 9–12 rows (2,073,
2,035, 3,928, 1,115), vs 174,127 at 16. Even assigning the entire
1.858 ms jump from full B8 to B9 to a removable cost in each such
interval gives 17.0 s (0.41% of GPQA wall). Linear interpolation
between 15.978 ms at B8 and full B16 suggests ~0.74 ms at 12.
These are estimates confounded by context. No gain at either spec
batch. Recheck for SWE concurrency before building a 12-row path.

**DSA twin blend.** 44 fewer SFPU instructions per pair of
vector halves per masked page (272 to 228, vs 244 fold) with
no immediate swap hazards in the emitted trace. At ~2,509
pages/window, 44 cycles on the critical path could save
1.34 s in the million-token prompt, before other bottlenecks.
All 24 symbolic score and mask vectors checked including replay.
Estimate .02 h integration, actual .01 h plus agent design and
queued resident trial. Keep PACK separate pending its control.

**Conversation replay.** 1797653286-02fb46dd22 matched
all 80 replies cold vs warm in five 16-user waves. Example
replies followed the expected repository inspection and edit
reasoning. Warm 53.260 vs cold 104.638 s (projected 64.558 vs
123.819). All 60 plugin settings for replay and teacher checked.

**T4096 GDP preparation.** Worker prepares eight tokens in
34.8 µs including ~12.92 µs convolved tail. Skip unused
activation lanes, off-diagonal beta and the unused decay
rows. Assembly saves 6 × 47 cycles/token and 2 × 268/chunk
on SiLU and sigmoid alone, about 2.1 µs per eight. A serial
upper estimate is 34 ms (512 chunks × 32 layers), ~7 ms if
divided across five preparation workers. Recheck critical
path with paired modes. Host masks and live lanes exact over
2,048 synthetic chunks, compiled for both input modes.
Estimate .3 agent h design plus .02 h integration.
Integration .012 h, 305 + 7 CPU tests clean.

#### 04:15 UTC. Forced completion diagnostics

Stagger job 1797653528 starts each request at a distinct offset
in the long repository source. These are not chat prompts.
Greedy output continues past EOS up to a fixed length. Row 0
stops at token 958 but is forced to 10241. Rows 3 and 4 cover
only 514 and 150 distinct 32-grams before their fixed 2080
and 1920 ends. Row 1 contains highly patterned lists. Check
FP32 next-token choices on all four exact trajectories and
separate repeated histories from those after stop. Select by
prior 32 tokens only. This diagnostic cannot prove how the
trajectory would have started with a different precision.
Estimate .06 h host engineering and .18 h CPU. Initial tool
.009 h. No change to the serving test or to its comparisons.

1797653528 row 4 includes generated imports with increasingly
long names. It matches FP32 top-1 on 1919/1920 outputs,
including all 1738 after repeated 32-token histories. The
one disagreement has FP32 logit gap .142220. Add bounded
rescore and first disagreement positions to reference/forced.py
and check the start of the loop separately. Estimate .025 h,
actual .014 h host changes. First full CPU trajectory .026 h.

1797653528-a6bdc513fd stagger passed all 45 requests,
76,202 output tokens including 37,269 both batched and
solo. All 16 prompt/token sequences match, 30,771-token
prompt continued and five agent turns restored exactly.
53,792 tokens restored as expected, 0/49,144 host decode,
0/45 host first tokens, peak 16, 60 parameters audited.
439 s board vs .2 h allowance across three checks (122,
242, 439 s, actual .223 h). Use these histories for comparisons.

Row 4 prefix rescore took 81 s and identified the only
divergence at zero-based 12, after ttnn.model_preprocessing.
TT chose .common vs FP32 .pre, .1422 logit margin.
Row 3 matched 2072/2080, including 1534/1534 after repeated
32-grams. This shows reference continuation on synthetic
histories, without establishing identical free generation.

#### 04:19 UTC. SWE replay data

Earlier 2-task pressure models projected a speedup of about
9% for 14 workers if cache capacity holds. Need all 100 task
lengths, actual turn times and prefix matches before choosing.
On 44 turns and 1741331 tokens in 1797644933 the existing
non-streaming path serialized IDs at 61.8 ns/token (eight
CPU repetitions). At 100M tokens estimate 6.18 s CPU vs
6353 s wall and about 538 MB disk. Include logging on the
12-worker release run and repeat for final results. No
sampling or server model parameters change. Logging change
estimate .04 h actual .016 h, 305 + 7 CPU tests clean.
Replay plan estimate .17 h, compare modeled 12 vs observed
before using higher concurrency estimates.

04:21 UTC. Added concurrent_tasks to project_eval. One
streaming pass validates each token log against all requests
and sidecar timestamps. Preserve tool delays within each task,
estimate initial setup delay by pairing each new task with the
oldest free worker. Projected order remains shuffled with a
fixed seed and ±5% delay jitter. With 1797644933 this recovers
the earlier loader's 44 turns, 1689570 prompt and 51761
completion IDs counted, and exactly the same gap estimates.
Tests include overlapping tasks and 9 invalid inputs. 306+7
CPU tests clean. Implementation and CPU checks .02 h.

1797653968-8c7155bb65 62 parameters audited. Sampled B2 at
4096/32768/65536 takes 9.8962/10.5526/11.2317 ms (54.031,
52.798,51.917% DRAM) on the standard B16 allocation.

#### 04:22 UTC. GDP normalization offload

Two spare cores on the 11 × 10 grid can take three recurrent
heads each. 6 × 3.1 µs per 64 rows at measured normalization
cost fits in the 47 µs cadence target. Removing two flushes
from each scanner would save up to 6.2 µs × 64 × 32 = 12.70 ms
at T4096. Test RMS alone and elementwise gate plus RMS, both
on top of wave64 and after the earlier changes. Credits prevent
premature overwrite of the eight-deep ring. A forwarding
timestamp replaces the old flush in these two modes. Use
W2 ready to assess gate completion. Host checks covered 96
descriptors, 1,769,472 transfers under sanitizers and 4.57M
events. Synthetic compute and dataflow builds passed. Static
CB at most 532480 on the spare vs 737280 at preparation.
Estimate .5 h offload, total GDP trial work .53 h so far,
integration .018 h, isolated board allowance .05 h. 306+7
CPU tests pass. No release change pending device results.

1797654100-e8cf348225 62 parameters audited. B4 sampled
4096/32768/65536 11.9924/12.3731/12.6063 ms at
55.123/55.465/55.255% DRAM. B2 and B4 ran during CPU
FP32 continuation scoring. Device trials use seven timed
trace groups and report the median.

#### 04:23 UTC. Pilot reads

The repeated setup cost of single-page pilot transfer can
be reduced using two groups of eight pages, in an unused
128 KiB sort buffer. The 7680 common keys save .675 µs/query
at peak, goal .3–.55 µs/query exposed, 1.9–3.5 s in a
million-token prompt. Keep the 16 edge pages on the raw
path. Test exact full capture first and then across windows.
Host address, credit and schedule tests in MULTICAST.md,
306 + 7 CPU tests pass. Estimated .25–.38 agent h, actual
.16 plus integration .008. Estimate .06 h device.

#### 04:25 UTC. T4096 expert input and scatter

1797648320 measured 211.855 ms for all 28 join64_late
experts vs controls 263.894 and 264.216. At ~360–710 µs
additional savings/layer the opportunity is 10–20 ms. Try
sharing three stripes of reads between the two data movers
and batching four groups' setup and notification. The latter
can remove at most ~1.34 µs reorder or ~1.36 µs publication
per group, with overlapping intervals. Traffic model suggests
~65% lower overlap on TP links but a 3–10% higher peak on
NoC0. Model with 1 µs/group and 13/8 µs TP service relief
early and late predicts ~9–12 ms. Include an alternate route
which guards high utilization links. Measure sender service
and group costs together.
Actual C++ simulations across 17 configurations and 0–592
groups ran >56.9M worker groups. All 1,146,880 scatter rows
in fp4096 match. Integrated verify_peers.py passed 256 stripe
sets, 592 reservations and 593 lengths. 306+7 tests pass.
Estimated 1.5–2.5 h, .5 h through design, .01 h integration
and .04 h planned for the first device sweep. Defaults unchanged.

1797654230-336253c81e B8 sampled 4096/32768/65536
15.9838/16.6182/17.1501 ms, 57.588/57.829/57.331%.
Every steady interval matched. GPQA10, SWE-short, GPQA198
estimated server minus benchmark −.4782, +.2248, −.8345 ms.
B8 board .048 h. Host accounting .008 h.

#### 04:27 UTC. Stress case 0

The 127-token greedy stress prompt truncates a tool result
after the first two source file headers at “# SPDX”. Output
starts with repeated words and later answers coherently,
requesting the actual source file. FP32 teacher disagrees
on 62/958 before and including stop (896/958 agreement)
and 37/9283 after stop. Only 5 of the first 958 histories
repeat length-32 spans. Among 7446 repeated histories after
stop, 7439 agree. The first mismatch is zero-based output 2,
with .895 logit gap. The ninth index has gap 7.879 and
the maximum 16.675 is at 198. FP32 full, 958-output
and 514-output recomputations agree on the maximum gap
within .0001. The last uses the exact 127 prompt IDs
and first 513 model outputs, saving FP32 layer traces
and logits from position 126. CPU .126 + .042 + .033 h.

This is an unexplained accuracy excursion. Diagnose with a
single layer-0 residual cast followed by FP32, then replay
the same teacher on the frozen conversation profile both
cold and with a restored 96-token prefix, at 512 outputs.
Estimate .15 h investigation, .06 h CPU and .05 h board.

#### 04:30–04:33 UTC. Propagation controls

1797654405-f9f701a03c, .068 h vs .05 h estimate. Million
B1 latest TP exchange reduced 17.77 / 17.85 → 15.13 µs by
assembling the 16 KiB packet on arrival. Measured step
8.2631 / 8.2516 → 8.2368 ms, 68.987% DRAM, 20.55 µs saved
vs 32–72 expected. 8 × 2.68 µs = 21.44 µs predicted from the
markers. Local release alone 16.05 µs and 8.2556 ms.
All six comparisons matched 262144 logits, 6720 routes
and both output IDs. Include assembled in the combined
million-token trial. Review .01 h.

Reproduce the stress diagnostic from reference/ using
`forced.py ../.work/1797653528-a6bdc513fd --rows 0 --limit 514 --golden _local/stagger-0`
then `perturb.py _local/stagger-0 OUT --mode bf16`. The CPU
goldens include 640 FP32 inputs. Round the first GDP+dense
residual once, run the rest of the checkpoint in FP32.
514 logits KL mean/p95 .077671/.357944, top-1 93.39%.
Mean relative output error .00165 after the cast, .0011
at layer 20, .01454 at 30 and .08281 at 70. With ten
fraction bits instead, KL .006438/.002053 and 99.42%,
mean error .01123 at 70. Long tail despite low p95.
This case is very sensitive even without quantizing weights.
Free greedy reconstruction with --greedy 40 uses only the
original prompt and CPU recurrent state. Allow .25 h CPU.
Script work .05 h, BF16/19-bit CPU .023/.031 h.

04:34 UTC. The same unmodified CPU replay (control mode)
recovered every layer exactly and KL 0 at all 514 positions.
Independent free generation, row 0, first 40 tokens, about
.074 h CPU. The reference begins with “ files, __init__.npy.npy”
and goes on to repeat “odd_prompt_injection”. The first two
tokens and the FP32-preferred token at position 2 agree
between CPU free and forced runs. Both CPU and served generation
show repetition and reference suspected injection when the tool
content ends mid-header. This does not remove the need to check
accuracy against FP32 on the adapter.

04:34 UTC. Expose --tp-packets for the million-token profile
with eight historical key pages. Off without the flag. Enabled
only for trials at present. Implementation .015 h, tests
include unsupported profile and depth rejection.

1797654651-a9fe4e1113 (.074 h). At B16 32K, DSA average
per-layer times 282.91 µs vs 273.79/274.95/276.45 for tall
depths 4/6/8. First projection 62.02 vs 56.75/58.7/60.61.
All directions and controls match output IDs, 4194304 logits
and 107520 routes. Sampled step 20.5124 vs 20.5334/20.4377/
20.4614. Depth 4 was best on forward at 17.3451 vs 17.4193.
Time 4 and 6 again over seven groups of 16 steps without
markers alongside row12_tall. Predicted savings .190 ms GDP
and another .064–.073 ms DSA. Integration .023 h vs .04 h,
308+7 CPU tests, budget .09 h for device. The round-trip
launcher test needed the normal explicit prefix slot count
on its conversation case. Added it and kept the check.

1797655009, T128, 25 s. For the second GDP mode the
mixed layer 2 took 349.40 µs at depth 8 and 360.51,
359.76, 358.80 at 32/33/34. For the first mode,
358.50 vs 368.94/369.52/368.22. On BF16 layer 0 the
best gain was only 1.51 µs. Reject larger depths.
Full FP32 stress row 1 10208/10228, all 2244 after
repeated histories. CPU .170 h. Initial four trajectories
.350 h combined vs .18 h estimated, concurrent with device.
GDP and expert agents finished at .65 h each and attention
at .70 h, including CPU validation and handoff.

#### 04:38 UTC. Expert sender publication

1797654917, .026 device h, analysis .02 h. L5/27 total
through last combine µs for all_late2 8899.6/8796.6,
prefix32 7316.6/7046.2 and join64-late 7255.8/7128.5.
All snapshots exact. At join64-late a sender window took
115.93/128.69 µs mean excluding startup, with credit
1.26/11.40, first heartbeat 9.25/10.08, second 14.80/12.39,
pull 7.12/7.48, fence 8.68/9.24 and other publication
74.82/78.10. Repeated header writes currently flush before
every part of every row. At 128 packets/sender/window even
100 cycles exposed per packet give 9.48 µs/window or
8.2 ms/28 layers before masking by other stages. Aim to
save 2–5 ms. Compare one header per inflight packet
reusing after payload drain and immutable headers across
the 256-row address cycle. Guard the 16-worker,
128-row-window, two-link case. Estimate .14 h implementation
and checks, .04 h device.

The C++ sender simulator ran all 48 combinations of two header
lifetimes, two links (ordinary and early odd), four ranks and
2048/4096/6144-byte chunks under ASan and UBSan. It checked
every send's addresses, distance, packet length, generation,
count, payload offset, semaphore and acknowledgements over all
4096 rows and 16 reuses. 308 CPU tests and 7 image tests passed.
Implementation and checks took .075 h so far. Hardware pending.
SWE100 entered the exclusive device queue's active slot at
04:43:37 UTC on 6ff4361793c, job 1797655417.

#### 04:45 UTC. Prompt replay and finish scheduling

1797655240, .017 h. All 62 release settings and all 11
logit and route tensors matched 1797646190. T128/4096/32768
46.968/421.447/3685.965 ms, FPU 5.21/18.89/17.54%.
1797655035 vs 1797647996, .057 device h and .02 inspection.
All 93 completions identical by seed, usage and text.
B16 T32768 per-user decode 33.305 to 78.057 tok/s, total
29.714 to 29.784, mean TTFT 37.468 to 37.471 s. Individual
TTFT min/median/p95/max 3.701/37.454/67.889/71.271 s to
3.786/37.461/67.817/71.196. First-to-last token duration
.814/4.012/4.021/4.022 to .814/1.681/1.684/1.686 s.
Completion median 41.467 to 39.142 s, last 72.085 to 72.011.
No preemption, prompt replay or host fallback. B16 T128
51.678 to 51.775 tok/s per user, T4096 30.632 to 30.634.
A single running response may consume credits early only if
it can finish inside the remaining chunk budget, bounded to
96 steps inclusive, with a prompt already progressing.
Plan separate token-ID verification, .12 device h.

Shared W2 1797655303 (.004 h) all reported output PCC
.9999946, relative error .002770. 1797655316 (.028 h)
feedback 20.4963/20.3974/20.1518 ms for 1/2/3 stripes,
expert 480.60/476.94/468.07 µs, forward
17.4137/17.3440/17.1358 ms. Identical tokens, logits
and all 107520 route entries. Three stripes save .3445
ms vs .387–.427 expected. Expose for B16 only and repeat
without markers bracketing both depths with controls.
Estimate .08 h host, .04 device.

#### 04:48 UTC. Precision controls

Reader-depth and token-ID test plumbing took .025 h, 309
unit tests and 7 image checks passed. For a direct tool
control, keep the user request and system text and finish
the two headers. Use the pinned Mistral chat template with
a named read_files call, complete tool result and maximum
reasoning effort. Measure free CPU greedy (128 outputs or
EOS) and FP32 teacher on that continuation, then both adapter
paths. The template adds tool definitions, model settings
and delimiters. Its 197 IDs start generation with [THINK].
Estimate .07 h host work, .3 h CPU, .04 h device. For
the broken-input teacher, replace just the ranking bias
during perturbed FP32 diagnostic replay to hold each expert
list in original top-10 order. Mixture weights still come
from the actual perturbed input. Expect relative residual
error to stay near .0016 if routing dominates, climb to
.08 if attention amplification dominates. Check a fully
unperturbed replay first. Estimate .08 h host and .09 h CPU.

All-GDP BF16 control (--protect-gdp full) restores 31
layers. Replacing 3840 BFP8_B columns and eliminating 768
duplicate BF16 columns per layer costs net
31 × 3072 × (3840 × .9375 − 768 × 2) = 196558848
bytes/chip. Physical cold read penalty for the B1 step
without duplicates is at least 342835200 bytes or .670 ms
at peak. After warmup 1797655417 had 731633664 bytes/chip
free and largest 90407296/bank. Estimate .04 h hardware
for a matched conversation-profile replay.

Three-thread control stopped at layer 2 at the exact
equality check, before the first intervention. With four
OMP and MKL threads, as used for these goldens, every
residual was identical and all 514 next-token distributions
gave KL 0. Control cost .015 h. The check stays exact.

04:50 UTC. Replay with expert choices fixed and weights
recomputed, .014 h vs .045 h. The single BF16 cast after
block 0 followed by FP32 now gives mean relative error
.000375 at layer 30 and .000603 at 70 rather than
.01454 and .08281. KL mean 5.1483e−6, p95 1.5942e−5,
all 514 top-1 match. Natural top-10 switches account for
nearly the entire KL difference in that CPU experiment.
They can affect future rows through attention and GDP. It
does not attribute all served error to the router kernel.
Diagnose cutoffs and compare a later cast at 30 (forecast
less than half the KL if the early routes dominate) with
a matched four-thread replay from zero. Estimate .06 h
host, .06 h CPU.

04:52 UTC. After the BF16 cast at 0, the first affected
positions at L5 were 3, 365, 403, 529, 586 of 640.
Maximum displaced rank 10/11 gap .000196 vs median gap
.002159. All sets match direct FP32 recomputation on
their own inputs. Changed memberships by L21/30/41/61/66
grew to 9/47/140/240/234. At 30 the maximum displaced
margin reached .020508. Final distributions reproduce
the original CPU perturbation scores. .015 CPU h.

Add an independent diagnostic switch on the accuracy
runner for BF16 output projection. That leg adds
188743680 bytes/chip or 368.64 µs at peak. Full GDP
and vocabulary combined leave nominal headroom
346331136 bytes/chip at the conversation pool allocation.
The head cannot change any previous route on a fixed teacher
and provides a useful KL control. Verify the loaded stripes.
Estimate .05 h host, .09 h device beyond the GDP-only run.

Moving the CPU cast from layer 0 to 30 reduced mean KL
to .00313635, p95 .007909, 507/514 matches, .007 CPU h.
The layer-70 mean relative error .01918 is still 32×
the value when holding routes fixed throughout. Host .03 h.
Added --bf16-head only to the diagnostic teacher runner.
Dry-run plans match required geometries and enable full
GDP with a 192/112 MB trace respectively. 309+7 CPU checks
passed. Implementation .012 h.

04:54 UTC. The complete tool prompt gives an opportunity
to test greedy API generation without forcing past EOS.
Use its exact IDs twice with an empty and populated
prefix cache. Match prompt, response IDs and cache counters.
Keep this separate from the original 45 stagger cases,
which deliberately ignore EOS and enforce exact lengths.
Generate a fresh FP32 teacher on the unmodified API reply
if it diverges. Estimate .1 h implementation, .035 h device,
.025 h CPU.

04:55 UTC. The CPU control generated 128 greedy tokens in
.18 h including trace replay. All 128 target IDs agreed
between sequential and one-pass FP32. The first BF16 cast
perturbation took .008 h. L66 changed 61 of 324 sets. L70
mean relative residual error .03911. Here the vocabulary
distributions are much more stable than for the incomplete
header, KL mean/p95 .0010875/.006626 and 127/128 match.
The framed response describes the limits of the files read.
Added a separate cold/warm HTTP check and --reply for
teacher generation. 311+7 CPU checks pass, .022 h host.

04:56 UTC. Parallel CPU work. Remaining stage gaps on 1797655240
T128 experts 35.778 vs 1.335 ms useful work, with about 20 ms
physical weight floor and best measured 33.160 ms. At T32768
experts 1719 vs 342 ms. At 1M the earlier 155.37 s DSA towers
over the 8.95 s FPU floor, even after the 23 s recent improvement
in overall time. B16 GDP is 3.271 vs 1.564 ms, DSA
2.255 vs .963 ms. Investigate changes independent of existing
queued work. Estimate 1–2 h/agent, first .1 h each checking
feasibility and bounds.

#### 04:58 UTC. Snapshot at the last full page

First 790 seconds including the launch probe of 1797655417.
At 12 active decodes, 16015 steady intervals averaged
18.923 ms with mean max context 65717. At 11 and 10 active,
18.562 and 18.110 ms. HTTP at 347 completed eval calls had
301042 completion tokens, 7283200 cached of 8108581, zero
preemptions. The early part is biased toward shorter tasks.
Current prefill submits a second full 128-row trace to
process a 1–31 row suffix after saving an aligned snapshot.
Of single-row prefill calls in the longer 790 s window,
355 could omit the second pass without increasing trace size,
at 128/512/1024/2048/4096 respectively 9/57/66/105/118.
11 others would increase the first trace size. Keep their
split. Exclude generated tokens from the checkpoint as usual.
1797655240 T128 extension 52.449/57.307 ms at P4096/28672.
At most 18.6–20.3 s of 790 at those rates (shorter actual
tails read fewer experts). Cost to duplicate each GDP scan
result is 32 × 6 × (32768 + 4224) bytes per chip, ~14 µs
at peak plus extra history reads and synchronization. Goal
25–40 ms per eligible suffix. Estimate .45 h implementation
and CPU checks, .18 h device. No accuracy change allowed.

05:02 UTC. Opt in with --prefix-inline on the conversation
pool only. A 17th private GDP state lane holds one additional
copy of 32 × 6 heads. In the last complete eight-row group
of a whole prompt page, PACK writes the same FP32 tiles to
the carry ring and the terminal CB. Its writer drains the
terminal CB before the final live state, preserving CB
footprint. The direct projection also writes the last three
history rows of that checkpoint. After the trace, CQ0 copies
that lane under the existing prefix owner and eviction rules.
Generated positions, unaligned starts, exact pages and
trace size changes use the old path. No slot 16 in decode.

Host work .08 h. The CPU simulator covers all 4096 counts
and every 1–31 token tail with a lane change. All 314+7
checks pass. Fifty BH synthetic objects across five compile
configurations and control/treatment build cleanly. The
--check-inline session test compares restored and split logits
bitwise and both checkpoint tensors on 4 ranks × 32 layers
for all suffix lengths across all five traces. Require exact
matches and served turn/profile replays before selection.

05:03 UTC. Revisit 12 vs 16 active eval users before fixing
the release concurrency. In 1797648519 steady intervals of the
16-row trace, filling 9, 12, 14, 16 rows took 17.836, 18.806,
19.542, 20.156 ms respectively (mean maximum contexts 56891,
49319, 47416, 45278). In 1797655417 with 12 active, mean
maximum context 86085, measured 19.303 ms. At 21 ms full
the gain bound is 22.6% decode throughput or ~15% less total
wall if decode is 80%. Account for partial occupancy, larger
histories and KV pressure before selecting. Estimate .18 h
model and validation, .06 h full task projections once
replies complete.

#### 05:08 UTC • Conversation length and concurrency

- First SWE100 1797655417 includes a context failure on sphinx-doc__sphinx-9229 after 33 replies. The server received 134734 input tokens on the 131072 profile. Keep this in the denominator. A longer conversation pool could recover at most one point from this case and protect later tasks. Estimate 0.30 h CPU design and tests, 0.20 h hardware. Target the same 16 lanes and unchanged pool charge. Keep the original profile available for comparisons.
- Interim calibration on a live sample (0.04 h). The held-out decode intervals total 273.818 s against 275.083 s modeled. Assigning the dispatch interval up to the following decode to prefill, less a 19 ms decode, gives 92.442 vs 92.665 s with a 37 ms mean absolute timing error. Refit after all replies. The small T128 sample needs a separate anchor.

The 240 Ki-token experimental geometry leaves 16384 positions before the TP scan switch. The B16 stripe grows from 8192 to 15360 keys (8 B each in CB43) and one page table grows from 16 to 30 KiB (CB37). Total extra 70 KiB vs the previous conversation geometry. Prefill TEMP grows at most 14 KiB. B1 uses replicated dual_group to preserve 64-stripe winner order. B16 retains lookup digits and uses regular histogram barriers. Expert scheduling remains both14 via a distinct, guarded --extended-route. The 128 Ki-token route and original memory checks remain in place. The physical KV charge is unchanged at 10,071,572,480 B per chip including output guards. CPU work to first queue 0.06 h, tests 315 + 7. Compare cold and warm with 1797653163.

A separate FP32 stream requested at 05:11 for 245248 + 512 tokens (5 idle-priority threads, 16384-row chunks). Estimate 3.1 h after the 96 GiB headroom gate, from 1M costs with linear and quadratic terms. Preserve all tool masks. The final rows of a truncated 1M repository excerpt are masked tool output, so this shorter context uses its own full question suffix.

#### 05:15 • Pricing the actual SWE workload

Estimate 0.10 h CPU, spent 0.06 h including exploratory fit. serving.fit_pool estimates base step by active count, context slope by physical trace, and a base plus per-32K slope per prompt trace. Intervals covering queued nonterminal prefills include the next asynchronous submission minus its modeled decode. GPQA198 1797648519 supplies narrow counts. T128 rarely occurs alone. A free fit incorrectly estimated −27.55 ms/32K for this trace due to correlation with larger trace costs. Anchor T128 at 52.449 and 57.307 ms from 1797655240 instead. Validate against the last third before refitting on all dispatches. This is a projection of service work. Tool delays, changes to prompts, actual shorter tails and asynchronous queueing still affect realized speed.

- Partial 1797655417 sample, held out 413.15 s decode (+0.846%) and 151.64 s prefill (+0.129%). With 910 final rows and 1978 passes across 1101 prompt fragments, 852 final rows would remove one T128 pass through inline checkpoints. Estimated maximum savings 49.64 s of 439.41 s in prompt passes before extra writes and shorter-tail expert savings. Refit on complete jobs for concurrency estimates. Replay keeps prompt checkpoint locations unchanged and rejects partial calibration files. Tests 317 + 7.

#### 05:17 UTC • End-of-context adapter check

Use a restored long teacher with the same shuffled pages and short real-token companions through 2, 4, 8, 9 and 16 active rows. Rotate slots just before, at and just after page boundaries, including padded rows in B9. Compare all logits bitwise to the solo teacher on every step and verify that exact GDP prefix length was restored each time. Estimate 0.05 h CPU, actual 0.035 h including the CPU model double reaching the last row of its 4608-token test cache, 318 + 7 tests pass. Hardware estimate 0.025 h at 32K and 0.07 h at 240K. Use existing 32K during the separate 240K FP32 stream's host RAM wait.

#### 05:18 UTC • Batched transfer from MoE to GDP

Test B16 --compare-schedules batch_next on row12_tall. Feedback markers in 1797647129 on the 28 eligible edges show 55.185 µs average to W1. Two edges are likely limited by dispatch. Depth 6 predicts 0.237 ms gross exposed W1 saving at C32768 (0.178–0.296 ms over the modeled bank and endpoint rates), before any loss on the expert side. No reduction in whole-step bytes. Move 135389184/201341952 useful B per chip at depth 4/6 from GDP to MoE (149323776/223985664 physical B). Use two immutable fragments per stripe in existing L1 beyond the live 12288-byte router range. All three down-weight readers per bank must finish before that bank's publishers read. No cross-program semaphore wait.

Estimated 1–2 agent h, actual 0.322 agent h plus 0.01 h integration. Preflight 1728 synthetic TP rank pairs, 36 graphs, 409600 W1 packets under address and undefined behavior sanitizers, 27 Blackhole objects with 6 unchanged controls. CPU tests 320 + 7. Budget 0.04 board h per control/depth4/depth6/repeat comparison. Check exact logits, separate marked vs unmarked. A gain must cover both dependent stages and the effect on dispatch.

#### 05:19 UTC • Masked score appends

127+ seconds of 1M attention work justify another long-scan trial. Keep chronological append order, optimize packing two masks and separate positive thresholds from mixed signs. The branch-free inner loop advances the list pointer only when the candidate beats the threshold. No change when near compaction. Model savings 2.1–2.6 s at T1M from 25–26 to 15/20 issued instructions per hit. Delaying the final checkpoint had only 0.02–0.08 µs/query predicted benefit and would double hit traffic, so do not pursue it. See tt/dsa/prefill/MULTICAST.md. Estimated 0.5 agent h plus 0.05 h device, 0.35 agent h spent and .01 integration. Host tests include 262144 pairs under UBSan and 15300 instruction-level cases per version. Compare live expanded replay and pair the unmodified reader on seven T4096 windows with byte equality.

#### 05:22 UTC • T4096 local TP delivery

The sender uses one NoC to write a local helper plus both directions of the fabric ring. In 1797654917 the 128-row publication interval had 75–78 µs packet work, excluding pull waits, credit, heartbeat and fence. Each of the two senders writes 64 × 8192 B locally per panel. At the 43.2 GB/s endpoint rate that is 12.14 µs or 10.87 ms across 32 panels × 28 layers. Model 4–8 ms realizable before masking by routed sums, computation, or fabric. Reassign only these writes to the other NoC. Keep every readiness, credit and heartbeat check and deliver all per-row signals from the original BRISC after its final barrier. Same physical bytes on DRAM and fabric. Estimated .15 h implementation and verification, .04 h device.

Local copy preflight, 05:25 UTC. Implementation and tests .052 h vs .15 estimate. The 192 simulated sender/reader streams exchanged 393216 full rows with 12288 heartbeat grants. All passed ASan/UBSan, including early odd and both header modes. Compiled 24 synthetic Blackhole data mover objects. Static CB peak unchanged at 747648 B profiled, 747520 B otherwise. Hardware pending. Also isolated the hit_path reader in the full selection comparison, keeping the scalar path on the control. SWE100 1797655417 recorded another context failure on sympy__sympy-13091 with 132266 input tokens. No individual retries.

#### 05:27 UTC • T128 overlap and partial expert groups

Tail16-third costs about 1184 µs per layer. Issuing weights on first occurrences, skipping reads for inactive rows and reducing SFPU work may save up to 90.5 µs/layer after bandwidth limits, or 2.53 ms over 28 layers. First trial excludes changing MATH shape. See tt/moe/prompt/pipeline.md. Agent estimate 1–2 h, spent .46 h through handoff plus .02 h integration. Hardware estimate .04 h. 534 planner inputs, 245760 selected rows, activation messages through 536 groups, all 23 opt-in schedule pairs, 300 synthetic BH data mover and 18 compute builds. Existing 537 descriptors and 373 preprocessed bodies unchanged in the agent comparison. Replayed the three queue depths with sanitizers here, all lengths 0–179, 64 routing/arrival schedules. CPU suite 320 + 7. No changes to release selection until measurement.

#### 05:27 UTC • Reuse the index query over two pages

Resident probe, 695.53 cycles/page in 1797638775 vs 256 for the four HiFi4 dot tiles. Reusing 8192 operand bytes per pair represents 64 cycles/page at 64 B/cycle. Estimate 0.61–1.37 s at 1M for 20–45 exposed cycles, zero if SFPU limits. Compare the K-loop alone and with adjacent score tiles including wraps. See MULTICAST.md for the control and tests, 36 synthetic BH objects and 36864 symbolic pairs per mode. Work .12 h vs .24 estimated, integration .005 h and board estimate .03 h.

#### 05:35 UTC • Reuse limits and half-full groups

T4096, 28 captured FP32 routes replayed with cumulative TP dependencies. Permuting the next five groups to find another hit in the current panel cost 1.6 µs/layer in the best radius-96 cap-32 schedule, 44.1 vs 45.8 µs predicted gain. A deadline relative to each panel cost ≥16.9 µs past control. Even 1034 hits/layer with zero deferral gives 121.7 µs/layer, falling to 33.0 if other group optimizations save .75 µs. Keep the existing drain sweep, skip the permutation. Planning .10 h vs .12 estimated.

T128, 69.77 of 76.23 groups/lane eligible for 16-row MATH, 12.19 shape changes. A 16-cycle saving across each of 192 dot tiles gives 158.77 µs of service reduction. Shortened SrcB unpacks cover the same time and the DRAM bound caps available savings at 90.5 µs. Forecast 31–61 µs/layer (.87–1.71 ms) if the exposed wait drops .4–.8 µs/group. Tested the actual LLK operand and destination sequences on host. 52 synthetic data mover and 78 compute objects compiled. Dot patch .20 h of the .65 total expert agent hours vs 1–2 estimated, integration .01, device .05 h estimated. Hold default until exact comparisons.

#### 05:36 UTC • DSA rank window

P811008 sampled forecast .112–.199 µs saved per query by ranking within the last cutoff window. See tt/dsa/prefill/MULTICAST.md. Keep a complete fallback for failed repairs and compare bitwise in seven windows. Additional narrow histograms worth .035–.087 µs/query in an instruction estimate, ~.2–.55 s at 1M before overlaps. Revisit after the first trial. Agent .56 h cumulative through the patch, integration .01 h, board estimate .05 h. 10000 UBSan list cases (1276 failed repairs, 106 stable splits), 16960 fast path cases, 1152 rank descriptors, eight synthetic reader and writer builds.
