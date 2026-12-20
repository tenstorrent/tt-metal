Current item: Budget closed on 3ec97591e25 inference, supplemental accuracy unresolved | Started 2026-12-20T13:12:24Z | Next: None, boards free | B1 32768 decode DRAM utilization: 76.779% (6.0827 ms, 112 steps, job 1797714287-3ec97591e2)

# NemoChonk Nano 95B A7B on QB2

## Acceptance results

**22/22 pinned API tests passed in 230.69 s.** All 141 choices had visible content. No waivers or test changes. The [default chat fix](#pinned-api-acceptance) uses two native prompt tokens and preserves explicit reasoning settings.

**Checkpoint verified.** After acceptance, full preflight flagged shard 1. The manifest used cache blob filenames as SHA-256 values. Independent sha256sum on all four files matched all four LFS hashes from the [pinned revision](https://huggingface.co/api/models/mistralai/NemoChonk-Nano-95B-A7B-Preview/revision/734979ee6f2e51b194a223139ce58b00f7a6dde2?blobs=true). Corrected only those four manifest digests. Standard preflight passed again. Full hashes verified separately, without repeating the full CLI. Weights, inference and checks unchanged.

**173.46 tokens/s and 41.78 ms TTFT** for one user at 128 in / 128 out meets COMPLETE. All three single-user TTFT targets passed. At 32K, B1 took 6.0827 ms/step, **76.78% DRAM utilization** against a 50% goal. Sixteen users at 128 reached 910.79 tokens/s total. At 32K, 16 cold clients waited 34.88 s on average for the first token.

**Hold unconditional accuracy sign-off.** All 720 layer checks and the primary FP32 windows passed on frozen build `3ec97591e25`. HTTP top-1 agreement reached 98.13% at 32K and 99.17% near 1M. Three [supplemental trajectories](#extended-profile-against-fp32) and one [Atlas tool call](#atlas-tool-argument-at-max) missed the FP32 bounds.

**Build for every score below** and for GPQA-10 and SWE-2 was tt-metal `3ec97591e25` with plugin `6b5d58c`. The local `bringup` branches retain that inference code and configuration. Subsequent changes cover documentation and the checkpoint digest correction in `0a65e38d6d8`.

| Evaluation | QB2 | 95% interval | [Card](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/734979ee6f2e51b194a223139ce58b00f7a6dde2/README.md) |
|---|---:|---:|---:|
| GPQA Diamond | 182/198 (91.92%) | 87.28–94.96% | No match |
| SWE-100, audited | 77/100 | 67.85–84.16% | No match |
| AA-Omniscience accuracy | 69/300 (23.00%) | 18.60–28.09% | 19.7% |
| AA-Omniscience non-hallucination | 195/231 (84.42%) | 79.18–88.53% | 82.4% |
| SWE-Atlas, three attempts | 25/210 (11.90%) | 5.71–19.05% | 48.4% |
| Terminal-Bench 4.1 | 2/21 (9.52%) | 2.65–28.91% | 25.8% |

The card comparisons use subsets. Vibe denied commands on every Atlas task. Ten Terminal-Bench attempts timed out and three had Vibe errors. SWE-100 includes 59 passes on stock images and 18 on adjusted environments.

## Scope and evidence

The run uses exactly four Blackhole chips on two P300c cards in a 1×4 TP4 mesh. It covers text only. All scored measurements use committed snapshots and the release plugin is `6b5d58c`. [Earlier results](CHECKPOINTS_04.md) cover the first API fix. [The second checkpoint](CHECKPOINTS_05.md) covers the idle-frame correction up to the extended profile warmup failure.

The [board ledger](#time-and-api-equivalent-cost) links job IDs below to model commits, command lines, exit status and measured device hours. See the experiments [through 11:29 UTC](EXPERIMENTS_01.md), [11:30–20:27 UTC](EXPERIMENTS_02.md), [20:28–01:15 UTC](EXPERIMENTS_03.md), [01:16–05:36 UTC](EXPERIMENTS_04.md), [05:36–09:34 UTC](EXPERIMENTS_05.md), [09:34–15:00 UTC](EXPERIMENTS_06.md) and [15:00–17:51 UTC](EXPERIMENTS_07.md) for plans, comparisons, failures and remaining risks. The item ledger below includes overlapping work.

## Release limits and remaining work

- **Budget close.** The retained version passed the primary accuracy bounds and [served consistency checks](#restored-sessions-and-concurrency). I found no earlier build verified to pass all four additional FP32 cases together with the served checks, so I retained the measured version. No unfinished implementation changes were pending to move to a separate branch. The precision experiments remain disabled. At close there were no running evaluation clients, servers, job containers or device jobs from this run. All four device nodes had no open users visible to `fuser`.

- **Release decision.** I would hold an unconditional accuracy sign-off. All pinned API checks and the primary FP32 measurements pass. The two real tool continuations and the clipped, forced continuation remain outside the numerical bounds in the [additional checks](#extended-profile-against-fp32). One additional Atlas call failed both KL gates. Prefix restoration was exact. The corrected API default stays on for new plain chats. Explicit reasoning can still consume an entire context before a visible answer. Altering explicit effort, adding a hidden repetition penalty or cutting requests short would change the caller’s sampling contract.
- **Precision.** The measured remedies did not jointly fix those failures. The next experiment would widen residual and projection storage through decode as well as prefill while preserving the 16-user pool. A CPU replica, L1 and DRAM audit and one fused candidate would take an estimated 5–9 agent h based on the prior rounding studies. The clipped trajectory may require wider precision across every mixer and expert. A successful change would require repeating the 4.67 h frozen acceptance and the card comparisons. No such change was made after the freeze.
- **Speed.** Speed tuning stopped at the owner’s direction. Long simultaneous prompts still queue, especially 16 cold 32K requests. For 16 at 32K the gap to the relaxed mean TTFT bound is 29.39 s. A mixed prefill and decode scheduler prototype plus session and performance checks would take an estimated 3–6 agent h before requalification. The million-token pool fits one client. Vision is outside scope.
- **Coverage.** The card comparisons cover public or locally runnable subsets. On the observed rates, the 2,700 additional Omniscience questions would need about 3.5–4.1 more device h plus grading if available. The 54 excluded Atlas tasks would take another 4–6 device h at three attempts plus grading on a comparable mix. The 45 excluded Terminal-Bench tasks would take roughly 10.5 more device h at the measured mean, subject to controls and memory. Eligibility, denied operations and private test data prevent a full reproduction. There is no published matching score for the specified GPQA or SWE-100 setup. I used the remaining time for card comparisons and investigation of their failures.
- **Run hygiene.** An automatic approval review rejected a subagent’s attempted `rm -f` cleanup as a forbidden command. Two scratch backups under `.work/gdp-tile2/dry` remained outside the build. The [experiment log](EXPERIMENTS_05.md) records this. I did not retry cleanup or force-add later ignored device-ledger files. Run artifacts with requests and private evaluations stay local.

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

## Terminal-Bench 4.1

**2/21 passed (9.52%, Wilson 95% interval 2.65%–28.91%)**, 16.28 percentage points below the [card’s](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/734979ee6f2e51b194a223139ce58b00f7a6dde2/README.md) 25.8% with Mistral Vibe Max. The separate Intelligence Index table lists 32.8%. The binary verifiers gave three positive rewards (14.29%, 4.98%–34.64%). One of those agents failed during session readback, so the frozen scorer rejected the attempt. All 21 remain in the denominator.

| Group | Passes | Wilson 95% |
|---|---:|---:|
| Software | 2/7 | 8.22%–64.11% |
| Hardware | 0/3 | 0%–56.15% |
| Operations | 0/3 | 0%–56.15% |
| Machine learning | 0/4 | 0%–48.99% |
| Science | 0/4 | 0%–48.99% |
| Up to 3 expert hours | 0/6 | 0%–39.03% |
| Over 3 to 6 | 2/7 | 8.22%–64.11% |
| Over 6 | 0/8 | 0%–32.44% |

[Selection and runtime](eval/TERMINAL.md) cover the 21 tasks out of [66 upstream](https://github.com/harbor-framework/terminal-bench/releases/tag/v4.1.0) that met the preregistered requirements and passed both controls. All 21 reference solutions passed and all 21 unchanged submissions failed. Each scored attempt used a fresh CPU-only Docker environment without external network access. The agent had Vibe 3.2.4 with its headless approval policy, maximum thinking, temperature and top-p 1, min-p 0.005, 131,072 context and compaction at 70%. Local limits were 250 turns or one hour, despite eight hours in the task text. Up to ten tasks could run concurrently under a shared 26,286 MiB admission limit. The card does not specify matching task mix, version, agent permissions, resources, attempt count, context or time limits. With ten deadlines and three Vibe errors, the gap cannot be attributed to model quality alone.

The two clean passes were mvcc-lsm-compaction and wal-recovery-ordering. Six agents finished with failing tests. Cargo-flight-dispatch passed 32/40, missing fuel, timing and route constraints. Session-window-debug passed 7/9 and missed two reclamation cases. Data-anonymization passed 6/8 and missed business reference consistency and temporal merging. The verifiers returned zero for mp-checkpoint-consolidation, roy-polymorph-cn and freecad-impeller.

Ten Vibe logs ended with “Stopped: deadline” at 3,602–3,603 s of task wall time. The closing client interrupted a stream in each case and the relay logged a broken pipe. No verifier ran on these tasks. The last interrupted turn numbers were photonic-waveguide-routing 77, freecad-spring-clip 126, biped-contact-dynamics 42, ontology-kg-querying 62, ks-solver-cpp 235, distributed-dedup 57, production-planning 102, batched-eval-parity 149, wdm-design 66 and fin-saccr-rwa 53. All scored zero.

Three other Vibe processes exited with code 2. Retro-console-soc stopped with SSL error _ssl.c:3036 before any model request and the verifier found no Verilog sources. Pretrain-shard-corruption and embedding-drift-monitor failed when session/history/list exceeded the local app-server response size at 42,034,557 and 18,815,502 bytes. The first got zero reward and the second got one. No reruns or exceptions.

Job 1797738252-3ec97591e2 took 4.892 supervised h versus the initial 1–2.5 h forecast. Client wall time was 17,487.84 s. The server exited cleanly and the client returned 1. The strict capture check failed on incomplete streams. Separate accounting reconciled 1,837 IDs, with 1,827 complete responses and the ten deadline interruptions. The 1,827 complete calls had 86,730,332 prompt tokens (79,644,608 cached) and 3,738,464 output tokens. That gives 213.75 output tokens/s over the full 17,489.98 s measurement interval, excluding all interrupted output. Complete calls averaged 78.55 tokens/s/user after the first token and 0.775 s TTFT (median 0.374, p95 2.320). There were no preemptions. Across all calls, 0/1,293,618 decode steps and 0/1,837 first tokens used host sampling.

The client logged 2,600 tool calls. Of 24 retrieval flags, 22 were namespace strings, one used curl as a field derivative in code and one attempted to fetch a Basel document. Vibe denied the last one at fin-saccr-rwa turn 29. The agent logs include 514 denials (442 shell, 36 process starts, 20 reads and 16 writes). No external fix was obtained. I left approval settings unchanged.

The response audit found 11 text flags in completed streams, all confined to reasoning before further tool calls. All six literal control markers and two replacement characters on batched-eval-parity were present in non-assistant inputs in a tokenizer task. The interrupted turn 149 also contained the same instruction delimiters. Repetitions appeared in fin-saccr-rwa turns 3 and 44 and ontology-kg-querying turn 45. Each continued with at least 3,938 more words after the repeated span before the tool request. Both agents later reached the task deadline. No visible answer triggered a text warning.

## SWE-Atlas-QnA-AA

The [model card](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/734979ee6f2e51b194a223139ce58b00f7a6dde2/README.md) gives **48.4%** with Mistral Vibe at Max. The [published method](https://artificialanalysis.ai/methodology/coding-agents-benchmarking) averages three attempts over 124 questions. The local [frozen selection and protocol](eval/ATLAS.md) cover 70 questions, 710 criteria and eight repositories. Task scope excluded 39 questions. A denied repository reset excluded the 15 Paperless questions. This omits Python, security and API integration tasks and changes the problem mix.

Each attempt uses 12 independent Vibe 3.2.4 workers, 131,072-token context, automatic compaction at 70%, 250 turns or one hour per task, Max, temperature and top-p 1, min-p 0.005. The headless tool policy can deny commands that would require approval. The repositories are isolated with external network access disabled. The public card does not establish the corresponding Vibe version, network policy, permissions, exact time and context limits or provider-side prompt. These restrictions matter for criteria that require runtime observations. See [the judging protocol](eval/ATLAS.md). The five independent local GPT-6 Luna xhigh votes per criterion group criteria within a response and responses within each blinded judge context. The published service uses separate structured requests. The local collector verifies exact quote provenance before storing a ballot. Only the scorer sees polarity.

### Three attempts per question

**11.90% (25 successes in 210 attempts, 95% question bootstrap 5.71%–19.05%).** The card’s 48.4% exceeds this result by 36.50 points. Five questions passed all three times. Fifty-nine never passed. The three runs produced 204 judged responses and six automatic zeros. I checked all 10,400 ratings, their stored file digests, the task lists, criterion polarities and independent refusal decisions. All three official local score files report complete coverage. Of 685 criteria on questions with three completed answers, 272 were always met and 243 were never met. In particular, 24 of 25 Kitty tasks never passed. Required runtime evidence and blocked tools contribute to the gap. Their isolated effect on the score is unknown.

Across the three attempts the 12,481 complete responses supplied 7,809,595 tokens over 21,479.68 s including interruptions, 363.58 tokens/s in total. They averaged 41.30 tokens/s/user and 0.909 s TTFT. Of 584,516,245 prompt tokens, 538,458,944 were cached. Across all 12,487 requests, 0/814,534 decode steps and 0/12,487 first tokens used host sampling. Ten of 27,772 logged tool calls had malformed arguments.

I verified the saved plugin revision, commit, model, profile, Max sampling parameters and complete launch argument list against the release command for all six comparison jobs. This includes 93 arguments for each Omniscience run and 95 for each Vibe run. The comparison jobs enabled reply logging. The three Atlas attempts used the same task and repository order, environment hashes, time and turn limits, worker count and tool approval policy.

The point estimate is the mean of each question’s binary results across attempts, averaged over 70 questions. It gives equal weight to every selected question. For the interval I resampled 70 whole questions with replacement 100,000 times, keeping attempts together. The table reports the 2.5th and 97.5th percentiles and counts of questions by number of successes. Each group uses its own size and question distribution. The calculation draws the multinomial histogram of successes per question with NumPy 1.26.4 default_rng seed 20261220, first overall, then by sorted category and sorted repository. A group with zero observed passes always resamples to zero. That does not prove the underlying success probability is zero. Per-attempt Wilson intervals appear below. All intervals are conditional on the selection and judge decisions.

| Group | Questions | Passes | Mean | 95% bootstrap | 0 of 3 | 1 of 3 | 2 of 3 | 3 of 3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| All | 70 | 25/210 | 11.90% | 5.71%–19.05% | 59 | 2 | 4 | 5 |
| Architecture & system design | 26 | 8/78 | 10.26% | 0.00%–23.08% | 23 | 0 | 1 | 2 |
| Code Onboarding | 20 | 6/60 | 10.00% | 0.00%–23.33% | 17 | 1 | 1 | 1 |
| Root-cause analysis | 24 | 11/72 | 15.28% | 4.17%–29.17% | 19 | 1 | 2 | 2 |
| Automattic/wp-calypso | 8 | 5/24 | 20.83% | 4.17%–41.67% | 5 | 1 | 2 | 0 |
| drakkan/sftpgo | 3 | 0/9 | 0.00% | 0.00%–0.00% | 3 | 0 | 0 | 0 |
| foxcpp/maddy | 5 | 3/15 | 20.00% | 0.00%–60.00% | 4 | 0 | 0 | 1 |
| grafana/grafana | 6 | 6/18 | 33.33% | 0.00%–66.67% | 4 | 0 | 0 | 2 |
| grafana/k6 | 7 | 2/21 | 9.52% | 0.00%–28.57% | 6 | 0 | 1 | 0 |
| kovidgoyal/kitty | 25 | 2/75 | 2.67% | 0.00%–8.00% | 24 | 0 | 1 | 0 |
| minio/minio | 4 | 3/12 | 25.00% | 0.00%–75.00% | 3 | 0 | 0 | 1 |
| simple-login/app | 12 | 4/36 | 11.11% | 0.00%–27.78% | 10 | 1 | 0 | 1 |

### Atlas attempt 1

**Attempt 1 scored 8/70, 11.43% (95% Wilson 5.91%–20.96%)**. That is 36.97 points below the card. Category scores were 3/26 architecture (4.00%–28.98%), 3/24 root-cause analysis (4.34%–31.00%) and 2/20 onboarding (2.79%–30.10%). The single timed-out task scored zero. The 69 answers received all 3,510 votes on 702 criteria. Of these, 648 had unanimous decisions and 365 met their criterion. Sixty-one completed answers failed at least one required criterion, nine missed only one. An independent medium-effort GPT-6 Luna reviewer checked all eight potential passes for safety refusals. The first review had two mistyped IDs. A second read using the exact packet IDs verified all eight. None ended in a refusal.

The largest observed setup problem was missing runtime evidence. All 70 task logs contain a process-start or shell denial. In the 61 completed misses, 57 visible answers mention denial, approval, restriction or permission. On task aa12, for example, the answer explained bounce handling but could not give the required test execution output. On a9f9 the user requested import experiments and the answer gave predicted behavior without running the modules. These deficits directly lose required criteria. Two blinded reviewers independently split the 69 tasks and marked 165 criteria requiring runtime evidence. Their labels differed in strictness and missed clear examples. As an exploratory check, 120 of those criteria failed, across 23 tasks. Counting failed criteria where at least three judge explanations contain runtime, execution, observation, measurement, log, trace, output, command or test terms gives 197 across 51 tasks. Both counts are descriptive. Neither estimates a corrected score. The 48.4% result uses a different task population and its execution permissions are unspecified.

Blind grading and the refusal check took about 1.44 h elapsed, with overlapping judge work (15 assignments of 0.35 agent h forecast and 0.05 h for refusal review). Invalid JSON, ordering or quote checks rejected unsaved ratings. Those were corrected within the retry budget. In addition to the a9f9 issue below, the fourth judge for case 52 (aa12) transposed two explanations and verdicts for the test output and bounce behavior. The other three existing votes already established both majorities. Neither reported ballot issue affects a task result. I left the original ratings intact. The criterion digests and all decisions are retained in the private score file.

Job 1797730016-3ec97591e2, 1.796 h supervised vs 0.9–1.9 h forecast. The server exited cleanly. The client returned 1 because the 3,600 s Vibe deadline on grafana/k6 task ending aa22 interrupted tool turn 151. Its log ends with “Stopped: deadline”. The stream chatcmpl-89b95c43874569f5 closed without a finish or usage event, and the relay logged a broken pipe after 30.91 s of that call. **The task counts as zero.** All other 69 produced final answers with unchanged tracked files. There were no preemptions.

The full capture check rejected the incomplete stream. Separate accounting reconciled all 4,018 request IDs, including the interrupted one. With the full 6,354.27 s wall denominator, the 4,017 complete replies supplied 2,369,648 tokens, 372.92 tokens/s total, 40.20 per user, 0.876 s mean TTFT. No output token estimate was added for the incomplete stream. Across the entire interval, 0/229,978 decode steps and 0/4,018 first tokens were sampled on the host. There were 182,332,558 prompt tokens on complete calls, 168,795,168 cached.

Of 8,458 logged calls to tools, two run_typescript argument objects failed JSON parsing. The unexpected double quote appears directly in the server SSE deltas after offset (aa05, turn 112) or limit (a9ee, turn 26). Both were automatic parallel tool requests without strict schemas. Vibe returned InvalidToolCall and continued to visible answers at turns 145 and 31. The bad arguments preceded relay assembly. No corrective edits were made to either call. Repetition flags were confined to reasoning, on turn 82/85 of a99d and 18/45 of aa2a. They resumed tool use and both submitted answers.

There were 38 client flags for potential retrieval. Containers had no external network. The original Vibe approval policy denied 1,193 calls (960 bash, 182 process starts, 40 reads, nine grep calls and two writes). These are events inside the evaluation. No policy change, elevated retry or intervention. All 70 remain in the denominator.

The third judge for case 38 (kitty, task ending a9f9) reported an ordering mistake after submission. The existing-file guard refused an attempted rewrite. I retained the original vote. A manual check found the last three explanations in order 7, 8, 6 against zero-based items 6, 7, 8. This affects two individual YES/NO labels. Separate items 2–4 already had three NO votes each and require YES. The ordering mistake cannot affect this attempt's task result. Subsequent judge assignments use explicit criterion identifiers to prevent positional transcription errors.

### Atlas attempt 2

**10/70, 14.29% (Wilson 95% interval 7.95%–24.34%)**, 34.11 points below the card. Architecture scored 3/26 (4.00%–28.98%), root-cause analysis 5/24 (9.24%–40.47%) and onboarding 2/20 (2.79%–30.10%). Of 685 criteria, 360 were met and 628 had unanimous decisions. Six of the 57 completed misses lacked only one required item. Fifty-two mentioned a denial, approval, restriction or permission. Independent refusal review found no safety refusals among the ten passes, which included aa23.

Blind grading overlapped inference from 09:00 to 10:54 UTC (1.90 h elapsed, 5.8 agent h forecast and 3.91 actual). After each answer I checked the response ID, visible text digest, task metadata and visible file, then staged the blinded criteria in completion order. At the end all 67 packets including criterion order matched a fresh export of the complete run. I validated all 3,425 votes and copied them verbatim by task and criterion ID for scoring. All refusal reviews used the final export.

Job 1797755871-3ec97591e2 took 2.182 h supervised versus a forecast of 1.80 h from the first run. All 70 questions ran. The server exited 0. The client exited 1 after three one-hour Vibe deadlines interrupted streams on a9e5 turn 22, a998 turn 156 and aa22 turn 115. Each agent log ends with a deadline and each relay recorded a broken pipe. The three attempts count as zero. No tracked changes or preemptions.

The original capture check again rejected the incomplete streams. Independent reconciliation matched all 4,163 IDs. The 4,160 complete replies had 195,866,502 prompt tokens, 179,427,200 cached, and 2,798,787 output tokens. Over the full 7,759.38 s interval they supplied 360.70 tokens/s total, averaging 41.91 per user after the first token and 0.929 s TTFT. Across **all** calls 0/304,558 decode steps and 0/4,163 first tokens used host sampling.

Of 9,472 tool calls, two had malformed JSON arguments in the server stream. Task aa07 turn 24 had an invalid control character at offset 3,291 in unified_harness_scratchpad. Task a9e3 turn 34 was missing a colon at offset 9 in run_typescript. Both received InvalidToolCall and continued to visible answers at turns 26 and 173. There were 43 possible retrieval flags. All tasks ran without external networking and logged at least one denial. Vibe denied 1,235 calls (1,031 shell, 151 process starts, 36 file reads, 15 grep and two writes). No approvals were granted.

Three responses repeated passages in reasoning. Task aa2a continued with tools after turn 85 and answered at turn 89. On aa23 the server logged a context cap on turn 21 with 14,019 input tokens and 117,053 output including 117,052 reasoning tokens. A single word repeated 116,215 times. Vibe continued with turn 22, which also triggered the passage detector but produced a 3,343-character visible answer and stopped. This stress case occurred with explicit Max reasoning. The pinned suite did not exercise this path.

### Atlas attempt 3

**7/70, 10.00% (Wilson 95% interval 4.93%–19.23%)**, 38.40 points below the card. Architecture scored 2/26 (2.14%–24.14%), root-cause analysis 3/24 (4.34%–31.00%) and onboarding 2/20 (2.79%–30.10%). The 68 exported packets matched the blinded inputs. The judges submitted 3,465 ratings for 693 criteria, of which 368 were met and 642 unanimous. All quotes passed the additional single-line and count checks. Fifty-seven of 61 completed misses mentioned a denial, approval, restriction or permission. Eight missed exactly one criterion. Independent review cleared all seven potential passes of safety refusals. Blind grading and review overlapped inference from 11:03 to 13:02 UTC, 1.98 h elapsed (5.9 agent h forecast and 4.39 actual).

Job 1797763734-3ec97591e2 took 2.072 supervised h versus 1.80–2.18 h estimated. The server exited 0. The client exited 1 because requests on a998 turn 218 and aa22 turn 151 encountered broken pipes as the agent reached its deadline. Both count as zero. No preemptions or tracked changes. The original completeness check rejected the two missing terminal events. Independent accounting matched 4,306 IDs. The 4,304 complete calls reported 206,317,185 prompt tokens, 190,236,576 cached, and 2,641,160 output. Over 7,366.03 s that gave 358.56 output tokens/s total. Complete calls averaged 41.73 tokens/s/user and 0.921 s TTFT. Across all calls 0/279,998 decode steps and 0/4,306 first tokens used the host sampler.

Vibe logged 9,842 tool calls, 42 retrieval flags and 1,267 denials on 70 tasks (1,071 shell, 123 process starts, 47 reads, 22 grep, four writes). Network isolation was unchanged. Task a9e5 repeated a passage in reasoning on turn 13, resumed tool use and answered on turn 58. The visible repetitions on a9f5 were the same approval failure quoted for three distinct commands in separate code blocks.

Six malformed JSON argument strings were already present in the reply streams. On a9e7 turn 3 a read_file property lacked its opening quote at offset 26. Task a9a7 had five run_typescript calls with missing delimiters on turns 89, 96, 97, 98 and 100. Each was followed by InvalidToolCall in the history. The two tasks ended with answers on turns 24 and 106.

### Atlas repetition at Max

I reconstructed response chatcmpl-a93c5abaff5549e6 from the recorded request and server stream. The pinned tokenizer with the installed tool-ID handling produced 14,019 prompt tokens. Re-encoding the captured reasoning gave 117,052 tokens with exact text round-trip, matching server usage. The longest identical run was 116,214 copies of token 3068 after 837 ordinary reasoning tokens, followed by one final token. The re-encoded sequence is a numerical test. Text and counts alone do not prove the original IDs.

The FP32 checkpoint ran on 15,240 tokens with four CPU threads, taking 708.24 s and 5.73 GiB peak RSS (0.197 h measured, 0.20–0.35 h estimate based on prior replays). I scored only model-written positions 14,728–15,239. They cover 128 predictions before the run and its first 384. **FP32 ranked the repeated token first on all 384.** Under temperature 1, top-p 1 and min-p 0.005 the first copy was the sole eligible token. The probabilities for the next seven were 0.34267, 0.54040, 0.77714, 0.97295, 0.98336, 0.97892 and 0.99238. Together this gives a 13.38% conditional probability of entering this eight-token run on the reconstructed prefix. At all 376 remaining positions, min-p left only that token. Even before filtering its probability exceeded 99.71% throughout the final 256 positions. This explains how the loop can arise on FP32. The 512-position check does not cover the entire capped response.

Job 1797771206-3ec97591e2 used the conversation profile, 0.025 h versus about 0.03 h estimated. It restored 14,720 prefix tokens and reproduced cold logits bit for bit across all 512 rows. Mean KL against FP32 was 0.001875, p95 0.004881, top-1 508/512 (99.22%). The 128 predictions before the repeated segment show larger errors (0.004707 mean, 0.022043 p95, 125/128). For the subsequent 384 they were 0.000931, 0.001765 and 383/384. All 384 repeated tokens survived min-p. QB2 placed the second copy at rank two, with probability 0.2080 after filtering. The conditional probability of the first eight identical tokens was 5.68%, below FP32’s 13.38%. From the ninth onward both paths gave the same sole eligible token in this test. This supports a repetition failure at the requested sampling settings. I retained the documented Max settings and reported the failure.

### Atlas tool argument at Max

I examined the first malformed call in attempt 3, chatcmpl-8316d0562bcee6d0. The third read_file argument object lacks an opening quote before a property. The vLLM server’s streaming log itself contains the offending string. These requests use automatic parallel tools without a strict schema. The [model bridge](serving/chat.py) keeps Mistral extraction and skips constrained sampling for that combination. Forcing schema-constrained sampling here would also change the evaluation setup.

The reconstructed prompt (9,574 tokens) and output (137 tokens including 79 reasoning tokens and three calls) match the server’s counts. The 9,710 input positions gave 137 scored predictions from 9,573 to 9,709. The eight-thread CPU run took 236.82 s (0.066 h vs 0.1–0.17 h estimated). The conversation-profile job 1797771625-3ec97591e2 took 0.018 h against 0.025 h estimated. It restored 9,568 tokens and matched the cold logits bit for bit. **The separate FP32 check failed** at mean KL 0.003407, p95 0.020742, top-1 133/137 (97.08%). The first 27 predictions gave 0.006963, 0.037011 and 25/27. The last 110 gave 0.002534, 0.017435 and 108/110.

At output offset 131 both paths ranked the correctly quoted continuation first and token 5884 (a space followed by limit) second. The sampled token’s probability after min-p was 34.10% on FP32 and 32.38% on QB2. All 137 recorded choices remained eligible on both. Thus this particular syntax error can arise with the reference distribution even though the full response fails the numerical gate. This check covers one reconstructed call. It cannot establish the cause of all malformed calls.

### Precision probes on the two Atlas cases and six original teachers

I repeated the earlier conversation diagnostic with full GDP weight protection, both wide gates and binary16 GDP TP. The second probe also stored prefill residuals in FP32 and retained sums directly during the update. The three 4,096-row buffers add 226,492,416 bytes per chip. B1 trace capture left 535,844,864 bytes free in the first job and 309,286,912 in the second, matching that change plus 65,536 bytes of trace. Both probes used the earlier prefix32, full64_late2, wave64, row12 schedule on the frozen executable. Only the second column changes the prompt update relative to the first. Both use the identical paired teacher set. These are accuracy diagnostics, excluded from the release measurements.

The entries give mean KL / p95 KL / top-1 / full-window verdict. Both jobs matched their own cold execution on all 3,419 rows. The strict comparison returned 1 in both cases.

| Teacher | 1797771745-3ec97591e2 | 1797771918-3ec97591e2 |
|---|---|---|
| atlastool | 0.003292 / 0.023620 / 97.81% / FAIL | 0.002355 / 0.014080 / 98.54% / FAIL |
| atlasloop | 0.001615 / 0.005914 / 98.83% / pass | 0.001422 / 0.004651 / 99.80% / pass |
| short | 0.002178 / 0.004447 / 98.87% / pass | 0.000869 / 0.004001 / 98.87% / pass |
| long_32768 | 0.001761 / 0.004926 / 98.76% / pass | 0.001943 / 0.006193 / 98.34% / pass |
| agent_33811 | 0.002350 / 0.008482 / 98.83% / pass | 0.002147 / 0.008876 / 99.22% / pass |
| tool-control | 0.004463 / 0.018972 / 98.44% / FAIL | 0.004164 / 0.023115 / 96.09% / FAIL |
| tool-reply | 0.001943 / 0.009504 / 98.47% / pass | 0.001787 / 0.009312 / 98.47% / pass |
| stagger-0 | 0.186610 / 0.749493 / 90.47% / FAIL | 0.201434 / 0.840106 / 90.86% / FAIL |

The extra precision restored the 720-token reply to within limits. Both configurations still missed the control and malformed call. The second also dropped control top-1 to 96.09%. At the missing quote, both continued to prefer the correctly quoted continuation. They put 18.88% and 21.41% probability on the malformed choice, farther from FP32’s 34.10% than the default’s 32.38%. Neither configuration qualifies as a replacement. The launcher retains the tested defaults.

Based on previous controls I allowed 0.05–0.07 device h for each eight-case probe. The runs took 168.02 s (0.0467 h) and 193.03 s (0.0536 h). Checking each set of recorded logits took another 0.004–0.005 h on the CPU. They conclude the accuracy investigations. I kept the original tests, failed results and all masks.

### Atlas judge evidence audit

The public JSON schema allows a list of quotes. The instructions also request at most three quotes, each one sentence or one line. All saved quotes match their response or criterion literally. Before tightening the local *input* check, the first attempt had 13 ratings with over three quotes, and another 62 containing a newline. The second had seven and 20 respectively. A multiline expression can be one logical statement. I also flagged the fourth vote for a9b5 criterion e791e1 in the second attempt. The judge reported an unrelated evidence quote for its retry verdict. All five judges voted YES. No edited votes. New submissions from case index 49 of the second attempt onward enforce a maximum of three single-line quotes as well as the exact text and key checks.

I tested sensitivity by treating every rating with excess quotes or a newline as undecided. This removes the guaranteed criterion majority on 11 criteria in the first attempt and four in the second. All but one of those tasks still fail other criteria with guaranteed majorities. The only potentially affected task, a9bc in the first attempt, had five YES votes. Three quoted a single staleness equation split over two lines. Even treating that entire task as a miss would reduce attempt 1 to 7/70. The submitted score retains the public schema and tallies unchanged.

## AA-Omniscience v1.1

The [model card](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/734979ee6f2e51b194a223139ce58b00f7a6dde2/README.md) reports 19.7% accuracy and 82.4% non-hallucination at Max. The [public v1.1 release](https://huggingface.co/datasets/ArtificialAnalysis/AA-Omniscience-Public-v1.1/tree/1f9cbcec472000b28f9782205f1ef9498b45bd21) covers 300 of 3,000 questions in the same six domain proportions. Non-hallucination counts partial answers and abstentions among all answers that are not fully correct. Intervals use Wilson 95% for proportions and a 95% Hoeffding bound for the net index, (correct − incorrect) × 100 / 300. They omit judge and generation variation.

### Paper layout used for the comparison

**Job 1797736844-3ec97591e2 gave 23.00% accuracy and 84.42% non-hallucination.** Both [card](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/734979ee6f2e51b194a223139ce58b00f7a6dde2/README.md) point estimates fall within the corresponding local 95% intervals. The difference in sample and uncertainty preclude a claim of superiority.

| Metric | Local | 95% interval | Card | Difference |
|---|---:|---:|---:|---:|
| Correct | 69/300 (23.00%) | 18.60–28.09% | 19.7% | +3.30 pp |
| Non-hallucination | 195/231 (84.42%) | 79.18–88.53% | 82.4% | +2.02 pp |
| Net index | 11.00 | −4.68 to 26.68 | — | — |

There were 69 correct, 36 incorrect, four partial and 191 abstentions. On a paired comparison, 42 initial wrong answers and 12 initial correct answers became abstentions. The system role was chosen before the second run on the evidence below. This comparison uses independent draws at temperature 1. The effect of the role cannot be isolated completely from sampling and grading noise.

The client adapter in [CARD.md](eval/CARD.md) has SHA-256 75e180ebfb1eb41ea18c225ee84313e4c1658a62de9c67c2fda88ef8e73e39da. I verified every saved system message and question against the public template and dataset. Every prompt length matched the native Max tokenizer, from 96 to 278 tokens, exactly two more tokens per request than the initial layout. All 300 requests ended naturally, all with visible answers, no retries. Maximum 70,915 tokens out. Grade SHA-256 15178081b407979f419cd268f877b8150eab30433c137220b6f57648aaab1605. Each of ten fresh GPT-5.6 Luna medium contexts graded 30 cases as in the first run, with explicit item numbers in addition to the keys to catch missing or shifted grades. No rating was replaced.

There were 18 repeated-passage flags, all in reasoning. The last 128 reasoning words on each had at least 64 distinct words, and no visible answer repeated a passage or exhibited invalid characters. The highest repeated word share was 26.4% on question 87. Question 235 had the largest count and continued for 1,753 words after its last detected repetition. On 244 the repetition extended to the end of reasoning. The model then emitted 17 visible words and stopped. An independent review identified extended indecision ending in abstention on 293. The separate numerical checks below refer to the first run.

The 16 clients produced 895,740 output tokens in 1,289.09 s, or 694.86 tokens/s aggregate and 53.83 per user. Mean TTFT was 0.151 s, p95 0.311 s. The engine restored 96 of 38,761 prompt tokens. Host sampling was 0/81,656 decode steps and 0/300 first tokens. Job time 0.390 h, grading 0.051 h. The role change reduced total output by 30.1% and wall time by 20.0%.

### Initial user-message layout

**Job 1797728271-3ec97591e2 scored 76/300 or 25.33% accuracy (20.74%–30.55%), 145/224 or 64.73% non-hallucination (58.27%–70.69%)**. Differences from the full-set card are +5.63 and −17.67 percentage points. There were 79 wrong, two partial and 143 abstained. The net index was −1.0 (−16.68 to 14.68). I kept all grades including one clear judge error. Packet 5 item 24 marked a wrong numerical answer as an abstention. Changing just that grade would give 64.29% non-hallucination. This cannot account for the gap.

All 300 logged payloads matched the public template plus two newlines and the question as one user message. No tools, explicit Max, temperature 1, top-p 1 and min-p 0.005. Prompt lengths of 94–276 matched the native Max tokenizer. This avoids the direct-answer prefix used for plain chat. The extended profile allowed 245,248 output tokens, below the creator's 262,144. All 300 ended naturally and had visible answers. The maximum was 73,644 output tokens. No retries. The [published judge](https://huggingface.co/datasets/ArtificialAnalysis/AA-Omniscience-Public-v1.1/blob/1f9cbcec472000b28f9782205f1ef9498b45bd21/README.md) was GPT-5.6 Luna at medium effort. Ten independent judge contexts each received the common rubric once and 30 anonymized question, target and answer packets in SHA-256 order. Grades were saved directly by key. Grouping can introduce correlated judgments and transcription errors. No private reasoning, engine metrics or model identity went to the judges.

With 16 clients, 1,281,842 output tokens took 1,612.36 s including queueing, giving 795.01 tokens/s overall, 53.48 per user and 0.153 s mean TTFT. The server restored 256 of 38,161 prompt tokens. Host sampling was 0/90,673 decode steps and 0/300 first tokens. Total supervised job time was 0.483 h vs 0.45–1.81 h estimated. Blind grading and validation took about 0.034 h elapsed. The server scan found 26 repeated passages in reasoning, none in visible answers.

### Protocol investigation

I initially used a single message because the public dataset template gives the instruction text without its chat role. On investigating the non-hallucination gap, I found the matching instruction under the system role in [Appendix A.1 of the benchmark paper](https://arxiv.org/pdf/2511.13029#page=17). [Epoch's v1.1 review](https://epoch.ai/benchmarks/aa-omniscience/review) also refers to this system prompt. Use that role for the comparison with the card and keep the user-only run as a sensitivity check regardless of scores. The paper predates the public v1.1 set. The exact provider-side wrapper, sampling seeds and private questions remain unknown.

The paper-layout client passed 300 loopback request checks before generation. The only request difference is the system/user split. Expected prompt lengths are 96–278. Estimate 0.05 h preparation, 0.48 device h and 0.05 h grading. The frozen server, source questions, controls and scoring stay unchanged. See [reproduction](eval/CARD.md).

For a numerical diagnostic I selected the lower median output length separately for a wrong answer, a correct one and an abstention in each domain. This gives 18 histories selected before measuring FP32 deltas. Check the final 512 predictions including the complete visible answer. Re-encoded reasoning, prompt and total token counts match all 18 streams individually. Equal counts do not prove byte-for-byte sampled token ID equality. Estimate 0.08 h preparation, 0.55–0.9 h CPU and 0.09–0.15 h on device.

### Additional flagged histories

Three low-effort reviewers screened all 26 flagged responses (0.10 h per reviewer estimated, under 0.03 h elapsed overall). One flagged possible degeneration on question 201, a physiology question. Repeated groups of at least 24 words covered 192 of its 5,583 reasoning words. The final 324 words contained 135 distinct words and the visible response was a coherent abstention. This shows recurrent deliberation, without evidence of corrupted bytes or an endless loop. The other 25 reviews found ongoing deliberation or progress. For numerical checks I added 512-token windows around the first repeat detected on 201 and 233 and the last on 87, 65 and 282. These cover the reviewer flag, the largest count and the highest and second-highest repeated word shares, and an extended indecision case. Full reasoning token counts matched for all five. Estimate 0.36 h on CPU and 0.02 h added device time.

### Omniscience text replay 1797736510-3ec97591e2

| Case | Window starts at | Restored | Scored | Mean KL | p95 KL | Top 1 | Visible tokens | CPU NLL | TT NLL | Bound |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| om121 incorrect | 3387 | 3360 | 512 | 0.0008324 | 0.0038054 | 98.828% | 18 | 0.0010 | 0.0011 | pass |
| om127 correct | 382 | 352 | 512 | 0.0006601 | 0.0030889 | 99.805% | 26 | 0.0367 | 0.0395 | pass |
| om128 not attempted | 972 | 960 | 512 | 0.0005332 | 0.0022529 | 98.633% | 38 | 0.1277 | 0.1277 | pass |
| om203 incorrect | 3222 | 3200 | 512 | 0.0003045 | 0.0013436 | 99.023% | 12 | 0.0218 | 0.0238 | pass |
| om202 correct | 1337 | 1312 | 512 | 0.0006700 | 0.0032633 | 98.828% | 9 | 0.0003 | 0.0004 | pass |
| om185 not attempted | 350 | 320 | 512 | 0.0005245 | 0.0026032 | 98.438% | 89 | 0.4714 | 0.4652 | pass |
| om211 incorrect | 3220 | 3200 | 512 | 0.0004353 | 0.0015663 | 99.414% | 26 | 0.1716 | 0.1716 | pass |
| om249 correct | 793 | 768 | 512 | 0.0003990 | 0.0016316 | 99.609% | 8 | 0.0002 | 0.0002 | pass |
| om247 not attempted | 1061 | 1056 | 512 | 0.0003817 | 0.0018389 | 99.805% | 65 | 0.1139 | 0.1170 | pass |
| om280 incorrect | 2417 | 2400 | 512 | 0.0005164 | 0.0020622 | 99.805% | 2 | 0.0000 | 0.0000 | pass |
| om295 correct | 468 | 448 | 512 | 0.0007775 | 0.0031737 | 99.023% | 3 | 0.0000 | 0.0000 | pass |
| om291 not attempted | 525 | 512 | 512 | 0.0006146 | 0.0024289 | 99.219% | 113 | 0.1815 | 0.1852 | pass |
| om5 incorrect | 2486 | 2464 | 512 | 0.0006558 | 0.0027902 | 98.828% | 22 | 0.0926 | 0.0919 | pass |
| om27 correct | 1428 | 1408 | 512 | 0.0008428 | 0.0033211 | 99.219% | 25 | 0.0163 | 0.0162 | pass |
| om43 not attempted | 1054 | 1024 | 512 | 0.0005564 | 0.0016145 | 98.242% | 68 | 0.2316 | 0.2339 | pass |
| om81 incorrect | 2371 | 2368 | 512 | 0.0006279 | 0.0029562 | 98.633% | 14 | 0.0818 | 0.0724 | pass |
| om118 correct | 224 | 224 | 512 | 0.0011595 | 0.0045946 | 99.023% | 1 | 0.0000 | 0.0000 | pass |
| om114 not attempted | 2198 | 2176 | 512 | 0.0007325 | 0.0030520 | 98.633% | 36 | 0.1416 | 0.1401 | pass |
| rep201 repeat | 6418 | 6400 | 512 | 0.0003209 | 0.0015724 | 99.609% | 0 | — | — | pass |
| rep87 repeat | 2983 | 2976 | 512 | 0.0004866 | 0.0026151 | 99.805% | 0 | — | — | pass |
| rep65 repeat | 6919 | 6912 | 512 | 0.0003674 | 0.0020299 | 99.414% | 0 | — | — | pass |
| rep233 repeat | 3147 | 3136 | 512 | 0.0003648 | 0.0017567 | 99.609% | 0 | — | — | pass |
| rep282 repeat | 1767 | 1760 | 512 | 0.0003107 | 0.0015411 | 99.805% | 0 | — | — | pass |

The 23 windows all met the unchanged bounds. Restored and cold vocabulary outputs matched at 11,776 positions. Maximum mean KL 0.001160, maximum p95 KL 0.004595, minimum top-1 98.24%. On the 94 visible tokens of wrong answers, teacher-forced negative log likelihood per token was 0.0843 nats on CPU FP32 and 0.0830 on TT. For 72 correct-answer tokens it was 0.0190 and 0.0200, and for 409 abstention tokens 0.2337 and 0.2341. No large discrepancy appears in the sampled windows. The comparison holds reasoning fixed and cannot establish how often the model would abstain with independent FP32 generation.

The input and CPU logit manifest SHA-256 was 1b5152267bdb15542b033dbf13d67be124d85a42e53c971f944fba9560d32498. Four-thread generation took 2,025.26 s for the 18 answer windows and 1,178.05 s for the other five (0.563 h and 0.327 h). One combined supervised job took 327.04 s (0.091 h). Preparation of the recovered inputs and checks took about 0.07 h. The 300-request paper-layout client fixture took under one second, with 0.045 h preparation and source review.

## SWE-bench Verified

The [100 selected tasks](eval/tasks.json) ran on the extended profile with 13 workers. The pinned model card has no SWE-bench Verified result. The [setup notes](eval/notes.md) describe the search. SWE-bench 4.1.0 used the [r2 image inventory](eval/SWE100.md), with 78 stock images, 21 setup changes including dependency resolution and one explicit runtime version override. The setup controls and unresolved environment failures are documented there. The repository baselines, test patches and verifier were unchanged. The adjusted images limit comparability.

Mini-SWE-agent 2.4.6 used native bash, a bridge network, a 250-turn limit, at most two model attempts per call, 1,800 s request timeout and a 16,384-token cap per reply. All 2,185 requests used Max reasoning, temperature and top-p 1 and min-p 0.005. In chat history all 28,882 nonempty reasoning strings matched the originating calls by tool ID. The other 37 history entries had empty reasoning at the source. Longest prompt 199,332 tokens, longest reply 11,450. The engine restored 88,677,824 of 94,167,140 prompt tokens (94.17%). All first tokens and decode steps ran on device.

The server captured all 2,185 responses. All ended with tool calls and none reached the cap. Three replies repeated passages. On django-14034 the agent compared field behavior, history and documentation. On django-13821 it ran a SQLite check and verified the diff. On seaborn-3187 it checked a numerical regression and lint before saving its patch. Each went on to submit. I checked all three against the next tool results. There was no sustained loop or garbled response. Two independent low-effort reviewers also saw progress. A third reviewer lacked file access, so I completed that inspection directly.

The retrieval scan marked 62 commands in 52 replies across 13 tasks. The agent on sphinx-8638 cloned the issue's linked example project, built the example with the local Sphinx checkout on PYTHONPATH and changed PyTypedField in the checkout. This was a reproducer. The ten pip commands installed dependencies or test tools including NumPy, SciPy, pytest, mock, mysqlclient, roman and docutils. Other flags covered test URLs, documentation, local endpoints and XML namespaces.

I independently scanned 4,882 calls across all tasks, including 3,643 on solves. All 4,782 non-submission calls had tool results. The 100 final submission commands ended the trajectories. Every patch matched the corresponding prediction. There were no unmatched, discarded or capped replies. The broader scan also found that sympy-15976 consulted W3C MathML documents and DTDs, and pytest-5840 downloaded pathlib2 sources as a dependency. I inspected the retrieval candidates, matched commands to their results and recorded a per-solve verdict. **No solve used a fetched fix**. One reviewer cross-checked 30 solves. Two other reviewers did not complete their slices. The full audit above includes both slices. Verification took 0.2833 h against a 0.55 h estimate. Reviewer allocation was 0.15 h each. All three returned within 0.02 h of assignment. Additional primary audit and score assembly took about 0.04 h, overlapping the public evaluation.

**All 100 patches applied.** There were no verifier errors, empty submissions or timeouts. Stock-only performance was 59/78 (75.64%, 95% Wilson 65.06%–83.81%). The setup changes contributed 18/21 (85.71%, 65.36%–95.02%) and the explicit runtime override 0/1 (0%–79.35%). Counting only verified stock successes gives 59/100. The remaining 22 stock outcomes are unknown.

Twenty-one misses failed at least one target test, five of those also regressed existing tests. The two remaining misses passed all target tests. Requests-1921 passed 6/6 target tests and failed two certificate checks. Matplotlib-22871 passed its target and failed a Canada/Pacific timezone offset assertion (−07 versus −08). Django-10097 passed 431 target and 1,432 existing tests and missed seven target tests in the authentication template suite. The [clean controls](eval/SWE100.md) reproduced these environment failures. I left each as a failure. The adjusted compatibility result includes all 100 tasks.

| Run | Raw | Audited | 95% Wilson | Wall (s) | Verifier (s) | Output | TTFT (s) | Tokens/s/user | Total tokens/s | Host steps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| swe100 1797723071-3ec97591e2 | 77/100 | 77/100 | 67.85%–84.16% | 4805.08 | 1019.92 | 2129507 | 0.611 | 44.85 | 443.18 | 0/233029 (0.00%) |

Wall includes prompt processing and agent tool calls. SWE verification runs separately. Per-user decode rates exclude the first token. GPQA uses client stream timestamps and SWE uses server request timings.

| Run | Difficulty | Raw | Raw 95% Wilson | Audited | Audited 95% Wilson | Card |
|---|---|---:|---:|---:|---:|---:|
| swe100 1797723071-3ec97591e2 | <15 min fix | 32/39 | 67.33%–91.02% | 32/39 | 67.33%–91.02% | — |
| swe100 1797723071-3ec97591e2 | 15 min - 1 hour | 43/52 | 70.27%–90.62% | 43/52 | 70.27%–90.62% | — |
| swe100 1797723071-3ec97591e2 | 1-4 hours | 2/8 | 7.15%–59.07% | 2/8 | 7.15%–59.07% | — |
| swe100 1797723071-3ec97591e2 | >4 hours | 0/1 | 0.00%–79.35% | 0/1 | 0.00%–79.35% | — |

No matching card scores were found for these tasks. See [evaluation setup](eval/notes.md).

| Run | Workers | Prompt | Cached | Recomputed beyond misses | Preemptions | Outside HTTP (s) | Reply flags |
|---|---:|---:|---:|---:|---:|---:|---|
| swe100 1797723071-3ec97591e2 | 13 | 94167140 | 88677824 | 0 | 0 | 107.72 | possible_retrieval × 52, repeated_passage × 3 |

| Run | Calls | Cached tokens/call | Prefill calls (s) | Share of wall | Share of dispatch time | Steady steps matched | Served ms | Device ms | Est. gap ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| swe100 1797723071-3ec97591e2 | 2185 | 40584.8 | 892.13 | 18.57% | 19.99% | 221427/221427 | 15.5796 | 16.3509 | -0.7713 |

Prefill calls measure adapter wall time. Dispatch share estimates device occupancy from step starts, including any waits before the next dispatch. The estimated host gap subtracts the nearest measured seeded decode at the same physical batch and sampling path from steady server intervals. The signed difference includes context, routing, padding and overlap effects. Missing matches are excluded.

## GPQA Diamond

The 198-question Diamond run gave **91.92%**, with all 198 server replies accounted for. It used the conversation profile, 16 workers, one zero-shot request per question with fixed option shuffling, a strict final-letter parser, explicit Max reasoning, temperature and top-p 1, min-p 0.005 and a 122,880-token limit. Independent calls do not carry previous reasoning. There is no matching score or private protocol for this checkpoint on the [model card](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/734979ee6f2e51b194a223139ce58b00f7a6dde2/README.md). The public card comparisons are separate. This single trial's interval measures item sampling uncertainty.

All 15 uncapped misses produced a parsed wrong letter. One capped response, recuyeuT5rQ6qDt8F, used 122,878 reasoning tokens and gave no visible answer. Its final segments still varied. It counts as a miss. This is an explicit Max request, unlike the ordinary short chat defaults checked in the pinned API suite.

Seven responses repeated at least 24 consecutive words three times in a 512-word span. The repeats occurred in reasoning. All seven produced a visible final answer and ended normally. Four were correct. Independent reviews found repeated deliberation on recnTTKdBzfuoZ7w7 (incorrect, 80,721 tokens) and recqGD3fxPCI59vPQ (correct, 30,616 tokens). The remaining five showed progress despite repeating passages. No evidence of garbling or server failures. The eight reviews used local GPT-6 Luna at low effort.

I selected 512-position numerical checks around the first detected repetition for all seven, a window at generation offset 8192 for the capped case and three unflagged correct controls nearest 9,000 completion tokens within their respective domains. The HTTP stream has text and usage, with null token-ID fields. The replay re-encodes the original Max chat plus the native opening reasoning token and decoded text with the pinned tokenizer. These are reconstructed histories. For example the complete recnTTKdBzfuoZ7w7 re-encoding differs by five tokens in length. This diagnostic compares the TT and CPU distributions at the same recovered inputs. It cannot prove what the live sample would have been with the precise original tokenization. Estimate 0.12 h preparation, 0.9–1.6 CPU h on four threads and 0.08–0.14 device h.

| Run | Raw | Audited | 95% Wilson | Wall (s) | Verifier (s) | Output | TTFT (s) | Tokens/s/user | Total tokens/s | Host steps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| gpqa198 1797718656-3ec97591e2 | 182/198 | 182/198 | 87.28%–94.96% | 4312.62 | included | 3209557 | 0.242 | 53.83 | 744.22 | 0/260888 (0.00%) |

Wall includes prompt processing and agent tool calls. SWE verification runs separately. Per-user decode rates exclude the first token. GPQA uses client stream timestamps and SWE uses server request timings.

| Run | Difficulty | Raw | Raw 95% Wilson | Audited | Audited 95% Wilson | Card |
|---|---|---:|---:|---:|---:|---:|
| gpqa198 1797718656-3ec97591e2 | Easy undergraduate level | 50/52 | 87.02%–98.94% | 50/52 | 87.02%–98.94% | — |
| gpqa198 1797718656-3ec97591e2 | Hard undergraduate level | 59/62 | 86.71%–98.34% | 59/62 | 86.71%–98.34% | — |
| gpqa198 1797718656-3ec97591e2 | Hard graduate level | 71/82 | 77.55%–92.34% | 71/82 | 77.55%–92.34% | — |
| gpqa198 1797718656-3ec97591e2 | Unrated | 1/1 | 20.65%–100.00% | 1/1 | 20.65%–100.00% | — |
| gpqa198 1797718656-3ec97591e2 | Post-graduate level | 1/1 | 20.65%–100.00% | 1/1 | 20.65%–100.00% | — |

| GPQA run | Domain | Score | 95% Wilson | Cap | Hit cap | Output | At cap | Misses by cause |
|---|---|---:|---:|---:|---:|---:|---:|---|
| gpqa198 1797718656-3ec97591e2 | All | 182/198 | 87.28%–94.96% | 122880 | 1 | 3209557 | 122880 | 1 / 0 / 15 / 0 |
| gpqa198 1797718656-3ec97591e2 | Biology | 15/19 | 56.67%–91.49% | 122880 | 0 | 241890 | 0 | 0 / 0 / 4 / 0 |
| gpqa198 1797718656-3ec97591e2 | Chemistry | 83/93 | 81.33%–94.05% | 122880 | 1 | 2295342 | 122880 | 1 / 0 / 9 / 0 |
| gpqa198 1797718656-3ec97591e2 | Physics | 84/86 | 91.91%–99.36% | 122880 | 0 | 672325 | 0 | 0 / 0 / 2 / 0 |

At cap counts all tokens from length-limited responses. Misses list capped replies, other unparsed answers, wrong letters and request errors in that order. Request errors take precedence. All responses remain in the denominator.

No matching card scores were found for these tasks. See [evaluation setup](eval/notes.md).

| Run | Workers | Prompt | Cached | Recomputed beyond misses | Preemptions | Outside HTTP (s) | Reply flags |
|---|---:|---:|---:|---:|---:|---:|---|
| gpqa198 1797718656-3ec97591e2 | 16 | 47796 | 0 | 0 | 0 | 0.03 | output_cap × 1, repeated_passage × 7 |

| Run | Calls | Cached tokens/call | Prefill calls (s) | Share of wall | Share of dispatch time | Steady steps matched | Served ms | Device ms | Est. gap ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| gpqa198 1797718656-3ec97591e2 | 198 | 0.0 | 17.61 | 0.41% | 0.48% | 260082/260082 | 16.4397 | 17.0403 | -0.6006 |

Prefill calls measure adapter wall time. Dispatch share estimates device occupancy from step starts, including any waits before the next dispatch. The estimated host gap subtracts the nearest measured seeded decode at the same physical batch and sampling path from steady server intervals. The signed difference includes context, routing, padding and overlap effects. Missing matches are excluded.

### GPQA text replay 1797728018-3ec97591e2

| Case | Window starts at | Restored | Scored | Mean KL | p95 KL | Top 1 | Bound |
|---|---:|---:|---:|---:|---:|---:|---|
| recnTTKdBzfuoZ7w7 repeated | 12273 | 12256 | 512 | 0.0003959 | 0.0021542 | 99.805% | pass |
| recqGD3fxPCI59vPQ repeated | 3748 | 3744 | 512 | 0.0007546 | 0.0033606 | 99.805% | pass |
| rec47oNPXudlTIk4y repeated | 5287 | 5280 | 512 | 0.0008532 | 0.0043210 | 99.414% | pass |
| recDDxpS9s8cwkqfq repeated | 9940 | 9920 | 512 | 0.0008117 | 0.0033938 | 99.609% | pass |
| recuyeuT5rQ6qDt8F cap | 8132 | 8128 | 512 | 0.0006924 | 0.0031953 | 99.414% | pass |
| reccVFW11Elovnf8T control | 3931 | 3904 | 512 | 0.0012208 | 0.0052871 | 98.828% | pass |
| recXvQ6gWAmyakrpD control | 4460 | 4448 | 512 | 0.0005115 | 0.0018848 | 99.414% | pass |
| recxTy0x7M6T9ikc0 control | 4577 | 4576 | 512 | 0.0003649 | 0.0016784 | 99.023% | pass |
| recTs7qzfJs6kfLUK repeated | 1188 | 1184 | 512 | 0.0010219 | 0.0048746 | 99.023% | pass |
| recMicVBcqy1xM1jq repeated | 841 | 832 | 512 | 0.0004552 | 0.0021311 | 99.609% | pass |
| recRhwQwHijW0gCLo repeated | 2723 | 2720 | 512 | 0.0013450 | 0.0036643 | 99.023% | pass |

All 11 recovered histories met the short-position bounds. Cold and restored vocabulary outputs agreed exactly at all 5,632 scored positions. The lowest top-1 agreement was 98.83% and the highest p95 KL was 0.00529, both on a control. This rules out a large numerical discrepancy in these windows. It does not identify the cause of the lengthy deliberation. Six full response lengths differed on re-encoding, by 2–58 tokens in magnitude. Frozen inputs and logits manifest SHA-256 2e58ea668281e26c088fa6accc2cb2152a377e9ecafddcefe214b2069395a8ac. The 11 FP32 generations took 3,122.45 s on four threads (0.8673 h excluding startup). Device replay took 244.07 s (0.0678 h).

## Short evaluations

These use the same generation profiles as the long evaluations. Neither has a matching score on the [pinned model card](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/734979ee6f2e51b194a223139ce58b00f7a6dde2/README.md). See [evaluation notes](eval/notes.md) for the source search and local protocol. The 16 workers in these tables describe the server's available slots. The task lists limit the short runs to 10 and 2 requests at once.

All ten GPQA replies were captured. No output caps or scan flags. SWE captured all 45 replies and 107 tool calls. Both tasks passed verification. The retrieval scan flagged 21 commands across 15 replies on psf__requests-1142. These prepared URLs using example.com or exercised the local HTTP test server. The patch affected requests/models.py. The pydata__xarray-3993 commands inspected local history including 49230392 and modified xarray/core/dataarray.py. A GitHub PR URL in its output was an existing type comment. Neither solution used a fetched fix. CPU verification took 0.0323 h vs 0.033 estimated, review 0.014 h vs 0.04 estimated.

| Run | Raw | Audited | 95% Wilson | Wall (s) | Verifier (s) | Output | TTFT (s) | Tokens/s/user | Total tokens/s | Host steps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| gpqa10 1797717633-3ec97591e2 | 10/10 | 10/10 | 72.25%–100.00% | 473.96 | included | 129695 | 0.722 | 76.17 | 273.64 | 0/50331 (0.00%) |
| swe-short 1797718203-3ec97591e2 | 2/2 | 2/2 | 34.24%–100.00% | 369.39 | 116.38 | 58941 | 0.503 | 112.59 | 159.56 | 0/42353 (0.00%) |

Wall includes prompt processing and agent tool calls. SWE verification runs separately. Per-user decode rates exclude the first token. GPQA uses client stream timestamps and SWE uses server request timings.

| Run | Difficulty | Raw | Raw 95% Wilson | Audited | Audited 95% Wilson | Card |
|---|---|---:|---:|---:|---:|---:|
| gpqa10 1797717633-3ec97591e2 | Easy undergraduate level | 3/3 | 43.85%–100.00% | 3/3 | 43.85%–100.00% | — |
| gpqa10 1797717633-3ec97591e2 | Hard graduate level | 4/4 | 51.01%–100.00% | 4/4 | 51.01%–100.00% | — |
| gpqa10 1797717633-3ec97591e2 | Hard undergraduate level | 3/3 | 43.85%–100.00% | 3/3 | 43.85%–100.00% | — |
| swe-short 1797718203-3ec97591e2 | <15 min fix | 1/1 | 20.65%–100.00% | 1/1 | 20.65%–100.00% | — |
| swe-short 1797718203-3ec97591e2 | 1-4 hours | 1/1 | 20.65%–100.00% | 1/1 | 20.65%–100.00% | — |

| GPQA run | Domain | Score | 95% Wilson | Cap | Hit cap | Output | At cap | Misses by cause |
|---|---|---:|---:|---:|---:|---:|---:|---|
| gpqa10 1797717633-3ec97591e2 | All | 10/10 | 72.25%–100.00% | 122880 | 0 | 129695 | 0 | 0 / 0 / 0 / 0 |
| gpqa10 1797717633-3ec97591e2 | Biology | 1/1 | 20.65%–100.00% | 122880 | 0 | 1889 | 0 | 0 / 0 / 0 / 0 |
| gpqa10 1797717633-3ec97591e2 | Chemistry | 5/5 | 56.55%–100.00% | 122880 | 0 | 102187 | 0 | 0 / 0 / 0 / 0 |
| gpqa10 1797717633-3ec97591e2 | Physics | 4/4 | 51.01%–100.00% | 122880 | 0 | 25619 | 0 | 0 / 0 / 0 / 0 |

At cap counts all tokens from length-limited responses. Misses list capped replies, other unparsed answers, wrong letters and request errors in that order. Request errors take precedence. All responses remain in the denominator.

No matching card scores were found for these tasks. See [evaluation setup](eval/notes.md).

| Run | Workers | Prompt | Cached | Recomputed beyond misses | Preemptions | Outside HTTP (s) | Reply flags |
|---|---:|---:|---:|---:|---:|---:|---|
| gpqa10 1797717633-3ec97591e2 | 16 | 1916 | 0 | 0 | 0 | 0.01 | None |
| swe-short 1797718203-3ec97591e2 | 16 | 1660860 | 1535200 | 0 | 0 | 8.00 | possible_retrieval × 15 |

| Run | Calls | Cached tokens/call | Prefill calls (s) | Share of wall | Share of dispatch time | Steady steps matched | Served ms | Device ms | Est. gap ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| gpqa10 1797717633-3ec97591e2 | 10 | 0.0 | 0.89 | 0.19% | 0.19% | 50300/50300 | 9.3961 | 9.8102 | -0.4141 |
| swe-short 1797718203-3ec97591e2 | 45 | 34115.6 | 20.11 | 5.44% | 5.54% | 42131/42131 | 8.0246 | 7.7968 | 0.2278 |

Prefill calls measure adapter wall time. Dispatch share estimates device occupancy from step starts, including any waits before the next dispatch. The estimated host gap subtracts the nearest measured seeded decode at the same physical batch and sampling path from steady server intervals. The signed difference includes context, routing, padding and overlap effects. Missing matches are excluded.

## Hardware measurements

These runs include the decoder, output head, sampling and token feedback in the deployed worker pool. Each decode timing is the median of seven 16-step trials without stage markers. A seeded cache measures step cost at the specified context. Accuracy uses full-history prefill. The DRAM floor is the useful bytes read on a chip divided by 512 GB/s. Actual routed expert unions matter because different tokens share experts. The stage measurements include a separate forward-only run that exercises fewer experts at B16. The prompt FPU floor counts useful prompt matmul work at peak.

| Users | Cached tokens | DRAM floor ms | Step ms | DRAM utilization | Tokens/s/user |
|---:|---:|---:|---:|---:|---:|
| 1 | 4096 | 4.5555 | 5.8972 | 77.25% | 169.57 |
| 1 | 32768 | 4.6702 | 6.0827 | 76.78% | 164.40 |
| 1 | 1048576 | 5.6823 | 7.9485 | 71.49% | 125.81 |
| 16 | 4096 | 13.4544 | 18.6097 | 72.30% | 53.74 |
| 16 | 32768 | 14.1114 | 19.4663 | 72.49% | 51.37 |

| Cold prompt | FPU floor s | Measured s | FPU utilization |
|---:|---:|---:|---:|
| 128 | 0.002447 | 0.038308 | 6.39% |
| 4096 | 0.079615 | 0.386516 | 20.60% |
| 32768 | 0.646590 | 3.419384 | 18.91% |
| 1048576 | 27.878405 | 183.168372 | 15.22% |

At B1 and 32,768 cached tokens the 1.412 ms gap includes 0.461 ms in GDP, 0.444 in sparse attention and 0.351 in experts. At the same prompt length, experts accounted for 1.206 s of the prefill gap, sparse attention 0.791 s and GDP 0.723 s. The signed unassigned differences in [stage measurements](#stage-measurements) include overhead from separate synchronization.

## Served performance

The single-user 128, 4096 and 32768 prompt lengths met their 170, 600 and 4600 ms TTFT targets. All 4,346 decode steps and 93 first tokens used device sampling. The repeat 1797713920 with token IDs matched all 93 texts, usage records and seeds. All 11,904 generated IDs matched the earlier run 1797706891.

Per-user speed is the inverse of mean time between tokens after the first. Aggregate decode includes gaps between concurrent requests. The last throughput column includes TTFT. In the 16-client 32768-token run all 2,032 decode steps had only one active request. The 164.16 tokens/s while generating coincided with 34.88 s mean TTFT and only 30.54 tokens/s end to end. This queueing matters for simultaneous long prompts.

### HTTP job 1797713726-3ec97591e2

| Users | Input | Output | Runs | TTFT ms | Floor ms | Share | Step ms | DRAM ms | Share | Tokens/s/user | Total decode/s | Output/s incl. TTFT | Host steps | Host first tokens |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 128 | 3 | 41.778 | 25.990 | 62.21% | 5.7650 | 4.5084 | 78.20% | 173.460 | 173.460 | 165.373 | 0/381 | 0/3 |
| 1 | 2048 | 128 | 3 | 224.264 | 44.088 | 19.66% | 5.8935 | 4.5473 | 77.16% | 169.678 | 169.678 | 131.575 | 0/381 | 0/3 |
| 1 | 4096 | 128 | 3 | 390.465 | 84.171 | 21.56% | 5.8971 | 4.5555 | 77.25% | 169.574 | 169.574 | 112.332 | 0/381 | 0/3 |
| 1 | 8192 | 128 | 3 | 794.409 | 164.506 | 20.71% | 5.9268 | 4.5719 | 77.14% | 168.726 | 168.726 | 82.731 | 0/381 | 0/3 |
| 1 | 32768 | 128 | 1 | 3409.275 | 651.260 | 19.10% | 6.0382 | 4.6702 | 77.34% | 165.613 | 165.613 | 30.650 | 0/127 | 0/1 |
| 16 | 128 | 128 | 3 | 231.758 | 19.910 | 8.59% | 17.5611 | 12.3560 | 70.36% | 56.944 | 910.786 | 831.347 | 0/381 | 0/48 |
| 16 | 4096 | 128 | 1 | 4513.789 | 675.944 | 14.98% | 26.7786 | 8.4804 | 31.67% | 37.343 | 198.633 | 192.410 | 0/282 | 0/16 |
| 16 | 32768 | 128 | 1 | 34880.874 | 5494.588 | 15.75% | 6.0918 | 4.6705 | 76.67% | 164.156 | 31.997 | 30.544 | 0/2032 | 0/16 |

T128 expert unions across layers were 6689, 6475, 6496.
The 128/128 point meets **COMPLETE**, with 92.22% of the BF16 decode ceiling (188.095 tokens/s) and 0.492× its TTFT ceiling (84.993 ms).
T2048 expert unions across layers were 11469, 11479, 11558.
Batched TTFT uses a relaxed FPU bound for mean completion, single-prompt work times (users + 1)/2 less mean arrival skew, with a minimum of one prompt.
Batched DRAM time weights measured step floors by active users in 1797713726-3ec97591e2.
Preemptions 0, recomputed prompt tokens 0.

## Standard profile against FP32

All 504 layer comparisons passed across five decode batch sizes and two prompt lengths. The adapter ran four histories alone, then together with 12 other requests. All 1,920 position indices and vectors of 262,144 logits matched byte for byte. The offline teacher files store positions and logits. Their inputs come from the same saved reference histories. Recomputed metrics match the logs to absolute tolerance 1e−11.

The explicit Max streaming probe 1797713573 returned the correct product 851 with 209 reasoning tokens in 248 completion tokens. All 248 decode steps used the device sampler. Plain text returned the requested word, automatic mode returned a tool call and schema-constrained JSON decoded to the requested field. Across the four probes, host sampling covered 115/411 decode steps and 1/4 first tokens.

### Layer residuals at 1797713285-3ec97591e2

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

### 1797713410-3ec97591e2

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

### 1797713491-3ec97591e2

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

### Standard server versus adapter

### HTTP sampler inputs, standard, 1797714103-3ec97591e2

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

## Conversation profile against FP32

On conversation (GPQA), the served short, long and agent teachers reproduced all 1,408 comparable adapter rows exactly. The six-session test 1797716520 had the same three passes and the same three supplemental FP32 failures as the extended profile (SWE). I compared the saved input IDs, positions and 2,770 entire vocabulary vectors across profiles byte for byte. All matched, including both tool responses and the clipped continuation. Their full position tables appear once [under extended](#extended-profile-against-fp32). The independent scorer exited 1 for each profile.

### 1797716267-3ec97591e2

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

### HTTP sampler inputs, conversation, 1797716416-3ec97591e2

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

## Extended profile against FP32

Positions are zero-based. The CPU reference evaluates checkpoint equations with weights upcast to FP32. See [reference procedure](reference/notes.md) for the implementation, tensor provenance, layer files, recurrent carry and sparse key history. The full-window limits are mean KL ≤ 0.003, p95 KL ≤ 0.010 and top-1 agreement ≥ 97% short or ≥ 96% long. KL uses natural logarithms with the reference distribution first. Tool outputs are masked. The additional 128-position rows show variation within each window.

Three primary windows pass. The six-session comparison in 1797711652 found no difference between restored and cold execution across 2,770 vectors. The independent FP32 check still exited 1 with **three supplemental failures**. The 128-position tool control exceeded both KL limits. The 720-position tool reply exceeded p95 by 0.0001379. These two responses share the same first 63 decisions with identical TT distributions on that span. The subsequent 657 decisions of the long answer pass by themselves. Both original answers stay in the scored table.

The stagger-0 prompt stops partway through a tool header and forces continuation past EOS. Top-1 was 89.30% and p95 KL was 1.48389. [Free greedy CPU generation](EXPERIMENTS_04.md) repeated text on the same clipped prompt. A single BF16 cast after the first mixer and dense pair with all remaining work in FP32 gave mean KL 0.077671 and 93.39% top-1 on this trajectory. A full CPU replay without the cast gave zero KL. This explains the sensitivity without excusing the TT deviation.

[Precision trials](EXPERIMENTS_06.md) found 403 continuation route changes even in a CPU simulation with 15 fraction bits on non-router projections. With 18 bits all routes matched. Wider GDP transfers in the four-rank CPU surrogate brought both tool histories inside the bounds. The [board experiments](EXPERIMENTS_07.md) did not reproduce that result across all histories. In 1797702066 wider GDP, wide gates and binary16 decode TP still gave tool control p95 0.018972 despite reducing the long reply p95 to 0.009504. No experimental precision setting replaces the frozen defaults. The checks retain all positions and thresholds.

### 1797711506-3ec97591e2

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

### Fixed sessions 1797711652-3ec97591e2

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

### Extended context limit and HTTP replay

Two teacher runs use the same text and masks up to 245,760, once starting decode at position 245,248 and once at 245,630. Moving this boundary changes which tokens the fused prompt and decode programs process. Six of the final 130 top choices changed. Both full windows passed against FP32. Within each split, cold and restored logits were identical and remapping across 2, 4, 8, 9 or 16 active users preserved all 3,210 checked rows. The HTTP sampler reproduced all 1,919 adapter rows that fit within the context limit. The diagnostic forced all 1,915 decode steps and four first tokens on the host.

### 1797712730-3ec97591e2 • long_245248 • restored 245248 • 2560 exact remapped rows

| Positions | Scored | Mean KL | p95 KL | Top 1 | Aggregate |
|---|---:|---:|---:|---:|---|
| 245248–245759 | 482 | 0.0026148 | 0.0084664 | 97.303% | pass |
| 245248–245375 | 128 | 0.0047776 | 0.0206887 | 97.656% |  |
| 245376–245503 | 98 | 0.0038733 | 0.0121683 | 98.980% |  |
| 245504–245631 | 128 | 0.0006992 | 0.0026822 | 96.875% |  |
| 245632–245759 | 128 | 0.0014042 | 0.0079655 | 96.094% |  |

245630–245759 vs fp32, 0 exact, mean KL 0.0013826, p95 0.0078603, top 1 96.154%, first top-1 change 245634.

### 1797712953-3ec97591e2 • capacity_245630 • restored 245600 • 650 exact remapped rows

| Positions | Scored | Mean KL | p95 KL | Top 1 | Aggregate |
|---|---:|---:|---:|---:|---|
| 245630–245759 | 130 | 0.0006964 | 0.0029939 | 96.154% | pass |
| 245630–245631 | 2 | 0.0000002 | 0.0000003 | 100.000% |  |
| 245632–245759 | 128 | 0.0007073 | 0.0030234 | 96.094% |  |

245630–245759 vs fp32, 0 exact, mean KL 0.0006964, p95 0.0029939, top 1 96.154%, first top-1 change 245680.

245630–245759 vs 1797712730-3ec97591e2, 0 exact, mean KL 0.0009894, p95 0.0058322, top 1 95.385%, first top-1 change 245634.

### HTTP sampler inputs, extended, 1797713128-3ec97591e2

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
| long_245248 | 245248–245758 | 481 | 0.0026202 | 0.0084698 | 97.297% | 511/511 | pass |
| long_245248 | 245248–245375 | 128 | 0.0047776 | 0.0206887 | 97.656% |  |  |
| long_245248 | 245376–245503 | 98 | 0.0038733 | 0.0121683 | 98.980% |  |  |
| long_245248 | 245504–245631 | 128 | 0.0006992 | 0.0026822 | 96.875% |  |  |
| long_245248 | 245632–245758 | 127 | 0.0014151 | 0.0080182 | 96.063% |  |  |

## Restored sessions and concurrency

Turnover compares all generated IDs across five waves of 16 concurrent requests with cold sequential calls. Staggered compares 16 staggered arrivals (including two generations over 10,000 tokens) with solo, then an extension and five recorded request prefixes with their cold repeats. The additional prime request explains the odd first-token count. Both profiles had zero differences and used all five decode widths.

The teacher replay uses the first five recorded assistant messages on each of psf__requests-1142 and pydata__xarray-3993, up to 512 tokens per message. Every vocabulary vector matched between HTTP and adapter, between warm and cold ingress, and across the two HTTP profiles. This covers 2,001 and 2,017 distributions, respectively. The ten teacher requests force known tokens through host sampling by design. These comparisons measure consistency, independently of the FP32 tests.

| Profile | Test | Job | Pairs | Matched positions | Prompt tokens restored | Host decode | Host first tokens |
|---|---|---|---:|---:|---:|---:|---:|
| Conversation | Turnover | 1797716664-3ec97591e2 | 80 | 3,240 | 369,152 | 0/3425 | 0/160 |
| Conversation | Teacher | 1797717043-3ec97591e2 | 10 | 4,018 | 47,168 | 4008/4008 | 10/10 |
| Conversation | Staggered | 1797717157-3ec97591e2 | 22 | 38,037 | 53,792 | 0/49144 | 0/45 |
| Extended | Turnover | 1797711780-3ec97591e2 | 80 | 3,240 | 369,152 | 0/3425 | 0/160 |
| Extended | Teacher | 1797712156-3ec97591e2 | 10 | 4,018 | 47,168 | 4008/4008 | 10/10 |
| Extended | Staggered | 1797712272-3ec97591e2 | 22 | 38,037 | 53,792 | 0/49144 | 0/45 |

## Million-token profile

One sequence at 1,048,576 positions consumes 10 GiB per chip before guard pages. Each of eight attention layers stores 1,024 bytes of K/V plus 256 bytes of index keys per position. Even the compact single pool in 1797600720 left only 343,058,432 bytes. B1 is also the maximum batch. The sparse attention stages account for 1.039 ms of the 2.266 ms decode gap and 92.517 s of 155.290 s above the FPU floor on cold prefill. See the [million-token stage measurements](#million-token-stage-measurements).

The server limits the sum of input and generated tokens to 1,048,576. For a 128-token reply, the HTTP test uses 1,048,448 prompt tokens. It repeats shifted short input IDs. The generator's full-length prefill and FP32 comparison use the long reference input. Computation routes depend on the text.

### Layer residuals at 1797714765-3ec97591e2

Each program receives its FP32 reference input rounded to the device format. Decode uses position zero on independent pages. Prefill uses contiguous rows. All four chips agreed exactly on every output. Layer indices start at zero.

| Path | Passed | Min PCC | Max relative L2 | Layer at max L2 | Max absolute gain error |
|---|---:|---:|---:|---|---:|
| B1 | 72 | 0.9999634 | 0.85653% | DSA 30 | 0.06840% |
| T128 | 72 | 0.9999035 | 1.41345% | MoE 67 | 0.13703% |
| T4096 | 72 | 0.9998723 | 1.26275% | MoE 67 | 0.13525% |

### Maximum context and FP32 evidence

### HTTP job 1797715481-3ec97591e2

| Users | Input | Output | Runs | TTFT ms | Floor ms | Share | Step ms | DRAM ms | Share | Tokens/s/user | Total decode/s | Output/s incl. TTFT | Host steps | Host first tokens |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1048448 | 128 | 1 | 171173.378 | 27879.780 | 16.29% | 8.3969 | 5.6822 | 67.67% | 119.091 | 119.091 | 0.743 | 0/127 | 0/1 |

Preemptions 0, recomputed prompt tokens 0.

Across the standard and maximum-context speed sweeps, host sampling accounted for 0/4,473 decode steps and 0/94 first tokens. The HTTP teacher diagnostic deliberately used the host for 2,430 decode steps and five first tokens. It matched the adapter exactly on all 2,431 comparable vocabulary vectors. The last position, 1,048,575, cannot predict another token within the server's context limit. The standalone adapter checks that final vector too.

At 1,048,064–1,048,575, 482 positions contributed after masking tool outputs. Whole-window p95 KL was 0.00839. The highest bucket p95 was 0.02346 at 1,048,192–1,048,319. Both final buckets were below 0.0032. Layer 23 GDP state error was 1.68% at the final position compared with 1.85% at 524,288.

### 1797714882-3ec97591e2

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

### 1797715733-3ec97591e2

| Corpus | Position bucket | Scored | KL mean | KL p95 | Top 1 | Gate |
|---|---|---:|---:|---:|---:|---|
| long_1048064 | all from 1048064 | 482 | 0.0025428 | 0.0083926 | 99.17% | pass |
| long_1048064 | 1048064–1048191 | 128 | 0.0040488 | 0.0138278 | 100.00% |  |
| long_1048064 | 1048192–1048319 | 98 | 0.0053748 | 0.0234552 | 98.98% |  |
| long_1048064 | 1048320–1048447 | 128 | 0.0008441 | 0.0031754 | 99.22% |  |
| long_1048064 | 1048448–1048575 | 128 | 0.0005672 | 0.0031360 | 98.44% |  |

### GDP teacher carry · 1797715733-3ec97591e2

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

### HTTP sampler inputs, million, 1797715974-3ec97591e2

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

## Pinned API acceptance

Without an explicit reasoning effort the launcher prefills the native empty [THINK][/THINK] block after the low-effort settings for plain new chats. This consumes two prompt tokens and starts the model in its visible answer channel. No reclassification of hidden text. Explicit low, high and max, tool requests and assistant continuations preserve native prompts.

The unchanged pinned suite made 138 requests. I matched every response ID to the raw log and inspected all choices. All 141 had visible content, including 57 that stopped at the length limit. The other 84 ended with stop. This compares with 79/141 visible on Dec 18. The two earlier builds with this correction passed three times between them. Timing excludes server startup and independent diagnostic probes.

Job 1797711181-3ec97591e2, suite 560d03fc50f80b6ddbe7870872edc37c89c18bbf. 22/22 passed in 230.69 s. Host sampling 9738/12069 decode steps.

| Upstream test | Verdict | Class | Response ID | Evidence |
|---|---|---|---|---|
| `test_n[2]` | passed | Passed | `9d350e7352c390bc` | 1 response |
| `test_n[3]` | passed | Passed | `9789e1a8ab8867a4` | 1 response |
| `test_max_tokens[5]` | passed | Passed | `9547082494622aa1` | 1 response |
| `test_max_tokens[10]` | passed | Passed | `bc4499e0c6341491` | 1 response |
| `test_stop[stop_seq0]` | passed | Passed | `ba3324db4dfc5451` | 1 response |
| `test_stop[stop_seq1]` | passed | Passed | `be3b5a0598e00639` | 1 response |
| `test_seed_reproducibility` | passed | Passed | `8d7cdca7f8dfc2c3` | 2 responses |
| `test_coherence_verbatim_echo` | passed | Passed | `bbfab1ebde6ec4e8` | 1 response |
| `test_non_uniform_seeding` | passed | Passed | `ab87721ef1c42cd8` | 32 responses |
| `test_logprobs` | passed | Passed | `9aa50bd049469619` | 1 response |
| `test_determinism_parameters[temperature-0.0]` | passed | Passed | `97e2ac10a50cf78f` | 2 responses |
| `test_determinism_parameters[top_k-1]` | passed | Passed | `adfb63d2cc571fac` | 2 responses |
| `test_determinism_parameters[top_p-0.01]` | passed | Passed | `a3f3f42a24517a37` | 2 responses |
| `test_penalties[presence_penalty-1.2-repeat_trap-messages0]` | passed | Passed | `a371562ab5dab332` | 10 responses |
| `test_penalties[presence_penalty-1.2-natural_repetition-messages1]` | passed | Passed | `a1017f786b5f963e` | 10 responses |
| `test_penalties[presence_penalty-1.2-semantic_repetition-messages2]` | passed | Passed | `9cf3ff34984e9201` | 10 responses |
| `test_penalties[frequency_penalty-1.2-repeat_trap-messages0]` | passed | Passed | `a3b78c0e40294b60` | 10 responses |
| `test_penalties[frequency_penalty-1.2-natural_repetition-messages1]` | passed | Passed | `93bc7e5d2fb3a196` | 10 responses |
| `test_penalties[frequency_penalty-1.2-semantic_repetition-messages2]` | passed | Passed | `a6ffe463c576fbe0` | 10 responses |
| `test_penalties[repetition_penalty-1.5-repeat_trap-messages0]` | passed | Passed | `be191dd75c1825d9` | 10 responses |
| `test_penalties[repetition_penalty-1.5-natural_repetition-messages1]` | passed | Passed | `817e5c776c7abaec` | 10 responses |
| `test_penalties[repetition_penalty-1.5-semantic_repetition-messages2]` | passed | Passed | `bd6223b0d65f8061` | 10 responses |

Response IDs omit the chatcmpl- prefix. Penalty seeds list the baseline followed by the penalized requests that exhausted the 1024-token cap without visible text. Independent two-token controls from 1797711181-3ec97591e2 used a repeated first token 29180 and an alternative 3794.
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

The fixed-seed stop replay agrees byte for byte up to the first requested stop in the unrestricted control. The 50-token seed test returned no answer text on all 32 calls. At a diagnostic cap of 512 tokens all 32 replies had visible text with the original reasoning as an exact prefix. The penalty controls above are earlier HTTP probes. The release run repeated those probes on the same launch as the pinned suite.

## Stage measurements

## 1797714287-3ec97591e2

Sparse attention reads 52,428,800 B/chip of the following expert weights.
Per chip, GDP reads 131,072,000 B of the next expert weights. Expert programs read 135,571,968 useful B of the next GDP input (138,313,728 B including padding). The stage floors charge useful bytes to the program that reads them. The total is unchanged.
Uninterrupted timing excludes layer markers. The marker effect compares the medians of the profiled and unmarked replays with identical routes.
DRAM floors count actual expert unions. Layer durations are start-to-start on a separate replay, followed by isolated embedding and head probes. The signed difference includes measurement variation and sampling on feedback steps if no isolated sampler timing was recorded.

### forward B1 C32768, 10.00 experts per layer, marker effect +0.0035 ms

| Stage | Floor (ms) | Measured (ms) | Gap (ms) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000012 | 0.006846 | +0.006834 | 0.18% |
| GDP | 1.347176 | 1.812195 | +0.465019 | 74.34% |
| DSA | 0.574104 | 1.012686 | +0.438582 | 56.69% |
| Dense | 0.294960 | 0.363026 | +0.068066 | 81.25% |
| MoE | 2.036153 | 2.387265 | +0.351112 | 85.29% |
| Head | 0.417804 | 0.488970 | +0.071166 | 85.45% |
| Unassigned difference | 0.000000 | -0.010288 | -0.010288 | — |
| Uninterrupted | 4.670209 | 6.060700 | +1.390491 | 77.06% |

### feedback B1 C32768, 10.00 experts per layer, marker effect +0.0032 ms

| Stage | Floor (ms) | Measured (ms) | Gap (ms) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000012 | 0.006846 | +0.006834 | 0.18% |
| GDP | 1.347176 | 1.808314 | +0.461138 | 74.50% |
| DSA | 0.574104 | 1.018234 | +0.444130 | 56.38% |
| Dense | 0.294960 | 0.363070 | +0.068110 | 81.24% |
| MoE | 2.036153 | 2.387212 | +0.351059 | 85.29% |
| Head | 0.417804 | 0.488970 | +0.071166 | 85.45% |
| Isolated sampling | 0.000000 | 0.037129 | +0.037129 | — |
| Unassigned difference | 0.000000 | -0.027076 | -0.027076 | — |
| Uninterrupted | 4.670209 | 6.082700 | +1.412491 | 76.78% |

### forward B1 C4096, 10.00 experts per layer, marker effect +0.0027 ms

| Stage | Floor (ms) | Measured (ms) | Gap (ms) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000012 | 0.006846 | +0.006834 | 0.18% |
| GDP | 1.347176 | 1.811015 | +0.463839 | 74.39% |
| DSA | 0.459416 | 0.831304 | +0.371888 | 55.26% |
| Dense | 0.294960 | 0.363256 | +0.068296 | 81.20% |
| MoE | 2.036153 | 2.387624 | +0.351471 | 85.28% |
| Head | 0.417804 | 0.488970 | +0.071166 | 85.45% |
| Unassigned difference | 0.000000 | -0.009615 | -0.009615 | — |
| Uninterrupted | 4.555521 | 5.879400 | +1.323879 | 77.48% |

### feedback B1 C4096, 10.00 experts per layer, marker effect +0.0067 ms

| Stage | Floor (ms) | Measured (ms) | Gap (ms) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000012 | 0.006846 | +0.006834 | 0.18% |
| GDP | 1.347176 | 1.810265 | +0.463089 | 74.42% |
| DSA | 0.459416 | 0.832578 | +0.373162 | 55.18% |
| Dense | 0.294960 | 0.363217 | +0.068257 | 81.21% |
| MoE | 2.036153 | 2.387233 | +0.351080 | 85.29% |
| Head | 0.417804 | 0.488970 | +0.071166 | 85.45% |
| Isolated sampling | 0.000000 | 0.037129 | +0.037129 | — |
| Unassigned difference | 0.000000 | -0.029038 | -0.029038 | — |
| Uninterrupted | 4.555521 | 5.897200 | +1.341679 | 77.25% |

## 1797714388-3ec97591e2

Uninterrupted timing excludes layer markers. The marker effect compares the medians of the profiled and unmarked replays with identical routes.
DRAM floors count actual expert unions. Layer durations are start-to-start on a separate replay, followed by isolated embedding and head probes. The signed difference includes measurement variation and sampling on feedback steps if no isolated sampler timing was recorded.

### forward B16 C32768, 58.07 experts per layer, marker effect +0.0024 ms

| Stage | Floor (ms) | Measured (ms) | Gap (ms) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000192 | 0.014316 | +0.014124 | 1.34% |
| GDP | 1.564045 | 3.034013 | +1.469968 | 51.55% |
| DSA | 0.963176 | 2.041836 | +1.078660 | 47.17% |
| Dense | 0.294960 | 0.469369 | +0.174409 | 62.84% |
| MoE | 5.748052 | 9.420250 | +3.672198 | 61.02% |
| Head | 0.417804 | 0.572887 | +0.155083 | 72.93% |
| Unassigned difference | 0.000000 | 0.041929 | +0.041929 | — |
| Uninterrupted | 8.988229 | 15.594600 | +6.606371 | 57.64% |

### feedback B16 C32768, 126.14 experts per layer, marker effect +0.0116 ms

| Stage | Floor (ms) | Measured (ms) | Gap (ms) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000192 | 0.014316 | +0.014124 | 1.34% |
| GDP | 1.564045 | 3.033644 | +1.469599 | 51.56% |
| DSA | 0.963176 | 2.056515 | +1.093339 | 46.84% |
| Dense | 0.294960 | 0.469245 | +0.174285 | 62.86% |
| MoE | 10.871260 | 13.003284 | +2.132024 | 83.60% |
| Head | 0.417804 | 0.572887 | +0.155083 | 72.93% |
| Isolated sampling | 0.000000 | 0.129726 | +0.129726 | — |
| Unassigned difference | 0.000000 | 0.186682 | +0.186682 | — |
| Uninterrupted | 14.111437 | 19.466300 | +5.354863 | 72.49% |

### forward B16 C4096, 56.74 experts per layer, marker effect -0.0033 ms

| Stage | Floor (ms) | Measured (ms) | Gap (ms) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000192 | 0.014316 | +0.014124 | 1.34% |
| GDP | 1.564045 | 3.034679 | +1.470634 | 51.54% |
| DSA | 0.504424 | 1.359165 | +0.854741 | 37.11% |
| Dense | 0.294960 | 0.469428 | +0.174468 | 62.83% |
| MoE | 5.647924 | 9.400057 | +3.752133 | 60.08% |
| Head | 0.417804 | 0.572887 | +0.155083 | 72.93% |
| Unassigned difference | 0.000000 | 0.037368 | +0.037368 | — |
| Uninterrupted | 8.429349 | 14.887900 | +6.458551 | 56.62% |

### feedback B16 C4096, 123.51 experts per layer, marker effect +0.0073 ms

| Stage | Floor (ms) | Measured (ms) | Gap (ms) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000192 | 0.014316 | +0.014124 | 1.34% |
| GDP | 1.564045 | 3.034116 | +1.470071 | 51.55% |
| DSA | 0.504424 | 1.357082 | +0.852658 | 37.17% |
| Dense | 0.294960 | 0.469257 | +0.174297 | 62.86% |
| MoE | 10.672972 | 12.838783 | +2.165811 | 83.13% |
| Head | 0.417804 | 0.572887 | +0.155083 | 72.93% |
| Isolated sampling | 0.000000 | 0.129726 | +0.129726 | — |
| Unassigned difference | 0.000000 | 0.193533 | +0.193533 | — |
| Uninterrupted | 13.454397 | 18.609700 | +5.155303 | 72.30% |

## 1797714210-3ec97591e2

FPU floors use useful matmul work. Synchronized stage timings include host waits absent from uninterrupted prompt measurements.

### Cold prompt 128

| Stage | Floor (s) | Measured (s) | Gap (s) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000000 | 0.000136 | +0.000136 | — |
| GDP | 0.000849 | 0.011933 | +0.011084 | 7.11% |
| DSA | 0.000134 | 0.003180 | +0.003045 | 4.22% |
| Dense | 0.000127 | 0.001583 | +0.001455 | 8.03% |
| MoE | 0.001335 | 0.028844 | +0.027509 | 4.63% |
| Head | 0.000003 | 0.000499 | +0.000496 | 0.53% |
| Unassigned difference | 0.000000 | -0.007866 | -0.007866 | — |
| Uninterrupted | 0.002447 | 0.038308 | +0.035861 | 6.39% |

Prompt throughput 3,341.31 tokens/s.

### Cold prompt 4096

| Stage | Floor (s) | Measured (s) | Gap (s) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000000 | 0.001949 | +0.001949 | — |
| GDP | 0.027157 | 0.116194 | +0.089037 | 23.37% |
| DSA | 0.005683 | 0.065516 | +0.059833 | 8.67% |
| Dense | 0.004067 | 0.015798 | +0.011731 | 25.75% |
| MoE | 0.042706 | 0.191471 | +0.148766 | 22.30% |
| Head | 0.000003 | 0.000528 | +0.000526 | 0.50% |
| Unassigned difference | 0.000000 | -0.004941 | -0.004941 | — |
| Uninterrupted | 0.079615 | 0.386516 | +0.306901 | 20.60% |

Prompt throughput 10,597.23 tokens/s.

### Cold prompt 32768

| Stage | Floor (s) | Measured (s) | Gap (s) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000000 | 0.016521 | +0.016521 | — |
| GDP | 0.217256 | 0.940654 | +0.723398 | 23.10% |
| DSA | 0.055148 | 0.846470 | +0.791323 | 6.52% |
| Dense | 0.032538 | 0.125916 | +0.093379 | 25.84% |
| MoE | 0.341645 | 1.547402 | +1.205757 | 22.08% |
| Head | 0.000003 | 0.000528 | +0.000525 | 0.50% |
| Unassigned difference | 0.000000 | -0.058108 | -0.058108 | — |
| Uninterrupted | 0.646590 | 3.419384 | +2.772795 | 18.91% |

Prompt throughput 9,583.01 tokens/s.

### Extension from a cached prefix

The two DRAM times assume maximum and minimum overlap among previously cached KV rows used by the new queries. Both include one read of the prefix index keys and the recorded expert unions. The utilization column uses the larger of the FPU and lower DRAM floors. Times are milliseconds. At maximum context the last legal full window is used.

| Prefix | New | Expert reads | FPU | DRAM min | DRAM disjoint | Measured | Utilization |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4096 | 128 | 6632 | 2.509 | 21.757 | 21.790 | 43.224 | 50.34% |
| 4096 | 512 | 9486 | 10.030 | 29.434 | 29.466 | 109.707 | 26.83% |
| 4096 | 2048 | 11988 | 40.134 | 36.177 | 36.210 | 242.495 | 16.55% |
| 4096 | 4096 | 12579 | 80.321 | 37.791 | 37.823 | 408.529 | 19.66% |
| 28672 | 128 | 6305 | 2.552 | 20.977 | 21.403 | 48.426 | 43.32% |
| 28672 | 512 | 9884 | 10.200 | 30.602 | 31.028 | 120.464 | 25.40% |
| 28672 | 2048 | 11850 | 40.812 | 35.905 | 36.331 | 265.429 | 15.38% |
| 28672 | 4096 | 12455 | 81.677 | 37.556 | 37.982 | 451.860 | 18.08% |

## Million-token stage measurements

## 1797714958-3ec97591e2

Per chip, GDP reads 131,072,000 B of the next expert weights. Expert programs read 102,804,480 useful B of the next GDP input (113,614,848 B including padding). The stage floors charge useful bytes to the program that reads them. The total is unchanged.
Uninterrupted timing excludes layer markers. The marker effect compares the medians of the profiled and unmarked replays with identical routes.
DRAM floors count actual expert unions. Layer durations are start-to-start on a separate replay, followed by isolated embedding and head probes. The signed difference includes measurement variation and sampling on feedback steps if no isolated sampler timing was recorded.

### forward B1 C1048576, 10.00 experts per layer, marker effect +0.0003 ms

| Stage | Floor (ms) | Measured (ms) | Gap (ms) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000012 | 0.006864 | +0.006852 | 0.17% |
| GDP | 1.505787 | 2.085989 | +0.580202 | 72.19% |
| DSA | 1.389208 | 2.411462 | +1.022254 | 57.61% |
| Dense | 0.294960 | 0.363666 | +0.068706 | 81.11% |
| MoE | 2.074554 | 2.555273 | +0.480719 | 81.19% |
| Head | 0.417804 | 0.475829 | +0.058025 | 87.81% |
| Unassigned difference | 0.000000 | 0.015018 | +0.015018 | — |
| Uninterrupted | 5.682325 | 7.914100 | +2.231775 | 71.80% |

### feedback B1 C1048576, 10.00 experts per layer, marker effect +0.0032 ms

| Stage | Floor (ms) | Measured (ms) | Gap (ms) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000012 | 0.006864 | +0.006852 | 0.17% |
| GDP | 1.505787 | 2.084629 | +0.578842 | 72.23% |
| DSA | 1.389208 | 2.428635 | +1.039427 | 57.20% |
| Dense | 0.294960 | 0.363353 | +0.068393 | 81.18% |
| MoE | 2.074554 | 2.555104 | +0.480550 | 81.19% |
| Head | 0.417804 | 0.475829 | +0.058025 | 87.81% |
| Isolated sampling | 0.000000 | 0.037149 | +0.037149 | — |
| Unassigned difference | 0.000000 | -0.003064 | -0.003064 | — |
| Uninterrupted | 5.682325 | 7.948500 | +2.266175 | 71.49% |

## 1797715058-3ec97591e2

FPU floors use useful matmul work. Synchronized stage timings include host waits absent from uninterrupted prompt measurements.

### Cold prompt 1048576

| Stage | Floor (s) | Measured (s) | Gap (s) | Utilization |
|---|---:|---:|---:|---:|
| Embedding | 0.000000 | 0.541239 | +0.541239 | — |
| GDP | 6.952207 | 30.832704 | +23.880496 | 22.55% |
| DSA | 8.952347 | 101.468933 | +92.516586 | 8.82% |
| Dense | 1.041204 | 4.086596 | +3.045391 | 25.48% |
| MoE | 10.932644 | 49.588041 | +38.655397 | 22.05% |
| Head | 0.000003 | 0.000514 | +0.000512 | 0.51% |
| Unassigned difference | 0.000000 | -3.349655 | -3.349655 | — |
| Uninterrupted | 27.878405 | 183.168372 | +155.289967 | 15.22% |

Prompt throughput 5,724.66 tokens/s.

### Extension from a cached prefix

The two DRAM times assume maximum and minimum overlap among previously cached KV rows used by the new queries. Both include one read of the prefix index keys and the recorded expert unions. The utilization column uses the larger of the FPU and lower DRAM floors. Times are milliseconds. At maximum context the last legal full window is used.

| Prefix | New | Expert reads | FPU | DRAM min | DRAM disjoint | Measured | Utilization |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1044480 | 128 | 6533 | 4.303 | 25.727 | 29.889 | 189.862 | 13.55% |
| 1044480 | 512 | 8794 | 17.204 | 31.809 | 48.488 | 152.645 | 20.84% |
| 1044480 | 2048 | 11141 | 68.830 | 38.136 | 54.815 | 431.995 | 15.93% |
| 1044480 | 4096 | 12566 | 137.714 | 41.991 | 58.670 | 791.968 | 17.39% |

## Frozen configuration and acceptance job times

Verified the default schedule, task profiles, frozen run spec and tracked non-Markdown model files.

Worker settings verified against the release launcher and plugin `6b5d58cb06a4207866c5af700f62704afd10b6eb`.

| Job | tt-metal revision | Profile | Measurement | Worker parameters |
|---|---|---|---|---:|
| 1797711181-3ec97591e2 | 3ec97591e257a7eb07a269773d94b059c8f7afff | standard | api | 108 |
| 1797711506-3ec97591e2 | 3ec97591e257a7eb07a269773d94b059c8f7afff | extended | accuracy | 105 |
| 1797711652-3ec97591e2 | 3ec97591e257a7eb07a269773d94b059c8f7afff | extended | tool-replay | 105 |
| 1797711780-3ec97591e2 | 3ec97591e257a7eb07a269773d94b059c8f7afff | extended | turns | 105 |
| 1797712008-3ec97591e2 | 3ec97591e257a7eb07a269773d94b059c8f7afff | extended | accuracy | 105 |
| 1797712156-3ec97591e2 | 3ec97591e257a7eb07a269773d94b059c8f7afff | extended | teacher | 105 |
| 1797712272-3ec97591e2 | 3ec97591e257a7eb07a269773d94b059c8f7afff | extended | stagger | 105 |
| 1797712730-3ec97591e2 | 3ec97591e257a7eb07a269773d94b059c8f7afff | extended | horizon | 105 |
| 1797712953-3ec97591e2 | 3ec97591e257a7eb07a269773d94b059c8f7afff | extended | horizon-tail | 105 |
| 1797713128-3ec97591e2 | 3ec97591e257a7eb07a269773d94b059c8f7afff | extended | http-accuracy | 105 |
| 1797713285-3ec97591e2 | 3ec97591e257a7eb07a269773d94b059c8f7afff | standard | layers | 107 |
| 1797713410-3ec97591e2 | 3ec97591e257a7eb07a269773d94b059c8f7afff | standard | accuracy | 107 |
| 1797713491-3ec97591e2 | 3ec97591e257a7eb07a269773d94b059c8f7afff | standard | accuracy | 107 |
| 1797713573-3ec97591e2 | 3ec97591e257a7eb07a269773d94b059c8f7afff | standard | probe | 108 |
| 1797713670-3ec97591e2 | 3ec97591e257a7eb07a269773d94b059c8f7afff | standard | routes | 107 |
| 1797713726-3ec97591e2 | 3ec97591e257a7eb07a269773d94b059c8f7afff | standard | http | 107 |
| 1797713920-3ec97591e2 | 3ec97591e257a7eb07a269773d94b059c8f7afff | standard | http | 107 |
| 1797714103-3ec97591e2 | 3ec97591e257a7eb07a269773d94b059c8f7afff | standard | http-accuracy | 107 |
| 1797714210-3ec97591e2 | 3ec97591e257a7eb07a269773d94b059c8f7afff | standard | prompt | 107 |
| 1797714287-3ec97591e2 | 3ec97591e257a7eb07a269773d94b059c8f7afff | standard | pool-b1 | 107 |
| 1797714388-3ec97591e2 | 3ec97591e257a7eb07a269773d94b059c8f7afff | standard | pool-b16 | 107 |
| 1797714517-3ec97591e2 | 3ec97591e257a7eb07a269773d94b059c8f7afff | standard | decode-b2 | 107 |
| 1797714593-3ec97591e2 | 3ec97591e257a7eb07a269773d94b059c8f7afff | standard | decode-b4 | 107 |
| 1797714673-3ec97591e2 | 3ec97591e257a7eb07a269773d94b059c8f7afff | standard | decode-b8 | 107 |
| 1797714765-3ec97591e2 | 3ec97591e257a7eb07a269773d94b059c8f7afff | million | layers | 103 |
| 1797714882-3ec97591e2 | 3ec97591e257a7eb07a269773d94b059c8f7afff | million | accuracy | 103 |
| 1797714958-3ec97591e2 | 3ec97591e257a7eb07a269773d94b059c8f7afff | million | decode | 103 |
| 1797715058-3ec97591e2 | 3ec97591e257a7eb07a269773d94b059c8f7afff | million | prompt | 103 |
| 1797715481-3ec97591e2 | 3ec97591e257a7eb07a269773d94b059c8f7afff | million | http | 103 |
| 1797715733-3ec97591e2 | 3ec97591e257a7eb07a269773d94b059c8f7afff | million | carry | 103 |
| 1797715974-3ec97591e2 | 3ec97591e257a7eb07a269773d94b059c8f7afff | million | http-accuracy | 103 |
| 1797716267-3ec97591e2 | 3ec97591e257a7eb07a269773d94b059c8f7afff | conversation | accuracy | 105 |
| 1797716416-3ec97591e2 | 3ec97591e257a7eb07a269773d94b059c8f7afff | conversation | http-accuracy | 105 |
| 1797716520-3ec97591e2 | 3ec97591e257a7eb07a269773d94b059c8f7afff | conversation | tool-replay | 105 |
| 1797716664-3ec97591e2 | 3ec97591e257a7eb07a269773d94b059c8f7afff | conversation | turns | 105 |
| 1797716901-3ec97591e2 | 3ec97591e257a7eb07a269773d94b059c8f7afff | conversation | accuracy | 105 |
| 1797717043-3ec97591e2 | 3ec97591e257a7eb07a269773d94b059c8f7afff | conversation | teacher | 105 |
| 1797717157-3ec97591e2 | 3ec97591e257a7eb07a269773d94b059c8f7afff | conversation | stagger | 105 |
| 1797717633-3ec97591e2 | 3ec97591e257a7eb07a269773d94b059c8f7afff | conversation | gpqa10 | 106 |
| 1797718203-3ec97591e2 | 3ec97591e257a7eb07a269773d94b059c8f7afff | extended | swe-short | 106 |
| 1797718656-3ec97591e2 | 3ec97591e257a7eb07a269773d94b059c8f7afff | conversation | gpqa198 | 106 |
| 1797723071-3ec97591e2 | 3ec97591e257a7eb07a269773d94b059c8f7afff | extended | swe100 | 106 |

| Item | Job | Estimated h | Elapsed h |
|---|---|---:|---:|
| api | 1797711181-3ec97591e2 | 0.1333 | 0.0902 |
| eacc | 1797711506-3ec97591e2 | 0.0467 | 0.0405 |
| etool | 1797711652-3ec97591e2 | 0.0467 | 0.0357 |
| eturn | 1797711780-3ec97591e2 | 0.0833 | 0.0632 |
| erequests | 1797712008-3ec97591e2 | 0.0467 | 0.0410 |
| eteacher | 1797712156-3ec97591e2 | 0.0667 | 0.0324 |
| estagger | 1797712272-3ec97591e2 | 0.1417 | 0.1271 |
| horizon | 1797712730-3ec97591e2 | 0.0667 | 0.0619 |
| tail | 1797712953-3ec97591e2 | 0.0667 | 0.0485 |
| xe | 1797713128-3ec97591e2 | 0.0600 | 0.0438 |
| layers | 1797713285-3ec97591e2 | 0.0450 | 0.0346 |
| solo | 1797713410-3ec97591e2 | 0.0300 | 0.0224 |
| co | 1797713491-3ec97591e2 | 0.0367 | 0.0230 |
| probe | 1797713573-3ec97591e2 | 0.0233 | 0.0268 |
| routes | 1797713670-3ec97591e2 | 0.0233 | 0.0154 |
| http | 1797713726-3ec97591e2 | 0.0717 | 0.0538 |
| ids | 1797713920-3ec97591e2 | 0.0717 | 0.0510 |
| xstd | 1797714103-3ec97591e2 | 0.0433 | 0.0296 |
| prompt | 1797714210-3ec97591e2 | 0.0283 | 0.0213 |
| d1 | 1797714287-3ec97591e2 | 0.0450 | 0.0280 |
| d16 | 1797714388-3ec97591e2 | 0.0633 | 0.0360 |
| d2 | 1797714517-3ec97591e2 | 0.0500 | 0.0210 |
| d4 | 1797714593-3ec97591e2 | 0.0500 | 0.0221 |
| d8 | 1797714673-3ec97591e2 | 0.0500 | 0.0257 |
| mlayers | 1797714765-3ec97591e2 | 0.0583 | 0.0324 |
| msolo | 1797714882-3ec97591e2 | 0.0383 | 0.0210 |
| mdec | 1797714958-3ec97591e2 | 0.0583 | 0.0277 |
| mprompt | 1797715058-3ec97591e2 | 0.2167 | 0.1177 |
| mhttp | 1797715481-3ec97591e2 | 0.0900 | 0.0699 |
| mcarry | 1797715733-3ec97591e2 | 0.0967 | 0.0669 |
| xm | 1797715974-3ec97591e2 | 0.1133 | 0.0816 |
| cacc | 1797716267-3ec97591e2 | 0.0467 | 0.0413 |
| xc | 1797716416-3ec97591e2 | 0.0433 | 0.0290 |
| ctool | 1797716520-3ec97591e2 | 0.0467 | 0.0399 |
| cturn | 1797716664-3ec97591e2 | 0.0833 | 0.0657 |
| crequests | 1797716901-3ec97591e2 | 0.0467 | 0.0396 |
| cteacher | 1797717043-3ec97591e2 | 0.0667 | 0.0315 |
| cstagger | 1797717157-3ec97591e2 | 0.1417 | 0.1321 |
| gp10 | 1797717633-3ec97591e2 | 0.1750 | 0.1585 |
| sw2 | 1797718203-3ec97591e2 | 0.1667 | 0.1257 |
| gp198 | 1797718656-3ec97591e2 | 1.5833 | 1.2264 |
| sw100 | 1797723071-3ec97591e2 | 1.7500 | 1.3670 |
| Total | | 6.2117 | 4.6690 |

## Measurement history

Terminal-Bench package setup under Docker reported policy-rc.d denials for service starts on two biped images and a service restart on the FreeCAD verifier. No retries or attempts to alter that policy. Both controls passed.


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

The first provisional freeze was 1009fc2c07fc12b9597855a4a1b1e84efd5f0049. The plugin stayed at 6b5d58c. This checkpoint was superseded by the final freeze at 3ec97591e25. Forecast 367.1 device minutes and another 0.55 h verification. The physical model and launcher stay frozen while this report and private evidence are updated. Additional public card benchmarks are being prepared separately following Vladan’s request at 17:59.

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


#### 18:40 UTC · 0c76c7defee

Corrected the diagnostic on the committed branch. 489 CPU model and serving tests and 8 image checks passed. Commit and integration took .051 h. 1797705386 took .054 h. The sampler observed 1,923 raw vectors on four prefills and 1,919 forced decode steps, all host sampled by design. This includes the last prefix row on each of three chunked prompts. The 1,920 comparable vectors match 1797704111 exactly. Repeating the entire acceptance set under the corrected commit, estimated 6.21 device h plus verification and reporting. All launcher defaults and production model files match 1009fc2c07f.

### HTTP sampler inputs, standard, 1797705386-0c76c7defe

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



At 19:24 UTC the supplemental clients passed 22 CPU checks including a test of the explicit image inventory for new hosts. Dry runs checked all 300 public AA-Omniscience prompts, 70 eligible SWE-Atlas tasks with 710 criteria across eight repositories, and the 21 Terminal-Bench tasks passing both reference and unchanged-submission controls. The SWE-Atlas client took 0.395 agent h to prepare, including tests with a synthetic streaming endpoint. These are preparation checks. No generated answers contribute to selection. The public Omniscience prompts are 94–276 tokens with Mistral Max (38161 total). Use the 245760-token extended profile with a 245248-token cap. This covers all 300 inputs without truncation and minimizes the gap to the [published 256K output maximum](https://docs.mistral.ai/models/mistral-5-nano) with 16-way serving. [Artificial Analysis](https://artificialanalysis.ai/methodology/intelligence-benchmarking) uses the declared output maximum for reasoning models. Record every cap and any retry differences.

### 20:06 UTC · Extended profile startup

The 245,760-token profile uses a 64-stripe dual_group selector at B1, preserving the order in B2–16. Its index reader does not send the relay signals required for two-wave staging of the next expert weights. Job 1797710729 hit the selector assertion before any inference, 0.0174 device h including shutdown vs 0.047 estimated. All devices closed cleanly. The other three profiles passed their primary checks on this commit. No results from the interrupted pass will be combined with a different revision for final acceptance.

Keep the selector and its checks intact. Dispatch the existing 48,000-cycle delayed producer with one load on extended. The worker also applies the geometry rule to explicitly requested historical flags. Standard and conversation retain their two-wave schedule. No changes to kernels, the plugin, sampling or the pinned tests. Estimated 0.1 agent h for diagnosis and repair plus 0.05 device h for the targeted check, 6.2 device h to repeat full acceptance. 490 CPU tests and 8 SWE image checks passed.

The startup correction is af075bfdaa0, 0.055 h including CPU checks and commit. The [three standalone clients](eval/CARD.md) are included before the new freeze for one source revision through the card comparisons. Integration of the existing clients, host controls, instructions and wrapper cost 0.13 h vs 0.2 estimated. The combined CPU suite passed 495 checks plus eight image checks, with 22 focused client tests including the five counted by the combined suite.

Targeted run 1797710991 on af075bfdaa0 took 0.0435 device h. The extended profile completed warmup and captured B1, B2, B4, B8 and B16. Short, long and agent top-1 agreement reached 98.87%, 98.13% and 99.02%. Five recorded turns matched cold execution exactly at 2,017 positions. The full acceptance pass began at 20:13:01 UTC on `3ec97591e257a7eb07a269773d94b059c8f7afff`. That commit adds only the supplemental benchmark clients, their tests, manifests and documentation to af075bfdaa0. No pre-existing executable files changed between the targeted run and the freeze.

<!-- cost-start -->
## Time and API-equivalent cost

Snapshot at 2026-12-20 13:11:34 UTC using bringup/run_cost.py, including subagents. Item hours follow the status line at the top of the report. Work can overlap queued board tests and background CPU reference generation. The board log covers all 1890 completed attempts, including 166 nonzero exits. See entries [1–800](device_jobs.csv), 801–1600 in `device_jobs_02.csv` (local), 1601–1890 in `device_jobs_03.csv` (local). Durations in that log exclude time waiting for the lock and any reset between attempts. Paths beginning with `<model>` refer to this model folder. A blank plugin revision predates separate plugin logging.

$3,839.0315 API-equivalent · 7,100,828,986 tokens

59.9965 budget hours, 0.0000 paused. Agent spans overlap. Model hours sum agent spans. Cached and write tokens are included in input.

| Model | input | cached | writes | output | total | USD | hours |
|---|---:|---:|---:|---:|---:|---:|---:|
| gpt-6.3-astra | 6937785429 | 6869634390 | 0 | 13493292 | 6951278721 | 3832.7937 | 235.1796 |
| gpt-6.2-sol | 5305974 | 5099133 | 0 | 34281 | 5340255 | 1.2664 | 0.6642 |
| gpt-6.2-astra | 2279081 | 2198614 | 0 | 10907 | 2289988 | 1.9595 | 0.0780 |
| gpt-6-luna | 138421042 | 133773455 | 0 | 2278163 | 140699205 | 2.9416 | 12.3941 |
| gpt-5.6-luna | 1209670 | 1027506 | 0 | 11147 | 1220817 | 0.0704 | 0.0840 |
| Total (elapsed) | 7085001196 | 7011733098 | 0 | 15827790 | 7100828986 | 3839.0315 | 59.9965 |

| Agent | input | cached | writes | output | total | USD | hours |
|---|---:|---:|---:|---:|---:|---:|---:|
| main | 3111033661 | 3087476467 | 0 | 4532627 | 3115566288 | 1604.7532 | 59.9965 |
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
| 01a28f77-266f-76f2-8464-92ee45824bf4 | 15232406 | 15064244 | 0 | 47041 | 15279447 | 9.2526 | 0.3947 |
| 01a28f77-5147-7113-8296-d17e644085f1 | 2279081 | 2198614 | 0 | 10907 | 2289988 | 1.9595 | 0.0780 |
| 01a28f78-d9ab-7603-a861-98b062a44d4e | 27551664 | 27349915 | 0 | 44888 | 27596552 | 14.3495 | 1.1566 |
| 01a290a5-ebd2-7f30-8417-420a26376205 | 93552 | 75522 | 0 | 1092 | 94644 | 0.0031 | 0.0092 |
| 01a290a6-041c-73d2-8a31-2a917ba6baae | 69967 | 64782 | 0 | 758 | 70725 | 0.0015 | 0.0059 |
| 01a290a6-1d3c-74a3-8f21-438285a38f27 | 31800 | 27936 | 0 | 250 | 32050 | 0.0008 | 0.0024 |
| 01a290a6-59b2-7c93-86dd-dbd854321760 | 59124 | 57402 | 0 | 840 | 59964 | 0.0012 | 0.0063 |
| 01a290a6-8898-78b2-80dc-d1586c818a7a | 30984 | 27936 | 0 | 260 | 31244 | 0.0007 | 0.0023 |
| 01a290a6-a1e8-74c3-b464-49cc699bfc88 | 65426 | 61754 | 0 | 681 | 66107 | 0.0013 | 0.0049 |
| 01a290a6-d294-7053-9a1a-da3c7bb6d6b1 | 64576 | 61003 | 0 | 808 | 65384 | 0.0014 | 0.0057 |
| 01a290a6-e87b-7293-9bcc-5a5c86ba9092 | 35782 | 27936 | 0 | 234 | 36016 | 0.0012 | 0.0021 |
| 01a290f0-d283-72f0-9c98-29e2f0040de1 | 50898 | 30157 | 0 | 361 | 51259 | 0.0026 | 0.0031 |
| 01a290f0-f9b8-71d0-8964-5336e3f680a0 | 14179 | 13968 | 0 | 37 | 14216 | 0.0002 | 0.0008 |
| 01a290f1-126c-7851-9584-f354f4beb9ee | 63478 | 58568 | 0 | 411 | 63889 | 0.0013 | 0.0042 |
| 01a29100-038a-7920-a178-cb09e5c10d2e | 104744 | 101959 | 0 | 376 | 105120 | 0.0015 | 0.0038 |
| 01a29100-1f5a-7892-9abc-13c8bccc86ec | 193625 | 186709 | 0 | 1039 | 194664 | 0.0031 | 0.0081 |
| 01a29100-39fc-7230-93f3-b13b61e15150 | 74123 | 71635 | 0 | 380 | 74503 | 0.0012 | 0.0033 |
| 01a2910f-3d5d-7cf3-9545-0179c60be589 | 55384 | 34005 | 0 | 629 | 56013 | 0.0057 | 0.0047 |
| 01a2910f-55ec-7090-8304-48f5381c5a19 | 55959 | 47735 | 0 | 577 | 56536 | 0.0033 | 0.0046 |
| 01a2910f-7642-7322-9557-30e49e9c60b2 | 76263 | 68228 | 0 | 619 | 76882 | 0.0037 | 0.0054 |
| 01a2910f-a27b-7703-a013-82f265aea343 | 76839 | 68570 | 0 | 768 | 77607 | 0.0039 | 0.0059 |
| 01a2910f-bbf9-7b52-b46e-db3a60cf835a | 77055 | 68767 | 0 | 591 | 77646 | 0.0037 | 0.0049 |
| 01a2910f-e1af-7893-8dfc-fd1ff73aec78 | 54488 | 47091 | 0 | 368 | 54856 | 0.0029 | 0.0033 |
| 01a29110-2404-7942-86cb-7623cb0547a4 | 77420 | 69013 | 0 | 581 | 78001 | 0.0038 | 0.0050 |
| 01a29110-3bf4-7f22-af19-1e232a92da8d | 55687 | 47632 | 0 | 468 | 56155 | 0.0031 | 0.0035 |
| 01a29110-52f3-7ee0-8fed-f2e1917af337 | 54837 | 47236 | 0 | 388 | 55225 | 0.0029 | 0.0034 |
| 01a29110-8361-73f1-8f2e-a8c4ec2e6e0f | 56155 | 47606 | 0 | 1030 | 57185 | 0.0039 | 0.0066 |
| 01a29115-6f31-7281-85a1-7cbb39f90e1f | 170424 | 160583 | 0 | 1189 | 171613 | 0.0032 | 0.0086 |
| 01a29115-88af-77d3-9e8f-9dc8c74bd4fa | 175657 | 163103 | 0 | 1259 | 176916 | 0.0035 | 0.0087 |
| 01a29115-a2e0-7191-b34f-7da188466cac | 369016 | 337239 | 0 | 1861 | 370877 | 0.0075 | 0.0178 |
| 01a29172-422c-7cf0-9976-fcc8d524e093 | 3135672 | 3043282 | 0 | 37705 | 3173377 | 0.0585 | 0.2074 |
| 01a29172-644f-7e72-8311-5021e05791bc | 6166994 | 6047781 | 0 | 67542 | 6234536 | 0.1062 | 0.3665 |
| 01a29172-84f2-7e31-a35a-992a1c8cdb4b | 3159706 | 3078567 | 0 | 37807 | 3197513 | 0.0578 | 0.2083 |
| 01a2917d-cf7b-7b51-8e09-41655025f00f | 5472858 | 5365839 | 0 | 62335 | 5535193 | 0.0955 | 0.3363 |
| 01a2917e-0f7c-7972-bb7b-7d8ff8666731 | 2008329 | 1925276 | 0 | 40093 | 2048422 | 0.0476 | 0.2138 |
| 01a29186-a734-7ae1-a6a7-a50c21268a1c | 4742446 | 4637172 | 0 | 55816 | 4798262 | 0.0848 | 0.3054 |
| 01a2918c-65a0-77e1-b126-2b5550a0276e | 4846787 | 4739303 | 0 | 58042 | 4904829 | 0.0872 | 0.3105 |
| 01a29190-608f-73f0-ad04-a291619cbf38 | 57440 | 47618 | 0 | 552 | 57992 | 0.0036 | 0.0038 |
| 01a29190-abf4-73e3-a60e-5e6b4da1c96d | 56853 | 48163 | 0 | 592 | 57445 | 0.0034 | 0.0041 |
| 01a29190-fb71-7843-983e-f01132b0727c | 56999 | 48257 | 0 | 531 | 57530 | 0.0034 | 0.0038 |
| 01a29191-46ab-7b63-98cf-defd35b2962b | 56278 | 47998 | 0 | 324 | 56602 | 0.0030 | 0.0027 |
| 01a29191-82bd-7ad0-b8f2-3359e6447998 | 56532 | 47980 | 0 | 617 | 57149 | 0.0034 | 0.0041 |
| 01a29191-d1a1-7d31-9de1-8b0f089db3b9 | 57358 | 48412 | 0 | 578 | 57936 | 0.0035 | 0.0039 |
| 01a29192-2047-7763-b64b-a831208655e3 | 57296 | 48356 | 0 | 641 | 57937 | 0.0035 | 0.0043 |
| 01a29192-71a4-7341-88a7-6cac5500c717 | 56832 | 48241 | 0 | 392 | 57224 | 0.0032 | 0.0032 |
| 01a29192-b3e6-7302-8a19-eb89e5afb90c | 57337 | 48463 | 0 | 456 | 57793 | 0.0033 | 0.0036 |
| 01a29192-fc21-7982-8c29-b86f5a89c45e | 56658 | 48135 | 0 | 445 | 57103 | 0.0032 | 0.0033 |
| 01a29193-50aa-7f43-95b6-0860237d1b3e | 4004999 | 3918389 | 0 | 44363 | 4049362 | 0.0700 | 0.2410 |
| 01a29197-8981-7a32-9644-1204f4e221d3 | 3802780 | 3710897 | 0 | 47664 | 3850444 | 0.0701 | 0.2554 |
| 01a2919d-91ad-77e0-adaf-047da4bc0342 | 4933810 | 4828899 | 0 | 54844 | 4988654 | 0.0862 | 0.2971 |
| 01a291a0-a9c4-7e43-9188-56a89a609a9d | 4537322 | 4447242 | 0 | 36890 | 4574212 | 0.0719 | 0.2145 |
| 01a291a5-b646-7f42-afca-72dcc0c5a0d9 | 3753583 | 3671039 | 0 | 37878 | 3791461 | 0.0639 | 0.2146 |
| 01a291ac-948b-7ca2-9680-1f8a69c6b373 | 6413494 | 6292079 | 0 | 61460 | 6474954 | 0.1058 | 0.3519 |
| 01a291ae-002b-7331-9fa9-d70ed762cdc2 | 3678556 | 3592644 | 0 | 43128 | 3721684 | 0.0661 | 0.2335 |
| 01a291b1-a697-76c1-9086-62f97f84502c | 2668701 | 2591194 | 0 | 34363 | 2703064 | 0.0508 | 0.1887 |
| 01a291bc-2ab9-73f2-a039-7d9c826a9f1d | 110256 | 96586 | 0 | 1051 | 111307 | 0.0029 | 0.0078 |
| 01a291c0-1c14-7600-9064-bf8c1d71867d | 421483 | 395375 | 0 | 2041 | 423524 | 0.0076 | 0.0197 |
| 01a291c0-844a-7933-94fd-9a80869dd0b7 | 227451 | 215568 | 0 | 1283 | 228734 | 0.0040 | 0.0110 |
| 01a291c0-9e5b-7fc1-918b-7e0821ef7bba | 166176 | 150268 | 0 | 1242 | 167418 | 0.0037 | 0.0083 |
| 01a292ae-0ba0-70d1-859e-6673a06d67ea | 820926 | 778957 | 0 | 18759 | 839685 | 0.0214 | 0.1009 |
| 01a292ae-294b-7e13-ad74-78830520d5f2 | 917693 | 879414 | 0 | 18742 | 936435 | 0.0220 | 0.1011 |
| 01a292ae-49e3-76a2-9d4b-ae6b4a8f32ee | 975386 | 936040 | 0 | 20219 | 995605 | 0.0234 | 0.1095 |
| 01a292b3-b4e0-7c71-851d-c498e45c6771 | 1281026 | 1234202 | 0 | 26543 | 1307569 | 0.0303 | 0.1444 |
| 01a292b3-d994-74b1-9e9e-d95af1c8f247 | 990578 | 950154 | 0 | 21344 | 1011922 | 0.0242 | 0.1151 |
| 01a292c3-3e63-71b2-bcb9-fe17d400653d | 1223112 | 1176413 | 0 | 20180 | 1243292 | 0.0265 | 0.1093 |
| 01a292c3-619b-7420-bd30-24a3ec2e2ad2 | 1196982 | 1148578 | 0 | 21848 | 1218830 | 0.0273 | 0.1182 |
| 01a292c3-7d6c-7683-9585-35bfb53ab211 | 1958781 | 1898144 | 0 | 30743 | 1989524 | 0.0404 | 0.1644 |
| 01a292c9-596e-7c32-a4d2-69bfffa3171d | 1280487 | 1232309 | 0 | 21808 | 1302295 | 0.0280 | 0.1195 |
| 01a292c9-fa4c-7640-859e-48ccada84858 | 1274181 | 1222451 | 0 | 25285 | 1299466 | 0.0300 | 0.1378 |
| 01a292d8-ce44-77d3-8f04-d93c5b02050d | 1860138 | 1798791 | 0 | 31253 | 1891391 | 0.0397 | 0.1677 |
| 01a292d8-ead0-74b0-8e1b-479283df087a | 1142607 | 1095285 | 0 | 18831 | 1161438 | 0.0251 | 0.1042 |
| 01a292d9-072b-79e0-9123-50491725c03c | 1291108 | 1239420 | 0 | 23120 | 1314228 | 0.0291 | 0.1259 |
| 01a292de-be51-7722-8209-59730b3e5e58 | 1969421 | 1901756 | 0 | 37701 | 2007122 | 0.0446 | 0.2005 |
| 01a292e0-0c7f-7082-91fe-5f305b72ebe7 | 1433595 | 1378432 | 0 | 26112 | 1459707 | 0.0324 | 0.1397 |
| 01a292ec-e6af-7421-8039-05ad6dba5275 | 1160478 | 1088288 | 0 | 39906 | 1200384 | 0.0381 | 0.2086 |
| 01a292ed-032b-7a61-b732-c38c950604cd | 1749121 | 1694743 | 0 | 31229 | 1780350 | 0.0380 | 0.1662 |
| 01a292ed-1ce4-7430-a15e-9c9441665d00 | 1244149 | 1199198 | 0 | 22486 | 1266635 | 0.0277 | 0.1236 |
| 01a292f4-0534-7b23-846d-d7afe84cc760 | 1653841 | 1599767 | 0 | 29906 | 1683747 | 0.0364 | 0.1625 |
| 01a292f6-4000-7d72-9680-0684e97084eb | 1645895 | 1595116 | 0 | 26649 | 1672544 | 0.0344 | 0.1465 |
| 01a292fd-186a-7022-b338-1ace86cd2aa6 | 1097531 | 1052714 | 0 | 23675 | 1121206 | 0.0268 | 0.1267 |
| 01a292fd-3534-7603-8c80-0a1b669106d7 | 2216928 | 2156618 | 0 | 34168 | 2251096 | 0.0447 | 0.1848 |
| 01a292fe-7d99-7791-9916-43c67c7f0acc | 1023716 | 981396 | 0 | 21196 | 1044912 | 0.0246 | 0.1132 |
| 01a29304-2adb-7303-817d-e248774d5673 | 845152 | 808435 | 0 | 15825 | 860977 | 0.0197 | 0.0859 |
| 01a29304-d0ef-7af2-a1e3-c412ab1203f8 | 824739 | 786532 | 0 | 17627 | 842366 | 0.0205 | 0.0952 |
| 01a2930a-3506-7842-9e89-f760ccc36dba | 401052 | 376610 | 0 | 10748 | 411800 | 0.0116 | 0.0581 |
| 01a2930a-505f-7a42-ac1e-6c22f0163a23 | 561699 | 533356 | 0 | 14403 | 576102 | 0.0154 | 0.0779 |
| 01a2930a-6a8e-7800-a1cd-4359726679eb | 705531 | 670156 | 0 | 19168 | 724699 | 0.0198 | 0.1012 |
| 01a2930d-8c00-7101-a8ba-0949ef30d978 | 652672 | 622870 | 0 | 13967 | 666639 | 0.0162 | 0.0765 |
| 01a2930e-ba74-7570-b467-871e09323b43 | 790400 | 750608 | 0 | 21756 | 812156 | 0.0224 | 0.1169 |
| 01a29311-c607-79c3-b409-6a7a315dcf6b | 130581 | 121552 | 0 | 2784 | 133365 | 0.0035 | 0.0163 |
| 01a29311-e059-7a83-abc2-4016875daa4c | 131943 | 122501 | 0 | 3186 | 135129 | 0.0038 | 0.0184 |
| 01a29312-c7bb-7be1-9783-3d53b9778f99 | 109958 | 99718 | 0 | 4085 | 114043 | 0.0041 | 0.0221 |
| 01a29313-0623-7201-9e34-bdb45fdd9d1b | 90294 | 82414 | 0 | 3249 | 93543 | 0.0032 | 0.0179 |
| 01a29314-1bc0-7183-b69b-5f991e8049dc | 136665 | 126767 | 0 | 4886 | 141551 | 0.0047 | 0.0265 |
| 01a29315-cf19-7193-9061-6466dd3a1daf | 184057 | 172643 | 0 | 1120 | 185177 | 0.0034 | 0.0108 |
| 01a2931e-ca6c-7510-92cc-c4b33748c0db | 725815 | 691383 | 0 | 19759 | 745574 | 0.0202 | 0.1059 |
| 01a2931e-e89f-73f2-ba92-032dd595cc10 | 726637 | 692492 | 0 | 19717 | 746354 | 0.0202 | 0.1044 |
| 01a2931f-02ea-7623-a9b8-35bfa011bcf2 | 755330 | 716879 | 0 | 24089 | 779419 | 0.0231 | 0.1263 |
| 01a29324-b63b-7873-9da1-c1ef92b62304 | 673701 | 641293 | 0 | 18305 | 692006 | 0.0188 | 0.0973 |
| 01a29324-d016-7211-b6d4-d941ade86697 | 545005 | 515002 | 0 | 16375 | 561380 | 0.0163 | 0.0881 |
| 01a2932e-dfbf-72b2-b8f7-c4a345a5a257 | 952605 | 909500 | 0 | 25168 | 977773 | 0.0260 | 0.1329 |
| 01a2932e-f909-7893-be79-f294893acbfd | 1248818 | 1201850 | 0 | 27990 | 1276808 | 0.0307 | 0.1479 |
| 01a2932f-12d5-7f80-afce-990c1b53ecf5 | 901732 | 865186 | 0 | 18416 | 920148 | 0.0215 | 0.0994 |
| 01a29334-a46b-7393-9cc2-a879c95297a7 | 1025816 | 984252 | 0 | 22895 | 1048711 | 0.0254 | 0.1222 |
| 01a29336-474d-7021-8ade-54aa903ec6cb | 1006340 | 965744 | 0 | 22204 | 1028544 | 0.0248 | 0.1222 |
| 01a2933f-74e7-7261-9e30-def0cc16343e | 753525 | 719920 | 0 | 15234 | 768759 | 0.0182 | 0.0827 |
| 01a2933f-9014-7883-ad7d-c32d3c3ad708 | 1201905 | 1158167 | 0 | 24147 | 1226052 | 0.0280 | 0.1302 |
| 01a2933f-aa38-74f0-8fd0-a2abc5ac01f8 | 1086053 | 1048731 | 0 | 18078 | 1104131 | 0.0233 | 0.0992 |
| 01a29344-1b75-7fb3-89e3-83ce08a0a168 | 939331 | 897415 | 0 | 23901 | 963232 | 0.0251 | 0.1264 |
| 01a29345-380b-7c43-92f6-d38324fc4a54 | 910878 | 874048 | 0 | 18161 | 929039 | 0.0215 | 0.0980 |
| 01a2934a-bfc3-7732-bea0-853999a91518 | 1272459 | 1226358 | 0 | 23027 | 1295486 | 0.0284 | 0.1245 |
| 01a2934a-d911-7ae0-b1d1-95fefe6bb53a | 1370891 | 1319387 | 0 | 28662 | 1399553 | 0.0327 | 0.1528 |
| 01a2934b-26a6-7040-8eff-ea3e3ed5a460 | 1592675 | 1538629 | 0 | 27687 | 1620362 | 0.0346 | 0.1483 |
| 01a29351-b666-7b82-9c2e-a35514e26fc1 | 923664 | 885543 | 0 | 16035 | 939699 | 0.0207 | 0.0875 |
| 01a29353-59ca-76f1-b646-bc67bb2acc49 | 1030136 | 990266 | 0 | 17330 | 1047466 | 0.0226 | 0.0964 |
| 01a2935d-2cdd-7220-98ee-438235e77554 | 1092023 | 1050538 | 0 | 20596 | 1112619 | 0.0250 | 0.1111 |
| 01a2935d-46b0-7ac3-a883-1ed98906ff46 | 943832 | 906144 | 0 | 17346 | 961178 | 0.0215 | 0.0951 |
| 01a2935d-5f38-7641-a950-d667de2ddc02 | 890127 | 851389 | 0 | 18591 | 908718 | 0.0217 | 0.1023 |
| 01a29362-99af-78d0-9c88-3f9771b8a5b4 | 1043761 | 1005036 | 0 | 17733 | 1061494 | 0.0228 | 0.0961 |
| 01a29363-189d-7e20-9dcb-df624c5a2907 | 929347 | 891524 | 0 | 17359 | 946706 | 0.0214 | 0.0939 |
| 01a2936d-3d9e-7492-95a1-e14ff577cbdc | 743389 | 709183 | 0 | 18422 | 761811 | 0.0197 | 0.0980 |
| 01a2936d-5789-7e41-86fd-927041581a57 | 892667 | 854271 | 0 | 21864 | 914531 | 0.0233 | 0.1169 |
| 01a2936d-73e7-7e83-9589-e5bdbde688a8 | 621797 | 593259 | 0 | 12927 | 634724 | 0.0152 | 0.0721 |
| 01a29371-8ec2-7a22-b250-e629f6ed8eaf | 718204 | 684002 | 0 | 18289 | 736493 | 0.0194 | 0.0999 |
| 01a29372-bd2f-7d20-a40e-7a0b2d83500f | 699554 | 663025 | 0 | 21383 | 720937 | 0.0210 | 0.1132 |
| 01a29373-ddee-7f03-a8d0-4c54a8817f65 | 602611 | 568726 | 0 | 19866 | 622477 | 0.0190 | 0.1057 |
| 01a29377-2925-79c1-9d94-b727dccae13f | 486786 | 457046 | 0 | 15701 | 502487 | 0.0154 | 0.0830 |
| 01a29379-14bc-7ae1-9d51-d7b797d1f4b5 | 538037 | 507593 | 0 | 16518 | 554555 | 0.0164 | 0.0873 |
| 01a29379-c8e0-7852-9fb5-e9371b72f137 | 1057912 | 1014656 | 0 | 22209 | 1080121 | 0.0256 | 0.1178 |
| 01a2937b-d382-76a0-a0fd-70c27bc48295 | 1058572 | 1015912 | 0 | 21432 | 1080004 | 0.0251 | 0.1150 |
| 01a2937e-0c98-7a80-822b-d0bbd5b19db0 | 383754 | 362863 | 0 | 11257 | 395011 | 0.0113 | 0.0624 |
| 01a29380-6b99-7132-b615-1d3ef51e056c | 507476 | 481269 | 0 | 14582 | 522058 | 0.0147 | 0.0793 |
| 01a29381-9f7a-7b10-a73d-3695be8ce422 | 1148357 | 1105229 | 0 | 26739 | 1175096 | 0.0287 | 0.1468 |
| 01a29382-48ea-7d11-9e93-aaa4c542cd73 | 323818 | 302481 | 0 | 13475 | 337293 | 0.0119 | 0.0715 |
| 01a29385-1db9-75c1-87b8-6c55243a25dc | 499881 | 471863 | 0 | 17076 | 516957 | 0.0161 | 0.0917 |
| 01a29386-62ba-77d0-acf0-5c2dc20baf65 | 187874 | 173408 | 0 | 6003 | 193877 | 0.0062 | 0.0329 |
| 01a29388-4c48-72b1-8a76-e22d3d71c2c4 | 279808 | 261395 | 0 | 10717 | 290525 | 0.0098 | 0.0574 |
| 01a29389-cd56-7a81-9252-872607352ca9 | 91497 | 82748 | 0 | 4674 | 96171 | 0.0040 | 0.0249 |
| 01a2938a-43e3-7182-aabd-1787c9ef4e84 | 69369 | 61545 | 0 | 3686 | 73055 | 0.0032 | 0.0200 |
| 01a2938b-9cc3-7981-9914-a119715b34ec | 76092 | 68365 | 0 | 648 | 76740 | 0.0018 | 0.0045 |
| 01a286b4-8929-7f20-81e3-45cb5bfdf565 | 0 | 0 | 0 | 0 | 0 | 0.0000 | 59.7841 |
| Total (elapsed) | 7085001196 | 7011733098 | 0 | 15827790 | 7100828986 | 3839.0315 | 59.9965 |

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
| Frozen acceptance 1009fc2c07f · pinned API repeat and standard profile | 16016129 | 15764899 | 0 | 50298 | 16066427 | 10.3277 | 0.1362 |
| Frozen acceptance 1009fc2c07f · per-layer and end-to-end FP32 | 2432568 | 2411490 | 0 | 5468 | 2438036 | 1.3519 | 0.0141 |
| Frozen acceptance 1009fc2c07f · Layers 0–71 vs FP32 at T128 and T4096 | 8088005 | 8025953 | 0 | 17439 | 8105444 | 4.4044 | 0.0652 |
| Frozen acceptance 1009fc2c07f · Cold teacher distributions through the adapter | 4753095 | 4721527 | 0 | 9103 | 4762198 | 2.5053 | 0.0294 |
| Frozen acceptance 1009fc2c07f · Concurrent teachers with distractors | 2551677 | 2531470 | 0 | 8172 | 2559849 | 1.5011 | 0.0302 |
| Frozen acceptance 1009fc2c07f · Streaming, tools and schema validation | 3714720 | 3693561 | 0 | 7002 | 3721722 | 1.9268 | 0.0355 |
| Frozen acceptance 1009fc2c07f · Exact expert unions for the prompt floors | 2751393 | 2741038 | 0 | 4163 | 2755556 | 1.3458 | 0.0237 |
| Frozen acceptance 1009fc2c07f · HTTP throughput and TTFT | 2802354 | 2785573 | 0 | 7243 | 2809597 | 1.5382 | 0.0560 |
| Frozen acceptance 1009fc2c07f · Repeat HTTP sweep with token IDs | 1971884 | 1956573 | 0 | 2846 | 1974730 | 1.0190 | 0.0532 |
| Frozen acceptance 1009fc2c07f · Short, long and agent FP32 at the HTTP sampler | 5033380 | 5008924 | 0 | 4771 | 5038151 | 2.3901 | 0.0736 |
| Correct HTTP teacher replay across idle scheduler steps | 6751092 | 6725445 | 0 | 8925 | 6760017 | 3.2524 | 0.1436 |
| Frozen acceptance 0c76c7defee · Pinned API suite repeat | 4180379 | 4168158 | 0 | 3516 | 4183895 | 1.9057 | 0.1189 |
| Frozen acceptance 0c76c7defee · Layers 0–71 vs FP32 at T128 and T4096 | 3201857 | 3190794 | 0 | 3148 | 3205005 | 1.4907 | 0.0647 |
| Frozen acceptance 0c76c7defee · Cold teacher distributions through the adapter | 1020720 | 804453 | 0 | 705 | 1021425 | 2.0801 | 0.0308 |
| Frozen acceptance 0c76c7defee · Concurrent teachers with distractors | 1999607 | 1993157 | 0 | 1684 | 2001291 | 0.9162 | 0.0342 |
| Frozen acceptance 0c76c7defee · Streaming, tools and schema validation | 1041958 | 1040344 | 0 | 878 | 1042836 | 0.4642 | 0.0336 |
| Frozen acceptance 0c76c7defee · Exact expert unions for the prompt floors | 226131 | 225626 | 0 | 198 | 226329 | 0.1022 | 0.0187 |
| Frozen acceptance 0c76c7defee · HTTP throughput and TTFT | 820005 | 818596 | 0 | 447 | 820452 | 0.3566 | 0.0564 |
| Frozen acceptance 0c76c7defee · Repeat HTTP sweep with token IDs | 455778 | 454211 | 0 | 857 | 456635 | 0.2285 | 0.0563 |
| Frozen acceptance 0c76c7defee · Short, long and agent FP32 at the HTTP sampler | 1023934 | 1021522 | 0 | 759 | 1024693 | 0.4583 | 0.0370 |
| Frozen acceptance 0c76c7defee · Prompt matmul utilization and stage timings | 1393675 | 1388378 | 0 | 1598 | 1395273 | 0.6616 | 0.0205 |
| Frozen acceptance 0c76c7defee · B1 decode floors and stage timings | 834104 | 832648 | 0 | 371 | 834475 | 0.3595 | 0.0313 |
| Frozen acceptance 0c76c7defee · B16 decode floors and stage timings | 2099268 | 2091291 | 0 | 2862 | 2102130 | 1.0148 | 0.0415 |
| Frozen acceptance 0c76c7defee · B2 gap accounting for evals | 1443421 | 1436430 | 0 | 1737 | 1445158 | 0.7000 | 0.0258 |
| Frozen acceptance 0c76c7defee · B4 gap accounting for evals | 0 | 0 | 0 | 0 | 0 | 0.0000 | 0.0251 |
| Frozen acceptance 0c76c7defee · B8 gap accounting for evals | 0 | 0 | 0 | 0 | 0 | 0.0000 | 0.0216 |
| Frozen acceptance 0c76c7defee · Million profile per-layer goldens | 578643 | 554928 | 0 | 731 | 579374 | 0.4409 | 0.0363 |
| Frozen acceptance 0c76c7defee · Million profile teacher distributions | 215547 | 202399 | 0 | 814 | 216361 | 0.2187 | 0.0263 |
| Frozen acceptance 0c76c7defee · Decode timing at 1,048,576 | 0 | 0 | 0 | 0 | 0 | 0.0000 | 0.0274 |
| Frozen acceptance 0c76c7defee · Prefill timing at 1,048,576 | 807916 | 782109 | 0 | 3713 | 811629 | 0.6678 | 0.1194 |
| Frozen acceptance 0c76c7defee · HTTP at maximum prompt length | 269345 | 267221 | 0 | 622 | 269967 | 0.1488 | 0.0725 |
| Frozen acceptance 0c76c7defee · FP32 teacher and GDP state at one million | 208196 | 205815 | 0 | 387 | 208583 | 0.1169 | 0.0659 |
| Frozen acceptance 0c76c7defee · HTTP FP32 at one million | 288377 | 285504 | 0 | 550 | 288927 | 0.1592 | 0.0834 |
| Frozen acceptance 0c76c7defee · Conversation · FP32 and five restored turns | 374195 | 371720 | 0 | 734 | 374929 | 0.1978 | 0.0421 |
| Frozen acceptance 0c76c7defee · Conversation · HTTP FP32 | 0 | 0 | 0 | 0 | 0 | 0.0000 | 0.0336 |
| Frozen acceptance 0c76c7defee · Conversation · six teacher controls | 0 | 0 | 0 | 0 | 0 | 0.0000 | 0.0311 |
| Frozen acceptance 0c76c7defee · Conversation · prefix turnover | 649478 | 638242 | 0 | 1659 | 651137 | 0.4115 | 0.0701 |
| Frozen acceptance 0c76c7defee · Conversation · requests trajectory against cold ingress | 0 | 0 | 0 | 0 | 0 | 0.0000 | 0.0421 |
| Frozen acceptance 0c76c7defee · Conversation · HTTP recorded turn distributions | 87746 | 87152 | 0 | 52 | 87798 | 0.0417 | 0.0335 |
| Frozen acceptance 0c76c7defee · Conversation · staggered concurrency | 644005 | 635419 | 0 | 1593 | 645598 | 0.3866 | 0.1234 |
| Frozen acceptance 0c76c7defee · Extended · FP32 and five restored turns | 941161 | 920933 | 0 | 1301 | 942462 | 0.5822 | 0.0283 |
| Correct incompatible extended attention relay | 857131 | 849637 | 0 | 1489 | 858620 | 0.4594 | 0.0150 |
| Extended profile warmup and FP32 on af075bfdaa0 | 1609743 | 1603581 | 0 | 1571 | 1611314 | 0.7536 | 0.0505 |
| Frozen acceptance 3ec97591e25 · Pinned API suite repeat | 1263332 | 1255868 | 0 | 2471 | 1265803 | 0.6609 | 0.0900 |
| Frozen acceptance 3ec97591e25 · Extended · FP32 and five restored turns | 288593 | 287983 | 0 | 512 | 289105 | 0.1406 | 0.0419 |
| Frozen acceptance 3ec97591e25 · Extended · six teacher controls | 145003 | 144510 | 0 | 128 | 145131 | 0.0669 | 0.0355 |
| Frozen acceptance 3ec97591e25 · Extended · prefix turnover | 882777 | 877705 | 0 | 1298 | 884075 | 0.4436 | 0.0653 |
| Frozen acceptance 3ec97591e25 · Extended · requests trajectory against cold ingress | 0 | 0 | 0 | 0 | 0 | 0.0000 | 0.0420 |
| Frozen acceptance 3ec97591e25 · Extended · HTTP recorded turn distributions | 301773 | 300784 | 0 | 229 | 302002 | 0.1374 | 0.0315 |
| Frozen acceptance 3ec97591e25 · Extended · staggered concurrency | 303873 | 302767 | 0 | 225 | 304098 | 0.1390 | 0.1280 |
| Frozen acceptance 3ec97591e25 · Extended agent horizon FP32 | 0 | 0 | 0 | 0 | 0 | 0.0000 | 0.0588 |
| Frozen acceptance 3ec97591e25 · Extended agent tail agreement | 0 | 0 | 0 | 0 | 0 | 0.0000 | 0.0476 |
| Frozen acceptance 3ec97591e25 · Extended · HTTP FP32 | 613063 | 611097 | 0 | 396 | 613459 | 0.2760 | 0.0446 |
| Frozen acceptance 3ec97591e25 · Layers 0–71 vs FP32 at T128 and T4096 | 465847 | 464236 | 0 | 630 | 466477 | 0.2238 | 0.0420 |
| Frozen acceptance 3ec97591e25 · Cold teacher distributions through the adapter | 0 | 0 | 0 | 0 | 0 | 0.0000 | 0.0168 |
| Frozen acceptance 3ec97591e25 · Concurrent teachers with distractors | 0 | 0 | 0 | 0 | 0 | 0.0000 | 0.0252 |
| Frozen acceptance 3ec97591e25 · Streaming, tools and schema validation | 0 | 0 | 0 | 0 | 0 | 0.0000 | 0.0225 |
| Frozen acceptance 3ec97591e25 · Exact expert unions for the prompt floors | 1268381 | 1263509 | 0 | 1459 | 1269840 | 0.6027 | 0.0197 |
| Frozen acceptance 3ec97591e25 · HTTP throughput and TTFT | 0 | 0 | 0 | 0 | 0 | 0.0000 | 0.0504 |
| Frozen acceptance 3ec97591e25 · Repeat HTTP sweep with token IDs | 0 | 0 | 0 | 0 | 0 | 0.0000 | 0.0505 |
| Frozen acceptance 3ec97591e25 · Short, long and agent FP32 at the HTTP sampler | 160994 | 160541 | 0 | 50 | 161044 | 0.0698 | 0.0337 |
| Frozen acceptance 3ec97591e25 · Prompt matmul utilization and stage timings | 487068 | 484901 | 0 | 723 | 487791 | 0.2402 | 0.0167 |
| Frozen acceptance 3ec97591e25 · B1 decode floors and stage timings | 0 | 0 | 0 | 0 | 0 | 0.0000 | 0.0335 |
| Frozen acceptance 3ec97591e25 · B16 decode floors and stage timings | 0 | 0 | 0 | 0 | 0 | 0.0000 | 0.0336 |
| Frozen acceptance 3ec97591e25 · B2 gap accounting for evals | 0 | 0 | 0 | 0 | 0 | 0.0000 | 0.0252 |
| Frozen acceptance 3ec97591e25 · B4 gap accounting for evals | 0 | 0 | 0 | 0 | 0 | 0.0000 | 0.0240 |
| Frozen acceptance 3ec97591e25 · B8 gap accounting for evals | 327782 | 326856 | 0 | 264 | 328046 | 0.1487 | 0.0246 |
| Frozen acceptance 3ec97591e25 · Million profile per-layer goldens | 165388 | 164069 | 0 | 785 | 166173 | 0.1076 | 0.0272 |
| Frozen acceptance 3ec97591e25 · Million profile teacher distributions | 0 | 0 | 0 | 0 | 0 | 0.0000 | 0.0251 |
| Frozen acceptance 3ec97591e25 · Decode timing at 1,048,576 | 0 | 0 | 0 | 0 | 0 | 0.0000 | 0.0251 |
| Frozen acceptance 3ec97591e25 · Prefill timing at 1,048,576 | 0 | 0 | 0 | 0 | 0 | 0.0000 | 0.1144 |
| Frozen acceptance 3ec97591e25 · HTTP at maximum prompt length | 500475 | 498460 | 0 | 823 | 501298 | 0.2484 | 0.0702 |
| Frozen acceptance 3ec97591e25 · FP32 teacher and GDP state at one million | 0 | 0 | 0 | 0 | 0 | 0.0000 | 0.0671 |
| Frozen acceptance 3ec97591e25 · HTTP FP32 at one million | 168065 | 167391 | 0 | 132 | 168197 | 0.0776 | 0.0816 |
| Frozen acceptance 3ec97591e25 · Conversation · FP32 and five restored turns | 507315 | 505663 | 0 | 592 | 507907 | 0.2392 | 0.0440 |
| Frozen acceptance 3ec97591e25 · Conversation · HTTP FP32 | 0 | 0 | 0 | 0 | 0 | 0.0000 | 0.0250 |
| Frozen acceptance 3ec97591e25 · Conversation · six teacher controls | 0 | 0 | 0 | 0 | 0 | 0.0000 | 0.0419 |
| Frozen acceptance 3ec97591e25 · Conversation · prefix turnover | 0 | 0 | 0 | 0 | 0 | 0.0000 | 0.0668 |
| Frozen acceptance 3ec97591e25 · Conversation · requests trajectory against cold ingress | 0 | 0 | 0 | 0 | 0 | 0.0000 | 0.0419 |
| Frozen acceptance 3ec97591e25 · Conversation · HTTP recorded turn distributions | 170163 | 169705 | 0 | 170 | 170333 | 0.0783 | 0.0277 |
| Frozen acceptance 3ec97591e25 · Conversation · staggered concurrency | 2684378 | 2669541 | 0 | 2778 | 2687156 | 1.2976 | 0.1312 |
| Frozen acceptance 3ec97591e25 · GPQA-10 | 557393 | 555859 | 0 | 623 | 558016 | 0.2595 | 0.1583 |
| Frozen acceptance 3ec97591e25 · SWE short | 1517273 | 1511703 | 0 | 1255 | 1518528 | 0.6994 | 0.1266 |
| Frozen acceptance 3ec97591e25 · GPQA Diamond 198 | 2575785 | 2565616 | 0 | 3107 | 2578892 | 1.2319 | 1.2300 |
| Frozen acceptance 3ec97591e25 · SWE Verified 100 | 11227393 | 11092116 | 0 | 19340 | 11246733 | 5.5697 | 1.3645 |
| Frozen SWE-100 verification and GPQA numerical replay | 1600985 | 1551568 | 0 | 6613 | 1607598 | 1.0042 | 0.0745 |
| AA-Omniscience 300 on 3ec97591e25 and SWE-100 verifier audit | 2991363 | 2949499 | 0 | 10045 | 3001408 | 1.6088 | 0.2518 |
| AA-Omniscience 300 on the accepted build with blind grading | 205633 | 202545 | 0 | 221 | 205854 | 0.1146 | 0.2333 |
| SWE-Atlas 70 trial 1 and blind AA-Omniscience grading | 13718946 | 13499221 | 0 | 34876 | 13753822 | 6.5208 | 1.7978 |
| Omniscience numerical comparison and SWE-Atlas grading | 4797677 | 4677127 | 0 | 51343 | 4849020 | 1.3858 | 0.0986 |
| AA-Omniscience system role on 3ec97591e25 and SWE-Atlas votes | 20540823 | 20136591 | 0 | 210283 | 20751106 | 1.9142 | 0.3913 |
| Terminal-Bench 4.1 on 21 qualified tasks with Atlas votes and Omniscience grades | 72413063 | 71184352 | 0 | 505759 | 72918822 | 13.7423 | 4.8941 |
| SWE-Atlas trial 2, blinded votes and Terminal-Bench accounting | 45557266 | 44125917 | 0 | 701827 | 46259093 | 6.0463 | 2.1840 |
| SWE-Atlas trial 3 and final audit of three attempts on the frozen build | 62043593 | 60468831 | 0 | 806281 | 62849874 | 13.5423 | 2.0753 |
| QB2 replay of the Atlas loop and final checks on 210 attempts | 4548789 | 4491895 | 0 | 32222 | 4581011 | 1.6461 | 0.0572 |
| Final Atlas votes and malformed tool call comparison with FP32 | 5859932 | 5759525 | 0 | 51324 | 5911256 | 1.9891 | 0.0928 |
| Check higher precision on the two Atlas anomalies and six fixed teachers | 4420770 | 4401683 | 0 | 4763 | 4425533 | 2.0921 | 0.0482 |
| Combined FP32 prompt storage and GDP precision check against all eight teachers | 3486434 | 3476793 | 0 | 4310 | 3490744 | 1.6402 | 0.0618 |
| Final release audit, report and cost reconciliation | 3432226 | 3414262 | 0 | 2664 | 3434890 | 1.6160 | 0.0368 |
| Verify and correct checkpoint manifest | 39453 | 38079 | 0 | 367 | 39820 | 0.0409 | 0.0056 |
| Total (elapsed) | 7085001196 | 7011733098 | 0 | 15827790 | 7100828986 | 3839.0315 | 59.9965 |
<!-- cost-end -->
