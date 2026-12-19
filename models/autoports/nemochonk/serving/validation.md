# Logged server checks and reporting

All times UTC on 2026-12-18. The device owner ran the server jobs through
the snapshot queue. CPU checks use the pinned environment and avoid device
discovery. These are diagnostic results, separate from the eval scores.

| Work | Estimated agent hours | Actual agent hours |
| --- | ---: | ---: |
| Multi-user prompt snapshots and HTTP checks | 0.3 | 0.12 |
| Streaming sweep and logged eval launcher | 0.25 | 0.10 |
| Short SWE environment and image checks | 0.25 | 0.06 plus background builds |
| API parameter suite and Mistral compatibility | 0.25 | 0.11 |
| Served-speed accounting and CPU tests | 0.15 | 0.06 |
| Concurrent long requests and trajectory replay | 0.14 | 0.06 |
| Restored-session teacher comparison | 0.26 | 0.05 |
| API renderer defaults and CPU check | 0.09 | 0.06 |

## Correctness checks

At 315204842d concurrent sampled output diverged from solo at token 6.
B16 output matched the compact GDP B1 path at 128/128 positions and
differed from the original B1 path at 128/128. Using compact GDP throughout
gave matching solo and concurrent streams at cb880ed495. Four clients
covered simultaneous and staggered greedy and seeded min-p generation.
All five FP32 first-token comparisons passed. Of 137 decode calls, 22
used host sampling, 98 reused device state and five only updated pages.
Two prefill rows resumed after a nonzero number of prompt tokens.
This short probe does not establish stability on long agent sessions.

The first chat request at 52448ca894 failed with HTTP 400. vLLM 0.32.0
omits the mandatory force_tool_names argument of the installed
mistral-common. The launcher's in-process bridge adapts the signature
and skips the implicit Lark grammar for plain text and non-strict auto
tools. Explicit schemas, regex, grammars, named and required choices,
strict functions and restrictions on parallel tools keep their parser
path. No installed package or underlying tokenizer is changed.

At e0ee886e95 the max-effort stream worked, but the plain probe requested
unsupported effort none. The checkpoint's Tekken V15 config accepts low,
high and max. The checkpoint defaults to high. Since bab05844a4, all
launches use low as vLLM's default for omitted values. Explicit request
values take precedence, including max on GPQA and SWE.

At a64c5c42ad the server returned a correct streamed answer to 23 × 37,
with reasoning separated from the answer, 171 nonempty chunks and a
byte-identical recording. The native bash tool generated a nine-character
ID and parsed arguments. JSON Schema returned exactly the requested code.

| Request | Host sampling calls | Decode calls |
| --- | ---: | ---: |
| Max, card sampling | 0 | 189 |
| Low, plain greedy | 0 | 23 |
| Low, automatic tool selection | 0 | 25 |
| Low, strict JSON schema | 110 | 110 |

## CPU reproduction

Run in the tt-metal checkout. The tokenizer probe disables the plugin and
blocks device API imports before loading vLLM. The final command reads
checkpoint headers and prints parameter counts, ceilings and floor bounds.

```sh
python -B -m models.autoports.nemochonk.serving.check_chat
python -B -m unittest models.autoports.nemochonk.serving.test_sweep models.autoports.nemochonk.serving.test_grading
python -B -m models.autoports.nemochonk.serving.grading
```

The six sweep and grading tests passed. The pinned parser accepted all
explicit constraints, and max-effort prompts encoded identically before
and after installing the bridge, both with and without tools.

For a measured run add `--input /path/to/sweep.jsonl`. Each JSON line
contains one group of repeated measurements. Only one user with a warm
server, 128 input and 128 output tokens gets a tier. For exact short-prompt
DRAM accounting add `--routes /path/to/routes.pt`, a tensor containing
the actual prefill selections shaped [repeats, prompt length, 28, 10].
An expert is counted once per layer touched by that prompt. The maximum
of the FPU and DRAM times is taken separately per repeat. One B1 decode
DRAM step is then added. Without routes the helper prints the lower and
maximum-union bounds. The exact TTFT floor is reported only when a real
route union is available or FPU time dominates the full expert read.
The model in floors.py assumes BFP8_B routed weights, BF16 cache, HiFi4
and 110 cores at 1.35 GHz. Check those assumptions on the final stack.

The pinned text checkpoint contains 95,192,439,007 parameters after
unpacking MXFP4. This excludes encoder, MTP and quantization scales.
The 10 out of 512 active experts per layer give 6,759,733,471 active
parameters including the embedding table. Reading only the selected
embedding row gives 5,954,430,175 parameters read per B1 step. The
tt-inference-server convention uses 2 bytes each over 4 × 560 GB/s for
188.0952 tokens/s and one complete weight read for 84.99325 ms TTFT.
FUNCTIONAL requires at least 18.8095 tokens/s and at most 849.9325 ms.
COMPLETE requires at least 94.0476 tokens/s and at most 169.9865 ms.
Tier checks use unrounded values. The physical DRAM floor uses each
chip's actual placement and 512 GB/s separately.

## API suite

The dedicated Python 3.12 environment uses pytest 9.2.0, pytest-asyncio
1.5.0, requests 2.34.2 and PyJWT 2.15.1. Install these under api-venv
next to a tt-inference-server checkout pinned at
560d03fc50f80b6ddbe7870872edc37c89c18bbf in eval/_local. The following
collected all 22 tests without starting a server.

```sh
local_dir="$PWD/models/autoports/nemochonk/eval/_local"
python -B -m models.autoports.nemochonk.serving.check_api "$local_dir" --collect
```

For live tests queue serving.check_api with that absolute directory and
the selected server flags, omitting --collect. Check the per-test report
parameter_report_vllm_chat_completions.json against replies/*.body and
server.json. This model offers no reasoning disable option. Inspect
truncated responses that spent the entire cap on reasoning. Keep every
failure in the report and include a direct test of the same parameter.

At e5a57cea66 all 22 tests returned HTTP 400 before inference. The
suite's optional --chat-template-kwargs sets a request field that the
pinned Mistral validator rejects. Launches since bab05844a4 omit that
option and use vLLM's server-wide --default-chat-template-kwargs with
reasoning_effort set to low. The CPU check_stack validates the native
request model before rendering. Omitted, low, high and max produced
effort IDs 2358, 2358, 34037 and 5332, preserving the original request.
The pinned suite, assertions, caps and prompts are unchanged.

At 8d4e26a0c2 the engine reached B16. Seven tests passed before a
delayed release of a request that had left the active rows invalidated
the remaining B15 decode. ce6b97fbfb clears residency only if a released
lane still participates in the live trace, with a regression test for
release after compaction. The original stop test for "Stop" also failed.
Its reply chatcmpl-9c582c843028f87a stopped at that string while quoting
the prompt in reasoning. It reported 15 reasoning tokens, null content,
finish_reason stop and stop_reason Stop. The test assumes content is
iterable. --diagnostics now runs paired seeded stop and no-stop probes
for failed stop checks. Keep their results separate from the suite.

## SWE smoke

The separate SWE Python 3.12 environment used the pins in
eval/requirements-swe.txt, including mini-SWE-agent 2.4.6 and SWE-bench
4.1.0. The agent dataset exposed only instance ID, problem and image
name. Docker started with no matching local images. The stock builder
made sweb.eval.x86_64.psf__requests-1142:nemochonk-swebench-4.1.0.
In a separate smoke-only output directory, the verifier applied an
unrelated text-file patch and completed the instance in 18.79 s. The five
graded PASS_TO_PASS tests passed, and the lone FAIL_TO_PASS test stayed
unresolved as expected. Twenty-one ungraded historical tests produced a
strict keyword error. No environment changes were made to suppress them.
No agent score is implied.

The second smoke image was
sweb.eval.x86_64.pydata__xarray-3993:nemochonk-swebench-4.1.0. Its stock
environment solver took about 24 minutes. With the same unrelated patch,
verification completed in 126.97 s. 2,394 of 2,398 PASS_TO_PASS tests passed.
Four integration tests failed along with both FAIL_TO_PASS targets. Both
images completed verification without harness errors or leftover containers.
These smoke outputs are isolated from agent outputs.

The pinned 100-task set spans 45 repository/version pairs and 26 environment
hashes. The short pair and long set contain 101 distinct tasks. The first ten
long tasks need six environment hashes. Preparation uses two concurrent
builders with ten tasks per group, checks for existing tags, skips cached
instances, and pauses on pressure. Limits are 512 GiB free disk, 64 GiB
available RAM and one-minute load below 15 on the 16-CPU host. Use the
stock bridge network and per-instance cleanup. Keep images needed by the
verifier. No daemon changes or global pruning. Only image preparation runs
during other evals. Agent execution and verification remain separate phases.

At the initial B4 rate of 23.38 ms/token, 16,384 tokens need 383 s before
prompt ingestion or tool overhead. This exceeds the previous 300 s request
timeout. The pinned recipe now uses 1,800 s for a model call, two attempts,
250 agent steps and two hours per container. A CPU replay of the native
bash reply at a64c5c42ad through mini-SWE-agent, LiteLLM and the pinned
Max-effort text tokenizer preserved all preceding prompt tokens over four
requests. Synthetic observations represented a working directory. The
successive prompt lengths were 230, 276, 322 and 368. Their first three
complete page prefixes permit reuse of 224, 256 and 320 tokens. This
checks message serialization only.

## Decode overlap and accounting

The 83fc3e5821 warm 128/128 server averaged 14.5452 ms per B1 token and
107.783 ms TTFT. At 68.75 tokens/s this reached 36.55% of the serving
ceiling, with TTFT 1.268 times its ideal, meeting FUNCTIONAL and missing
COMPLETE by 25.30 tokens/s. The 5.625 ms decode DRAM floor covers 38.67%
of the measured step. The plugin selected device sampling but suppressed
overlap on min-p. Commit d39826882d0080d6c3047aca30a39b5bdfdbd461 adds
the capability opt-in to that overlap decision. All 158 targeted host
tests passed. The eight-client job at 7c82de9349 recorded the 64th overlap
in the updated async_decode.py. A short B1 diagnostic averaged 12.334 ms
over 16 steady intervals. Re-run the full warm sweep before using this as
a tier measurement.

The plugin already compacts finished requests and selects the smallest
advertised bucket. With buckets 1, 4, 8, 16 the first GPQA-10 spent about
247 s with two requests in flight using B4. The B2 layer and endpoint
sum at short positions is 13.88 ms before gaps. A 3–5 ms gain over
approximately 11,700 two-user steps would save 35–58 s on that tail.
The adapter now advertises B2 for all capacities of at least two. Record
the trace arena allocation after each bucket and measure before treating
this projection as an improvement.

Run from the checkout, with the job directory containing steps.jsonl.
The optional benchmark argument accepts tt.bench output.log or a CSV
with columns mode,batch,context,step_ms. Repeat it for distinct points.
Use matching kernel versions, sampling and cache layouts.

```sh
python -B -m models.autoports.nemochonk.serving.analyze "$job" --bench "$benchmark/output.log"
```

- The sidecar clock records each reply once at close. Unioning these
  intervals estimates time with any HTTP request in flight. Wall time
  outside this union includes startup, tool commands and client overhead.
  Worker seconds outside recorded calls also include unused capacity and
  retries. For older logs, filenames give start times and unmodified file
  timestamps approximate completion. The analysis excludes the probe.
- Only adjacent decode submissions with a stable bucket and sampling path
  contribute to the steady rate, after omitting the first two intervals.
  Bucket changes, prefill boundaries and possible agent idle gaps stay
  separate. Compare the measured interval with the nearest supplied
  context at equal physical batch and mode, using feedback for device
  sampling and forward for host sampling. A gap includes routing, padding
  and workload differences. It can be negative. Missing matches stay null.
  The trace call duration measures host submission time.
- Context bins use the maximum active position. Old logs reconstruct
  approximate positions from completed prompt lengths, reply lifetimes
  and decode counts. Occupancy zero denotes unknown. Direct active-row
  telemetry gives actual padding on newer logs. Useful row fraction uses
  completion tokens after the first over physical slots. Discarded
  speculative rows and padding both reduce it.
- Prefill call time includes submission and waiting on the final logits.
  Non-final calls can return early. The prefill wall fraction therefore
  approximates device time. Excess prefill compares submitted rows with
  prompt usage less reported cached tokens. The Prometheus latency
  histograms give disjoint counts indexed by upper bounds in seconds.
  GPQA also has per-request client TTFT and per-user decode rates. The
  non-streaming SWE client only reports whole-request wall time.
- The streaming counters retain bounded step statistics even on long
  jobs. Treat incomplete runs as provisional until summary metrics exist.

Estimated 0.24 agent h for analysis and 0.08 h for B2 capture and
telemetry. Actual about 0.10 and 0.03 h through the 24 CPU tests.

## GPQA and agent reply checks

Run `python -B -m models.autoports.nemochonk.serving.scan "$job"` on the
same directory. The scan ignores the arithmetic probe, joins captures by
ID and flags malformed replies, usage mismatches and missing client or
trajectory records. A uniquely identifiable task in the first user
message can recover a dropped turn. Inspect flagged retrieval calls by
index in the original response and trajectory. A retrieval candidate,
output cap or repeated passage alone establishes no verdict.

Review repetition when three non-overlapping copies of the same sequence
of 24 words fall within 512 words. An initial 16-word check flagged a
correct GPQA response where just 77 of 8,635 16-word sequences repeated.
The longest recurring phrases were separated by over a thousand words.
The 24-word local rule and existing repeated-line check avoid treating
such isolated restatements as a loop. The logged native bash tool response
passed. Mocked cases exercised a capped, dropped tool turn, a retrieval
command, a clipped stream, a bad response and anomalous text. Estimated
0.12 agent h, actual about 0.06 h for the scanner and tests.

At 4dfed3107f the eight-user GPQA-10 regression matched all ten response
IDs and token counts with zero scan flags. Ten correct, Wilson 95% interval
72.25–100%. Three easy undergraduate, three hard undergraduate and four
hard graduate answers all correct. There is no corresponding card score.

The run used 1,916 prompt and 137,028 generated tokens with no excess
prefill, prefix reuse, preemption or host sampling. The 1,097.23 s client
wall included 1.861 s in synchronous prefill calls. Mean TTFT measured
at the client was 2.324 s, including streaming to the first nonempty text
or reasoning chunk. The corresponding server counter mean was 1.750 s.
Aggregate throughput was 124.89 tokens/s and mean client throughput after
the first token was 38.21 tokens/s per user. Of 178,901 physical decode
slots, 137,018 delivered useful tokens after the first, or 76.59%.
Server steps spent about 415 s with a single request and 247 s with two.
This was the run before enabling the two-user bucket.

| Bucket | Decode calls | Steady intervals | Mean interval ms |
| ---: | ---: | ---: | ---: |
| 1 | 32,753 | 32,747 | 12.6724 |
| 4 | 22,173 | 22,163 | 20.9828 |
| 8 | 7,182 | 7,157 | 29.7025 |

Compare only against compatible feedback traces using the same kernels
and layout. The initial B1 32K benchmark predates these kernels.

## Replay and restore checks

Queue `serving.check_long "$long_32768" --cache "$cache"` for simultaneous
and staggered requests, solo baselines, two completions above 10,000
tokens and a 30,771-token ragged session. For a short setup check use
`serving.check_long "$short" --cache "$cache" --users 8 --context 4096
--long-prompt 383 --long-output 64 --session-output 16 --stagger-ms 5`.
The CPU scheduler tests cover 8, 10 and 16 users. Pass --compare with
an accepted job directory to check exact completion IDs across builds.

Short SWE runs enable local --log-token-ids. The native nonstreaming
chat handler retained the original token IDs in a CPU probe while the
external response stayed unchanged. Use --load-log with that job,
--task-id and optionally --replay-only on serving.check_long. This
replays exact prompts and lengths with greedy completions to compare
each turn's restored and cold execution.

For fixed teacher IDs, queue `serving.accuracy "$short" --session --limit
64 --capacity 4 --context 4096 --chunk 128 --cache "$cache"`. For a
trajectory, use `serving.accuracy --session --load-log "$swe_job"
--task-id psf__requests-1142 --turn-count 3 --limit 128 --capacity 4
--context 131072 --kv-tokens 524288 --chunk 2048 --cache "$cache"`.
--compare accepts the saved teacher directory. Every cold and restored
logit row is checked bitwise, including the last prompt row that predicts
the first completion token. The score mask excludes tool observations.

## Memory at 1,048,576 tokens

The 1797565047-2ac0347ef7 benchmark with a 128 MB trace arena reported
896,381,312 free bytes per bank after loading weights. Including one
guard page per 16 slots, the full server pool needs 1,049,088 token
positions. Compressed KV and BF16 index keys take 6,400 bytes/position
across eight layers, or 6,714,163,200 bytes per chip. Another 15 live
recurrent states add 106,536,960 bytes. That leaves an estimated
350,350,336 bytes before workspace and fragmentation. The API run at
e5a57cea66 used 26,583,040 trace bytes after capturing through B16 with
128-token prompt chunks. A 64 MB trace reservation would leave about
395 MiB before workspace. Check the per-bucket trace and DRAM counters
and largest contiguous allocation before inferring a supported capacity.
Prefix snapshots stay disabled for this pool.

The native vLLM parser and plugin admitted 1,048,576 as both maximum
context and pool target with 16 users, 32-token blocks and 2,048-token
scheduler chunks. CPU orchestration coverage uses 512 consecutive chunks
through the adapter, 32,768 randomly assigned pages, then two device-style
feedback steps with a 64-bit seed. Every cached ID matches and block 0
stays unused. The next step is rejected for both resident and reloaded
input. This exercises orchestration with a CPU backend. Device decode at
that position measured 13.5868 ms with feedback at B1 in job
1797565822-bab05844a4. It used a seeded cache, so sustained cold prefill
still requires its own measurement.

## Independent API diagnostics

Estimated 0.12 agent hours, actual 0.07 including CPU tests. Queue
`serving.api_diagnostics "$api_job" --cache "$cache" --users 16
--context 4096 --chunk 128`. Omit the job to run just the controlled
penalty checks. The optional --effort high supplies checkpoint-native
high reasoning only to diagnostic requests that omitted it. Otherwise
the server defaults apply. Short limits on replays increase to --cap
(default 1,024). Absent limits, higher original limits and every explicit
reasoning setting are preserved. Results in full-cap.json are separate
from the original unmodified API test report.

The greedy completion probe identifies two consecutive tokens X and Y
absent from the prompt. It allows exactly X and Y and adds a common
positive bias. It searches for the extra bias on X at which the two
generated tokens switch from X Y to X X. Just above that boundary,
a penalty should make the second choice revert to Y while leaving the
first choice fixed. The two additive penalties use 1.2. An increase
above the boundary of 0.4 should be insufficient to repeat X, while an
increase of 1.6 should restore the choice of X. The multiplicative
penalty uses 1.5. The log in penalties.json includes the bracket,
response IDs, biases and every pair. The reply directory retains the
corresponding request and response bodies.

Fourteen CPU suites passed 41 tests at 04:04 UTC including synthetic
penalty boundaries, seeded chat replay, page limits, cold-versus-restored
teacher comparisons, long schedules and reporting.

## Parameter suite result, job 1797566697-fe907cfdf4

Frozen model fe907cfdf4, upstream tests at
560d03fc50f80b6ddbe7870872edc37c89c18bbf. Execution took 540.57 s
excluding load and diagnostic probes. Twelve tests passed and ten
failed. The server exited cleanly after the tests. Host sampling covered
9,327 of 14,817 decode calls (62.95%) with the suite's logprob and
penalty requests. The production generation recipe has a different
mix. The run used 16 users, 4,096 context, 2,048 scheduler tokens,
66,048 physical BF16 slots, 133 KiB ring, low default effort and
the preset parser. No upstream tests or thresholds changed.

A null content field is valid when generation ends during reasoning.
The stop, echo and seeding checks assume a visible answer. The penalty
test also requires nonempty text before checking its diversity metrics.
The raw failures stand. The table keeps a representative response ID
per case. Prefix IDs with chatcmpl-. For penalty rows the seed lists are
those that produced no answer, baseline first and penalized second.
Every such row ended for length at 1,024 tokens including 1,023
reasoning tokens. All IDs, usage and original bodies are retained in
api-evidence.json and replies/ under the job.

| Upstream test | Verdict | Representative ID | Evidence |
| --- | --- | --- | --- |
| `test_n[2]` | passed | `8971d2b50cc99795` | 2 choices |
| `test_n[3]` | passed | `b380094a18b26801` | 3 choices |
| `test_max_tokens[5]` | passed | `8e12416d5bd98fb0` | 5 tokens, length |
| `test_max_tokens[10]` | passed | `9408a7d29942e1be` | 10 tokens, length |
| `test_stop[stop_seq0]` | failed | `bae27444fce1ae18` | First Stop in reasoning, null content |
| `test_stop[stop_seq1]` | passed | `8ce023d9e8199d5d` | No matching END or DONE |
| `test_seed_reproducibility` | passed | `93ae1bbf22a6d9ee` | Two identical answers and reasoning traces |
| `test_coherence_verbatim_echo` | failed | `812a5e209d6223cf` | Last period cut off at 32 tokens |
| `test_non_uniform_seeding` | failed | `837ba726950b83ca` | All 21 admitted replies ended in reasoning at 50 |
| `test_logprobs` | passed | `a91d658e16d0aab3` | Nonempty per-token data |
| `test_determinism_parameters[temperature-0.0]` | passed | `add3ee53837be735` | Two identical nonempty answers |
| `test_determinism_parameters[top_k-1]` | passed | `ba6f6045b1fcec29` | Two identical nonempty answers |
| `test_determinism_parameters[top_p-0.01]` | passed | `96f3623b9fdec050` | Two identical nonempty answers |
| `presence_penalty-1.2-repeat_trap` | failed | `ace2c88782701c1e` | 2 / none |
| `presence_penalty-1.2-natural_repetition` | passed | `8a3a234494ebe95e` | none / none |
| `presence_penalty-1.2-semantic_repetition` | failed | `8dd8b1f05f3d0716` | 3, 4, 1234 / none |
| `frequency_penalty-1.2-repeat_trap` | failed | `845ee32b49664554` | 2 / 1, 2 |
| `frequency_penalty-1.2-natural_repetition` | passed | `a5fcb2c0047c45e9` | none / none |
| `frequency_penalty-1.2-semantic_repetition` | failed | `88560ead62b6a1f5` | 3, 4, 1234 / 1, 2, 3, 4, 1234 |
| `repetition_penalty-1.5-repeat_trap` | failed | `bf90a949f9206e6e` | 2 / 1, 2, 3, 4, 1234 |
| `repetition_penalty-1.5-natural_repetition` | failed | `9c6bf9727f220730` | none / 1, 2, 3, 4 |
| `repetition_penalty-1.5-semantic_repetition` | failed | `a31bc2a02be7b41d` | 3, 4, 1234 / 1, 2, 3, 4, 1234 |

- The stop test indexed null content. The server returned
  finish_reason stop and stop_reason Stop after 14 reasoning tokens.
  In the independent seed-42 pair the response 8648b65109767052 ended
  exactly before the first occurrence of Stop in b48e2331219655cd,
  inside a quote from the user. The unstopped answer also contained
  the requested StopIt. The stop parameter worked.
- The echo spent 21 tokens on reasoning. A replay with a cap of 512
  (bcd69da672d338cb) kept identical reasoning, added the missing
  period and ended at 34 tokens.
- The concurrent seed test calls strip on a null content field. The
  upstream test scheduled 32 requests, of which 21 reached the server
  before cancellation. A 512-token replay of the 21 admitted requests
  preserved every original reasoning prefix and all 21 answers finished
  normally. Ten seed-zero answers and their reasoning were identical
  across batches. The other 11 seeds produced 11 distinct visible
  answers. The solo seed-42 pair 93ae1bbf22a6d9ee and a0687fd38e76f25b
  also had identical reasoning and visible answers. The separate
  full-seed.json probe in serving.api_diagnostics creates 32 new
  requests for the original seed pattern. Keep these counts distinct.
- For the three penalty families, all 15 baseline prompt and seed
  combinations reproduced their reasoning and content exactly across
  three repetitions. All 45 penalized outputs differed from their
  matching baseline when both fields are considered. The tests compare
  only visible text. The original suite result cannot establish diversity
  over replies that ended before the visible answer.

### Controlled penalty probes

Job 1797568590-75907d4f36, server exit 0, saved penalties.json. Starting
from cmpl-aef7e85b69eda263, restrict greedy decoding to 29180 and 3794.
The first token stayed 29180. Binary search placed the second-token bias
transition between 13.7265625 and 13.78125. Every unpenalized control
at 14.18125 repeated 29180. The following show the effects of changing
one field on that same prompt.

| Penalty | Value | Second at 14.18125 | Response ID suffix | Second at 15.38125 |
| --- | ---: | ---: | --- | ---: |
| Presence | 1.2 | 3794 | 9426ca304bdb122b | 29180 |
| Frequency | 1.2 | 3794 | bab1930b30fc1d58 | 29180 |
| Repetition | 1.5 | 3794 | 98abe1929493b000 | untested |

This isolates a visible penalty effect for all three request fields. It
does not change the result of the pinned upstream API suite.

## SWE task and turn review

From the repository root, run the CPU utility on a completed job.

```sh
python -B -m models.autoports.nemochonk.serving.review "$JOB" > "$JOB/review.json"
python -B -m models.autoports.nemochonk.serving.review "$JOB" --task psf__requests-1142 --turn 1
```

Omit `--turn` for all replies to a task. Use `--chars 0` for complete
reasoning, visible content, tool output and patch. Commands are always
complete. The one-based index includes capped turns dropped from agent
trajectories. Inspect retrieval candidates against their tool status,
output and final patch. Review flags are leads, never automatic verdicts.
The report preserves raw and audited score fields from the harness.
Per-task summaries count HTTP calls and elapsed wall time from the first
request to the last response. Gaps outside calls exclude startup and
verification. Concurrent task spans overlap and must not be added.

For non-streaming chat, `--log-replies` writes one request-metrics.jsonl
entry per final output with available vLLM metrics. TTFT is the vLLM
frontend latency. Weighted decode tokens/s divides all output tokens
after each first token by summed engine first-to-last intervals.
Per-task HTTP throughput includes first-token delay. The server summary
retains agent wall time and aggregate throughput. Missing timings stay
unknown. For jobs without the metrics sidecar, the separate estimated_http
group measures request start to the first decode submission. This requires
one matching final prefill and adjacent single-row decode, a unique
request with that prompt length in flight, and HTTP timing bounds.

The CPU replay of 1797567445-59d6729848 joined 15 replies. The legacy
mean TTFT estimate was 2.258 s versus the recorded vLLM mean 2.158 s.
Weighted decode was 101.03 tokens/s estimated. HTTP calls totaled
204.68 s at 84.38 tokens/s. The entire agent run took 284.42 s at
60.73 tokens/s. Non-final enqueue and scheduling occupied 48 ms, with
165 ms between the final prefill calls returning and the first decode
submissions. All prefill calls together occupied 30.09 s, including the
final synchronization. The CPU tests check ambiguous overlaps, missing
tasks, capped replies, exact tool joins and unchanged output forwarding.
Estimated 0.16 agent hours, actual 0.09 through CPU tests.

Job 1797570113-f7decc1889, pydata__xarray-3993, exercised the final
vLLM metrics sidecar with development routes off. All 25 response IDs
matched across the server, client, trajectory, exact tokens and timing
files. The mean TTFT of 1.7013586807250975 s equals the server's
independent Prometheus delta. The p95 was 3.7863 s. Weighted decode was
101.36 tokens/s. HTTP requests occupied 237.18 s at 81.46 tokens/s. The
agent used 355.45 s at 54.35 tokens/s. There were no preemptions, caps
or scan flags. This verifies the accounting separately from the score.

### Image preparation

The first ten long tasks share a primary stock image queue. Its
matplotlib solver 7037e8 was still active at 83 minutes. A background
worker fills cached environments from indices 50–99. A separate
single-worker queue in eval/_local/advance.py handles 13 distinct
missing environments from indices 10–49. It byte-compares setup scripts,
Dockerfiles, base image keys and platforms before warming isolated
output tags. The stock builder creates official tags from cached layers.
It stops admitting work when the primary queue resumes and checks
the active container, existing tags, available RAM, CPU load and disk.
No scoring launch, daemon settings or pre-existing image changes.
Estimated 0.10 agent hours, actual 0.04 through planning and startup.
Background solve time remains open.

## Route-based first-token floors

Job 1797569121-0a830ad7c9 used three uncached repetitions of 128 input
and 128 output tokens. One user reached 108.138 tokens/s, 9.2474 ms per
step and 103.361 ms mean TTFT. The 5.62495 ms DRAM floor gives 60.83%
utilization. The COMPLETE tier compares 57.49% of the 188.095 tokens/s
ceiling and 1.2161 times the 84.993 ms TTFT ceiling with the 50% minimum
and 2× maximum. B4 measured 63.59 tokens/s per user, 234.56 aggregate.
B16 measured 25.28 per user and 323.82 aggregate. All three points had
zero host sampling, preemption or prompt recomputation.

Use the job runner for `serving.routes` with the same token source and
repeats as `serving.sweep`. This separate, untimed pass reads IDs from
each routed layer immediately after its bound program, checks all four
replicas and compares the entire terminal logits row to traced prefill.
It saves `routes_128.pt` and `routes_2048.pt` by default. Select additional
whole-page lengths with `--lengths`. The floor at 4,096, 8,192 and 32,768
tokens is FPU-bound even if every possible expert participates. No 1M
replay is necessary to determine those shorter-prompt floors.

Supply the route tensors to the CPU grading helper using `--routes`.
For sweeps before the context and pool fields, the helper assumes BF16
KV and uses the prompt length to infer index sharing. Match the actual
configured table width and cache layout for final measurements.
Estimated 0.08 agent hours, actual 0.05 through CPU checks.

## Long evaluation settings and sensitivity

Estimated 0.12 agent h, actual 0.08 through the CPU review. Keep max
reasoning effort, temperature 1, top-p 1 and min-p 0.005 on both tasks.
Keep the device first-token sampler and ordinary two-prefill, one-decode
interleaving. The estimates below exclude initialization, preemption
and SWE verification. They project time only, never score.

### GPQA Diamond

Use 16 workers, context 73728, 589312 KV tokens plus 16 guard pages
(589824 BF16 slots), no prefix snapshots and 4096-token chunks. Only
21 of the 198 prompts fit 128 rows. The idle eight-millisecond window
requires concurrent short prompts and does not delay a solo request.
Keep it at the existing value. The optional T256 saved 22.26 ms versus
T512 in 1797617674. This would save about 2.6 s for 118 eligible
questions. These small savings alone do not justify a default change.

The longest actual prompt is 2831 tokens. The 65536 generation cap thus
leaves 5361 unused context positions. Streaming socket inactivity in
the GPQA-198 client launched by `serving.evaluate` is now 1800 s.
GPQA-10 keeps 120 s. A preempted request may need to wait for other
streams to release pages, then rebuild its generated suffix using
one replay per generated token. At 7.5 ms per replay, 16000 tokens
alone could keep this request silent for 120 s. The longer timeout
does not change any answer limit. The client manifest records this
setting. CPU tests inspect both actual client command lines.

In 1797592235, ten requests generated 118873 tokens, up to 37239 per
request. No preemptions or host sampling were recorded. With seed 0,
500 resampled queues of 198 **prompt and completion pairs** projected
a 1.08 h median including both prefill and output generation. The
earlier 1797563443 produced a 1.32 h median. None and 26 of the
respective 500 queues exceeded the shared pool.

For a more representative prompt mix, use all 198 selected questions
in task order and their native max-effort token counts. These total
47796 tokens, with about 25 s of modeled prefill. Independently draw
an output length from the corresponding ten-question run for the
same difficulty, using hard graduate for the one unrated and one
post-graduate item. Multiply by the scenario factor, round and cap at
65536. Reuse the same 500 queues from seed 0 for each scenario.
`serving.project_eval.gpqa` admits work immediately on a completion,
accounts for all generated tokens including the underfilled tail,
and uses context-dependent step costs from 1797594523 with the B1
allowance described in notes.md. A pool excess indicates potential
preemption. The model does not predict the recovery cost.

| Source | Length factor | Median output, M tokens | Hours median / p90 | Peak tokens p90 | Over pool / 500 |
|---|---:|---:|---:|---:|---:|
| 1797592235 | 1 | 2.45 | 1.12 / 1.20 | 327679 | 0 |
| 1797592235 | 1.25 | 3.06 | 1.42 / 1.52 | 408523 | 0 |
| 1797592235 | 1.5 | 3.67 | 1.72 / 1.85 | 489220 | 0 |
| 1797592235 | 2 | 4.70 | 2.21 / 2.37 | 601064 | 79 |
| 1797563443 | 1 | 2.82 | 1.37 / 1.51 | 547536 | 11 |
| 1797563443 | 1.25 | 3.27 | 1.58 / 1.73 | 566332 | 25 |
| 1797563443 | 1.5 | 3.65 | 1.75 / 1.90 | 580110 | 30 |
| 1797563443 | 2 | 4.41 | 2.10 / 2.26 | 632383 | 166 |

### SWE-bench Verified

Use eight workers, context 131072, KV budget 524288 plus eight guard
pages, 32 GDP snapshots (216.75 MiB per chip), prompt-only publication,
2048-token chunks and the 1024-row trace. Keep retirement, generated
snapshots and cold packing off. The API limit is 16384 generated tokens
per call, with at most 250 agent steps and 1800 s API timeout. Monitor
context pressure independently of the per-call cap.

In 1797597639 the two agents made 37 calls with 39169 generated tokens.
Maximum output was 5949, maximum prompt 56674 and maximum combined
length 57290. The server reused 1024672 of 1126765 prompt tokens with
zero preemptions, snapshot skips or host draws. The 32-slot T1024 check
1797605333 matched all cold IDs and reached eight active users. The
SWE-short pressure model in notes.md projected B8 at 1.92 h with
378003 peak active tokens and no excess admissions, versus B12
at 2.07 h with 578186 peak and 52 excess admissions. Increasing
prompt lengths by half at B8 produced 50 excess admissions. Check live
cache hits, preemptions and tool pauses when interpreting longer runs.

## B8 retirement qualification

Estimated 0.20 agent h, actual 0.18 through CPU checks. The recorded
GPQA10 wave in 1797592235 had ten single-request prefills, 131–263
tokens each, for 1.136 s of adapter time in 457.16 s. The first 16
GPQA198 prompts span 131–447 tokens. None fit 128-token cold packing.
In 1797597639 the SWE-short pair had 67 single admissions including
65 continuations and two first prompts of 1167 and 1335 tokens.
Concurrent cold packing cannot accelerate either recorded workload.

### Projection from SWE-short

The CPU simulation replays both recorded tasks 50 times each with
distinct histories, preserving agent delays with 5% jitter. It models
reclamation of physical 32-token KV pages and GDP snapshot turnover.
The eight workers share a 524288-token budget plus eight guards and
32 snapshot slots. Costs use the physical 128/512/1024/2048 suffix
timings of 1797603646. The run excludes startup and verification.
These are projections from two tasks. Across seeds 0, 1 and 2 there
were no overcommitted turns.

| Seed | Ordinary snapshot misses | Ordinary prefill s | Ordinary wall s | Single-reader retirement wall s |
|---:|---:|---:|---:|---:|
| 0 | 59 | 1462.25 | 6794.46 | 6724.72 |
| 1 | 62 | 1493.03 | 6715.91 | 6622.71 |
| 2 | 37 | 1461.94 | 6847.71 | 6786.89 |

With retirement, the model projected zero misses and 1396.57 s of
prefill in each case. The estimated 61–93 s saving is about 1%.
Reproduce on CPU from the repository root. Change the seed for each row.

```bash
M="$PWD/models/autoports/nemochonk"
short="$M/.work/1797597639-429cfca01f"
suffix="$M/.work/1797603646-69b914a33a"
opts=(--swe "$short" --swe-profile "$suffix" --swe-1024 --swe-pressure --slots 32 --users 8 --seed 0)
python -m models.autoports.nemochonk.serving.project_eval "${opts[@]}"
python -m models.autoports.nemochonk.serving.project_eval "${opts[@]}" --swe-retire
```

### Isolated HTTP checks

Keep retirement off for B8 release and evaluation. The ordinary launcher
retains its B12 minimum for `--prefix-retire`. Only `serving.check_retire`
selects the separate diagnostic adapter. It requires local development
mode, eight users, 32 snapshots, context 131072, KV 524288, chunk
2048, T1024, prompt-only publication, the resume cap, generated-token
replay and no packing. Use the normal serialized device job procedure.
After the revision is committed, use the same shell variables as above
and run each probe with and without `--control` under identical settings.

```bash
probe=(--load-log "$short" --task-id psf__requests-1142 --cache "$M/.work/cache")
python "$M/job.py" --timeout 1800 --stall 600 serving.check_retire turns "${probe[@]}" --control
python "$M/job.py" --timeout 1800 --stall 600 serving.check_retire turns "${probe[@]}"
python "$M/job.py" --timeout 1800 --stall 600 serving.check_retire pages "${probe[@]}" --control
python "$M/job.py" --timeout 1800 --stall 600 serving.check_retire pages "${probe[@]}"
```

The control keeps ordinary pins in the same diagnostic process.
The turns check uses five staggered waves with eight distinct first
pages. Require all 40 warm generations to match cold IDs, exact reuse
counts, zero host draws, more than 32 saves and exactly 32 retired pins
in the experiment. The pages check separately audits feedback with
generated actions and full-vocabulary cold logit hashes. It also closes
a live stream after the first output, confirms the exact aborted ID at
KV release or deferred release, and compares eight concurrent branches
to cold output. A branch with a changed first page must get zero hits.

Retirement depends on the pinned UniProc runner. A scheduler hit must
already have matching physical pages. GDP may shorten that hit only
to an exact full-page token prefix. Restore queues the copy on CQ0
before recycling the snapshot. A contested slot stays pinned even if
one reader cancels. If another reader arrives after eviction, it must
use a shorter valid hit or compute cold. Generated pages remain private.
140 CPU tests passed, including contested ownership, aborted admissions,
changed first pages and teardown of the diagnostic observers. Both
SWE-short task IDs passed dry runs. Board results are still required
before considering this release option.

## SWE100 snapshot pressure and concurrent readers

Estimated 0.34 agent hours, actual 0.22 through CPU replay and tests.
Keep B8, context 131072, 524288 requested KV tokens, 32 snapshots
(216.75 MiB per chip) and prompt-only publication. The TT worker adds
one 32-token guard page per lane, yielding 16392 pages. With the null
block reserved this allows 524512 live tokens. Four full-context
requests fit. Eight concurrent requests can exhaust the pool above
65564 tokens each on average. Requesting 589312 KV as on GPQA exceeds
the 5 GiB snapshot guard and disables automatic snapshot selection.
Set both pool and snapshot counts explicitly for SWE. Selecting 4096
rows with snapshots needs both `--chunk 4096 --prefill-4096`. Include
`--prefill-1024` for the intermediate trace, 112 MB total trace reserve.
Cold packing is incompatible with snapshots.

The scheduler checks whether the current input fits. Generated tokens
can still trigger preemption. vLLM reuses released uncached blocks
before FIFO cached blocks, freeing the suffix first. The projection
charges all future output at admission and accounts for private suffix
pages in each freed sequence. Treat its pressure counts as estimates.
All 73 follow-ups across 1797567445, 1797570113 and 1797597639 retained
every previous full prompt page. The longest sequence was 60229.
At B8 the simulations below had zero physical page losses and zero
overcommit. The lost hits came from recurrent snapshot eviction.

With `NEMO_PREFIX_CONSUMED=1` the adapter marks a prompt snapshot only
after successful restore submission. The next replacement at capacity
prefers the oldest marked, unpinned snapshot over any unused snapshot.
All readers retain their normal pins. The option requires prompt-only
KV and excludes generated snapshots and early pin retirement. A common
branch point might be evicted earlier once all its readers depart.
Keep this opt-in until warm and cold HTTP responses match on the final
weights. The CPU suite passed 155 tests including cancellation, a
second reader arriving after restore, failed copy and a delayed agent.

### CPU projections

The following commands use 1797617933 suffix timings without a 1024
trace and the original step estimates. Repeat for seeds 0 through 4.
The means for 100 tasks (50 copies of each recorded agent with distinct
first pages) were 6550 s with 51 misses for LRU and 6503 s with no
misses when preferring consumed prompts. Startup, verification and
preemption recovery are excluded.

```bash
M="$PWD/models/autoports/nemochonk"
opts=(--swe "$M/.work/1797597639-429cfca01f" --swe-profile "$M/.work/1797617933-e531c02ea8"
      --swe-chunk 4096 --swe-pressure --slots 32 --users 8 --seed 0)
python -m models.autoports.nemochonk.serving.project_eval "${opts[@]}"
python -m models.autoports.nemochonk.serving.project_eval "${opts[@]}" --swe-consumed
```

A sensitivity run used 6.648/16.533/22.359 ms for B1/8/16, retaining
the B2/4 rates. It estimated T1024 using T2048 times the T1024/T2048
ratio from 1797603646, then extended all 32K costs through 64K with
that run's 64K/32K ratios, using T2048 ratios for T4096. This is an
estimate for the proposed service. Combined dual, shadow-V and shared
W1 performance must be measured separately.

| Source | LRU wall s | Consumed wall s | Avoided misses | Avoided input tokens |
|---|---:|---:|---:|---:|
| 1797597639, five seeds | 6484 | 6433 | 51.2 | 452218 |
| 1797567445 and 1797570113, five seeds | 6591 | 6542 | 23.4 | 368518 |
| Synthetic 5160 calls, four seeds | 8268 | 7536 | 228.3 | 6020872 |

The synthetic stress case used the 39/52/8/1 difficulty counts and
lognormal quantiles fitted to the eval guide's calls, output and summed
input medians and p90s within each level. The same rank determined each
quantity and maximum length (50K median, 75K p90, 100K ceiling).
Prompts grew monotonically from 1250 tokens with evenly distributed
output and tool feedback shaped to approximate each input total.
Cycling the recorded tool delays repeats some 60 s waits. Limiting
those waits to 0.5 s eliminated this simulated benefit. No benchmark
conditions were changed. Do not infer a measured speedup or score.

For qualification, replay the first five waves in `serving.check_turns`
with `--task-id pydata__xarray-3993` and the 1797597639 log above.
The dry run expects 184320 restored tokens and 80 warm and cold rows,
including a 916-token continuation. Check this with both policies and
the exact deployment weights before any default change.

## SWE100 concurrency and larger BF16 pools

**Recommendation for qualification.** Prefer 16 users and 884736 KV
tokens for total agent throughput if the exact weight configuration
passes accuracy, warm versus cold replay and the runtime memory checks.
Keep 32 prompt-only snapshots with `--prefix-consumed`, 4096-token
chunks, the 1024-row trace and the default two-prefill, one-decode
schedule. Keep B8/524288 for lower single-request latency or as the
fallback. Enlarging the pool alone at B8 saved no time in the three
base cases. The combined precision trial 1797627990 failed the agent
p95 KL bound. Timing data from that candidate cannot qualify it.

The estimates below use [project_pool.py](project_pool.py). No weights,
answers or scores are simulated. Startup, verification and fetched-fix
audits are outside agent wall time. The same input and output lengths
are used for each pair of configurations. Different samples from the
model could substantially change the workload.

### Evidence and assumptions

* B8 job 1797626298 at 3cf5fdb78f restored exactly 184320 tokens in
  five staggered waves, saved 75 snapshots with zero skips and matched
  all 40 cold generations. The measured warm wave spans totalled 28.45 s,
  against 30.72 s projected for the recorded steps. Serial cold request
  spans totalled 54.14 s against 56.62 s projected. These errors of +8.0%
  and +4.6% are calibration checks on short histories.
* The 131072-token context limits the TT runner to 4096 page indices
  per row for every pool here. Increasing pool size adds no per-step
  table width. With one guard page per user and one null page, the
  B16 pool has 885216 usable tokens, or 55326 per active user at full
  occupancy. It needs 9064939520 bytes per chip for BF16 KV and index,
  up 3693608960 from B8. The B8 trace reported 5413443584 bytes free.
  The arithmetic leaves 1719834624 bytes before differences in B16
  workspace and weights. `ConversationPool` checks actual capacity,
  contiguous space, snapshot space and scratch independently.
  786432 BF16 tokens are a planning counterfactual. The ordinary
  allocator would choose compressed KV at that size.
* Decode times vary with active rows. Job 1797627553 provided T128
  HTTP step times 6.69 ms at B1 and 22.30 ms at B16. For intermediate
  counts use mean adjacent adapter starts in stable runs below 8K
  with at least five steps, dropping the first two transitions. At
  8/9/12 active rows these were 16.06/18.15/20.25 ms. Increase by 5%
  per 32K up to 10%. The long B16 burst in that sweep interleaved
  prefill with groups of eight decodes and used almost entirely B2
  decode. Its client interval includes prompt work already charged
  separately here. Suffix costs use the 1797617933 and 1797603646
  interpolation above, with 2 ms per scheduler fragment added.
* The CPU model reserves the whole current input at admission. vLLM
  checks that size and allocates the individual chunks. Uncached output
  pages are reused first, then cached prompt pages in FIFO order with
  each suffix evicted first. Only the latest physical release of each
  trajectory receives hit credit. The planner uses the actual snapshot
  replacement methods with distinct job and page identities. TT appends
  hidden running decodes after newly admitted prompt groups. On FCFS
  pressure the tail victim can therefore be a long-running decode.
  Replay charges one B1 step per generated input token. Asynchronous
  lookahead, reclaim timing and duplicate shared pages can change
  individual admissions and preemptions.

### Projected agent wall and latency

The recent and older workloads each repeat two recordings 50 times.
The synthetic workload uses the 5160-call difficulty mix above with
tool delays cycled from all four recordings. Each seed permutes tasks
and gives each tool delay independent ±5% jitter. Means over seeds
0–19 are shown, except peak live tokens are maxima. TTFT measures
simulated admission through first token and excludes HTTP frontend
latency. Job-level p95s are averaged over seeds. Preemption counts here
are **runs with at least one preemption out of 20**.

| Source | Users | KV tokens | Wall s | Peak live | p95 TTFT s | p95 call s | Preempted runs |
|---|---:|---:|---:|---:|---:|---:|---:|
| Recent | 8 | 524288 | 6075 | 429856 | 2.66 | 63.8 | 0 |
| Recent | 16 | 786432 | 4614 | 786432 | 6.33 | 96.2 | 0 |
| Recent | 16 | 884736 | 4611 | 794816 | 6.34 | 96.3 | 0 |
| Older | 8 | 524288 | 6136 | 482048 | 2.69 | 53.7 | 0 |
| Older | 16 | 786432 | 4762 | 786912 | 6.98 | 85.2 | 6 |
| Older | 16 | 884736 | 4738 | 821952 | 6.79 | 84.4 | 0 |
| Synthetic | 8 | 524288 | 7153 | 423424 | 0.94 | 8.0 | 0 |
| Synthetic | 16 | 786432 | 5248 | 635104 | 1.25 | 13.1 | 0 |
| Synthetic | 16 | 884736 | 5248 | 635104 | 1.25 | 13.1 | 0 |

Relative to B8 the proposed B16 profile reduced wall time 23–27%
and increased individual response times. Typical recent active rows
rose from 6.23 to 12.80 per decode step. Additional KV above 786432
mainly provides protection against longer histories. B16/524288
preempted in all five sensitivity seeds on each workload. The recent
case took 9347 s there, including replay of about 83000 generated
tokens and frequent prompt recomputation.

### Sensitivity and warning signs

Change one factor at a time across seeds 0–4. The baseline in this
table uses the same five seeds. Smaller prompt buckets and different
pool sizes are CPU counterfactuals, independent of launcher guards.

| B16/884736 scenario | Recent wall s | Synthetic wall s |
|---|---:|---:|
| Baseline | 4623 | 5243 |
| Ordinary LRU without consumed preference | 5702 | 6904 |
| 2048 maximum prefill | 4650 | 5228 |
| Omit 1024-row bucket | 4709 | 5528 |
| One prefill then eight decodes | 4624 | 5257 |
| 20% slower prefill | 4860 | 5542 |
| 25% slower decode above eight active users | 5293 | 5765 |
| 50% slower decode above eight active users | 5987 | 6300 |
| Twice as many output tokens only | 7716 | 7900 |

With doubled output, B8 took 10394 and 10754 s respectively. Longer
inputs have a different effect. On both recorded pairs B16/884736
beat B8/524288 at 1.30× prompt length but lost at 1.35×. On the
recent pair this transition increased B16 p95 TTFT from 16.4 to
27.3 s and cut reuse from 83.2% to 76.4%. At 1.20× the larger B16 pool
took 5086 s versus 6324 s at 786432. On the less synchronized
synthetic workload even 1.20× produced no B16 preemptions.
Watch for sustained mean prompts above roughly 40K, reuse falling
through 80% and accumulating preemptions together. Use these as planning
warnings only.

The earlier SWE-short run 1797597639 recorded a median 49 ms and
mean 115 ms of first-token time outside scheduler queue and prefill.
Charging every fragment 117 ms instead of 2 ms raised recent wall
estimates to 6325 s at B8 and 4936 s at B16. This deliberately
serializes frontend work that can overlap. A CPU-only check of 32
snapshot keys and 32 timed list-backed owner hits after six warmups
measured median `PrefixCache.clip` times of 0.31, 0.68 and 1.27 ms at
32768, 65536 and 131040 tokens. This excludes vLLM block hashing and
the device copy.

### Reproduction

```bash
M="$PWD/models/autoports/nemochonk"
recent="$M/.work/1797597639-429cfca01f"
older=("$M/.work/1797567445-59d6729848" "$M/.work/1797570113-f7decc1889")
planner=(python -B -m models.autoports.nemochonk.serving.project_pool)
"${planner[@]}" "$recent" --seeds 20
"${planner[@]}" "${older[@]}" --seeds 20
"${planner[@]}" "$recent" "${older[@]}" --synthetic --seeds 20
"${planner[@]}" "$recent" --users 16 --tokens 884736 --wide-scale 1.25
"${planner[@]}" "$recent" --prompt-scale 1.35
"${planner[@]}" --check-turns "$M/.work/1797626298-3cf5fdb78f"
```

For the B16 timing backtest supply the completed B16 `check_turns`
directory to the last command. It uses recorded waves and adapter
submissions. Verify exact IDs, cache counts and host sampling with
`check_turns` itself. The timing tool makes no correctness decision.

Estimated 0.55 agent hours. Actual 0.32 through planning and CPU tests.

### Repeat a seeded HTTP comparison

For a scheduling change run the baseline and candidate with the additional
argument `--verify-ids` on `serving.release http`. Use two completed job
directories with the same prompt source and workload. Run the comparison
at the repository root.

```bash
python -B -m models.autoports.nemochonk.serving.compare_sweeps "$control" "$candidate"
```

The comparison checks the seed set, each streamed reply's usage, token IDs,
text, first and last events and the decode accounting against the adapter.
It reports the median of the longest event gaps per response, the worst
gap and, when available, intervals from device readback. A gap is the time
between successive increases of the completion count as seen by the
client. It can include the prefill of another request. Use a separate
HTTP run without the ID flag for latency. The first event in the comparison
includes the prompt's own token IDs.
