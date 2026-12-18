# Serving work log

All times UTC on 2026-12-18. All CPU runs disable the TT platform entry point. Parent agent owns device runs and commits.

| Work | Estimate (agent h) | Started | Actual (agent h) |
|---|---:|---|---:|
| Inspect contract and pinned stack | 0.10 | 01:12:30 | 0.03 |
| CPU config, tokenizer, registration and launch command | 0.25 | 01:14:02 | 0.07 |
| CPU random backend and protocol tests | 0.25 | 01:18:10 | 0.04 |
| Full vocabulary min_p routing in plugin and host tests | 0.30 | 01:20:35 | 0.044 |
| Full vocabulary sampler kernels, CPU and device probes | 2.5 | 01:23:14 | in progress |

Only token KV is visible to vLLM. The GDP recurrent and convolution states must move with the request, including host-sampling transitions. Keep prefix caching off until the model can restore a matching snapshot. Use preserve_prefill_state_slots, decode reload protocol v1, asynchronous decode and one attention KV group.

The card specifies temperature 1, top_p 1 and min_p 0.005. The pinned plugin routes active min_p to the host. The stock TT sampler cannot implement that distribution via top_k 32. Keep the recipe intact for scoring and measure host sampling. Greedy latency probes should explicitly request min_p 0.

The pinned Mistral config parser assumes shared experts imply Mistral Large 3 with llama_4_scaling. This model has shared experts and a null scaling field. Supply a separate text-only HF config for vLLM shape discovery, while loading the checkpoint and Mistral tokenizer from the original snapshot.

The config parser first rejects qscheme_act BLOCK. vLLM also calls get_config(tokenizer), even with --hf-config-path set. The final launcher creates a temporary directory with symlinks to text/config.json and the original tekken.json for both --model and --tokenizer. NEMO_MODEL_PATH still names the weight snapshot. The model_type llama entry is a schema for the generic text dimensions, never a weight loader or forward path. A bare architecture in TT_MODEL_CLASS_OVERRIDES registers it under both the bare and TT-prefixed names before vLLM inspects it. Registry inspection requires the vllm_config constructor keyword.

CPU check_stack passed at 01:18:04. It used actual vLLM engine config creation with TTPlatform explicitly set, automatic discovery disabled, and the real V15 tokenizer. Low, high and max encode distinct prompts. Chunked prefill was enabled with 2048 tokens and async scheduling was accepted. No device opened.

Run from the active tt-metal checkout with the pinned python_env. Both commands below use CPU only.

```
python -B -m models.autoports.nemochonk.serving.check_stack
python -B -m unittest models.autoports.nemochonk.serving.test_adapter -v
```

Four protocol tests passed, covering mixed masks and unaligned resume, discarded history, stale async input and a page-only change, readback after the next step, host sampling, full-width state compaction with padding, and seeded and unseeded streams. The model in standin.py is for scheduler checks only. Its random weights produce printable ASCII. No TT measurements are implied.

Run the next launch through the device job queue only. Even the CPU stand-in uses a real TT worker in vLLM. Run the probe once the server is healthy.

```
python -m models.autoports.nemochonk.serving.launch --standin --context 4096 --users 16 --kv-tokens 16384 --chunk 128 --port 8187 --stats /tmp/nemochonk-standin.jsonl
python -m models.autoports.nemochonk.serving.probe_standin
```

The --stats file appends one JSON object per forward. Filter step=decode and average host for the host sampling fraction. end_ns - start_ns is CPU call time, which excludes deferred device work. For prefill, sum ends minus starts to obtain actual processed token count.

## Full vocabulary sampling

Plugin commit 40de5ec0aedd42e04a43142c5f3d6008f605cce7. Opt-in via the existing device_sampler_full_vocab flag. During decode it snapshots min_p by row from vLLM's processor after batch changes. It keeps host routing for other processors, bounded stochastic top_k or top_p, logprobs and unsupported penalties. All existing in-tree models lacked the flag. No extra plugin setting. Seven files changed under the plugin, including src/vllm_tt_plugin/{async_decode,input_batch,model_input,model_runner}.py, docs/MODEL_{CAPABILITIES,EXECUTION}.md and tests/test_decode_reload_contract.py.

Host tests used the plugin tests/host-stubs path. Pre-commit passed. 175 passed in decode reload, top-k routing, lane model runner, unbounded sampling, host temperature and seeded policy tests. An earlier overlapping run with test_model_runner.py saw 151 pass and 3 failures. All three structured decode lane tests fail at test_model_runner.py:631. Commit d542ea0 already calls TTLaneInputBatch(kernel_block_sizes=...) there but its input_batch.py:905 signature omits this argument. No changes made to those tests.

Parent-run serving.check_server validation at 0b4275bf3c (.work/1797557065-0b4275bf3c/output.log) passed all stand-in probes with 10 simultaneous users, page changes, 128-token chunking and async overlap. Registration appeared in API and EngineCore. Stats record 27 prefill calls and 372 decode calls of which 188 used the vLLM host sampler. The rest exercised the random model's CPU simulation of device feedback, not physical TT sampling. vLLM's default shutdown_timeout=0 force killed EngineCore. Set --shutdown-timeout 45 for clean teardown in future runs.

### Sampler design and bound

The device sampler removes a full vocabulary readback of 1,048,576 bytes per user per step, a CPU softmax, random sampling and input reload. Its isolated cost must be smaller than that gap. For a standalone sampler reading one FP32 logit per token from DRAM, TP4, the DRAM floor is 65,536 × 4 B / 512 GB/s = 0.512 µs per user (8.192 µs at B16), excluding small control reads. If LM-head output resides in L1 there is no logits DRAM term. Two global maxima are required when min_p is active. Exchanging two payloads of 8 bytes per row rounded up to 64-byte boundaries gives 128–256 B per source per step. The generic collective floor from the kit is approximately 6 µs per invocation, so try the in-program GPT-OSS sender approach to overlap connection setup and logits scans. No matmul work. Measure the residual synchronization and arithmetic via the replay probe, in particular when min_p keeps most logits.

Plan a single program with 64 workers each retaining 1,024 FP32 logits per row in L1. A separate reducer gathers the local argmax, sends it over the ring, then broadcasts the threshold via NoC. Every retained token gets an independent Philox2x32-10 draw keyed by request seed, absolute device position and global token ID. Maximize logit + temperature × Gumbel(draw). A second ring exchange merges winners and retires the first exchange's receive slots. Greedy requests bypass random draws. Ties choose the lowest global ID. The reducer writes persistent token slots and increments each live position, which serves as the counter. No host RNG on steady steps.

## Experimental resident penalties

Budget before implementation was 0.3 h for the sampler, 0.1 h for the
opt-in plugin history fix and 0.1 h for the repeatability checks. Design,
implementation and first CPU validation took about 0.18 h through 05:36 UTC.
Board and end-to-end qualification remain separate.

In 1797566697-fe907cfdf4, 9,327 of 14,817 decode submissions used the host
sampler. The penalty groups accounted for 9,148. The rest were explicit
logprobs (87), bounded top-k (46) and top-p (46). At B8, stable host
submissions were 48.47 ms apart versus 22.00 ms on device. Avoiding the
observed gap on penalty steps at each bucket could save roughly 210 s of
the 540.57 s suite if output lengths and schedules stayed the same.
GPQA, SWE and the speed sweep already had zero host decode steps.

The launcher and check_api accept --device-penalties. This option defaults
off. The extra history is a 32-bit word per vocabulary ID with the prompt
flag in bit 31 and the count of generated tokens in the remaining bits.
A B16 allocation uses 4 MiB per chip. At B8, reading these records adds
4.096 µs per chip at 512 GB/s. Only one aligned 32-byte line per active
row changes per step, on the rank holding that token. The loader converts
the authoritative, compacted vLLM histories when a device chain begins or
resumes. Each scan then counts its current input token before applying
the repetition multiplier, frequency cost and presence cost, in order.
The plugin still constructs CPU histories and disables the overlapping
fast path on penalty requests. The trace avoids per-step logits readback.

serving.sampler.check_penalties compiles the kernel arithmetic for CPU
and checks every FP32 bit against vLLM apply_penalties, and against the
independent PyTorch oracle used by the --device probe. All 8,126,464
logits across B1/2/4/8/16 matched. Unit tests exercise row moves, padding,
counting, missing tokens and transition-only uploads. The device probe
checks four successive generations and records trace times. The served
probe serving.check_penalty_server compares greedy tokens to vLLM via
logprobs=1 forced host sampling. It exercises compaction, live fallback
and solo runs, plus seeded repeatability. The same seed can produce a
different sequence when a companion forces a change from the device
Philox draws to vLLM's CPU RNG.

On the same B1/2/4/8/16 fixtures the vLLM MinPLogitsProcessor masks
matched the retained logit sets and sample_with_exponential_noise
selected the same IDs given the identical underlying Philox draws.
This does not guarantee bitwise equivalence for inputs lying within a
rounding error of a threshold, or across different RNG algorithms.

Job 1797572493-08695fbec4 matched all 32,505,856 device-adjusted
FP32 logits over four generations, all returned tokens and every active
position. Traced mixed-policy timings including the resident state
updates were 39.93, 81.64, 143.19, 438.38 and 749.75 µs for B1/2/4/8/16.

The plugin commit ed420ec separates original prompt tokens from replayed
generated IDs for the model's host penalties and bad-word matching.
Four new opt-in and disabled cases passed. The focused host-stub suite
passed 105 of 108 checks. A separate unmodified plugin run reproduced
the same three unrelated TTLaneInputBatch constructor failures described
above. The port uses a single non-lane-DP engine.

Job 1797573293-c7f1b2b81e exercised the opt-in sampler through HTTP.
Four greedy requests on device matched all 163 IDs returned by the
forced vLLM host sampler. The mixed schedule also matched all 163,
using host sampling on 12 of 66 decode steps before switching back to
resident device sampling. Repeated solo runs with seed 2^61 + 1 matched
all 34 IDs, and adding one to the seed changed the output. Adding a
logprobs companion forced 12 of 33 decode steps onto vLLM's CPU RNG
and the first difference occurred on the third token. The server exited
cleanly. This confirms the mixed-batch limitation even though the same
seed repeats in isolation.

## Release sweep

The planning and CPU work took about 0.10 h. The standard profile uses
one 16-user BF16 server with enough physical KV slots for 16 simultaneous
32,768-token inputs and 128 generated tokens each. The million profile
uses one user with the advertised total context and compact KV, allowing
1,048,448 input tokens with the same 128-token output. Measure a full
1,048,576-token prompt offline because an HTTP reply requires room in
the model context for output tokens.

Use serving.spec_sweep with the short reference directory, --cache,
--chunk 2048 and --profile standard or million. Add --dry-run on CPU to
show points and per-chip KV bytes. A server launch disables prefix
caching for cold measurements. The allocator counters, per-point minima
and full-active submission intervals appear in profile.json. Free DRAM
after adding snapshots is only an estimate using the smaller 524,288
token eval pool. The primary client rates in sweep.jsonl include delays
from other requests even when fewer than the requested users are active.
Keep both metrics when concurrent prompts take different times to admit.
Allow at least 7,200 s of HTTP inactivity for long jobs.

Measure unions separately via serving.routes with the same short
directory, cache, chunk, --capacity 16 --context 32896 --kv-tokens
526336 --trace-bytes 64000000 --lengths 128 2048 --repeats 3. Pass
the resulting routes_128.pt and routes_2048.pt to serving.grading
--routes alongside --input sweep.jsonl. The longer prompt floors are
FPU-bound even when the union includes every expert. As an initial
check 1797572932-eb230df82c reproduced traced logits exactly for all
six short route captures. The three 128-token unions counted 6,683,
6,453 and 6,478 experts across layers.

## Automatic prompt packing

The server, sweep and evaluation wrappers select four-lane packing when
the real model supports four or more users, snapshots are disabled and
the trace budget is automatic or at least 96,000,000 bytes per chip.
An explicit `--pack-prefill 0` retains singleton prefill. Only groups
of three or four complete, cold 5–128 token requests can share one
trace. Prefix-enabled servers always use the snapshot-aware serial
path. The standard auto reserve is 96,000,000 bytes with packing and
64,000,000 otherwise. Manual values take precedence. The route capture
and direct checks retain their own budgets.

See [packed prompt validation](../tt/packed.md) for the exact state
and output comparisons and allocator measurements. The B16 T128
three-repeat HTTP control used a matching diagnostic reserve.
At 07:38 UTC the estimated work for the tail was 0.12 agent h.
The tail, automatic launch selection, CPU tests and HTTP comparisons
took 0.18 active agent h through 08:06 UTC, excluding queue wait.

## Release launcher review

At 08:08 UTC, the estimate for the CPU review and corrections was
0.20 agent h. The old evaluation and API wrappers unconditionally
expanded the automatic KV pool to users times context. For example,
16 users at a 73,728-token context requested 1,179,648 tokens, well
above the default 524,288-token pool. This could exhaust memory or
reject prefix snapshots. The HTTP model probe also pinned the old
64 MB trace reserve and disabled automatic short-prompt packing.

Evaluations and prefix probes now resolve the automatic KV pool before
checking snapshot eligibility. The API wrappers and model probe defer
to the launcher. Explicit pools, trace reserves and packing controls
still pass through. The direct B1 comparison keeps its 64 MB default
and no packed trace. Concurrent throughput sweeps still request their
full pool, including the 526,336-token standard profile.

At 08:10 UTC the work took 0.04 agent h. Thirty-three CPU tests
passed with ttnn and vLLM imports blocked. Startup interception tested
the exact options received by the launcher for evaluations, API,
penalty, model, long and prefix checks. No device calls were made.

## Full-vocabulary argmax and min-p scans

At 08:42 UTC, estimate 0.15 agent h for a single-reader exact scan
trial. The B16 per-chip floor remains 4,194,304 bytes / 512 GB/s or
8.192 µs, excluding small control transfers and two ring reductions.
Job 1797582713 measured 571.18 µs with temperature 0.8 and min-p
0.005 on the final resident trajectory logits. Each of the 64 readers
inspects 16,384 FP32 words twice. The initial isolated B16 probe
1797557448 measured 271.76 µs greedy and 500.98 µs with the card policy.

Every 16th row in the 512-row short golden gave a positive threshold,
6.37–22.57, at temperature 1 and min-p 0.005. The hottest reader
retained 13 out of 16 rows at most across the two B16 halves. The
signed-word extrema replace per-value IEEE key conversion on pass one.
If the threshold is strictly positive then signed integer comparisons
implement the exact min-p filter. For nonpositive cutoffs use the
original mapping. Reuse the first-pass local maximum to skip entire
rows with no candidates. All retained columns use the same Philox and
Gumbel arithmetic, tie rules, penalty history, and absolute position.
Expected standalone saving 100–220 µs, no change to CB or L1 sizes.

At 08:44 UTC, 0.04 agent h to implement the optional scan and run
seven CPU sampler and penalty tests. The CPU header test compared
1,024 rows of 1,024 raw words, including opposite signed zeros,
ties and arbitrary bit patterns. For each finite row it checked
seven thresholds against the original filtered Philox scan.

Board probes used the same logits and sampling parameters in both
implementations. The new scan passed greedy, card, mixed and unbounded
sampling in job 1797584541. Job 1797584638 checked penalties at every
bucket with token, position and entire penalized FP32 logit tensors
matching for each of four steps. Timings below are µs per device step.

| Batch | DRAM floor | Greedy | Card |
| ---: | ---: | ---: | ---: |
| 1 | 0.512 | 17.801 | 27.396 |
| 2 | 1.024 | 25.111 | 44.213 |
| 4 | 2.048 | 40.278 | 85.938 |
| 8 | 4.096 | 71.055 | 156.160 |
| 16 | 8.192 | 136.109 | 283.543 |

Against 1797557448 the isolated B16 greedy latency fell 49.9% and
card latency fell 43.4%. The remaining cost includes 64 parallel
scalar processors scanning 16,384 FP32 words each and the two fabric
reductions. Use `serving.sampler.trial --legacy serving.sampler.probe`
for the original ordering scan.

Enabled this exact scan as the default after both probes. At 09:09 UTC
the estimated cost of a separate opt-in dual-processor trial was 0.15
agent h. At B16 dividing the row scans across both data-movement
processors can at best save 142 µs of the 284 µs card step, less shared
DRAM time, the inter-chip reductions and local handshakes. Estimated
saving 75–125 µs. Keep the original scan available for compatibility
and time comparisons.

For the opt-in dual trial run `serving.sampler.trial --dual` before the
usual target `serving.sampler.probe`, `serving.sampler.check_penalties`
or `tt.bench` and its arguments. At B1 the primary owns all rows. At
B2–B16 the primary handles even rows and the second data-movement
processor handles odd rows, each on its own NoC. Both processors apply
the same assignment to incoming histories, penalty updates and both
selection passes. They use separate penalty metadata (384 additional
bytes of transient L1 per scan core in penalty mode) and share the
logit and result buffers without writing the same row. The original
primary sends the two result lines only after its helper signals.
The reducer and RNG are unchanged.

Implementation and CPU checks took 0.05 agent h. Seven CPU tests pass
including the single-visit check for all 16 capacities. A separate
two-thread host harness compiled scan.cpp against synchronous memory
copies and acquire/release flags. It checked both result lines against
the one-processor path on 140 passes with B2, 3, 4, 7, 8 and 16,
including history updates, inactive rows and mixed cutoffs. This CPU
simulation does not verify NoC, fabric or physical L1 ordering.

At 09:14 UTC, estimate 0.08 agent h to add opt-in min-p pruning by
regions and 0.12 agent h to audit 32,768-token time to first token.
The sampler floor is unchanged. On every 16th row of the 512-row short
golden at temperature 0.8 and min-p 0.005, the most loaded processor
on each B16 group would inspect 7,168 values each in pass two after
whole-row pruning. At 128 columns per region those counts become
2,560 and 1,664. At 64 columns they become 1,472 and 960, with extra
reduction and bookkeeping on pass one. Estimated saving 25–45 µs at
B16. The experiment requires 512 B per worker at B16 for 128-column
regions, or 1,024 B at 64 columns, with no additional DRAM transfers.

Staging the `--region 64`, `128` and `256` variants took 0.03 agent h
through CPU checks. The default 1,024-column region keeps the full
scan when the worker holds any eligible value. All seven CPU checks
passed. On 1,024 rows the 64-column variant preserved the greedy winner,
including ties and negative zeros, and on finite rows it matched the
filtered selection for seven cutoffs. Two-thread simulation across
three region sizes also preserved both scan rounds, history updates
and token position inputs on 140 comparisons.

### Device scan measurements

Dual processors passed greedy, card, mixed and unbounded sampling at
B1/2/3/4/8/16 on 1797585494. The B16 card path fell from 283.54 to
161.07 µs and greedy from 136.11 to 84.83 µs. Job 1797585714 matched
all four penalty steps and complete FP32 logits at every bucket. The
128-column region variant 1797585951 passed all four policies at
B1/4/8/16. Card latency was 19.59/34.49/60.05/106.11 µs, greedy
18.07/30.28/49.64/88.96 µs. The single-processor optimized sampler on
the resident B16 trajectory at 1797585318 measured 345.26 µs compared
with 571.18 µs in 1797582713. Comparisons of standalone sweeps and
residency use different logits.

### Time to first token

The 1797576757 uncached sweep sends pre-tokenized IDs. Mean client
minus engine prefill latency includes HTTP, parsing and queue time.
For B1 the duration from first adapter prefill entry through final
adapter prefill return includes asynchronous submissions and the final
blocking logit read. Subtract that duration from the Prometheus
request_prefill_time_seconds_sum delta per request to bound any
recoverable engine-side overhead including host sampling. This interval
can include engine accounting outside the sampler. All times are ms.

| B1 input | Client | Engine prefill | Adapter span | Engine outside adapter |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 92.249 | 86.328 | 73.517 | 12.811 |
| 2048 | 366.152 | 360.771 | 351.664 | 9.107 |
| 4096 | 753.521 | 742.260 | 732.243 | 10.017 |
| 8192 | 1521.234 | 1512.094 | 1501.592 | 10.502 |
| 32768 | 6468.186 | 6457.289 | 6441.452 | 15.837 |

At 32K the first 15 calls queued in 15.28 ms. The last call blocked for
6,426.17 ms, so the gaps between submissions overlap device compute.
The user-visible time outside engine prefill was 10.90 ms including
0.035 ms queue time. At B16 the mean 56.532 s TTFT included 49.752 s
queue time, 6.676 s engine prefill time and 104 ms outside them.
The 32K B16 queue includes earlier prompts and interleaved decode. The
plugin's default inserts at most one decode after two successive prefill
steps to serve already-started requests. Turning that off can stall a
client for almost the duration of 15 further prompts. Leave it on.
The audit took 0.09 agent h, estimated 0.12.

### First-token sampling

The launcher enables `--device-prefill` for compatible modes using
plugin capability `device_prefill_min_p`. Use `--no-device-prefill`
to select the CPU first-token path. The plugin snapshots per-row min-p in the same scheduled
order as temperature and seed. Device sampling runs only for final
prefill rows, with a draw indexed by absolute position end − 1.
Each sampled row uses the B1 sampler, a separate resident policy,
token and position buffer totaling 512 logical bytes, and shared CQ0
scratch. The decode policy stays intact. The new path reads 128 bytes
from one chip in place of 1 MiB of TP4 logits per row.

Both GPQA and SWE set temperature 1, top-p 1 and min-p 0.005.
Earlier runs on d398268 already apply min-p to the first token in
vLLM's host MinPLogitsProcessor and pass it to device decode via
async_decode.py. The stock plugin did not forward a first-token
device min-p threshold, and therefore retained prefill on the host.
At an estimated 8–12 ms saving per prompt, GPQA198 could save about
1.6–2.4 seconds before overlap. The primary motivation is short TTFT.

The launcher disallows combining the new mode with the stand-in,
page-logit audit or device penalty history. Unsupported policies still
select host sampling. A user seed selects position-indexed device RNG
on eligible batches in auto mode. Host-only companions can still cause
a switch to CPU RNG. For controlled CPU seed ownership use
`--seeded-sampling-policy host` on every seeded batch, including decode.
The 0.25 agent h estimate covers the paired trial. Staging, CPU control
and implementation took 0.11 agent h. The plugin host-stub suite passed
56 focused tests. Model checks passed 57 tests with device and vLLM
imports blocked.


In the HTTP qualification, runs 1797586634 and 1797588378 both
matched their own solo and concurrent generations at 16 users with
52 device and two host first tokens. On 128 input tokens, run
1797587615 averaged 71.3 ms B1 and 641.9 ms B16 TTFT, compared with
75.3 and 690.2 ms in 1797587191. These measurements use different
reader placements. Step counts show 52 device first tokens and zero
host in the first case and the reverse in the control. Each final
row counts once, including requests served inside packed prefill.
A resumed prompt contributes once after its final chunk.

At 10:16 UTC, estimate 0.10 agent h to enable the automatic launcher
default, expose both overrides through the sweeps and verify counters.
Implementation and 34 CPU tests took 0.04 agent h. The default excludes
the stand-in, page audit and resident penalty experiments. Explicitly
requesting device prefill for any of these still raises an error.
Prefix caching alone is compatible. The API and evaluation wrappers
pass both overrides through the same launcher.

### Decode interleaving with long cold prompts

The launcher and HTTP wrappers accept `--interleave PREFILL DECODE`.
For example, add `--interleave 1 4` or `--interleave 2 4` to
`serving.spec_sweep` to compare the standard traffic on the same build.
The arguments count scheduler iterations. With both queues ready, the
plugin inserts DECODE steps after PREFILL steps. Omitting the option
leaves the plugin defaults intact (two prefill, one decode). A step
contains only one phase. A single long request without concurrent
decode work gets uninterrupted prefill under every setting.

At 16 users and 32,768 input tokens in 1797585963, all 524,288 input
tokens were computed once across 256 steps, with no host decode or
preemption. The 247 decode steps used buckets 1, 2, 4, 8 and 16 for
16, 16, 32, 64 and 119 steps respectively. Only seven steps had all
16 users active. The earliest and latest admitted requests spent
90.92 and 2.51 seconds respectively between first and final token.
The measured 2.70 tokens/s per user includes prefill interference.
End-to-end throughput was 20.66 output tokens/s.

An illustrative replay starts all requests at time zero. Charge 103 ms
for initial admission, then 5.800 s per prompt from the first observed
prefill. Assign the 16 chunks equal duration, and charge the median
start-to-start interval between consecutive same-active decode steps
for each bucket (8.8, 11.7, 13.5, 17.0 and 24.5 ms). Give each new
request 127 decode steps. For the existing policy the replay matches
every bucket count. The prefill estimate is 92.81 s, decode 4.76 s.
Attribute the remaining 1.47 s to 120 decode-to-prefill transitions
at 12.2 ms each for projections. This residual includes timing noise
and prompt variation. It does not isolate scheduler work.

| Policy | Wall s | Mean TTFT s | Mean completion s | Tokens/s/user |
| --- | ---: | ---: | ---: | ---: |
| 2 and 1 measured | 99.14 | 51.10 | 98.14 | 2.70 |
| 2 and 1 replay | 99.14 | 51.12 | 98.16 | 2.70 |
| 2 and 4 projected | 102.16 | 53.19 | 74.23 | 6.04 |
| 1 and 4 projected | 108.15 | 56.30 | 68.30 | 10.58 |
| 2 and 8 projected | 106.68 | 55.56 | 67.07 | 11.04 |

The computation assumes normal immediate first-token delivery, including
all queueing in TTFT. With four admissions at a time and the current
scheduler, draining each cohort before starting the next projects
101.82 s wall and 63.55 s mean completion. Such a limit would also
reduce concurrency for decode-heavy tasks. A 10% reduction in prompt
work under the current policy saves an estimated 9.28 s. A 20%
reduction in decode duration saves about 0.95 s.

All nine GPQA10 prefill calls in 1797563443 finished their prompts in
one step. With 16 simultaneous admissions and 25 ms decode steps, a
2 and 4 policy can add 21 decode steps before the last admission
(525 ms), and 1 and 4 can add 53 steps (1.33 s). With no prefill
backlog the setting has no effect. The two single-agent SWE runs
1797567445 and 1797570113 had 40 turns spanning 74 prefill steps and
no competing decodes. If other agents continuously decode and these
turns arrive separately, 2 and 4 adds 21 steps across all turns and
1 and 4 adds 129, or about 9 and 55 ms per turn at B8. Such steps
advance other users and therefore do not add directly to eval wall.

At 10:22 UTC, admission analysis was estimated at 0.10 agent h and
took 0.05. The opt-in controls and checks were estimated at 0.08 agent h
and took 0.04. All 35 CPU checks passed with device imports blocked.

### Sampling ownership when requests share a batch

On 18 December at 10:42 UTC the design and review estimate was 0.08
agent h. Source review and log accounting took 0.07. The following
options are design estimates. Only the current `auto` and `host`
policies ship. No raw-logprob extension is enabled.

The plugin selects one sampler per forward. Its documented `auto`
policy preserves device sampling when all relevant rows and features
are eligible. A change in companions can move the entire batch to
host sampling or back. The two RNGs have different algorithms. Moving
between them changes individual draws even when model logits, seed
and requested distribution are identical. A device draw uses both
32-bit seed halves, the vocabulary ID and the absolute position.
A host generator advances on host draws. Seed -1 denotes an unseeded
request in vLLM. Large signed seeds must survive routing unchanged.
Multiple completions (`n`) create multiple rows and do not themselves
require host sampling. Request-order packing, preemption and lane
reuse must preserve the correct RNG for each request.

The device supports greedy and unrestricted stochastic sampling with
temperature and min_p. A stochastic row with bounded top_k or top_p,
structured output requiring a grammar, bad words, allowed-token lists,
a logit bias, a still-active minimum-token restriction, or a custom
logits processor requires host sampling here. Repetition, presence
and frequency penalties require the host by default. The experimental
device penalty mode covers decode only and keeps prefill on the host.
A logprobs request, even with zero alternatives, currently uses host
sampling on TP4. Prompt logprobs are rejected by the TT platform.
A separate vLLM extension selects explicit vocabulary IDs with
`logprob_token_ids`. The current plugin reads `SamplingParams.logprobs`
and the chat frontend can leave it unset in this case. Ordinary top-N
gathering cannot supply those requested IDs. Check this extension
separately before claiming support. None of the 151 requests captured
in 1797566697 exercised it.

The API suite in 1797566697 had 14,817 decode steps. Of the 9,327
host steps, 9,148 involved penalties, 87 logprobs and 92 stochastic
top-k or top-p. That historical workload has only 87 steps potentially
helped by an isolated raw score extension. GPQA, SWE and the throughput
sweep have no logprob requests. Changing score readback alone has no
expected effect on their accuracy or speed. In 1797573293 a seeded,
penalized sequence repeated by itself. A logprobs companion moved
12 of 33 steps to CPU and changed the third token. This evidence
concerns a change in batch composition. Repeatability of a single
request still requires a direct test.

#### Options and expected cost

1. Select `--seeded-sampling-policy host` when consistent host RNG
   ownership matters more than throughput. This is supported today
   in both phases. It applies even to a seeded greedy row and brings
   its unseeded companions along. The historical B8 interval was
   48.47 ms on host versus 22.00 ms on device. Recheck this on the
   current build. A shared RNG policy does not guarantee invariant
   model logits or token IDs across every scheduling change.
2. Pair raw score readback with device selection in both phases
   (estimate 0.3–0.5 agent h plus hardware qualification). The earlier
   isolated decode prototype returns a device-selected token and the
   unmodified FP32 logits. For first tokens, enqueue both reads before
   reusing a row's head output, preserving scheduled order and final
   masks for packed and resumed prompts. Intermediate chunks neither
   return scores nor advance RNG. Fence both copies before gathering
   vLLM raw logprobs, sampled ID, vocabulary rank and top-N on CPU.
   Penalties and filters must leave raw logits intact. Keep non-raw
   score modes, unsupported processors and grammars on the host.
   The proposed decode read costs 1 MiB per padded row, at most
   16 MiB per step, plus CPU log-softmax and ranking. Current overlap
   guards exclude logprobs. The original diagnostic selects device
   penalties and therefore host prefill. It cannot qualify a mixed
   device-prefill deployment. This option covers logprobs companions
   only. It still changes draws with other unsupported companions.
3. Separate row ownership for the lifetime of a request (estimate
   0.7–1.2 agent h plus extensive plugin and hardware checks). Decide
   eligibility from all requested features on admission, retaining CPU
   ownership for requests whose processors may change. When a submit
   mixes policies, preserve the device selection on eligible rows and
   also return untouched logits for host rows. Select host samples
   using their original request generators, penalties, history, masks
   and processor indices. Merge by request ID and restore the complete
   token vector before the next decode. Drain pending readers before
   lane changes or preemption, and rebuild recurrent state, penalty
   history and ownership on resume. This needs a new opt-in plugin
   contract. A model alone cannot safely partition the current batch.
   Budget a full vocabulary readback, host sampler work, forced input
   reload and reduced overlap on each mixed step. The pure-device path
   should retain its current traces. Separate admission queues are an
   alternative, with extra forwards and fairness constraints.

For any prototype, compare seeded solo, seeded with its own logprobs,
and seeded with different companions entering and leaving during both
phases. Include greedy, stochastic top-k/p, penalties, grammar, packed
tails, APC restore, preemption, large seeds, multiple completions and
unseeded diversity. Compare raw metadata to vLLM, including selected
tokens outside top-N and tied ranks. Keep the original API suite and
classifications. First compare logits at a shared fixed token history
to distinguish model drift from RNG ownership. Score-only changes
should preserve those logits exactly. A routing change can alter the
sampled trajectory and hence an individual evaluation result. No
systematic accuracy improvement is predicted.

### Preemption and explicit-ID probes

Estimate 0.12 agent h for a forced KV-pressure HTTP test, a separate
score-ID check and CPU tests. Implementation and 20 CPU checks took
0.06 agent h. Use `serving.check_preemption` with the short goldens
directory and weight cache. It primes two independent ragged prompts
before staggered admission. The requests reach 1,230 total tokens
against 1,088 physical slots including guards. A pass requires restored
prefixes, concurrent decode, a positive preemption counter delta and
a final replay containing generated history. Compare all 224 IDs per
row with cold solo controls and a second pressure trial. The default
runs greedy, large signed-range seeds and mixed penalty/score requests.
A divergence after replay can also reflect numerical differences
between decode and prefill. Retain pressure.json and steps.jsonl.

Use `--mode selected-ids` in its own job. It first obtains ordinary
greedy top scores, then requests one near-top and one excluded
vocabulary ID. The explicit response must include both requested IDs
and the sampled ID, preserving greedy output and any overlapping
scores. A rejection, missing scores or changed token is a failure
of this extension. The original parameter suite remains independent.

### Forced preemption and exact replay, 11:09 UTC

The 1797591760 pressure job measured one preemption per trial, with
cached spans [352,383) and [384,399), then [352,513) on resume.
In both greedy trials and both mixed trials the first difference occurred
on user 0 at generated index 175. All 49 remaining IDs differed. User 1
and both seeded trials were exact. This repeated for device-only and mixed
host/device sampling. The resumed chunk covered 31 prompt IDs and 130 IDs
previously processed by decode. Running those 130 through prefill can
change both recurrent state and attention cache.

The model now requests the plugin's authoritative original prompt lengths,
splits straddling chunks and rebuilds generated history with the existing B1
trace, without sampling intermediate tokens. Only original prompt pages
are eligible for prompt snapshot creation. The dev-only
`--no-replay-generated` negative control retains prior arithmetic and
all output assertions. At roughly 8 ms per decode replay the 130 consumed
IDs cost about 1 s per preemption. Ordinary requests do not take this
path. An active estimate of 0.12 agent h covers the fix, tests and a
second pressure schedule. Through 11:09 the changes used 0.07 agent h.
CPU checks covered masked prefill, a replay split over two submissions,
multiple remapped lanes, absolute page contents and a separate wide
pressure schedule. The latter checks B8 or B16 with four-way packing,
ragged 49–127 token inputs and forced preemption crossing the 128-token
boundary. It checks every ID against serial cold output twice.

### CPU cost of the first GPQA wave

Estimated 0.10–0.20 agent h for investigation and a scoped cache, about 0.08 h actual. In 1797592235, all ten responses match the client log by response ID and a distinct prompt length in steps.jsonl. Approximate each client start from the ASGI completion timestamp less the GPQA client's elapsed time. This uses clocks in the same host and includes small end-of-stream and bookkeeping error. The reconstructed client starts span 21 ms. ASGI receives these requests serially over 949 ms. Mean elapsed times are 494 ms to the ASGI middleware, 2,009 ms there to prefill start, 114 ms until the prefill call returns, and 405 ms until the first nonempty content or reasoning delta. These intervals include queueing and overlap across requests. A returned prefill call can still have pending work. Client mean TTFT was 3.021 s. vLLM's 2.307 s counts from its internal arrival time to its first output token. The 714 ms difference includes roughly 494 ms of frontend admission latency.

A guarded CPU replay through the pinned tokenizer, chat request type and two MistralParser objects per prompt reproduced all ten prompt lengths. An uncached run took 969 ms, with 98% of profiled time in vLLM 0.32.0 streaming_parser_engine._build_drop_info. This function compiles roughly a thousand special-token regexes for each new parser. In a paired rerun, uncached total was 1,023 ms and the prototype cache took 40 ms cold, 3.3–3.5 ms warm. These numbers measure CPU setup only. HTTP gains need a fresh run.

The launcher caches one drop-token mapping and immutable LexerShape in its API process for the pinned Mistral tokenizer and canonical special-token parser configuration. The key uses tokenizer identity and the framework's memoized config object. Parser, lexer, scanner, buffering, tool calls and grammar selection remain per request. Use --no-parser-cache on launch, evaluate or check_api to repeat the control. The CPU check_chat passes interleaved lexer streams against the original parser, including split special-token literals, explicit token IDs, reasoning, different tokenizer objects, alternate config, ordinary text, auto tools and forced grammar cases. All eleven dispatch tests passed. This targets the pinned vLLM implementation and should be rechecked on a vLLM version change.

### Request replay and explicit score IDs

The paired B2 replay test 1797594026 passed both runs in all three modes.
Each trial processed [352,383), [384,399) and [352,513) around a single
preemption, rebuilding 130 generated tokens. The 224 IDs per user matched
the cold controls. The mixed penalty and logprob path used the host sampler
in 223 of 318 decode steps. In 1797594189 B16 repeated greedy and seeded
pressure passed all 128 ID comparisons per request, with five preemptions
per trial, 390–395 generated tokens rebuilt and three or four packed groups.
The active decode bucket reached 16 and the tail reached 1.

The explicit token-score extension produced HTTP 500 in 1797593854.
Upstream CompletionRequest clears the ordinary score width when specific
IDs are present. The plugin previously used only the cleared width, so
vLLM's response formatter indexed an empty score list. The opted-in host
path now keeps request-owned ID lists and copies them into submitted row
order. Zero ordinary score width still forces a host score gather. For
mixed requests, vLLM prioritizes specific IDs over top-k across the batch,
so companion rows receive their ordinary raw top-k IDs in that same map.
The original sampler processes the whole batch in its original order.
No logits, request fields or RNG streams are replaced by the score map.

Estimated 0.15–0.25 agent h for diagnosis, patch and tests. Actual effort
about 0.11 h. Guarded CPU plugin tests passed 63 focused cases. The larger
suite passed 377 with the same six failures in test_sample_time_grammar as
the unchanged 9042cc6 copy. Those fixtures omit requests and the device
grammar error handler. The separate CPU formatter check passed seven
cases, tracing mixed rows through the installed vLLM completion API,
logprob processor and formatter. The standard 20-score cap rejects an
ordinary logprobs=-1 request for this vocabulary. With an unlimited cap,
InputBatch converts -1 to the positive vocabulary width. Full-vocabulary
companions also matched the unmodified top-k path on small CPU fixtures.

The 1797594753 no-cap collision control preempted A at 545 and B at 641.
A reused another prompt through 448 and first diverged from cold at ID
index 180. The single-resume assertion correctly failed on B's extra
resume. The revised probe exercises both cases twice with an explicit
16-decode head start for A. B's 191-output trial ends at position 640
and forces exactly one eviction. The 224-output trial retains the earlier
pressure and requires both individual resumes on the no-cap path. Capping
the hit prevents A from rejoining B early so both capped workloads should
have one resume. All cold ID checks remain in force. Budget 0.06 agent h,
actual 0.04 h. Ten CPU tests passed, including the original four-span
log replayed against the per-resume assertions.

### Preserving seeded device draws in mixed batches

Guarded plugin commit 9042cc6 passes a per-submit seed plan from the
front-packed host route when the model opts in. The launcher now enables
that policy for compatible configurations. Use --no-device-seeded-companions
to restore the previous sampler behavior. The serving.check_mixed
negative control now passes this switch explicitly. It still checks host
companion scores and route coverage. The ordinary test uses the launcher
default without forcing it on. The CLI update and checks were estimated
at 0.05 active agent h and took about 0.03 h.

This policy is disabled with host first-token sampling, an explicit host
seed policy or generated-prefix snapshots. Stand-in, device-penalty and
page-logit audit launches already disable device prefill. Explicitly
forcing an incompatible combination fails validation. On an eligible
host forward the plugin also excludes speculation, multiple ranks,
multi-token output, grammar masks, active token restrictions, bad words,
custom logits processors, non-min_p active processors and non-raw scores.
Only seeded stochastic rows with the full vocabulary, top_p 1 and neutral
penalties use device draws. The ordinary host path still gathers raw
scores for every row requesting them. Host-only companions keep their
own generator states. An unseeded, entirely device-eligible evaluation
does not take this path.

With plugin 6b5d58c, the uncached mixed control 1797594648 differed from
solo on 89/96 target IDs with raw scores, 89/96 when joined with a
companion and 75/96 during staggered admission. With the compatible
policy, 1797595875 matched all 96 IDs in all three cases. The scored
and joined routes each took one prefill and 95 decode draws on device,
and the staggered route took 31 device draws during host sampling. All
host companion IDs and scores matched across jobs. The launcher and
wrapper update passed 35 guarded CPU tests.

HTTP 1797595610 also passed the explicit-ID extension after the plugin
fix. It returned both requested IDs 1009 and 37 at all four steps.
Sampled IDs and overlapping raw scores matched ordinary greedy top-k.
Greedy chunk-128 replay passed both 1797595381 trials. In 1797595975 the
capped collision test matched cold exactly for both workloads twice.
Each trial resumed from 352 through 545 and rebuilt 162 output IDs.

The paired uncapped 1797596241 deliberately failed its final cold-ID
assertion. Both solo baselines matched the capped job exactly. In both
short trials the resumed A incorrectly hit 448 and rebuilt only 97 IDs.
Both longer trials also evicted B, which rebuilt another 192 IDs after a
valid 448 hit on its own 449-token prompt. Every A diverged at generated
index 180 and differed on all 44 remaining positions. All B tokens were
exact. The individual span and replay assertions passed before the final
comparison. The HTTP server closed cleanly.

## Long evaluation capacity and session replay

Estimated 0.17 agent h at 12:38 UTC, 0.06 agent h through CPU checks
and dry run at 12:41 UTC. The analysis preceding implementation took
0.07 agent h. No benchmark score is inferred from the projections.

Run `serving.project_eval --gpqa "$gpqa_early" "$gpqa_latest" --swe
"$easy" "$hard"` with job directories 1797563443, 1797592235,
1797567445 and 1797570113 in order. Times exclude startup, verification
and preemptions. They use measured 1797594523 short HTTP batch timings,
an 8.2 ms single-user estimate, ~6.5% slowdown by 32K and extension
latencies from 1797596132. Each prefill occupies the device exclusively.
Cold 128-row groups on GPQA get no packing credit. There is no device
or network access from this calculation.

With seed 0, drawing 120 queues of 198 completions from each ten-question
sample gives B16 median 1.31 and 1.07 h respectively, versus 1.77 and
1.48 h at B8. The underfilled B16 tail alone costs 904 and 500 s at
the median. B16 p90 peak active tokens are 558,036 and 326,289. Six and
zero queues exceed the 589,312-token pool. These are workload scenarios.
The question mix and rare very long completions remain uncertain.

For SWE, replay 50 copies apiece of each agent, including measured
tool pauses with deterministic ±5% jitter. Each uses its own first ID
to prevent any cross-task hits. Real snapshot matching, pin lifetimes
and replacement run on CPU. Physical KV availability is optimistic.
The measured single-task records used 1,171,648 cached tokens out of
1,281,511. Every available full prompt page was reused. Generated
pages remain private. At B8 with 524,288 BF16 KV slots, the projection
peaks at 458–459K live tokens. With longer trajectories this may cross
the pool. Monitor actual preemptions, saved and skipped states,
recomputed work and tool time.

| Snapshots | MiB per chip | Calls losing some reuse out of 2,000 | Excess tokens | Prefill s | Decode s | Agent h |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 108.375 | 466 | 10,442,944 | 3661 | 5116 | 2.45 |
| 24 | 162.5625 | 125 | 2,704,928 | 2118 | 5185 | 2.04 |
| 32 | 216.75 | 28 | 472,096 | 1676 | 5212 | 1.92 |

Even without skipped saves, fast agents can displace a paused agent's
last usable snapshot. At B8 the extra 108.375 MiB from 16 to 32 slots
may matter more than a small kernel gain. Verify with actual overlap,
especially if scaling to longer histories.

Use `serving.check_turns --load-log "$hard" --cache "$cache"` to test
turnover at B8 with 32 snapshots. Each wave submits eight copies of
one pydata__xarray-3993 recorded turn. Copy zero is unchanged and
copies one through seven prepend that many start IDs for independent
cache keys. These are unscored completions. Five waves provide 40
different prompts from the recorded trajectory, including its original
tool feedback. Submit each prompt again alone and cold. Require exact
greedy tokens, all 144,640 expected warm tokens restored, more than
32 saves, resident device sampling and no redundant prefill.

At 12:50 UTC `serving.project_eval --swe "$combined"` also accepts
the completed simultaneous SWE-short job 1797597639. Allow 0.05 agent h
for multi-task timing work. Active analysis and implementation took
0.04 h. Four CPU checks passed. The B8 projection uses the measured
pause between each agent's HTTP reply and its next request in recorded
sidecars. It predicts 2.30/2.01/1.92 h at 16/24/32 slots. The last
includes 1,572 s prefill and 5,318 s decode, with a projected peak of
378,003 active tokens. A two-task replay recovered the exact 1,024,672
prompt-token hits and estimated 364 s versus 342 s measured.

Of 67 prefill submissions on the simultaneous tasks, 23 interrupted
a continuing decode in 15 gaps. At two users both absolute positions
are observable as minimum and maximum. Count one interruption when
at least one position continues by one across the gap. The gaps
totaled 8.769 s (2.57% of agent wall), median 694 ms, maximum 1.065 s.
For all 37 calls the median gap from final prefill return to first
decode submission was 4.61 ms. The 35 adjacent submissions averaged
4.91 ms. Two waited 352 and 371 ms while another prompt was submitted.
These gaps include asynchronous device work.

Repricing the earlier B16 32K policy comparison at 5.50 s per user
gives 94.33 s wall and 48.57 s mean TTFT for two prefill steps per
decode versus 92.77 s and 47.71 s for four. Omitting all interleaving
would project 91.21 s wall and 46.85 s mean TTFT but withhold an early
user's next token until every prefill finishes. Larger contiguous
prefill groups preserve solo TTFT and extend the interruptions in
concurrent streams. With 4096-row chunks the default two-step
interleave already schedules 8192 prompt tokens between decode steps.

## CPU projection of interleaved prompt delays

Estimated 0.04 agent h. Use recorded SWE arrival order and tool times
to compare one, two or four prefill slices per decode and the cost of
larger prefill chunks. Run on the CPU only. Keep the runner unchanged.

At 13:01 UTC this took 0.03 agent h including six CPU checks.
Use `serving.project_eval --swe .work/1797597639-* --slots 32 --users 8`
from the model directory. Across 100 simulated tasks, 2025 s of decode
had eight active users, 1440 s had seven, 798 s had six and 414 s had five.
The five to seven range accounts for 38% of total wall time. Recovering
0.5 ms per step for those buckets would save about 73 s.

The interleave projection holds the order of admissions fixed. For every
run of prefill slices between decode steps, partition the run at the
specified budget. Charge one slice per 2048 new tokens or final partial
request, including any extra recurrent snapshot tail. Count a pause
only if a decode is outstanding at its start. For each final prefill,
charge the remaining prefill work in that group as extra first-decode
delay. These are device cost estimates. Multiple tiny prefixes may
share a scheduler step, and interleaving can change task arrival order.

| Prefill slices per decode | Extra transitions | Paused s | Pause p95 s | First decode extra mean / p95 s |
| --- | ---: | ---: | ---: | ---: |
| 1 | 2223 | 1558 | 0.572 | 0 / 0 |
| 2 | 860 | 1555 | 1.064 | 0.081 / 0.528 |
| 4 | 254 | 1551 | 2.027 | 0.201 / 1.064 |

Two slices per decode spends ~23% of wall on prefill with other users
waiting for a token. Four would save only ~7 s at 12 ms per transition.
Add `--swe-profile .work/1797598608-* --swe-chunk 4096` for the
4K-capable build. It projects 1.903 h at 4096 versus 1.918 h with
`--swe-chunk 2048` on the same suffix profile. At two slices per
decode the former has a 1.869 s pause p95 versus 1.065 s for the latter.
No scheduler policy, profile defaults or timing point was changed.

## Long evaluator configuration

Estimate 0.04 agent h for a read-only image check, token-budget
verification, launch replay through a mocked server, and explicit
recording of resolved prompt settings. No worker, task, scoring or
sampling changes.

At 13:13 UTC the checks and update used 0.04 agent h. The pinned
Mistral tokenizer with max reasoning gave 78–2,831 prompt IDs across
all 198 GPQA cases (47,796 total, 21 at most 128). A 73,728 context
fits these plus the 65,536 output allowance. At 16 users and 589,312
requested KV tokens, the 512 guard tokens take the pool to exactly
589,824 in BF16. The shared pool cannot fit all users at the cap.
Use `--chunk 2048 --no-prefill-4096 --pack-prefill 4` for the previous
configuration, or `--chunk 4096 --prefill-4096 --pack-prefill 16`
for the large trace. The server manifest now records the resolved
settings and exact arena size even when the options were automatic.

For SWE100, `check_run` verified all 100 prepared image names, ordered
tasks, source tags and layer digests on the local Docker host. Use the
[qualified image manifest](../eval/SWE100.md), 8 users, 131,072 context,
524,288 KV tokens, 32 prefix slots and 2,048-token chunks. Prefix
caching retains prompt-only publication and serial prefill with a 64 MB
trace arena. Passing `--chunk 4096` alone in that profile still uses
2,048-row physical prefill. Explicit `--prefill-4096` selects the larger
trace. Peak observed SWE decode positions in 1797567445, 1797570113
and 1797597639 were 49,487, 60,228 and 57,289. Longer trajectories
can exceed the remaining prompt budget of 114,688 tokens before the
16,384 generation allowance. The official API caps, step limits and
monitoring of failures remain in place.

The B8 reuse trial 1797599075 reached eight simultaneous decodes.
All 40 warm responses agreed with cold controls on 820 generated IDs.
There were 82 saves into 32 slots, 144,640 rows restored, 98,844
computed, zero skipped saves and zero host samples.

## Cold TTFT and queue projections at 13:19 UTC

The combined T4096 and width-16 trial 1797599793 used 162,242,560
of 192,020,480 trace bytes with 1,136,986,112 DRAM bytes free per
chip. Use the HTTP mean TTFT from sweep.jsonl. Subtract the
before/after difference of request_prefill_time_seconds_sum and
request_queue_time_seconds_sum divided by request count. The rest
includes HTTP, parsing and engine overhead. The adapter span covers
the first prefill submission through the last return for each request,
averaged over both repeats. All durations below are ms.

| B1 length | Client | Engine prefill | Adapter span | Client outside adapter |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 68.32 | 63.05 | 60.25 | 8.07 |
| 4096 | 555.73 | 550.12 | 547.37 | 8.36 |
| 32768 | 4765.53 | 4756.21 | 4752.96 | 12.57 |

Seven inter-chunk host submission gaps per 32K request averaged
0.90 ms and can overlap device work. At least ~153 ms must come from
within the adapter span to reach 4.60 s. A larger scheduler budget
than 4096 may combine two 4096 prompts in one step, delaying the first
token of the earlier request until the second finishes. The existing
4096 budget avoids this case. No change to interleaving.

For a second GPQA estimate, use the 198 native prompt lengths in task
order, with completion lengths independently sampled from the same
difficulty in each short run. Use hard graduate for the one unrated
and one post-graduate case. With seed zero, 120 replicates, and the
same continuous-admission model as project_eval, B16 median/p90
estimates were 1.38/1.50 h from 1797563443 and 1.13/1.21 h from
1797592235. The respective p90 peak live KV estimates were 537,334
and 326,909 tokens. One and zero simulated queues exceeded 589,312.
Each difficulty has only three or four source draws. Pinned max-effort
tokenization agreed on prompt lengths with all 20 served requests.

SWE100 has 39/52/8/1 tasks from easiest to hardest. A sensitivity
check fits output and total prompt lengths by difficulty to the eval
skill tables. For each distribution use median times exp(0.5 ×
(log(p90 / median) / 1.28155)^2) as a rough lognormal mean. This
gives 1.58M output and 146.7M total prompt tokens. The B8, 32-slot
replay projection from 1797597639 implies 368 output t/s during
decode and 3472 new prompt t/s during prefill. At those rates, 94%,
90% and 85% reuse take 1.90, 2.37 and 2.96 h. A stress workload
using each difficulty's p90 for every task gives 4.87 h at 90% reuse.
These are sensitivity checks. Tool delays and cache evictions may
change those rates. Startup and verification are separate.

## Intermediate prompt trace

Estimate 0.08 agent h. In the B8/32 replay at 1797597639, 482 of
5312 physical prefill operations have 513–1024 valid rows. A new
T1024 trace would eliminate approximately 494K padded rows across
that 100-task projection. Interpolating suffix times from T512
and T2048 projects ~55–98 s saved on ~1.92 h. The difference depends
on decode ordering, snapshot eviction and how quickly performance
reaches the streaming rate. Keep the trace off by default until
validating every stage on hardware.

Implementation 0.08 agent h. Use `--prefill-1024` with the same
scheduler chunk setting to add the physical T1024 graph. The
automatic budget grows by 16 MB per chip. No longer-lived activation
storage is added. CPU validation passed 66 tests, including both
projection schedules and trace sizing. A mock of `Prefill.run`
verified the selected last trace for every length 1–4096 after
65,536 tokens with both T2048 and T4096 physical maxima, with and
without the intermediate trace. This checks dispatch only. Validate
served cold vs repeated SWE turns and physical timing separately.

## Physical KV pressure

Estimate 0.12 agent h to test the retention model, review launch
options and check long-eval capacity against the selected tasks.

At 13:56 UTC implementation and review took 0.10 agent h. Use
`serving.project_eval --swe "$short" --users 6 8 10 12 16 --slots 32
--swe-pressure --swe-prompt-scale 1 1.25 1.5` with job 1797597639.
The CPU model reserves a full reply and guard page on each admission.
It recycles free pages in age order and suffix before prefix, as in
vLLM's single-type KV manager. Inactive requests can lose prefix KV
even when a GDP snapshot survives. Only the previous turn of the same
task is considered. A fresh agent always has a distinct first token in
this simulation. No live request is evicted. Overcommitted scenarios
therefore quantify pressure and do not predict real preemption time.

| Prompt multiplier | Users | Peak active tokens | Overcommitted admissions | Turns losing physical KV | Restored | Agent h |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 6 | 296019 | 0 | 0 | 90.89% | 2.316 |
| 1 | 8 | 378003 | 0 | 0 | 90.31% | 1.919 |
| 1 | 10 | 498191 | 0 | 0 | 88.44% | 1.980 |
| 1 | 12 | 578186 | 52 | 83 | 79.34% | 2.068 |
| 1 | 16 | 709606 | 753 | 870 | 34.20% | 3.188 |
| 1.25 | 8 | 463493 | 0 | 0 | 90.27% | 2.002 |
| 1.50 | 8 | 557103 | 50 | 68 | 86.87% | 2.267 |

The stress cases duplicate every fourth or second prompt ID, including
in later turns, to preserve shared histories. They leave output counts
and tool pauses alone. Peak active tokens include one guard per live
request. Overcommit uses page-rounded reservations for the whole reply.
The actual workload could vary substantially with agent behavior.

### First prompts, caps and accounting

Use only the 100 prepared `agent_dataset/test.json` records matched by
instance ID to `swe100-astra-r1.json`. Take the first system and user
messages from both SWE-short 1797597639 trajectories and replace the
problem statement in the user message. Both templates were identical.
The pinned Tekken tokenizer and native chat request with mini-SWE-agent
2.4.6's BASH_TOOL, parallel tool calls and max reasoning reproduced
all 1167 and 1335 first-prompt IDs in those two raw logs. Applying
the same template to the selected 100 tasks gave 153983 input tokens,
minimum 1113, lower median 1444, p90 2138, p95 2248 and maximum 3203.
89 fit a single 2048-token scheduler slice. The other 11 need two.
The estimated first-prompt time totals 41.24 s including 97
post-snapshot tails, versus 39.62 s when repeating the short tasks.
These measurements exclude follow-up tool output and generated text.

The planned SWE launch uses 8 workers, context 131072, 524288 BF16
KV tokens, 32 snapshots and 2048-token chunks. Evaluation passes the
user count to the fresh agent manifest. The preparation-only manifest
used four workers. The harness permits 250 agent calls per task,
16384 output tokens per call, 1800 s per request, two model attempts
and 2 h per task container. vLLM caps output at the remaining context
so prompts beyond 114688 tokens have less than 16384 available.
The GPQA launch at 73728 context leaves room for all 65536 requested
tokens, even at the measured 2831-token maximum prompt. Its 120 s
timeout applies to stream inactivity.

The scan always keeps `output_cap` on a length finish. It adds
`context_limited` only if prompt plus output consumes the configured
context and the saved request asked for more. Neither changes scoring.
76 CPU tests passed. Re-reading the evaluation step log after the
probe offset reproduced every server counter for 1797597639 and
1797592235. The SWE run logged 37 replies, 1126765 prompt tokens,
1024672 restored and 39169 generated. GPQA logged 10 replies, 1916
prompt and 118873 generated. Both matched client counts, with zero
excess prompt computation, host-sampled rows or preemptions.

### Reading a running evaluation

Estimate 0.08 agent h, implementation and CPU checks 0.05 h. For a
read-only snapshot run `python -m models.autoports.nemochonk.serving.progress
"$job" --steps 4096 --stale 120`. This command needs only local job
files. It does not open the reply bodies or contact the server. It
omits probe steps and ignores a final unfinished JSONL record. A
prediction index being rewritten may briefly show zero logged tasks.

The client counts cover completed GPQA records or successful SWE
responses, including agent turns missing from the trajectory. SWE
tasks logged counts entries in the agent prediction index. The server
section covers flushed request metric records. Missing TTFT or
preemption evidence remains unknown. The recent window shows submitted
decode rows per second of elapsed time, including intervening prefill
and tool delays. This can include in-flight work and must not be used
as completed client throughput. An open capture and no adapter return
for the stale interval warrants investigation. A long prompt can
legitimately keep an adapter call active. No warning initiates a reset,
sends a request, changes a score or modifies any job file.

79 CPU tests passed, including a torn client record, a long step
line crossing a read boundary, ongoing and completed tool requests,
absent legacy active counts and a missing timing record. Full-window
summaries reproduced the available adapter prefill and host counts
in 1797563443, 1797567445, 1797592235 and 1797597639.

### Long-run launch budget

Estimate 0.08 agent h. For a fixed GPQA selection, check the entire
native input plus requested output fits before reserving server
memory. The previous lower bound left room for only a single input
token and allowed vLLM to shorten generations silently.

At 14:11 UTC, implementation and host validation took 0.05 agent h.
Both the direct-script and package imports share the same GPQA
selection and seed 20261202. The prelaunch guard tokenizes these prompts
using the pinned native chat template at max effort, records only the
budget in server.json and rejects insufficient context before server
startup. Both CPU dry-run selections were byte-identical and the
prompts and manifests agreed with the prior evaluator after excluding
the output directory. All question lengths matched both 10-task
request logs. 80 CPU tests passed, including one token below and
exactly at the required context.

| Task set | Prompts | Minimum | Maximum | Total input | Required context |
|---|---:|---:|---:|---:|---:|
| GPQA-10 | 10 | 131 | 263 | 1916 | 65799 |
| GPQA-198 | 198 | 78 | 2831 | 47796 | 68367 |

For the 16-worker GPQA command, context 73728 leaves 5361 unused
positions even on the longest question with a full answer. Request
589312 KV tokens. The extra 16 pages make 589824 physical slots at
the BF16 threshold. This is a shared pool, so sixteen simultaneous
maximum-length answers can trigger preemption. At the 4096 scheduler
slice the ordinary BF16 profile includes width-sixteen packing in a
192 MB trace reserve. At 2048 the reserve is 160 MB. The SWE command
above uses 524544 physical slots with the extra eight pages. Prompt-only
reuse keeps the serial T2048 path and a 64 MB trace reserve, or 80 MB
with the extra T1024 graph. Neither benchmark should inherit the job
runner's 600 s timeout. Select a supervised timeout covering projected
service wall time plus warmup and variation. The watchdog and normal
server shutdown remain active. Verify SWE separately after the agent.

### Intermediate prompt measurements

At 14:23 UTC 1797603646 used 8 lanes, context 131072, 524288
requested BF16 KV tokens and physical sizes 128, 512, 1024 and 2048.
The standard 149 KiB dispatch ring passed the static CB checks.
The traces used 58359808 bytes per chip. With 112 MB reserved for
traces and no serving snapshots the allocator reported 1617856512
bytes free. The two trials and eager route recording agreed exactly
on final logits for every extension below. This checks repeatability
at each size. The different sizes process different numbers of tokens.

| Prefix | T128 ms | T512 ms | T1024 ms | T2048 ms |
|---:|---:|---:|---:|---:|
| 4096 | 65.309 | 122.098 | 188.189 | 316.892 |
| 32768 | 78.900 | 163.519 | 269.514 | 479.277 |
| 65536 | 86.160 | 181.300 | 308.024 | 551.663 |

Replay the 1797597639 SWE-short pair using
`serving.project_eval --swe "$short" --users 8 --slots 32
--swe-pressure --swe-prompt-scale 1 1.25 1.5 --swe-profile "$suffix"`
with job 1797603646. Adding `--swe-1024` reduced the seed-zero
projection from 6883.11 to 6794.46 s. At 1.25 times prompt length
the projected benefit was 82.31 s. At 1.50 times length both workloads
exceeded the physical pool, so their 18.68 s difference excludes
actual preemption and replay. CPU review took 0.01 agent h.

### Served T1024 suffix check

Job 1797605333 used `serving.check_turns --load-log` on 1797570113,
with `--prefill-1024`, the 2048-token scheduler slice, 149 KiB
dispatch ring, 32 snapshots, eight users, 131072 context and 524288 KV.
After B8 capture 58359808 of 80019456 trace bytes were occupied per
chip, with 1422538752 DRAM bytes free. All 40 warm requests matched the
40 cold requests and both sets matched job 1797599075 by prompt SHA256
and all 820 generated tokens. The warm passes restored 144640 tokens,
computed 98844 and saved 83 snapshots without skips. Peak decode was
eight. The server sampled all 80 first tokens and all 912 decode
steps on device.

The warm client interval fell from 26.275 to 24.675 s and the cold
interval from 49.779 to 47.611 s. Summed host intervals for warm
prefill calls fell from 18.529 to 16.176 s. These are whole-run
comparisons across revisions and slightly different batch schedules,
including 16 vs 17 warm suffixes of 513–1024 tokens. Use the isolated
extension timings above for the T1024 effect. CPU comparison and review
took 0.02 agent h.

### Evaluator profiles

Estimated 0.06 agent h. Implementation and 81 CPU checks took 0.04 agent h.
Only `serving.evaluate` applies these defaults. The public launcher,
API checks and probe geometry are unchanged.

| Tasks | Users | Context | Requested KV | Chunk | Snapshots | Prompt traces | Trace MB |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| SWE easy, hard, short, 10 and 100 | 8 | 131072 | 524288 | 2048 | 32 | 128, 512, 1024, 2048 | 80 |
| GPQA 10 and 198 | 16 | 73728 | 589312 | 4096 | 0 | through 4096 with 16-way packing | 192 |

Explicit options win. For the SWE control use `--no-prefill-1024`. A
smaller explicit trace budget or scheduler slice of 512 tokens or less
also suppresses the automatic intermediate trace. Explicit cold packing,
a KV pool beyond the snapshot budget or a scheduler slice shorter than
one page disables automatic snapshots. Select `--prefix-slots 0` for a
cold control. Explicit incompatible options still fail launch checks.
The tests resolve each task's recorded flags through the server CLI
without starting a server, including old profiles and the 64 MB control.

### Idle short prompt admission window

Estimated 0.15 agent-hours, actual 0.14 including timing analysis and CPU checks.
The B16-capable 1797605836 server ran one active user. Client / engine TTFT,
queue, engine prefill and first-to-last generator spans in milliseconds were

| Tokens | Client | Engine | Queue | Engine prefill | Generator |
| --- | --- | --- | --- | --- | --- |
| 128 | 66.86 | 64.32 | 0.035 | 62.49 | 60.28 |
| 4096 | 559.06 | 556.31 | 0.033 | 553.42 | 551.28 |
| 32768 | 4777.46 | 4770.58 | 0.053 | 4764.22 | 4759.91 |

Seven asynchronous 4096-token submissions overlap 5.90 ms of scheduler gaps.
Only 17.55 ms lies outside the generator at 32K, compared with 12.56 ms
in 1797599793. Startup took 21.51 s including 21.33 s of compilation.
Trace use including prefill at B1 was 146,808,832 B, then 149,766,144 /
153,051,136 / 157,122,560 / 162,373,632 B after B2 / B4 / B8 / B16.
29,646,848 B of trace and 1,136,953,344 B of ordinary DRAM remained.
1797605713 without packing captured 74,948,608 B with a different KV pool.

For 16 cold simultaneous 32K / 128 requests an eight-chunk projection
uses the measured 4759.91 ms/user, chunk weights from 1797607711, 103 ms
initial admission and 12.2 ms/switch inferred from 1797585963, and decode
buckets 7.85 / 11 / 12.5 / 16.2 / 22 ms. Estimated wall / mean TTFT /
maximum decode interruption in seconds are 80.57 / 41.38 / 1.26 for
the current 2p1d, 79.81 / 40.97 / 2.47 for 4p1d, 80.20 / 41.20 / 2.47
for 4p2d and 82.08 / 42.20 / 0.66 for 1p1d. The small projected wall
gain from four consecutive prefills would nearly double decode pauses.

Short B16 waves in 1797600512, 1797602098 and 1797604014 split six times
as 1 + 15 and once as 2 + 14. One-row prefill took 59–65 ms, 15 packed
rows 445–451 ms. A full group could save roughly 55–60 ms of wall time
and 31 ms of mean TTFT if arrivals overlap at the API before scheduling.
The first user trades its ~60 ms prefill for the full group duration.

Use `serving.check_packed --pack-prefill 16 --chunk 4096 --prefill-4096
--coalesce-ms 8` to compare greedy and seeded IDs with cold serial requests
and time B1/B16. Zero retains the plugin's scheduler. With packing
and sufficient token budget a model-local scheduler can defer a fresh
short wave until width or a single deadline, polled by the engine loop.
A byte in the private launcher directory counts concurrent completion POSTs
before first response body. Singletons have no intentional delay. If the
next POST arrives too late to be visible there is no gain. Active work,
cleanup, forced modes, preempted and partial requests bypass the window.
The hint never controls queue ordering, token counts or KV ownership.
CPU tests cover prompt boundaries, cancellation, deadline, forced mode
restoration and CLI gating.

1797609147 used an eight-millisecond window and completed all five B16
waves in full 16-row groups. Both seeded and greedy comparisons were
identical to serial cold requests, 4096 generated IDs across both checks.
Three timing repetitions measured 67.73 ms mean TTFT at B1 and 460.12 ms
at B16. B16 aggregate wall throughput was 618.71 tokens/s. The earlier
1797600512 run measured 69.82 / 509.85 ms and 599.26 tokens/s. These
observations include changes in model kernels between revisions.

The default is now 8 ms for 16 packed lanes, a chunk of at least 2048
tokens, host penalties and no prefix audit. Packing already requires the
full model and no APC. Smaller or disabled packing retains the original
scheduler. Explicit zero survives launch, evaluation and sweep wrappers.
The resolved option is recorded even when zero. Estimated 0.04 agent h,
actual 0.04 for the default and replay checks.

### Ordered GDP inputs on the serving path

Budget 0.10 agent hours, actual 0.10 through the CPU checks. The optional
`--shadow-v` sets ordered GDP mode 5658840892669947 for every GDP layer.
Layer zero stays BF16. Each later GDP layer keeps one BF16 value stripe
per bank, carries a BF16 copy of three rounded tiles for wide prompt reads
and paces its output. The worker checks all 32 GDP layer layouts. This
setting composes with `--dual`, the `--bf16-million` KV
override for split weights and packing. Ordinary T128 and serial GDP
inside a packed prompt use 32 readers. Segmented `--pack-gdp` uses the
2048-row path with 38 readers. HTTP checks for mixed lengths require
evidence that the packed step spans one or more longer requests.

The useful BFP8_B input columns across 31 layers are 104,284 at decode
and T128, 81,840 for ordered four-tile panels. Against BF16 these save
586.60 and 460.35 microseconds respectively at 512 GB/s per chip. The
one-read prompt floor adds back 126.25 microseconds when the wider
physical bucket is selected. The grade thresholds retain their own
specified bandwidth convention. The suffix probe reads actual KV tensor
width so a million-token BF16 arena and a compact arena account correctly
even at identical logical capacity.

104 CPU tests passed including opt-in, opt-out, packed mode, malformed
layout and the T128/129 boundary. Separate isolated checks of the suffix
calculation covered both tensor widths, the ordinary and directed modes,
and a later-layer mode override. Device qualification remains separate.

### HTTP timing controls

Budget and actual 0.07 agent hours. This CPU-only check is separate from
the launcher, grading and device tests. Run the modules from the model
package with the saved sweep directories. For example,

```sh
python -m models.autoports.nemochonk.serving.proxy "$M"/.work/1797609147-* \
    --users 16 --backtest "$M"/.work/1797613888-*
python -m models.autoports.nemochonk.serving.proxy "$M"/.work/1797613888-* \
    --users 16 --prefill-ms 326
```

Each wave must have complete client timings, one cold prompt step, full
decode occupancy, device sampling, contiguous contexts and matching
Prometheus counts. The control preserves the baseline client time outside
the adapter prefill, the difference between each post-first-token interval
and the adapter submission interval, and the remaining tail of each
concurrent wave. Supply `--submission-ms` for a projected change to that
interval. Each estimate assumes these overheads stay fixed. This rules
out using it to estimate long staggered admissions or an altered
scheduler. The recorded settings help identify changes to that assumption.

Using the second run's adapter timings alone to predict its HTTP times
from 1797609147 yielded the following errors against 1797613888. The
two runs also differed in coalescing delay and expert storage.

| Users | TTFT error (ms) | Post-first step error (ms) | Wall error (ms) |
| ---: | ---: | ---: | ---: |
| 1 | −0.57 | −0.0084 | −1.61 |
| 16 | −8.84 | +0.0131 | −7.06 |

The control rejected the fragmented B16 waves of 1797612128. The second
example is hypothetical. A 326 ms adapter prefill and unchanged B16
submission rate imply a 354.34 ms client TTFT and 652.44 aggregate
tokens/s over the wave. Only an actual HTTP run qualifies for reporting.
109 CPU checks passed including malformed, interrupted and partial waves.

### Optional release check

Estimate and actual 0.06 agent hours for a CPU-only preflight. The pinned
snapshot manifest records SHA-256 digests of the three small metadata
files and four safetensors headers. The optional full digests come from
the pinned Hugging Face cache's content-addressed blobs. The quick
check passed on 63,290,582,542 bytes of declared shard storage. It reads
only metadata and headers. The full hashing path was tested on small
fixtures including a same-length payload corruption. A full scan of the
large shards was deferred to avoid competing with reference checkpoints.

The check also verified that the installed launcher dependencies consume
the five patched plugin capabilities. It ran the actual CPU sampling
planner for a reordered pair of requests with seed 7 and min_p 0.005,
checking that top-k restrictions exclude the second request and that
a partial prompt excludes the first. It disables plugin discovery and
blocks device imports. The launcher never calls it automatically.

## Optional 256-row prefill

Estimate 0.09 agent h, actual 0.09 through the CPU checks. Of the
first 198 GPQA prompts, 118 fit 129–256 rows, including nine of the
ten smoke prompts. A direct physical 256-row program avoids padding
these lengths to 512, including the suffix of a longer prompt.
The useful FPU floor is about 5 ms at 256 rows. At 25–38 ms saved
per qualifying prompt the initial wave would save about 3–4 s over
the full set. These are estimates pending device timings.

Use `--prefill-256` for the experimental physical trace. Service and
evaluation defaults remain unchanged. Budget 16 MB on top of other
traces (208 MB for the 16-user GPQA configuration and 96 MB for the
8-user prefix-enabled SWE configuration). Select `--swe-256` for
the CPU suffix projection. The serving CPU run passed 112 tests,
including all eight prompt trace combinations and size guards.

Dense uses four panels. The 32-reader GDP program and the embedding
link count are as at 128 rows. MoE stays on 32-row partitioned expert
groups and the inherited read channels, with space for 576 groups.
At standard BF16 context above 32K the DSA stage chooses one window
of 256 rows and two query groups with two shards across 64 workers.
The split suffix supports this layout explicitly. Historical layer
check 1797576745 passed the smaller DSA program against two 128-row
pieces including a 32K prefix. Rerun the full model against 512-row
padding, since the DSA schedule and surrounding layers have changed.

## Opt-in million-token page permutation

Estimated 0.10 agent h and 0.07 h actual including the CPU tests.
1797616451 measured 516.309 µs linear, 429.876 µs XOR and 432.855 µs
interleaved in the isolated attention layer. Across eight layers this
suggests 0.69 ms per step of possible savings before any other effects.
Cold prefill, prefill IO and integration costs need separate validation.

Use `--page-order xor` with `serving.spec_sweep --profile million`,
`serving.launch` or `serving.accuracy`. For the direct cold timing probe
export `NEMO_PAGE_ORDER=xor` on that job. All layouts in
`tt.page_order.LAYOUTS` require B1, context 1048576 and 32768 usable
pages plus the null page. The flag is off by default. The scheduler
table in `tt.bench_prompt` is seeded and shuffled by default even with
the variable present. Add `--linear-pages` for ascending scheduler IDs.
Compare both variants to a matching unpermuted baseline with `--exact`.
Teacher forcing keeps its seed-173 shuffle. Accuracy and cold timing
use the same table generator and the same TT adapter as service.

vLLM reserves physical block 0, allocates at the front and returns
uncached blocks in reverse order to the front. A warmup with 128 prompt
and eight completion tokens can therefore leave 5,4,3,2,1,6,… as the
next request's IDs. The permutation is attached to the cache arena,
independent of absolute positions, allocation order or request owners.
It fixes zero and any pages beyond ID 32767 including the final live
ID 32768. No `roll` is needed. The scheduler, block manager, hashes,
pinning and cache-hit audit continue to use original IDs. The 1M arena
exceeds the current prefix budget. Neither snapshot storage nor page
allocation changes. Both DSA cache tensors use the same translated IDs.

The host keeps one 131076-byte int32 table. A single-thread CPU probe
of 32768 IDs took 13–14 µs with `index_select`, versus 4–5 µs to copy
the ordinary table, or under 6 ms extra for 512 prefill chunks. Upload
size is unchanged. The same helper covers the synchronized layer profile
and suffix replay. The traced decode path visits it only when full inputs
or the page table are reloaded. CPU checks cover the five layouts,
first and subsequent owners, final and null IDs, reversed and shuffled
pages, noncontiguous views, zero padding, page-only reloads and no table
lookup or upload on a resident step. 115 tests passed with TT disabled.

## Shared W1 and split experts in HTTP comparisons

Estimated 0.15 agent hours, actual 0.13 through CPU checks. The
`--shared-w1` option selects 0 for BF16, 1 for native BFP8_B decode
at B1 or 2 for native reads at all decode batch sizes. Both reduced
modes use BF16 prefill copies rounded to BFP8_B. CLI choices override
`NEMO_BFP8_W1` in both the direct comparison and the vLLM worker.
`--protect-shared` keeps checkpoint layers 32, 36, 41 and 45 in BF16
including their prompt weights. These are execution positions 33, 37,
42 and 46 in the hybrid layer pattern. The adapter checks each native
weight and the batched reader setting before warmup. The useful read
floor at 512 GB/s drops by 0.16128 ms per native decode step for 28
layers or 0.13824 ms for 24 layers. Prompt read bytes stay constant.

`--dual` selects the separate lossless split expert format. Match
1797617933 with two phases on decode and prefill, source-only changes,
balance 0 at all sizes and VC one from 512 rows up. Check
`serving.spec_sweep GOLDENS --dry-run` with the selected flags before
measurement. Both the per-point and concurrent HTTP accounting handle
the shared W1 modes. The concurrent report also counts actual split
expert bytes, shadow GDP columns and BF16 million-token KV when selected.
123 CPU checks passed under the default environment and with
`NEMO_BFP8_W1=2`. A served run is still needed to qualify each choice.
