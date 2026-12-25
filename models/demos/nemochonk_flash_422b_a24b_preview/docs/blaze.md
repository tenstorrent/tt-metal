# Blaze pipeline and d-gen handoff

[Flash prefill](../README.md) · [Environment and setup](../README.md#reproduce-the-results)

Start with [the staged inputs](#blaze-dispatch). Run F1 on two ranks first.
The short and long timing profiles have separate baselines. The live handoff
requires a compatible decoder in addition to the prefill worker.
Use the [layer checks](layers.md#isolated-and-packed-layers) to isolate a failure.

- [Two-rank integration](#two-rank-integration)
- [Generate a local answer through prefill](#generate-a-local-answer-through-prefill)
- [Time an exact input length](#time-an-exact-input-length)
- [Run the shared worker and producer](#run-the-shared-worker-and-producer)
- [Compare a CPU continuation across KV Manager](#compare-a-cpu-continuation-across-kv-manager)
- [Test the actual producer readback](#test-the-actual-producer-readback)
- [Single-Galaxy CI](#single-galaxy-ci)
- [Compare the 56,320-token performance runs](#compare-the-56320-token-performance-runs)
- [Blaze dispatch](#blaze-dispatch)
- [Match the Mistral Large 4 long-context probe](#match-the-mistral-large-4-long-context-probe)

## Two-rank integration

The two 4×4 ranks use the shared K3.1 and GLM 5.3 D2D relay by default.
Both ranks open a 7,232-byte fabric payload. The 5,632-channel activation
width is a separate socket parameter. Use `TT_METAL_FABRIC_DISABLE_INTERMESH_VC=0`
on the launcher for a matched control. Verify the active mode in both rank logs.
The seam test reuses the same endpoints for three transfers, changes the payload
and metadata each time and checks the final token of a 1M slot. Check shutdown
logs in addition to the assertions.

Use the standard host-specific two-rank binding on an idle Blackhole Galaxy. The launcher copies that binding and applies the Flash manifest to its global environment. This replaces the donor’s 20,480-position allocation with the 1,064,960 physical positions required to hold 1,048,576 logical tokens. Both stages use the Y line for SP and X ring for TP.

```bash
bash "$pkg/scripts/galaxy.sh" python3 -m pytest "$pkg/tests/pipeline/test_seam.py" -sxq
PREFILL_FORWARD_TOKENS_BUDGET=10240 bash "$pkg/scripts/galaxy.sh" python3 -m pytest "$pkg/tests/pipeline/test_seam.py" -sxq
bash "$pkg/scripts/galaxy.sh" python3 -m pytest "$pkg/tests/pipeline/test_blaze.py" -sxq
M5_EAGER_TIMING_RUNS=3 PREFILL_FORWARD_TOKENS_BUDGET=10240 bash "$pkg/scripts/galaxy.sh" python3 -m pytest "$pkg/tests/pipeline/test_blaze.py" -sxq
```

When `M5_EAGER_TIMING_RUNS` is positive, the two-rank test also warms each request mix and reports median elapsed time for full chunks of seeded token IDs. The interval starts after token upload and ends after both stages synchronize. It includes the seam and completion barrier. It excludes per-layer diagnostics, host acknowledgments, pipeline overlap and decode service. Failed checkpoint comparisons remain failures after timing.

The seam check exchanges three BF16 residual planes and fixed-width metadata. The two-rank layer test requires the checkpoint and [reference prefix](layers.md#isolated-and-packed-layers). It builds the table from gathered device layouts and uses Blaze's completion sink. The sink synchronizes before each callback. Device acknowledgments use the shared ordered send operation and one record per live chunk per layer. An empty lane performs no state update. A zero start resets the slot, and a continuation requires the recorded tile-aligned prefix. Importing a different prefix requires restoring its GDP history and carry before accepting that offset.

With a full 2,560-token first chunk in `M5_GOLDEN`, add `M5_CHECK_F4_LAYERS=1`
to the 10,240-token command to compare packed execution with serial execution.
Each layer runs on its own recorded input using the same resident weights.
Slot 15 holds the serial result. Slots 14 through 11 receive identical inputs
in one packed forward. The test reads back every state field, verifies that
slot 15 remains unchanged and scores each lane against both references.
The serial stream limit is 1% normalized RMS error as in `test_packed.py`.
The checkpoint and state checks retain the 0.99 PCC and 10% error limits.
For each MoE the test also puts the head's routing records back into token
order and requires identical expert IDs and BF16 coefficients in every lane.
Flash opts into four MoE head row blocks, one per lane, preserving the serial
TP reduction order. Dispatch, experts and combine still run once per packed
forward. Other models retain the automatic head planner. The dense FFN
runs the existing fused F1 projection on each contiguous 640-row slice per
SP rank. Its block test checks four distinct inputs against serial execution.
The subsequent chained forward records the first divergence between lanes.
All of these synchronous observations are outside the timing loop.
`scripts.evidence.pipeline_results` requires 1,088 checks per reference
and all 156 cross-lane measurements when these controls are requested.
Each of the 36 serial placement reports requires four matching routing rows.
A changed routing record or any nonzero cross-lane difference fails the control.

### Generate a local answer through prefill

Use a local checkpoint with its tokenizer and chat template. The Galaxy runs
both stages, including the last residual and the full device vocabulary head.
Each step replays the growing prefix from position zero. The next token is
the greedy choice for the last valid row. Only the prompt and already
generated IDs enter the next step. Stop at EOS or the requested token limit.

```bash
PREFILL_HF_MODEL="$M5_CHECKPOINT" PREFILL_FORWARD_TOKENS_BUDGET=2560 PREFILL_USE_TRACE=0 \
    bash "$pkg/scripts/galaxy.sh" python3 -m "$mod.tests.pipeline.generate" \
    --prompt "What is the capital of France" \
    --prompt "A warehouse starts with 238 usable sensors. It ships 7 boxes of 18 sensors each. A customer returns 9 working sensors. A delivery adds 4 boxes of 15 sensors each, but 6 of the delivered sensors are damaged and unusable. The warehouse must keep a reserve of at least 25 usable sensors. What is the largest number of additional full boxes of 12 sensors it can ship? Return only a JSON object with integer fields usable_before_shipping, boxes, usable_after_shipping and a boolean field one_more_allowed. Count only usable sensors." \
    --max-new-tokens 512
```

The input length includes the chat template. Every model input must fit
one 2,560-token chunk. A reply with `"eos": false` hit the limit. The
generated token count excludes EOS and includes the model's thinking
tokens. The response field contains only the visible answer.

The first local run answered “The capital of France is **Paris**.” It used
21 input tokens and 47 forwards through EOS. The second took 131 input
tokens and 124 forwards. Its JSON returned 175 usable sensors, 12 boxes,
31 remaining and `false` for one more box. The arithmetic is
238 − 126 + 9 + 60 − 6 = 175. Shipping another box would leave 19,
below the reserve of 25. These checks cover greedy generation through
prefill. Measure serving throughput with the worker below.

### Run the shared worker and producer

Use a private directory visible to both ranks for the table, physical device map and descriptor. The runner rejects a per-host table path for multi-rank jobs. Use a unique service ID for each job. In both shells set the same `M5_CHECKPOINT`, `TT_D_GEN_HOME`, `PREFILL_TTNN_CACHE`, `shared`, `run_id` and `M5_GOLDEN`. The latter must contain a complete replay for the prompt, including `metadata.json` and a final layer record for each layer. The reference writer creates this metadata from the same token IDs as the manifest.

```bash
umask 077
mkdir -p "$shared/$run_id"
export PREFILL_HF_MODEL="$M5_CHECKPOINT" PREFILL_MODEL=mistral_5_flash
export PREFILL_SP=4 PREFILL_TP=4 PREFILL_CHUNK_SIZE=2560 PREFILL_MAX_SEQ_LEN=1064960
export PREFILL_FORWARD_TOKENS_BUDGET=2560 PREFILL_USE_TRACE=1 PREFILL_LAYER_ACK_D2H=1
export PREFILL_H2D_SERVICE_ID="$run_id" PREFILL_LAYER_COMPLETION_RING="/${run_id}_ring"
export PREFILL_MIGRATION_EXPORT_TO_FILE=1 PREFILL_MIGRATION_TABLE_PATH="$shared/$run_id/kv.pb"
export PREFILL_MIGRATION_DEVICE_MAP_PATH="$shared/$run_id/mesh.json"
export PREFILL_MODEL_DESCRIPTOR_PATH="$shared/$run_id/descriptor.json"
```

The Flash writer appends the global layer and the device ring sequence to each three-word acknowledgment. These five words still use one 64-byte D2H FIFO page. Rebuild TTNN and its Python bindings together. Run `tests/ttnn/unit_tests/base_functionality/test_layer_ack_service.py` on the Galaxy before accepting the transport. The ring sequence restarts with the service, so a worker restart also requires a fresh completion ring and a drained producer.

Start the worker on the Galaxy. The Flash manifest allocates 16 full-depth slots.

```bash
bash "$pkg/scripts/galaxy.sh" python3 -m models.demos.common.prefill.runners.prefill_runner
```

Once both ranks have entered the request loop, submit one user from the second shell. The producer reads each layer's state through the exported table. It fails on missing records, mismatched prompt tokens, nonfinite values, PCC below 0.99 or NRMSE above 0.10. A storage-control replay has its own verdict. Use the unmodified checkpoint replay for the quality gate.

```bash
PREFILL_NUM_USERS=1 PREFILL_PRODUCER_SLOT_TRACES="$M5_GOLDEN" PREFILL_SEND_SHUTDOWN=1 \
PREFILL_PRODUCER_DRAIN_ACKS=1 PREFILL_PRODUCER_CHECK_PCC=1 PREFILL_PRODUCER_MAX_REQUESTS=1 \
    python3 -m models.demos.common.prefill.runners.prefill_producer
```

For a transport-only check, set `PREFILL_PRODUCER_CHECK_PCC=0`, keep the acknowledgment drain enabled and pass a comma-separated list of trace directories with one `metadata.json` per user. Set the producer user and request counts to the number of directories, up to 16. Require 52 layer completions per submitted chunk and clean shutdown of both ranks. Check valid lengths against the completion records. The producer's throughput line counts padded positions and excludes some queue drain time. Use the synchronized performance tests below for reported throughput.

The same boundary prompts also exercise d-gen's `BackendRuntime` and device pipeline. Set `M5_RUNTIME_PYTHON` to the d-gen environment's Python executable in addition to `M5_LIVE_BOUNDARIES=1`. Build `_tt_engine` and `_tt_dynamo_kv` with Blaze, Python bindings and the Dynamo adapter enabled. Set `TT_D_GEN_HOME`, `PREFILL_HF_MODEL`, `PREFILL_MODEL_DESCRIPTOR_PATH`, `PREFILL_FORWARD_TOKENS_BUDGET` and `PREFILL_H2D_SERVICE_ID` to the values used for the dedicated worker. A separate interpreter merges the real descriptor, admits 16 requests and checks the position and slot at each completion. The native scheduler owns the completion ring. The Python producer reconnects only to send the final shutdown token. This covers standalone prefill with a recurrent 64-token cut policy. Deployment with a decode destination needs the disaggregated worker and KV Manager.

For 16 simultaneous full prompts, also set `M5_RUNTIME_FULL_DEPTH=1`. The driver uses the same per-slot token pattern as the producer contract tests and maps a 64 MiB array. Each prompt ends at 1,048,576 tokens after 409 full chunks and a final 1,536-token chunk. Require all 16 final positions, 6,560 retired chunks, 16,777,216 valid tokens and 16,384 padding tokens. F1 uses 6,560 forwards and F4 uses 1,640. This is a capacity and retirement test. Check state correctness independently before accepting a long prompt.

The maximum is 16 simultaneous users in both modes. The extra packed token-cache slot belongs to inactive lanes. It never appears as a user in the descriptor, migration table or scheduler. Use `tests/perf/test_full_table.py::test_16_users` for both widths. A seventeenth request queues until an owner retires. Size the DRAM reserve with all 16 users, trace buffers, socket pages and both rank-local weight sets resident.

Keep the two rank streams together in `runner.log` and the native client output in `producer.log` in one results directory. Audit a full-depth run, including while it is active, with the existing evidence exporter.

```bash
python -m "$mod.scripts.evidence" "$results" --full-depth "$M5_CHECKPOINT"
```

The `full_depth` record validates stage ownership and the slot ranges on both ranks. It counts a forward only after both have logged the same ordered lanes. The final position is the common end of the two started ranges. Only a matching live d-gen summary with every request at 1,048,576 tokens sets `retired`. The optional reconnect starts a new prefix and leaves those totals unchanged. Verify its ordered acknowledgments, migration records and accuracy in the handoff test.

The full-depth report separates two clocks. `runtime_tokens_per_second` divides valid input tokens by the time between the first native scheduling tick after admission and the last retirement. It is unavailable for a partial run or older producer logs without the timer. `cadence` groups consecutive rank 1 start times by 40 steps of prior KV. A forward contributes only when the next start is present on both stages. These rates exclude partial tails, the reconnect and pipeline fill. A non-increasing clock suppresses the cadence report without affecting the slot audit.

In a separate `M5_RUNTIME_PYTHON` run, set `M5_RUNTIME_CANCEL=1` to submit 18 requests. Cancel slot 0 immediately after its first chunk and cancel the last queued request before it gets a slot. The other queued request must acquire slot 0 only after the previous owner retires. Require two aborts, 16 successful requests and exactly 47 submitted chunks. F1 takes 47 forwards. F4 can take 12 or 13 depending on when the replacement arrives. Check all padding against the actual forward count. The two discarded chunks of the first request count toward admission only.

To test reconnection to the same running worker, set `M5_RUNTIME_PYTHON` for `test_worker_handoff` as well. The test uses d-gen to retire the 16 prompts before reconnecting to submit the verified prefix on the previously used slot 0. Set `M5_PREFILL_PIPELINE_BINARY` for a second native client and `M5_HANDOFF_LIVE=1` for an independent DRISC source read. Run each test on a dedicated worker. Both send the shutdown sentinel.

To reproduce the mixed worker regression, start a dedicated worker as above, then run the following producer from the second shell. Leave `PREFILL_PRODUCER_SLOT_TRACES` unset for deterministic slot-specific tokens, or supply the 16 boundary prompts in slot order. For F4 set `PREFILL_FORWARD_TOKENS_BUDGET=10240` and `PREFILL_USE_TRACE=0` in both shells before starting a fresh worker.

```bash
M5_LIVE_BOUNDARIES=1 python -m pytest "$pkg/tests/pipeline/test_handoff.py::test_worker_boundaries" -sq
```

F1 queues eleven partial chunks and five full traces before the 2,560 → 2,561 continuation. The test taps the shared producer’s normal completion drain, verifies all 1,092 single-layer spans across 21 chunks and requests shutdown. F4 also checks that padded lanes add no records. The separate handoff test below verifies the cache values.

This exercises file export and the common Blaze protocol. Live d-gen orchestration, KV Manager transfer and continuation through the decode engine are separate checks.

#### Compare a CPU continuation across KV Manager

Use a complete, unrounded CPU replay with a 2,560-token prefix and at least one more token. Point `FLASH_EXPORT` at a private 16-slot worker export containing `kv.pb` and `mesh.json`. Build the Blaze-enabled `flash_prefill_export_test` in the matching d-gen tree. Run this offline from the tt-metal root.

```bash
python -m models.demos.nemochonk_flash_422b_a24b_preview.scripts.check_handoff \
    "$M5_CHECKPOINT" "$M5_GOLDEN" "$FLASH_EXPORT" \
    "$TT_D_GEN_HOME/build-kv-manager/kv_manager/flash_prefill_export_test" --tokens 1
```

The check serializes the 52 CPU layer states in serving precision into a private temporary directory. KV Manager moves the records between simulated devices at the worker's exported addresses. The test verifies the returned bytes, decodes them through the producer, then compares every state field, hidden output and logit against a local continuation from the same rounded prefix. Use `--tokens` for a suffix up to one chunk. This isolates transport and record layout from model quality. Live UMD transfers and decode-engine continuation are separate gates.

#### Test the actual producer readback

With a new F1 worker running as above, use this command in the producer shell. Set `M5_GOLDEN` to the same verified CPU replay with at least one token beyond the first chunk.

```bash
M5_HANDOFF_BINARY="$TT_D_GEN_HOME/build-kv-manager/kv_manager/flash_prefill_export_test" \
    python -m pytest -sq models/demos/nemochonk_flash_422b_a24b_preview/tests/pipeline/test_handoff.py
```

For a stored-weight comparison, set `M5_STORED_REPLAY` to the complete BFP4_B replay of that same prompt. Before continuation, the test checks the parent manifest and record hashes, then prints three comparisons for each captured field. They compare the device with each reference and the stored-weight CPU calculation with the unrounded calculation. The original producer still determines the checkpoint verdict.

To exercise d-gen's production C++ `PrefillPipeline`, build the `test_prefill_pipeline_device` target with `TT_DGEN_ENABLE_BLAZE=ON`. Also set `M5_PREFILL_PIPELINE_BINARY` to the resulting executable in the producer shell. Use a fresh, dedicated worker and set matching `PREFILL_H2D_SERVICE_ID`, `PREFILL_SP=4` and `PREFILL_FORWARD_TOKENS_BUDGET` in both shells. This test submits one 2,560-token prompt at slot 0. With the 10,240-token budget, the other three lanes are empty. The C++ client owns H2D and the completion ring until all 52 ordered layer records have been checked. It detaches before the producer reads the caches, runs the optional live KV Manager transfer and sends the shutdown sentinel. The test fails if the C++ test was skipped or the checkpoint comparison failed. The receiving peer and continuation still run in simulation and on CPU respectively.

Without `M5_PREFILL_PIPELINE_BINARY`, the producer sends the first chunk, drains the layer acknowledgments and reads slot 0 from both worker stages through UMD. By default, the native test replays those records from simulated slot 12 to simulated slot 15 after worker shutdown.

Both Flash manifests set `TT_METAL_ENABLE_BLACKHOLE_DRAM_PROGRAMMABLE_CORES=0`. Apply this setting before opening the device on **both worker ranks**. Flash uses Tensix for inference and leaves the DRAM processors available to KV Manager. Otherwise the worker may reserve them for exclusive use and prevent the DRISC service from attaching while the prefix is live.

Set `M5_HANDOFF_LIVE=1` with the hardware-enabled KV Manager test and `TT_METAL_RUNTIME_ROOT=$TT_METAL_HOME` to read the same slot independently through the DRISC data mover before shutdown. Run this with a dedicated worker on the entire Galaxy and the current worker's export. The data plane matches all 32 chip serials and reads only the committed prefix from slot 0. The transfer engine and destination slot 15 are simulated. The test checks the returned bytes against the UMD capture and keeps any checkpoint failure. Both paths continue on the CPU from each copy, with `M5_HANDOFF_TOKENS` controlling suffix length. A live d-gen transfer still needs the actual decode peer.

### Time an exact input length

Use a dedicated, traced F1 worker from [the launch instructions](#run-the-shared-worker-and-producer).
In the second shell, set the same service ID and completion ring and
choose this producer for that worker. Supply a real prompt directory with
at least 51,200 token IDs in `manifest.json`. The command closes the worker.

```bash
python -m "$mod.tests.pipeline.latency" "$work/long" --lengths 50000 51200 --runs 7
```

The first ten chunks and one request at each length warm the worker.
The producer then alternates lengths, waiting for all 52 layer
acknowledgments per chunk before reusing the slot for the next request.
It rejects unexpected ranges, missing records, duplicates and reordering.
All 14 measured requests on the single Galaxy retired 1,040 records each.

| Warm F1, one active slot | Exactly 50,000 | 51,200 |
| --- | ---: | ---: |
| Final chunk | 1,360 eager | 2,560 traced |
| Median submission to last acknowledgment | 1.245 s | 1.185 s |
| Observed range | 1.212–1.257 s | 1.179–1.186 s |
| Median first to last layer acknowledgment | 1.241 s | 1.180 s |
| Median final retirement interval | 120.2 ms | 57.7 ms |

The standard 50k probe snaps to 20 full chunks, or 51,200 tokens.
At exactly 50,000 tokens the shorter tail runs eagerly and takes longer.
These times cover prefill. Queueing, state transfer to a decoder and
first-token generation add to end-user time to first token.

### Single-Galaxy CI

Use the common Blaze harness after the individual block checks. Set `TT_METAL_HOME`, `TT_D_GEN_HOME`, `PREFILL_HF_MODEL`, `PREFILL_TTNN_CACHE`, `PREFILL_SUMMARIES` and the one-host `TTRUN_DIR/hostfile`. Prepare the cache on the target host first. Both stages use the same checkpoint fingerprint. The producer reads `metadata.json` from `PREFILL_TRACE_DIR`. Each request needs enough real token IDs for the full length.

```bash
runner=models/demos/common/prefill/runners/ci/run_multirank_pcc.sh
PREFILL_TRACE_DIR="$work/gold7680" bash "$runner" mistral_5_flash sc1_4x4
PREFILL_TRACE_DIR="$work/long" bash "$runner" mistral_5_flash sc1_4x4_perf
```

* Accuracy submits 7,680 tokens after three warmup chunks. Each validator reads its own 26 layers. The run needs both state verdicts and all 52 layer completions per chunk.
* Inspect `pcc/<run>_sc1_4x4/pcc_verdict/rank{0,1}.json` under `PREFILL_SUMMARIES`. Each rank measures 58 fields per slot across six DSA layers (K, V, index K) and twenty GDP layers (recurrent state and convolution history). The `kv_error_bars.measured` map is keyed by layer, slot and field. A field must meet both PCC ≥ 0.99 and normalized RMS error ≤ 0.10. Numerical misses keep all measured fields, set `ok` to false and appear in `kv_error_bars.failures`. Missing, malformed or non-finite state still aborts validation.
* Performance submits 56,320 tokens. After draining the timed request, the last rank reads the deepest DSA records and final GDP snapshots through the worker's address table. It checks scaled FP8 K/V, the BFP8_B index, FP32 carry and BF16 history. A missing finite verdict, missing measurement or missing required baseline fails the run.
* Use `PREFILL_REQUIRE_BASELINE=0` only when collecting calibration data. The harness still requires a measurement and checks the output. Record the power class and collect repeated clean launches before setting a baseline.
* Both runs have separate evidence directories. The harness uses traces for F1 and for F4 (`--variant packed`). Set `PREFILL_USE_TRACE=0` for an eager diagnostic. The packed 7,680-token request has three live chunks and one empty lane. Check mixed users and full four-lane packs separately.

#### Compare the 56,320-token performance runs

Use the shared gate with the 14 kW profile. Each calibration launch warms up
ten chunks before measuring one request. The baseline is the median of three
independent launches. Keep the next launch separate for verification.

| Width | Tokens through probe | Throughput (tokens/s) | Stage work (ms/chunk) | Time to probe (s) |
| --- | ---: | ---: | ---: | ---: |
| F1 | 2,560 | 46,026 | 105.144 | — |
| F1 | 51,200 | 44,540 | 109.512 | 1.181032 |
| F1 | 56,320 | 44,422 | 109.512 | — |
| F4 | 2,560 | — | 111.514 | — |
| F4 | 51,200 | — | 112.034 | 1.384754 |
| F4 | 56,320 | 40,320 | 112.476 | — |

F1 throughput uses 4, 6 and 4 local retirement intervals respectively. F4
packs 22 chunks as five full forwards and one with two live chunks.
Every F4 probe spans the same five intervals after the first forward.
Gate the 46,080 valid tokens in this window once, at the deepest probe.
The full requests including fill had median rates of 43,441 tokens/s for F1
and 35,539 tokens/s for F4.

The sum of stage times measures work per chunk. Pipeline overlap lets the system
retire chunks faster than this sum. The harness calls the time from the first
layer acknowledgment to the last one at the probe `ttft_s`. This measures
prefill only and excludes setup, warm-up and decode. The shared tolerance is
±1.5% for throughput and elapsed time and ±10% for stage work. Finite state
output and reference accuracy have separate checks.

#### Blaze dispatch

Select `mistral_5_flash` to run five jobs on SC1. To select a single job, use
`m5_flash_blocks`, `m5_flash_accuracy_f1`, `m5_flash_accuracy_f4`,
`m5_flash_perf_f1` or `m5_flash_perf_f4`. The default run, `all` and broad
group selections exclude these jobs during bring-up. Both performance jobs
use the high-power SKU and require their own measured baseline. Each sends
one request. The F4 job packs consecutive chunks from that request.

Set the repository variable `M5_FLASH_CI_ROOT` to an absolute path mounted on
the scheduler and its worker. The same layout works with `scripts/blaze.sh`
locally. Stage the following directories from a consistent checkpoint and build.

| Directory | Contents |
| --- | --- |
| `checkpoint` | Model config, safetensors index and all referenced files |
| `ttnn_cache` | Prepared 4×4 SP0 shards including both projected BFP4_B projections |
| `gold7680` | Exact three-chunk reference states and token metadata |
| `gold56320` | Token metadata for 22 complete chunks |
| `gold1044480` | Optional long performance fixture for 408 complete chunks |
| `tt-d-gen` | Matching source checkout for the block suite's integration checks |

Run `bash models/demos/nemochonk_flash_422b_a24b_preview/scripts/blaze.sh`
with `blocks`, `accuracy` or `perf`. The last two also accept `--variant packed`.
Use an absolute shared `PREFILL_SUMMARIES` path even for two ranks on one host. The KV table preflight rejects `/tmp`, `/var/tmp`, `/dev/shm` and `/run` before loading weights. Keep `TTRUN_DIR` as described above. The launcher writes
`flash-inputs.json` in the evidence directory with the actual token count,
token ID digest and checkpoint metadata digests. The accuracy job also binds the
original FP32 manifest, checks all 52 terminal record hashes and rejects
a replay made with the converted weights. These checks precede device startup
and fall outside the timing interval. A missing input, skipped mandatory
block test or failed gate fails its job. The standalone
runner checks prefill state. The native handoff tests and live decode
acceptance run separately.

#### Match the Mistral Large 4 long-context probe

Use GLM-5.3's 1,044,480-token `code_debug` source trace and its tokenizer.
The script checks a lossless round trip, retokenizes the text with the Flash
checkpoint and keeps 408 full chunks. It adds no special tokens or padding.
It requires a fresh destination and records the text and token hashes.
Use a separate summary directory for the long run.

```bash
pkg=models/demos/nemochonk_flash_422b_a24b_preview
python "$pkg/scripts/retokenize_prompt.py" "$GLM_TRACE" "$GLM_TOKENIZER_JSON" \
    "$M5_FLASH_CI_ROOT/checkpoint" "$M5_FLASH_CI_ROOT/gold1044480"
PREFILL_SUMMARIES="$work/long/prefill_summaries" PREFILL_REQUEST_LEN=1044480 \
    PREFILL_REQUIRE_BASELINE=0 bash "$pkg/scripts/blaze.sh" perf
```

The launcher selects `sc1_4x4_perf_1020k` for this length. It has a separate
baseline key from `sc1_4x4_perf` for both widths. Never use the short baseline
to score this run. Report `@1020k` and full-request time separately.
This measures one user's
throughput on the same source text as ML4. The 16-user capacity test
continues to the logical limit of 1,048,576 tokens in every slot.
