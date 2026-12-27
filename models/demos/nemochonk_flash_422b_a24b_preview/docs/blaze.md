# Blaze and d-gen integration

These are full-worker checks for an idle Galaxy after [block qualification](blocks.md).
Use the [repository setup](../README.md#local-checks). Both ranks and the producer
must agree on the checkpoint, forward width and service identity. Keep model data
and exports on private storage.

## Worker contract

- The [F1 manifest](../../deepseek_v3_d_p/tt/runners/manifests/mistral_5_flash_4x4.json)
  uses 2,560 tokens per forward. The [F4 manifest](../../deepseek_v3_d_p/tt/runners/manifests/mistral_5_flash_4x4_packed.json)
  uses 10,240. Both have 64 slots, SP4, TP4 and two 26-layer ranks. The launcher
  resolves the host-specific chip binding. Use a 7,232-byte payload on both stages.
- The worker advertises 1,064,960 allocated positions per slot. Enforce the
  1,048,576-token logical limit, 32-token records, zero MTP tokens and all 52
  layer completions per live chunk. Send three BF16 streams of width 5,632
  across the stage boundary, together with lane metadata.
- Require a live owner and a contiguous prefix. Check same-slot packed lanes in
  order. Leave empty lanes inert. Keep the last 1,536 positions, single-token
  tails and rotated starts in the boundary suite. Verify zero padding and isolation
  of other slots. Drain completions before reusing a slot or ending a session.
  A completion identifies the slot, token range and layers. It has no connection
  generation. After an unclean disconnect with work outstanding, restart the
  worker with a fresh service ID before admitting those ranges again.
- [KV ownership](../tt/kv_layout.py) stripes the main and index caches across the
  16 chips. GDP stores one FP32 carry and three BF16 convolution samples per live head.
  F4 has one private token scratch slot. [Migration](../tt/migration.py) exports
  only the 64 users and validates the address ranges of both stages.
- At 64 users, storage per bank includes 2,145 MiB of row-major scaled FP8 KV,
  414.375 MiB of BFP8_B index KV, 15 MiB of FP32 carry and 1.934 MiB of BF16
  history. F4 adds 39.990 MiB of KV scratch once. These totals include padding.
  [The roofline calculator](../scripts/roofline.py) handles other user counts.
- Check queued and active cancellation, replacement after retirement, reconnects,
  request IDs, valid lengths, acknowledgment order and clean shutdown. No cancelled
  request may complete. Compare returned bytes and the first decoded continuation.

## Local two-rank checks

Use a complete checkpoint replay in `M5_GOLDEN` with matching manifest, token IDs
and layer records. See [reference generation](../reference/golden.py). Run each
width separately. With F4 and a complete first chunk, `M5_CHECK_F4_LAYERS=1`
compares lane outputs and routing against serial execution.

```bash
export PREFILL_FORWARD_TOKENS_BUDGET=2560
bash "$pkg/scripts/galaxy.sh" python -m pytest "$pkg/tests/pipeline/test_seam.py" -sxq
bash "$pkg/scripts/galaxy.sh" python -m pytest "$pkg/tests/pipeline/test_blaze.py" -sxq
PREFILL_USE_TRACE=0 PREFILL_FORWARD_TOKENS_BUDGET=2560 bash "$pkg/scripts/galaxy.sh" python -m "$mod.tests.pipeline.generate" \
    --prompt "What is the capital of France?"
```

`test_blaze.py` defaults to eager. Set `M5_TIMED_TRACE=1` for trace checks. For all
high-margin predictions, use `M5_REAL_REPLAY` with complete 2,560-token chunks and
`M5_REPLAY_ALL_POSITIONS=1`.

The F1-only prompt check recomputes the prefix and takes the greedy last valid logit each
step. It exercises the prefill vocabulary head. Decoder continuation needs a separate
test. Keep `M5_REAL_REPLAY` and the matching `M5_STORED_REPLAY` distinct. Stored
replays must identify the parent run, projection recipe, source files and digests.

## Worker, producer and latency

In both shells set `shared` to an absolute shared directory, `run_id` to a fresh ID
and `PREFILL_TTNN_CACHE` to the persistent weight cache. Apply the same settings
below, changing the budget to 10,240 for F4.

```bash
umask 077
mkdir -p "$shared/$run_id"
export PREFILL_MODEL=mistral_5_flash PREFILL_HF_MODEL="$M5_CHECKPOINT"
export PREFILL_SP=4 PREFILL_TP=4 PREFILL_CHUNK_SIZE=2560 PREFILL_MAX_SEQ_LEN=1064960
export PREFILL_FORWARD_TOKENS_BUDGET=2560 PREFILL_USE_TRACE=1 PREFILL_LAYER_ACK_D2H=1
export PREFILL_H2D_SERVICE_ID="$run_id" PREFILL_LAYER_COMPLETION_RING="/${run_id}_ring"
export PREFILL_MIGRATION_EXPORT_TO_FILE=1 PREFILL_MIGRATION_TABLE_PATH="$shared/$run_id/kv.pb"
export PREFILL_MIGRATION_DEVICE_MAP_PATH="$shared/$run_id/mesh.json"
export PREFILL_CHECK_OUTPUT_FINITE=1
export PREFILL_MODEL_DESCRIPTOR_PATH="$shared/$run_id/descriptor.json"
```

Start the worker in the first shell. Wait for both ranks to enter the request loop.

```bash
bash "$pkg/scripts/galaxy.sh" python -m models.demos.common.prefill.runners.prefill_runner
```

Audit the descriptor, table and device map in the second shell. Use a fresh worker
for each producer run that sends shutdown.

```bash
python -m "$mod.scripts.audit_export" "$M5_CHECKPOINT" "$PREFILL_MODEL_DESCRIPTOR_PATH" \
    "$PREFILL_MIGRATION_TABLE_PATH" "$PREFILL_MIGRATION_DEVICE_MAP_PATH"
PREFILL_NUM_USERS=1 PREFILL_PRODUCER_SLOT_TRACES="$M5_GOLDEN" PREFILL_SEND_SHUTDOWN=1 \
PREFILL_PRODUCER_DRAIN_ACKS=1 PREFILL_PRODUCER_CHECK_PCC=1 PREFILL_PRODUCER_MAX_REQUESTS=1 \
    python -m models.demos.common.prefill.runners.prefill_producer
```

Use a replay containing enough real tokens. Run each width once with `--users 1 16 64`
to measure a single request and a full queue on the same worker. Use `--width 4`
on F4. The worker warms its traces once. Each queue and length has an untimed
run, and all layer acknowledgments retire before slots are reused. Report actual
tokens through the last prefill acknowledgment, including fill and drain. Decode
and handoff time are separate. The latency command shuts down its worker. For a
quick check, use `--users 1` and leave out the long queues.

```bash
python -m "$mod.tests.pipeline.latency" "$work/long" --width 1 --users 1 16 64 --lengths 2560 10240 50000 51200 --runs 3 --layer-times
```

## Local Blaze performance

Use the [Blaze launcher](../scripts/blaze.sh) on a single idle Galaxy with a
valid 4×4 binding. Point `M5_FLASH_CI_ROOT` at an absolute directory containing
`checkpoint`, `tt-d-gen` and the prompt's `gold1044480/metadata.json`. Use the
prepared `PREFILL_TTNN_CACHE` from [local checks](../README.md#local-checks).
Set `shared` to a writable absolute path on shared storage. Use fresh output
and service names for each launch.

```bash
PREFILL_SUMMARIES="$(mktemp -d "${shared:?}/flash_XXXXXXXX")"
export M5_FLASH_CI_ROOT PREFILL_TTNN_CACHE PREFILL_SUMMARIES
export TTRUN_DIR="$PREFILL_SUMMARIES" PREFILL_H2D_SERVICE_ID="${PREFILL_SUMMARIES##*/}"
export PREFILL_LAYER_COMPLETION_RING="/${PREFILL_H2D_SERVICE_ID}_ring"
hostname > "$TTRUN_DIR/hostfile"
PREFILL_REQUEST_LEN=1044480 bash "$pkg/scripts/blaze.sh" perf
```

Append `--variant packed` for F4. For the separate short test use
`PREFILL_REQUEST_LEN=56320` and `gold56320/metadata.json`. Each run serves one
coding prompt with all 64 slots allocated. The [14 kW gate](../../common/prefill/runners/ci/perf_baselines.json)
uses the last window at 1,044,480 tokens for the long run. Compare it with the
same probe and width. Full-request throughput includes the pipeline fill and
drain between the first and last layer acknowledgments.

## Handoff checks

[Offline KV Manager](../scripts/check_handoff.py) uses an exported directory
containing `kv.pb` and `mesh.json`, a full replay with a 2,560-token prefix and
at least one more token, and the Blaze-enabled native test binary. It compares
continuations from the same rounded prefix after a simulated transfer.

```bash
python -m "$mod.scripts.check_handoff" "$M5_CHECKPOINT" "$M5_GOLDEN" "$shared/$run_id" \
    "$TT_D_GEN_HOME/build-kv-manager/kv_manager/flash_prefill_export_test" --tokens 1
```

[Live handoff tests](../tests/pipeline/test_handoff.py) require a dedicated worker.
Set `M5_LIVE_BOUNDARIES=1` for request boundaries, `M5_RUNTIME_PYTHON` for the d-gen
runtime, then run `M5_RUNTIME_CANCEL=1` and `M5_RUNTIME_FULL_DEPTH=1` separately. Use
`M5_HANDOFF_BINARY` for the KV Manager probe, `M5_HANDOFF_LIVE=1` for live device
reads and `M5_PREFILL_PIPELINE_BINARY` to submit the native prefix to slot 63.
When the two projects use separate Metal builds, point `M5_RUNTIME_PYTHON` to
a launcher that loads the libraries linked by d-gen. Inheriting the worker's
library path can stall retirement even on a host replay. Report transfer to a
simulated receiver separately from actual decode-engine continuation.
