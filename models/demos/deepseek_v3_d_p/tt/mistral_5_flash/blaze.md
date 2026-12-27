# Blaze and d-gen integration

These are full-worker checks for an idle Galaxy after [block qualification](blocks.md).
Use the [repository setup](README.md#local-checks). Both ranks and the producer
must agree on the checkpoint, forward width and service identity. Keep model data
and exports on private storage.

## Worker contract

- The [F1 manifest](../runners/manifests/mistral_5_flash_4x4.json)
  uses 2,560 tokens per forward. The [F4 manifest](../runners/manifests/mistral_5_flash_4x4_packed.json)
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
- [KV ownership](kv_layout.py) stripes the main and index caches across the
  16 chips. GDP stores one FP32 carry and three BF16 convolution samples per live head.
  F4 has one private token scratch slot. [Migration](migration.py) exports
  only the 64 users and validates the address ranges of both stages.
- At 64 users, storage per bank includes 2,145 MiB of row-major scaled FP8 KV,
  414.375 MiB of BFP8_B index KV, 15 MiB of FP32 carry and 1.934 MiB of BF16
  history. F4 adds 39.990 MiB of KV scratch once. These totals include padding.
  See [the per-bank capacity calculation](blocks.md#roofline-and-capacity) for other user counts.
- Check queued and active cancellation, replacement after retirement, reconnects,
  request IDs, valid lengths, acknowledgment order and clean shutdown. No cancelled
  request may complete. Compare returned bytes and the first decoded continuation.

## Shared launcher

Use [run_multirank_pcc.sh](../../../common/prefill/runners/ci/run_multirank_pcc.sh)
on one Galaxy with the standard Blaze hostfile and summary directory. Set
`PREFILL_HF_MODEL` or `M5_CHECKPOINT` to the native checkpoint and
`PREFILL_TTNN_CACHE` to a populated cache root. Set `PREFILL_TRACE_DIR` on the launcher
to a recording available on the host.

| Configuration | Recording | Check |
| --- | --- | --- |
| `sc1_4x4` | 7,680-token Flash reference, or the exact whole-chunk prefix set by `PREFILL_REQUEST_LEN` | All four state types on both ranks. Each must reach PCC 0.99 and NRMSE at most 0.10. |
| `sc1_4x4_perf` | Flash token IDs for 1,044,480 tokens | One request. Drain layer acknowledgements, require a throughput measurement and check finite outputs. |

Pass `mistral_5_flash` and the configuration as the two arguments. Append
`--variant packed` for F4. The performance run uses the Mistral Large 4 probes.
It has no calibrated Flash baseline yet. The shared block suite runs without
a checkpoint and does not establish an end-to-end rate.

## Local two-rank checks

Exercise the two 4×4 stages at both widths. Each transfer checks the three residual
planes and their metadata, including packed continuations and the last valid position.

```bash
for budget in 2560 10240; do
    PREFILL_FORWARD_TOKENS_BUDGET="$budget" bash "$pkg/scripts/mistral_5_flash/galaxy.sh" \
        python -m pytest "$pkg/tests/mistral_5_flash/pipeline/test_seam.py" -sxq
done
PREFILL_USE_TRACE=0 PREFILL_FORWARD_TOKENS_BUDGET=2560 bash "$pkg/scripts/mistral_5_flash/galaxy.sh" \
    python -m "$mod.tests.mistral_5_flash.pipeline.generate" --prompt "What is the capital of France?"
```

The F1 prompt check recomputes the prefix and takes the greedy last valid logit each
step. It exercises the prefill vocabulary head. Verify decoder continuation separately.
For worker state comparisons, set `M5_GOLDEN` to a [recording](../../reference/mistral_5_flash/golden.py)
with matching checkpoint, token IDs, layer records and exact length.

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
bash "$pkg/scripts/mistral_5_flash/galaxy.sh" python -m models.demos.common.prefill.runners.prefill_runner
```

Audit the descriptor, table and device map in the second shell. Use a fresh worker
for each producer run that sends shutdown.

```bash
python -m "$mod.tests.mistral_5_flash.audit_export" "$M5_CHECKPOINT" "$PREFILL_MODEL_DESCRIPTOR_PATH" \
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
python -m "$mod.tests.mistral_5_flash.pipeline.latency" "$work/long" --width 1 --users 1 16 64 --lengths 2560 10240 50000 51200 --runs 3 --layer-times
```

## Verify the d-gen boundary

Run [the boundary test](../../tests/mistral_5_flash/pipeline/test_handoff.py) against a dedicated
Flash worker. Set `M5_LIVE_BOUNDARIES=1` to exercise the production Blaze producer.
Set `M5_RUNTIME_PYTHON` to run the d-gen runtime instead. When the projects use
separate Metal builds, choose a launcher that loads d-gen's own libraries.

Use a fresh worker for each workload. Run `M5_RUNTIME_CANCEL=1` to check cancellation
and slot reuse. Run `M5_RUNTIME_FULL_DEPTH=1` separately to retire all 64 slots at
1,048,576 tokens. These checks cover prefill through the last acknowledgment.
Decode continuation requires a separate consumer.
