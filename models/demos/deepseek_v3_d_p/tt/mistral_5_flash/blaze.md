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
  tails and rotated starts in the boundary suite. Compare live outputs after slot reuse with a fresh slot
  and verify isolation of other slots. Drain completions before reusing a slot or ending a session.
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
`PREFILL_HF_MODEL` to the native checkpoint and
`PREFILL_TTNN_CACHE` to a populated cache root. Set `PREFILL_TRACE_DIR` on the launcher
to a recording available on the host.

| Configuration | Recording | Check |
| --- | --- | --- |
| `sc1_4x4` | 7,680-token Flash reference, or the exact whole-chunk prefix set by `PREFILL_REQUEST_LEN` | All four state types on both ranks. Each must reach PCC 0.99 and NRMSE at most 0.10. |
| `sc1_4x4_perf` | Flash token IDs for 1,044,480 tokens | One request. Drain layer acknowledgements, require a throughput measurement and check finite outputs. |

For a new performance recording, use the [original prompt converter](https://github.com/tenstorrent/tt-metal/blob/f6b18ad7988/models/demos/deepseek_v3_d_p/scripts/mistral_5_flash/retokenize_prompt.py)
with the GLM 5.3 source trace, its tokenizer, the Flash checkpoint and an empty destination.
Keep the resulting token IDs and source hashes together.

Pass `mistral_5_flash` and the configuration as the two arguments. Append
`--variant packed` for F4. The performance run uses the Mistral Large 4 probes.
The [14 kW baselines](../../../common/prefill/runners/ci/perf_baselines.json) gate each width
at all six probes. Each target is the median of three local Galaxy runs per width at
`a9c920a9157` with 64 slots. F4 packs four consecutive chunks of one prompt.

| Probe | Tokens through probe | F1 tok/s | F1 TTFT (s) | F1 ms/chunk | F4 tok/s | F4 TTFT (s) | F4 ms/chunk |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| @2k | 2,560 | 46,365 | — | 105.144 | 53,941 | — | 89.310 |
| @50k | 51,200 | 44,897 | 1.174215 | 108.368 | 53,423 | 1.106620 | 91.702 |
| @100k | 102,400 | 43,612 | 2.340561 | 113.048 | 51,011 | 2.088436 | 97.448 |
| @252k | 258,560 | 38,978 | 6.166037 | 127.296 | 45,173 | 5.518035 | 109.148 |
| @510k | 522,240 | 36,081 | 13.185895 | 136.656 | 41,173 | 11.434750 | 120.848 |
| @1020k | 1,044,480 | 32,259 | 28.343949 | 157.040 | 36,550 | 24.974951 | 139.932 |

Each width has 17 checks. The runner measures window throughput and summed stage time
per chunk at every probe. It reports cumulative TTFT from the first layer acknowledgment
at the five probes after the first chunk. All checks use K3.1's two-sided 5% tolerance
except for throughput and TTFT at @1020k, which retain the tighter 1.5% tolerance.
A missing or nonfinite measurement fails the gate. Whole-request throughput is
1,044,480 tokens divided by final TTFT.

## Local two-rank checks

Exercise the two 4×4 stages at both widths. Each transfer checks the three residual
planes and their metadata, including packed continuations and the last valid position.

```bash
for suffix in '' _packed; do
    bash "$launcher" --both "$pkg/tt/runners/manifests/mistral_5_flash_4x4$suffix.json" -- \
        python -m pytest "$pkg/tests/test_d2d_socket_sync.py::test_d2d_stage_handoff" -sxq
done
```

The local `test_embedding_and_readout` case compares the embedding, sampled vocabulary logits and last tile.
The standalone prompt, latency and export tools are archived at
[aa380f63b74](https://github.com/tenstorrent/tt-metal/tree/aa380f63b74/models/demos/deepseek_v3_d_p/tests/mistral_5_flash).
For worker state comparisons, set `PREFILL_TRACE_DIR` to a [recording](../../reference/mistral_5_flash/golden.py)
with matching checkpoint, token IDs, layer records and exact length.

## Worker, producer and latency

In both shells set `shared` to an absolute shared directory, `run_id` to a fresh ID
and `PREFILL_TTNN_CACHE` to the persistent weight cache. Apply the same settings
below, changing the budget to 10,240 for F4.

```bash
umask 077
mkdir -p "$shared/$run_id"
export PREFILL_MODEL=mistral_5_flash PREFILL_HF_MODEL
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
manifest="$pkg/tt/runners/manifests/mistral_5_flash_4x4.json"
if [[ "$PREFILL_FORWARD_TOKENS_BUDGET" == 10240 ]]; then manifest="${manifest%.json}_packed.json"; fi
worker_env=PREFILL_HF_MODEL,PREFILL_TTNN_CACHE,PREFILL_H2D_SERVICE_ID,PREFILL_LAYER_COMPLETION_RING
worker_env+=,PREFILL_MIGRATION_EXPORT_TO_FILE,PREFILL_MIGRATION_TABLE_PATH,PREFILL_MIGRATION_DEVICE_MAP_PATH
worker_env+=,PREFILL_MODEL_DESCRIPTOR_PATH,PREFILL_CHECK_OUTPUT_FINITE,TT_D_GEN_HOME
bash "$launcher" --both "$manifest" --env "$worker_env" -- python -m models.demos.common.prefill.runners.prefill_runner
```

Use a fresh worker for each producer run that sends shutdown.

```bash
PREFILL_NUM_USERS=1 PREFILL_PRODUCER_SLOT_TRACES="$PREFILL_TRACE_DIR" PREFILL_SEND_SHUTDOWN=1 \
PREFILL_PRODUCER_DRAIN_ACKS=1 PREFILL_PRODUCER_CHECK_PCC=1 PREFILL_PRODUCER_MAX_REQUESTS=1 \
    python -m models.demos.common.prefill.runners.prefill_producer
```

For throughput, run the shared performance case. Report real tokens through the
last prefill acknowledgment, including fill and drain. Record setup separately.

## Verify the d-gen boundary

Use the [shared producer test](../../../common/prefill/tests/test_prefill_producer_forwards.py)
with a fresh worker for each width. It sends shutdown after the last completion.

```bash
PREFILL_LIVE_BOUNDARIES=1 python -m pytest \
    models/demos/common/prefill/tests/test_prefill_producer_forwards.py::test_live_worker_boundaries \
    -k "$PREFILL_MODEL" -rs
```

Native d-gen cancellation and full-depth qualification are optional external-client
checks. To repeat them, use the matching archived drivers with the worker and
producer environments above. Set `M5_RUNTIME_PYTHON` to the interpreter containing
the d-gen bindings. Start a new worker between the two runs.

```bash
export M5_LIVE_BOUNDARIES=1 M5_DGEN_BOUNDARY="$work/dgen_boundary.py"
git show aa380f63b74:models/demos/deepseek_v3_d_p/tests/mistral_5_flash/pipeline/dgen_boundary.py > "$M5_DGEN_BOUNDARY"
git show f6b18ad7988:models/demos/deepseek_v3_d_p/tests/mistral_5_flash/pipeline/test_handoff.py > "$work/test_handoff.py"
M5_RUNTIME_CANCEL=1 python -m pytest "$work/test_handoff.py"
# Restart the worker.
M5_RUNTIME_FULL_DEPTH=1 python -m pytest "$work/test_handoff.py"
```

These checks cover prefill through retirement. Decode continuation requires a separate consumer.
