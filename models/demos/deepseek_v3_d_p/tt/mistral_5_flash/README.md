# Mistral 5 Flash prefill on one Blackhole Galaxy

Blaze selects the text decoder with `mistral_5_flash`. The checkpoint is
[`mistralai/NemoChonk-Flash-422B-A24B-Preview`](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview).
The runner uses two 4×4 stages on a single 32-chip Galaxy. Both use a Y line for sequence
parallelism and an X ring for tensor parallelism. The 7,232-byte payload fits the 3,104-byte
MoE combine token and the 4,096-byte router tile.

| Stage | Layers, inclusive | DSA | GDP | MoE | Dense FFN |
| --- | --- | ---: | ---: | ---: | ---: |
| Top | 0–25 | 6 | 20 | 18 | 2 |
| Bottom | 26–51 | 6 | 20 | 18 | 2 |

The stage boundary carries three BF16 residual streams. A chunk has 2,560 positions.
F1 processes one chunk. F4 runs attention in lane order and batches the MoE over up to
four chunks from one or more users. **F1 supports 78 users and F4 supports 77**,
each with 1,048,576 logical tokens and storage aligned to 1,064,960 positions.
By default, both modes allocate 78 KV slots. F4 reserves the last for inactive lanes.
Only user slots have GDP state and [migration entries](blaze.md#worker-contract).

## Code map

| Area | Implementation |
| --- | --- |
| Checkpoint semantics | [CPU block graph](../../reference/mistral_5_flash/model.py), [weight loading](../../reference/mistral_5_flash/weights.py), [recording](../../reference/mistral_5_flash/golden.py) |
| Serving | [Flash adapter](../runners/adapters/mistral_5_flash.py) builds the [runtime](runtime.py) via the [shared MLA adapter](../runners/adapters/mla.py). The [decoder layer](block.py) uses [three-stream residuals](wide.py). |
| DSA | [Direct attention](../mla/direct_mqa.py) uses the [shared indexer](../mla/indexer.py), [sparse KV transport](../mla/sparse_kv_transport.py) and trace manager |
| GDP | [Multi-update KDA](../kda/multi_update.py) uses Kimi’s convolution exchange, recurrent scan and relay, with three updates per token. The slab stores one 128×64 FP32 carry per head |
| Feed-forward | [Shared dense FFN](../tt_ffn.py), [Flash MoE](moe.py) and the shared [MoE block](../moe_block/moe_block_ffn.py) including routing, dispatch, experts, combine and tail |
| State | [Shared storage](../runners/kv_caches.py), [geometry](kv_layout.py), [migration](migration.py) and [Blaze handoff](blaze.md) |

## Shared weights and golden traces

The adapter and [Blaze launcher](../../../common/prefill/runners/ci/run_multirank_pcc.sh) use
`/mnt/weka/model-cache/scratch/mistralai/Mistral-5-Flash-Cache` by default. Mount it read-only.
Both stages share one set of 2,861 TTNN tensorbins. F1 and F4 each load the same 2,781
files across the two stages. The other 80 are alternate input layouts for the 40 GDP layers.
No private copy or weight conversion is needed.
The native checkpoint at revision `9f04c09b0444936bcae65aff4709310582a5650a` must also
be readable for the parameters outside the tensorbin cache and for identity checks.

| Input relative to the shared root | Consumer |
| --- | --- |
| `prefill/mistral_5_flash/4x4_sp0/` | Both workers validate `identity.json` before loading weights. A missing or unreadable tensor stops startup. |
| `golden_traces/book_model_card_7680/` | Accuracy and the default producer prompt. The exact 7,680 IDs and three native reference chunks are shared by F1 and F4. |
| `golden_traces/code_debug_1044480/` | Performance only. The launcher reads 1,044,480 Flash token IDs from `metadata.json`. |

Leave `PREFILL_TTNN_CACHE` and `PREFILL_TRACE_DIR` unset for the standard jobs.
To use another cache, set `PREFILL_TTNN_CACHE` to the **prefill** directory above
`mistral_5_flash/`. Set `PREFILL_TRACE_DIR` to a single recording directory.
Use `PREFILL_HF_MODEL` for another mount of the same checkpoint. The identity follows
checkpoint contents across mounts. A separate writable cache root can build missing weights
for a new checkpoint. The shared root is load-only even for its owner. New identities are
published atomically with mode `0644`. A publisher must also grant readers directory traversal
and read access to the tensorbins.

## Local checks

Use a built tt-metal checkout with its Python environment active. For standalone checkpoint tests,
set `PREFILL_HF_MODEL` to the native checkpoint. Point `TT_D_GEN_HOME` at a compatible tt-d-gen
checkout. Keep writable summaries, kernel builds and test results outside the shared root. Run commands from the repository root.

```bash
pkg=models/demos/deepseek_v3_d_p
mod=models.demos.deepseek_v3_d_p
launcher=models/demos/deepseek_v3_d_p/tests/run_4x4_stage_tests.sh
export TT_METAL_HOME="$PWD" PYTHONPATH="$PWD:$PWD/ttnn${PYTHONPATH:+:$PYTHONPATH}"
export PREFILL_HF_MODEL TT_D_GEN_HOME
work=$(mktemp -d)
flash="$pkg/tests/mistral_5_flash"
env -u PREFILL_HF_MODEL -u PREFILL_TRACE_DIR python -m pytest -q "$flash" --ignore="$flash/test_layer.py" \
    --ignore="$flash/test_dsa_reference.py" "$pkg/tests/test_kv_chunk_table.py::test_adapter_answers_match_the_published_table"
python -m pytest -q "$flash/test_dsa_reference.py"  # Requires PREFILL_HF_MODEL
```

For iteration, [select one affected test](blocks.md#local-iteration).
Use `run_4x4_stage_tests.sh --half top` or `--half bottom` for stage tests.
Use `--both` with a manifest for two-rank checks. The full-model accuracy and
performance jobs use the shared `run_multirank_pcc.sh` launcher.
The [block guide](blocks.md) covers
real-input timings, DSA layer selection, precision and the roofline.
The [integration guide](blaze.md) covers separate two-rank runs.

## Acceptance criteria

1. Verify checkpoint and prompt identity. Check operators, isolated blocks and individual
   layers against the CPU graph before timing the worker. Retain separate results for the
   original weights and the exact routed weights stored on device.
2. Require finite values, PCC ≥ 0.99 and normalized RMSE ≤ 0.10 on required fields.
   Keep stricter block checks. Require zero top-token mismatches where the original
   top two logits differ by at least one. The extended checkpoint replay suite for
   this check is maintained separately from the integration changes.
3. Check both stage mappings, full and partial chunks, slot reuse, trace replay,
   the final position of a 1M slot, prefix ownership, acknowledgment order, cancellation
   and the [d-gen boundary](blaze.md). Require exact continuation before deployment.
4. Check the block limits first. Record time per call, prior KV length, fabric and
   power class. Report end-to-end rates separately for F1 and F4 with real token counts,
   user count, fill and drain, and [per-bank memory](blocks.md#roofline-and-capacity).

## Qualification

The [SC1 performance gates](blaze.md#shared-launcher) measure one `code_debug`
request with all user slots allocated. After ten warm-up chunks, F1 runs 408
forwards and F4 runs 102. Both cover 1,044,480 tokens. Time to first token measures
prefill through the last acknowledgment. Setup and decode are excluded.

Test full capacity separately. A 1,048,576-token slot ends with a partial
1,536-token chunk. Check all four state types before and after retirement,
then compare a shorter request reusing the slot with a fresh slot.

Performance, checkpoint accuracy and decode continuation are independent
requirements. The checkpoint state, high-margin prediction and isolated
[block checks](blocks.md) still have open failures. A live decoder must
also verify continuation.
