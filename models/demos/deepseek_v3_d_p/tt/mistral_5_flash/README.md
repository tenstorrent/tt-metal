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
four chunks, which can belong to the same or different users. Both widths allocate
64 user slots of 1,048,576 logical tokens each, with storage aligned to 1,064,960 positions.
F4 uses one additional token-cache slot for scratch. It never exports that slot to users.

## Code map

| Area | Implementation |
| --- | --- |
| Checkpoint semantics | [CPU block graph](../../reference/mistral_5_flash/model.py), [weight loading](../../reference/mistral_5_flash/weights.py), [recording](../../reference/mistral_5_flash/golden.py) |
| Serving | [Flash adapter](../runners/adapters/mistral_5_flash.py) builds the [runtime](runtime.py) via the [shared MLA adapter](../runners/adapters/mla.py). The [decoder layer](block.py) uses [three-stream residuals](wide.py). |
| DSA | [Direct attention](../mla/direct_mqa.py) uses the [shared indexer](../mla/indexer.py), [sparse KV transport](../mla/sparse_kv_transport.py) and trace manager |
| GDP | [Multi-update KDA](../kda/multi_update.py) uses Kimi’s convolution exchange, recurrent scan and relay, with three updates per token. The slab stores one 128×64 FP32 carry per head |
| Feed-forward | [Shared dense FFN](../tt_ffn.py), [Flash MoE](moe.py) and the shared [MoE block](../moe_block/moe_block_ffn.py) including routing, dispatch, experts, combine and tail |
| State | [Shared storage](../runners/kv_caches.py), [geometry](kv_layout.py), [migration](migration.py) and [Blaze handoff](blaze.md) |

## Local checks

Use a built tt-metal checkout with its Python environment active. Set `PREFILL_HF_MODEL` to the
local checkpoint and `TT_D_GEN_HOME` to a compatible tt-d-gen checkout. Use private storage for
intermediate tensors and prompt data. Run commands from the repository root.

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

For repeat runs, point `PREFILL_TTNN_CACHE` at the same private, writable
directory for both stages and widths. Keep it separate from the temporary results
and kernel caches. The embedding, dense FFN, multi-update KDA, direct attention
and indexer reuse TTNN caches. Routed weights use about 5.91 GiB of BFP4_B per
MoE layer (213 GiB for all 36). Later runs reuse matching shards by checkpoint,
mesh, expert order and conversion version. The cache key uses the contents
of the checkpoint shards. A change in mount path or modification time alone keeps a cache valid. Keep the original checkpoint available
for the remaining parameters. Use a separate directory for a new checkpoint.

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
   user count, fill and drain, and per-bank memory at 64 slots.

## Qualification

The [SC1 performance gates](blaze.md#shared-launcher) measure one `code_debug`
request with 64 slots allocated. After ten warm-up chunks, F1 runs 408 forwards
and F4 runs 102. Both cover 1,044,480 tokens. Time to first token measures
prefill through the last acknowledgment. Setup and decode are excluded.

Test full capacity separately. A 1,048,576-token slot ends with a partial
1,536-token chunk. Check all four state types before and after retirement,
then compare a shorter request reusing the slot with a fresh slot.

Performance, checkpoint accuracy and decode continuation are independent
requirements. The checkpoint state, high-margin prediction and isolated
[block checks](blocks.md) still have open failures. A live decoder must
also verify continuation.
