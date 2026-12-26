# Mistral 5 Flash prefill on one Blackhole Galaxy

Blaze selects the text decoder with `mistral_5_flash`. The package follows the checkpoint name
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
16 user slots of 1,048,576 logical tokens each, with storage aligned to 1,064,960 positions.
F4 uses one additional token-cache slot for scratch. It never exports that slot to users.

## Code map

| Area | Implementation |
| --- | --- |
| Checkpoint semantics | [CPU block graph](reference/model.py), [weight loading](reference/weights.py), [recording](reference/golden.py) |
| Serving | [Adapter](tt/adapter.py), [runtime](tt/runtime.py), [stage](tt/stage.py), [decoder layer](tt/layer.py) |
| DSA | [Direct attention](tt/dsa_attention.py) uses the [shared indexer](../deepseek_v3_d_p/tt/mla/indexer.py), [sparse KV transport](../deepseek_v3_d_p/tt/mla/sparse_kv_transport.py) and trace manager |
| GDP | [Flash preparation](tt/gdp_block.py) uses Kimi’s convolution exchange, recurrent scan and relay, with a 128×64 carry and three updates per token |
| Feed-forward | [Dense FFN](tt/mlp.py), [Flash MoE](tt/moe.py) and the shared [MoE block](../deepseek_v3_d_p/tt/moe_block/moe_block_ffn.py) including routing, dispatch, experts, combine and tail |
| State | [Storage](tt/kv_cache.py), [geometry](tt/kv_layout.py), [migration](tt/migration.py) and [Blaze handoff](docs/blaze.md) |

## Local checks

Use a built tt-metal checkout with its Python environment active. Set `M5_CHECKPOINT` to the
local checkpoint and `TT_D_GEN_HOME` to a compatible tt-d-gen checkout. Use private storage for
intermediate tensors and prompt data. Run commands from the repository root.

```bash
pkg=models/demos/nemochonk_flash_422b_a24b_preview
mod=models.demos.nemochonk_flash_422b_a24b_preview
launcher=models/demos/deepseek_v3_d_p/tests/run_4x4_stage_tests.sh
export TT_METAL_HOME="$PWD" PYTHONPATH="$PWD:$PWD/ttnn${PYTHONPATH:+:$PYTHONPATH}"
export M5_CHECKPOINT TT_D_GEN_HOME
unset PREFILL_HF_MODEL
work=$(mktemp -d)
python -m pytest "$pkg/tests/host" "$pkg/tests/bringup" -q
```

For repeated MoE tests, point `PREFILL_TTNN_CACHE` at the same private, writable
directory for both stages and widths. Keep it separate from the temporary results
and kernel caches. The first load writes about 5.91 GiB of BFP4_B weights per MoE
layer (213 GiB for all 36). Later runs reuse matching shards by checkpoint, mesh,
expert order and conversion version. Use a separate directory for a new checkpoint.

On an idle Galaxy, `bash "$pkg/scripts/verify.sh" "$work/blocks"` runs host checks,
then single-chip operators, then one process per 4×4 stage. With a saved Galaxy
binding the independent stages run together. The first run on a new Galaxy
runs them in sequence so the launcher can discover the binding. Each process
writes its own log and JUnit XML. Missing suites and skipped cases fail the run.
The [block guide](docs/blocks.md) covers
real-input timings, DSA layer selection, precision and the roofline.
The [integration guide](docs/blaze.md) covers separate two-rank runs.

## Acceptance criteria

1. Verify checkpoint and prompt identity. Check operators, isolated blocks and individual
   layers against the CPU graph before timing the worker. Retain separate results for the
   original weights and the exact routed weights stored on device.
2. Require finite values, PCC ≥ 0.99 and normalized RMSE ≤ 0.10 on required fields.
   Keep stricter block checks. Require zero top-token mismatches where the original
   top two logits differ by at least one.
3. Check both stage mappings, full and partial chunks, slot reuse, trace replay,
   the final position of a 1M slot, prefix ownership, acknowledgment order, cancellation
   and the [d-gen boundary](docs/blaze.md). Require exact continuation before deployment.
4. Check the block limits first. Record time per call, prior KV length, fabric and
   power class. Report end-to-end rates separately for F1 and F4 with real token counts,
   user count, fill and drain, and per-bank memory at 16 slots.

## Preview results and limitations

Earlier local worker measurements include fill and drain through the last prefill
acknowledgment. They exclude handoff and decode. These results predate the latest
block-only cleanup and DSA cutoff change.

| Input | F1 | F4 |
| --- | ---: | ---: |
| 50,000 tokens, one user, median prefill latency | 1.159 s | 1.196 s |
| 50,000 tokens each, 16 users | 45,009 tokens/s | 50,830 tokens/s |
| 51,200 tokens each, 16 users | 46,058 tokens/s | 52,100 tokens/s |

**Checkpoint accuracy is open.** Each width missed 152 of 44,086 high-margin
predictions. All 144 sampled isolated MoE calls passed against their stored weights,
127 passed against the original checkpoint and 84 met every component timing limit.
Three local greedy prompt checks passed. Separate verification of decoder continuation
is required for release.
