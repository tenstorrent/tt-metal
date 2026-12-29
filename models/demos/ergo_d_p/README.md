<!-- SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Amazon Ergo Prefill (`ergo_d_p`)

Chunked prefill of Amazon Ergo (64 layers, hidden 8192, vocab 262,144) on one **4x8 Blackhole galaxy**, the
prefill side of Ergo prefill/decode disaggregation. Decode runs in tt-blaze.

## The model

- **Attention**: GQA, 64 q / 8 kv heads, head_dim 128, fused `wqkv`, RMSNorm on q and k heads (not v), no biases.
  Layer `i` is global iff `(i + 1) % 4 == 0`: full causal attention, no position embedding. The other 48 layers
  attend to the last 512 tokens with interleaved RoPE (theta 1e6, angles in fp64).
- **FFN**: layer 0 is a dense ReLU^2 MLP (8192 -> 32768). Layers 1-63 are MoE: a sigmoid router whose bias only
  selects, top-8, normalized and scaled by sqrt(8); 256 ungated ReLU^2 experts (8192 -> 4096), each with its own
  output RMSNorm before the weighted sum; and a shared ReLU^2 expert (8192 -> 8192) with an output RMSNorm.
- **Residual**: sandwich norms around both branches; after each, `s * post_norm(branch) + c * residual` with
  `s = sigmoid(w)` and `s^2 + c^2 = 1`. `s` folds into the post-norm gamma at load.

## How it runs

The mesh is the GPT-OSS prefill mesh: TP=8 on the columns (8 q heads and their kv head per chip), SP=4 on the
rows, EP=32 for the routed experts (8 per chip). It reuses `gpt_oss_d_p`'s mesh config, CCL manager,
block-cyclic KV cache and cache-backed ring SDPA, and `deepseek_v3_d_p`'s routing setup, dispatch and reduce.
The router is `moe_grouped_topk` with one expert group. All local experts, their output RMSNorms and combine run in
one `routed_expert_combine` launch, each expert on its real rows: combine normalizes an expert's rows and sends them
back as soon as that expert is written, beside the experts still running.

Precision: bfloat4_b routed experts, bfloat8_b attention weights, bf16 shared expert, dense MLP, LM head and embedding,
bf16 residual stream, bfloat8_b KV cache. A prompt is prefilled in chunks of at least 512 tokens (the sliding
ring SDPA needs 128 rows per chip).

The forward reads each chunk's KV slot and real-token range from persistent device scalars (`ChunkMetadata`):
RoPE, the KV write, the ring SDPA and the MoE padding config all take them on device. One chunk's forward can
therefore be captured once as a metal trace and replayed for every chunk, after copying the chunk's token ids and
metadata into the buffers it reads; the throughput test runs that way.

`tt/kv_export.py` reads a layer's K/V back in token order and lays it out as Ergo decode stores it.

## Weights

`ErgoModel` converts the BF16 checkpoint once into a ttnn tensor cache under `ERGO_PREFILL_CACHE`, keyed on the
checkpoint's `config.json` and shard index, the mesh, the expert dtype and `CACHE_VERSION`. Each unit (embedding,
head, one directory per layer) gets a `.complete` marker; a complete unit loads from the cache without reading
the checkpoint.

## Tests

Real weights on a 4x8 galaxy, PCC >= 0.99 as the gate:

```bash
export ERGO_MODEL_PATH=<Ergo-bf16 checkpoint> ERGO_PREFILL_CACHE=<tensor cache root>
export ERGO_TRACE=<218-token HF trace> ERGO_LONG_TRACE=<15,360-token HF trace> ERGO_TTFT_DOC=<token ids json>
export TT_MESH_GRAPH_DESC_PATH=$TT_METAL_HOME/tt_metal/fabric/mesh_graph_descriptors/single_bh_galaxy_torus_xy_graph_descriptor.textproto
pytest models/demos/ergo_d_p/tests/test_ergo_modules.py   # module PCC
pytest models/demos/ergo_d_p/tests/test_ergo_layers.py    # per-layer output and K/V PCC, teacher-forced
pytest models/demos/ergo_d_p/tests/test_ergo_model.py     # full-model top-1/top-5, weight cache
pytest models/demos/ergo_d_p/tests/test_ergo_ttft.py      # time to first token (measured, not gated)
pytest models/demos/ergo_d_p/tests/test_ergo_traced_vs_eager.py  # traced chunk replay == eager, bit for bit
pytest models/demos/ergo_d_p/tests/test_ergo_throughput.py       # traced prefill throughput (measured)
```
