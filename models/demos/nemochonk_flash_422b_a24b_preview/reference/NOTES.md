# NemoChonk-Flash CPU reference: notes

- `model.py`: the reference (block graph, chunked state). `weights.py`: shard reader, exact MXFP4 dequant.
  `hf_oracle.py`: the checkpoint's own `modeling_mistral_large5.py` loaded from the shards (meta build, mmap-backed
  tensors, experts kept as MXFP4 bytes) for R.2; `num_layers` cuts `hybrid_layer_pattern` before decoder layer N.
- Residual boundaries (`in`, `h_mid`, `out`) hold the 3 wide streams as `[S * 3, H]`, token-major, the HF decoder
  layer output flattened to `[-1, H]`.
- Block graphs (`results/block_graphs.json`):
  - linear_dense: attn_norm, attention (GDP), attn_residual, ffn_norm, mlp, ffn_residual
  - linear_none: attn_norm, attention (GDP), attn_residual (-> out)
  - dsa_moe: attn_norm, shortcut_norm, indexer (-> topk int32 [S, 2048], ascending ids, -1 padded), attention
    (sparse MQA), attn_residual, ffn_norm, router (dense [S, 512] fp32 weights), latent_down, experts
    (fp32 [S, 1536]), latent_up (latent RMSNorm + up proj), shared_mlp, ffn_residual
  - linear_moe: as dsa_moe with the GDP attention and no indexer
- The routed (shortcut) MoE reads the *block input* (`shortcut_norm` from `in`), not the FFN read.
- State: DSA `key`/`value` [n, 256], `index_key` [n, 128]; GDP `conv_state` [28160, 3] (last 3 pre-conv q|k|v rows,
  oldest first) and `gdp_state` [40, 64, 128] (value_dim x key_dim per head), all fp32.
- A query at position p selects all keys while p < 2048, else the indexer's top 2048. Indexer and attention run
  in 256-row blocks cut at absolute positions, so chunking does not change the arithmetic.
- Routed experts are dequantized once to bf16 (22.5 GB per MoE layer) when the selected MoE layers fit in 60% of
  MemAvailable, else kept as MXFP4 and dequantized per use. Each expert's token group is zero-padded to 32 rows.
- Re-run: `bfw tasks run R.1 R.2 R.3`.
