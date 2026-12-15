| cell | run | wall | device | exposed | prologue | L0 | L1 | L2 | L3-L20 | of it L8 + L14 | clock deficit | sync | over-booked | rest | host enqueue | lag at end | eff. GHz | builds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4x2k steady 131072 | WD.2 | 96.5 | 77.2 | 19.4 | 2.50 | 2.61 | 0.00 | 0.94 | 0.63 | 0.00 | 2.97 | 0.17 | 0.48 | +10.02 | 84.3 | 16.2 | 1.305 / 1.305 / 1.272 | 0 |
| 4x2k steady 131072 | WD.1 | 87.1 | 77.5 | 9.6 | 2.55 | 2.89 | 0.00 | 0.80 | 1.05 | 0.00 | 2.90 | 0.17 | 0.35 | -0.43 | 64.1 | 18.9 | 1.311 / 1.310 / 1.276 | 0 |
| 4x2k steady 131072 serving | WD.2 | 86.3 | 77.2 | 9.1 | 2.32 | 3.48 | 0.16 | 0.06 | 1.37 | 0.02 | 2.53 | 0.17 | 0.23 | -0.72 | 63.2 | 20.4 | 1.311 / 1.305 / 1.252 | 0 |
| 4x2k steady 131072 serving | WD.1 | 87.1 | 77.5 | 9.6 | 2.55 | 2.89 | 0.00 | 0.80 | 1.05 | 0.00 | 2.90 | 0.17 | 0.35 | -0.43 | 64.1 | 18.9 | 1.311 / 1.310 / 1.276 | 0 |
| 4x2k steady 262144 | WD.2 | 90.5 | 81.0 | 9.5 | 2.74 | 2.39 | 0.26 | 0.37 | 1.34 | 0.12 | 2.84 | 0.17 | 0.06 | -0.54 | 65.0 | 20.8 | 1.308 / 1.303 / 1.258 | 0 |
| 4x2k steady 262144 serving | WD.2 | 90.5 | 80.4 | 10.0 | 2.55 | 3.65 | 0.26 | 0.00 | 1.56 | 0.16 | 2.63 | 0.17 | 0.10 | -0.68 | 63.6 | 23.6 | 1.312 / 1.301 / 1.257 | 0 |
| 4x2k steady 1024000 | WD.2 | 102.8 | 91.9 | 10.9 | 2.77 | 2.66 | 0.14 | 0.39 | 2.01 | 0.42 | 3.74 | 0.17 | 0.22 | -0.75 | 67.6 | 30.5 | 1.302 / 1.298 / 1.237 | 0 |
| 4x2k steady 1024000 | WD.1 | 101.7 | 92.7 | 8.9 | 2.74 | 1.20 | 0.15 | 0.30 | 2.05 | 0.49 | 4.07 | 0.17 | 0.07 | -1.69 | 63.7 | 33.0 | 1.297 / 1.298 / 1.243 | 0 |
| 4x2k steady 1024000 serving | WD.2 | 103.8 | 97.8 | 6.0 | 2.66 | 3.61 | 0.41 | 0.00 | 2.77 | 0.62 | 3.36 | 0.17 | 3.30 | -3.62 | 65.9 | 33.6 | 1.307 / 1.304 / 1.254 | 0 |
| 4x2k steady 1024000 serving | WD.1 | 101.7 | 92.7 | 8.9 | 2.74 | 1.20 | 0.15 | 0.30 | 2.05 | 0.49 | 4.07 | 0.17 | 0.07 | -1.69 | 63.7 | 33.0 | 1.297 / 1.298 / 1.243 | 0 |

### 4x2k|steady|131072 (median of 4 profiled runs)

sections (ms a chunk, WD.2 / WD.1):
experts 33.00 / 33.24, attention 22.19 / 22.15, attn_residual 3.73 / 3.73, ffn_residual 3.31 / 3.33, indexer 3.23 / 3.25, compressor 2.33 / 2.34, q_a 1.52 / 1.52, attn_region 1.46 / 1.17, indexer_topk 1.33 / 1.32, engram_kv 1.10 / 1.11, history_gather 1.05 / 1.09, engram_add 0.73 / 0.74, indexer_keys 0.62 / 0.43, engram_rows 0.60 / 0.58, attn_index 0.43 / 0.43, chunk 0.32 / 0.32, kv 0.31 / 0.31, attn_hc 0.25 / 0.25, attn_norm 0.02 / 0.02

| section | op | per-chip shape | calls | ms | us a call | cores | WD.1 ms | WD.1 us a call | WD.1 cores |
|---|---|---|---|---|---|---|---|---|---|
| attention | bringup.ds41.sparse_sdpa | 64x256x512 bf16 · 532480x320 u8 | 18 | 7.697 | 428 | 110 | 7.684 | 427 | 110 |
| attention | bringup.ds41.grouped_matmul | 256x1280 bfp8 · 163840x256 bfp8 | 20 | 4.183 | 209 | 88 | 4.278 | 214 | 88 |
| attn_residual | bringup.ds41.mhc_post | 256x5120 bf16 · 256x20480 bf16 | 20 | 3.728 | 186 | 120 | 3.732 | 187 | 120 |
| attention | linear | 256x8192 bfp8 · 8192x5120 bfp8 | 20 | 3.135 | 157 | 88 | 3.142 | 157 | 88 |
| attention | bringup.ds41.grouped_matmul | 8x256x4096 bfp8 · 131072x256 bfp8 | 20 | 2.604 | 130 | 80 | 2.606 | 130 | 80 |
| indexer | bringup.ds41.ring_indexer_score | 32x256x128 bfp4 · 524288x128 bfp8 | 3 | 2.572 | 857 | 110 | 2.590 | 863 | 110 |
| ffn_residual | bringup.ds41.mhc_post | 256x5120 bf16 · 256x20480 bf16 | 20 | 2.536 | 127 | 120 | 2.512 | 126 | 120 |
| attention | bringup.ds41.rotary_embedding_indexed | 256x32768 bf16 · 256x64 bf16 | 20 | 1.913 | 96 | 110 | 1.930 | 97 | 110 |
| attention | bringup.ds41.rotary_embedding_indexed | 64x256x512 bf16 · 256x64 bf16 | 20 | 1.586 | 79 | 110 | 1.584 | 79 | 110 |
| indexer_topk | bringup.ds41.topk_large_indices | 256x524288 bf16 · 1x1 u32 | 3 | 1.326 | 442 | 120 | 1.317 | 439 | 120 |
| history_gather | bringup.ds41.chunk_program | 532480x320 u8 · 16384x320 u8 | 6 | 1.054 | 176 | 9 | 1.090 | 182 | 9 |
| attn_region | bringup.ds41.layer_send | 1408x512 bf16 · 256x512 bf16 | 20 | 1.035 | 52 | 1 | 0.754 | 38 | 1 |
| q_a | linear | 256x5120 bfp8 · 5120x1792 bfp8 | 17 | 0.852 | 50 | 80 | 0.853 | 50 | 80 |
| engram_kv | experimental.minimal_matmul | 1024x6144 bfp8 · 6144x6400 bfp8 | 2 | 0.787 | 394 | 110 | 0.788 | 394 | 110 |
| ffn_residual | bringup.ds41.layer_send | 192x512 bf16 · 192x512 bf16 | 20 | 0.773 | 39 | 9 | 0.818 | 41 | 9 |
| attention | bringup.ds41.sparse_sdpa | 64x256x512 bf16 · 1408x512 bf16 | 2 | 0.678 | 339 | 110 | 0.534 | 267 | 110 |
| indexer_keys | bringup.ds41.chunk_program | 524288x128 bfp8 · 65536x128 bfp8 | 5 | 0.621 | 124 | 9 | 0.432 | 72 | 9 |
| engram_add | bringup.ds41.mhc_pre_pack | 256x20480 bf16 · 256x25600 bf16 | 2 | 0.444 | 222 | 120 | 0.445 | 223 | 120 |
| engram_rows | bringup.ds41.unpack_fp8_rows_targets | Nx1x65536x192 u8 · Nx1x65536x192 u8 | 1 | 0.418 | 418 | 120 | 0.419 | 419 | 120 |
| q_a | bringup.ds41.rms_norm | 256x1792 bf16 · 256x1280 bfp8 | 17 | 0.383 | 23 | 110 | 0.383 | 23 | 110 |
| attn_region | untilize_with_unpadding | 256x512 bf16 | 20 | 0.335 | 17 | 8 | 0.335 | 17 | 8 |
| compressor | bringup.ds41.pair_pool | 1024x1024 fp32 · 512x512 fp32 | 3 | 0.327 | 109 | 120 | 0.327 | 109 | 120 |
| engram_kv | experimental.all_to_all_async_generic | 1024x6400 bf16 | 2 | 0.313 | 157 | 18 | 0.318 | 159 | 18 |
| q_a | typecast | 256x5120 bf16 · 256x5120 bfp8 | 17 | 0.287 | 17 | 80 | 0.286 | 17 | 80 |
| engram_add | bringup.ds41.mhc_post | 256x5120 bf16 · 256x20480 bf16 | 2 | 0.255 | 128 | 118 | 0.267 | 133 | 118 |
| attention | copy_host_to_device_tensor | 128x6144 bfp8 · 128x6144 bfp8 | 2 | 0.225 | 112 | 110 | 0.225 | 112 | 110 |
| kv | bringup.ds41.rms_norm | 256x1792 bf16 · 256x512 bf16 | 17 | 0.179 | 11 | 110 | 0.179 | 11 | 110 |
| compressor | bringup.ds41.high_bw_all_gather | 512x512 bf16 · 4096x512 bf16 | 3 | 0.171 | 57 | 8 | 0.178 | 59 | 8 |
| engram_rows | bringup.ds41.high_bw_all_gather | 256x6144 bfp8 · 1024x6144 bfp8 | 2 | 0.155 | 77 | 12 | 0.131 | 66 | 12 |
| attention | bringup.ds41.ckv_bfp4_rows_targets | Nx1x16384x512 bf16 · Nx1x16384x512 bf16 | 2 | 0.152 | 76 | 120 | 0.152 | 76 | 120 |
| indexer | linear | 256x5120 bfp8 · 5120x1792 bfp8 | 3 | 0.150 | 50 | 80 | 0.150 | 50 | 80 |
| compressor | bringup.ds41.high_bw_all_gather | 256x1024 fp32 · 1024x1024 fp32 | 3 | 0.144 | 48 | 12 | 0.138 | 46 | 12 |
| compressor | linear | 256x5120 bf16 · 5120x1024 bf16 | 3 | 0.130 | 43 | 88 | 0.130 | 43 | 88 |
| kv | bringup.ds41.rotary_embedding_indexed | 256x512 bf16 · 256x64 bf16 | 17 | 0.125 | 7 | 110 | 0.125 | 7 | 110 |
| indexer | linear | 256x1280 bfp8 · 1280x4096 bfp8 | 3 | 0.101 | 34 | 88 | 0.101 | 34 | 88 |
| attn_hc | bringup.ds41.mhc_pre_pack | 256x32 fp32 · 256x20480 bf16 | 1 | 0.100 | 100 | 8 | 0.100 | 100 | 8 |
| compressor | bringup.ds41.high_bw_all_gather | 1024x512 bf16 · 8192x512 bf16 | 1 | 0.099 | 99 | 8 | 0.100 | 100 | 8 |
| compressor | untilize_with_unpadding | 4096x512 bf16 | 3 | 0.095 | 32 | 64 | 0.095 | 32 | 64 |
| attn_index | multiply | 256x512 fp32 | 18 | 0.093 | 5 | 120 | 0.093 | 5 | 120 |
| chunk | bringup.ds41.chunk_program | 1x1072 u32 · 256x1 bf16 | 1 | 0.089 | 89 | 5 | 0.089 | 89 | 5 |
| indexer | bringup.ds41.rms_norm | 256x1792 bf16 · 256x1280 bf16 | 3 | 0.086 | 29 | 110 | 0.086 | 29 | 110 |
| indexer | bringup.ds41.rotary_embedding_indexed | 256x4096 bf16 · 256x64 bf16 | 3 | 0.084 | 28 | 110 | 0.084 | 28 | 110 |
| compressor | bringup.ds41.high_bw_all_gather | 512x128 bf16 · 4096x128 bf16 | 3 | 0.082 | 27 | 8 | 0.087 | 29 | 8 |
| attn_hc | matmul | 256x20480 bf16 · 20480x32 fp32 | 1 | 0.082 | 82 | 4 | 0.082 | 82 | 4 |
| indexer | bringup.ds41.unpack_fp8_rows_targets | Nx1x65536x192 u8 · Nx1x65536x192 u8 | 3 | 0.077 | 26 | 120 | 0.077 | 26 | 120 |
| chunk | bringup.ds41.ckv_bfp4_rows_targets | Nx1x16384x512 bf16 · Nx1x16384x512 bf16 | 1 | 0.077 | 77 | 120 | 0.076 | 76 | 120 |
| compressor | reshape | 4096x512 bf16 | 3 | 0.076 | 25 | 120 | 0.076 | 25 | 120 |
| compressor | multiply | 4096x512 bf16 · 4096x1 bf16 | 3 | 0.071 | 24 | 120 | 0.072 | 24 | 120 |
| attn_region | multiply | 256x512 bf16 · 256x1 bf16 | 20 | 0.071 | 4 | 120 | 0.071 | 4 | 120 |
| compressor | untilize_with_unpadding | 4096x128 bf16 | 3 | 0.069 | 23 | 64 | 0.069 | 23 | 64 |
| attn_hc | bringup.ds41.mhc_pre | 256x32 fp32 · 256x20480 bf16 | 1 | 0.066 | 66 | 120 | 0.066 | 66 | 120 |
| compressor | bringup.ds41.ckv_bfp4_rows_targets | Nx1x16384x512 bf16 · Nx1x16384x512 bf16 | 3 | 0.066 | 22 | 120 | 0.066 | 22 | 120 |
| chunk | concat | 256x5120 bf16 · 256x5120 bf16 | 1 | 0.064 | 64 | 80 | 0.067 | 67 | 80 |
| compressor | bringup.ds41.embedding | 1x4096 u32 · 8192x256 bf16 | 3 | 0.059 | 20 | 120 | 0.058 | 19 | 120 |
| attn_index | untilize_with_unpadding | 256x512 u32 | 3 | 0.055 | 18 | 8 | 0.055 | 18 | 8 |
| compressor | bringup.ds41.embedding | 1x4096 u32 · 8192x64 bf16 | 3 | 0.053 | 18 | 120 | 0.054 | 18 | 120 |
| indexer | typecast | 256x5120 bf16 · 256x5120 bfp8 | 3 | 0.052 | 17 | 80 | 0.052 | 17 | 80 |
| compressor | untilize_with_unpadding | 8192x512 bf16 | 1 | 0.050 | 50 | 86 | 0.052 | 52 | 86 |
| compressor | multiply | 8192x512 bf16 · 8192x1 bf16 | 1 | 0.048 | 48 | 120 | 0.048 | 48 | 120 |
| compressor | bringup.ds41.pack_fp8_rows | 2048x128 fp8_e4m3 · 2048x1 fp32 | 3 | 0.047 | 16 | 120 | 0.044 | 15 | 120 |
| attn_index | add | 256x512 fp32 | 9 | 0.046 | 5 | 120 | 0.047 | 5 | 120 |
| indexer | linear | 256x5120 bf16 · 5120x32 bf16 | 3 | 0.046 | 15 | 8 | 0.046 | 15 | 8 |
| compressor | bringup.ds41.chunk_program | 1048576x64 bf16 · 1024x64 bf16 | 1 | 0.041 | 41 | 4 | 0.041 | 41 | 4 |

### 4x2k|steady|131072|serving (median of 4 profiled runs)

sections (ms a chunk, WD.2 / WD.1):
experts 33.37 / 33.24, attention 22.04 / 22.15, attn_residual 3.73 / 3.73, ffn_residual 3.40 / 3.33, indexer 3.20 / 3.25, compressor 2.34 / 2.34, q_a 1.52 / 1.52, indexer_topk 1.33 / 1.32, attn_region 1.19 / 1.17, engram_kv 1.10 / 1.11, history_gather 0.77 / 1.09, engram_add 0.73 / 0.74, indexer_keys 0.59 / 0.43, engram_rows 0.59 / 0.58, attn_index 0.43 / 0.43, kv 0.32 / 0.31, chunk 0.31 / 0.32, attn_hc 0.25 / 0.25, attn_norm 0.02 / 0.02

| section | op | per-chip shape | calls | ms | us a call | cores | WD.1 ms | WD.1 us a call | WD.1 cores |
|---|---|---|---|---|---|---|---|---|---|
| attention | bringup.ds41.sparse_sdpa | 64x256x512 bf16 · 532480x320 u8 | 18 | 7.703 | 428 | 110 | 7.684 | 427 | 110 |
| attention | bringup.ds41.grouped_matmul | 256x1280 bfp8 · 163840x256 bfp8 | 20 | 4.181 | 209 | 88 | 4.278 | 214 | 88 |
| attn_residual | bringup.ds41.mhc_post | 256x5120 bf16 · 256x20480 bf16 | 20 | 3.735 | 187 | 120 | 3.732 | 187 | 120 |
| attention | linear | 256x8192 bfp8 · 8192x5120 bfp8 | 20 | 3.110 | 155 | 88 | 3.142 | 157 | 88 |
| attention | bringup.ds41.grouped_matmul | 8x256x4096 bfp8 · 131072x256 bfp8 | 20 | 2.586 | 129 | 80 | 2.606 | 130 | 80 |
| indexer | bringup.ds41.ring_indexer_score | 32x256x128 bfp4 · 524288x128 bfp8 | 3 | 2.547 | 849 | 110 | 2.590 | 863 | 110 |
| ffn_residual | bringup.ds41.mhc_post | 256x5120 bf16 · 256x20480 bf16 | 20 | 2.517 | 126 | 120 | 2.512 | 126 | 120 |
| attention | bringup.ds41.rotary_embedding_indexed | 256x32768 bf16 · 256x64 bf16 | 20 | 1.954 | 98 | 110 | 1.930 | 97 | 110 |
| attention | bringup.ds41.rotary_embedding_indexed | 64x256x512 bf16 · 256x64 bf16 | 20 | 1.593 | 80 | 110 | 1.584 | 79 | 110 |
| indexer_topk | bringup.ds41.topk_large_indices | 256x524288 bf16 · 1x1 u32 | 3 | 1.326 | 442 | 120 | 1.317 | 439 | 120 |
| ffn_residual | bringup.ds41.layer_send | 192x512 bf16 · 192x512 bf16 | 20 | 0.880 | 44 | 9 | 0.818 | 41 | 9 |
| q_a | linear | 256x5120 bfp8 · 5120x1792 bfp8 | 17 | 0.846 | 50 | 80 | 0.853 | 50 | 80 |
| engram_kv | experimental.minimal_matmul | 1024x6144 bfp8 · 6144x6400 bfp8 | 2 | 0.787 | 393 | 110 | 0.788 | 394 | 110 |
| history_gather | bringup.ds41.chunk_program | 532480x320 u8 · 16384x320 u8 | 6 | 0.766 | 128 | 9 | 1.090 | 182 | 9 |
| attn_region | bringup.ds41.layer_send | 1408x512 bf16 · 256x512 bf16 | 20 | 0.766 | 38 | 1 | 0.754 | 38 | 1 |
| attention | bringup.ds41.sparse_sdpa | 64x256x512 bf16 · 1408x512 bf16 | 2 | 0.680 | 340 | 110 | 0.534 | 267 | 110 |
| indexer_keys | bringup.ds41.chunk_program | 524288x128 bfp8 · 65536x128 bfp8 | 5 | 0.593 | 119 | 9 | 0.432 | 72 | 9 |
| engram_add | bringup.ds41.mhc_pre_pack | 256x20480 bf16 · 256x25600 bf16 | 2 | 0.441 | 220 | 120 | 0.445 | 223 | 120 |
| engram_rows | bringup.ds41.unpack_fp8_rows_targets | Nx1x65536x192 u8 · Nx1x65536x192 u8 | 1 | 0.419 | 419 | 120 | 0.419 | 419 | 120 |
| q_a | bringup.ds41.rms_norm | 256x1792 bf16 · 256x1280 bfp8 | 17 | 0.384 | 23 | 110 | 0.383 | 23 | 110 |
| attn_region | untilize_with_unpadding | 256x512 bf16 | 20 | 0.335 | 17 | 8 | 0.335 | 17 | 8 |
| compressor | bringup.ds41.pair_pool | 1024x1024 fp32 · 512x512 fp32 | 3 | 0.325 | 108 | 120 | 0.327 | 109 | 120 |
| engram_kv | experimental.all_to_all_async_generic | 1024x6400 bf16 | 2 | 0.310 | 155 | 18 | 0.318 | 159 | 18 |
| q_a | typecast | 256x5120 bf16 · 256x5120 bfp8 | 17 | 0.285 | 17 | 80 | 0.286 | 17 | 80 |
| engram_add | bringup.ds41.mhc_post | 256x5120 bf16 · 256x20480 bf16 | 2 | 0.263 | 131 | 118 | 0.267 | 133 | 118 |
| kv | bringup.ds41.rms_norm | 256x1792 bf16 · 256x512 bf16 | 17 | 0.179 | 11 | 110 | 0.179 | 11 | 110 |
| compressor | bringup.ds41.high_bw_all_gather | 512x512 bf16 · 4096x512 bf16 | 3 | 0.177 | 59 | 8 | 0.178 | 59 | 8 |
| attention | bringup.ds41.ckv_bfp4_rows_targets | Nx1x16384x512 bf16 · Nx1x16384x512 bf16 | 2 | 0.152 | 76 | 120 | 0.152 | 76 | 120 |
| indexer | linear | 256x5120 bfp8 · 5120x1792 bfp8 | 3 | 0.149 | 50 | 80 | 0.150 | 50 | 80 |
| engram_rows | bringup.ds41.high_bw_all_gather | 256x6144 bfp8 · 1024x6144 bfp8 | 2 | 0.142 | 71 | 12 | 0.131 | 66 | 12 |
| compressor | bringup.ds41.high_bw_all_gather | 256x1024 fp32 · 1024x1024 fp32 | 3 | 0.139 | 46 | 12 | 0.138 | 46 | 12 |
| compressor | linear | 256x5120 bf16 · 5120x1024 bf16 | 3 | 0.129 | 43 | 88 | 0.130 | 43 | 88 |
| kv | bringup.ds41.rotary_embedding_indexed | 256x512 bf16 · 256x64 bf16 | 17 | 0.125 | 7 | 110 | 0.125 | 7 | 110 |
| compressor | bringup.ds41.high_bw_all_gather | 1024x512 bf16 · 8192x512 bf16 | 1 | 0.100 | 100 | 8 | 0.100 | 100 | 8 |
| attn_hc | bringup.ds41.mhc_pre_pack | 256x32 fp32 · 256x20480 bf16 | 1 | 0.100 | 100 | 8 | 0.100 | 100 | 8 |
| indexer | linear | 256x1280 bfp8 · 1280x4096 bfp8 | 3 | 0.100 | 33 | 88 | 0.101 | 34 | 88 |
| compressor | untilize_with_unpadding | 4096x512 bf16 | 3 | 0.095 | 32 | 64 | 0.095 | 32 | 64 |
| attn_index | multiply | 256x512 fp32 | 18 | 0.094 | 5 | 120 | 0.093 | 5 | 120 |
| chunk | bringup.ds41.chunk_program | 1x1072 u32 · 256x1 bf16 | 1 | 0.089 | 89 | 5 | 0.089 | 89 | 5 |
| compressor | bringup.ds41.high_bw_all_gather | 512x128 bf16 · 4096x128 bf16 | 3 | 0.088 | 29 | 8 | 0.087 | 29 | 8 |
| indexer | bringup.ds41.rms_norm | 256x1792 bf16 · 256x1280 bf16 | 3 | 0.086 | 29 | 110 | 0.086 | 29 | 110 |
| indexer | bringup.ds41.rotary_embedding_indexed | 256x4096 bf16 · 256x64 bf16 | 3 | 0.083 | 28 | 110 | 0.084 | 28 | 110 |
| attn_hc | matmul | 256x20480 bf16 · 20480x32 fp32 | 1 | 0.082 | 82 | 4 | 0.082 | 82 | 4 |
| indexer | bringup.ds41.unpack_fp8_rows_targets | Nx1x65536x192 u8 · Nx1x65536x192 u8 | 3 | 0.077 | 26 | 120 | 0.077 | 26 | 120 |
| compressor | reshape | 4096x512 bf16 | 3 | 0.076 | 25 | 120 | 0.076 | 25 | 120 |
| chunk | bringup.ds41.ckv_bfp4_rows_targets | Nx1x16384x512 bf16 · Nx1x16384x512 bf16 | 1 | 0.076 | 76 | 120 | 0.076 | 76 | 120 |
| compressor | multiply | 4096x512 bf16 · 4096x1 bf16 | 3 | 0.071 | 24 | 120 | 0.072 | 24 | 120 |
| attn_region | multiply | 256x512 bf16 · 256x1 bf16 | 20 | 0.070 | 4 | 120 | 0.071 | 4 | 120 |
| compressor | untilize_with_unpadding | 4096x128 bf16 | 3 | 0.069 | 23 | 64 | 0.069 | 23 | 64 |
| attn_hc | bringup.ds41.mhc_pre | 256x32 fp32 · 256x20480 bf16 | 1 | 0.066 | 66 | 120 | 0.066 | 66 | 120 |
| compressor | bringup.ds41.ckv_bfp4_rows_targets | Nx1x16384x512 bf16 · Nx1x16384x512 bf16 | 3 | 0.066 | 22 | 120 | 0.066 | 22 | 120 |
| attention | copy_host_to_device_tensor | 128x6144 bfp8 · 128x6144 bfp8 | 1 | 0.066 | 66 | 110 | 0.225 | 112 | 110 |
| compressor | bringup.ds41.embedding | 1x4096 u32 · 8192x256 bf16 | 3 | 0.059 | 20 | 120 | 0.058 | 19 | 120 |
| chunk | concat | 256x5120 bf16 · 256x5120 bf16 | 1 | 0.058 | 58 | 80 | 0.067 | 67 | 80 |
| attn_index | untilize_with_unpadding | 256x512 u32 | 3 | 0.055 | 18 | 8 | 0.055 | 18 | 8 |
| compressor | bringup.ds41.embedding | 1x4096 u32 · 8192x64 bf16 | 3 | 0.053 | 18 | 120 | 0.054 | 18 | 120 |
| indexer | typecast | 256x5120 bf16 · 256x5120 bfp8 | 3 | 0.051 | 17 | 80 | 0.052 | 17 | 80 |
| compressor | multiply | 8192x512 bf16 · 8192x1 bf16 | 1 | 0.049 | 49 | 120 | 0.048 | 48 | 120 |
| compressor | untilize_with_unpadding | 8192x512 bf16 | 1 | 0.049 | 49 | 86 | 0.052 | 52 | 86 |
| compressor | bringup.ds41.pack_fp8_rows | 2048x128 fp8_e4m3 · 2048x1 fp32 | 3 | 0.047 | 16 | 120 | 0.044 | 15 | 120 |
| attn_index | add | 256x512 fp32 | 9 | 0.047 | 5 | 120 | 0.047 | 5 | 120 |
| indexer | linear | 256x5120 bf16 · 5120x32 bf16 | 3 | 0.047 | 16 | 8 | 0.046 | 15 | 8 |
| compressor | bringup.ds41.chunk_program | 1048576x64 bf16 · 1024x64 bf16 | 1 | 0.041 | 41 | 4 | 0.041 | 41 | 4 |
| compressor | bringup.ds41.high_bw_all_gather | 1024x128 bf16 · 8192x128 bf16 | 1 | 0.040 | 40 | 8 | 0.040 | 40 | 8 |

### 4x2k|steady|262144 (median of 4 profiled runs)

sections (ms a chunk, WD.2 / WD.1):
experts 32.99 / 0.00, attention 23.02 / 0.00, indexer 5.30 / 0.00, attn_residual 3.68 / 0.00, ffn_residual 3.37 / 0.00, indexer_topk 2.51 / 0.00, compressor 2.34 / 0.00, q_a 1.51 / 0.00, history_gather 1.37 / 0.00, attn_region 1.32 / 0.00, engram_kv 1.10 / 0.00, engram_add 0.73 / 0.00, attn_index 0.43 / 0.00, kv 0.31 / 0.00, attn_hc 0.25 / 0.00, chunk 0.24 / 0.00, indexer_keys 0.12 / 0.00, engram_rows 0.08 / 0.00, attn_norm 0.02 / 0.00

| section | op | per-chip shape | calls | ms | us a call | cores | WD.1 ms | WD.1 us a call | WD.1 cores |
|---|---|---|---|---|---|---|---|---|---|
| attention | bringup.ds41.sparse_sdpa | 64x256x512 bf16 · 532480x320 u8 | 18 | 7.710 | 428 | 110 | 0.000 | - | 0 |
| indexer | bringup.ds41.ring_indexer_score | 32x256x128 bfp4 · 524288x128 bfp8 | 3 | 4.482 | 1494 | 110 | 0.000 | - | 0 |
| attention | bringup.ds41.grouped_matmul | 256x1280 bfp8 · 163840x256 bfp8 | 20 | 4.069 | 203 | 88 | 0.000 | - | 0 |
| attn_residual | bringup.ds41.mhc_post | 256x5120 bf16 · 256x20480 bf16 | 20 | 3.679 | 184 | 120 | 0.000 | - | 0 |
| attention | linear | 256x8192 bfp8 · 8192x5120 bfp8 | 20 | 3.082 | 154 | 88 | 0.000 | - | 0 |
| attention | bringup.ds41.grouped_matmul | 8x256x4096 bfp8 · 131072x256 bfp8 | 20 | 2.564 | 128 | 80 | 0.000 | - | 0 |
| indexer_topk | bringup.ds41.topk_large_indices | 256x524288 bf16 · 1x1 u32 | 3 | 2.514 | 838 | 120 | 0.000 | - | 0 |
| ffn_residual | bringup.ds41.mhc_post | 256x5120 bf16 · 256x20480 bf16 | 20 | 2.500 | 125 | 120 | 0.000 | - | 0 |
| attention | bringup.ds41.rotary_embedding_indexed | 256x32768 bf16 · 256x64 bf16 | 20 | 1.818 | 91 | 110 | 0.000 | - | 0 |
| attention | bringup.ds41.rotary_embedding_indexed | 64x256x512 bf16 · 256x64 bf16 | 20 | 1.594 | 80 | 110 | 0.000 | - | 0 |
| history_gather | bringup.ds41.gather_engine | 32x64 u32 | 27 | 1.366 | 51 | 9 | 0.000 | - | 0 |
| attention | bringup.ds41.unpack_fp8_rows_targets | Nx1x65536x192 u8 · Nx1x65536x192 u8 | 3 | 0.929 | 310 | 110 | 0.000 | - | 0 |
| attn_region | bringup.ds41.layer_send | 1408x512 bf16 · 256x512 bf16 | 20 | 0.897 | 45 | 1 | 0.000 | - | 0 |
| ffn_residual | bringup.ds41.layer_send | 192x512 bf16 · 192x512 bf16 | 20 | 0.867 | 43 | 9 | 0.000 | - | 0 |
| q_a | linear | 256x5120 bfp8 · 5120x1792 bfp8 | 17 | 0.838 | 49 | 80 | 0.000 | - | 0 |
| engram_kv | experimental.minimal_matmul | 1024x6144 bfp8 · 6144x6400 bfp8 | 2 | 0.786 | 393 | 110 | 0.000 | - | 0 |
| engram_add | bringup.ds41.mhc_pre_pack | 256x20480 bf16 · 256x25600 bf16 | 2 | 0.438 | 219 | 120 | 0.000 | - | 0 |
| attention | bringup.ds41.ckv_bfp4_rows_targets | Nx1x16384x512 bf16 · Nx1x16384x512 bf16 | 3 | 0.436 | 145 | 120 | 0.000 | - | 0 |
| attention | bringup.ds41.sparse_sdpa | 64x256x512 bf16 · 1408x512 bf16 | 2 | 0.419 | 210 | 110 | 0.000 | - | 0 |
| q_a | bringup.ds41.rms_norm | 256x1792 bf16 · 256x1280 bfp8 | 17 | 0.383 | 23 | 110 | 0.000 | - | 0 |
| attn_region | untilize_with_unpadding | 256x512 bf16 | 20 | 0.335 | 17 | 8 | 0.000 | - | 0 |
| compressor | bringup.ds41.pair_pool | 1024x1024 fp32 · 512x512 fp32 | 3 | 0.323 | 108 | 120 | 0.000 | - | 0 |
| engram_kv | experimental.all_to_all_async_generic | 1024x6400 bf16 | 2 | 0.317 | 158 | 18 | 0.000 | - | 0 |
| q_a | typecast | 256x5120 bf16 · 256x5120 bfp8 | 17 | 0.285 | 17 | 80 | 0.000 | - | 0 |
| engram_add | bringup.ds41.mhc_post | 256x5120 bf16 · 256x20480 bf16 | 2 | 0.267 | 133 | 118 | 0.000 | - | 0 |
| attention | copy_host_to_device_tensor | 128x6144 bfp8 · 128x6144 bfp8 | 2 | 0.262 | 131 | 110 | 0.000 | - | 0 |
| compressor | bringup.ds41.high_bw_all_gather | 512x512 bf16 · 4096x512 bf16 | 3 | 0.179 | 60 | 8 | 0.000 | - | 0 |
| kv | bringup.ds41.rms_norm | 256x1792 bf16 · 256x512 bf16 | 17 | 0.179 | 11 | 110 | 0.000 | - | 0 |
| indexer | linear | 256x5120 bfp8 · 5120x1792 bfp8 | 3 | 0.150 | 50 | 80 | 0.000 | - | 0 |
| compressor | bringup.ds41.high_bw_all_gather | 256x1024 fp32 · 1024x1024 fp32 | 3 | 0.141 | 47 | 12 | 0.000 | - | 0 |
| compressor | linear | 256x5120 bf16 · 5120x1024 bf16 | 3 | 0.128 | 43 | 88 | 0.000 | - | 0 |
| kv | bringup.ds41.rotary_embedding_indexed | 256x512 bf16 · 256x64 bf16 | 17 | 0.125 | 7 | 110 | 0.000 | - | 0 |
| indexer_keys | bringup.ds41.chunk_program | 524288x128 bfp8 · 65536x128 bfp8 | 3 | 0.122 | 41 | 9 | 0.000 | - | 0 |
| indexer | bringup.ds41.rotary_embedding_indexed | 256x512 bf16 · 256x64 bf16 | 3 | 0.115 | 38 | 110 | 0.000 | - | 0 |
| attention | bringup.ds41.high_bw_all_gather | 256x6144 bfp8 · 1024x6144 bfp8 | 1 | 0.107 | 107 | 12 | 0.000 | - | 0 |
| compressor | bringup.ds41.high_bw_all_gather | 1024x512 bf16 · 8192x512 bf16 | 1 | 0.100 | 100 | 8 | 0.000 | - | 0 |
| attn_hc | bringup.ds41.mhc_pre_pack | 256x32 fp32 · 256x20480 bf16 | 1 | 0.100 | 100 | 8 | 0.000 | - | 0 |
| indexer | linear | 256x1280 bfp8 · 1280x4096 bfp8 | 3 | 0.099 | 33 | 88 | 0.000 | - | 0 |
| compressor | untilize_with_unpadding | 4096x512 bf16 | 3 | 0.094 | 31 | 64 | 0.000 | - | 0 |
| attn_index | multiply | 256x512 fp32 | 18 | 0.093 | 5 | 120 | 0.000 | - | 0 |
| chunk | bringup.ds41.chunk_program | 1x1072 u32 · 256x1 bf16 | 1 | 0.089 | 89 | 5 | 0.000 | - | 0 |
| compressor | bringup.ds41.high_bw_all_gather | 512x128 bf16 · 4096x128 bf16 | 3 | 0.089 | 30 | 8 | 0.000 | - | 0 |
| indexer | bringup.ds41.rms_norm | 256x1792 bf16 · 256x1280 bf16 | 3 | 0.086 | 29 | 110 | 0.000 | - | 0 |
| indexer | bringup.ds41.rotary_embedding_indexed | 256x4096 bf16 · 256x64 bf16 | 3 | 0.083 | 28 | 110 | 0.000 | - | 0 |
| attn_hc | matmul | 256x20480 bf16 · 20480x32 fp32 | 1 | 0.082 | 82 | 4 | 0.000 | - | 0 |
| indexer | bringup.ds41.unpack_fp8_rows_targets | Nx1x65536x192 u8 · Nx1x65536x192 u8 | 3 | 0.077 | 26 | 120 | 0.000 | - | 0 |
| compressor | reshape | 4096x512 bf16 | 3 | 0.077 | 26 | 120 | 0.000 | - | 0 |
| compressor | multiply | 4096x512 bf16 · 4096x1 bf16 | 3 | 0.071 | 24 | 120 | 0.000 | - | 0 |
| attn_region | multiply | 256x512 bf16 · 256x1 bf16 | 20 | 0.070 | 3 | 120 | 0.000 | - | 0 |
| compressor | untilize_with_unpadding | 4096x128 bf16 | 3 | 0.069 | 23 | 64 | 0.000 | - | 0 |
| indexer | mesh_partition | 1024x64 bf16 | 2 | 0.067 | 34 | 16 | 0.000 | - | 0 |
| attn_hc | bringup.ds41.mhc_pre | 256x32 fp32 · 256x20480 bf16 | 1 | 0.067 | 67 | 120 | 0.000 | - | 0 |
| compressor | bringup.ds41.ckv_bfp4_rows_targets | Nx1x16384x512 bf16 · Nx1x16384x512 bf16 | 3 | 0.066 | 22 | 120 | 0.000 | - | 0 |
| engram_rows | bringup.ds41.high_bw_all_gather | 256x6144 bfp8 · 1024x6144 bfp8 | 1 | 0.063 | 63 | 12 | 0.000 | - | 0 |
| chunk | concat | 256x5120 bf16 · 256x5120 bf16 | 1 | 0.060 | 60 | 80 | 0.000 | - | 0 |
| compressor | bringup.ds41.embedding | 1x4096 u32 · 8192x256 bf16 | 3 | 0.058 | 19 | 120 | 0.000 | - | 0 |
| attn_index | untilize_with_unpadding | 256x512 u32 | 3 | 0.055 | 18 | 8 | 0.000 | - | 0 |
| indexer | typecast | 256x5120 bf16 · 256x5120 bfp8 | 3 | 0.055 | 18 | 80 | 0.000 | - | 0 |
| compressor | bringup.ds41.embedding | 1x4096 u32 · 8192x64 bf16 | 3 | 0.053 | 18 | 120 | 0.000 | - | 0 |
| compressor | untilize_with_unpadding | 8192x512 bf16 | 1 | 0.048 | 48 | 86 | 0.000 | - | 0 |
| compressor | multiply | 8192x512 bf16 · 8192x1 bf16 | 1 | 0.048 | 48 | 120 | 0.000 | - | 0 |
| attn_index | add | 256x512 fp32 | 9 | 0.047 | 5 | 120 | 0.000 | - | 0 |
| compressor | bringup.ds41.pack_fp8_rows | 2048x128 fp8_e4m3 · 2048x1 fp32 | 3 | 0.047 | 16 | 120 | 0.000 | - | 0 |
| indexer | linear | 256x5120 bf16 · 5120x32 bf16 | 3 | 0.047 | 16 | 8 | 0.000 | - | 0 |
| compressor | bringup.ds41.chunk_program | 1048576x64 bf16 · 1024x64 bf16 | 1 | 0.041 | 41 | 4 | 0.000 | - | 0 |

### 4x2k|steady|262144|serving (median of 4 profiled runs)

sections (ms a chunk, WD.2 / WD.1):
experts 32.76 / 0.00, attention 22.98 / 0.00, indexer 5.36 / 0.00, attn_residual 3.77 / 0.00, ffn_residual 3.31 / 0.00, indexer_topk 2.51 / 0.00, compressor 2.33 / 0.00, q_a 1.52 / 0.00, attn_region 1.45 / 0.00, engram_kv 1.10 / 0.00, engram_add 0.74 / 0.00, attn_index 0.43 / 0.00, history_gather 0.39 / 0.00, kv 0.32 / 0.00, attn_hc 0.25 / 0.00, chunk 0.25 / 0.00, indexer_keys 0.12 / 0.00, engram_rows 0.08 / 0.00, attn_norm 0.02 / 0.00

| section | op | per-chip shape | calls | ms | us a call | cores | WD.1 ms | WD.1 us a call | WD.1 cores |
|---|---|---|---|---|---|---|---|---|---|
| attention | bringup.ds41.sparse_sdpa | 64x256x512 bf16 · 532480x320 u8 | 18 | 7.731 | 430 | 110 | 0.000 | - | 0 |
| indexer | bringup.ds41.ring_indexer_score | 32x256x128 bfp4 · 524288x128 bfp8 | 3 | 4.364 | 1455 | 110 | 0.000 | - | 0 |
| attention | bringup.ds41.grouped_matmul | 256x1280 bfp8 · 163840x256 bfp8 | 20 | 4.144 | 207 | 88 | 0.000 | - | 0 |
| attn_residual | bringup.ds41.mhc_post | 256x5120 bf16 · 256x20480 bf16 | 20 | 3.774 | 189 | 120 | 0.000 | - | 0 |
| attention | linear | 256x8192 bfp8 · 8192x5120 bfp8 | 20 | 3.140 | 157 | 88 | 0.000 | - | 0 |
| attention | bringup.ds41.grouped_matmul | 8x256x4096 bfp8 · 131072x256 bfp8 | 20 | 2.618 | 131 | 80 | 0.000 | - | 0 |
| indexer_topk | bringup.ds41.topk_large_indices | 256x524288 bf16 · 1x1 u32 | 3 | 2.514 | 838 | 120 | 0.000 | - | 0 |
| ffn_residual | bringup.ds41.mhc_post | 256x5120 bf16 · 256x20480 bf16 | 20 | 2.511 | 126 | 120 | 0.000 | - | 0 |
| attention | bringup.ds41.rotary_embedding_indexed | 256x32768 bf16 · 256x64 bf16 | 20 | 1.830 | 91 | 110 | 0.000 | - | 0 |
| attention | bringup.ds41.rotary_embedding_indexed | 64x256x512 bf16 · 256x64 bf16 | 20 | 1.603 | 80 | 110 | 0.000 | - | 0 |
| attn_region | bringup.ds41.layer_send | 1408x512 bf16 · 256x512 bf16 | 20 | 1.029 | 51 | 1 | 0.000 | - | 0 |
| attention | bringup.ds41.unpack_fp8_rows_targets | Nx1x65536x192 u8 · Nx1x65536x192 u8 | 3 | 0.932 | 311 | 110 | 0.000 | - | 0 |
| q_a | linear | 256x5120 bfp8 · 5120x1792 bfp8 | 17 | 0.850 | 50 | 80 | 0.000 | - | 0 |
| ffn_residual | bringup.ds41.layer_send | 192x512 bf16 · 192x512 bf16 | 20 | 0.795 | 40 | 9 | 0.000 | - | 0 |
| engram_kv | experimental.minimal_matmul | 1024x6144 bfp8 · 6144x6400 bfp8 | 2 | 0.787 | 393 | 110 | 0.000 | - | 0 |
| attention | bringup.ds41.sparse_sdpa | 64x256x512 bf16 · 1408x512 bf16 | 2 | 0.448 | 224 | 110 | 0.000 | - | 0 |
| engram_add | bringup.ds41.mhc_pre_pack | 256x20480 bf16 · 256x25600 bf16 | 2 | 0.445 | 223 | 120 | 0.000 | - | 0 |
| attention | bringup.ds41.ckv_bfp4_rows_targets | Nx1x16384x512 bf16 · Nx1x16384x512 bf16 | 3 | 0.444 | 148 | 120 | 0.000 | - | 0 |
| history_gather | bringup.ds41.gather_engine | 32x64 u32 | 27 | 0.390 | 14 | 9 | 0.000 | - | 0 |
| q_a | bringup.ds41.rms_norm | 256x1792 bf16 · 256x1280 bfp8 | 17 | 0.381 | 22 | 110 | 0.000 | - | 0 |
| attn_region | untilize_with_unpadding | 256x512 bf16 | 20 | 0.334 | 17 | 8 | 0.000 | - | 0 |
| compressor | bringup.ds41.pair_pool | 1024x1024 fp32 · 512x512 fp32 | 3 | 0.327 | 109 | 120 | 0.000 | - | 0 |
| engram_kv | experimental.all_to_all_async_generic | 1024x6400 bf16 | 2 | 0.309 | 154 | 18 | 0.000 | - | 0 |
| q_a | typecast | 256x5120 bf16 · 256x5120 bfp8 | 17 | 0.285 | 17 | 80 | 0.000 | - | 0 |
| engram_add | bringup.ds41.mhc_post | 256x5120 bf16 · 256x20480 bf16 | 2 | 0.264 | 132 | 118 | 0.000 | - | 0 |
| indexer | bringup.ds41.rotary_embedding_indexed | 256x512 bf16 · 256x64 bf16 | 3 | 0.203 | 68 | 110 | 0.000 | - | 0 |
| kv | bringup.ds41.rms_norm | 256x1792 bf16 · 256x512 bf16 | 17 | 0.178 | 10 | 110 | 0.000 | - | 0 |
| compressor | bringup.ds41.high_bw_all_gather | 512x512 bf16 · 4096x512 bf16 | 3 | 0.173 | 58 | 8 | 0.000 | - | 0 |
| indexer | bringup.ds41.rms_norm | 256x1792 bf16 · 256x512 bf16 | 3 | 0.170 | 57 | 110 | 0.000 | - | 0 |
| indexer | linear | 256x5120 bfp8 · 5120x1792 bfp8 | 3 | 0.154 | 51 | 80 | 0.000 | - | 0 |
| compressor | bringup.ds41.high_bw_all_gather | 256x1024 fp32 · 1024x1024 fp32 | 3 | 0.141 | 47 | 12 | 0.000 | - | 0 |
| compressor | linear | 256x5120 bf16 · 5120x1024 bf16 | 3 | 0.129 | 43 | 88 | 0.000 | - | 0 |
| kv | bringup.ds41.rotary_embedding_indexed | 256x512 bf16 · 256x64 bf16 | 17 | 0.126 | 7 | 110 | 0.000 | - | 0 |
| indexer_keys | bringup.ds41.chunk_program | 524288x128 bfp8 · 65536x128 bfp8 | 3 | 0.123 | 41 | 9 | 0.000 | - | 0 |
| indexer | linear | 256x1280 bfp8 · 1280x4096 bfp8 | 3 | 0.101 | 34 | 88 | 0.000 | - | 0 |
| attn_hc | bringup.ds41.mhc_pre_pack | 256x32 fp32 · 256x20480 bf16 | 1 | 0.100 | 100 | 8 | 0.000 | - | 0 |
| compressor | bringup.ds41.high_bw_all_gather | 1024x512 bf16 · 8192x512 bf16 | 1 | 0.099 | 99 | 8 | 0.000 | - | 0 |
| compressor | untilize_with_unpadding | 4096x512 bf16 | 3 | 0.094 | 31 | 64 | 0.000 | - | 0 |
| attn_index | multiply | 256x512 fp32 | 18 | 0.093 | 5 | 120 | 0.000 | - | 0 |
| chunk | bringup.ds41.chunk_program | 1x1072 u32 · 256x1 bf16 | 1 | 0.089 | 89 | 5 | 0.000 | - | 0 |
| indexer | bringup.ds41.rms_norm | 256x1792 bf16 · 256x1280 bf16 | 3 | 0.087 | 29 | 110 | 0.000 | - | 0 |
| indexer | bringup.ds41.rotary_embedding_indexed | 256x4096 bf16 · 256x64 bf16 | 3 | 0.084 | 28 | 110 | 0.000 | - | 0 |
| compressor | bringup.ds41.high_bw_all_gather | 512x128 bf16 · 4096x128 bf16 | 3 | 0.082 | 27 | 8 | 0.000 | - | 0 |
| attn_hc | matmul | 256x20480 bf16 · 20480x32 fp32 | 1 | 0.082 | 82 | 4 | 0.000 | - | 0 |
| indexer | bringup.ds41.unpack_fp8_rows_targets | Nx1x65536x192 u8 · Nx1x65536x192 u8 | 3 | 0.077 | 26 | 120 | 0.000 | - | 0 |
| compressor | reshape | 4096x512 bf16 | 3 | 0.076 | 25 | 120 | 0.000 | - | 0 |
| compressor | multiply | 4096x512 bf16 · 4096x1 bf16 | 3 | 0.071 | 24 | 120 | 0.000 | - | 0 |
| attn_region | multiply | 256x512 bf16 · 256x1 bf16 | 20 | 0.070 | 4 | 120 | 0.000 | - | 0 |
| compressor | untilize_with_unpadding | 4096x128 bf16 | 3 | 0.069 | 23 | 64 | 0.000 | - | 0 |
| attn_hc | bringup.ds41.mhc_pre | 256x32 fp32 · 256x20480 bf16 | 1 | 0.067 | 67 | 120 | 0.000 | - | 0 |
| compressor | bringup.ds41.ckv_bfp4_rows_targets | Nx1x16384x512 bf16 · Nx1x16384x512 bf16 | 3 | 0.066 | 22 | 120 | 0.000 | - | 0 |
| chunk | concat | 256x5120 bf16 · 256x5120 bf16 | 1 | 0.064 | 64 | 80 | 0.000 | - | 0 |
| engram_rows | bringup.ds41.high_bw_all_gather | 256x6144 bfp8 · 1024x6144 bfp8 | 1 | 0.064 | 64 | 12 | 0.000 | - | 0 |
| attention | bringup.ds41.high_bw_all_gather | 256x6144 bfp8 · 1024x6144 bfp8 | 1 | 0.062 | 62 | 12 | 0.000 | - | 0 |
| compressor | bringup.ds41.embedding | 1x4096 u32 · 8192x256 bf16 | 3 | 0.059 | 20 | 120 | 0.000 | - | 0 |
| attn_index | untilize_with_unpadding | 256x512 u32 | 3 | 0.055 | 18 | 8 | 0.000 | - | 0 |
| indexer | typecast | 256x5120 bf16 · 256x5120 bfp8 | 3 | 0.054 | 18 | 80 | 0.000 | - | 0 |
| compressor | bringup.ds41.embedding | 1x4096 u32 · 8192x64 bf16 | 3 | 0.053 | 18 | 120 | 0.000 | - | 0 |
| indexer | linear | 256x5120 bf16 · 5120x32 bf16 | 3 | 0.052 | 17 | 8 | 0.000 | - | 0 |
| compressor | untilize_with_unpadding | 8192x512 bf16 | 1 | 0.050 | 50 | 86 | 0.000 | - | 0 |
| compressor | multiply | 8192x512 bf16 · 8192x1 bf16 | 1 | 0.048 | 48 | 120 | 0.000 | - | 0 |
| attn_index | add | 256x512 fp32 | 9 | 0.047 | 5 | 120 | 0.000 | - | 0 |
| compressor | bringup.ds41.pack_fp8_rows | 2048x128 fp8_e4m3 · 2048x1 fp32 | 3 | 0.047 | 16 | 120 | 0.000 | - | 0 |
| compressor | bringup.ds41.chunk_program | 1048576x64 bf16 · 1024x64 bf16 | 1 | 0.041 | 41 | 4 | 0.000 | - | 0 |

### 4x2k|steady|1024000 (median of 4 profiled runs)

sections (ms a chunk, WD.2 / WD.1):
experts 31.29 / 31.15, attention 26.74 / 27.12, indexer 16.49 / 16.10, attn_residual 3.92 / 3.92, ffn_residual 3.29 / 3.29, compressor 2.34 / 2.33, q_a 1.51 / 1.52, attn_region 1.50 / 1.52, engram_kv 1.09 / 1.09, history_gather 0.91 / 0.63, engram_add 0.73 / 0.74, indexer_topk 0.63 / 0.63, attn_index 0.43 / 0.43, kv 0.31 / 0.31, attn_hc 0.25 / 0.25, chunk 0.24 / 0.25, indexer_keys 0.12 / 0.12, engram_rows 0.08 / 0.07, attn_norm 0.02 / 0.02

| section | op | per-chip shape | calls | ms | us a call | cores | WD.1 ms | WD.1 us a call | WD.1 cores |
|---|---|---|---|---|---|---|---|---|---|
| indexer | bringup.ds41.ring_indexer_score | 32x256x128 bfp4 · 524288x128 bfp8 | 3 | 15.716 | 5239 | 110 | 15.420 | 5140 | 110 |
| attention | bringup.ds41.sparse_sdpa | 64x256x512 bf16 · 532480x320 u8 | 18 | 7.858 | 437 | 110 | 7.684 | 427 | 110 |
| attention | bringup.ds41.grouped_matmul | 256x1280 bfp8 · 163840x256 bfp8 | 20 | 4.162 | 208 | 88 | 4.506 | 225 | 88 |
| attn_residual | bringup.ds41.mhc_post | 256x5120 bf16 · 256x20480 bf16 | 20 | 3.916 | 196 | 120 | 3.826 | 191 | 120 |
| attention | bringup.ds41.unpack_fp8_rows_targets | Nx1x65536x192 u8 · Nx1x65536x192 u8 | 3 | 3.476 | 1159 | 110 | 3.491 | 1164 | 110 |
| attention | linear | 256x8192 bfp8 · 8192x5120 bfp8 | 20 | 3.105 | 155 | 88 | 3.147 | 157 | 88 |
| attention | bringup.ds41.grouped_matmul | 8x256x4096 bfp8 · 131072x256 bfp8 | 20 | 2.629 | 131 | 80 | 2.643 | 132 | 80 |
| ffn_residual | bringup.ds41.mhc_post | 256x5120 bf16 · 256x20480 bf16 | 20 | 2.488 | 124 | 120 | 2.512 | 126 | 120 |
| attention | bringup.ds41.rotary_embedding_indexed | 256x32768 bf16 · 256x64 bf16 | 20 | 1.870 | 94 | 110 | 2.094 | 105 | 110 |
| attention | bringup.ds41.rotary_embedding_indexed | 64x256x512 bf16 · 256x64 bf16 | 20 | 1.616 | 81 | 110 | 1.631 | 82 | 110 |
| attention | bringup.ds41.ckv_bfp4_rows_targets | Nx1x16384x512 bf16 · Nx1x16384x512 bf16 | 3 | 1.295 | 432 | 120 | 1.272 | 424 | 120 |
| attn_region | bringup.ds41.layer_send | 1408x512 bf16 · 256x512 bf16 | 20 | 1.076 | 54 | 1 | 1.096 | 55 | 1 |
| history_gather | bringup.ds41.gather_engine | 32x64 u32 | 43 | 0.913 | 21 | 9 | 0.628 | 15 | 9 |
| q_a | linear | 256x5120 bfp8 · 5120x1792 bfp8 | 17 | 0.843 | 50 | 80 | 0.852 | 50 | 80 |
| ffn_residual | bringup.ds41.layer_send | 192x512 bf16 · 192x512 bf16 | 20 | 0.799 | 40 | 9 | 0.775 | 39 | 9 |
| engram_kv | experimental.minimal_matmul | 1024x6144 bfp8 · 6144x6400 bfp8 | 2 | 0.786 | 393 | 110 | 0.787 | 393 | 110 |
| indexer_topk | bringup.ds41.topk_large_indices | 256x524288 bf16 · 256x16384 bf16 | 3 | 0.629 | 210 | 120 | 0.629 | 210 | 120 |
| attention | bringup.ds41.sparse_sdpa | 64x256x512 bf16 · 1408x512 bf16 | 2 | 0.471 | 235 | 110 | 0.449 | 225 | 110 |
| engram_add | bringup.ds41.mhc_pre_pack | 256x20480 bf16 · 256x25600 bf16 | 2 | 0.438 | 219 | 120 | 0.444 | 222 | 120 |
| q_a | bringup.ds41.rms_norm | 256x1792 bf16 · 256x1280 bfp8 | 17 | 0.383 | 23 | 110 | 0.383 | 23 | 110 |
| attn_region | untilize_with_unpadding | 256x512 bf16 | 20 | 0.335 | 17 | 8 | 0.335 | 17 | 8 |
| compressor | bringup.ds41.pair_pool | 1024x1024 fp32 · 512x512 fp32 | 3 | 0.323 | 108 | 120 | 0.327 | 109 | 120 |
| engram_kv | experimental.all_to_all_async_generic | 1024x6400 bf16 | 2 | 0.302 | 151 | 18 | 0.306 | 153 | 18 |
| q_a | typecast | 256x5120 bf16 · 256x5120 bfp8 | 17 | 0.286 | 17 | 80 | 0.286 | 17 | 80 |
| engram_add | bringup.ds41.mhc_post | 256x5120 bf16 · 256x20480 bf16 | 2 | 0.263 | 132 | 118 | 0.268 | 134 | 118 |
| compressor | bringup.ds41.high_bw_all_gather | 512x512 bf16 · 4096x512 bf16 | 3 | 0.184 | 61 | 8 | 0.182 | 61 | 8 |
| kv | bringup.ds41.rms_norm | 256x1792 bf16 · 256x512 bf16 | 17 | 0.179 | 11 | 110 | 0.179 | 11 | 110 |
| indexer | linear | 256x5120 bfp8 · 5120x1792 bfp8 | 3 | 0.157 | 52 | 80 | 0.158 | 53 | 80 |
| compressor | bringup.ds41.high_bw_all_gather | 256x1024 fp32 · 1024x1024 fp32 | 3 | 0.143 | 48 | 12 | 0.137 | 46 | 12 |
| attention | copy_host_to_device_tensor | 128x6144 bfp8 · 128x6144 bfp8 | 2 | 0.130 | 65 | 120 | 0.089 | 89 | 110 |
| compressor | linear | 256x5120 bf16 · 5120x1024 bf16 | 3 | 0.128 | 43 | 88 | 0.130 | 43 | 88 |
| indexer | bringup.ds41.rms_norm | 256x1792 bf16 · 256x512 bf16 | 3 | 0.128 | 43 | 110 | 0.033 | 11 | 110 |
| kv | bringup.ds41.rotary_embedding_indexed | 256x512 bf16 · 256x64 bf16 | 17 | 0.125 | 7 | 110 | 0.125 | 7 | 110 |
| indexer_keys | bringup.ds41.chunk_program | 524288x128 bfp8 · 65536x128 bfp8 | 3 | 0.122 | 41 | 9 | 0.119 | 40 | 9 |
| indexer | linear | 256x1280 bfp8 · 1280x4096 bfp8 | 3 | 0.101 | 34 | 88 | 0.103 | 34 | 88 |
| attn_hc | bringup.ds41.mhc_pre_pack | 256x32 fp32 · 256x20480 bf16 | 1 | 0.100 | 100 | 8 | 0.100 | 100 | 8 |
| attention | bringup.ds41.high_bw_all_gather | 256x6144 bfp8 · 1024x6144 bfp8 | 1 | 0.100 | 100 | 12 | 0.089 | 89 | 12 |
| compressor | bringup.ds41.high_bw_all_gather | 1024x512 bf16 · 8192x512 bf16 | 1 | 0.099 | 99 | 8 | 0.099 | 99 | 8 |
| attn_index | multiply | 256x512 fp32 | 18 | 0.094 | 5 | 120 | 0.094 | 5 | 120 |
| compressor | untilize_with_unpadding | 4096x512 bf16 | 3 | 0.094 | 31 | 64 | 0.094 | 31 | 64 |
| chunk | bringup.ds41.chunk_program | 1x1072 u32 · 256x1 bf16 | 1 | 0.089 | 89 | 5 | 0.089 | 89 | 5 |
| indexer | bringup.ds41.rms_norm | 256x1792 bf16 · 256x1280 bf16 | 3 | 0.088 | 29 | 110 | 0.088 | 29 | 110 |
| indexer | bringup.ds41.rotary_embedding_indexed | 256x4096 bf16 · 256x64 bf16 | 3 | 0.085 | 28 | 110 | 0.085 | 28 | 110 |
| attn_hc | matmul | 256x20480 bf16 · 20480x32 fp32 | 1 | 0.082 | 82 | 4 | 0.082 | 82 | 4 |
| compressor | bringup.ds41.high_bw_all_gather | 512x128 bf16 · 4096x128 bf16 | 3 | 0.082 | 27 | 8 | 0.076 | 25 | 8 |
| indexer | bringup.ds41.unpack_fp8_rows_targets | Nx1x65536x192 u8 · Nx1x65536x192 u8 | 3 | 0.077 | 26 | 120 | 0.077 | 26 | 120 |
| compressor | reshape | 4096x512 bf16 | 3 | 0.076 | 25 | 120 | 0.076 | 25 | 120 |
| compressor | multiply | 4096x512 bf16 · 4096x1 bf16 | 3 | 0.071 | 24 | 120 | 0.072 | 24 | 120 |
| attn_region | multiply | 256x512 bf16 · 256x1 bf16 | 20 | 0.070 | 3 | 120 | 0.071 | 4 | 120 |
| compressor | untilize_with_unpadding | 4096x128 bf16 | 3 | 0.069 | 23 | 64 | 0.068 | 23 | 64 |
| attn_hc | bringup.ds41.mhc_pre | 256x32 fp32 · 256x20480 bf16 | 1 | 0.066 | 66 | 120 | 0.066 | 66 | 120 |
| compressor | bringup.ds41.ckv_bfp4_rows_targets | Nx1x16384x512 bf16 · Nx1x16384x512 bf16 | 3 | 0.066 | 22 | 120 | 0.066 | 22 | 120 |
| engram_rows | bringup.ds41.high_bw_all_gather | 256x6144 bfp8 · 1024x6144 bfp8 | 1 | 0.063 | 63 | 12 | 0.061 | 61 | 12 |
| chunk | concat | 256x5120 bf16 · 256x5120 bf16 | 1 | 0.059 | 59 | 80 | 0.066 | 66 | 80 |
| compressor | bringup.ds41.embedding | 1x4096 u32 · 8192x256 bf16 | 3 | 0.058 | 19 | 120 | 0.058 | 19 | 120 |
| indexer | typecast | 256x5120 bf16 · 256x5120 bfp8 | 3 | 0.055 | 18 | 80 | 0.055 | 18 | 80 |
| attn_index | untilize_with_unpadding | 256x512 u32 | 3 | 0.055 | 18 | 8 | 0.055 | 18 | 8 |
| compressor | bringup.ds41.embedding | 1x4096 u32 · 8192x64 bf16 | 3 | 0.053 | 18 | 120 | 0.053 | 18 | 120 |
| compressor | untilize_with_unpadding | 8192x512 bf16 | 1 | 0.049 | 49 | 86 | 0.051 | 51 | 86 |
| compressor | multiply | 8192x512 bf16 · 8192x1 bf16 | 1 | 0.048 | 48 | 120 | 0.049 | 49 | 120 |
| attn_index | add | 256x512 fp32 | 9 | 0.047 | 5 | 120 | 0.047 | 5 | 120 |
| compressor | bringup.ds41.pack_fp8_rows | 2048x128 fp8_e4m3 · 2048x1 fp32 | 3 | 0.047 | 16 | 120 | 0.044 | 15 | 120 |
| indexer | linear | 256x5120 bf16 · 5120x32 bf16 | 3 | 0.046 | 15 | 8 | 0.047 | 16 | 8 |
| compressor | bringup.ds41.chunk_program | 1048576x64 bf16 · 1024x64 bf16 | 1 | 0.041 | 41 | 4 | 0.041 | 41 | 4 |
| attn_residual | copy_host_to_device_tensor | 128x6144 bfp8 · 128x6144 bfp8 | 0 | 0.000 | - | 0 | 0.092 | 92 | 120 |

### 4x2k|steady|1024000|serving (median of 4 profiled runs)

sections (ms a chunk, WD.2 / WD.1):
experts 31.15 / 31.15, attention 26.54 / 27.12, indexer 15.53 / 16.10, attn_residual 3.92 / 3.92, ffn_residual 3.42 / 3.29, compressor 2.34 / 2.33, attn_region 1.67 / 1.52, q_a 1.54 / 1.52, engram_kv 1.08 / 1.09, engram_add 0.73 / 0.74, indexer_topk 0.63 / 0.63, attn_index 0.43 / 0.43, history_gather 0.38 / 0.63, kv 0.31 / 0.31, attn_hc 0.25 / 0.25, chunk 0.25 / 0.25, indexer_keys 0.12 / 0.12, engram_rows 0.08 / 0.07, attn_norm 0.02 / 0.02

| section | op | per-chip shape | calls | ms | us a call | cores | WD.1 ms | WD.1 us a call | WD.1 cores |
|---|---|---|---|---|---|---|---|---|---|
| indexer | bringup.ds41.ring_indexer_score | 32x256x128 bfp4 · 524288x128 bfp8 | 3 | 14.825 | 4942 | 110 | 15.420 | 5140 | 110 |
| attention | bringup.ds41.sparse_sdpa | 64x256x512 bf16 · 532480x320 u8 | 18 | 7.674 | 426 | 110 | 7.684 | 427 | 110 |
| attention | bringup.ds41.grouped_matmul | 256x1280 bfp8 · 163840x256 bfp8 | 20 | 4.134 | 207 | 88 | 4.506 | 225 | 88 |
| attn_residual | bringup.ds41.mhc_post | 256x5120 bf16 · 256x20480 bf16 | 20 | 3.921 | 196 | 120 | 3.826 | 191 | 120 |
| attention | bringup.ds41.unpack_fp8_rows_targets | Nx1x65536x192 u8 · Nx1x65536x192 u8 | 3 | 3.485 | 1162 | 110 | 3.491 | 1164 | 110 |
| attention | linear | 256x8192 bfp8 · 8192x5120 bfp8 | 20 | 3.149 | 157 | 88 | 3.147 | 157 | 88 |
| attention | bringup.ds41.grouped_matmul | 8x256x4096 bfp8 · 131072x256 bfp8 | 20 | 2.647 | 132 | 80 | 2.643 | 132 | 80 |
| ffn_residual | bringup.ds41.mhc_post | 256x5120 bf16 · 256x20480 bf16 | 20 | 2.522 | 126 | 120 | 2.512 | 126 | 120 |
| attention | bringup.ds41.rotary_embedding_indexed | 256x32768 bf16 · 256x64 bf16 | 20 | 1.863 | 93 | 110 | 2.094 | 105 | 110 |
| attention | bringup.ds41.rotary_embedding_indexed | 64x256x512 bf16 · 256x64 bf16 | 20 | 1.615 | 81 | 110 | 1.631 | 82 | 110 |
| attention | bringup.ds41.ckv_bfp4_rows_targets | Nx1x16384x512 bf16 · Nx1x16384x512 bf16 | 3 | 1.298 | 433 | 120 | 1.272 | 424 | 120 |
| attn_region | bringup.ds41.layer_send | 1408x512 bf16 · 256x512 bf16 | 20 | 1.245 | 62 | 1 | 1.096 | 55 | 1 |
| ffn_residual | bringup.ds41.layer_send | 192x512 bf16 · 192x512 bf16 | 20 | 0.894 | 45 | 9 | 0.775 | 39 | 9 |
| q_a | linear | 256x5120 bfp8 · 5120x1792 bfp8 | 17 | 0.851 | 50 | 80 | 0.852 | 50 | 80 |
| engram_kv | experimental.minimal_matmul | 1024x6144 bfp8 · 6144x6400 bfp8 | 2 | 0.787 | 393 | 110 | 0.787 | 393 | 110 |
| indexer_topk | bringup.ds41.topk_large_indices | 256x524288 bf16 · 256x16384 bf16 | 3 | 0.629 | 210 | 120 | 0.629 | 210 | 120 |
| attention | bringup.ds41.sparse_sdpa | 64x256x512 bf16 · 1408x512 bf16 | 2 | 0.466 | 233 | 110 | 0.449 | 225 | 110 |
| engram_add | bringup.ds41.mhc_pre_pack | 256x20480 bf16 · 256x25600 bf16 | 2 | 0.445 | 222 | 120 | 0.444 | 222 | 120 |
| q_a | bringup.ds41.rms_norm | 256x1792 bf16 · 256x1280 bfp8 | 17 | 0.384 | 23 | 110 | 0.383 | 23 | 110 |
| history_gather | bringup.ds41.gather_engine | 32x64 u32 | 43 | 0.383 | 9 | 9 | 0.628 | 15 | 9 |
| attn_region | untilize_with_unpadding | 256x512 bf16 | 20 | 0.334 | 17 | 8 | 0.335 | 17 | 8 |
| compressor | bringup.ds41.pair_pool | 1024x1024 fp32 · 512x512 fp32 | 3 | 0.327 | 109 | 120 | 0.327 | 109 | 120 |
| engram_kv | experimental.all_to_all_async_generic | 1024x6400 bf16 | 2 | 0.298 | 149 | 18 | 0.306 | 153 | 18 |
| q_a | typecast | 256x5120 bf16 · 256x5120 bfp8 | 17 | 0.285 | 17 | 80 | 0.286 | 17 | 80 |
| engram_add | bringup.ds41.mhc_post | 256x5120 bf16 · 256x20480 bf16 | 2 | 0.261 | 130 | 118 | 0.268 | 134 | 118 |
| compressor | bringup.ds41.high_bw_all_gather | 512x512 bf16 · 4096x512 bf16 | 3 | 0.180 | 60 | 8 | 0.182 | 61 | 8 |
| kv | bringup.ds41.rms_norm | 256x1792 bf16 · 256x512 bf16 | 17 | 0.179 | 11 | 110 | 0.179 | 11 | 110 |
| indexer | linear | 256x5120 bfp8 · 5120x1792 bfp8 | 3 | 0.157 | 52 | 80 | 0.158 | 53 | 80 |
| compressor | bringup.ds41.high_bw_all_gather | 256x1024 fp32 · 1024x1024 fp32 | 3 | 0.138 | 46 | 12 | 0.137 | 46 | 12 |
| compressor | linear | 256x5120 bf16 · 5120x1024 bf16 | 3 | 0.129 | 43 | 88 | 0.130 | 43 | 88 |
| kv | bringup.ds41.rotary_embedding_indexed | 256x512 bf16 · 256x64 bf16 | 17 | 0.125 | 7 | 110 | 0.125 | 7 | 110 |
| indexer_keys | bringup.ds41.chunk_program | 524288x128 bfp8 · 65536x128 bfp8 | 3 | 0.119 | 40 | 9 | 0.119 | 40 | 9 |
| indexer | bringup.ds41.rms_norm | 256x1792 bf16 · 256x1280 bf16 | 3 | 0.107 | 36 | 110 | 0.088 | 29 | 110 |
| indexer | linear | 256x1280 bfp8 · 1280x4096 bfp8 | 3 | 0.101 | 34 | 88 | 0.103 | 34 | 88 |
| compressor | bringup.ds41.high_bw_all_gather | 1024x512 bf16 · 8192x512 bf16 | 1 | 0.100 | 100 | 8 | 0.099 | 99 | 8 |
| attn_hc | bringup.ds41.mhc_pre_pack | 256x32 fp32 · 256x20480 bf16 | 1 | 0.100 | 100 | 8 | 0.100 | 100 | 8 |
| compressor | untilize_with_unpadding | 4096x512 bf16 | 3 | 0.094 | 31 | 64 | 0.094 | 31 | 64 |
| attn_index | multiply | 256x512 fp32 | 18 | 0.093 | 5 | 120 | 0.094 | 5 | 120 |
| attention | bringup.ds41.high_bw_all_gather | 256x6144 bfp8 · 1024x6144 bfp8 | 1 | 0.093 | 93 | 12 | 0.089 | 89 | 12 |
| chunk | bringup.ds41.chunk_program | 1x1072 u32 · 256x1 bf16 | 1 | 0.089 | 89 | 5 | 0.089 | 89 | 5 |
| attention | copy_host_to_device_tensor | 128x6144 bfp8 · 128x6144 bfp8 | 1 | 0.085 | 85 | 110 | 0.089 | 89 | 110 |
| indexer | bringup.ds41.rotary_embedding_indexed | 256x4096 bf16 · 256x64 bf16 | 3 | 0.083 | 28 | 110 | 0.085 | 28 | 110 |
| attn_hc | matmul | 256x20480 bf16 · 20480x32 fp32 | 1 | 0.082 | 82 | 4 | 0.082 | 82 | 4 |
| compressor | bringup.ds41.high_bw_all_gather | 512x128 bf16 · 4096x128 bf16 | 3 | 0.079 | 26 | 8 | 0.076 | 25 | 8 |
| indexer | bringup.ds41.unpack_fp8_rows_targets | Nx1x65536x192 u8 · Nx1x65536x192 u8 | 3 | 0.077 | 26 | 120 | 0.077 | 26 | 120 |
| compressor | reshape | 4096x512 bf16 | 3 | 0.076 | 25 | 120 | 0.076 | 25 | 120 |
| compressor | multiply | 4096x512 bf16 · 4096x1 bf16 | 3 | 0.072 | 24 | 120 | 0.072 | 24 | 120 |
| attn_region | multiply | 256x512 bf16 · 256x1 bf16 | 20 | 0.071 | 4 | 120 | 0.071 | 4 | 120 |
| compressor | untilize_with_unpadding | 4096x128 bf16 | 3 | 0.069 | 23 | 64 | 0.068 | 23 | 64 |
| attn_hc | bringup.ds41.mhc_pre | 256x32 fp32 · 256x20480 bf16 | 1 | 0.067 | 67 | 120 | 0.066 | 66 | 120 |
| compressor | bringup.ds41.ckv_bfp4_rows_targets | Nx1x16384x512 bf16 · Nx1x16384x512 bf16 | 3 | 0.066 | 22 | 120 | 0.066 | 22 | 120 |
| chunk | concat | 256x5120 bf16 · 256x5120 bf16 | 1 | 0.063 | 63 | 80 | 0.066 | 66 | 80 |
| engram_rows | bringup.ds41.high_bw_all_gather | 256x6144 bfp8 · 1024x6144 bfp8 | 1 | 0.062 | 62 | 12 | 0.061 | 61 | 12 |
| compressor | bringup.ds41.embedding | 1x4096 u32 · 8192x256 bf16 | 3 | 0.060 | 20 | 120 | 0.058 | 19 | 120 |
| attn_index | untilize_with_unpadding | 256x512 u32 | 3 | 0.055 | 18 | 8 | 0.055 | 18 | 8 |
| indexer | typecast | 256x5120 bf16 · 256x5120 bfp8 | 3 | 0.055 | 18 | 80 | 0.055 | 18 | 80 |
| compressor | bringup.ds41.embedding | 1x4096 u32 · 8192x64 bf16 | 3 | 0.053 | 18 | 120 | 0.053 | 18 | 120 |
| compressor | untilize_with_unpadding | 8192x512 bf16 | 1 | 0.050 | 50 | 86 | 0.051 | 51 | 86 |
| compressor | multiply | 8192x512 bf16 · 8192x1 bf16 | 1 | 0.049 | 49 | 120 | 0.049 | 49 | 120 |
| compressor | bringup.ds41.pack_fp8_rows | 2048x128 fp8_e4m3 · 2048x1 fp32 | 3 | 0.047 | 16 | 120 | 0.044 | 15 | 120 |
| indexer | linear | 256x5120 bf16 · 5120x32 bf16 | 3 | 0.047 | 16 | 8 | 0.047 | 16 | 8 |
| attn_index | add | 256x512 fp32 | 9 | 0.047 | 5 | 120 | 0.047 | 5 | 120 |
| compressor | bringup.ds41.chunk_program | 1048576x64 bf16 · 1024x64 bf16 | 1 | 0.041 | 41 | 4 | 0.041 | 41 | 4 |
| attn_residual | copy_host_to_device_tensor | 128x6144 bfp8 · 128x6144 bfp8 | 0 | 0.000 | - | 0 | 0.092 | 92 | 120 |
