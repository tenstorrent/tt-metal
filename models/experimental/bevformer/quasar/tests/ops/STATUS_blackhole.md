# BEVFormer Quasar per-op tests on blackhole

All 483 cases: 449 passed, 25 xfail, 0 failed, 9 skipped, 0 not run.
Last run: 2026-12-11, commit 17ebcba4917, grid end 1,0, 483 cases; the others keep their result from an earlier run.

- passed: the device output matches the host output.
- xfail: the device op raised the error it raised in the recorded run, a known Quasar gap.
- failed: the device op raised another error, or its output differs from the host's.
- skipped: not run on the device; the generated tests skip an op in `BEVFORMER_HOST_OPS`.
- not run: no result, the run was killed or crashed before the case (ttsim aborts the process on
  an unsupported feature).

Cases per op:

| op | passed | xfail | failed | skipped | not run |
|---|---|---|---|---|---|
| abs | 1 |  |  |  |  |
| add | 22 | 8 |  |  |  |
| atan2 | 1 |  |  |  |  |
| clamp | 2 |  |  |  |  |
| concat | 14 |  |  |  |  |
| concatenate_heads | 1 |  |  |  |  |
| conv2d |  |  |  | 9 |  |
| cumsum | 2 |  |  |  |  |
| div | 1 | 2 |  |  |  |
| divide | 1 |  |  |  |  |
| embedding | 6 |  |  |  |  |
| eq | 2 | 1 |  |  |  |
| exp | 1 |  |  |  |  |
| fill | 2 |  |  |  |  |
| fill_implicit_tile_padding | 2 |  |  |  |  |
| fused_msda_from_offsets | 4 |  |  |  |  |
| ge | 3 | 1 |  |  |  |
| gt | 4 | 1 |  |  |  |
| layer_norm | 4 |  |  |  |  |
| le | 2 |  |  |  |  |
| linear | 39 |  |  |  |  |
| logical_and | 3 |  |  |  |  |
| logit | 1 |  |  |  |  |
| lt | 1 |  |  |  |  |
| matmul | 2 |  |  |  |  |
| max | 1 |  |  |  |  |
| max_pool2d | 1 |  |  |  |  |
| maximum | 1 |  |  |  |  |
| modulated_deform_conv2d | 2 |  |  |  |  |
| multiply | 11 | 2 |  |  |  |
| pad | 6 |  |  |  |  |
| relu | 1 |  |  |  |  |
| remainder |  | 1 |  |  |  |
| reshape | 79 |  |  |  |  |
| scaled_dot_product_attention | 1 |  |  |  |  |
| scatter | 3 |  |  |  |  |
| sigmoid | 2 |  |  |  |  |
| slice | 21 |  |  |  |  |
| slice_write | 1 |  |  |  |  |
| softmax |  | 3 |  |  |  |
| split_query_key_value_and_split_heads | 1 |  |  |  |  |
| subtract | 6 | 2 |  |  |  |
| sum | 7 |  |  |  |  |
| to_device | 35 |  |  |  |  |
| to_layout | 73 | 2 |  |  |  |
| to_memory_config | 34 |  |  |  |  |
| topk | 1 |  |  |  |  |
| transpose | 4 |  |  |  |  |
| typecast | 18 |  |  |  |  |
| unsqueeze | 5 |  |  |  |  |
| untilize_and_split_heads | 3 |  |  |  |  |
| upsample | 2 |  |  |  |  |
| where | 2 | 2 |  |  |  |
| zeros | 7 |  |  |  |  |

Failed, xfail and not run cases; case is the call site in the model (`tt_head_104` = `tt_head.py:104`), why is the device error or the mismatch:

| op | case | result | why |
|---|---|---|---|
| add | tt_fpn_207 | xfail | ttnn.experimental.quasar binary op ADD is not supported for a DataType::BFLOAT16 Layout::ROW_MAJOR, b DataType::BFLOAT16 Layout::ROW_MAJOR, broadcast NONE |
| add | tt_fpn_207_2 | xfail | ttnn.experimental.quasar binary op ADD is not supported for a DataType::BFLOAT16 Layout::ROW_MAJOR, b DataType::BFLOAT16 Layout::ROW_MAJOR, broadcast NONE |
| add | tt_head_104 | xfail | ttnn.experimental.quasar binary op ADD is not supported for a DataType::FLOAT32 Layout::TILE, b DataType::FLOAT32 Layout::TILE, broadcast ROW_B |
| add | tt_point_sampling_3d_2d_226 | xfail | ttnn.experimental.quasar binary op ADD is not supported for a DataType::FLOAT32 Layout::TILE, b DataType::FLOAT32 Layout::TILE, broadcast ROW_B |
| add | tt_spatial_cross_attention_327 | xfail | ttnn.experimental.quasar binary op ADD is not supported for a DataType::FLOAT32 Layout::TILE, b DataType::FLOAT32 Layout::TILE, broadcast SCALAR_B |
| add | tt_spatial_cross_attention_338 | xfail | ttnn.experimental.quasar binary op ADD is not supported for a DataType::FLOAT32 Layout::TILE, b DataType::FLOAT32 Layout::TILE, broadcast COL_B |
| add | tt_spatial_cross_attention_356 | xfail | ttnn.experimental.quasar binary op ADD is not supported for a DataType::FLOAT32 Layout::TILE, b DataType::FLOAT32 Layout::TILE, broadcast COL_B |
| add | tt_temporal_self_attention_44 | xfail | ttnn.experimental.quasar binary op ADD is not supported for a DataType::FLOAT32 Layout::ROW_MAJOR, b DataType::FLOAT32 Layout::ROW_MAJOR, broadcast NONE |
| div | tt_nms_free_coder_292 | xfail | ttnn.experimental.quasar binary op DIV_FLOOR is not supported for a DataType::INT32 Layout::ROW_MAJOR, b a scalar, broadcast NONE |
| div | tt_point_sampling_3d_2d_233_2 | xfail | ttnn.experimental.quasar binary op DIV is not supported for a DataType::FLOAT32 Layout::TILE, b DataType::FLOAT32 Layout::TILE, broadcast ROW_B |
| eq | tt_nms_free_coder_232 | xfail | ttnn.experimental.quasar binary op EQ is not supported for a DataType::FLOAT32 Layout::TILE, b DataType::FLOAT32 Layout::TILE, broadcast ROW_A_COL_B |
| ge | tt_nms_free_coder_209 | xfail | ttnn.experimental.quasar binary op GE is not supported for a DataType::FLOAT32 Layout::TILE, b DataType::FLOAT32 Layout::TILE, broadcast SCALAR_B |
| gt | tt_nms_free_coder_232 | xfail | ttnn.experimental.quasar binary op GT is not supported for a DataType::FLOAT32 Layout::TILE, b DataType::FLOAT32 Layout::TILE, broadcast ROW_A_COL_B |
| multiply | tt_head_104 | xfail | ttnn.experimental.quasar binary op MUL is not supported for a DataType::FLOAT32 Layout::TILE, b DataType::FLOAT32 Layout::TILE, broadcast ROW_B |
| multiply | tt_point_sampling_3d_2d_223 | xfail | ttnn.experimental.quasar binary op MUL is not supported for a DataType::FLOAT32 Layout::TILE, b DataType::FLOAT32 Layout::TILE, broadcast ROW_B |
| remainder | tt_nms_free_coder_290 | xfail | Expected integer scalar divisor (uint32 or int32) |
| softmax | tt_ms_deformable_attention_531 | xfail | KernelSpec 'reader' specifies 4 DM threads, but the target architecture does not support multi-threaded kernels |
| softmax | tt_ms_deformable_attention_85 | xfail | Quasar softmax: the last dimension (4) must be a multiple of 32 with no padded columns (padded 32) |
| softmax | tt_ms_deformable_attention_85_2 | xfail | Quasar softmax: the last dimension (4) must be a multiple of 32 with no padded columns (padded 32) |
| subtract | tt_nms_free_coder_279 | xfail | ttnn.experimental.quasar binary op SUB is not supported for a DataType::FLOAT32 Layout::TILE, b DataType::FLOAT32 Layout::TILE, broadcast SCALAR_B |
| subtract | tt_spatial_cross_attention_356 | xfail | ttnn.experimental.quasar binary op SUB is not supported for a DataType::FLOAT32 Layout::TILE, b DataType::FLOAT32 Layout::TILE, broadcast ROW_B |
| to_layout | tt_resnet_1161 | xfail | Statically allocated dataflow buffers on core range [0-0 - 0-0] grow to 190166976 B which is beyond max L1 size of 1572864 B |
| to_layout | tt_spatial_cross_attention_323 | xfail | Statically allocated dataflow buffers on core range [0-0 - 0-0] grow to 2676672 B which is beyond max L1 size of 1572864 B |
| where | tt_spatial_cross_attention_320 | xfail | ttnn.experimental.quasar binary op WHERE_TTS is not supported for a DataType::FLOAT32 Layout::TILE, b DataType::FLOAT32 Layout::TILE, broadcast NONE |
| where | tt_spatial_cross_attention_360 | xfail | ttnn.experimental.quasar binary op WHERE_TTS is not supported for a DataType::FLOAT32 Layout::TILE, b DataType::FLOAT32 Layout::TILE, broadcast NONE |
