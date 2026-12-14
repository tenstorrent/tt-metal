# BEVFormer Quasar per-op tests on blackhole

All 483 cases: 449 passed, 25 xfail, 0 failed, 9 skipped, 0 not run.
Last run: 2026-12-14, commit cfabd162043 + uncommitted changes in quasar/, grid end 1,0, all 483 cases, in 2 `-k` parts.

- passed: the device output matches the host output.
- xfail: the device op raised the error it raised in the recorded run, a known Quasar gap.
- failed: the device op raised another error, or its output differs from the host's.
- skipped: not run on the device; the generated tests skip an op or call site in `BEVFORMER_HOST_OPS`.
- not run: no result, the run was killed or crashed before the case (ttsim aborts the process on
  an unsupported feature).

Cases per op. The op is the ttnn op the cases called: the Quasar fork (`ttnn.experimental.quasar.*`) where the build has one, else mainline ttnn; two of them: the cases ran on different builds.

| op | passed | xfail | failed | skipped | not run |
|---|---|---|---|---|---|
| [ttnn.abs](test_abs.py) | 1 |  |  |  |  |
| [ttnn.experimental.quasar.add](test_add.py) | 22 | 8 |  |  |  |
| [ttnn.experimental.quasar.atan2](test_atan2.py) | 1 |  |  |  |  |
| [ttnn.clamp](test_clamp.py) | 2 |  |  |  |  |
| [ttnn.concat](test_concat.py) | 14 |  |  |  |  |
| [ttnn.transformer.concatenate_heads](test_concatenate_heads.py) | 1 |  |  |  |  |
| [ttnn.experimental.quasar.conv2d](test_conv2d.py) |  |  |  | 9 |  |
| [ttnn.cumsum](test_cumsum.py) | 2 |  |  |  |  |
| [ttnn.experimental.quasar.div](test_div.py) | 1 | 2 |  |  |  |
| [ttnn.experimental.quasar.divide](test_divide.py) | 1 |  |  |  |  |
| [ttnn.embedding](test_embedding.py) | 6 |  |  |  |  |
| [ttnn.experimental.quasar.eq](test_eq.py) | 2 | 1 |  |  |  |
| [ttnn.exp](test_exp.py) | 1 |  |  |  |  |
| [ttnn.fill](test_fill.py) | 2 |  |  |  |  |
| [ttnn.fill_implicit_tile_padding](test_fill_implicit_tile_padding.py) | 2 |  |  |  |  |
| [ttnn.experimental.fused_msda_from_offsets](test_fused_msda_from_offsets.py) | 4 |  |  |  |  |
| [ttnn.experimental.quasar.ge](test_ge.py) | 3 | 1 |  |  |  |
| [ttnn.experimental.quasar.gt](test_gt.py) | 4 | 1 |  |  |  |
| [ttnn.layer_norm](test_layer_norm.py) | 4 |  |  |  |  |
| [ttnn.experimental.quasar.le](test_le.py) | 2 |  |  |  |  |
| [ttnn.experimental.quasar.linear](test_linear.py) | 39 |  |  |  |  |
| [ttnn.experimental.quasar.logical_and](test_logical_and.py) | 3 |  |  |  |  |
| [ttnn.logit](test_logit.py) | 1 |  |  |  |  |
| [ttnn.experimental.quasar.lt](test_lt.py) | 1 |  |  |  |  |
| [ttnn.experimental.quasar.matmul](test_matmul.py) | 2 |  |  |  |  |
| [ttnn.max](test_max.py) | 1 |  |  |  |  |
| [ttnn.experimental.quasar.max_pool2d](test_max_pool2d.py) | 1 |  |  |  |  |
| [ttnn.experimental.quasar.maximum](test_maximum.py) | 1 |  |  |  |  |
| [ttnn.experimental.modulated_deform_conv2d](test_modulated_deform_conv2d.py) | 2 |  |  |  |  |
| [ttnn.experimental.quasar.multiply](test_multiply.py) | 11 | 2 |  |  |  |
| [ttnn.experimental.quasar.pad](test_pad.py) | 6 |  |  |  |  |
| [ttnn.relu](test_relu.py) | 1 |  |  |  |  |
| [ttnn.experimental.quasar.remainder](test_remainder.py) |  | 1 |  |  |  |
| [ttnn.experimental.quasar.reshape](test_reshape.py) | 79 |  |  |  |  |
| [ttnn.experimental.quasar.transformer.scaled_dot_product_attention](test_scaled_dot_product_attention.py) | 1 |  |  |  |  |
| [ttnn.scatter](test_scatter.py) | 3 |  |  |  |  |
| [ttnn.sigmoid](test_sigmoid.py) | 2 |  |  |  |  |
| [ttnn.experimental.quasar.slice](test_slice.py) | 21 |  |  |  |  |
| [ttnn.experimental.quasar.slice_write](test_slice_write.py) | 1 |  |  |  |  |
| [ttnn.experimental.quasar.softmax](test_softmax.py) |  | 3 |  |  |  |
| [ttnn.transformer.split_query_key_value_and_split_heads](test_split_query_key_value_and_split_heads.py) | 1 |  |  |  |  |
| [ttnn.experimental.quasar.subtract](test_subtract.py) | 6 | 2 |  |  |  |
| [ttnn.sum](test_sum.py) | 7 |  |  |  |  |
| [ttnn.experimental.quasar.to_device](test_to_device.py) | 35 |  |  |  |  |
| [ttnn.experimental.quasar.to_layout](test_to_layout.py) | 73 | 2 |  |  |  |
| [ttnn.experimental.quasar.to_memory_config](test_to_memory_config.py) | 34 |  |  |  |  |
| [ttnn.topk](test_topk.py) | 1 |  |  |  |  |
| [ttnn.experimental.quasar.transpose](test_transpose.py) | 4 |  |  |  |  |
| [ttnn.typecast](test_typecast.py) | 18 |  |  |  |  |
| [ttnn.unsqueeze](test_unsqueeze.py) | 5 |  |  |  |  |
| [ttnn.experimental.untilize_and_split_heads](test_untilize_and_split_heads.py) | 3 |  |  |  |  |
| [ttnn.experimental.quasar.upsample](test_upsample.py) | 2 |  |  |  |  |
| [ttnn.experimental.quasar.where](test_where.py) | 2 | 2 |  |  |  |
| [ttnn.zeros](test_zeros.py) | 7 |  |  |  |  |

## Triage

The causes of the failed, xfail and not run cases, one row each, with the cases it covers. Area is where the cause lies, and so who fixes it: ttsim, ttnn op, LLK, tt-metal runtime, port; from [triage.json](triage.json), untriaged where no entry matches, suspected where an entry is not verified ([README, Triage](README.md#triage)).

| # | area | cases | ops | cause and fix |
|---|---|---|---|---|
| 1 | ttnn op | 19 | add, div, eq, ge, gt, multiply, subtract, where | On Wormhole and Blackhole the binary fork has only its Metal 2.0 factory, which refuses a float32 subtile broadcast, row-major and int32 (binary_ng_device_operation.cpp select_program_factory). Not a Quasar gap: on ttsim the native factory runs the float32 broadcasts. Fix: None needed for Quasar. On Blackhole the model runs these calls on the host (BEVFORMER_HOST_FALLBACK=1). |
| 2 | ttnn op | 3 | softmax | The Quasar softmax runs its reader and writer on several DM threads, which only Quasar has; Blackhole rejects the kernels (tt_metal/impl/metal2_host_api/program_spec/validation/kernel_spec.cpp). Not a Quasar gap. Fix: None needed for Quasar. On Blackhole the model runs softmax on the host (BEVFORMER_HOST_FALLBACK=1). |
| 3 | ttnn op | 2 | to_layout | to_layout to TILE of these row-major inputs on one core sizes its dataflow buffers for the whole input: 2.6 MB and 190 MB against 1.5 MB of L1 (validation of statically allocated dataflow buffers). Fix: Tilize in blocks that fit L1 in the tilize program factory. |
| 4 | ttnn op | 1 | remainder | The fork binds remainder's scalar as a float (binary/binary_nanobind.cpp:1774, BinaryOpTensorScalarFn), and the unary path refuses a float divisor for a uint32 input (unary_op_utils.cpp:438). Fix: Bind an integer scalar overload for remainder in the fork. |

## Cases

Failed, xfail and not run cases. The case links to its pytest.param, the call site to the model line it records; why is the device error or the mismatch; # is the cause's row in Triage.

| op | case | call site | result | why | area | # |
|---|---|---|---|---|---|---|
| ttnn.experimental.quasar.add | [tt_fpn_207](test_add.py#L202) | [tt_fpn.py:207](../../tt/tt_fpn.py#L207) | xfail | ttnn.experimental.quasar binary op ADD is not supported for a DataType::BFLOAT16 Layout::ROW_MAJOR, b DataType::BFLOAT16 Layout::ROW_MAJOR, broadcast NONE | ttnn op | 1 |
| ttnn.experimental.quasar.add | [tt_fpn_207_2](test_add.py#L231) | [tt_fpn.py:207](../../tt/tt_fpn.py#L207) | xfail | ttnn.experimental.quasar binary op ADD is not supported for a DataType::BFLOAT16 Layout::ROW_MAJOR, b DataType::BFLOAT16 Layout::ROW_MAJOR, broadcast NONE | ttnn op | 1 |
| ttnn.experimental.quasar.add | [tt_head_104](test_add.py#L656) | [tt_head.py:104](../../tt/tt_head.py#L104) | xfail | ttnn.experimental.quasar binary op ADD is not supported for a DataType::FLOAT32 Layout::TILE, b DataType::FLOAT32 Layout::TILE, broadcast ROW_B | ttnn op | 1 |
| ttnn.experimental.quasar.add | [tt_point_sampling_3d_2d_226](test_add.py#L50) | [tt_point_sampling_3d_2d.py:226](../../tt/tt_point_sampling_3d_2d.py#L226) | xfail | ttnn.experimental.quasar binary op ADD is not supported for a DataType::FLOAT32 Layout::TILE, b DataType::FLOAT32 Layout::TILE, broadcast ROW_B | ttnn op | 1 |
| ttnn.experimental.quasar.add | [tt_spatial_cross_attention_327](test_add.py#L405) | [tt_spatial_cross_attention.py:327](../../tt/tt_spatial_cross_attention.py#L327) | xfail | ttnn.experimental.quasar binary op ADD is not supported for a DataType::FLOAT32 Layout::TILE, b DataType::FLOAT32 Layout::TILE, broadcast SCALAR_B | ttnn op | 1 |
| ttnn.experimental.quasar.add | [tt_spatial_cross_attention_338](test_add.py#L426) | [tt_spatial_cross_attention.py:338](../../tt/tt_spatial_cross_attention.py#L338) | xfail | ttnn.experimental.quasar binary op ADD is not supported for a DataType::FLOAT32 Layout::TILE, b DataType::FLOAT32 Layout::TILE, broadcast COL_B | ttnn op | 1 |
| ttnn.experimental.quasar.add | [tt_spatial_cross_attention_356](test_add.py#L453) | [tt_spatial_cross_attention.py:356](../../tt/tt_spatial_cross_attention.py#L356) | xfail | ttnn.experimental.quasar binary op ADD is not supported for a DataType::FLOAT32 Layout::TILE, b DataType::FLOAT32 Layout::TILE, broadcast COL_B | ttnn op | 1 |
| ttnn.experimental.quasar.add | [tt_temporal_self_attention_44](test_add.py#L817) | [tt_temporal_self_attention.py:44](../../tt/tt_temporal_self_attention.py#L44) | xfail | ttnn.experimental.quasar binary op ADD is not supported for a DataType::FLOAT32 Layout::ROW_MAJOR, b DataType::FLOAT32 Layout::ROW_MAJOR, broadcast NONE | ttnn op | 1 |
| ttnn.experimental.quasar.div | [tt_nms_free_coder_292](test_div.py#L76) | [tt_nms_free_coder.py:292](../../tt/tt_nms_free_coder.py#L292) | xfail | ttnn.experimental.quasar binary op DIV_FLOOR is not supported for a DataType::INT32 Layout::ROW_MAJOR, b a scalar, broadcast NONE | ttnn op | 1 |
| ttnn.experimental.quasar.div | [tt_point_sampling_3d_2d_233_2](test_div.py#L50) | [tt_point_sampling_3d_2d.py:233](../../tt/tt_point_sampling_3d_2d.py#L233) | xfail | ttnn.experimental.quasar binary op DIV is not supported for a DataType::FLOAT32 Layout::TILE, b DataType::FLOAT32 Layout::TILE, broadcast ROW_B | ttnn op | 1 |
| ttnn.experimental.quasar.eq | [tt_nms_free_coder_232](test_eq.py#L55) | [tt_nms_free_coder.py:232](../../tt/tt_nms_free_coder.py#L232) | xfail | ttnn.experimental.quasar binary op EQ is not supported for a DataType::FLOAT32 Layout::TILE, b DataType::FLOAT32 Layout::TILE, broadcast ROW_A_COL_B | ttnn op | 1 |
| ttnn.experimental.quasar.ge | [tt_nms_free_coder_209](test_ge.py#L21) | [tt_nms_free_coder.py:209](../../tt/tt_nms_free_coder.py#L209) | xfail | ttnn.experimental.quasar binary op GE is not supported for a DataType::FLOAT32 Layout::TILE, b DataType::FLOAT32 Layout::TILE, broadcast SCALAR_B | ttnn op | 1 |
| ttnn.experimental.quasar.gt | [tt_nms_free_coder_232](test_gt.py#L95) | [tt_nms_free_coder.py:232](../../tt/tt_nms_free_coder.py#L232) | xfail | ttnn.experimental.quasar binary op GT is not supported for a DataType::FLOAT32 Layout::TILE, b DataType::FLOAT32 Layout::TILE, broadcast ROW_A_COL_B | ttnn op | 1 |
| ttnn.experimental.quasar.multiply | [tt_head_104](test_multiply.py#L50) | [tt_head.py:104](../../tt/tt_head.py#L104) | xfail | ttnn.experimental.quasar binary op MUL is not supported for a DataType::FLOAT32 Layout::TILE, b DataType::FLOAT32 Layout::TILE, broadcast ROW_B | ttnn op | 1 |
| ttnn.experimental.quasar.multiply | [tt_point_sampling_3d_2d_223](test_multiply.py#L21) | [tt_point_sampling_3d_2d.py:223](../../tt/tt_point_sampling_3d_2d.py#L223), [tt_point_sampling_3d_2d.py:224](../../tt/tt_point_sampling_3d_2d.py#L224), [tt_point_sampling_3d_2d.py:226](../../tt/tt_point_sampling_3d_2d.py#L226) | xfail | ttnn.experimental.quasar binary op MUL is not supported for a DataType::FLOAT32 Layout::TILE, b DataType::FLOAT32 Layout::TILE, broadcast ROW_B | ttnn op | 1 |
| ttnn.experimental.quasar.remainder | [tt_nms_free_coder_290](test_remainder.py#L21) | [tt_nms_free_coder.py:290](../../tt/tt_nms_free_coder.py#L290) | xfail | Expected integer scalar divisor (uint32 or int32) | ttnn op | 4 |
| ttnn.experimental.quasar.softmax | [tt_ms_deformable_attention_532](test_softmax.py#L40) | [tt_ms_deformable_attention.py:532](../../tt/tt_ms_deformable_attention.py#L532) | xfail | KernelSpec 'reader' specifies 4 DM threads, but the target architecture does not support multi-threaded kernels | ttnn op | 2 |
| ttnn.experimental.quasar.softmax | [tt_ms_deformable_attention_85](test_softmax.py#L21) | [tt_ms_deformable_attention.py:85](../../tt/tt_ms_deformable_attention.py#L85) | xfail | KernelSpec 'reader' specifies 4 DM threads, but the target architecture does not support multi-threaded kernels | ttnn op | 2 |
| ttnn.experimental.quasar.softmax | [tt_ms_deformable_attention_85_2](test_softmax.py#L59) | [tt_ms_deformable_attention.py:85](../../tt/tt_ms_deformable_attention.py#L85) | xfail | KernelSpec 'reader' specifies 4 DM threads, but the target architecture does not support multi-threaded kernels | ttnn op | 2 |
| ttnn.experimental.quasar.subtract | [tt_nms_free_coder_279](test_subtract.py#L103) | [tt_nms_free_coder.py:279](../../tt/tt_nms_free_coder.py#L279) | xfail | ttnn.experimental.quasar binary op SUB is not supported for a DataType::FLOAT32 Layout::TILE, b DataType::FLOAT32 Layout::TILE, broadcast SCALAR_B | ttnn op | 1 |
| ttnn.experimental.quasar.subtract | [tt_spatial_cross_attention_356](test_subtract.py#L59) | [tt_spatial_cross_attention.py:356](../../tt/tt_spatial_cross_attention.py#L356) | xfail | ttnn.experimental.quasar binary op SUB is not supported for a DataType::FLOAT32 Layout::TILE, b DataType::FLOAT32 Layout::TILE, broadcast ROW_B | ttnn op | 1 |
| ttnn.experimental.quasar.to_layout | [tt_resnet_1161](test_to_layout.py#L69) | [tt_resnet.py:1161](../../tt/tt_resnet.py#L1161) | xfail | Statically allocated dataflow buffers on core range [0-0 - 0-0] grow to 190167040 B which is beyond max L1 size of 1572864 B | ttnn op | 3 |
| ttnn.experimental.quasar.to_layout | [tt_spatial_cross_attention_323](test_to_layout.py#L848) | [tt_spatial_cross_attention.py:323](../../tt/tt_spatial_cross_attention.py#L323) | xfail | Statically allocated dataflow buffers on core range [0-0 - 0-0] grow to 2676736 B which is beyond max L1 size of 1572864 B | ttnn op | 3 |
| ttnn.experimental.quasar.where | [tt_spatial_cross_attention_320](test_where.py#L21) | [tt_spatial_cross_attention.py:320](../../tt/tt_spatial_cross_attention.py#L320) | xfail | ttnn.experimental.quasar binary op WHERE_TTS is not supported for a DataType::FLOAT32 Layout::TILE, b DataType::FLOAT32 Layout::TILE, broadcast NONE | ttnn op | 1 |
| ttnn.experimental.quasar.where | [tt_spatial_cross_attention_360](test_where.py#L43) | [tt_spatial_cross_attention.py:360](../../tt/tt_spatial_cross_attention.py#L360) | xfail | ttnn.experimental.quasar binary op WHERE_TTS is not supported for a DataType::FLOAT32 Layout::TILE, b DataType::FLOAT32 Layout::TILE, broadcast NONE | ttnn op | 1 |
