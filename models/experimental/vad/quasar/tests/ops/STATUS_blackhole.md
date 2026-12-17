# VAD Quasar per-op tests on blackhole

All 931 cases: 863 passed, 32 xfail, 0 failed, 36 skipped, 0 not run.
Last run: 2026-12-16, commit e443980929b + uncommitted changes in quasar/, grid end 1,0, all 931 cases.

- passed: the device output matches the host output.
- xfail: the device op raised the error it raised in the recorded run, a known Quasar gap.
- failed: the device op raised another error, or its output differs from the host's.
- skipped: not run on the device; the generated tests skip an op, or a call whose sites are all, in `VAD_HOST_OPS`.
- not run: no result, the run was killed or crashed before the case (ttsim aborts the process on
  an unsupported feature).

Cases per op. The op is the ttnn op the cases called: the Quasar fork (`ttnn.experimental.quasar.*`) where the build has one, else mainline ttnn; two of them: the cases ran on different builds.

| op | passed | xfail | failed | skipped | not run |
|---|---|---|---|---|---|
| [ttnn.experimental.quasar.add](test_add.py) | 41 | 7 |  |  |  |
| [ttnn.argmax](test_argmax.py) | 1 |  |  |  |  |
| [ttnn.experimental.quasar.atan2](test_atan2.py) | 1 |  |  |  |  |
| [ttnn.clamp](test_clamp.py) | 10 |  |  |  |  |
| [ttnn.clone](test_clone.py) | 8 |  |  |  |  |
| [ttnn.concat](test_concat.py) | 40 |  |  |  |  |
| [ttnn.experimental.quasar.conv2d](test_conv2d.py) |  |  |  | 36 |  |
| [ttnn.cumsum](test_cumsum.py) | 2 |  |  |  |  |
| [ttnn.experimental.quasar.div](test_div.py) | 6 | 3 |  |  |  |
| [ttnn.experimental.quasar.divide](test_divide.py) |  | 1 |  |  |  |
| [ttnn.embedding](test_embedding.py) | 6 |  |  |  |  |
| [ttnn.experimental.quasar.eq](test_eq.py) | 3 |  |  |  |  |
| [ttnn.exp](test_exp.py) | 1 |  |  |  |  |
| [ttnn.expand](test_expand.py) | 2 |  |  |  |  |
| [ttnn.fill_implicit_tile_padding](test_fill_implicit_tile_padding.py) | 4 |  |  |  |  |
| [ttnn.full](test_full.py) | 3 |  |  |  |  |
| [ttnn.experimental.fused_msda_from_offsets](test_fused_msda_from_offsets.py) | 4 |  |  |  |  |
| [ttnn.gather](test_gather.py) | 4 |  |  |  |  |
| [ttnn.experimental.quasar.ge](test_ge.py) | 5 |  |  |  |  |
| [ttnn.experimental.quasar.gt](test_gt.py) | 7 |  |  |  |  |
| [ttnn.layer_norm](test_layer_norm.py) | 11 |  |  |  |  |
| [ttnn.experimental.quasar.le](test_le.py) | 9 |  |  |  |  |
| [ttnn.experimental.quasar.linear](test_linear.py) | 64 |  |  |  |  |
| [ttnn.log](test_log.py) | 4 |  |  |  |  |
| [ttnn.experimental.quasar.logical_and](test_logical_and.py) | 4 |  |  |  |  |
| [ttnn.experimental.quasar.lt](test_lt.py) | 1 |  |  |  |  |
| [ttnn.experimental.quasar.matmul](test_matmul.py) | 13 |  |  |  |  |
| [ttnn.max](test_max.py) | 7 |  |  |  |  |
| [ttnn.experimental.quasar.max_pool2d](test_max_pool2d.py) | 1 |  |  |  |  |
| [ttnn.experimental.quasar.maximum](test_maximum.py) | 1 |  |  |  |  |
| [ttnn.mean](test_mean.py) | 1 |  |  |  |  |
| [ttnn.min](test_min.py) | 1 |  |  |  |  |
| [ttnn.experimental.quasar.multiply](test_multiply.py) | 21 | 2 |  |  |  |
| [ttnn.ones](test_ones.py) | 1 |  |  |  |  |
| [ttnn.permute](test_permute.py) | 44 |  |  |  |  |
| [ttnn.experimental.quasar.pow](test_pow.py) | 2 |  |  |  |  |
| [ttnn.relu](test_relu.py) | 19 |  |  |  |  |
| [ttnn.experimental.quasar.remainder](test_remainder.py) |  | 2 |  |  |  |
| [ttnn.repeat](test_repeat.py) | 20 |  |  |  |  |
| [ttnn.experimental.quasar.reshape](test_reshape.py) | 153 |  |  |  |  |
| [ttnn.experimental.quasar.rsub](test_rsub.py) | 4 |  |  |  |  |
| [ttnn.scatter](test_scatter.py) | 1 |  |  |  |  |
| [ttnn.experimental.quasar.sharded_to_interleaved](test_sharded_to_interleaved.py) | 2 |  |  |  |  |
| [ttnn.sigmoid](test_sigmoid.py) | 11 |  |  |  |  |
| [ttnn.experimental.quasar.slice](test_slice.py) | 105 | 3 |  |  |  |
| [ttnn.experimental.quasar.slice_write](test_slice_write.py) | 1 |  |  |  |  |
| [ttnn.experimental.quasar.softmax](test_softmax.py) |  | 10 |  |  |  |
| [ttnn.split](test_split.py) | 3 |  |  |  |  |
| [ttnn.sqrt](test_sqrt.py) | 2 |  |  |  |  |
| [ttnn.squeeze](test_squeeze.py) | 16 |  |  |  |  |
| [ttnn.stack](test_stack.py) | 12 |  |  |  |  |
| [ttnn.experimental.quasar.subtract](test_subtract.py) | 6 | 1 |  |  |  |
| [ttnn.sum](test_sum.py) | 4 |  |  |  |  |
| [ttnn.experimental.quasar.to_layout](test_to_layout.py) | 79 | 1 |  |  |  |
| [ttnn.experimental.quasar.to_memory_config](test_to_memory_config.py) | 35 |  |  |  |  |
| [ttnn.topk](test_topk.py) | 2 |  |  |  |  |
| [ttnn.experimental.quasar.transpose](test_transpose.py) | 1 |  |  |  |  |
| [ttnn.typecast](test_typecast.py) | 22 |  |  |  |  |
| [ttnn.unsqueeze](test_unsqueeze.py) | 26 |  |  |  |  |
| [ttnn.experimental.quasar.where](test_where.py) |  | 2 |  |  |  |
| [ttnn.zeros](test_zeros.py) | 6 |  |  |  |  |

## Triage

The causes of the failed, xfail and not run cases, one row each, with the cases it covers. Area is where the cause lies, and so who fixes it: ttsim, ttnn op, LLK, tt-metal runtime, port; from [triage.json](triage.json), untriaged where no entry matches, suspected where an entry is not verified ([README, Triage](README.md#triage)).

| # | area | cases | ops | cause and fix |
|---|---|---|---|---|
| 1 | ttnn op | 10 | softmax | The Quasar softmax runs its reader and writer on several DM threads, which only Quasar has; Blackhole rejects the kernels (tt_metal/impl/metal2_host_api/program_spec/validation/kernel_spec.cpp). Not a Quasar gap. Fix: None needed for Quasar. On Blackhole the model runs softmax on the host (VAD_HOST_FALLBACK=1). |
| 2 | ttnn op | 9 | add, div, multiply, subtract | On Blackhole the Quasar binary op has only the Metal 2.0 factory, which refuses a float32 subtile broadcast and mixed dtypes; the native factory that runs them is Quasar-only. Not a Quasar gap: these cases pass on ttsim. Fix: None needed for Quasar. |
| 3 | ttnn op | 4 | add, slice | A 1D TILE tensor ([768], [99]) is stored padded to [32, N]; the Quasar slice / add passes a rank-1 end to untilize_with_unpadding, which compares it with the padded shape's dim 0 (32). Fix: Give untilize_with_unpadding an end of the padded rank for a 1D tensor, in the Quasar slice and the binary op's row-major path. |
| 4 | ttnn op | 2 | div | The Quasar binary op's native factory does not admit int32 (binary_ng_device_operation.cpp:991). Fix: Admit int32 DIV_FLOOR with a scalar in the native factory (SFPU int32 divide). |
| 5 | ttnn op | 2 | remainder | The Quasar remainder of a uint32 tensor by an integer scalar (10) reaches the unary REMAINDER with a floating-point parameter, which unary_op_utils.cpp:438 refuses for uint32 input. Fix: Pass the scalar as an integer for integer inputs in the Quasar remainder. |
| 6 | ttnn op | 2 | where | where with a scalar runs natively only when its condition and value are bfloat16 (binary_ng_device_operation.cpp:991); the model's are float32. Fix: Admit float32 where with a scalar in the native factory. |
| 7 | ttnn op | 1 | divide | float32 a with bfloat16 b: the native factory lets only the float32 operand take a subtile broadcast, and here the bfloat16 b takes COL_B (binary_ng_device_operation.cpp:991). Fix: Admit a bfloat16 broadcast operand beside a float32 one, or typecast b to float32 inside the op. |
| 8 | ttnn op | 1 | multiply | uint32 times a scalar: the Quasar binary op does not admit uint32 on Blackhole; on Quasar the uint32 dataflow buffer fails first (the UInt32 row). Fix: See the UInt32 row. |
| 9 | ttnn op | 1 | to_layout | Tilizing a (1, 181800) row-major tensor puts a whole row, 5682 tiles, in one dataflow buffer on one core: 11.6 MB on Quasar, 23 MB on Blackhole, against 3.9 MB / 1.5 MB of L1. Fix: Split a wide row into blocks of tiles in the tilize program factory. |

## Cases

Failed, xfail and not run cases. The case links to its pytest.param, the call site to the model line it records; why is the device error or the mismatch; # is the cause's row in Triage.

| op | case | call site | result | why | area | # |
|---|---|---|---|---|---|---|
| ttnn.experimental.quasar.add | [tt_head_763](test_add.py#L878) | [tt_head.py:763](../../tt/tt_head.py#L763), [tt_head.py:944](../../tt/tt_head.py#L944) | xfail | untilize_with_unpadding: output_tensor_end Shape([99]) is out of range for dimension 0 of input Shape([32, 128]) | ttnn op | 3 |
| ttnn.experimental.quasar.add | [tt_mha_165_2](test_add.py#L1059) | [tt_mha.py:165](../../tt/tt_mha.py#L165) | xfail | ttnn.experimental.quasar binary op ADD is not supported for a DataType::BFLOAT16 Layout::TILE, b DataType::FLOAT32 Layout::TILE, broadcast NONE | ttnn op | 2 |
| ttnn.experimental.quasar.add | [tt_mha_165_3](test_add.py#L1157) | [tt_mha.py:165](../../tt/tt_mha.py#L165) | xfail | ttnn.experimental.quasar binary op ADD is not supported for a DataType::BFLOAT16 Layout::TILE, b DataType::FLOAT32 Layout::TILE, broadcast NONE | ttnn op | 2 |
| ttnn.experimental.quasar.add | [tt_point_sampling_147](test_add.py#L166) | [tt_point_sampling.py:147](../../tt/tt_point_sampling.py#L147) | xfail | ttnn.experimental.quasar binary op ADD is not supported for a DataType::FLOAT32 Layout::TILE, b DataType::FLOAT32 Layout::TILE, broadcast ROW_B | ttnn op | 2 |
| ttnn.experimental.quasar.add | [tt_sca_rebatch_plan_312](test_add.py#L299) | [tt_sca_rebatch_plan.py:312](../../tt/tt_sca_rebatch_plan.py#L312) | xfail | ttnn.experimental.quasar binary op ADD is not supported for a DataType::FLOAT32 Layout::TILE, b DataType::FLOAT32 Layout::TILE, broadcast SCALAR_B | ttnn op | 2 |
| ttnn.experimental.quasar.add | [tt_sca_rebatch_plan_323](test_add.py#L320) | [tt_sca_rebatch_plan.py:323](../../tt/tt_sca_rebatch_plan.py#L323) | xfail | ttnn.experimental.quasar binary op ADD is not supported for a DataType::FLOAT32 Layout::TILE, b DataType::FLOAT32 Layout::TILE, broadcast COL_B | ttnn op | 2 |
| ttnn.experimental.quasar.add | [tt_sca_rebatch_plan_341](test_add.py#L347) | [tt_sca_rebatch_plan.py:341](../../tt/tt_sca_rebatch_plan.py#L341) | xfail | ttnn.experimental.quasar binary op ADD is not supported for a DataType::FLOAT32 Layout::TILE, b DataType::FLOAT32 Layout::TILE, broadcast COL_B | ttnn op | 2 |
| ttnn.experimental.quasar.div | [tt_nms_free_coder_30](test_div.py#L206) | [tt_nms_free_coder.py:30](../../tt/tt_nms_free_coder.py#L30) | xfail | ttnn.experimental.quasar binary op DIV_FLOOR is not supported for a DataType::INT32 Layout::TILE, b a scalar, broadcast NONE | ttnn op | 4 |
| ttnn.experimental.quasar.div | [tt_nms_free_coder_30_2](test_div.py#L225) | [tt_nms_free_coder.py:30](../../tt/tt_nms_free_coder.py#L30) | xfail | ttnn.experimental.quasar binary op DIV_FLOOR is not supported for a DataType::INT32 Layout::TILE, b a scalar, broadcast NONE | ttnn op | 4 |
| ttnn.experimental.quasar.div | [tt_point_sampling_154_2](test_div.py#L50) | [tt_point_sampling.py:154](../../tt/tt_point_sampling.py#L154) | xfail | ttnn.experimental.quasar binary op DIV is not supported for a DataType::FLOAT32 Layout::TILE, b DataType::FLOAT32 Layout::TILE, broadcast ROW_B | ttnn op | 2 |
| ttnn.experimental.quasar.divide | [tt_spatial_cross_attention_118](test_divide.py#L21) | [tt_spatial_cross_attention.py:118](../../tt/tt_spatial_cross_attention.py#L118) | xfail | ttnn.experimental.quasar binary op DIV is not supported for a DataType::FLOAT32 Layout::TILE, b DataType::BFLOAT16 Layout::TILE, broadcast COL_B | ttnn op | 7 |
| ttnn.experimental.quasar.multiply | [tt_head_290](test_multiply.py#L41) | [tt_head.py:290](../../tt/tt_head.py#L290) | xfail | ttnn.experimental.quasar binary op MUL is not supported for a DataType::UINT32 Layout::TILE, b a scalar, broadcast NONE | ttnn op | 8 |
| ttnn.experimental.quasar.multiply | [tt_point_sampling_146](test_multiply.py#L60) | [tt_point_sampling.py:146](../../tt/tt_point_sampling.py#L146), [tt_point_sampling.py:147](../../tt/tt_point_sampling.py#L147) | xfail | ttnn.experimental.quasar binary op MUL is not supported for a DataType::FLOAT32 Layout::TILE, b DataType::FLOAT32 Layout::TILE, broadcast ROW_B | ttnn op | 2 |
| ttnn.experimental.quasar.remainder | [tt_nms_free_coder_28](test_remainder.py#L21) | [tt_nms_free_coder.py:28](../../tt/tt_nms_free_coder.py#L28) | xfail | Expected integer scalar divisor (uint32 or int32) | ttnn op | 5 |
| ttnn.experimental.quasar.remainder | [tt_nms_free_coder_28_2](test_remainder.py#L40) | [tt_nms_free_coder.py:28](../../tt/tt_nms_free_coder.py#L28) | xfail | Expected integer scalar divisor (uint32 or int32) | ttnn op | 5 |
| ttnn.experimental.quasar.slice | [tt_mha_108](test_slice.py#L1326) | [tt_mha.py:108](../../tt/tt_mha.py#L108) | xfail | untilize_with_unpadding: output_tensor_end Shape([767]) is out of range for dimension 0 of input Shape([32, 768]) | ttnn op | 3 |
| ttnn.experimental.quasar.slice | [tt_mha_109](test_slice.py#L1339) | [tt_mha.py:109](../../tt/tt_mha.py#L109) | xfail | untilize_with_unpadding: output_tensor_end Shape([767]) is out of range for dimension 0 of input Shape([32, 768]) | ttnn op | 3 |
| ttnn.experimental.quasar.slice | [tt_mha_110](test_slice.py#L1352) | [tt_mha.py:110](../../tt/tt_mha.py#L110) | xfail | untilize_with_unpadding: output_tensor_end Shape([767]) is out of range for dimension 0 of input Shape([32, 768]) | ttnn op | 3 |
| ttnn.experimental.quasar.softmax | [tt_mha_167](test_softmax.py#L59) | [tt_mha.py:167](../../tt/tt_mha.py#L167) | xfail | KernelSpec 'reader' specifies 4 DM threads, but the target architecture does not support multi-threaded kernels | ttnn op | 1 |
| ttnn.experimental.quasar.softmax | [tt_mha_167_2](test_softmax.py#L97) | [tt_mha.py:167](../../tt/tt_mha.py#L167) | xfail | KernelSpec 'reader' specifies 4 DM threads, but the target architecture does not support multi-threaded kernels | ttnn op | 1 |
| ttnn.experimental.quasar.softmax | [tt_mha_167_3](test_softmax.py#L135) | [tt_mha.py:167](../../tt/tt_mha.py#L167) | xfail | KernelSpec 'reader' specifies 4 DM threads, but the target architecture does not support multi-threaded kernels | ttnn op | 1 |
| ttnn.experimental.quasar.softmax | [tt_mha_167_4](test_softmax.py#L154) | [tt_mha.py:167](../../tt/tt_mha.py#L167) | xfail | KernelSpec 'reader' specifies 4 DM threads, but the target architecture does not support multi-threaded kernels | ttnn op | 1 |
| ttnn.experimental.quasar.softmax | [tt_mha_167_5](test_softmax.py#L173) | [tt_mha.py:167](../../tt/tt_mha.py#L167) | xfail | KernelSpec 'reader' specifies 4 DM threads, but the target architecture does not support multi-threaded kernels | ttnn op | 1 |
| ttnn.experimental.quasar.softmax | [tt_mha_167_6](test_softmax.py#L192) | [tt_mha.py:167](../../tt/tt_mha.py#L167) | xfail | KernelSpec 'reader' specifies 4 DM threads, but the target architecture does not support multi-threaded kernels | ttnn op | 1 |
| ttnn.experimental.quasar.softmax | [tt_utils_18](test_softmax.py#L21) | [tt_utils.py:18](../../tt/tt_utils.py#L18) | xfail | KernelSpec 'reader' specifies 4 DM threads, but the target architecture does not support multi-threaded kernels | ttnn op | 1 |
| ttnn.experimental.quasar.softmax | [tt_utils_18_2](test_softmax.py#L40) | [tt_utils.py:18](../../tt/tt_utils.py#L18) | xfail | KernelSpec 'reader' specifies 4 DM threads, but the target architecture does not support multi-threaded kernels | ttnn op | 1 |
| ttnn.experimental.quasar.softmax | [tt_utils_18_3](test_softmax.py#L78) | [tt_utils.py:18](../../tt/tt_utils.py#L18) | xfail | KernelSpec 'reader' specifies 4 DM threads, but the target architecture does not support multi-threaded kernels | ttnn op | 1 |
| ttnn.experimental.quasar.softmax | [tt_utils_18_4](test_softmax.py#L116) | [tt_utils.py:18](../../tt/tt_utils.py#L18) | xfail | KernelSpec 'reader' specifies 4 DM threads, but the target architecture does not support multi-threaded kernels | ttnn op | 1 |
| ttnn.experimental.quasar.subtract | [tt_sca_rebatch_plan_341](test_subtract.py#L59) | [tt_sca_rebatch_plan.py:341](../../tt/tt_sca_rebatch_plan.py#L341) | xfail | ttnn.experimental.quasar binary op SUB is not supported for a DataType::FLOAT32 Layout::TILE, b DataType::FLOAT32 Layout::TILE, broadcast ROW_B | ttnn op | 2 |
| ttnn.experimental.quasar.to_layout | [tt_mha_162](test_to_layout.py#L1124) | [tt_mha.py:162](../../tt/tt_mha.py#L162) | xfail | Statically allocated dataflow buffers on core range [0-0 - 0-0] grow to 23386112 B which is beyond max L1 size of 1572864 B | ttnn op | 9 |
| ttnn.experimental.quasar.where | [tt_sca_rebatch_plan_305](test_where.py#L21) | [tt_sca_rebatch_plan.py:305](../../tt/tt_sca_rebatch_plan.py#L305) | xfail | ttnn.experimental.quasar binary op WHERE_TTS is not supported for a DataType::FLOAT32 Layout::TILE, b DataType::FLOAT32 Layout::TILE, broadcast NONE | ttnn op | 6 |
| ttnn.experimental.quasar.where | [tt_sca_rebatch_plan_345](test_where.py#L43) | [tt_sca_rebatch_plan.py:345](../../tt/tt_sca_rebatch_plan.py#L345) | xfail | ttnn.experimental.quasar binary op WHERE_TTS is not supported for a DataType::FLOAT32 Layout::TILE, b DataType::FLOAT32 Layout::TILE, broadcast NONE | ttnn op | 6 |
