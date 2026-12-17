# VAD Quasar per-op tests on ttsim

All 931 cases: 879 passed, 10 xfail, 42 failed, 0 skipped, 0 not run.
Last run: 2026-12-16, commit e443980929b + uncommitted changes in quasar/, ttsim 9b025a55 (libttsim.so built 2026-12-15 14:30 UTC), grid end 3,2, all 931 cases.

- passed: the device output matches the host output.
- xfail: the device op raised the error it raised in the recorded run, a known Quasar gap.
- failed: the device op raised another error, or its output differs from the host's.
- skipped: not run on the device; the generated tests skip an op, or a call whose sites are all, in `VAD_HOST_OPS`.
- not run: no result, the run was killed or crashed before the case (ttsim aborts the process on
  an unsupported feature).

Cases per op. The op is the ttnn op the cases called: the Quasar fork (`ttnn.experimental.quasar.*`) where the build has one, else mainline ttnn; two of them: the cases ran on different builds.

| op | passed | xfail | failed | skipped | not run |
|---|---|---|---|---|---|
| [ttnn.experimental.quasar.add](test_add.py) | 47 |  | 1 |  |  |
| [ttnn.argmax](test_argmax.py) | 1 |  |  |  |  |
| [ttnn.experimental.quasar.atan2](test_atan2.py) | 1 |  |  |  |  |
| [ttnn.clamp](test_clamp.py) | 10 |  |  |  |  |
| [ttnn.clone](test_clone.py) | 8 |  |  |  |  |
| [ttnn.concat](test_concat.py) | 39 |  | 1 |  |  |
| [ttnn.experimental.quasar.conv2d](test_conv2d.py) | 33 |  | 3 |  |  |
| [ttnn.cumsum](test_cumsum.py) | 2 |  |  |  |  |
| [ttnn.experimental.quasar.div](test_div.py) | 7 | 2 |  |  |  |
| [ttnn.experimental.quasar.divide](test_divide.py) |  | 1 |  |  |  |
| [ttnn.embedding](test_embedding.py) | 6 |  |  |  |  |
| [ttnn.experimental.quasar.eq](test_eq.py) | 3 |  |  |  |  |
| [ttnn.exp](test_exp.py) | 1 |  |  |  |  |
| [ttnn.expand](test_expand.py) | 2 |  |  |  |  |
| [ttnn.fill_implicit_tile_padding](test_fill_implicit_tile_padding.py) | 4 |  |  |  |  |
| [ttnn.full](test_full.py) | 3 |  |  |  |  |
| [ttnn.experimental.fused_msda_from_offsets](test_fused_msda_from_offsets.py) |  |  | 4 |  |  |
| [ttnn.gather](test_gather.py) |  |  | 4 |  |  |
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
| [ttnn.experimental.quasar.multiply](test_multiply.py) | 22 |  | 1 |  |  |
| [ttnn.ones](test_ones.py) | 1 |  |  |  |  |
| [ttnn.permute](test_permute.py) | 42 |  | 2 |  |  |
| [ttnn.experimental.quasar.pow](test_pow.py) | 2 |  |  |  |  |
| [ttnn.relu](test_relu.py) | 19 |  |  |  |  |
| [ttnn.experimental.quasar.remainder](test_remainder.py) |  | 2 |  |  |  |
| [ttnn.repeat](test_repeat.py) | 20 |  |  |  |  |
| [ttnn.experimental.quasar.reshape](test_reshape.py) | 150 |  | 3 |  |  |
| [ttnn.experimental.quasar.rsub](test_rsub.py) | 4 |  |  |  |  |
| [ttnn.scatter](test_scatter.py) | 1 |  |  |  |  |
| [ttnn.experimental.quasar.sharded_to_interleaved](test_sharded_to_interleaved.py) | 2 |  |  |  |  |
| [ttnn.sigmoid](test_sigmoid.py) | 11 |  |  |  |  |
| [ttnn.experimental.quasar.slice](test_slice.py) | 105 | 3 |  |  |  |
| [ttnn.experimental.quasar.slice_write](test_slice_write.py) | 1 |  |  |  |  |
| [ttnn.experimental.quasar.softmax](test_softmax.py) | 9 |  | 1 |  |  |
| [ttnn.split](test_split.py) | 3 |  |  |  |  |
| [ttnn.sqrt](test_sqrt.py) | 2 |  |  |  |  |
| [ttnn.squeeze](test_squeeze.py) | 16 |  |  |  |  |
| [ttnn.stack](test_stack.py) | 12 |  |  |  |  |
| [ttnn.experimental.quasar.subtract](test_subtract.py) | 7 |  |  |  |  |
| [ttnn.sum](test_sum.py) | 4 |  |  |  |  |
| [ttnn.experimental.quasar.to_layout](test_to_layout.py) | 70 |  | 10 |  |  |
| [ttnn.experimental.quasar.to_memory_config](test_to_memory_config.py) | 35 |  |  |  |  |
| [ttnn.topk](test_topk.py) |  |  | 2 |  |  |
| [ttnn.experimental.quasar.transpose](test_transpose.py) | 1 |  |  |  |  |
| [ttnn.typecast](test_typecast.py) | 12 |  | 10 |  |  |
| [ttnn.unsqueeze](test_unsqueeze.py) | 26 |  |  |  |  |
| [ttnn.experimental.quasar.where](test_where.py) |  | 2 |  |  |  |
| [ttnn.zeros](test_zeros.py) | 6 |  |  |  |  |

## Triage

The causes of the failed, xfail and not run cases, one row each, with the cases it covers. Area is where the cause lies, and so who fixes it: ttsim, ttnn op, LLK, tt-metal runtime, port; from [triage.json](triage.json), untriaged where no entry matches, suspected where an entry is not verified ([README, Triage](README.md#triage)).

| # | area | cases | ops | cause and fix |
|---|---|---|---|---|
| 1 | ttnn op | 4 | fused_msda_from_offsets | fused_msda_device_operation.cpp:80 refuses Quasar: the op has no Quasar port. Fix: Port fused_msda to Quasar (dataflow buffers, Quasar kernels). |
| 2 | ttnn op | 4 | gather | On Quasar gather takes a uint32 / uint16 index only along the last dimension (gather.cpp:174); the model gathers along dim 0. Fix: Support a non-last gather dim with uint32 indices on Quasar (transpose the dim last inside the op, or a dim-generic kernel). |
| 3 | ttnn op | 3 | conv2d | The width-sharded Quasar conv2d factory puts the activation reader on the bounding box (wu_act) and weights + compute on the shard grid (wu_compute, conv2d_op_width_sharded_program_factory.cpp:824-833); the shard grid lies inside the box, and work units must not share nodes (work_unit.cpp:133). Every width-sharded conv2d fails so. Fix: Give the activation reader its own work unit only on the box nodes outside the shard grid, and add it to the compute work unit's kernels on the shard grid. |
| 4 | ttnn op | 3 | slice | A 1D TILE tensor ([768], [99]) is stored padded to [32, N]; the Quasar slice / add passes a rank-1 end to untilize_with_unpadding, which compares it with the padded shape's dim 0 (32). Fix: Give untilize_with_unpadding an end of the padded rank for a 1D tensor, in the Quasar slice and the binary op's row-major path. |
| 5 | ttnn op | 2 | div | The Quasar binary op's native factory does not admit int32 (binary_ng_device_operation.cpp:991). Fix: Admit int32 DIV_FLOOR with a scalar in the native factory (SFPU int32 divide). |
| 6 | ttnn op | 2 | remainder | The Quasar remainder of a uint32 tensor by an integer scalar (10) reaches the unary REMAINDER with a floating-point parameter, which unary_op_utils.cpp:438 refuses for uint32 input. Fix: Pass the scalar as an integer for integer inputs in the Quasar remainder. |
| 7 | ttnn op | 2 | where | where with a scalar runs natively only when its condition and value are bfloat16 (binary_ng_device_operation.cpp:991); the model's are float32. Fix: Admit float32 where with a scalar in the native factory. |
| 8 | ttnn op | 1 | divide | float32 a with bfloat16 b: the native factory lets only the float32 operand take a subtile broadcast, and here the bfloat16 b takes COL_B (binary_ng_device_operation.cpp:991). Fix: Admit a bfloat16 broadcast operand beside a float32 one, or typecast b to float32 inside the op. |
| 9 | ttnn op | 1 | to_layout | Tilizing a (1, 181800) row-major tensor puts a whole row, 5682 tiles, in one dataflow buffer on one core: 11.6 MB on Quasar, 23 MB on Blackhole, against 3.9 MB / 1.5 MB of L1. Fix: Split a wide row into blocks of tiles in the tilize program factory. |
| 10 | ttnn op (suspected) | 7 | concat, permute, reshape, typecast | A kernel posts more tiles to a dataflow buffer than the buffer holds (ttsim tensix.cpp tile_counter_write_local); hardware would overwrite unread tiles. Here at the model's largest tensors: reshape of (101, 1800, 256), permute (1, 256, 10000), concat of two (1, 1, 46080, 64), typecast (6, 3072, 4, 2) row-major. Fix: Size the dataflow buffer or the posted block so a post never exceeds the capacity, in the op's program factory. |
| 11 | LLK | 7 | typecast | The Quasar typecast has no uint32 / uint16 store mode in its LLK; typecast_device_op.cpp:129 refuses the output dtype. Fix: Add the uint32 / uint16 SFPU store mode to the Quasar typecast LLK and lift the check. |
| 12 | LLK | 2 | topk | The bitonic top-k LLK implements the stable network only on Wormhole and Blackhole (topk_device_operation.cpp:214); the model asks for stable=True. Fix: Implement the stable bitonic network in the Quasar top-k LLK. |
| 13 | LLK | 1 | softmax | The fp32 exp (_sfpu_exp_fp32_accurate_ in tt_metal/hw/ckernels/quasar/metal/llk_api/llk_sfpu/ckernel_sfpu_exp.h) rounds a/ln2 with the 2^23 + 2^22 trick (_sfpu_round_to_nearest_int32_), valid only for \|a/ln2\| < 2^22, and nothing clamps a first. For x - rowmax in about [-1.67e7, -9.5e6] the integer exponent comes out wrong and exp gives NaN instead of 0. The case's input holds -1e9 mask values, so x - rowmax lands there. Fix: Clamp a to exp's finite range (about [-88.7, 88.7]: below it the result is 0) before the rounding, in _sfpu_exp_fp32_accurate_. |
| 14 | tt-metal runtime | 13 | add, multiply, to_layout, typecast | is_supported_quasar (tt_metal/common/tt_backend_api_types.cpp) leaves out UInt32, so any dataflow buffer of uint32 fails validation (dfb.cpp:164), data movement included (to_layout, typecast from uint32). The model's index tensors stay uint32 because gather, embedding and fused_msda take only uint32 indices. Fix: Allow UInt32 for dataflow buffers that the FPU never reads (data movement, SFPU), and refuse it in FPU ops instead. |

## Cases

Failed, xfail and not run cases. The case links to its pytest.param, the call site to the model line it records; why is the device error or the mismatch; # is the cause's row in Triage.

| op | case | call site | result | why | area | # |
|---|---|---|---|---|---|---|
| ttnn.concat | [tt_backbone_99](test_concat.py#L1023) | [tt_backbone.py:99](../../tt/tt_backbone.py#L99) | failed | killed the process: [3257696] ERROR: UnsupportedFunctionality: tile_counter_write_local: post: tile counter overflowed capacity | ttnn op (suspected) | 10 |
| ttnn.experimental.fused_msda_from_offsets | [tt_utils_77](test_fused_msda_from_offsets.py#L21) | [tt_utils.py:77](../../tt/tt_utils.py#L77) | failed | RuntimeError: TT_FATAL @ ttnn/cpp/ttnn/operations/experimental/fused_msda/device/fused_msda_device_operation.cpp:80: value.device()->arch() != tt::ARCH::QUASAR info: fused_msda is not supported on Quasar | ttnn op | 1 |
| ttnn.experimental.fused_msda_from_offsets | [tt_utils_77_2](test_fused_msda_from_offsets.py#L86) | [tt_utils.py:77](../../tt/tt_utils.py#L77) | failed | RuntimeError: TT_FATAL @ ttnn/cpp/ttnn/operations/experimental/fused_msda/device/fused_msda_device_operation.cpp:80: value.device()->arch() != tt::ARCH::QUASAR info: fused_msda is not supported on Quasar | ttnn op | 1 |
| ttnn.experimental.fused_msda_from_offsets | [tt_utils_77_3](test_fused_msda_from_offsets.py#L147) | [tt_utils.py:77](../../tt/tt_utils.py#L77) | failed | RuntimeError: TT_FATAL @ ttnn/cpp/ttnn/operations/experimental/fused_msda/device/fused_msda_device_operation.cpp:80: value.device()->arch() != tt::ARCH::QUASAR info: fused_msda is not supported on Quasar | ttnn op | 1 |
| ttnn.experimental.fused_msda_from_offsets | [tt_utils_77_4](test_fused_msda_from_offsets.py#L208) | [tt_utils.py:77](../../tt/tt_utils.py#L77) | failed | RuntimeError: TT_FATAL @ ttnn/cpp/ttnn/operations/experimental/fused_msda/device/fused_msda_device_operation.cpp:80: value.device()->arch() != tt::ARCH::QUASAR info: fused_msda is not supported on Quasar | ttnn op | 1 |
| ttnn.experimental.quasar.add | [tt_head_763](test_add.py#L878) | [tt_head.py:763](../../tt/tt_head.py#L763), [tt_head.py:944](../../tt/tt_head.py#L944) | failed | RuntimeError: TT_FATAL @ tt_metal/impl/metal2_host_api/program_spec/validation/resource/dfb.cpp:164: tt::is_data_format_supported(dfb.data_format_metadata.value(), arch) info: DFB 'in' has data format 'UInt32' which is not supported on architecture quasar | tt-metal runtime | 14 |
| ttnn.experimental.quasar.conv2d | [common_322_15](test_conv2d.py#L1090) | [common.py:322](../../tt/common.py#L322) | failed | RuntimeError: TT_FATAL @ tt_metal/impl/metal2_host_api/program_spec/validation/placement/work_unit.cpp:133: false info: WorkUnitSpecs 'wu_act' and 'wu_compute' overlap in target nodes | ttnn op | 3 |
| ttnn.experimental.quasar.conv2d | [common_322_24](test_conv2d.py#L1787) | [common.py:322](../../tt/common.py#L322) | failed | RuntimeError: TT_FATAL @ tt_metal/impl/metal2_host_api/program_spec/validation/placement/work_unit.cpp:133: false info: WorkUnitSpecs 'wu_act' and 'wu_compute' overlap in target nodes | ttnn op | 3 |
| ttnn.experimental.quasar.conv2d | [common_322_32](test_conv2d.py#L2398) | [common.py:322](../../tt/common.py#L322) | failed | RuntimeError: TT_FATAL @ tt_metal/impl/metal2_host_api/program_spec/validation/placement/work_unit.cpp:133: false info: WorkUnitSpecs 'wu_act' and 'wu_compute' overlap in target nodes | ttnn op | 3 |
| ttnn.experimental.quasar.div | [tt_nms_free_coder_30](test_div.py#L206) | [tt_nms_free_coder.py:30](../../tt/tt_nms_free_coder.py#L30) | xfail | ttnn.experimental.quasar binary op DIV_FLOOR is not supported for a DataType::INT32 Layout::TILE, b a scalar, broadcast NONE | ttnn op | 5 |
| ttnn.experimental.quasar.div | [tt_nms_free_coder_30_2](test_div.py#L225) | [tt_nms_free_coder.py:30](../../tt/tt_nms_free_coder.py#L30) | xfail | ttnn.experimental.quasar binary op DIV_FLOOR is not supported for a DataType::INT32 Layout::TILE, b a scalar, broadcast NONE | ttnn op | 5 |
| ttnn.experimental.quasar.divide | [tt_spatial_cross_attention_118](test_divide.py#L21) | [tt_spatial_cross_attention.py:118](../../tt/tt_spatial_cross_attention.py#L118) | xfail | ttnn.experimental.quasar binary op DIV is not supported for a DataType::FLOAT32 Layout::TILE, b DataType::BFLOAT16 Layout::TILE, broadcast COL_B | ttnn op | 8 |
| ttnn.experimental.quasar.multiply | [tt_head_290](test_multiply.py#L41) | [tt_head.py:290](../../tt/tt_head.py#L290) | failed | RuntimeError: TT_FATAL @ tt_metal/impl/metal2_host_api/program_spec/validation/resource/dfb.cpp:164: tt::is_data_format_supported(dfb.data_format_metadata.value(), arch) info: DFB 'in' has data format 'UInt32' which is not supported on architecture quasar | tt-metal runtime | 14 |
| ttnn.experimental.quasar.remainder | [tt_nms_free_coder_28](test_remainder.py#L21) | [tt_nms_free_coder.py:28](../../tt/tt_nms_free_coder.py#L28) | xfail | Expected integer scalar divisor (uint32 or int32) | ttnn op | 6 |
| ttnn.experimental.quasar.remainder | [tt_nms_free_coder_28_2](test_remainder.py#L40) | [tt_nms_free_coder.py:28](../../tt/tt_nms_free_coder.py#L28) | xfail | Expected integer scalar divisor (uint32 or int32) | ttnn op | 6 |
| ttnn.experimental.quasar.reshape | [matmul_helpers_40_9](test_reshape.py#L2400) | [matmul_helpers.py:40](../../tt/matmul_helpers.py#L40) | failed | killed the process: [121568443] ERROR: UnsupportedFunctionality: tile_counter_write_local: post: tile counter overflowed capacity | ttnn op (suspected) | 10 |
| ttnn.experimental.quasar.reshape | [matmul_helpers_43_10](test_reshape.py#L2425) | [matmul_helpers.py:43](../../tt/matmul_helpers.py#L43) | failed | killed the process: [121856034] ERROR: UnsupportedFunctionality: tile_counter_write_local: post: tile counter overflowed capacity | ttnn op (suspected) | 10 |
| ttnn.experimental.quasar.reshape | [tt_mha_136](test_reshape.py#L2473) | [tt_mha.py:136](../../tt/tt_mha.py#L136), [tt_mha.py:139](../../tt/tt_mha.py#L139) | failed | killed the process: [156040456] ERROR: UnsupportedFunctionality: tile_counter_write_local: post: tile counter overflowed capacity | ttnn op (suspected) | 10 |
| ttnn.experimental.quasar.slice | [tt_mha_108](test_slice.py#L1326) | [tt_mha.py:108](../../tt/tt_mha.py#L108) | xfail | untilize_with_unpadding: output_tensor_end Shape([767]) is out of range for dimension 0 of input Shape([32, 768]) | ttnn op | 4 |
| ttnn.experimental.quasar.slice | [tt_mha_109](test_slice.py#L1339) | [tt_mha.py:109](../../tt/tt_mha.py#L109) | xfail | untilize_with_unpadding: output_tensor_end Shape([767]) is out of range for dimension 0 of input Shape([32, 768]) | ttnn op | 4 |
| ttnn.experimental.quasar.slice | [tt_mha_110](test_slice.py#L1352) | [tt_mha.py:110](../../tt/tt_mha.py#L110) | xfail | untilize_with_unpadding: output_tensor_end Shape([767]) is out of range for dimension 0 of input Shape([32, 768]) | ttnn op | 4 |
| ttnn.experimental.quasar.softmax | [tt_mha_167_4](test_softmax.py#L154) | [tt_mha.py:167](../../tt/tt_mha.py#L167) | failed | AssertionError: output 0: inf/nan host 0/0 device 0/1232 | LLK | 13 |
| ttnn.experimental.quasar.to_layout | [tt_mha_162](test_to_layout.py#L1124) | [tt_mha.py:162](../../tt/tt_mha.py#L162) | failed | RuntimeError: TT_FATAL @ tt_metal/impl/dataflow_buffer/dataflow_buffer.cpp:1710: ring_bytes <= unreserved_l1_size info: DFB 0: ring size (11636736 bytes) exceeds Tensix unreserved L1 size (3859904 bytes); reduce capacity, stride, or entry_size | ttnn op | 9 |
| ttnn.experimental.quasar.to_layout | [tt_nms_free_coder_42](test_to_layout.py#L1319) | [tt_nms_free_coder.py:42](../../tt/tt_nms_free_coder.py#L42) | failed | RuntimeError: TT_FATAL @ tt_metal/impl/metal2_host_api/program_spec/validation/resource/dfb.cpp:164: tt::is_data_format_supported(dfb.data_format_metadata.value(), arch) info: DFB 'in' has data format 'UInt32' which is not supported on architecture quasar | tt-metal runtime | 14 |
| ttnn.experimental.quasar.to_layout | [tt_nms_free_coder_42_2](test_to_layout.py#L1428) | [tt_nms_free_coder.py:42](../../tt/tt_nms_free_coder.py#L42) | failed | RuntimeError: TT_FATAL @ tt_metal/impl/metal2_host_api/program_spec/validation/resource/dfb.cpp:164: tt::is_data_format_supported(dfb.data_format_metadata.value(), arch) info: DFB 'in' has data format 'UInt32' which is not supported on architecture quasar | tt-metal runtime | 14 |
| ttnn.experimental.quasar.to_layout | [tt_nms_free_coder_43](test_to_layout.py#L1330) | [tt_nms_free_coder.py:43](../../tt/tt_nms_free_coder.py#L43) | failed | RuntimeError: TT_FATAL @ tt_metal/impl/metal2_host_api/program_spec/validation/resource/dfb.cpp:164: tt::is_data_format_supported(dfb.data_format_metadata.value(), arch) info: DFB 'in' has data format 'UInt32' which is not supported on architecture quasar | tt-metal runtime | 14 |
| ttnn.experimental.quasar.to_layout | [tt_nms_free_coder_43_2](test_to_layout.py#L1369) | [tt_nms_free_coder.py:43](../../tt/tt_nms_free_coder.py#L43) | failed | RuntimeError: TT_FATAL @ tt_metal/impl/metal2_host_api/program_spec/validation/resource/dfb.cpp:164: tt::is_data_format_supported(dfb.data_format_metadata.value(), arch) info: DFB 'in' has data format 'UInt32' which is not supported on architecture quasar | tt-metal runtime | 14 |
| ttnn.experimental.quasar.to_layout | [tt_nms_free_coder_43_3](test_to_layout.py#L1439) | [tt_nms_free_coder.py:43](../../tt/tt_nms_free_coder.py#L43) | failed | RuntimeError: TT_FATAL @ tt_metal/impl/metal2_host_api/program_spec/validation/resource/dfb.cpp:164: tt::is_data_format_supported(dfb.data_format_metadata.value(), arch) info: DFB 'in' has data format 'UInt32' which is not supported on architecture quasar | tt-metal runtime | 14 |
| ttnn.experimental.quasar.to_layout | [tt_nms_free_coder_43_4](test_to_layout.py#L1478) | [tt_nms_free_coder.py:43](../../tt/tt_nms_free_coder.py#L43) | failed | RuntimeError: TT_FATAL @ tt_metal/impl/metal2_host_api/program_spec/validation/resource/dfb.cpp:164: tt::is_data_format_supported(dfb.data_format_metadata.value(), arch) info: DFB 'in' has data format 'UInt32' which is not supported on architecture quasar | tt-metal runtime | 14 |
| ttnn.experimental.quasar.to_layout | [tt_sca_rebatch_plan_34](test_to_layout.py#L184) | [tt_sca_rebatch_plan.py:34](../../tt/tt_sca_rebatch_plan.py#L34) | failed | RuntimeError: TT_FATAL @ tt_metal/impl/metal2_host_api/program_spec/validation/resource/dfb.cpp:164: tt::is_data_format_supported(dfb.data_format_metadata.value(), arch) info: DFB 'in' has data format 'UInt32' which is not supported on architecture quasar | tt-metal runtime | 14 |
| ttnn.experimental.quasar.to_layout | [tt_sca_rebatch_plan_34_2](test_to_layout.py#L223) | [tt_sca_rebatch_plan.py:34](../../tt/tt_sca_rebatch_plan.py#L34) | failed | RuntimeError: TT_FATAL @ tt_metal/impl/metal2_host_api/program_spec/validation/resource/dfb.cpp:164: tt::is_data_format_supported(dfb.data_format_metadata.value(), arch) info: DFB 'in' has data format 'UInt32' which is not supported on architecture quasar | tt-metal runtime | 14 |
| ttnn.experimental.quasar.to_layout | [tt_sca_rebatch_plan_353](test_to_layout.py#L242) | [tt_sca_rebatch_plan.py:353](../../tt/tt_sca_rebatch_plan.py#L353) | failed | RuntimeError: TT_FATAL @ tt_metal/impl/metal2_host_api/program_spec/validation/resource/dfb.cpp:164: tt::is_data_format_supported(dfb.data_format_metadata.value(), arch) info: DFB 'in' has data format 'UInt32' which is not supported on architecture quasar | tt-metal runtime | 14 |
| ttnn.experimental.quasar.where | [tt_sca_rebatch_plan_305](test_where.py#L21) | [tt_sca_rebatch_plan.py:305](../../tt/tt_sca_rebatch_plan.py#L305) | xfail | ttnn.experimental.quasar binary op WHERE_TTS is not supported for a DataType::FLOAT32 Layout::TILE, b DataType::FLOAT32 Layout::TILE, broadcast NONE | ttnn op | 7 |
| ttnn.experimental.quasar.where | [tt_sca_rebatch_plan_345](test_where.py#L43) | [tt_sca_rebatch_plan.py:345](../../tt/tt_sca_rebatch_plan.py#L345) | xfail | ttnn.experimental.quasar binary op WHERE_TTS is not supported for a DataType::FLOAT32 Layout::TILE, b DataType::FLOAT32 Layout::TILE, broadcast NONE | ttnn op | 7 |
| ttnn.gather | [tt_nms_free_coder_44](test_gather.py#L21) | [tt_nms_free_coder.py:44](../../tt/tt_nms_free_coder.py#L44) | failed | RuntimeError: TT_FATAL @ ttnn/cpp/ttnn/operations/data_movement/gather/gather.cpp:174: is_dim_last_idx \|\| !is_uint16_32_on_quasar(input_tensor) info: gather: dim 0 is not the last dimension, and the index tensor has dtype DataType::UINT32. On Quasar, gather supports only the last dimension as d... | ttnn op | 2 |
| ttnn.gather | [tt_nms_free_coder_44_2](test_gather.py#L50) | [tt_nms_free_coder.py:44](../../tt/tt_nms_free_coder.py#L44) | failed | RuntimeError: TT_FATAL @ ttnn/cpp/ttnn/operations/data_movement/gather/gather.cpp:174: is_dim_last_idx \|\| !is_uint16_32_on_quasar(input_tensor) info: gather: dim 0 is not the last dimension, and the index tensor has dtype DataType::UINT32. On Quasar, gather supports only the last dimension as d... | ttnn op | 2 |
| ttnn.gather | [tt_nms_free_coder_44_3](test_gather.py#L79) | [tt_nms_free_coder.py:44](../../tt/tt_nms_free_coder.py#L44) | failed | RuntimeError: TT_FATAL @ ttnn/cpp/ttnn/operations/data_movement/gather/gather.cpp:174: is_dim_last_idx \|\| !is_uint16_32_on_quasar(input_tensor) info: gather: dim 0 is not the last dimension, and the index tensor has dtype DataType::UINT32. On Quasar, gather supports only the last dimension as d... | ttnn op | 2 |
| ttnn.gather | [tt_nms_free_coder_44_4](test_gather.py#L100) | [tt_nms_free_coder.py:44](../../tt/tt_nms_free_coder.py#L44) | failed | RuntimeError: TT_FATAL @ ttnn/cpp/ttnn/operations/data_movement/gather/gather.cpp:174: is_dim_last_idx \|\| !is_uint16_32_on_quasar(input_tensor) info: gather: dim 0 is not the last dimension, and the index tensor has dtype DataType::UINT32. On Quasar, gather supports only the last dimension as d... | ttnn op | 2 |
| ttnn.permute | [tt_deformable_attention_84](test_permute.py#L192) | [tt_deformable_attention.py:84](../../tt/tt_deformable_attention.py#L84), [tt_encoder.py:172](../../tt/tt_encoder.py#L172), [tt_encoder.py:179](../../tt/tt_encoder.py#L179) | failed | killed the process: [4592194] ERROR: UnsupportedFunctionality: tile_counter_write_local: post: tile counter overflowed capacity | ttnn op (suspected) | 10 |
| ttnn.permute | [tt_transformer_237](test_permute.py#L118) | [tt_transformer.py:237](../../tt/tt_transformer.py#L237) | failed | killed the process: [1500290] ERROR: UnsupportedFunctionality: tile_counter_write_local: post: tile counter overflowed capacity | ttnn op (suspected) | 10 |
| ttnn.topk | [tt_nms_free_coder_25](test_topk.py#L21) | [tt_nms_free_coder.py:25](../../tt/tt_nms_free_coder.py#L25) | failed | RuntimeError: TT_FATAL @ ttnn/cpp/ttnn/operations/reduction/topk/device/topk_device_operation.cpp:214: arch == tt::ARCH::WORMHOLE_B0 \|\| arch == tt::ARCH::BLACKHOLE info: TopK stable=true is not supported on quasar: the bitonic top-k LLK only implements the stable network on Wormhole and Blackhole | LLK | 12 |
| ttnn.topk | [tt_nms_free_coder_25_2](test_topk.py#L40) | [tt_nms_free_coder.py:25](../../tt/tt_nms_free_coder.py#L25) | failed | RuntimeError: TT_FATAL @ ttnn/cpp/ttnn/operations/reduction/topk/device/topk_device_operation.cpp:214: arch == tt::ARCH::WORMHOLE_B0 \|\| arch == tt::ARCH::BLACKHOLE info: TopK stable=true is not supported on quasar: the bitonic top-k LLK only implements the stable network on Wormhole and Blackhole | LLK | 12 |
| ttnn.typecast | [tt_nms_free_coder_27](test_typecast.py#L222) | [tt_nms_free_coder.py:27](../../tt/tt_nms_free_coder.py#L27) | failed | RuntimeError: TT_FATAL @ ttnn/cpp/ttnn/operations/copy/typecast/device/typecast_device_op.cpp:129: !(input_tensor.device()->arch() == tt::ARCH::QUASAR && (args.output_dtype == DataType::UINT32 \|\| args.output_dtype == DataType::UINT16)) info: Typecast to DataType::UINT32 is not supported on Quas... | LLK | 11 |
| ttnn.typecast | [tt_nms_free_coder_27_2](test_typecast.py#L339) | [tt_nms_free_coder.py:27](../../tt/tt_nms_free_coder.py#L27) | failed | RuntimeError: TT_FATAL @ ttnn/cpp/ttnn/operations/copy/typecast/device/typecast_device_op.cpp:129: !(input_tensor.device()->arch() == tt::ARCH::QUASAR && (args.output_dtype == DataType::UINT32 \|\| args.output_dtype == DataType::UINT16)) info: Typecast to DataType::UINT32 is not supported on Quas... | LLK | 11 |
| ttnn.typecast | [tt_nms_free_coder_29](test_typecast.py#L260) | [tt_nms_free_coder.py:29](../../tt/tt_nms_free_coder.py#L29) | failed | RuntimeError: TT_FATAL @ ttnn/cpp/ttnn/operations/copy/typecast/device/typecast_device_op.cpp:129: !(input_tensor.device()->arch() == tt::ARCH::QUASAR && (args.output_dtype == DataType::UINT32 \|\| args.output_dtype == DataType::UINT16)) info: Typecast to DataType::UINT32 is not supported on Quas... | LLK | 11 |
| ttnn.typecast | [tt_nms_free_coder_29_2](test_typecast.py#L377) | [tt_nms_free_coder.py:29](../../tt/tt_nms_free_coder.py#L29) | failed | RuntimeError: TT_FATAL @ ttnn/cpp/ttnn/operations/copy/typecast/device/typecast_device_op.cpp:129: !(input_tensor.device()->arch() == tt::ARCH::QUASAR && (args.output_dtype == DataType::UINT32 \|\| args.output_dtype == DataType::UINT16)) info: Typecast to DataType::UINT32 is not supported on Quas... | LLK | 11 |
| ttnn.typecast | [tt_nms_free_coder_30](test_typecast.py#L241) | [tt_nms_free_coder.py:30](../../tt/tt_nms_free_coder.py#L30) | failed | RuntimeError: TT_FATAL @ tt_metal/impl/metal2_host_api/program_spec/validation/resource/dfb.cpp:164: tt::is_data_format_supported(dfb.data_format_metadata.value(), arch) info: DFB 'in' has data format 'UInt32' which is not supported on architecture quasar | tt-metal runtime | 14 |
| ttnn.typecast | [tt_nms_free_coder_30_2](test_typecast.py#L358) | [tt_nms_free_coder.py:30](../../tt/tt_nms_free_coder.py#L30) | failed | RuntimeError: TT_FATAL @ tt_metal/impl/metal2_host_api/program_spec/validation/resource/dfb.cpp:164: tt::is_data_format_supported(dfb.data_format_metadata.value(), arch) info: DFB 'in' has data format 'UInt32' which is not supported on architecture quasar | tt-metal runtime | 14 |
| ttnn.typecast | [tt_sca_rebatch_plan_34](test_typecast.py#L83) | [tt_sca_rebatch_plan.py:34](../../tt/tt_sca_rebatch_plan.py#L34) | failed | RuntimeError: TT_FATAL @ ttnn/cpp/ttnn/operations/copy/typecast/device/typecast_device_op.cpp:129: !(input_tensor.device()->arch() == tt::ARCH::QUASAR && (args.output_dtype == DataType::UINT32 \|\| args.output_dtype == DataType::UINT16)) info: Typecast to DataType::UINT32 is not supported on Quas... | LLK | 11 |
| ttnn.typecast | [tt_sca_rebatch_plan_34_2](test_typecast.py#L104) | [tt_sca_rebatch_plan.py:34](../../tt/tt_sca_rebatch_plan.py#L34) | failed | RuntimeError: TT_FATAL @ ttnn/cpp/ttnn/operations/copy/typecast/device/typecast_device_op.cpp:129: !(input_tensor.device()->arch() == tt::ARCH::QUASAR && (args.output_dtype == DataType::UINT32 \|\| args.output_dtype == DataType::UINT16)) info: Typecast to DataType::UINT32 is not supported on Quas... | LLK | 11 |
| ttnn.typecast | [tt_sca_rebatch_plan_352](test_typecast.py#L125) | [tt_sca_rebatch_plan.py:352](../../tt/tt_sca_rebatch_plan.py#L352) | failed | RuntimeError: TT_FATAL @ ttnn/cpp/ttnn/operations/copy/typecast/device/typecast_device_op.cpp:129: !(input_tensor.device()->arch() == tt::ARCH::QUASAR && (args.output_dtype == DataType::UINT32 \|\| args.output_dtype == DataType::UINT16)) info: Typecast to DataType::UINT32 is not supported on Quas... | LLK | 11 |
| ttnn.typecast | [tt_utils_76](test_typecast.py#L142) | [tt_utils.py:76](../../tt/tt_utils.py#L76) | failed | killed the process: [4137235] ERROR: UnsupportedFunctionality: tile_counter_write_local: post: tile counter overflowed capacity | ttnn op (suspected) | 10 |
