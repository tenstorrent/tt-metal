# BEVFormer Quasar per-op tests on ttsim

All 483 cases: 419 passed, 11 xfail, 53 failed, 0 skipped, 0 not run.
Last run: 2026-12-11, commit 79e9166c8f2, grid end 3,2, 483 cases; the others keep their result from an earlier run.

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
| add | 27 | 3 |  |  |  |
| atan2 | 1 |  |  |  |  |
| clamp | 2 |  |  |  |  |
| concat | 12 |  | 2 |  |  |
| concatenate_heads | 1 |  |  |  |  |
| conv2d | 9 |  |  |  |  |
| cumsum | 1 |  | 1 |  |  |
| div | 2 | 1 |  |  |  |
| divide | 1 |  |  |  |  |
| embedding | 6 |  |  |  |  |
| eq | 2 | 1 |  |  |  |
| exp | 1 |  |  |  |  |
| fill |  |  | 2 |  |  |
| fill_implicit_tile_padding | 2 |  |  |  |  |
| fused_msda_from_offsets |  |  | 4 |  |  |
| ge | 4 |  |  |  |  |
| gt | 4 | 1 |  |  |  |
| layer_norm | 4 |  |  |  |  |
| le | 2 |  |  |  |  |
| linear | 35 |  | 4 |  |  |
| logical_and | 3 |  |  |  |  |
| logit |  |  | 1 |  |  |
| lt | 1 |  |  |  |  |
| matmul | 2 |  |  |  |  |
| max | 1 |  |  |  |  |
| max_pool2d | 1 |  |  |  |  |
| maximum | 1 |  |  |  |  |
| modulated_deform_conv2d |  |  | 2 |  |  |
| multiply | 13 |  |  |  |  |
| pad | 1 |  | 5 |  |  |
| relu | 1 |  |  |  |  |
| remainder |  | 1 |  |  |  |
| reshape | 79 |  |  |  |  |
| scaled_dot_product_attention | 1 |  |  |  |  |
| scatter | 3 |  |  |  |  |
| sigmoid | 2 |  |  |  |  |
| slice | 21 |  |  |  |  |
| slice_write | 1 |  |  |  |  |
| softmax | 1 | 2 |  |  |  |
| split_query_key_value_and_split_heads | 1 |  |  |  |  |
| subtract | 8 |  |  |  |  |
| sum | 4 |  | 3 |  |  |
| to_device | 35 |  |  |  |  |
| to_layout | 69 |  | 6 |  |  |
| to_memory_config | 34 |  |  |  |  |
| topk | 1 |  |  |  |  |
| transpose | 4 |  |  |  |  |
| typecast |  |  | 18 |  |  |
| unsqueeze | 5 |  |  |  |  |
| untilize_and_split_heads |  |  | 3 |  |  |
| upsample | 2 |  |  |  |  |
| where |  | 2 | 2 |  |  |
| zeros | 7 |  |  |  |  |

Failed, xfail and not run cases; case is the call site in the model (`tt_head_104` = `tt_head.py:104`), why is the device error or the mismatch:

| op | case | result | why |
|---|---|---|---|
| add | tt_fpn_207 | xfail | ttnn.experimental.quasar binary op ADD is not supported for a DataType::BFLOAT16 Layout::ROW_MAJOR, b DataType::BFLOAT16 Layout::ROW_MAJOR, broadcast NONE |
| add | tt_fpn_207_2 | xfail | ttnn.experimental.quasar binary op ADD is not supported for a DataType::BFLOAT16 Layout::ROW_MAJOR, b DataType::BFLOAT16 Layout::ROW_MAJOR, broadcast NONE |
| add | tt_temporal_self_attention_44 | xfail | ttnn.experimental.quasar binary op ADD is not supported for a DataType::FLOAT32 Layout::ROW_MAJOR, b DataType::FLOAT32 Layout::ROW_MAJOR, broadcast NONE |
| concat | tt_resnet_1147 | failed | killed the process: [23186432] ERROR: UnsupportedFunctionality: tile_counter_write_local: post: tile counter overflowed capacity |
| concat | tt_temporal_self_attention_45 | failed | killed the process: [31139078] ERROR: UnsupportedFunctionality: tile_counter_write_local: post: tile counter overflowed capacity |
| cumsum | tt_spatial_cross_attention_319 | failed | killed the process: [292828705] ERROR: UnsupportedFunctionality: tile_counter_write_local: post: tile counter overflowed capacity |
| div | tt_nms_free_coder_292 | xfail | ttnn.experimental.quasar binary op DIV_FLOOR is not supported for a DataType::INT32 Layout::ROW_MAJOR, b a scalar, broadcast NONE |
| eq | tt_nms_free_coder_232 | xfail | ttnn.experimental.quasar binary op EQ is not supported for a DataType::FLOAT32 Layout::TILE, b DataType::FLOAT32 Layout::TILE, broadcast ROW_A_COL_B |
| fill | tt_ms_deformable_attention_127 | failed | RuntimeError: TT_FATAL @ tt_metal/impl/metal2_host_api/program_spec/validation/resource/dfb.cpp:164: tt::is_data_format_supported(dfb.data_format_metadata.value(), arch) info: DFB 'in' has data format 'UInt32' which is not supported on architecture quasar |
| fill | tt_ms_deformable_attention_127_2 | failed | RuntimeError: TT_FATAL @ tt_metal/impl/metal2_host_api/program_spec/validation/resource/dfb.cpp:164: tt::is_data_format_supported(dfb.data_format_metadata.value(), arch) info: DFB 'in' has data format 'UInt32' which is not supported on architecture quasar |
| fused_msda_from_offsets | tt_ms_deformable_attention_251 | failed | RuntimeError: TT_FATAL @ ttnn/cpp/ttnn/operations/experimental/fused_msda/device/fused_msda_device_operation.cpp:80: value.device()->arch() != tt::ARCH::QUASAR info: fused_msda is not supported on Quasar |
| fused_msda_from_offsets | tt_ms_deformable_attention_251_2 | failed | RuntimeError: TT_FATAL @ ttnn/cpp/ttnn/operations/experimental/fused_msda/device/fused_msda_device_operation.cpp:80: value.device()->arch() != tt::ARCH::QUASAR info: fused_msda is not supported on Quasar |
| fused_msda_from_offsets | tt_ms_deformable_attention_251_3 | failed | RuntimeError: TT_FATAL @ ttnn/cpp/ttnn/operations/experimental/fused_msda/device/fused_msda_device_operation.cpp:80: value.device()->arch() != tt::ARCH::QUASAR info: fused_msda is not supported on Quasar |
| fused_msda_from_offsets | tt_ms_deformable_attention_251_4 | failed | RuntimeError: TT_FATAL @ ttnn/cpp/ttnn/operations/experimental/fused_msda/device/fused_msda_device_operation.cpp:80: value.device()->arch() != tt::ARCH::QUASAR info: fused_msda is not supported on Quasar |
| gt | tt_nms_free_coder_232 | xfail | ttnn.experimental.quasar binary op GT is not supported for a DataType::FLOAT32 Layout::TILE, b DataType::FLOAT32 Layout::TILE, broadcast ROW_A_COL_B |
| linear | tt_common_222 | failed | AssertionError: output 0: max diff 0.2354, max host value 1.141 |
| linear | tt_common_222_2 | failed | AssertionError: output 0: max diff 0.08838, max host value 0.6289 |
| linear | tt_common_608_12 | failed | AssertionError: output 0: max diff 0.5117, max host value 2.891 |
| linear | tt_common_608_13 | failed | AssertionError: output 0: max diff 0.4707, max host value 3.594 |
| logit | tt_decoder_173 | failed | AssertionError: output 0: inf/nan host 0/0 device 2700/0 |
| modulated_deform_conv2d | tt_modulated_deform_conv_82 | failed | RuntimeError: TT_FATAL @ ttnn/cpp/ttnn/operations/experimental/modulated_deform_conv2d/device/modulated_deform_conv2d_device_operation.cpp:58: args.input.device()->arch() != tt::ARCH::QUASAR info: modulated_deform_conv2d is not supported on Quasar |
| modulated_deform_conv2d | tt_modulated_deform_conv_82_2 | failed | RuntimeError: TT_FATAL @ ttnn/cpp/ttnn/operations/experimental/modulated_deform_conv2d/device/modulated_deform_conv2d_device_operation.cpp:58: args.input.device()->arch() != tt::ARCH::QUASAR info: modulated_deform_conv2d is not supported on Quasar |
| pad | tt_head_105 | failed | killed the process: [186254454] ERROR: UnsupportedFunctionality: sfpu_dest_mode: fmt=5 SFPU_Fp32_enabled=1 |
| pad | tt_nms_free_coder_201 | failed | killed the process: [8516] ERROR: UnsupportedFunctionality: sfpu_dest_mode: fmt=255 |
| pad | tt_nms_free_coder_230 | failed | killed the process: [7415] ERROR: UnsupportedFunctionality: sfpu_dest_mode: fmt=255 |
| pad | tt_nms_free_coder_71 | failed | killed the process: [8499] ERROR: UnsupportedFunctionality: sfpu_dest_mode: fmt=255 |
| pad | tt_nms_free_coder_71_2 | failed | killed the process: [7487] ERROR: UnsupportedFunctionality: sfpu_dest_mode: fmt=255 |
| remainder | tt_nms_free_coder_290 | xfail | Expected integer scalar divisor (uint32 or int32) |
| softmax | tt_ms_deformable_attention_85 | xfail | Quasar softmax: the last dimension (4) must be a multiple of 32 with no padded columns (padded 32) |
| softmax | tt_ms_deformable_attention_85_2 | xfail | Quasar softmax: the last dimension (4) must be a multiple of 32 with no padded columns (padded 32) |
| sum | tt_nms_free_coder_218 | failed | AssertionError: output 0: max diff 18, max host value 18 |
| sum | tt_spatial_cross_attention_242 | failed | AssertionError: output 0: max diff 1.763e+04, max host value 2.015e+04 |
| sum | tt_spatial_cross_attention_243 | failed | AssertionError: output 0: max diff 1.809e+05, max host value 6 |
| to_layout | tt_nms_free_coder_76 | failed | RuntimeError: TT_FATAL @ tt_metal/impl/metal2_host_api/program_spec/validation/resource/dfb.cpp:164: tt::is_data_format_supported(dfb.data_format_metadata.value(), arch) info: DFB 'in' has data format 'UInt32' which is not supported on architecture quasar |
| to_layout | tt_resnet_1161 | failed | RuntimeError: TT_FATAL @ tt_metal/impl/dataflow_buffer/dataflow_buffer.cpp:1710: ring_bytes <= unreserved_l1_size info: DFB 0: ring size (95027200 bytes) exceeds Tensix unreserved L1 size (3860928 bytes); reduce capacity, stride, or entry_size |
| to_layout | tt_spatial_cross_attention_323 | failed | killed the process: [356900623] ERROR: UnimplementedFunctionality: check_unpack_formats: in_fmt=8 out_fmt=8 to_dest_like=0 |
| to_layout | tt_spatial_cross_attention_368 | failed | RuntimeError: TT_FATAL @ tt_metal/impl/metal2_host_api/program_spec/validation/resource/dfb.cpp:164: tt::is_data_format_supported(dfb.data_format_metadata.value(), arch) info: DFB 'in' has data format 'UInt32' which is not supported on architecture quasar |
| to_layout | tt_spatial_cross_attention_47 | failed | RuntimeError: TT_FATAL @ tt_metal/impl/metal2_host_api/program_spec/validation/resource/dfb.cpp:164: tt::is_data_format_supported(dfb.data_format_metadata.value(), arch) info: DFB 'in' has data format 'UInt32' which is not supported on architecture quasar |
| to_layout | tt_spatial_cross_attention_47_2 | failed | RuntimeError: TT_FATAL @ tt_metal/impl/metal2_host_api/program_spec/validation/resource/dfb.cpp:164: tt::is_data_format_supported(dfb.data_format_metadata.value(), arch) info: DFB 'in' has data format 'UInt32' which is not supported on architecture quasar |
| typecast | tt_nms_free_coder_190 | failed | RuntimeError: TT_FATAL @ tt_metal/impl/kernels/kernel.hpp:673: MetalContext::instance(context_id_).get_cluster().arch() != ARCH::QUASAR info: DataMovementKernel is not supported on Quasar. Use QuasarDataMovementKernel instead. |
| typecast | tt_nms_free_coder_191 | failed | RuntimeError: TT_FATAL @ tt_metal/impl/kernels/kernel.hpp:673: MetalContext::instance(context_id_).get_cluster().arch() != ARCH::QUASAR info: DataMovementKernel is not supported on Quasar. Use QuasarDataMovementKernel instead. |
| typecast | tt_nms_free_coder_234 | failed | RuntimeError: TT_FATAL @ tt_metal/impl/kernels/kernel.hpp:673: MetalContext::instance(context_id_).get_cluster().arch() != ARCH::QUASAR info: DataMovementKernel is not supported on Quasar. Use QuasarDataMovementKernel instead. |
| typecast | tt_nms_free_coder_282 | failed | RuntimeError: TT_FATAL @ tt_metal/impl/kernels/kernel.hpp:673: MetalContext::instance(context_id_).get_cluster().arch() != ARCH::QUASAR info: DataMovementKernel is not supported on Quasar. Use QuasarDataMovementKernel instead. |
| typecast | tt_nms_free_coder_292 | failed | RuntimeError: TT_FATAL @ tt_metal/impl/kernels/kernel.hpp:673: MetalContext::instance(context_id_).get_cluster().arch() != ARCH::QUASAR info: DataMovementKernel is not supported on Quasar. Use QuasarDataMovementKernel instead. |
| typecast | tt_nms_free_coder_293 | failed | RuntimeError: TT_FATAL @ tt_metal/impl/kernels/kernel.hpp:673: MetalContext::instance(context_id_).get_cluster().arch() != ARCH::QUASAR info: DataMovementKernel is not supported on Quasar. Use QuasarDataMovementKernel instead. |
| typecast | tt_nms_free_coder_83 | failed | RuntimeError: TT_FATAL @ tt_metal/impl/kernels/kernel.hpp:673: MetalContext::instance(context_id_).get_cluster().arch() != ARCH::QUASAR info: DataMovementKernel is not supported on Quasar. Use QuasarDataMovementKernel instead. |
| typecast | tt_nms_free_coder_83_2 | failed | RuntimeError: TT_FATAL @ tt_metal/impl/kernels/kernel.hpp:673: MetalContext::instance(context_id_).get_cluster().arch() != ARCH::QUASAR info: DataMovementKernel is not supported on Quasar. Use QuasarDataMovementKernel instead. |
| typecast | tt_nms_free_coder_85 | failed | RuntimeError: TT_FATAL @ tt_metal/impl/kernels/kernel.hpp:673: MetalContext::instance(context_id_).get_cluster().arch() != ARCH::QUASAR info: DataMovementKernel is not supported on Quasar. Use QuasarDataMovementKernel instead. |
| typecast | tt_nms_free_coder_85_2 | failed | RuntimeError: TT_FATAL @ tt_metal/impl/kernels/kernel.hpp:673: MetalContext::instance(context_id_).get_cluster().arch() != ARCH::QUASAR info: DataMovementKernel is not supported on Quasar. Use QuasarDataMovementKernel instead. |
| typecast | tt_nms_free_coder_89 | failed | RuntimeError: TT_FATAL @ tt_metal/impl/kernels/kernel.hpp:673: MetalContext::instance(context_id_).get_cluster().arch() != ARCH::QUASAR info: DataMovementKernel is not supported on Quasar. Use QuasarDataMovementKernel instead. |
| typecast | tt_point_sampling_3d_2d_240 | failed | RuntimeError: TT_FATAL @ tt_metal/impl/kernels/kernel.hpp:673: MetalContext::instance(context_id_).get_cluster().arch() != ARCH::QUASAR info: DataMovementKernel is not supported on Quasar. Use QuasarDataMovementKernel instead. |
| typecast | tt_spatial_cross_attention_240 | failed | RuntimeError: TT_FATAL @ tt_metal/impl/kernels/kernel.hpp:673: MetalContext::instance(context_id_).get_cluster().arch() != ARCH::QUASAR info: DataMovementKernel is not supported on Quasar. Use QuasarDataMovementKernel instead. |
| typecast | tt_spatial_cross_attention_321 | failed | RuntimeError: TT_FATAL @ tt_metal/impl/kernels/kernel.hpp:673: MetalContext::instance(context_id_).get_cluster().arch() != ARCH::QUASAR info: DataMovementKernel is not supported on Quasar. Use QuasarDataMovementKernel instead. |
| typecast | tt_spatial_cross_attention_323 | failed | RuntimeError: TT_FATAL @ tt_metal/impl/kernels/kernel.hpp:673: MetalContext::instance(context_id_).get_cluster().arch() != ARCH::QUASAR info: DataMovementKernel is not supported on Quasar. Use QuasarDataMovementKernel instead. |
| typecast | tt_spatial_cross_attention_367 | failed | RuntimeError: TT_FATAL @ tt_metal/impl/kernels/kernel.hpp:673: MetalContext::instance(context_id_).get_cluster().arch() != ARCH::QUASAR info: DataMovementKernel is not supported on Quasar. Use QuasarDataMovementKernel instead. |
| typecast | tt_spatial_cross_attention_47 | failed | RuntimeError: TT_FATAL @ tt_metal/impl/kernels/kernel.hpp:673: MetalContext::instance(context_id_).get_cluster().arch() != ARCH::QUASAR info: DataMovementKernel is not supported on Quasar. Use QuasarDataMovementKernel instead. |
| typecast | tt_spatial_cross_attention_47_2 | failed | RuntimeError: TT_FATAL @ tt_metal/impl/kernels/kernel.hpp:673: MetalContext::instance(context_id_).get_cluster().arch() != ARCH::QUASAR info: DataMovementKernel is not supported on Quasar. Use QuasarDataMovementKernel instead. |
| untilize_and_split_heads | tt_ms_deformable_attention_240 | failed | RuntimeError: TT_FATAL @ ttnn/cpp/ttnn/operations/experimental/untilize_and_split_heads/device/untilize_and_split_heads_device_operation.cpp:20: in.device()->arch() != tt::ARCH::QUASAR info: untilize_and_split_heads is not supported on Quasar |
| untilize_and_split_heads | tt_ms_deformable_attention_240_2 | failed | RuntimeError: TT_FATAL @ ttnn/cpp/ttnn/operations/experimental/untilize_and_split_heads/device/untilize_and_split_heads_device_operation.cpp:20: in.device()->arch() != tt::ARCH::QUASAR info: untilize_and_split_heads is not supported on Quasar |
| untilize_and_split_heads | tt_temporal_self_attention_218 | failed | RuntimeError: TT_FATAL @ ttnn/cpp/ttnn/operations/experimental/untilize_and_split_heads/device/untilize_and_split_heads_device_operation.cpp:20: in.device()->arch() != tt::ARCH::QUASAR info: untilize_and_split_heads is not supported on Quasar |
| where | tt_head_106 | failed | killed the process: [47673560] ERROR: UnsupportedFunctionality: tile_rd_bytes: tile=T1 addr=0x451640 size=64 |
| where | tt_nms_free_coder_307 | failed | killed the process: [7449] ERROR: UnsupportedFunctionality: sfpu_dest_mode: fmt=255 |
| where | tt_spatial_cross_attention_320 | xfail | ttnn.experimental.quasar binary op WHERE_TTS is not supported for a DataType::FLOAT32 Layout::TILE, b DataType::FLOAT32 Layout::TILE, broadcast NONE |
| where | tt_spatial_cross_attention_360 | xfail | ttnn.experimental.quasar binary op WHERE_TTS is not supported for a DataType::FLOAT32 Layout::TILE, b DataType::FLOAT32 Layout::TILE, broadcast NONE |
