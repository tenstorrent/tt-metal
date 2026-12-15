# BEVFormer Quasar per-op tests on ttsim

All 483 cases: 438 passed, 9 xfail, 36 failed, 0 skipped, 0 not run.
Last run: 2026-12-15, commit fac4c684b51 + uncommitted changes in quasar/, ttsim 5d9074a6 (libttsim.so built 2026-12-14 09:16 UTC), grid end 3,2, all 483 cases, in 24 `-k` parts run side by side; `tt_common_645_5` with `OP_TESTS_CASE_TIMEOUT=3000`.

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
| [ttnn.experimental.quasar.add](test_add.py) | 27 | 3 |  |  |  |
| [ttnn.experimental.quasar.atan2](test_atan2.py) | 1 |  |  |  |  |
| [ttnn.clamp](test_clamp.py) | 2 |  |  |  |  |
| [ttnn.concat](test_concat.py) | 12 |  | 2 |  |  |
| [ttnn.transformer.concatenate_heads](test_concatenate_heads.py) | 1 |  |  |  |  |
| [ttnn.experimental.quasar.conv2d](test_conv2d.py) | 9 |  |  |  |  |
| [ttnn.cumsum](test_cumsum.py) | 1 |  | 1 |  |  |
| [ttnn.experimental.quasar.div](test_div.py) | 2 | 1 |  |  |  |
| [ttnn.experimental.quasar.divide](test_divide.py) | 1 |  |  |  |  |
| [ttnn.embedding](test_embedding.py) | 6 |  |  |  |  |
| [ttnn.experimental.quasar.eq](test_eq.py) | 2 | 1 |  |  |  |
| [ttnn.exp](test_exp.py) | 1 |  |  |  |  |
| [ttnn.fill](test_fill.py) |  |  | 2 |  |  |
| [ttnn.fill_implicit_tile_padding](test_fill_implicit_tile_padding.py) | 2 |  |  |  |  |
| [ttnn.experimental.fused_msda_from_offsets](test_fused_msda_from_offsets.py) |  |  | 4 |  |  |
| [ttnn.experimental.quasar.ge](test_ge.py) | 4 |  |  |  |  |
| [ttnn.experimental.quasar.gt](test_gt.py) | 4 | 1 |  |  |  |
| [ttnn.layer_norm](test_layer_norm.py) | 4 |  |  |  |  |
| [ttnn.experimental.quasar.le](test_le.py) | 2 |  |  |  |  |
| [ttnn.experimental.quasar.linear](test_linear.py) | 35 |  | 4 |  |  |
| [ttnn.experimental.quasar.logical_and](test_logical_and.py) | 3 |  |  |  |  |
| [ttnn.logit](test_logit.py) |  |  | 1 |  |  |
| [ttnn.experimental.quasar.lt](test_lt.py) | 1 |  |  |  |  |
| [ttnn.experimental.quasar.matmul](test_matmul.py) | 2 |  |  |  |  |
| [ttnn.max](test_max.py) | 1 |  |  |  |  |
| [ttnn.experimental.quasar.max_pool2d](test_max_pool2d.py) | 1 |  |  |  |  |
| [ttnn.experimental.quasar.maximum](test_maximum.py) | 1 |  |  |  |  |
| [ttnn.experimental.modulated_deform_conv2d](test_modulated_deform_conv2d.py) |  |  | 2 |  |  |
| [ttnn.experimental.quasar.multiply](test_multiply.py) | 13 |  |  |  |  |
| [ttnn.experimental.quasar.pad](test_pad.py) | 5 |  | 1 |  |  |
| [ttnn.relu](test_relu.py) | 1 |  |  |  |  |
| [ttnn.experimental.quasar.remainder](test_remainder.py) |  | 1 |  |  |  |
| [ttnn.experimental.quasar.reshape](test_reshape.py) | 78 |  | 1 |  |  |
| [ttnn.experimental.quasar.transformer.scaled_dot_product_attention](test_scaled_dot_product_attention.py) | 1 |  |  |  |  |
| [ttnn.scatter](test_scatter.py) | 3 |  |  |  |  |
| [ttnn.sigmoid](test_sigmoid.py) | 2 |  |  |  |  |
| [ttnn.experimental.quasar.slice](test_slice.py) | 21 |  |  |  |  |
| [ttnn.experimental.quasar.slice_write](test_slice_write.py) | 1 |  |  |  |  |
| [ttnn.experimental.quasar.softmax](test_softmax.py) | 3 |  |  |  |  |
| [ttnn.transformer.split_query_key_value_and_split_heads](test_split_query_key_value_and_split_heads.py) | 1 |  |  |  |  |
| [ttnn.experimental.quasar.subtract](test_subtract.py) | 8 |  |  |  |  |
| [ttnn.sum](test_sum.py) | 7 |  |  |  |  |
| [ttnn.experimental.quasar.to_device](test_to_device.py) | 35 |  |  |  |  |
| [ttnn.experimental.quasar.to_layout](test_to_layout.py) | 69 |  | 6 |  |  |
| [ttnn.experimental.quasar.to_memory_config](test_to_memory_config.py) | 34 |  |  |  |  |
| [ttnn.topk](test_topk.py) | 1 |  |  |  |  |
| [ttnn.experimental.quasar.transpose](test_transpose.py) | 4 |  |  |  |  |
| [ttnn.typecast](test_typecast.py) | 11 |  | 7 |  |  |
| [ttnn.unsqueeze](test_unsqueeze.py) | 5 |  |  |  |  |
| [ttnn.experimental.untilize_and_split_heads](test_untilize_and_split_heads.py) |  |  | 3 |  |  |
| [ttnn.experimental.quasar.upsample](test_upsample.py) | 2 |  |  |  |  |
| [ttnn.experimental.quasar.where](test_where.py) |  | 2 | 2 |  |  |
| [ttnn.zeros](test_zeros.py) | 7 |  |  |  |  |

## Triage

The causes of the failed, xfail and not run cases, one row each, with the cases it covers. Area is where the cause lies, and so who fixes it: ttsim, ttnn op, LLK, tt-metal runtime, port; from [triage.json](triage.json), untriaged where no entry matches, suspected where an entry is not verified ([README, Triage](README.md#triage)).

| # | area | cases | ops | cause and fix |
|---|---|---|---|---|
| 1 | ttnn op | 8 | add, div, eq, gt, where | The native Quasar binary factory's gate does not admit row-major, int32, a ROW_A_COL_B broadcast, or where with a scalar unless its condition and value are bf16 (binary_ng_device_operation.cpp select_program_factory). Fix: Extend the native factory and its gate to these layouts, dtypes and broadcasts. |
| 2 | ttnn op | 4 | fused_msda_from_offsets | fused_msda refuses Quasar in its validation (fused_msda_device_operation.cpp:80). Fix: Port the op's program factory to Quasar dataflow buffers. |
| 3 | ttnn op | 4 | linear | With a 2D multicast program config (MatmulMultiCoreReuseMultiCastProgramConfig) the Quasar linear adds the bias after the matmul, through the Quasar binary add (matmul.cpp get_post_process_bias: only the 1D and DRAM-sharded configs fuse it), but leaves the config's fused activation in the matmul kernel; only a MatmulUnifiedProgramConfig's activation moves after the bias (matmul.cpp activations_after_op). So the output is relu(x @ w) + b, not relu(x @ w + b). Cases with large sums pass because the bias rarely flips a sign there. Fix: Move a 2D multicast config's fused activation after the post-processed bias add, as the unified config's, in the Quasar matmul.cpp. |
| 4 | ttnn op | 3 | untilize_and_split_heads | untilize_and_split_heads refuses Quasar in its validation (device_operation.cpp:20). Fix: Port the op's program factory to Quasar dataflow buffers. |
| 5 | ttnn op | 2 | modulated_deform_conv2d | modulated_deform_conv2d refuses Quasar in its validation (modulated_deform_conv2d device_operation.cpp:58). Fix: Port the op's program factory to Quasar dataflow buffers. |
| 6 | ttnn op | 1 | pad | pad's writer both produces and consumes cb_pad; Quasar (gen2) dataflow buffers forbid a data-movement self-loop (dfb.cpp:678). Fix: Hold the pad value in a scratchpad, not a self-looped dataflow buffer, in pad's program factory. |
| 7 | ttnn op | 1 | remainder | The fork binds remainder's scalar as a float (binary/binary_nanobind.cpp:1774, BinaryOpTensorScalarFn), and the unary path refuses a float divisor for a uint32 input (unary_op_utils.cpp:438). Fix: Bind an integer scalar overload for remainder in the fork. |
| 8 | ttnn op | 1 | to_layout | to_layout sizes one dataflow buffer ring for the whole tensor: 95 MB against 3.86 MB of free L1 (dataflow_buffer.cpp:1710). Fix: Bound the ring to a block that fits L1 in the tilize program factory. |
| 9 | ttnn op (suspected) | 4 | concat, cumsum, reshape | A kernel posts more tiles to a dataflow buffer than the buffer holds (ttsim src/tensix.cpp tile_counter_write_local); hardware would overwrite unread tiles. Seen only at base's shapes. Fix: Size the dataflow buffer or the posted block so a post never exceeds the capacity, in the op's program factory. |
| 10 | LLK | 6 | typecast | The Quasar SFPU typecast has no uint32/uint16 store mode, so the op refuses a uint32 output (typecast_device_op.cpp:129). Its consumers here take only uint32: embedding / row gather indexes, scatter and the MSDA valid counts. Fix: Add a uint32 store mode to the Quasar typecast LLK (ckernel_sfpu_typecast.h), then lift the op's check. |
| 11 | LLK (suspected) | 2 | where | The SFPU runs with Dest's format unset (DataFormat::Invalid, 255): no init programmed the format for this integer path (ttsim tensix.cpp sfpu_dest_mode). Fix: Program Dest's format in the SFPU init for the op's integer format. |
| 12 | LLK (suspected) | 1 | to_layout | An int32 (DataFormat 8) tilize unpacks into SrcA, which cannot hold int32 (ttsim src/tensix.cpp check_unpack_formats), although the tilize program factories ask for UnpackToDest on Quasar for an int32 input (tilize_multi_core_*_program_factory.cpp). Fix: Make the Quasar tilize unpack honour UnpackToDest for int32. |
| 13 | LLK (suspected) | 1 | logit | The logit kernel (unary/device/kernels/compute/logit_kernel.cpp) gives -inf for every input, log(0): x / (1 - x) comes out 0. clamp and log alone are right, so the fault is in the chain's middle: the second copy of the tmp0 tile into Dest 1, or the SFPU binary divide of Dest 1 by Dest 0. Fix: Run copy_tile to Dest 1 and the SFPU binary divide on Dest 1 / Dest 0 alone on Quasar to find which one zeroes the quotient, and fix that LLK. |
| 14 | tt-metal runtime | 7 | fill, to_layout, typecast | is_supported_quasar (tt_metal/common/tt_backend_api_types.cpp) leaves UInt32 out, so any dataflow buffer of a uint32 tensor fails validation (dfb.cpp:164): the FPU has no UInt32, and the format stays off until FPU ops can refuse it while SFPU and data-movement ops accept it. Fix: Allow UInt32 for data-movement and SFPU dataflow buffers and refuse it per FPU op. |

## Cases

Failed, xfail and not run cases. The case links to its pytest.param, the call site to the model line it records; why is the device error or the mismatch; # is the cause's row in Triage.

| op | case | call site | result | why | area | # |
|---|---|---|---|---|---|---|
| ttnn.concat | [tt_resnet_1147](test_concat.py#L21) | [tt_resnet.py:1147](../../tt/tt_resnet.py#L1147) | failed | killed the process: [2462653] ERROR: UnsupportedFunctionality: tile_counter_write_local: post: tile counter overflowed capacity | ttnn op (suspected) | 9 |
| ttnn.concat | [tt_temporal_self_attention_45](test_concat.py#L734) | [tt_temporal_self_attention.py:45](../../tt/tt_temporal_self_attention.py#L45) | failed | killed the process: [4549078] ERROR: UnsupportedFunctionality: tile_counter_write_local: post: tile counter overflowed capacity | ttnn op (suspected) | 9 |
| ttnn.cumsum | [tt_spatial_cross_attention_319](test_cumsum.py#L21) | [tt_spatial_cross_attention.py:319](../../tt/tt_spatial_cross_attention.py#L319) | failed | killed the process: [56393737] ERROR: UnsupportedFunctionality: tile_counter_write_local: post: tile counter overflowed capacity | ttnn op (suspected) | 9 |
| ttnn.experimental.fused_msda_from_offsets | [tt_ms_deformable_attention_252](test_fused_msda_from_offsets.py#L21) | [tt_ms_deformable_attention.py:252](../../tt/tt_ms_deformable_attention.py#L252) | failed | RuntimeError: TT_FATAL @ ttnn/cpp/ttnn/operations/experimental/fused_msda/device/fused_msda_device_operation.cpp:80: value.device()->arch() != tt::ARCH::QUASAR info: fused_msda is not supported on Quasar | ttnn op | 2 |
| ttnn.experimental.fused_msda_from_offsets | [tt_ms_deformable_attention_252_2](test_fused_msda_from_offsets.py#L88) | [tt_ms_deformable_attention.py:252](../../tt/tt_ms_deformable_attention.py#L252) | failed | RuntimeError: TT_FATAL @ ttnn/cpp/ttnn/operations/experimental/fused_msda/device/fused_msda_device_operation.cpp:80: value.device()->arch() != tt::ARCH::QUASAR info: fused_msda is not supported on Quasar | ttnn op | 2 |
| ttnn.experimental.fused_msda_from_offsets | [tt_ms_deformable_attention_252_3](test_fused_msda_from_offsets.py#L167) | [tt_ms_deformable_attention.py:252](../../tt/tt_ms_deformable_attention.py#L252) | failed | RuntimeError: TT_FATAL @ ttnn/cpp/ttnn/operations/experimental/fused_msda/device/fused_msda_device_operation.cpp:80: value.device()->arch() != tt::ARCH::QUASAR info: fused_msda is not supported on Quasar | ttnn op | 2 |
| ttnn.experimental.fused_msda_from_offsets | [tt_ms_deformable_attention_252_4](test_fused_msda_from_offsets.py#L230) | [tt_ms_deformable_attention.py:252](../../tt/tt_ms_deformable_attention.py#L252) | failed | RuntimeError: TT_FATAL @ ttnn/cpp/ttnn/operations/experimental/fused_msda/device/fused_msda_device_operation.cpp:80: value.device()->arch() != tt::ARCH::QUASAR info: fused_msda is not supported on Quasar | ttnn op | 2 |
| ttnn.experimental.modulated_deform_conv2d | [tt_modulated_deform_conv_82](test_modulated_deform_conv2d.py#L21) | [tt_modulated_deform_conv.py:82](../../tt/tt_modulated_deform_conv.py#L82) | failed | RuntimeError: TT_FATAL @ ttnn/cpp/ttnn/operations/experimental/modulated_deform_conv2d/device/modulated_deform_conv2d_device_operation.cpp:58: args.input.device()->arch() != tt::ARCH::QUASAR info: modulated_deform_conv2d is not supported on Quasar | ttnn op | 5 |
| ttnn.experimental.modulated_deform_conv2d | [tt_modulated_deform_conv_82_2](test_modulated_deform_conv2d.py#L89) | [tt_modulated_deform_conv.py:82](../../tt/tt_modulated_deform_conv.py#L82) | failed | RuntimeError: TT_FATAL @ ttnn/cpp/ttnn/operations/experimental/modulated_deform_conv2d/device/modulated_deform_conv2d_device_operation.cpp:58: args.input.device()->arch() != tt::ARCH::QUASAR info: modulated_deform_conv2d is not supported on Quasar | ttnn op | 5 |
| ttnn.experimental.quasar.add | [tt_fpn_207](test_add.py#L202) | [tt_fpn.py:207](../../tt/tt_fpn.py#L207) | xfail | ttnn.experimental.quasar binary op ADD is not supported for a DataType::BFLOAT16 Layout::ROW_MAJOR, b DataType::BFLOAT16 Layout::ROW_MAJOR, broadcast NONE | ttnn op | 1 |
| ttnn.experimental.quasar.add | [tt_fpn_207_2](test_add.py#L231) | [tt_fpn.py:207](../../tt/tt_fpn.py#L207) | xfail | ttnn.experimental.quasar binary op ADD is not supported for a DataType::BFLOAT16 Layout::ROW_MAJOR, b DataType::BFLOAT16 Layout::ROW_MAJOR, broadcast NONE | ttnn op | 1 |
| ttnn.experimental.quasar.add | [tt_temporal_self_attention_44](test_add.py#L817) | [tt_temporal_self_attention.py:44](../../tt/tt_temporal_self_attention.py#L44) | xfail | ttnn.experimental.quasar binary op ADD is not supported for a DataType::FLOAT32 Layout::ROW_MAJOR, b DataType::FLOAT32 Layout::ROW_MAJOR, broadcast NONE | ttnn op | 1 |
| ttnn.experimental.quasar.div | [tt_nms_free_coder_292](test_div.py#L76) | [tt_nms_free_coder.py:292](../../tt/tt_nms_free_coder.py#L292) | xfail | ttnn.experimental.quasar binary op DIV_FLOOR is not supported for a DataType::INT32 Layout::ROW_MAJOR, b a scalar, broadcast NONE | ttnn op | 1 |
| ttnn.experimental.quasar.eq | [tt_nms_free_coder_232](test_eq.py#L55) | [tt_nms_free_coder.py:232](../../tt/tt_nms_free_coder.py#L232) | xfail | ttnn.experimental.quasar binary op EQ is not supported for a DataType::FLOAT32 Layout::TILE, b DataType::FLOAT32 Layout::TILE, broadcast ROW_A_COL_B | ttnn op | 1 |
| ttnn.experimental.quasar.gt | [tt_nms_free_coder_232](test_gt.py#L95) | [tt_nms_free_coder.py:232](../../tt/tt_nms_free_coder.py#L232) | xfail | ttnn.experimental.quasar binary op GT is not supported for a DataType::FLOAT32 Layout::TILE, b DataType::FLOAT32 Layout::TILE, broadcast ROW_A_COL_B | ttnn op | 1 |
| ttnn.experimental.quasar.linear | [tt_common_222](test_linear.py#L869) | [tt_common.py:222](../../tt/tt_common.py#L222) | failed | AssertionError: output 0: max diff 0.2354, max host value 1.141 | ttnn op | 3 |
| ttnn.experimental.quasar.linear | [tt_common_222_2](test_linear.py#L915) | [tt_common.py:222](../../tt/tt_common.py#L222) | failed | AssertionError: output 0: max diff 0.08838, max host value 0.6289 | ttnn op | 3 |
| ttnn.experimental.quasar.linear | [tt_common_608_12](test_linear.py#L535) | [tt_common.py:608](../../tt/tt_common.py#L608) | failed | AssertionError: output 0: max diff 0.5117, max host value 2.891 | ttnn op | 3 |
| ttnn.experimental.quasar.linear | [tt_common_608_13](test_linear.py#L677) | [tt_common.py:608](../../tt/tt_common.py#L608) | failed | AssertionError: output 0: max diff 0.4707, max host value 3.594 | ttnn op | 3 |
| ttnn.experimental.quasar.pad | [tt_nms_free_coder_201](test_pad.py#L97) | [tt_nms_free_coder.py:201](../../tt/tt_nms_free_coder.py#L201) | failed | RuntimeError: TT_FATAL @ tt_metal/impl/metal2_host_api/program_spec/validation/resource/dfb.cpp:678: !(is_gen2_arch(arch) && self_loop_kernel->is_data_movement_kernel()) info: DataflowBuffer 'cb_pad' is self-looped by data-movement kernel 'writer' (bound as both PRODUCER and CONSUMER). Self-loop ... | ttnn op | 6 |
| ttnn.experimental.quasar.remainder | [tt_nms_free_coder_290](test_remainder.py#L21) | [tt_nms_free_coder.py:290](../../tt/tt_nms_free_coder.py#L290) | xfail | Expected integer scalar divisor (uint32 or int32) | ttnn op | 7 |
| ttnn.experimental.quasar.reshape | [tt_ms_deformable_attention_531](test_reshape.py#L1350) | [tt_ms_deformable_attention.py:531](../../tt/tt_ms_deformable_attention.py#L531) | failed | killed the process: [51586177] ERROR: UnsupportedFunctionality: tile_counter_write_local: post: tile counter overflowed capacity | ttnn op (suspected) | 9 |
| ttnn.experimental.quasar.to_layout | [tt_nms_free_coder_76](test_to_layout.py#L1342) | [tt_nms_free_coder.py:238](../../tt/tt_nms_free_coder.py#L238), [tt_nms_free_coder.py:241](../../tt/tt_nms_free_coder.py#L241), [tt_nms_free_coder.py:76](../../tt/tt_nms_free_coder.py#L76) | failed | RuntimeError: TT_FATAL @ tt_metal/impl/metal2_host_api/program_spec/validation/resource/dfb.cpp:164: tt::is_data_format_supported(dfb.data_format_metadata.value(), arch) info: DFB 'in' has data format 'UInt32' which is not supported on architecture quasar | tt-metal runtime | 14 |
| ttnn.experimental.quasar.to_layout | [tt_resnet_1161](test_to_layout.py#L69) | [tt_resnet.py:1161](../../tt/tt_resnet.py#L1161) | failed | RuntimeError: TT_FATAL @ tt_metal/impl/dataflow_buffer/dataflow_buffer.cpp:1710: ring_bytes <= unreserved_l1_size info: DFB 0: ring size (95027200 bytes) exceeds Tensix unreserved L1 size (3859904 bytes); reduce capacity, stride, or entry_size | ttnn op | 8 |
| ttnn.experimental.quasar.to_layout | [tt_spatial_cross_attention_323](test_to_layout.py#L848) | [tt_spatial_cross_attention.py:323](../../tt/tt_spatial_cross_attention.py#L323) | failed | killed the process: [9731] ERROR: NonContractualBehavior: check_unpack_formats: in_fmt=8 out_fmt=8: Src holds no int32 or fp32 | LLK (suspected) | 12 |
| ttnn.experimental.quasar.to_layout | [tt_spatial_cross_attention_368](test_to_layout.py#L925) | [tt_spatial_cross_attention.py:368](../../tt/tt_spatial_cross_attention.py#L368) | failed | RuntimeError: TT_FATAL @ tt_metal/impl/metal2_host_api/program_spec/validation/resource/dfb.cpp:164: tt::is_data_format_supported(dfb.data_format_metadata.value(), arch) info: DFB 'in' has data format 'UInt32' which is not supported on architecture quasar | tt-metal runtime | 14 |
| ttnn.experimental.quasar.to_layout | [tt_spatial_cross_attention_47](test_to_layout.py#L867) | [tt_spatial_cross_attention.py:47](../../tt/tt_spatial_cross_attention.py#L47) | failed | RuntimeError: TT_FATAL @ tt_metal/impl/metal2_host_api/program_spec/validation/resource/dfb.cpp:164: tt::is_data_format_supported(dfb.data_format_metadata.value(), arch) info: DFB 'in' has data format 'UInt32' which is not supported on architecture quasar | tt-metal runtime | 14 |
| ttnn.experimental.quasar.to_layout | [tt_spatial_cross_attention_47_2](test_to_layout.py#L906) | [tt_spatial_cross_attention.py:47](../../tt/tt_spatial_cross_attention.py#L47) | failed | RuntimeError: TT_FATAL @ tt_metal/impl/metal2_host_api/program_spec/validation/resource/dfb.cpp:164: tt::is_data_format_supported(dfb.data_format_metadata.value(), arch) info: DFB 'in' has data format 'UInt32' which is not supported on architecture quasar | tt-metal runtime | 14 |
| ttnn.experimental.quasar.where | [tt_head_106](test_where.py#L65) | [tt_head.py:106](../../tt/tt_head.py#L106) | failed | killed the process: [8441] ERROR: UnsupportedFunctionality: sfpu_dest_mode: fmt=255 | LLK (suspected) | 11 |
| ttnn.experimental.quasar.where | [tt_nms_free_coder_307](test_where.py#L95) | [tt_nms_free_coder.py:307](../../tt/tt_nms_free_coder.py#L307), [tt_nms_free_coder.py:308](../../tt/tt_nms_free_coder.py#L308) | failed | killed the process: [8306] ERROR: UnsupportedFunctionality: sfpu_dest_mode: fmt=255 | LLK (suspected) | 11 |
| ttnn.experimental.quasar.where | [tt_spatial_cross_attention_320](test_where.py#L21) | [tt_spatial_cross_attention.py:320](../../tt/tt_spatial_cross_attention.py#L320) | xfail | ttnn.experimental.quasar binary op WHERE_TTS is not supported for a DataType::FLOAT32 Layout::TILE, b DataType::FLOAT32 Layout::TILE, broadcast NONE | ttnn op | 1 |
| ttnn.experimental.quasar.where | [tt_spatial_cross_attention_360](test_where.py#L43) | [tt_spatial_cross_attention.py:360](../../tt/tt_spatial_cross_attention.py#L360) | xfail | ttnn.experimental.quasar binary op WHERE_TTS is not supported for a DataType::FLOAT32 Layout::TILE, b DataType::FLOAT32 Layout::TILE, broadcast NONE | ttnn op | 1 |
| ttnn.experimental.untilize_and_split_heads | [tt_ms_deformable_attention_241](test_untilize_and_split_heads.py#L41) | [tt_ms_deformable_attention.py:241](../../tt/tt_ms_deformable_attention.py#L241) | failed | RuntimeError: TT_FATAL @ ttnn/cpp/ttnn/operations/experimental/untilize_and_split_heads/device/untilize_and_split_heads_device_operation.cpp:20: in.device()->arch() != tt::ARCH::QUASAR info: untilize_and_split_heads is not supported on Quasar | ttnn op | 4 |
| ttnn.experimental.untilize_and_split_heads | [tt_ms_deformable_attention_241_2](test_untilize_and_split_heads.py#L61) | [tt_ms_deformable_attention.py:241](../../tt/tt_ms_deformable_attention.py#L241) | failed | RuntimeError: TT_FATAL @ ttnn/cpp/ttnn/operations/experimental/untilize_and_split_heads/device/untilize_and_split_heads_device_operation.cpp:20: in.device()->arch() != tt::ARCH::QUASAR info: untilize_and_split_heads is not supported on Quasar | ttnn op | 4 |
| ttnn.experimental.untilize_and_split_heads | [tt_temporal_self_attention_218](test_untilize_and_split_heads.py#L21) | [tt_temporal_self_attention.py:218](../../tt/tt_temporal_self_attention.py#L218) | failed | RuntimeError: TT_FATAL @ ttnn/cpp/ttnn/operations/experimental/untilize_and_split_heads/device/untilize_and_split_heads_device_operation.cpp:20: in.device()->arch() != tt::ARCH::QUASAR info: untilize_and_split_heads is not supported on Quasar | ttnn op | 4 |
| ttnn.fill | [tt_ms_deformable_attention_128](test_fill.py#L21) | [tt_ms_deformable_attention.py:128](../../tt/tt_ms_deformable_attention.py#L128) | failed | RuntimeError: TT_FATAL @ tt_metal/impl/metal2_host_api/program_spec/validation/resource/dfb.cpp:164: tt::is_data_format_supported(dfb.data_format_metadata.value(), arch) info: DFB 'in' has data format 'UInt32' which is not supported on architecture quasar | tt-metal runtime | 14 |
| ttnn.fill | [tt_ms_deformable_attention_128_2](test_fill.py#L36) | [tt_ms_deformable_attention.py:128](../../tt/tt_ms_deformable_attention.py#L128) | failed | RuntimeError: TT_FATAL @ tt_metal/impl/metal2_host_api/program_spec/validation/resource/dfb.cpp:164: tt::is_data_format_supported(dfb.data_format_metadata.value(), arch) info: DFB 'in' has data format 'UInt32' which is not supported on architecture quasar | tt-metal runtime | 14 |
| ttnn.logit | [tt_decoder_173](test_logit.py#L21) | [tt_decoder.py:173](../../tt/tt_decoder.py#L173) | failed | AssertionError: output 0: inf/nan host 0/0 device 2700/0 | LLK (suspected) | 13 |
| ttnn.typecast | [tt_nms_free_coder_234](test_typecast.py#L252) | [tt_nms_free_coder.py:234](../../tt/tt_nms_free_coder.py#L234) | failed | RuntimeError: TT_FATAL @ ttnn/cpp/ttnn/operations/copy/typecast/device/typecast_device_op.cpp:129: !(input_tensor.device()->arch() == tt::ARCH::QUASAR && (args.output_dtype == DataType::UINT32 \|\| args.output_dtype == DataType::UINT16)) info: Typecast to DataType::UINT32 is not supported on Quas... | LLK | 10 |
| ttnn.typecast | [tt_nms_free_coder_282](test_typecast.py#L173) | [tt_nms_free_coder.py:282](../../tt/tt_nms_free_coder.py#L282) | failed | RuntimeError: TT_FATAL @ ttnn/cpp/ttnn/operations/copy/typecast/device/typecast_device_op.cpp:129: !(input_tensor.device()->arch() == tt::ARCH::QUASAR && (args.output_dtype == DataType::UINT32 \|\| args.output_dtype == DataType::UINT16)) info: Typecast to DataType::UINT32 is not supported on Quas... | LLK | 10 |
| ttnn.typecast | [tt_nms_free_coder_292](test_typecast.py#L273) | [tt_nms_free_coder.py:292](../../tt/tt_nms_free_coder.py#L292) | failed | RuntimeError: TT_FATAL @ tt_metal/impl/metal2_host_api/program_spec/validation/resource/dfb.cpp:164: tt::is_data_format_supported(dfb.data_format_metadata.value(), arch) info: DFB 'in' has data format 'UInt32' which is not supported on architecture quasar | tt-metal runtime | 14 |
| ttnn.typecast | [tt_nms_free_coder_293](test_typecast.py#L292) | [tt_nms_free_coder.py:293](../../tt/tt_nms_free_coder.py#L293) | failed | RuntimeError: TT_FATAL @ ttnn/cpp/ttnn/operations/copy/typecast/device/typecast_device_op.cpp:129: !(input_tensor.device()->arch() == tt::ARCH::QUASAR && (args.output_dtype == DataType::UINT32 \|\| args.output_dtype == DataType::UINT16)) info: Typecast to DataType::UINT32 is not supported on Quas... | LLK | 10 |
| ttnn.typecast | [tt_spatial_cross_attention_367](test_typecast.py#L125) | [tt_spatial_cross_attention.py:367](../../tt/tt_spatial_cross_attention.py#L367) | failed | RuntimeError: TT_FATAL @ ttnn/cpp/ttnn/operations/copy/typecast/device/typecast_device_op.cpp:129: !(input_tensor.device()->arch() == tt::ARCH::QUASAR && (args.output_dtype == DataType::UINT32 \|\| args.output_dtype == DataType::UINT16)) info: Typecast to DataType::UINT32 is not supported on Quas... | LLK | 10 |
| ttnn.typecast | [tt_spatial_cross_attention_47](test_typecast.py#L83) | [tt_spatial_cross_attention.py:47](../../tt/tt_spatial_cross_attention.py#L47) | failed | RuntimeError: TT_FATAL @ ttnn/cpp/ttnn/operations/copy/typecast/device/typecast_device_op.cpp:129: !(input_tensor.device()->arch() == tt::ARCH::QUASAR && (args.output_dtype == DataType::UINT32 \|\| args.output_dtype == DataType::UINT16)) info: Typecast to DataType::UINT32 is not supported on Quas... | LLK | 10 |
| ttnn.typecast | [tt_spatial_cross_attention_47_2](test_typecast.py#L104) | [tt_spatial_cross_attention.py:47](../../tt/tt_spatial_cross_attention.py#L47) | failed | RuntimeError: TT_FATAL @ ttnn/cpp/ttnn/operations/copy/typecast/device/typecast_device_op.cpp:129: !(input_tensor.device()->arch() == tt::ARCH::QUASAR && (args.output_dtype == DataType::UINT32 \|\| args.output_dtype == DataType::UINT16)) info: Typecast to DataType::UINT32 is not supported on Quas... | LLK | 10 |
