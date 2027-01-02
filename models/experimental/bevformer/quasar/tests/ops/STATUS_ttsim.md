# BEVFormer Quasar per-op tests on ttsim

All 498 cases: 463 passed, 12 xfail, 23 failed, 0 skipped, 0 not run.
Last run: 2026-12-28, commit 667cabaaaa6 + uncommitted changes in quasar/, ttsim e21a50a6 (libttsim.so built 2026-12-28 08:57 UTC), grid end 3,2, all 498 cases.

- passed: the device output matches the host output.
- xfail: the device op raised the error it raised in the recorded run, a known Quasar gap.
- failed: the device op raised another error, or its output differs from the host's.
- skipped: not run on the device; the generated tests skip an op, or a call whose sites are all, in `BEVFORMER_HOST_OPS`.
- not run: no result, the run was killed or crashed before the case (ttsim aborts the process on
  an unsupported feature).

Cases per op. The op is the ttnn op the cases called: the Quasar fork (`ttnn.experimental.quasar.*`) where the build has one, else mainline ttnn; two of them: the cases ran on different builds.

| op | passed | xfail | failed | skipped | not run |
|---|---|---|---|---|---|
| [ttnn.abs](test_abs.py) | 1 |  |  |  |  |
| [ttnn.experimental.quasar.add](test_add.py) | 30 |  |  |  |  |
| [ttnn.experimental.quasar.atan2](test_atan2.py) | 1 |  |  |  |  |
| [ttnn.clamp](test_clamp.py) | 2 |  |  |  |  |
| [ttnn.concat](test_concat.py) | 14 |  |  |  |  |
| [ttnn.transformer.concatenate_heads](test_concatenate_heads.py) | 1 |  |  |  |  |
| [ttnn.experimental.quasar.conv2d](test_conv2d.py) | 9 |  |  |  |  |
| [ttnn.cumsum](test_cumsum.py) | 2 |  |  |  |  |
| [ttnn.experimental.quasar.div](test_div.py) | 2 | 1 |  |  |  |
| [ttnn.experimental.quasar.divide](test_divide.py) | 1 |  |  |  |  |
| [ttnn.embedding](test_embedding.py) |  | 6 |  |  |  |
| [ttnn.experimental.quasar.eq](test_eq.py) | 2 | 1 |  |  |  |
| [ttnn.exp](test_exp.py) | 1 |  |  |  |  |
| [ttnn.fill](test_fill.py) | 2 |  |  |  |  |
| [ttnn.fill_implicit_tile_padding](test_fill_implicit_tile_padding.py) | 2 |  |  |  |  |
| [ttnn.experimental.fused_msda_from_offsets](test_fused_msda_from_offsets.py) |  |  | 4 |  |  |
| [ttnn.experimental.quasar.ge](test_ge.py) | 4 |  |  |  |  |
| [ttnn.experimental.quasar.gt](test_gt.py) | 4 | 1 |  |  |  |
| [ttnn.layer_norm](test_layer_norm.py) | 4 |  |  |  |  |
| [ttnn.experimental.quasar.le](test_le.py) | 2 |  |  |  |  |
| [ttnn.experimental.quasar.linear](test_linear.py) | 32 |  | 7 |  |  |
| [ttnn.experimental.quasar.logical_and](test_logical_and.py) | 3 |  |  |  |  |
| [ttnn.logit](test_logit.py) | 1 |  |  |  |  |
| [ttnn.experimental.quasar.lt](test_lt.py) | 1 |  |  |  |  |
| [ttnn.experimental.quasar.matmul](test_matmul.py) | 2 |  |  |  |  |
| [ttnn.max](test_max.py) | 1 |  |  |  |  |
| [ttnn.experimental.quasar.max_pool2d](test_max_pool2d.py) | 1 |  |  |  |  |
| [ttnn.experimental.quasar.maximum](test_maximum.py) | 1 |  |  |  |  |
| [ttnn.experimental.modulated_deform_conv2d](test_modulated_deform_conv2d.py) |  |  | 2 |  |  |
| [ttnn.experimental.quasar.multiply](test_multiply.py) | 13 |  |  |  |  |
| [ttnn.experimental.quasar.pad](test_pad.py) | 6 |  |  |  |  |
| [ttnn.relu](test_relu.py) | 1 |  |  |  |  |
| [ttnn.experimental.quasar.remainder](test_remainder.py) |  | 1 |  |  |  |
| [ttnn.experimental.quasar.reshape](test_reshape.py) | 79 |  |  |  |  |
| [ttnn.experimental.quasar.transformer.scaled_dot_product_attention](test_scaled_dot_product_attention.py) |  |  | 1 |  |  |
| [ttnn.scatter](test_scatter.py) | 3 |  |  |  |  |
| [ttnn.sigmoid](test_sigmoid.py) | 1 |  | 1 |  |  |
| [ttnn.experimental.quasar.slice](test_slice.py) | 39 |  |  |  |  |
| [ttnn.experimental.quasar.slice_write](test_slice_write.py) | 1 |  |  |  |  |
| [ttnn.experimental.quasar.softmax](test_softmax.py) | 3 |  |  |  |  |
| [ttnn.transformer.split_query_key_value_and_split_heads](test_split_query_key_value_and_split_heads.py) | 1 |  |  |  |  |
| [ttnn.squeeze](test_squeeze.py) | 2 |  |  |  |  |
| [ttnn.experimental.quasar.subtract](test_subtract.py) | 8 |  |  |  |  |
| [ttnn.sum](test_sum.py) | 7 |  | 1 |  |  |
| [ttnn.experimental.quasar.to_device](test_to_device.py) | 35 |  |  |  |  |
| [ttnn.experimental.quasar.to_layout](test_to_layout.py) | 74 |  | 1 |  |  |
| [ttnn.experimental.quasar.to_memory_config](test_to_memory_config.py) | 32 |  |  |  |  |
| [ttnn.topk](test_topk.py) | 1 |  |  |  |  |
| [ttnn.experimental.quasar.transpose](test_transpose.py) | 4 |  |  |  |  |
| [ttnn.typecast](test_typecast.py) | 15 |  | 1 |  |  |
| [ttnn.unsqueeze](test_unsqueeze.py) | 5 |  |  |  |  |
| [ttnn.experimental.untilize_and_split_heads](test_untilize_and_split_heads.py) |  |  | 3 |  |  |
| [ttnn.experimental.quasar.upsample](test_upsample.py) | 2 |  |  |  |  |
| [ttnn.experimental.quasar.where](test_where.py) |  | 2 | 2 |  |  |
| [ttnn.zeros](test_zeros.py) | 5 |  |  |  |  |

## Triage

The causes of the failed, xfail and not run cases, one row each, with the cases it covers. Area is where the cause lies, and so who fixes it: ttsim, ttnn op, LLK, tt-metal runtime, port; from [triage.json](triage.json), untriaged where no entry matches, suspected where an entry is not verified ([README, Triage](README.md#triage)).

| # | area | cases | ops | cause and fix |
|---|---|---|---|---|
| 1 | ttnn op | 7 | linear | With a 2D multicast program config the Quasar linear adds the bias after the matmul (experimental/quasar/matmul/matmul.cpp:101 get_post_process_bias) but leaves the config's fused activation in the matmul kernel; only a MatmulUnifiedProgramConfig's activation moves after the bias (matmul.cpp:317-324). The output is relu(x @ w) + b, not relu(x @ w + b). Fix: Move a 2D multicast config's fused activation after the post-processed bias add, as the unified config's. |
| 2 | ttnn op | 6 | embedding | ttnn.embedding refuses int32 indices (embedding_device_operation.cpp:55). The model's indices are int32, as Quasar has no uint32. Fix: Accept INT32 indices in embedding: its readers take any index that is not bfloat16 as a 32-bit integer. |
| 3 | ttnn op | 4 | fused_msda_from_offsets | fused_msda refuses Quasar in its validation (fused_msda_device_operation.cpp:80): the op has no Quasar port. Fix: Port the op's program factory and kernels to Quasar, and accept INT32 num_valid_queries (fused_msda_device_operation.cpp:378), which Blackhole refuses. |
| 4 | ttnn op | 3 | untilize_and_split_heads | untilize_and_split_heads refuses Quasar in its validation (untilize_and_split_heads_device_operation.cpp:20): the op has no Quasar port. Fix: Port the op's program factory and kernels to Quasar. |
| 5 | ttnn op | 2 | modulated_deform_conv2d | modulated_deform_conv2d refuses Quasar in its validation (modulated_deform_conv2d_device_operation.cpp:58): the op has no Quasar port. Fix: Port the op's program factory and kernels to Quasar. |
| 6 | ttnn op | 2 | div, remainder | The gate of the native Quasar binary factory (experimental/quasar/binary_ng/device/binary_ng_device_operation.cpp, matches_quasar_native_slice) refuses DIV_FLOOR in every dtype, and REMAINDER in all but the float formats: it admits no int32 operand. Fix: Add int32 DIV_FLOOR and REMAINDER with a scalar to the native factory (SFPU int32 divide) and its gate. |
| 7 | ttnn op | 2 | eq, gt | The native factory has the ROW_A_COL_B broadcast, but its gate refuses a float32 op other than add, sub, mul, div, max and min when a is broadcast: the compares are not validated on an a that the reader fills (experimental/quasar/binary_ng/device/binary_ng_device_operation.cpp:845-850). Fix: Validate the float32 compares on a broadcast a and admit them in the gate. |
| 8 | ttnn op | 2 | where | where with a scalar runs natively only when its condition and value are bfloat16 (experimental/quasar/binary_ng/device/binary_ng_device_operation.cpp, where_with_a_scalar_ok); the model's are float32. Fix: Admit float32 where with a scalar in the native factory. |
| 9 | ttnn op | 1 | to_layout | to_layout of the (1, 1, 3, 1484800) bfloat16 image sizes one dataflow buffer for a whole row of 32 sticks: 32 x 2969600 B = 95 MB against 3.86 MB of free L1 (dataflow_buffer.cpp:1943). Fix: Tilize a wide row in width blocks that fit L1. |
| 10 | ttnn op | 1 | sum | A float32 sum on Quasar takes the FPU path, which truncates float32 to TF32 (10 mantissa bits) in SrcA: reduce_op.cpp:210-214 excludes Quasar from the accurate SFPU path, as it has no SFPU reduce LLKs. Odd whole numbers above 2048 lose their last bit, larger ones more, so a row index computed this way reads a neighbouring row. Fix: Add the SFPU reduce LLKs for Quasar and drop the arch check. Until then keep index arithmetic out of float32 sums, or run the call on the host (BEVFORMER_HOST_OPS=sum@<site>). |
| 11 | LLK (suspected) | 2 | where | The SFPU reads Dest while its format is unset (255; ttsim tensix.cpp sfpu_dest_mode). Both cases are a float32 where whose condition is broadcast by row, which the kernel loads with unary_bcast<ROW> (ternary_sfpu_row_bcast_ttt.cpp). Fix: Find which step of the float32 row unary_bcast on Quasar (bcast.h, llk_math_eltwise_unary_datacopy) leaves Dest's format unset, and program it. |
| 12 | LLK (suspected) | 1 | sigmoid | The Quasar sigmoid computes exp and recip with the SFPNONLINEAR instruction (ckernel_sfpu_sigmoid.h), an approximation: up to 0.0039 off here. PCC drops below 0.999 because the case's outputs span only 0.68 to 0.78. Fix: Decide whether float32 sigmoid needs the accurate SFPI body (_sfpu_sigmoid_, same file) on Quasar. |
| 13 | tt-metal runtime | 1 | scaled_dot_product_attention | The ELF loader refuses the sdpa math kernel (trisc1.elf, tt_elffile.cpp:1000): a HI20 relocation has no LO12 partner. tenstorrent/tt-metal#71501. Fix: Fix #71501: pair the relocations in tt_elffile.cpp, or stop the linker leaving the lone one. |
| 14 | tt-metal runtime | 1 | typecast | topk over a row of at most 65535 returns uint16 indices, and is_supported_quasar (tt_backend_api_types.cpp:97) leaves UInt16 out, so the dataflow buffer that reads them fails validation (dfb.cpp:164). Fix: Return INT32 indices from topk on Quasar, or allow UInt16 for dataflow buffers the FPU never reads. |

## Cases

Failed, xfail and not run cases. The case links to its pytest.param, the call site to the model line it records; why is the device error or the mismatch; # is the cause's row in Triage.

| op | case | call site | result | why | area | # |
|---|---|---|---|---|---|---|
| ttnn.embedding | [tt_nms_free_coder_86](test_embedding.py#L105) | [tt_nms_free_coder.py:86](../../tt/tt_nms_free_coder.py#L86) | xfail | Input must be UINT32 or BFLOAT16 | ttnn op | 2 |
| ttnn.embedding | [tt_nms_free_coder_86_2](test_embedding.py#L133) | [tt_nms_free_coder.py:86](../../tt/tt_nms_free_coder.py#L86) | xfail | Input must be UINT32 or BFLOAT16 | ttnn op | 2 |
| ttnn.embedding | [tt_perception_transformer_187](test_embedding.py#L161) | [tt_perception_transformer.py:187](../../tt/tt_perception_transformer.py#L187) | xfail | Input must be UINT32 or BFLOAT16 | ttnn op | 2 |
| ttnn.embedding | [tt_spatial_cross_attention_344](test_embedding.py#L21) | [tt_spatial_cross_attention.py:344](../../tt/tt_spatial_cross_attention.py#L344) | xfail | Input must be UINT32 or BFLOAT16 | ttnn op | 2 |
| ttnn.embedding | [tt_spatial_cross_attention_562](test_embedding.py#L49) | [tt_spatial_cross_attention.py:562](../../tt/tt_spatial_cross_attention.py#L562) | xfail | Input must be UINT32 or BFLOAT16 | ttnn op | 2 |
| ttnn.embedding | [tt_spatial_cross_attention_626](test_embedding.py#L77) | [tt_spatial_cross_attention.py:626](../../tt/tt_spatial_cross_attention.py#L626) | xfail | Input must be UINT32 or BFLOAT16 | ttnn op | 2 |
| ttnn.experimental.fused_msda_from_offsets | [tt_ms_deformable_attention_259](test_fused_msda_from_offsets.py#L21) | [tt_ms_deformable_attention.py:259](../../tt/tt_ms_deformable_attention.py#L259) | failed | RuntimeError: TT_FATAL @ ttnn/cpp/ttnn/operations/experimental/fused_msda/device/fused_msda_device_operation.cpp:80: value.device()->arch() != tt::ARCH::QUASAR info: fused_msda is not supported on Quasar | ttnn op | 3 |
| ttnn.experimental.fused_msda_from_offsets | [tt_ms_deformable_attention_259_2](test_fused_msda_from_offsets.py#L88) | [tt_ms_deformable_attention.py:259](../../tt/tt_ms_deformable_attention.py#L259) | failed | RuntimeError: TT_FATAL @ ttnn/cpp/ttnn/operations/experimental/fused_msda/device/fused_msda_device_operation.cpp:80: value.device()->arch() != tt::ARCH::QUASAR info: fused_msda is not supported on Quasar | ttnn op | 3 |
| ttnn.experimental.fused_msda_from_offsets | [tt_ms_deformable_attention_259_3](test_fused_msda_from_offsets.py#L167) | [tt_ms_deformable_attention.py:259](../../tt/tt_ms_deformable_attention.py#L259) | failed | RuntimeError: TT_FATAL @ ttnn/cpp/ttnn/operations/experimental/fused_msda/device/fused_msda_device_operation.cpp:80: value.device()->arch() != tt::ARCH::QUASAR info: fused_msda is not supported on Quasar | ttnn op | 3 |
| ttnn.experimental.fused_msda_from_offsets | [tt_ms_deformable_attention_259_4](test_fused_msda_from_offsets.py#L230) | [tt_ms_deformable_attention.py:259](../../tt/tt_ms_deformable_attention.py#L259) | failed | RuntimeError: TT_FATAL @ ttnn/cpp/ttnn/operations/experimental/fused_msda/device/fused_msda_device_operation.cpp:80: value.device()->arch() != tt::ARCH::QUASAR info: fused_msda is not supported on Quasar | ttnn op | 3 |
| ttnn.experimental.modulated_deform_conv2d | [tt_modulated_deform_conv_82](test_modulated_deform_conv2d.py#L21) | [tt_modulated_deform_conv.py:82](../../tt/tt_modulated_deform_conv.py#L82) | failed | RuntimeError: TT_FATAL @ ttnn/cpp/ttnn/operations/experimental/modulated_deform_conv2d/device/modulated_deform_conv2d_device_operation.cpp:58: args.input.device()->arch() != tt::ARCH::QUASAR info: modulated_deform_conv2d is not supported on Quasar | ttnn op | 5 |
| ttnn.experimental.modulated_deform_conv2d | [tt_modulated_deform_conv_82_2](test_modulated_deform_conv2d.py#L89) | [tt_modulated_deform_conv.py:82](../../tt/tt_modulated_deform_conv.py#L82) | failed | RuntimeError: TT_FATAL @ ttnn/cpp/ttnn/operations/experimental/modulated_deform_conv2d/device/modulated_deform_conv2d_device_operation.cpp:58: args.input.device()->arch() != tt::ARCH::QUASAR info: modulated_deform_conv2d is not supported on Quasar | ttnn op | 5 |
| ttnn.experimental.quasar.div | [tt_nms_free_coder_291](test_div.py#L76) | [tt_nms_free_coder.py:291](../../tt/tt_nms_free_coder.py#L291) | xfail | ttnn.experimental.quasar binary op DIV_FLOOR is not supported for a DataType::INT32 Layout::TILE, b a scalar, broadcast NONE | ttnn op | 6 |
| ttnn.experimental.quasar.eq | [tt_nms_free_coder_232](test_eq.py#L55) | [tt_nms_free_coder.py:232](../../tt/tt_nms_free_coder.py#L232) | xfail | ttnn.experimental.quasar binary op EQ is not supported for a DataType::FLOAT32 Layout::TILE, b DataType::FLOAT32 Layout::TILE, broadcast ROW_A_COL_B | ttnn op | 7 |
| ttnn.experimental.quasar.gt | [tt_nms_free_coder_232](test_gt.py#L95) | [tt_nms_free_coder.py:232](../../tt/tt_nms_free_coder.py#L232) | xfail | ttnn.experimental.quasar binary op GT is not supported for a DataType::FLOAT32 Layout::TILE, b DataType::FLOAT32 Layout::TILE, broadcast ROW_A_COL_B | ttnn op | 7 |
| ttnn.experimental.quasar.linear | [tt_common_144_3](test_linear.py#L1546) | [tt_common.py:144](../../tt/tt_common.py#L144) | failed | AssertionError: output 0: rms diff 0.02535, host rms 0.3785 | ttnn op | 1 |
| ttnn.experimental.quasar.linear | [tt_common_144_5](test_linear.py#L1642) | [tt_common.py:144](../../tt/tt_common.py#L144) | failed | AssertionError: output 0: rms diff 0.02485, host rms 0.3755 | ttnn op | 1 |
| ttnn.experimental.quasar.linear | [tt_common_222](test_linear.py#L869) | [tt_common.py:222](../../tt/tt_common.py#L222) | failed | AssertionError: output 0: max diff 0.2354, max host value 1.141 | ttnn op | 1 |
| ttnn.experimental.quasar.linear | [tt_common_222_10](test_linear.py#L1243) | [tt_common.py:222](../../tt/tt_common.py#L222) | failed | AssertionError: output 0: rms diff 0.02403, host rms 0.3775 | ttnn op | 1 |
| ttnn.experimental.quasar.linear | [tt_common_222_2](test_linear.py#L915) | [tt_common.py:222](../../tt/tt_common.py#L222) | failed | AssertionError: output 0: max diff 0.08838, max host value 0.6289 | ttnn op | 1 |
| ttnn.experimental.quasar.linear | [tt_common_608_12](test_linear.py#L535) | [tt_common.py:608](../../tt/tt_common.py#L608) | failed | AssertionError: output 0: max diff 0.5117, max host value 2.891 | ttnn op | 1 |
| ttnn.experimental.quasar.linear | [tt_common_608_13](test_linear.py#L677) | [tt_common.py:608](../../tt/tt_common.py#L608) | failed | AssertionError: output 0: max diff 0.4707, max host value 3.594 | ttnn op | 1 |
| ttnn.experimental.quasar.remainder | [tt_nms_free_coder_289](test_remainder.py#L21) | [tt_nms_free_coder.py:289](../../tt/tt_nms_free_coder.py#L289) | xfail | ttnn.experimental.quasar binary op REMAINDER is not supported for a DataType::INT32 Layout::TILE, b a scalar, broadcast NONE | ttnn op | 6 |
| ttnn.experimental.quasar.to_layout | [tt_resnet_1161](test_to_layout.py#L69) | [tt_resnet.py:1161](../../tt/tt_resnet.py#L1161) | failed | RuntimeError: TT_FATAL @ tt_metal/impl/dataflow_buffer/dataflow_buffer.cpp:1943: ring_bytes <= unreserved_l1_size info: DFB 0: ring size (95027200 bytes) exceeds Tensix unreserved L1 size (3859904 bytes); reduce capacity, stride, or entry_size | ttnn op | 9 |
| ttnn.experimental.quasar.transformer.scaled_dot_product_attention | [tt_decoder_76](test_scaled_dot_product_attention.py#L21) | [tt_decoder.py:76](../../tt/tt_decoder.py#L76) | failed | RuntimeError: TT_THROW @ tt_metal/impl/program/program.cpp:483: tt::exception info: Failed to generate binaries for sdpa TT_THROW @ tt_metal/llrt/tt_elffile.cpp:1000: tt::exception info: <TT_METAL_CACHE>/tt-metal-cache6893233508352735709/kernels/sdpa/16598369234179904033/trisc1/trisc1.elf: R_RISC... | tt-metal runtime | 13 |
| ttnn.experimental.quasar.where | [tt_head_106](test_where.py#L65) | [tt_head.py:106](../../tt/tt_head.py#L106) | failed | killed the process: [8644] ERROR: UnsupportedFunctionality: sfpu_dest_mode: fmt=255 | LLK (suspected) | 11 |
| ttnn.experimental.quasar.where | [tt_nms_free_coder_305](test_where.py#L95) | [tt_nms_free_coder.py:305](../../tt/tt_nms_free_coder.py#L305), [tt_nms_free_coder.py:306](../../tt/tt_nms_free_coder.py#L306) | failed | killed the process: [8512] ERROR: UnsupportedFunctionality: sfpu_dest_mode: fmt=255 | LLK (suspected) | 11 |
| ttnn.experimental.quasar.where | [tt_spatial_cross_attention_320](test_where.py#L21) | [tt_spatial_cross_attention.py:320](../../tt/tt_spatial_cross_attention.py#L320) | xfail | ttnn.experimental.quasar binary op WHERE_TTS is not supported for a DataType::FLOAT32 Layout::TILE, b DataType::FLOAT32 Layout::TILE, broadcast NONE | ttnn op | 8 |
| ttnn.experimental.quasar.where | [tt_spatial_cross_attention_360](test_where.py#L43) | [tt_spatial_cross_attention.py:360](../../tt/tt_spatial_cross_attention.py#L360) | xfail | ttnn.experimental.quasar binary op WHERE_TTS is not supported for a DataType::FLOAT32 Layout::TILE, b DataType::FLOAT32 Layout::TILE, broadcast NONE | ttnn op | 8 |
| ttnn.experimental.untilize_and_split_heads | [tt_ms_deformable_attention_248](test_untilize_and_split_heads.py#L41) | [tt_ms_deformable_attention.py:248](../../tt/tt_ms_deformable_attention.py#L248) | failed | RuntimeError: TT_FATAL @ ttnn/cpp/ttnn/operations/experimental/untilize_and_split_heads/device/untilize_and_split_heads_device_operation.cpp:20: in.device()->arch() != tt::ARCH::QUASAR info: untilize_and_split_heads is not supported on Quasar | ttnn op | 4 |
| ttnn.experimental.untilize_and_split_heads | [tt_ms_deformable_attention_248_2](test_untilize_and_split_heads.py#L61) | [tt_ms_deformable_attention.py:248](../../tt/tt_ms_deformable_attention.py#L248) | failed | RuntimeError: TT_FATAL @ ttnn/cpp/ttnn/operations/experimental/untilize_and_split_heads/device/untilize_and_split_heads_device_operation.cpp:20: in.device()->arch() != tt::ARCH::QUASAR info: untilize_and_split_heads is not supported on Quasar | ttnn op | 4 |
| ttnn.experimental.untilize_and_split_heads | [tt_temporal_self_attention_218](test_untilize_and_split_heads.py#L21) | [tt_temporal_self_attention.py:218](../../tt/tt_temporal_self_attention.py#L218) | failed | RuntimeError: TT_FATAL @ ttnn/cpp/ttnn/operations/experimental/untilize_and_split_heads/device/untilize_and_split_heads_device_operation.cpp:20: in.device()->arch() != tt::ARCH::QUASAR info: untilize_and_split_heads is not supported on Quasar | ttnn op | 4 |
| ttnn.sigmoid | [tt_nms_free_coder_288](test_sigmoid.py#L40) | [tt_nms_free_coder.py:288](../../tt/tt_nms_free_coder.py#L288) | failed | AssertionError: output 0: PCC 0.99788, max diff 0.003894 | LLK (suspected) | 12 |
| ttnn.sum | [tt_spatial_cross_attention_360](test_sum.py#L45) | [tt_spatial_cross_attention.py:360](../../tt/tt_spatial_cross_attention.py#L360) | failed | AssertionError: output 0: 38109 of 40000 whole numbers differ, by up to 49 | ttnn op | 10 |
| ttnn.typecast | [tt_nms_free_coder_281](test_typecast.py#L173) | [tt_nms_free_coder.py:281](../../tt/tt_nms_free_coder.py#L281) | failed | RuntimeError: TT_FATAL @ tt_metal/impl/metal2_host_api/program_spec/validation/resource/dfb.cpp:164: tt::is_data_format_supported(dfb.data_format_metadata.value(), arch) info: DFB 'in' has data format 'UInt16' which is not supported on architecture quasar | tt-metal runtime | 14 |
