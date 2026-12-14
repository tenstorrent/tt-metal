# RT-DETR Quasar per-op tests on ttsim

All 180 cases: 168 passed, 3 xfail, 9 failed, 0 skipped, 0 not run.
Last run: 2026-12-14, commit 40c5715ae29 + uncommitted changes in quasar/, ttsim 5d9074a6 (libttsim.so built 2026-12-14 09:16 UTC), grid end 3,2, all 180 cases, in 8 `-k` parts run side by side.

- passed: the device output matches the host output.
- xfail: the device op raised the error it raised in the recorded run, a known Quasar gap.
- failed: the device op raised another error, or its output differs from the host's.
- skipped: not run on the device; the generated tests skip an op or call site in `RTDETR_HOST_OPS`.
- not run: no result, the run was killed or crashed before the case (ttsim aborts the process on
  an unsupported feature).

Cases per op. The op is the ttnn op the cases called: the Quasar fork (`ttnn.experimental.quasar.*`) where the build has one, else mainline ttnn; two of them: the cases ran on different builds.

| op | passed | xfail | failed | skipped | not run |
|---|---|---|---|---|---|
| [ttnn.experimental.quasar.add](test_add.py) | 14 | 2 |  |  |  |
| [ttnn.addcmul](test_addcmul.py) |  |  | 1 |  |  |
| [ttnn.experimental.quasar.avg_pool2d](test_avg_pool2d.py) |  |  | 3 |  |  |
| [ttnn.concat](test_concat.py) | 4 |  |  |  |  |
| [ttnn.experimental.quasar.conv2d](test_conv2d.py) | 42 |  |  |  |  |
| [ttnn.embedding](test_embedding.py) | 2 |  |  |  |  |
| [ttnn.experimental.quasar.grid_sample](test_grid_sample.py) | 3 |  |  |  |  |
| [ttnn.layer_norm](test_layer_norm.py) | 3 |  |  |  |  |
| [ttnn.experimental.quasar.linear](test_linear.py) | 17 |  | 1 |  |  |
| [ttnn.max](test_max.py) | 1 |  |  |  |  |
| [ttnn.experimental.quasar.max_pool2d](test_max_pool2d.py) | 1 |  |  |  |  |
| [ttnn.experimental.quasar.multiply](test_multiply.py) | 2 | 1 |  |  |  |
| [ttnn.permute](test_permute.py) | 9 |  |  |  |  |
| [ttnn.experimental.quasar.reshape](test_reshape.py) | 30 |  | 1 |  |  |
| [ttnn.experimental.quasar.transformer.scaled_dot_product_attention](test_scaled_dot_product_attention.py) | 2 |  |  |  |  |
| [ttnn.sigmoid](test_sigmoid.py) | 1 |  |  |  |  |
| [ttnn.experimental.quasar.slice](test_slice.py) | 4 |  | 1 |  |  |
| [ttnn.experimental.quasar.softmax](test_softmax.py) | 1 |  |  |  |  |
| [ttnn.split](test_split.py) | 3 |  |  |  |  |
| [ttnn.stack](test_stack.py) | 3 |  |  |  |  |
| [ttnn.experimental.quasar.subtract](test_subtract.py) | 1 |  |  |  |  |
| [ttnn.sum](test_sum.py) |  |  | 1 |  |  |
| [ttnn.experimental.quasar.to_layout](test_to_layout.py) | 12 |  |  |  |  |
| [ttnn.experimental.quasar.to_memory_config](test_to_memory_config.py) | 9 |  |  |  |  |
| [ttnn.experimental.quasar.topk_large_indices](test_topk_large_indices.py) |  |  | 1 |  |  |
| [ttnn.typecast](test_typecast.py) | 1 |  |  |  |  |
| [ttnn.unsqueeze](test_unsqueeze.py) | 1 |  |  |  |  |
| [ttnn.experimental.quasar.upsample](test_upsample.py) | 2 |  |  |  |  |

## Triage

The causes of the failed, xfail and not run cases, one row each, with the cases it covers. Area is where the cause lies, and so who fixes it: ttsim, ttnn op, LLK, tt-metal runtime, port; from [triage.json](triage.json), untriaged where no entry matches, suspected where an entry is not verified ([README, Triage](README.md#triage)).

| # | area | cases | ops | cause and fix |
|---|---|---|---|---|
| 1 | ttnn op | 3 | add, multiply | The native Quasar binary factory's gate does not admit row-major, int32, a ROW_A_COL_B broadcast, or where with a scalar unless its condition and value are bf16 (binary_ng_device_operation.cpp select_program_factory). Fix: Extend the native factory and its gate to these layouts, dtypes and broadcasts. |
| 2 | ttnn op | 1 | linear | The Quasar linear adds the bias as a separate binary add (matmul.cpp post-process bias); with dtype=float32 the output is float32 and the bias bfloat16, and the native binary gate refuses mixed a and b dtypes. Fix: Typecast the bias to the output dtype before the post-process add in the Quasar linear, or admit mixed dtypes in the binary gate. |
| 3 | ttnn op | 1 | topk_large_indices | The fork's validation accepts only Blackhole (topk_large_indices_device_operation.cpp:31). Fix: Port topk_large_indices to Quasar. |
| 4 | ttnn op | 1 | sum | ttnn.sum has no Quasar fork; the mainline reduce H factory's row-major input path binds the reader's clear_value dataflow buffer as both producer and consumer (reduce_op_multi_core_h_program_factory.cpp), and Gen2 refuses a self-looped buffer on a data-movement kernel (dfb.cpp:678). Fix: Port the reduction to the Quasar fork with the identity tile kept in a scratchpad or LocalTensorAccessor instead of a self-looped buffer. |
| 5 | ttnn op (suspected) | 2 | avg_pool2d, reshape | A kernel posts more tiles to a dataflow buffer than the buffer holds (ttsim src/tensix.cpp tile_counter_write_local); hardware would overwrite unread tiles. Fix: Size the dataflow buffer or the posted block so a post never exceeds the capacity, in the op's program factory. |
| 6 | LLK (suspected) | 2 | avg_pool2d | Only the first 16 channels (one tile face) of each core's channel block come out right; most of the rest are 0. max_pool2d of the same pool_generic factory is right on ttsim, and avg_pool2d is right on Blackhole: the avg path's FPU reduce with the scaler tile reduces one face's columns on Quasar. Fix: Make the Quasar reduce of the avg pool cover the tile's full width. |
| 7 | LLK (suspected) | 1 | addcmul | The SFPU runs with Dest's format unset (DataFormat::Invalid, 255): no init of the ternary addcmul programmed it (ttsim tensix.cpp sfpu_dest_mode). Fix: Program Dest's format in the addcmul SFPU init. |
| 8 | tt-metal runtime | 1 | slice | is_supported_quasar (tt_metal/common/tt_backend_api_types.cpp) leaves UInt32 out, so any dataflow buffer of a uint32 tensor fails validation (dfb.cpp:164): the FPU has no UInt32, and the format stays off until FPU ops can refuse it while SFPU and data-movement ops accept it. Fix: Allow UInt32 for data-movement and SFPU dataflow buffers and refuse it per FPU op. |

## Cases

Failed, xfail and not run cases. The case links to its pytest.param, the call site to the model line it records; why is the device error or the mismatch; # is the cause's row in Triage.

| op | case | call site | result | why | area | # |
|---|---|---|---|---|---|---|
| ttnn.addcmul | [decoder_384](test_addcmul.py#L21) | [decoder.py:384](../../tt/decoder.py#L384) | failed | killed the process: [38852] ERROR: UnsupportedFunctionality: sfpu_dest_mode: fmt=255 | LLK (suspected) | 7 |
| ttnn.experimental.quasar.add | [decoder_295](test_add.py#L400) | [decoder.py:295](../../tt/decoder.py#L295) | xfail | ttnn.experimental.quasar binary op ADD is not supported for a DataType::BFLOAT16 Layout::ROW_MAJOR, b DataType::BFLOAT16 Layout::ROW_MAJOR, broadcast NONE | ttnn op | 1 |
| ttnn.experimental.quasar.add | [decoder_295_2](test_add.py#L429) | [decoder.py:295](../../tt/decoder.py#L295) | xfail | ttnn.experimental.quasar binary op ADD is not supported for a DataType::BFLOAT16 Layout::ROW_MAJOR, b DataType::BFLOAT16 Layout::ROW_MAJOR, broadcast NONE | ttnn op | 1 |
| ttnn.experimental.quasar.avg_pool2d | [backbone_533](test_avg_pool2d.py#L21) | [backbone.py:533](../../tt/backbone.py#L533) | failed | AssertionError: output 0: max diff 0.8359, max host value 0.8359 | LLK (suspected) | 6 |
| ttnn.experimental.quasar.avg_pool2d | [backbone_533_2](test_avg_pool2d.py#L55) | [backbone.py:533](../../tt/backbone.py#L533) | failed | AssertionError: output 0: max diff 0.5859, max host value 0.5859 | LLK (suspected) | 6 |
| ttnn.experimental.quasar.avg_pool2d | [backbone_533_3](test_avg_pool2d.py#L89) | [backbone.py:533](../../tt/backbone.py#L533) | failed | killed the process: [850822] ERROR: UnsupportedFunctionality: tile_counter_write_local: post: tile counter overflowed capacity | ttnn op (suspected) | 5 |
| ttnn.experimental.quasar.linear | [decoder_344](test_linear.py#L421) | [decoder.py:344](../../tt/decoder.py#L344) | failed | RuntimeError: TT_THROW @ ttnn/cpp/ttnn/operations/experimental/quasar/binary_ng/device/binary_ng_device_operation.cpp:982: tt::exception info: ttnn.experimental.quasar binary op ADD is not supported for a DataType::FLOAT32 Layout::TILE, b DataType::BFLOAT16 Layout::TILE, broadcast ROW_B. On Quasa... | ttnn op | 2 |
| ttnn.experimental.quasar.multiply | [decoder_288](test_multiply.py#L61) | [decoder.py:288](../../tt/decoder.py#L288) | xfail | ttnn.experimental.quasar binary op MUL is not supported for a DataType::BFLOAT16 Layout::ROW_MAJOR, b DataType::BFLOAT16 Layout::ROW_MAJOR, broadcast COL_B | ttnn op | 1 |
| ttnn.experimental.quasar.reshape | [decoder_332](test_reshape.py#L316) | [decoder.py:332](../../tt/decoder.py#L332) | failed | killed the process: [14875018] ERROR: UnsupportedFunctionality: tile_counter_write_local: post: tile counter overflowed capacity | ttnn op (suspected) | 5 |
| ttnn.experimental.quasar.slice | [model_363](test_slice.py#L21) | [model.py:363](../../tt/model.py#L363) | failed | RuntimeError: TT_FATAL @ tt_metal/impl/metal2_host_api/program_spec/validation/resource/dfb.cpp:164: tt::is_data_format_supported(dfb.data_format_metadata.value(), arch) info: DFB 'c0' has data format 'UInt32' which is not supported on architecture quasar | tt-metal runtime | 8 |
| ttnn.experimental.quasar.topk_large_indices | [model_362](test_topk_large_indices.py#L21) | [model.py:362](../../tt/model.py#L362) | failed | RuntimeError: TT_FATAL @ ttnn/cpp/ttnn/operations/experimental/quasar/topk_large_indices/device/topk_large_indices_device_operation.cpp:31: arch == tt::ARCH::BLACKHOLE info: topk_large_indices is only supported on Blackhole architecture, got quasar | ttnn op | 3 |
| ttnn.sum | [decoder_289](test_sum.py#L21) | [decoder.py:289](../../tt/decoder.py#L289) | failed | RuntimeError: TT_FATAL @ tt_metal/impl/metal2_host_api/program_spec/validation/resource/dfb.cpp:678: !(is_gen2_arch(arch) && self_loop_kernel->is_data_movement_kernel()) info: DataflowBuffer 'clear_value' is self-looped by data-movement kernel 'reader' (bound as both PRODUCER and CONSUMER). Self-... | ttnn op | 4 |
