# RT-DETR Quasar per-op tests on ttsim

All 184 cases: 173 passed, 2 xfail, 9 failed, 0 skipped, 0 not run.
Last run: 2026-12-23, commit e6743cef3ba + uncommitted changes in quasar/, ttsim 20635b9c (libttsim.so built 2026-12-23 12:43 UTC), grid end 3,2, all 184 cases.

- passed: the device output matches the host output.
- xfail: the device op raised the error it raised in the recorded run, a known Quasar gap.
- failed: the device op raised another error, or its output differs from the host's.
- skipped: not run on the device; the generated tests skip an op, or a call whose sites are all, in `RTDETR_HOST_OPS`.
- not run: no result, the run was killed or crashed before the case (ttsim aborts the process on
  an unsupported feature).

Cases per op. The op is the ttnn op the cases called: the Quasar fork (`ttnn.experimental.quasar.*`) where the build has one, else mainline ttnn; two of them: the cases ran on different builds.

| op | passed | xfail | failed | skipped | not run |
|---|---|---|---|---|---|
| [ttnn.experimental.quasar.add](test_add.py) | 16 |  |  |  |  |
| [ttnn.addcmul](test_addcmul.py) |  |  | 1 |  |  |
| [ttnn.experimental.quasar.avg_pool2d](test_avg_pool2d.py) | 2 |  | 1 |  |  |
| [ttnn.concat](test_concat.py) | 4 |  |  |  |  |
| [ttnn.experimental.quasar.conv2d](test_conv2d.py) | 42 |  | 2 |  |  |
| [ttnn.embedding](test_embedding.py) |  | 2 |  |  |  |
| [ttnn.experimental.quasar.grid_sample](test_grid_sample.py) | 3 |  |  |  |  |
| [ttnn.layer_norm](test_layer_norm.py) | 3 |  |  |  |  |
| [ttnn.experimental.quasar.linear](test_linear.py) | 17 |  | 1 |  |  |
| [ttnn.max](test_max.py) | 1 |  |  |  |  |
| [ttnn.experimental.quasar.max_pool2d](test_max_pool2d.py) | 1 |  |  |  |  |
| [ttnn.experimental.quasar.multiply](test_multiply.py) | 3 |  |  |  |  |
| [ttnn.permute](test_permute.py) | 9 |  |  |  |  |
| [ttnn.experimental.quasar.reshape](test_reshape.py) | 29 |  |  |  |  |
| [ttnn.experimental.quasar.transformer.scaled_dot_product_attention](test_scaled_dot_product_attention.py) | 2 |  |  |  |  |
| [ttnn.sigmoid](test_sigmoid.py) | 1 |  |  |  |  |
| [ttnn.experimental.quasar.slice](test_slice.py) | 5 |  |  |  |  |
| [ttnn.experimental.quasar.softmax](test_softmax.py) | 1 |  |  |  |  |
| [ttnn.split](test_split.py) | 3 |  |  |  |  |
| [ttnn.squeeze](test_squeeze.py) | 2 |  |  |  |  |
| [ttnn.stack](test_stack.py) | 3 |  |  |  |  |
| [ttnn.experimental.quasar.subtract](test_subtract.py) | 1 |  |  |  |  |
| [ttnn.sum](test_sum.py) |  |  | 1 |  |  |
| [ttnn.experimental.quasar.to_layout](test_to_layout.py) | 12 |  | 1 |  |  |
| [ttnn.experimental.quasar.to_memory_config](test_to_memory_config.py) | 9 |  |  |  |  |
| [ttnn.experimental.quasar.topk_large_indices](test_topk_large_indices.py) |  |  | 1 |  |  |
| [ttnn.typecast](test_typecast.py) | 1 |  | 1 |  |  |
| [ttnn.unsqueeze](test_unsqueeze.py) | 1 |  |  |  |  |
| [ttnn.experimental.quasar.upsample](test_upsample.py) | 2 |  |  |  |  |

## Triage

The causes of the failed, xfail and not run cases, one row each, with the cases it covers. Area is where the cause lies, and so who fixes it: ttsim, ttnn op, LLK, tt-metal runtime, port; from [triage.json](triage.json), untriaged where no entry matches, suspected where an entry is not verified ([README, Triage](README.md#triage)).

| # | area | cases | ops | cause and fix |
|---|---|---|---|---|
| 1 | ttnn op | 2 | embedding | ttnn.embedding refuses int32 indices (embedding_device_operation.cpp:55). The model's indices are int32, as Quasar has no uint32. Fix: Accept INT32 indices in embedding: its readers take any index that is not bfloat16 as a 32-bit integer. |
| 2 | ttnn op | 2 | conv2d | A 1x1 conv with SILU runs as a matmul with the activation fused, and the Quasar matmul factories fuse only RELU, in the packer (matmul_multicore_reuse_mcast_1d_program_factory.cpp:5662). Fix: Add the SFPU fused activation to the Quasar matmul kernels, or have the Quasar conv2d run a non-RELU activation as its own op after the matmul. |
| 3 | ttnn op | 1 | linear | On Quasar a linear without a 1D or DRAM-sharded program config adds the bias through the binary add (matmul.cpp get_post_process_bias). With dtype=float32 that add is float32 + bfloat16 with the bfloat16 bias row-broadcast, and the native binary gate lets only the float32 operand broadcast. Fix: Typecast the bias to the output dtype before that add, or let the bfloat16 operand broadcast in the native binary factory. |
| 4 | ttnn op | 1 | to_layout | The sharded-output untilize binds its borrowed output shard as producer and consumer of the writer (untilize_with_unpadding_multi_core_sharded_program_factory.cpp), and Quasar refuses a self-looped buffer on a data-movement kernel (dfb.cpp:672). Fix: Give the writer the output shard through a LocalTensorAccessor instead of a dataflow buffer with no consumer. |
| 5 | ttnn op | 1 | topk_large_indices | The fork's validation accepts only Blackhole (topk_large_indices_device_operation.cpp:31). Fix: Port topk_large_indices to Quasar, with INT32 output indices. |
| 6 | ttnn op | 1 | sum | ttnn.sum has no Quasar fork; the mainline reduce H factory's row-major path binds the reader's clear_value dataflow buffer as producer and consumer, and Quasar refuses a self-looped buffer on a data-movement kernel (dfb.cpp:678). Fix: Bind a Quasar sum, or keep that identity tile in a scratchpad instead of a self-looped buffer. |
| 7 | ttnn op | 1 | typecast | The cast reads the uint32 indices topk_large_indices returns, and Quasar has no uint32 dataflow buffer (dfb.cpp:164, is_supported_quasar). Fix: Return INT32 indices from the Quasar topk_large_indices; the model's typecast then goes away. |
| 8 | ttnn op (suspected) | 1 | avg_pool2d | A kernel posts more tiles to a dataflow buffer than it holds (ttsim tensix.cpp tile_counter_write_local); hardware would overwrite unread tiles. Only the 1024-channel call does it; the 256- and 512-channel calls pass. Fix: Find the buffer in the Quasar pool factory (pool_multi_core_program_factory.cpp) whose size does not follow the channel count, and size it for the posted block. |
| 9 | LLK (suspected) | 1 | addcmul | The SFPU reads Dest while its format is unset (255): nothing recorded a format for the bank it uses (ttsim tensix.cpp sfpu_dest_mode). Fix: Find which step of the float32 broadcast addcmul (ternary_addc_ops_sfpu_bcast.cpp) leaves Dest's format unset, starting with its three copy_tile inits. |

## Cases

Failed, xfail and not run cases. The case links to its pytest.param, the call site to the model line it records; why is the device error or the mismatch; # is the cause's row in Triage.

| op | case | call site | result | why | area | # |
|---|---|---|---|---|---|---|
| ttnn.addcmul | [decoder_386](test_addcmul.py#L21) | [decoder.py:386](../../tt/decoder.py#L386) | failed | killed the process: [38973] ERROR: UnsupportedFunctionality: sfpu_dest_mode: fmt=255 | LLK (suspected) | 9 |
| ttnn.embedding | [model_361](test_embedding.py#L21) | [model.py:361](../../tt/model.py#L361) | xfail | Input must be UINT32 or BFLOAT16 | ttnn op | 1 |
| ttnn.embedding | [model_368](test_embedding.py#L51) | [model.py:368](../../tt/model.py#L368) | xfail | Input must be UINT32 or BFLOAT16 | ttnn op | 1 |
| ttnn.experimental.quasar.avg_pool2d | [backbone_533_3](test_avg_pool2d.py#L89) | [backbone.py:533](../../tt/backbone.py#L533) | failed | killed the process: [126424] ERROR: UnsupportedFunctionality: tile_counter_write_local: post: tile counter overflowed capacity | ttnn op (suspected) | 8 |
| ttnn.experimental.quasar.conv2d | [backbone_709_43](test_conv2d.py#L3099) | [backbone.py:709](../../tt/backbone.py#L709) | failed | RuntimeError: TT_FATAL @ ttnn/cpp/ttnn/operations/experimental/quasar/matmul/device/factory/matmul_multicore_reuse_mcast_1d_program_factory.cpp:6708: fused_activation.value().op_type == UnaryOpType::RELU info: Quasar 1D matmul fused activation only supports RELU (packer); packer-thread SFPU activ... | ttnn op | 2 |
| ttnn.experimental.quasar.conv2d | [backbone_709_44](test_conv2d.py#L3174) | [backbone.py:709](../../tt/backbone.py#L709) | failed | RuntimeError: TT_FATAL @ ttnn/cpp/ttnn/operations/experimental/quasar/matmul/device/factory/matmul_multicore_reuse_mcast_1d_program_factory.cpp:6708: fused_activation.value().op_type == UnaryOpType::RELU info: Quasar 1D matmul fused activation only supports RELU (packer); packer-thread SFPU activ... | ttnn op | 2 |
| ttnn.experimental.quasar.linear | [decoder_347](test_linear.py#L421) | [decoder.py:347](../../tt/decoder.py#L347) | failed | RuntimeError: TT_THROW @ ttnn/cpp/ttnn/operations/experimental/quasar/binary_ng/device/binary_ng_device_operation.cpp:1004: tt::exception info: ttnn.experimental.quasar binary op ADD is not supported for a DataType::FLOAT32 Layout::TILE, b DataType::BFLOAT16 Layout::TILE, broadcast ROW_B. On Quas... | ttnn op | 3 |
| ttnn.experimental.quasar.to_layout | [encoder_173_3](test_to_layout.py#L260) | [encoder.py:173](../../tt/encoder.py#L173), [encoder.py:267](../../tt/encoder.py#L267) | failed | RuntimeError: TT_FATAL @ tt_metal/impl/metal2_host_api/program_spec/validation/resource/dfb.cpp:678: !(is_gen2_arch(arch) && self_loop_kernel->is_data_movement_kernel()) info: DataflowBuffer 'out_sharded' is self-looped by data-movement kernel 'writer' (bound as both PRODUCER and CONSUMER). Self-... | ttnn op | 4 |
| ttnn.experimental.quasar.topk_large_indices | [model_354](test_topk_large_indices.py#L21) | [model.py:354](../../tt/model.py#L354) | failed | RuntimeError: TT_FATAL @ ttnn/cpp/ttnn/operations/experimental/quasar/topk_large_indices/device/topk_large_indices_device_operation.cpp:31: arch == tt::ARCH::BLACKHOLE info: topk_large_indices is only supported on Blackhole architecture, got quasar | ttnn op | 5 |
| ttnn.sum | [decoder_292](test_sum.py#L21) | [decoder.py:292](../../tt/decoder.py#L292) | failed | RuntimeError: TT_FATAL @ tt_metal/impl/metal2_host_api/program_spec/validation/resource/dfb.cpp:678: !(is_gen2_arch(arch) && self_loop_kernel->is_data_movement_kernel()) info: DataflowBuffer 'clear_value' is self-looped by data-movement kernel 'reader' (bound as both PRODUCER and CONSUMER). Self-... | ttnn op | 6 |
| ttnn.typecast | [model_356](test_typecast.py#L21) | [model.py:356](../../tt/model.py#L356) | failed | RuntimeError: TT_FATAL @ tt_metal/impl/metal2_host_api/program_spec/validation/resource/dfb.cpp:164: tt::is_data_format_supported(dfb.data_format_metadata.value(), arch) info: DFB 'in' has data format 'UInt32' which is not supported on architecture quasar | ttnn op | 7 |
