# RT-DETR Quasar per-op tests on blackhole

All 180 cases: 134 passed, 4 xfail, 0 failed, 42 skipped, 0 not run.
Last run: 2026-12-14, commit 40c5715ae29 + uncommitted changes in quasar/, grid end 1,0, all 180 cases.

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
| [ttnn.addcmul](test_addcmul.py) | 1 |  |  |  |  |
| [ttnn.experimental.quasar.avg_pool2d](test_avg_pool2d.py) | 3 |  |  |  |  |
| [ttnn.concat](test_concat.py) | 4 |  |  |  |  |
| [ttnn.experimental.quasar.conv2d](test_conv2d.py) |  |  |  | 42 |  |
| [ttnn.embedding](test_embedding.py) | 2 |  |  |  |  |
| [ttnn.experimental.quasar.grid_sample](test_grid_sample.py) | 3 |  |  |  |  |
| [ttnn.layer_norm](test_layer_norm.py) | 3 |  |  |  |  |
| [ttnn.experimental.quasar.linear](test_linear.py) | 18 |  |  |  |  |
| [ttnn.max](test_max.py) | 1 |  |  |  |  |
| [ttnn.experimental.quasar.max_pool2d](test_max_pool2d.py) | 1 |  |  |  |  |
| [ttnn.experimental.quasar.multiply](test_multiply.py) | 2 | 1 |  |  |  |
| [ttnn.permute](test_permute.py) | 9 |  |  |  |  |
| [ttnn.experimental.quasar.reshape](test_reshape.py) | 31 |  |  |  |  |
| [ttnn.experimental.quasar.transformer.scaled_dot_product_attention](test_scaled_dot_product_attention.py) | 2 |  |  |  |  |
| [ttnn.sigmoid](test_sigmoid.py) | 1 |  |  |  |  |
| [ttnn.experimental.quasar.slice](test_slice.py) | 5 |  |  |  |  |
| [ttnn.experimental.quasar.softmax](test_softmax.py) |  | 1 |  |  |  |
| [ttnn.split](test_split.py) | 3 |  |  |  |  |
| [ttnn.stack](test_stack.py) | 3 |  |  |  |  |
| [ttnn.experimental.quasar.subtract](test_subtract.py) | 1 |  |  |  |  |
| [ttnn.sum](test_sum.py) | 1 |  |  |  |  |
| [ttnn.experimental.quasar.to_layout](test_to_layout.py) | 12 |  |  |  |  |
| [ttnn.experimental.quasar.to_memory_config](test_to_memory_config.py) | 9 |  |  |  |  |
| [ttnn.experimental.quasar.topk_large_indices](test_topk_large_indices.py) | 1 |  |  |  |  |
| [ttnn.typecast](test_typecast.py) | 1 |  |  |  |  |
| [ttnn.unsqueeze](test_unsqueeze.py) | 1 |  |  |  |  |
| [ttnn.experimental.quasar.upsample](test_upsample.py) | 2 |  |  |  |  |

## Triage

The causes of the failed, xfail and not run cases, one row each, with the cases it covers. Area is where the cause lies, and so who fixes it: ttsim, ttnn op, LLK, tt-metal runtime, port; from [triage.json](triage.json), untriaged where no entry matches, suspected where an entry is not verified ([README, Triage](README.md#triage)).

| # | area | cases | ops | cause and fix |
|---|---|---|---|---|
| 1 | ttnn op | 3 | add, multiply | The binary fork refuses row-major operands on Blackhole (Metal 2.0 factory) and on Quasar (native factory gate, binary_ng_device_operation.cpp select_program_factory): a Quasar gap too. Fix: Extend the native factory and its gate to row-major. |
| 2 | ttnn op | 1 | softmax | The Quasar softmax runs its reader and writer on several DM threads, which only Quasar has; Blackhole rejects the kernels (tt_metal/impl/metal2_host_api/program_spec/validation/kernel_spec.cpp). Not a Quasar gap. Fix: None needed for Quasar. On Blackhole the model runs softmax on the host (RTDETR_HOST_FALLBACK=1). |

## Cases

Failed, xfail and not run cases. The case links to its pytest.param, the call site to the model line it records; why is the device error or the mismatch; # is the cause's row in Triage.

| op | case | call site | result | why | area | # |
|---|---|---|---|---|---|---|
| ttnn.experimental.quasar.add | [decoder_295](test_add.py#L400) | [decoder.py:295](../../tt/decoder.py#L295) | xfail | ttnn.experimental.quasar binary op ADD is not supported for a DataType::BFLOAT16 Layout::ROW_MAJOR, b DataType::BFLOAT16 Layout::ROW_MAJOR, broadcast NONE | ttnn op | 1 |
| ttnn.experimental.quasar.add | [decoder_295_2](test_add.py#L429) | [decoder.py:295](../../tt/decoder.py#L295) | xfail | ttnn.experimental.quasar binary op ADD is not supported for a DataType::BFLOAT16 Layout::ROW_MAJOR, b DataType::BFLOAT16 Layout::ROW_MAJOR, broadcast NONE | ttnn op | 1 |
| ttnn.experimental.quasar.multiply | [decoder_288](test_multiply.py#L61) | [decoder.py:288](../../tt/decoder.py#L288) | xfail | ttnn.experimental.quasar binary op MUL is not supported for a DataType::BFLOAT16 Layout::ROW_MAJOR, b DataType::BFLOAT16 Layout::ROW_MAJOR, broadcast COL_B | ttnn op | 1 |
| ttnn.experimental.quasar.softmax | [decoder_364](test_softmax.py#L21) | [decoder.py:364](../../tt/decoder.py#L364) | xfail | KernelSpec 'reader' specifies 4 DM threads, but the target architecture does not support multi-threaded kernels | ttnn op | 2 |
