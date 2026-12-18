# RetinaNet Quasar per-op tests on blackhole

All 263 cases: 227 passed, 8 xfail, 0 failed, 28 skipped, 0 not run.
Last run: 2026-12-18, commit a912d3d0404 + uncommitted changes in quasar/, grid end 1,0, all 263 cases.

- passed: the device output matches the host output.
- xfail: the device op raised the error it raised in the recorded run, a known Quasar gap.
- failed: the device op raised another error, or its output differs from the host's.
- skipped: not run on the device; the generated tests skip an op, or a call whose sites are all, in `RETINANET_HOST_OPS`.
- not run: no result, the run was killed or crashed before the case (ttsim aborts the process on
  an unsupported feature).

Cases per op. The op is the ttnn op the cases called: the Quasar fork (`ttnn.experimental.quasar.*`) where the build has one, else mainline ttnn; two of them: the cases ran on different builds.

| op | passed | xfail | failed | skipped | not run |
|---|---|---|---|---|---|
| [ttnn.experimental.quasar.add](test_add.py) | 3 | 2 |  |  |  |
| [ttnn.experimental.quasar.add_](test_add_.py) | 4 |  |  |  |  |
| [ttnn.clamp](test_clamp.py) | 2 |  |  |  |  |
| [ttnn.clone](test_clone.py) | 3 |  |  |  |  |
| [ttnn.concat](test_concat.py) | 3 |  |  |  |  |
| [ttnn.experimental.quasar.conv2d](test_conv2d.py) |  |  |  | 28 |  |
| [ttnn.experimental.quasar.div](test_div.py) |  | 1 |  |  |  |
| [ttnn.exp](test_exp.py) | 1 |  |  |  |  |
| [ttnn.gather](test_gather.py) | 7 |  |  |  |  |
| [ttnn.group_norm](test_group_norm.py) | 5 |  |  |  |  |
| [ttnn.experimental.quasar.linear](test_linear.py) | 18 |  |  |  |  |
| [ttnn.experimental.quasar.max_pool2d](test_max_pool2d.py) | 1 |  |  |  |  |
| [ttnn.experimental.quasar.minimum](test_minimum.py) |  | 1 |  |  |  |
| [ttnn.experimental.quasar.multiply](test_multiply.py) | 2 | 1 |  |  |  |
| [ttnn.permute](test_permute.py) | 5 |  |  |  |  |
| [ttnn.experimental.quasar.reallocate](test_reallocate.py) | 4 |  |  |  |  |
| [ttnn.relu](test_relu.py) | 5 |  |  |  |  |
| [ttnn.repeat](test_repeat.py) | 1 |  |  |  |  |
| [ttnn.experimental.quasar.reshape](test_reshape.py) | 71 |  |  |  |  |
| [ttnn.sigmoid](test_sigmoid.py) | 1 |  |  |  |  |
| [ttnn.experimental.quasar.slice](test_slice.py) | 19 | 2 |  |  |  |
| [ttnn.experimental.quasar.subtract](test_subtract.py) | 1 | 1 |  |  |  |
| [ttnn.experimental.quasar.to_layout](test_to_layout.py) | 20 |  |  |  |  |
| [ttnn.experimental.quasar.to_memory_config](test_to_memory_config.py) | 27 |  |  |  |  |
| [ttnn.topk](test_topk.py) | 7 |  |  |  |  |
| [ttnn.typecast](test_typecast.py) | 15 |  |  |  |  |
| [ttnn.experimental.quasar.upsample](test_upsample.py) | 2 |  |  |  |  |

## Triage

The causes of the failed, xfail and not run cases, one row each, with the cases it covers. Area is where the cause lies, and so who fixes it: ttsim, ttnn op, LLK, tt-metal runtime, port; from [triage.json](triage.json), untriaged where no entry matches, suspected where an entry is not verified ([README, Triage](README.md#triage)).

| # | area | cases | ops | cause and fix |
|---|---|---|---|---|
| 1 | ttnn op | 3 | add, minimum | On Blackhole the Quasar binary op has only the Metal 2.0 factory, which refuses a float32 subtile broadcast and mixed dtypes; the native factory that takes them runs only on Quasar. Fix: None needed for Quasar. |
| 2 | ttnn op | 3 | div, multiply, subtract | The Quasar binary op's native factory does not admit int32 (binary_ng_device_operation.cpp select_program_factory): the decoder's anchor and label arithmetic on top-k indices is int32 (tt_postprocess.py:189-190; also 175-176 on the Wormhole anchor prefilter, which Blackhole and Quasar do not take). Fix: Admit int32 DIV_FLOOR, MUL and SUB (with a tensor or a scalar) in the native factory, through the SFPU int32 ops. |
| 3 | ttnn op (suspected) | 2 | slice | Rows 2:4 of a level's deltas, a (1, 1, 4, anchors) float32 TILE tensor (tt_postprocess.py:196), start inside a tile, so the Quasar slice takes its row-major path, whose dataflow buffer holds whole sticks (slice_program_factory_rm.cpp: entry_size cb_page_size, 2 x num_read_per_barrier entries): a stick of P3's 36864 anchors is 144 KiB. Rows 0:2 (tt_postprocess.py:195) pass at the same width. The 36864-wide case fails on ttsim with the ring-size check too. Fix: Page a wide stick in width chunks in the Quasar row-major slice, so its dataflow buffer does not grow with the row width. |

## Cases

Failed, xfail and not run cases. The case links to its pytest.param, the call site to the model line it records; why is the device error or the mismatch; # is the cause's row in Triage.

| op | case | call site | result | why | area | # |
|---|---|---|---|---|---|---|
| ttnn.experimental.quasar.add | [tt_postprocess_154](test_add.py#L79) | [tt_postprocess.py:154](../../tt/tt_postprocess.py#L154) | xfail | ttnn.experimental.quasar binary op ADD is not supported for a DataType::FLOAT32 Layout::TILE, b DataType::FLOAT32 Layout::TILE, broadcast COL_B | ttnn op | 1 |
| ttnn.experimental.quasar.add | [tt_postprocess_154_2](test_add.py#L136) | [tt_postprocess.py:154](../../tt/tt_postprocess.py#L154) | xfail | ttnn.experimental.quasar binary op ADD is not supported for a DataType::FLOAT32 Layout::TILE, b DataType::FLOAT32 Layout::TILE, broadcast COL_B | ttnn op | 1 |
| ttnn.experimental.quasar.div | [tt_postprocess_189](test_div.py#L21) | [tt_postprocess.py:189](../../tt/tt_postprocess.py#L189) | xfail | ttnn.experimental.quasar binary op DIV_FLOOR is not supported for a DataType::INT32 Layout::TILE, b a scalar, broadcast NONE | ttnn op | 2 |
| ttnn.experimental.quasar.minimum | [tt_postprocess_209](test_minimum.py#L21) | [tt_postprocess.py:209](../../tt/tt_postprocess.py#L209) | xfail | ttnn.experimental.quasar binary op MINIMUM is not supported for a DataType::FLOAT32 Layout::TILE, b DataType::FLOAT32 Layout::TILE, broadcast COL_B | ttnn op | 1 |
| ttnn.experimental.quasar.multiply | [tt_postprocess_190](test_multiply.py#L21) | [tt_postprocess.py:190](../../tt/tt_postprocess.py#L190) | xfail | ttnn.experimental.quasar binary op MUL is not supported for a DataType::INT32 Layout::TILE, b a scalar, broadcast NONE | ttnn op | 2 |
| ttnn.experimental.quasar.slice | [tt_postprocess_196](test_slice.py#L150) | [tt_postprocess.py:196](../../tt/tt_postprocess.py#L196) | xfail | Statically allocated dataflow buffers on core range [0-0 - 0-0] grow to 9549824 B which is beyond max L1 size of 1572864 B | ttnn op (suspected) | 3 |
| ttnn.experimental.quasar.slice | [tt_postprocess_196_2](test_slice.py#L234) | [tt_postprocess.py:196](../../tt/tt_postprocess.py#L196) | xfail | Statically allocated dataflow buffers on core range [0-0 - 0-0] grow to 2471936 B which is beyond max L1 size of 1572864 B | ttnn op (suspected) | 3 |
| ttnn.experimental.quasar.subtract | [tt_postprocess_190](test_subtract.py#L21) | [tt_postprocess.py:190](../../tt/tt_postprocess.py#L190) | xfail | ttnn.experimental.quasar binary op SUB is not supported for a DataType::INT32 Layout::TILE, b DataType::INT32 Layout::TILE, broadcast NONE | ttnn op | 2 |
