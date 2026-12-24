# ViT Quasar per-op tests on ttsim

All 31 cases: 21 passed, 10 xfail, 0 failed, 0 skipped, 0 not run.
Last run: 2026-12-24, commit e6743cef3ba + uncommitted changes in quasar/, ttsim 20635b9c (libttsim.so built 2026-12-23 12:43 UTC), grid end 3,2, all 31 cases.

- passed: the device output matches the host output.
- xfail: the device op raised the error it raised in the recorded run, a known Quasar gap.
- failed: the device op raised another error, or its output differs from the host's.
- skipped: not run on the device; the generated tests skip an op, or a call whose sites are all, in `VIT_HOST_OPS`.
- not run: no result, the run was killed or crashed before the case (ttsim aborts the process on
  an unsupported feature).

Cases per op. The op is the ttnn op the cases called: the Quasar fork (`ttnn.experimental.quasar.*`) where the build has one, else mainline ttnn; two of them: the cases ran on different builds.

| op | passed | xfail | failed | skipped | not run |
|---|---|---|---|---|---|
| [ttnn.experimental.quasar.add](test_add.py) | 2 |  |  |  |  |
| [ttnn.concat](test_concat.py) | 1 |  |  |  |  |
| [ttnn.transformer.concatenate_heads](test_concatenate_heads.py) |  | 1 |  |  |  |
| [ttnn.experimental.quasar.fold](test_fold.py) | 1 |  |  |  |  |
| [ttnn.layer_norm](test_layer_norm.py) | 2 |  |  |  |  |
| [ttnn.experimental.quasar.linear](test_linear.py) |  | 6 |  |  |  |
| [ttnn.experimental.quasar.matmul](test_matmul.py) | 1 | 1 |  |  |  |
| [ttnn.experimental.quasar.multiply_](test_multiply_.py) |  | 1 |  |  |  |
| [ttnn.permute](test_permute.py) | 2 |  |  |  |  |
| [ttnn.experimental.quasar.reallocate](test_reallocate.py) | 2 |  |  |  |  |
| [ttnn.experimental.quasar.reshape](test_reshape.py) | 2 | 1 |  |  |  |
| [ttnn.experimental.quasar.slice](test_slice.py) | 3 |  |  |  |  |
| [ttnn.experimental.quasar.softmax](test_softmax.py) | 1 |  |  |  |  |
| [ttnn.experimental.quasar.to_layout](test_to_layout.py) | 3 |  |  |  |  |
| [ttnn.experimental.quasar.to_memory_config](test_to_memory_config.py) | 1 |  |  |  |  |

## Triage

The causes of the failed, xfail and not run cases, one row each, with the cases it covers. Area is where the cause lies, and so who fixes it: ttsim, ttnn op, LLK, tt-metal runtime, port; from [triage.json](triage.json), untriaged where no entry matches, suspected where an entry is not verified ([README, Triage](README.md#triage)).

| # | area | cases | ops | cause and fix |
|---|---|---|---|---|
| 1 | ttnn op | 6 | linear | Without a program config the Quasar linear picks the unified matmul, which fuses a one-row bias into the kernel (matmul.cpp get_post_process_bias), and the op refuses an MX bias (matmul_device_operation.cpp:1137). Fix: Return true from get_post_process_bias for an MX bias: it is then added after the matmul by the Quasar binary add, which takes MX. Or fuse it through the kernel's Float16_b bias path. |
| 2 | ttnn op | 1 | matmul | K is the 197 tokens (196 patches and the class token), not a multiple of 32. The matmul readers zero the padding of the last K tile in L1 (pad_last_ktile) and do not know the MX tile layout, so the op refuses it (matmul_device_operation.cpp:1133). Fix: Teach pad_last_ktile the MX scale and element layout, or zero the padding with an op before the matmul. |
| 3 | ttnn op | 1 | multiply_ | The native Quasar binary takes no scalar beside an MX input: its gate refuses the combination because it is not validated with MX (binary_ng_device_operation.cpp matches_quasar_native_slice, the is_scalar && mx_in check). Fix: Validate a scalar beside an MX input on Quasar and lift that check. A bfloat16 tensor beside an MX one already runs, so a Float16_b ring for the scalar is one way. |
| 4 | ttnn op | 1 | reshape | The Quasar reshape copies face rows inside tiles, which the MX tile layout does not allow, so it takes an MX tensor only when the tiles stay as they are (reshape_view/reshape.cpp:393). A head split changes the last dim. Fix: Add an MX-aware kernel, or reshape through bfloat16 inside the op as the mainline permute does. |
| 5 | ttnn op | 1 | concatenate_heads | nlp_concat_heads accepts only FLOAT32, BFLOAT16 and BFLOAT8_B (nlp_concat_heads_device_operation.cpp:38), and it has no Quasar fork. Fix: Accept the MX dtypes in nlp_concat_heads: it moves whole tiles, so the tile layout does not matter. |

## Cases

Failed, xfail and not run cases. The case links to its pytest.param, the call site to the model line it records; why is the device error or the mismatch; # is the cause's row in Triage.

| op | case | call site | result | why | area | # |
|---|---|---|---|---|---|---|
| ttnn.experimental.quasar.linear | [ttnn_optimized_sharded_vit_quasar_277](test_linear.py#L21) | [ttnn_optimized_sharded_vit_quasar.py:277](../../tt/ttnn_optimized_sharded_vit_quasar.py#L277) | xfail | MX bias tensors are not supported, got DataType::MXINT8 | ttnn op | 1 |
| ttnn.experimental.quasar.linear | [ttnn_optimized_sharded_vit_quasar_340](test_linear.py#L64) | [ttnn_optimized_sharded_vit_quasar.py:340](../../tt/ttnn_optimized_sharded_vit_quasar.py#L340) | xfail | MX bias tensors are not supported, got DataType::MXINT8 | ttnn op | 1 |
| ttnn.experimental.quasar.linear | [ttnn_optimized_sharded_vit_quasar_401](test_linear.py#L107) | [ttnn_optimized_sharded_vit_quasar.py:401](../../tt/ttnn_optimized_sharded_vit_quasar.py#L401) | xfail | MX bias tensors are not supported, got DataType::MXINT8 | ttnn op | 1 |
| ttnn.experimental.quasar.linear | [ttnn_optimized_sharded_vit_quasar_422](test_linear.py#L150) | [ttnn_optimized_sharded_vit_quasar.py:422](../../tt/ttnn_optimized_sharded_vit_quasar.py#L422) | xfail | MX bias tensors are not supported, got DataType::MXINT8 | ttnn op | 1 |
| ttnn.experimental.quasar.linear | [ttnn_optimized_sharded_vit_quasar_434](test_linear.py#L194) | [ttnn_optimized_sharded_vit_quasar.py:434](../../tt/ttnn_optimized_sharded_vit_quasar.py#L434) | xfail | MX bias tensors are not supported, got DataType::MXINT8 | ttnn op | 1 |
| ttnn.experimental.quasar.linear | [ttnn_optimized_sharded_vit_quasar_561](test_linear.py#L237) | [ttnn_optimized_sharded_vit_quasar.py:561](../../tt/ttnn_optimized_sharded_vit_quasar.py#L561) | xfail | MX bias tensors are not supported, got DataType::MXINT8 | ttnn op | 1 |
| ttnn.experimental.quasar.matmul | [ttnn_optimized_sharded_vit_quasar_386](test_matmul.py#L50) | [ttnn_optimized_sharded_vit_quasar.py:386](../../tt/ttnn_optimized_sharded_vit_quasar.py#L386) | xfail | MX matmul needs K to be a tile multiple (the MX tile layout cannot be zero-padded in L1), got K = 197 | ttnn op | 2 |
| ttnn.experimental.quasar.multiply_ | [ttnn_optimized_sharded_vit_quasar_377](test_multiply_.py#L21) | [ttnn_optimized_sharded_vit_quasar.py:377](../../tt/ttnn_optimized_sharded_vit_quasar.py#L377) | xfail | ttnn.experimental.quasar binary op MUL is not supported for a DataType::MXINT8 Layout::TILE, b a scalar, broadcast NONE | ttnn op | 3 |
| ttnn.experimental.quasar.reshape | [ttnn_optimized_sharded_vit_quasar_322](test_reshape.py#L70) | [ttnn_optimized_sharded_vit_quasar.py:322](../../tt/ttnn_optimized_sharded_vit_quasar.py#L322) | xfail | Quasar reshape of MX tensors (DataType::MXINT8) supports only metadata-only views (unchanged last dim and a tile-aligned or unchanged second-to-last dim); reshapes that change the tile structure copy sub-tile face rows and need an MX-aware kernel | ttnn op | 4 |
| ttnn.transformer.concatenate_heads | [ttnn_optimized_sharded_vit_quasar_396](test_concatenate_heads.py#L21) | [ttnn_optimized_sharded_vit_quasar.py:396](../../tt/ttnn_optimized_sharded_vit_quasar.py#L396) | xfail | Unsupported data format | ttnn op | 5 |
