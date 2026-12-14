# ViT Quasar per-op tests on ttsim

All 31 cases: 30 passed, 0 xfail, 1 failed, 0 skipped, 0 not run.
Last run: 2026-12-14, commit 5d035324b74 + uncommitted changes in quasar/, ttsim 5d9074a6 (libttsim.so built 2026-12-14 09:16 UTC), grid end 3,2, all 31 cases, in 8 `-k` parts run side by side.

- passed: the device output matches the host output.
- xfail: the device op raised the error it raised in the recorded run, a known Quasar gap.
- failed: the device op raised another error, or its output differs from the host's.
- skipped: not run on the device; the generated tests skip an op or call site in `VIT_HOST_OPS`.
- not run: no result, the run was killed or crashed before the case (ttsim aborts the process on
  an unsupported feature).

Cases per op. The op is the ttnn op the cases called: the Quasar fork (`ttnn.experimental.quasar.*`) where the build has one, else mainline ttnn; two of them: the cases ran on different builds.

| op | passed | xfail | failed | skipped | not run |
|---|---|---|---|---|---|
| [ttnn.experimental.quasar.add](test_add.py) | 1 |  |  |  |  |
| [ttnn.concat](test_concat.py) | 1 |  |  |  |  |
| [ttnn.transformer.concatenate_heads](test_concatenate_heads.py) | 1 |  |  |  |  |
| [ttnn.experimental.quasar.fold](test_fold.py) | 1 |  |  |  |  |
| [ttnn.gelu](test_gelu.py) | 1 |  |  |  |  |
| [ttnn.layer_norm](test_layer_norm.py) | 2 |  |  |  |  |
| [ttnn.experimental.quasar.linear](test_linear.py) | 6 |  |  |  |  |
| [ttnn.experimental.quasar.matmul](test_matmul.py) | 2 |  |  |  |  |
| [ttnn.experimental.quasar.multiply_](test_multiply_.py) | 1 |  |  |  |  |
| [ttnn.permute](test_permute.py) | 2 |  |  |  |  |
| [ttnn.experimental.quasar.reallocate](test_reallocate.py) | 2 |  |  |  |  |
| [ttnn.experimental.quasar.reshape](test_reshape.py) | 3 |  |  |  |  |
| [ttnn.experimental.quasar.slice](test_slice.py) | 3 |  |  |  |  |
| [ttnn.experimental.quasar.softmax](test_softmax.py) |  |  | 1 |  |  |
| [ttnn.experimental.quasar.to_layout](test_to_layout.py) | 3 |  |  |  |  |
| [ttnn.experimental.quasar.to_memory_config](test_to_memory_config.py) | 1 |  |  |  |  |

## Triage

The causes of the failed, xfail and not run cases, one row each, with the cases it covers. Area is where the cause lies, and so who fixes it: ttsim, ttnn op, LLK, tt-metal runtime, port; from [triage.json](triage.json), untriaged where no entry matches, suspected where an entry is not verified ([README, Triage](README.md#triage)).

| # | area | cases | ops | cause and fix |
|---|---|---|---|---|
| 1 | tt-metal runtime | 1 | softmax | From ttsim f9259339 (after v1.17.1) the NOC transaction id is 4 bits, as on Quasar (NOC_MAX_TRANSACTION_ID 0xF); the DFB implicit-sync reads and writes the softmax uses take ids 16-31 (HW_TXN_ID_MAX = 31 in tt_metal/hw/inc/internal/tt-2xx/dataflow_buffer/dataflow_buffer_config.h), whose completions count under id - 16, so the wait never ends. On ttsim v1.17.1, which still takes 5-bit ids, it passes; on Quasar hardware it would hang as on ttsim main (not run on silicon). Fix: Allocate the DFB pool within ids 8-15 (HW_TXN_ID_MAX = 15) in tt-metal. |

## Cases

Failed, xfail and not run cases. The case links to its pytest.param, the call site to the model line it records; why is the device error or the mismatch; # is the cause's row in Triage.

| op | case | call site | result | why | area | # |
|---|---|---|---|---|---|---|
| ttnn.experimental.quasar.softmax | [ttnn_optimized_sharded_vit_quasar_395](test_softmax.py#L21) | [ttnn_optimized_sharded_vit_quasar.py:395](../../tt/ttnn_optimized_sharded_vit_quasar.py#L395) | failed | hang: no result after 600 s (OP_TESTS_CASE_TIMEOUT) | tt-metal runtime | 1 |
