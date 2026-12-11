# ViT Quasar per-op tests on blackhole

All 31 cases: 30 passed, 1 xfail, 0 failed, 0 skipped, 0 not run.
Last run: 2026-12-11, commit b62dd1dd3f3 + uncommitted changes in quasar/, grid end 1,0, 31 cases; the others keep their result from an earlier run.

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
| [ttnn.experimental.quasar.softmax](test_softmax.py) |  | 1 |  |  |  |
| [ttnn.experimental.quasar.to_layout](test_to_layout.py) | 3 |  |  |  |  |
| [ttnn.experimental.quasar.to_memory_config](test_to_memory_config.py) | 1 |  |  |  |  |

Failed, xfail and not run cases. The case links to its pytest.param, the call site to the model line it records; why is the device error or the mismatch:

| op | case | call site | result | why |
|---|---|---|---|---|
| ttnn.experimental.quasar.softmax | [ttnn_optimized_sharded_vit_quasar_395](test_softmax.py#L21) | [ttnn_optimized_sharded_vit_quasar.py:395](../../tt/ttnn_optimized_sharded_vit_quasar.py#L395) | xfail | KernelSpec 'reader' specifies 4 DM threads, but the target architecture does not support multi-threaded kernels |
