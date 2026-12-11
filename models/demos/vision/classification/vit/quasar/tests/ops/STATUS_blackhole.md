# ViT Quasar per-op tests on blackhole

All 31 cases: 30 passed, 1 xfail, 0 failed, 0 skipped, 0 not run.
Last run: 2026-12-11, commit b2a4193f8e4 + uncommitted changes in quasar/, grid end 1,0, 31 cases; the others keep their result from an earlier run.

- passed: the device output matches the host output.
- xfail: the device op raised the error it raised in the recorded run, a known Quasar gap.
- failed: the device op raised another error, or its output differs from the host's.
- skipped: not run on the device; the generated tests skip an op or call site in `VIT_HOST_OPS`.
- not run: no result, the run was killed or crashed before the case (ttsim aborts the process on
  an unsupported feature).

Cases per op; device op is the ttnn op the cases called: the Quasar fork (`ttnn.experimental.quasar.*`) where the build has one, else mainline ttnn. Two of them: the cases ran on different builds.

| op | device op | passed | xfail | failed | skipped | not run |
|---|---|---|---|---|---|---|
| add | ttnn.experimental.quasar.add | 1 |  |  |  |  |
| concat | ttnn.concat | 1 |  |  |  |  |
| concatenate_heads | ttnn.transformer.concatenate_heads | 1 |  |  |  |  |
| fold | ttnn.experimental.quasar.fold | 1 |  |  |  |  |
| gelu | ttnn.gelu | 1 |  |  |  |  |
| layer_norm | ttnn.layer_norm | 2 |  |  |  |  |
| linear | ttnn.experimental.quasar.linear | 6 |  |  |  |  |
| matmul | ttnn.experimental.quasar.matmul | 2 |  |  |  |  |
| multiply_ | ttnn.experimental.quasar.multiply_ | 1 |  |  |  |  |
| permute | ttnn.permute | 2 |  |  |  |  |
| reallocate | ttnn.experimental.quasar.reallocate | 2 |  |  |  |  |
| reshape | ttnn.experimental.quasar.reshape | 3 |  |  |  |  |
| slice | ttnn.experimental.quasar.slice | 3 |  |  |  |  |
| softmax | ttnn.experimental.quasar.softmax |  | 1 |  |  |  |
| to_layout | ttnn.experimental.quasar.to_layout | 3 |  |  |  |  |
| to_memory_config | ttnn.experimental.quasar.to_memory_config | 1 |  |  |  |  |

Failed, xfail and not run cases; case is the call site in the model (`ttnn_optimized_sharded_vit_quasar_395` = `ttnn_optimized_sharded_vit_quasar.py:395`), why is the device error or the mismatch:

| op | case | result | why |
|---|---|---|---|
| softmax | ttnn_optimized_sharded_vit_quasar_395 | xfail | KernelSpec 'reader' specifies 4 DM threads, but the target architecture does not support multi-threaded kernels |
