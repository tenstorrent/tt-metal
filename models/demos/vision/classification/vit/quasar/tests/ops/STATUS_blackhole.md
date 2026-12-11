# ViT Quasar per-op tests on blackhole

All 31 cases: 30 passed, 1 xfail, 0 failed, 0 skipped, 0 not run.
Last run: 2026-12-11, commit d1948a17d5b + uncommitted changes in quasar/, grid end 1,0, 31 cases; the others keep their result from an earlier run.

- passed: the device output matches the host output.
- xfail: the device op raised the error it raised in the recorded run, a known Quasar gap.
- failed: the device op raised another error, or its output differs from the host's.
- skipped: not run on the device; the generated tests skip an op or call site in `VIT_HOST_OPS`.
- not run: no result, the run was killed or crashed before the case (ttsim aborts the process on
  an unsupported feature).

Cases per op. The op is the ttnn op the cases called: the Quasar fork (`ttnn.experimental.quasar.*`) where the build has one, else mainline ttnn; two of them: the cases ran on different builds.

| op | passed | xfail | failed | skipped | not run |
|---|---|---|---|---|---|
| ttnn.experimental.quasar.add | 1 |  |  |  |  |
| ttnn.concat | 1 |  |  |  |  |
| ttnn.transformer.concatenate_heads | 1 |  |  |  |  |
| ttnn.experimental.quasar.fold | 1 |  |  |  |  |
| ttnn.gelu | 1 |  |  |  |  |
| ttnn.layer_norm | 2 |  |  |  |  |
| ttnn.experimental.quasar.linear | 6 |  |  |  |  |
| ttnn.experimental.quasar.matmul | 2 |  |  |  |  |
| ttnn.experimental.quasar.multiply_ | 1 |  |  |  |  |
| ttnn.permute | 2 |  |  |  |  |
| ttnn.experimental.quasar.reallocate | 2 |  |  |  |  |
| ttnn.experimental.quasar.reshape | 3 |  |  |  |  |
| ttnn.experimental.quasar.slice | 3 |  |  |  |  |
| ttnn.experimental.quasar.softmax |  | 1 |  |  |  |
| ttnn.experimental.quasar.to_layout | 3 |  |  |  |  |
| ttnn.experimental.quasar.to_memory_config | 1 |  |  |  |  |

Failed, xfail and not run cases; case is the call site in the model (`ttnn_optimized_sharded_vit_quasar_395` = `ttnn_optimized_sharded_vit_quasar.py:395`), why is the device error or the mismatch:

| op | case | result | why |
|---|---|---|---|
| ttnn.experimental.quasar.softmax | ttnn_optimized_sharded_vit_quasar_395 | xfail | KernelSpec 'reader' specifies 4 DM threads, but the target architecture does not support multi-threaded kernels |
