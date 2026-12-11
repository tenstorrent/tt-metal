# ViT Quasar per-op tests on blackhole

All 31 cases: 30 passed, 1 xfail, 0 failed, 0 skipped, 0 not run.
Last run: 2026-12-11, commit 88b1d7cd124, grid end 1,0, 31 cases; the others keep their result from an earlier run.

- passed: the device output matches the host output.
- xfail: the device op raised the error it raised in the recorded run, a known Quasar gap.
- failed: the device op raised another error, or its output differs from the host's.
- skipped: not run on the device; the generated tests skip an op or call site in `VIT_HOST_OPS`.
- not run: no result, the run was killed or crashed before the case (ttsim aborts the process on
  an unsupported feature).

Cases per op:

| op | passed | xfail | failed | skipped | not run |
|---|---|---|---|---|---|
| add | 1 |  |  |  |  |
| concat | 1 |  |  |  |  |
| concatenate_heads | 1 |  |  |  |  |
| fold | 1 |  |  |  |  |
| gelu | 1 |  |  |  |  |
| layer_norm | 2 |  |  |  |  |
| linear | 6 |  |  |  |  |
| matmul | 2 |  |  |  |  |
| multiply_ | 1 |  |  |  |  |
| permute | 2 |  |  |  |  |
| reallocate | 2 |  |  |  |  |
| reshape | 3 |  |  |  |  |
| slice | 3 |  |  |  |  |
| softmax |  | 1 |  |  |  |
| to_layout | 3 |  |  |  |  |
| to_memory_config | 1 |  |  |  |  |

Failed, xfail and not run cases; case is the call site in the model (`ttnn_optimized_sharded_vit_quasar_395` = `ttnn_optimized_sharded_vit_quasar.py:395`), why is the device error or the mismatch:

| op | case | result | why |
|---|---|---|---|
| softmax | ttnn_optimized_sharded_vit_quasar_395 | xfail | KernelSpec 'reader' specifies 4 DM threads, but the target architecture does not support multi-threaded kernels |
