# moe_grouped_topk (fork)

- Source: `ttnn/cpp/ttnn/operations/experimental/deepseek_prefill/moe_grouped_topk`
- Source SHA: `b4ef7e1f7746a1c6c653ef02a26c06006bea7df8`
- Python: `ttnn.bringup.*` (was `ttnn.experimental.deepseek_prefill.*`)
- Forked for: qwen3_8_flash_next perf-e4
- Used by: qwen3_8_flash_next

Mechanical fork changes (fork_op.py): namespace `ttnn::operations::bringup`, CMake target `ttnn_op_bringup_moe_grouped_topk`, kernel paths and includes pointing at this folder, Python prefix `ttnn.bringup.`.

## Changes

<!-- One entry per change, newest last:
### <short title>
- What: the change, and the switch or argument that turns it on (default = source behaviour).
- Why: the symptom it fixes or the feature it adds.
- Needed by: <model> <task>
- Files: <paths inside this folder>
-->

### `score_func="exp"`: softmax-normalized top-k routers
- What: a third router activation, `score_func="exp"` (`ScoreFunc::Exp`, kernel `SCORE_FUNC_EXP`): accurate `exp_tile`
  on the fp32 DEST. With `n_groups=1` and a zero bias, the op's normalized weights are exp(x_i) / sum over the chosen
  exp(x_j), i.e. the softmax over the k chosen logits, which is what a softmax-then-top-k-renormalize router computes;
  the top-k of exp(x) is the top-k of x. Default `"sigmoid"`: the program, kernels and args are unchanged when it is off
  (the new branch is an `if constexpr` on the existing `score_func` compile-time arg, already in the program hash).
- Why: Qwen3.8-Flash-Next's router (top-10 of 512, renormalized) took 6 launches a layer (topk, softmax, sum as
  clone / fill_pad / reduce, divide) plus a uint32 -> uint16 typecast of the ids for dispatch; this op returns bf16
  weights and uint16 ids in one launch.
- Limits: no max subtraction, so logits must stay below ~88 (fp32 exp overflow); the normalization is the op's (FPU row
  reduce, SFPU reciprocal, FPU broadcast multiply), bf16 output weights.
- Needed by: qwen3_8_flash_next perf-e4
- Files: device/kernels/compute/moe_gate_common_compute.hpp, device/moe_grouped_topk_device_operation.hpp,
  moe_grouped_topk.cpp, moe_grouped_topk_nanobind.cpp
