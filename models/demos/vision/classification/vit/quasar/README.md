# ViT on Quasar

A copy of the Blackhole sharded ViT (`blackhole/tt/ttnn_optimized_sharded_vit_bh.py`) that runs on
Quasar, for bring-up on the Quasar simulator (ttsim): one end-to-end run shows every op the model
needs that Quasar cannot run yet.

Differences from the Blackhole model:

- **Dtypes** follow Quasar's dtype support: no block-float formats, so weights and activations are
  bfloat16 instead of bfloat8_b. Matmuls run at HiFi2: the LoFi default they get with a program
  config reads only the top mantissa bits of a bfloat16 operand.
- **Ops** go through `qttnn` (`tt/tt_host_fallback.py`): the `ttnn.experimental.quasar` op where one
  exists (linear, matmul, add, multiply_, softmax, fold, reshape, slice, to_layout, to_memory_config,
  reallocate), the ttnn op otherwise (layer_norm, gelu, permute, concat and the head split and
  concatenation).
- **GELU** runs after ff1 instead of fused into it: the Quasar 2D matmul fuses only RELU.
- **Softmax** is the Quasar `softmax`, which has no in-place form and no program config, so the
  scores are freed after it. It rejects sharded scores, which a grid that runs from L1 gives.
- **Host fallback** (`VIT_HOST_FALLBACK=1`): an op whose device call raises runs on the host in
  torch, and its result goes back to the device in the layout and placement the device op gives, so
  the run continues past it. Each one is logged as `[QSR] <op> (<device op>) at <file:line> on the host: <reason>`,
  and at exit `[QSR] ops that ran on the host:` lists them all: the work left for Quasar.

| Variable | Effect |
|---|---|
| `VIT_HOST_OPS=op,op@file.py:line,...` | Always run these ops, or these call sites, on the host, e.g. `VIT_HOST_OPS=softmax` or `VIT_HOST_OPS=linear@ttnn_optimized_sharded_vit_quasar.py:349`. Use it for an op that hangs: a hang raises nothing to fall back from. Entries no call matched are listed at exit. Unset: every op runs on the device. |
| `VIT_HOST_FALLBACK` unset or `0` | Default. The device error is raised, with its full message and stack, and the run stops there. |
| `VIT_HOST_FALLBACK=1` | An op whose device call raises runs on the host and the run goes on. |
| `VIT_RECORD_OPS=<dir>` | Write each distinct op call to `<dir>/index.json`, to generate the per-op tests from ([tests/ops/README.md](tests/ops/README.md)). Unset: nothing is written. |

The variables are read when the model is imported: set them before starting pytest.

The model has one size (`google/vit-base-patch16-224`, 12 layers, batch 10) and no knob for fewer
layers. It fits the grid it gets. Every activation lives in DRAM, and the heads are split with
reshape, permute and slice instead of `split_query_key_value_and_split_heads`, when the L1 of a core
cannot hold its ff1 output or a core row holds more than one image (fewer than 10 rows): two cores
among them. Otherwise the activations are sharded in L1.

## Check on Blackhole

The host fallback needs no simulator: on Blackhole the same test runs the Quasar ops, and the ones
Quasar's ops reject there fall back the same way. On Blackhole only the softmax falls back: it
rejects the sharded scores of the full grid ("Quasar softmax does not support sharded input"), and
on 2 cores its kernel needs the multi-threaded data movement Blackhole lacks ("KernelSpec 'reader'
specifies 4 DM threads, but the target architecture does not support multi-threaded kernels").

```sh
# 2 cores, as on ttsim
TT_METAL_CORE_GRID_OVERRIDE_TODEPRECATE=1,0 VIT_HOST_FALLBACK=1 \
    pytest -sv models/demos/vision/classification/vit/quasar/tests/pcc/test_ttnn_optimized_sharded_vit_quasar.py
# the full grid
VIT_HOST_FALLBACK=1 pytest -sv models/demos/vision/classification/vit/quasar/tests/pcc/test_ttnn_optimized_sharded_vit_quasar.py
```

PCC against torch on a Blackhole with an 11x10 grid, `VIT_HOST_FALLBACK=1` (`test_vit`: the lowest
of the 10 images). "Every op on the host" sets `VIT_HOST_OPS` to every op `tt/tt_host_fallback.py`
registers. The Blackhole model, bfloat8_b, for comparison:

| Test | Threshold | 11x10 | 2x1 | 11x10, every op on the host | Blackhole model, 11x10 |
|---|---|---|---|---|---|
| test_vit_patch_embeddings | 0.999 | 0.99997 | 0.99997 | 0.99999 | 0.99985 |
| test_vit_embeddings | 0.999 | 0.99995 | 0.99995 | 0.99999 | 0.99982 |
| test_vit_attention | 0.999 | 0.99984 | 0.99984 | 0.99997 | 0.99908 |
| test_vit_mlp | 0.999 | 0.99995 | 0.99995 | 0.99999 | 0.99977 |
| test_vit_layer | 0.99 | 0.99989 | 0.99988 | 0.99998 | 0.99883 |
| test_vit_encoder | 0.96 | 0.99703 | 0.99631 | 0.99976 | 0.97992 |
| test_vit | 0.95 | 0.99928 | 0.99886 | 0.99995 | 0.98468 |

Each op alone on the host, the others on the device (`VIT_HOST_OPS=<op>`, one run per op, 11x10),
passes every test too: the device ops take the host results as placed.

## Run on ttsim

Two worker cores, on the newest ttsim (ttsim-private main): its stricter models are closer to the hardware,
and the point of the run is what Quasar cannot do yet. The release `tt_metal/ttsim-version` names is for
triage only (`tests/ops/README.md`, Triage).

```sh
export TT_METAL_SIMULATOR=<ttsim build>/libttsim.so   # release_qsr build, soc_descriptor.yaml beside it
export TT_METAL_SIMULATOR_HOME=<ttsim build>
export ARCH_NAME=quasar TT_METAL_SLOW_DISPATCH_MODE=1 TT_METAL_FORCE_JIT_COMPILE=1
export TT_METAL_OPERATION_TIMEOUT_SECONDS=0              # no timeout (the default), in case the environment sets one: simulated ops are slow
export TT_METAL_DISABLE_SFPLOADMACRO=1 TT_METAL_QUASAR_NOC_API_VERSION=2   # v1 hangs dataflow-buffer implicit sync on ttsim
export TT_METAL_CORE_GRID_OVERRIDE_TODEPRECATE=3,2     # end of the worker grid, which starts at [2, 2] on Quasar: a 2x1 grid
export VIT_HOST_FALLBACK=1
pytest -sv "models/demos/vision/classification/vit/quasar/tests/pcc/test_ttnn_optimized_sharded_vit_quasar.py::test_vit" 2>&1 | tee vit_qsr.log
grep -A100 "ops that ran on the host" vit_qsr.log
```

The other tests of the file run one part of the model each (patch embeddings, embeddings, attention,
MLP, one layer, the encoder): a shorter run to start with. Run one test per pytest process: each test
opens the device again, and on ttsim the first program after a reopen in the same process hangs.

`TT_METAL_DISABLE_SFPLOADMACRO` keeps kernels off SFPLOADMACRO, which ttsim does not implement.
`TT_METAL_QUASAR_NOC_API_VERSION=2` (the default) is set in case the environment sets 1: under v1
dataflow-buffer implicit sync never completes on ttsim and the softmax hangs.

ttsim aborts the process on a feature it lacks, which raises nothing to fall back from. Run the
per-op tests on ttsim first (`tests/ops/README.md`, step 4): a case that "killed the process" in
`tests/ops/STATUS_ttsim.md`, which that run writes, names a call site, and `VIT_HOST_OPS=<op>@<file>:<line>,...` puts those calls on the host for the end-to-end
run. A call site keeps its line number only while the model's code does: after a change, take the
list again; an entry no call matched is listed at exit. A run that still stops on an op without
falling back, a hang or a crash, names an op to add to `VIT_HOST_OPS` for the next run; that op goes
in the list of Quasar gaps too:

```sh
# An op that hangs (the softmax on ttsim main from f9259339, tests/ops/triage.json): every call of it on the host.
VIT_HOST_OPS=softmax pytest -sv "models/demos/vision/classification/vit/quasar/tests/pcc/test_ttnn_optimized_sharded_vit_quasar.py::test_vit"
```

The exit report gives the first line of each error. For an op's full error, run without
`VIT_HOST_FALLBACK=1`: the run stops at the first op Quasar cannot run, with its message and stack:

```sh
VIT_HOST_FALLBACK=0 pytest -sv "models/demos/vision/classification/vit/quasar/tests/pcc/test_ttnn_optimized_sharded_vit_quasar.py::test_vit"
```

Grow the run once it passes: a larger grid.

The grid override is the inclusive end coordinate of the worker grid, which starts at `[2, 2]` in
Quasar's simulator core descriptor (`tt_metal/core_descriptors/quasar_simulation_8x4_arch.yaml`) and
at `[0, 0]` on Blackhole: two cores are `3,2` on Quasar and `1,0` on Blackhole.

## Per-op tests

`tests/ops/` holds a test per op, generated from a recorded model run (`test_vit`, 2 cores): each
distinct call alone, the Quasar op against the host op. On Blackhole 30 of the 31 cases pass and the
softmax is an xfail, its known Blackhole error. On ttsim (3,2) 30 pass and the softmax hangs: a tt-metal
bug, `tests/ops/triage.json` gives the cause. How to run
and regenerate them, and their last results: [tests/ops/README.md](tests/ops/README.md).
