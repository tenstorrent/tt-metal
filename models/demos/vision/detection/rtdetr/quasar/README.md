# RT-DETR on Quasar

A copy of `models/demos/vision/detection/rtdetr/tt` that runs on Quasar, for bring-up on the Quasar
simulator (ttsim): one end-to-end run shows every op the model needs that Quasar cannot run yet.

Differences from the Blackhole model:

- **Dtypes**: the uint32 indices of `topk_large_indices` are cast to int32, as Quasar will not support
  uint32. bfloat16, float32 and int32 stay as they are; the Blackhole model has no block-float tensors.
- **Ops** go through `qttnn` (`tt/tt_host_fallback.py`): the `ttnn.experimental.quasar` op where one
  exists, the ttnn op otherwise. The Quasar conv2d has no standalone weight preparation, so each conv
  prepares its weights on its first call and keeps the prepared tensors it returns.
- **L1**: a Quasar core has more L1 than a Blackhole one, so on 2 cores the decoder would keep the
  `grid_sample` output there and leave no room for the next `multiply`, whose output is padded to tiles.
  The decoder sizes that output for the padded product (`decoder.py`, `sampled_values`).
- **Host fallback** (`RTDETR_HOST_FALLBACK=1`): an op whose device call raises runs on the host, with the
  op's ttnn golden function, and its result goes back to the device in the layout the device op gives, so
  the run continues past it. Only `topk_large_indices`, which has no golden, has torch code of its own.
  Each one is logged as `[QSR] <op> (<device op>) at <file:line> on the host: <reason>`, and at exit
  `[QSR] ops that ran on the host:` lists them all: the work left for Quasar.

| Variable | Effect |
|---|---|
| `RTDETR_HOST_OPS=op,op@file.py:line,...` | Always run these ops, or these call sites, on the host. Use it for an op that hangs: a hang raises nothing to fall back from. Entries no call matched are listed at exit. |
| `RTDETR_HOST_FALLBACK` unset or `0` | Default. The device error is raised, with its full message and stack, and the run stops there. |
| `RTDETR_HOST_FALLBACK=1` | An op whose device call raises runs on the host and the run goes on. |
| `RTDETR_RECORD_OPS=<dir>` | Write each distinct op call to `<dir>/index.json`, to generate the per-op tests from ([tests/ops/README.md](tests/ops/README.md)). Unset: nothing is written. |
| `RTDETR_NUM_LAYERS=N` | `N` repeats of every stack of identical layers; every kernel still runs (`../common/num_layers.py`). |

## Check on Blackhole

The host fallback needs no simulator: on Blackhole the same test runs the Quasar ops, and the ones
that raise there fall back the same way. The Quasar conv2d hangs on Blackhole, so it runs on the host:

```sh
# 1 layer, 2 cores
TT_METAL_CORE_GRID_OVERRIDE_TODEPRECATE=1,0 RTDETR_NUM_LAYERS=1 RTDETR_HOST_FALLBACK=1 RTDETR_HOST_OPS=conv2d \
    pytest -sv models/demos/vision/detection/rtdetr/quasar/tests/pcc/test_rtdetr.py::test_rtdetr_model
# the full grid and model; test_rtdetr_v2_model for RT-DETRv2
RTDETR_HOST_FALLBACK=1 RTDETR_HOST_OPS=conv2d pytest -sv models/demos/vision/detection/rtdetr/quasar/tests/pcc/test_rtdetr.py
```

Lowest output PCC on Blackhole, `RTDETR_HOST_FALLBACK=1 RTDETR_HOST_OPS=conv2d` (the test asks for 0.95):

| Grid | rtdetr_r50vd | rtdetr_v2_r50vd |
|---|---|---|
| full (11x10) | 0.9961 | 0.9923 |
| 2x1, `RTDETR_NUM_LAYERS=1` | 0.9984 | not run |

What falls back there:

| Op | Call site | Why |
|---|---|---|
| `embedding` | `model.py:361`, `:368` | "Input must be UINT32 or BFLOAT16": it refuses the int32 indices. A Quasar gap too. |
| `softmax` | `decoder.py:367` | The Quasar kernels use several data-movement threads, which Blackhole lacks. Runs on ttsim. |
| `add`, full grid only | `encoder.py:353` | "Invalid subtile broadcast type": both operands come from the host conv2d, a row-major one with 400 rows and a tiled one padded to 416. |

## Run on ttsim

Two worker cores, one layer of each kind, on the newest ttsim (ttsim-private main): its stricter
models are closer to the hardware, and the point of the run is what Quasar cannot do yet. Use the ttsim
release named in `tt_metal/ttsim-version` only for triage (`tests/ops/README.md`, Triage).

```sh
export TT_METAL_SIMULATOR=<ttsim build>/libttsim.so   # release_qsr build, soc_descriptor.yaml beside it
export TT_METAL_SIMULATOR_HOME=<ttsim build>
export ARCH_NAME=quasar TT_METAL_SLOW_DISPATCH_MODE=1
export TT_METAL_OPERATION_TIMEOUT_SECONDS=0              # no timeout (the default), in case the environment sets one: simulated ops are slow
export TT_METAL_DISABLE_SFPLOADMACRO=1 TT_METAL_QUASAR_NOC_API_VERSION=2   # v1 hangs dataflow-buffer implicit sync on ttsim
export TT_METAL_CORE_GRID_OVERRIDE_TODEPRECATE=3,2     # end of the worker grid, which starts at [2, 2] on Quasar: a 2x1 grid
export RTDETR_NUM_LAYERS=1 RTDETR_HOST_FALLBACK=1
# On the host: the calls that abort ttsim ("killed the process" in tests/ops/STATUS_ttsim.md), as nothing
# falls back from an abort
export RTDETR_HOST_OPS=addcmul@decoder.py:386,avg_pool2d@backbone.py:533
# --timeout=0: the run takes about 16 minutes, over pytest.ini's limit
pytest -sv --timeout=0 models/demos/vision/detection/rtdetr/quasar/tests/pcc/test_rtdetr.py::test_rtdetr_model 2>&1 | tee rtdetr_qsr.log
grep -A200 "ops that ran on the host" rtdetr_qsr.log
```

Measured on ttsim 20635b9c with the settings above, in about 16 minutes: the test passes, lowest output
PCC 0.9981. Besides the two calls of `RTDETR_HOST_OPS`, these ran on the host:

| Op | Call site | Why |
|---|---|---|
| `conv2d` | `backbone.py:709` | The 1D matmul takes only RELU as a fused activation; these calls fuse SILU. |
| `embedding` | `model.py:361`, `:368` | Refuses int32 indices. |
| `linear` | `decoder.py:347` | The bias is added with a binary op that refuses float32 + bfloat16. |
| `sum` | `decoder.py:292` | A data-movement kernel is both producer and consumer of a dataflow buffer. |
| `to_layout` | `encoder.py:173`, `:267` | The same, for a sharded output. |
| `topk_large_indices` | `model.py:354` | Blackhole only. |
| `typecast` | `model.py:356` | uint32 input: Quasar has no uint32 buffers. |

Causes and fixes: [tests/ops/STATUS_ttsim.md](tests/ops/STATUS_ttsim.md), Triage.

A call site keeps its line number only while the model's code does: after a change, take the list again
from `STATUS_ttsim.md`; an entry no call matched is listed at exit. A run that stops on an op without
falling back, a hang or a crash, names an op to add to `RTDETR_HOST_OPS` for the next run; that op goes in
the list of Quasar gaps too.

The exit report gives the first line of each error. For an op's full error, run without
`RTDETR_HOST_FALLBACK=1`: the run stops at the first op Quasar cannot run, with its message and
stack.

Grow the run by raising `RTDETR_NUM_LAYERS`, then with a larger grid.

The grid override is the inclusive end coordinate of the worker grid, which starts at `[2, 2]` in
Quasar's simulator core descriptor (`tt_metal/core_descriptors/quasar_simulation_8x4_arch.yaml`) and
at `[0, 0]` on Blackhole: two cores are `3,2` on Quasar and `1,0` on Blackhole.

## Per-op tests

`tests/ops/` holds a test per op, generated from a recorded model run: each distinct call alone, the
Quasar op against the host op. How to run and regenerate them, and their last results on Blackhole and
ttsim: [tests/ops/README.md](tests/ops/README.md).
