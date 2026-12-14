# RT-DETR on Quasar

A copy of `models/demos/vision/detection/rtdetr/tt` that runs on Quasar, for bring-up on the Quasar
simulator (ttsim): one end-to-end run shows every op the model needs that Quasar cannot run yet.

Differences from the Blackhole model:

- **Dtypes** are the Blackhole model's: bfloat16 and float32 activations and weights, int32 spatial
  shapes, all of which Quasar supports. `topk_large_indices` returns uint32 indices; `embedding` takes
  them and runs on ttsim, while `slice` of them fails there, as Quasar's runtime has no uint32
  dataflow buffer yet (`is_supported_quasar`).
- **Ops** go through `qttnn` (`tt/tt_host_fallback.py`): the `ttnn.experimental.quasar` op where one
  exists, the ttnn op otherwise. The Quasar conv2d has no standalone weight preparation, so each conv
  prepares its weights on its first call and keeps the prepared tensors it returns.
- **Host fallback** (`RTDETR_HOST_FALLBACK=1`): an op whose device call raises runs on the host
  in torch, and its result goes back to the device in the layout the device op gives, so the run
  continues past it. Each one is logged as `[QSR] <op> (<device op>) at <file:line> on the host: <reason>`,
  and at exit `[QSR] ops that ran on the host:` lists them all: the work left for Quasar.

| Variable | Effect |
|---|---|
| `RTDETR_HOST_OPS=op,op@file.py:line,...` | Always run these ops, or these call sites, on the host. Use it for an op that hangs: a hang raises nothing to fall back from. Entries no call matched are listed at exit. |
| `RTDETR_HOST_FALLBACK` unset or `0` | Default. The device error is raised, with its full message and stack, and the run stops there. |
| `RTDETR_HOST_FALLBACK=1` | An op whose device call raises runs on the host and the run goes on. |
| `RTDETR_RECORD_OPS=<dir>` | Write each distinct op call to `<dir>/index.json`, to generate the per-op tests from ([tests/ops/README.md](tests/ops/README.md)). Unset: nothing is written. |
| `RTDETR_NUM_LAYERS=N` | `N` repeats of every stack of identical layers; every kernel still runs (`../common/num_layers.py`). |

## Check on Blackhole

The host fallback needs no simulator: on Blackhole the same test runs the Quasar ops, and the ones
Quasar's ops reject there fall back the same way. The Quasar conv2d hangs on Blackhole, so it runs on
the host:

```sh
# 1 layer, 2 cores
TT_METAL_CORE_GRID_OVERRIDE_TODEPRECATE=1,0 RTDETR_NUM_LAYERS=1 RTDETR_HOST_FALLBACK=1 RTDETR_HOST_OPS=conv2d \
    pytest -sv models/demos/vision/detection/rtdetr/quasar/tests/pcc/test_rtdetr.py::test_rtdetr_model
# the full grid and model; test_rtdetr_v2_model for RT-DETRv2
RTDETR_HOST_FALLBACK=1 RTDETR_HOST_OPS=conv2d pytest -sv models/demos/vision/detection/rtdetr/quasar/tests/pcc/test_rtdetr.py
```

Lowest output PCC on a Blackhole P100 (11x10), `RTDETR_HOST_FALLBACK=1 RTDETR_HOST_OPS=conv2d`:

| Grid | rtdetr_r50vd | rtdetr_v2_r50vd |
|---|---|---|
| 11x10 | 0.9962 | 0.9906 |
| 2x1, `RTDETR_NUM_LAYERS=1` | 0.9984 | not run |

On the full grid `add` at `encoder.py:353` falls back ("Invalid subtile broadcast type"): both its
operands come from the host conv2d there, a row-major one with 400 rows and a tiled one padded to 416.
It does not happen on 2 cores, and whether the device conv2d's output would avoid it is not known, as
that conv hangs on Blackhole.

## Run on ttsim

Two worker cores, one layer of each kind, on the newest ttsim (ttsim-private main): its stricter
models are closer to the hardware, and the point of the run is what Quasar cannot do yet. Use the ttsim
release named in `tt_metal/ttsim-version` only for triage (`tests/ops/README.md`, Triage).

```sh
export TT_METAL_SIMULATOR=<ttsim build>/libttsim.so   # release_qsr build, soc_descriptor.yaml beside it
export TT_METAL_SIMULATOR_HOME=<ttsim build>
export ARCH_NAME=quasar TT_METAL_SLOW_DISPATCH_MODE=1 TT_METAL_FORCE_JIT_COMPILE=1
export TT_METAL_OPERATION_TIMEOUT_SECONDS=0              # no timeout (the default), in case the environment sets one: simulated ops are slow
export TT_METAL_DISABLE_SFPLOADMACRO=1 TT_METAL_QUASAR_NOC_API_VERSION=2   # v1 hangs dataflow-buffer implicit sync on ttsim
export TT_METAL_CORE_GRID_OVERRIDE_TODEPRECATE=3,2     # end of the worker grid, which starts at [2, 2] on Quasar: a 2x1 grid
export RTDETR_NUM_LAYERS=1 RTDETR_HOST_FALLBACK=1
# On the host: the calls that abort ttsim ("killed the process" in tests/ops/STATUS_ttsim.md) and those
# whose output is wrong ("max diff" or "PCC" there): neither raises, so neither falls back
export RTDETR_HOST_OPS=addcmul@decoder.py:384,avg_pool2d@backbone.py:533,reshape@decoder.py:332
pytest -sv models/demos/vision/detection/rtdetr/quasar/tests/pcc/test_rtdetr.py::test_rtdetr_model 2>&1 | tee rtdetr_qsr.log
grep -A200 "ops that ran on the host" rtdetr_qsr.log
```

The end-to-end run on ttsim has not been run yet; the per-op tests have.

ttsim aborts the process on a feature it lacks, and a wrong result raises nothing either, so the run
puts the calls that abort ttsim or compute wrongly in the per-op tests on the host. A call site keeps its line number
only while the model's code does: after a change, take the list again from `STATUS_ttsim.md`; an
entry no call matched is listed at exit. A run that still stops on an op without falling back, a
hang or a crash, names an op to add to `RTDETR_HOST_OPS` for the next run; that op goes in the
list of Quasar gaps too.

The exit report gives the first line of each error. For an op's full error, run without
`RTDETR_HOST_FALLBACK=1`: the run stops at the first op Quasar cannot run, with its message and
stack.

Grow the run once it passes: `RTDETR_NUM_LAYERS` up, then a larger grid.

The grid override is the inclusive end coordinate of the worker grid, which starts at `[2, 2]` in
Quasar's simulator core descriptor (`tt_metal/core_descriptors/quasar_simulation_8x4_arch.yaml`) and
at `[0, 0]` on Blackhole: two cores are `3,2` on Quasar and `1,0` on Blackhole.

## Per-op tests

`tests/ops/` holds a test per op, generated from a recorded model run: each distinct call alone, the
Quasar op against the host op. How to run and regenerate them, and their last results on Blackhole and
ttsim: [tests/ops/README.md](tests/ops/README.md).
