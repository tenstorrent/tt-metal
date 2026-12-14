# BEVFormer on Quasar

A copy of `models/experimental/bevformer` that runs on Quasar, for bring-up on the Quasar simulator
(ttsim): one end-to-end run shows every op the model needs that Quasar cannot run yet.

Differences from the Blackhole model:

- **Dtypes** follow Quasar's dtype support: no block-float formats, so weights are bfloat16
  (`CONV_WEIGHT_DTYPE`), with the L1 plan adjusted for the larger weights.
- **Ops** go through `qttnn` (`tt/tt_host_fallback.py`): the `ttnn.experimental.quasar` op where one
  exists, the ttnn op otherwise.
- **Host fallback** (`BEVFORMER_HOST_FALLBACK=1`): an op whose device call raises runs on the host
  in torch, and its result goes back to the device in the layout the device op gives, so the run
  continues past it. Each one is
  logged as `[QSR] <op> (<device op>) at <file:line> on the host: <reason>`, and at exit
  `[QSR] ops that ran on the host:` lists them all: the work left for Quasar.

| Variable | Effect |
|---|---|
| `BEVFORMER_HOST_OPS=op,op@file.py:line,...` | Always run these ops, or these call sites, on the host. Use it for an op that hangs: a hang raises nothing to fall back from. Entries no call matched are listed at exit. |
| `BEVFORMER_HOST_FALLBACK` unset or `0` | Default. The device error is raised, with its full message and stack, and the run stops there. |
| `BEVFORMER_HOST_FALLBACK=1` | An op whose device call raises runs on the host and the run goes on. |
| `BEVFORMER_RECORD_OPS=<dir>` | Write each distinct op call to `<dir>/index.json`, to generate the per-op tests from ([tests/ops/README.md](tests/ops/README.md)). Unset: nothing is written. |
| `BEVFORMER_NUM_LAYERS=N` | First `N` encoder and decoder layers and `N` repeats per ResNet layer; every kernel still runs (see `../README.md`). |
| `BEVFORMER_VARIANT=tiny\|small\|base` | Model size. |

## Check on Blackhole

The host fallback needs no simulator: on Blackhole the same test runs the Quasar ops, and the ones
Quasar's ops reject there fall back the same way. The Quasar conv2d hangs on Blackhole, so it runs on
the host:

```sh
# base, 1 layer, 2 cores
TT_METAL_CORE_GRID_OVERRIDE_TODEPRECATE=1,0 BEVFORMER_VARIANT=base BEVFORMER_NUM_LAYERS=1 BEVFORMER_HOST_FALLBACK=1 \
    BEVFORMER_HOST_OPS=conv2d pytest -sv models/experimental/bevformer/quasar/tests/pcc/test_bevformer.py
# the full grid; BEVFORMER_VARIANT=tiny|small|base
BEVFORMER_VARIANT=base BEVFORMER_HOST_FALLBACK=1 BEVFORMER_HOST_OPS=conv2d \
    pytest -sv models/experimental/bevformer/quasar/tests/pcc/test_bevformer.py
```

Lowest output PCC on a Blackhole P100 (11x10), `BEVFORMER_HOST_FALLBACK=1 BEVFORMER_HOST_OPS=conv2d`:

| Grid | tiny | small | base |
|---|---|---|---|
| 11x10 | 0.9975 | 0.9943 | 0.9960 |
| 2x1, `BEVFORMER_NUM_LAYERS=1` | 0.9995 | not run | 0.9994 |

## Run on ttsim

Two worker cores, one layer of each kind, base, on the newest ttsim (ttsim-private main): its stricter
models are closer to the hardware, and the point of the run is what Quasar cannot do yet. The release
`tt_metal/ttsim-version` names is for triage only (`tests/ops/README.md`, Triage).

```sh
export TT_METAL_SIMULATOR=<ttsim build>/libttsim.so   # release_qsr build, soc_descriptor.yaml beside it
export TT_METAL_SIMULATOR_HOME=<ttsim build>
export ARCH_NAME=quasar TT_METAL_SLOW_DISPATCH_MODE=1 TT_METAL_FORCE_JIT_COMPILE=1
export TT_METAL_OPERATION_TIMEOUT_SECONDS=0              # no timeout (the default), in case the environment sets one: simulated ops are slow
export TT_METAL_DISABLE_SFPLOADMACRO=1 TT_METAL_QUASAR_NOC_API_VERSION=1
export TT_METAL_CORE_GRID_OVERRIDE_TODEPRECATE=3,2     # end of the worker grid, which starts at [2, 2] on Quasar: a 2x1 grid
export BEVFORMER_VARIANT=base BEVFORMER_NUM_LAYERS=1 BEVFORMER_HOST_FALLBACK=1
# The calls that abort or hang ttsim ("killed the process" or "hang" in tests/ops/STATUS_ttsim.md), on the host
export BEVFORMER_HOST_OPS=concat@tt_resnet.py:1147,concat@tt_temporal_self_attention.py:45,\
conv2d@tt_common.py:645,cumsum@tt_spatial_cross_attention.py:319,linear@tt_common.py:144,\
linear@tt_common.py:222,linear@tt_common.py:608,matmul@tt_nms_free_coder.py:91,max_pool2d@tt_resnet.py:1174,\
reshape@tt_ms_deformable_attention.py:531,softmax@tt_ms_deformable_attention.py:532,\
softmax@tt_ms_deformable_attention.py:85,to_layout@tt_spatial_cross_attention.py:323,where@tt_head.py:106,\
where@tt_nms_free_coder.py:307,where@tt_nms_free_coder.py:308
pytest -sv models/experimental/bevformer/quasar/tests/pcc/test_bevformer.py 2>&1 | tee bevformer_qsr.log
grep -A200 "ops that ran on the host" bevformer_qsr.log
```

ttsim aborts the process on a feature it lacks, which raises nothing to fall back from, so the run
puts the calls that abort or hang it in the per-op tests on the host. A call site keeps its line number
only while the model's code does: after a change, take the list again from `STATUS_ttsim.md`; an
entry no call matched is listed at exit. A run that still stops on an op without falling back, a
hang or a crash, names an op to add to `BEVFORMER_HOST_OPS` for the next run; that op goes in the
list of Quasar gaps too:

```sh
# The Quasar conv2d hangs at tt_resnet.py:674: that call, or every conv2d, on the host.
BEVFORMER_HOST_OPS=conv2d@tt_resnet.py:674 pytest -sv models/experimental/bevformer/quasar/tests/pcc/test_bevformer.py
BEVFORMER_HOST_OPS=conv2d pytest -sv models/experimental/bevformer/quasar/tests/pcc/test_bevformer.py
```

The exit report gives the first line of each error. For an op's full error, run without
`BEVFORMER_HOST_FALLBACK=1`: the run stops at the first op Quasar cannot run, with its message and
stack:

```sh
BEVFORMER_HOST_FALLBACK=0 BEVFORMER_HOST_OPS=conv2d \
    pytest -sv models/experimental/bevformer/quasar/tests/pcc/test_bevformer.py
```

Grow the run once it passes: `BEVFORMER_NUM_LAYERS` up, then a larger grid.

The grid override is the inclusive end coordinate of the worker grid, which starts at `[2, 2]` in
Quasar's simulator core descriptor (`tt_metal/core_descriptors/quasar_simulation_8x4_arch.yaml`) and
at `[0, 0]` on Blackhole: two cores are `3,2` on Quasar and `1,0` on Blackhole.

## Per-op tests

`tests/ops/` holds a test per op, generated from a recorded model run: each distinct call alone, the
Quasar op against the host op. How to run and regenerate them, and their last results on Blackhole and
ttsim: [tests/ops/README.md](tests/ops/README.md).
