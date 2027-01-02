# BEVFormer on Quasar

A copy of `models/experimental/bevformer` that runs on Quasar, for bring-up on the Quasar simulator
(ttsim): one end-to-end run shows every op the model needs that Quasar cannot run yet.

Differences from the Blackhole model:

- **Dtypes** follow Quasar's dtype support: there are no block-float formats, so bfloat8_b
  is bfloat16 and uint32 is int32. A bfloat16 tile takes 2048 B against bfloat8_b's 1088 B, so the L1 plan
  is retuned: every FPN level's convs keep their activations in DRAM, conv weights are single-buffered, and
  the backbone's 1x1 matmuls take smaller weight blocks. Matmuls and convs run at HiFi2.
- **Index ops**: `embedding` and `fused_msda` take only uint32 today, and the fork has no int32 `remainder` or
  `div(rounding_mode="floor")`, so with int32 indices these calls run on the host. That is a gap in the ops.
- **Row indexes** of the spatial cross-attention are computed in float32. A float32 `sum` on Quasar truncates to 10
  mantissa bits and gives neighbouring rows, so on ttsim `sum@tt_spatial_cross_attention.py:360` runs on the host.
- **MSDA** puts its value and output in L1 when they fit, as on Blackhole. The query that tells whether they fit refuses
  Quasar until `fused_msda` is ported, which counts as not fitting: until then they are in DRAM.
- **Ops** go through `qttnn` (`tt/tt_host_fallback.py`): the `ttnn.experimental.quasar` op where one
  exists, the ttnn op otherwise.
- **Host fallback** (`BEVFORMER_HOST_FALLBACK=1`): an op whose device call raises runs on the host
  with its ttnn golden function (or torch code of the port where ttnn has none), and its result goes back to the device in the layout the device op gives, so the run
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
the host.

```sh
# base, 1 layer, 2 cores
TT_METAL_CORE_GRID_OVERRIDE_TODEPRECATE=1,0 BEVFORMER_VARIANT=base BEVFORMER_NUM_LAYERS=1 BEVFORMER_HOST_FALLBACK=1 \
    BEVFORMER_HOST_OPS=conv2d pytest -sv models/experimental/bevformer/quasar/tests/pcc/test_bevformer.py
# the full grid; BEVFORMER_VARIANT=tiny|small|base
BEVFORMER_VARIANT=base BEVFORMER_HOST_FALLBACK=1 BEVFORMER_HOST_OPS=conv2d \
    pytest -sv models/experimental/bevformer/quasar/tests/pcc/test_bevformer.py
```

Lowest output PCC on a Blackhole P150 (11x10), `BEVFORMER_HOST_FALLBACK=1 BEVFORMER_HOST_OPS=conv2d`:

| Grid | tiny | small | base |
|---|---|---|---|
| 11x10 | 0.9975 | 0.9944 | 0.9966 |
| 2x1, `BEVFORMER_NUM_LAYERS=1` | 0.9995 | not run | 0.9994 |

## Run on ttsim

Two worker cores, one layer of each kind, base, on the newest ttsim (ttsim-private main): its stricter
models are closer to the hardware, and the point of the run is what Quasar cannot do yet. The release
`tt_metal/ttsim-version` names is for triage only (`tests/ops/README.md`, Triage).

```sh
export TT_METAL_SIMULATOR=<ttsim build>/libttsim.so   # release_qsr build, soc_descriptor.yaml beside it
export TT_METAL_SIMULATOR_HOME=<ttsim build>
export ARCH_NAME=quasar TT_METAL_SLOW_DISPATCH_MODE=1   # leave TT_METAL_FORCE_JIT_COMPILE unset: any value forces a full rebuild
export TT_METAL_OPERATION_TIMEOUT_SECONDS=0              # no timeout (the default), in case the environment sets one: simulated ops are slow
export TT_METAL_DISABLE_SFPLOADMACRO=1 TT_METAL_QUASAR_NOC_API_VERSION=2   # v1 hangs dataflow-buffer implicit sync on ttsim
export TT_METAL_CORE_GRID_OVERRIDE_TODEPRECATE=3,2     # end of the worker grid, which starts at [2, 2] on Quasar: a 2x1 grid
export BEVFORMER_VARIANT=base BEVFORMER_NUM_LAYERS=1 BEVFORMER_HOST_FALLBACK=1
# On the host: the calls that abort ttsim ("killed the process" in tests/ops/STATUS_ttsim.md) and those
# whose output is wrong ("max diff", "rms diff", "PCC" or "whole numbers differ" there): neither raises, so neither falls back.
# conv2d is there for speed: it is right on ttsim, but one 928x1600 stem call takes 16 minutes
export BEVFORMER_HOST_OPS=conv2d@tt_common.py:645,linear@tt_common.py:144,linear@tt_common.py:222,linear@tt_common.py:608,\
sigmoid@tt_nms_free_coder.py:288,sum@tt_spatial_cross_attention.py:360,where@tt_head.py:106,\
where@tt_nms_free_coder.py:305,where@tt_nms_free_coder.py:306
# -p no:timeout: one simulated op can take minutes, past pytest.ini's 300 s for the whole test, and a timeout
# marker on the test beats --timeout=0
pytest -sv -p no:timeout models/experimental/bevformer/quasar/tests/pcc/test_bevformer.py 2>&1 | tee bevformer_qsr.log
grep -A200 "ops that ran on the host" bevformer_qsr.log
```

ttsim aborts the process on a feature it lacks, and a wrong output raises nothing either, so the run
puts the calls that abort ttsim or give a wrong output in the per-op tests on the host. A call site
keeps its line number only while the model's code does: after a change, take the list again from `STATUS_ttsim.md`; an
entry no call matched is listed at exit. A run that still stops on an op without falling back, a
hang or a crash, names an op to add to `BEVFORMER_HOST_OPS` for the next run; that op goes in the
list of Quasar gaps too:

```sh
# A conv2d that hangs at tt_common.py:645: that call, or every conv2d, on the host.
BEVFORMER_HOST_OPS=conv2d@tt_common.py:645 pytest -sv models/experimental/bevformer/quasar/tests/pcc/test_bevformer.py
BEVFORMER_HOST_OPS=conv2d pytest -sv models/experimental/bevformer/quasar/tests/pcc/test_bevformer.py
```

The exit report gives the first line of each error. For an op's full error, run without
`BEVFORMER_HOST_FALLBACK=1`: the run stops at the first op Quasar cannot run, with its message and
stack:

```sh
BEVFORMER_HOST_FALLBACK=0 BEVFORMER_HOST_OPS=conv2d \
    pytest -sv models/experimental/bevformer/quasar/tests/pcc/test_bevformer.py
```

Lowest output PCC of that run on ttsim-private e21a50a6: tiny 0.9999, base 0.9999.

Quasar always takes the reduced-grid plan (`tt_common.reduced_grid`): one camera at a time, activations in DRAM and
sliced convs. The L1 plan needs 110 cores (`FULL_GRID_CORES`) and Quasar has at most 32, so only Blackhole
runs it: height- and block-sharded backbone convs over several cameras, the DCNs' sharded input, the 1x1 convs' L1
outputs and the L1 max pool. Grow the run once it passes:
`BEVFORMER_NUM_LAYERS` up, then a larger grid.

The grid override is the inclusive end coordinate of the worker grid, which starts at `[2, 2]` in
Quasar's simulator core descriptor (`tt_metal/core_descriptors/quasar_simulation_8x4_arch.yaml`) and
at `[0, 0]` on Blackhole: two cores are `3,2` on Quasar and `1,0` on Blackhole.

## Per-op tests

`tests/ops/` holds a test per op, generated from a recorded model run: each distinct call alone, the
Quasar op against the host op. How to run and regenerate them, and their last results on Blackhole and
ttsim: [tests/ops/README.md](tests/ops/README.md).
