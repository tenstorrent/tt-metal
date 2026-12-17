# Vanilla UNet on Quasar

A copy of `models/demos/vision/segmentation/vanilla_unet` that runs on Quasar, for bring-up on the Quasar
simulator (ttsim): one end-to-end run shows every op the model needs that Quasar cannot run yet.

Differences from the Blackhole model:

- **Dtypes** follow Quasar's dtype support: no block-float formats, so the conv and upconv weights and the
  activations that were bfloat8_b are bfloat16 (`tt/config.py`, `tt/model.py`). The convs that ran LoFi run
  HiFi2, the fidelity the Blackhole model gives encoders 1-3 below full depth; LoFi on bfloat16 is not
  measured.
- **Ops** go through `qttnn` (`tt/tt_host_fallback.py`): the `ttnn.experimental.quasar` op where one
  exists, the ttnn op otherwise. `tt/builder.py` is a copy of `models/tt_cnn/tt/builder.py`, the conv and
  pool wrappers the model builds on, routed the same way.
- **Host fallback** (`VANILLA_UNET_HOST_FALLBACK=1`): an op whose device call raises runs on the host
  in torch, and its result goes back to the device in the layout the device op gives, so the run
  continues past it. Each one is logged as `[QSR] <op> (<device op>) at <file:line> on the host: <reason>`,
  and at exit `[QSR] ops that ran on the host:` lists them all: the work left for Quasar.

On a grid without an 8x8 block of workers (`reduced_grid()` in `tt/config.py`; Quasar's 8x4 is one) the
model runs from DRAM, as the Blackhole model does on such a grid ([Reduced grid](../README.md#reduced-grid)).
The 8x8 L1 plan of a larger grid is the Blackhole one with bfloat16 in place of bfloat8_b, not retuned: on
a Blackhole 11x10 grid some of its convs then outgrow L1 (below).

| Variable | Effect |
|---|---|
| `VANILLA_UNET_HOST_OPS=op,op@file.py:line,...` | Always run these ops, or these call sites, on the host, e.g. `conv2d` or `max_pool2d@model.py:136`. Use it for an op that hangs or aborts ttsim, or gives a wrong output: none of them raises anything to fall back from. Entries no call matched are listed at exit. Unset: none. |
| `VANILLA_UNET_HOST_FALLBACK` unset or `0` | Default. The device error is raised, with its full message and stack, and the run stops there. |
| `VANILLA_UNET_HOST_FALLBACK=1` | An op whose device call raises runs on the host and the run goes on. |
| `VANILLA_UNET_RECORD_OPS=<dir>` | Write each distinct op call to `<dir>/index.json`, to generate the per-op tests from ([tests/ops/README.md](tests/ops/README.md)). Unset: nothing is written. |
| `VANILLA_UNET_NUM_LAYERS=N` | The first `N` (1-4) encoder and decoder levels, as in the Blackhole model. Unset: all 4. |

## Check on Blackhole

The host fallback needs no simulator: on Blackhole the same test runs the Quasar ops, and the ones
Quasar's ops reject there fall back the same way. The Quasar conv2d hangs on Blackhole, so it runs on
the host:

```sh
# 2 cores, the DRAM plan Quasar takes
TT_METAL_CORE_GRID_OVERRIDE_TODEPRECATE=1,0 VANILLA_UNET_HOST_FALLBACK=1 VANILLA_UNET_HOST_OPS=conv2d \
    pytest -sv models/demos/vision/segmentation/vanilla_unet/quasar/tests/pcc/test_unet_model.py
# the full grid, the 8x8 L1 plan
VANILLA_UNET_HOST_FALLBACK=1 VANILLA_UNET_HOST_OPS=conv2d \
    pytest -sv models/demos/vision/segmentation/vanilla_unet/quasar/tests/pcc/test_unet_model.py
```

Output PCC on a Blackhole P100, 1x3x480x640, `VANILLA_UNET_HOST_FALLBACK=1 VANILLA_UNET_HOST_OPS=conv2d`
(threshold 0.977, as the Blackhole test):

| Grid | 4 levels | `VANILLA_UNET_NUM_LAYERS=1` |
|---|---|---|
| 11x10 | 0.99857 | not run |
| 2x1 | 0.99831 | 0.99970 |

On 2x1 no op but conv2d runs on the host. On 11x10 the first upconv (`conv_transpose2d` at `tt/model.py:102`)
falls back: its bfloat16 buffers clash with L1 (`Statically allocated dataflow buffers ... clash with L1
buffers`), as the mainline op's do; mainline conv2d runs out of L1 there too for 3 of its convs.

## Run on ttsim

Two worker cores, on the newest ttsim (the main branch of the ttsim repository): its stricter models are closer to the
hardware, and the point of the run is what Quasar cannot do yet. The release `tt_metal/ttsim-version`
names is for triage only (`tests/ops/README.md`, Triage).

```sh
export TT_METAL_SIMULATOR=<ttsim build>/libttsim.so   # a Quasar ttsim build, its soc_descriptor.yaml beside it
export TT_METAL_SIMULATOR_HOME=<ttsim build>
export ARCH_NAME=quasar TT_METAL_SLOW_DISPATCH_MODE=1 TT_METAL_FORCE_JIT_COMPILE=0
export TT_METAL_OPERATION_TIMEOUT_SECONDS=0              # no timeout (the default), in case the environment sets one: simulated ops are slow
# ttsim has no SFPLOADMACRO; NoC API v1 hangs dataflow-buffer implicit sync on ttsim
export TT_METAL_DISABLE_SFPLOADMACRO=1 TT_METAL_QUASAR_NOC_API_VERSION=2
export TT_METAL_CORE_GRID_OVERRIDE_TODEPRECATE=3,2     # end of the worker grid, which starts at [2, 2] on Quasar: a 2x1 grid
export VANILLA_UNET_NUM_LAYERS=1 VANILLA_UNET_HOST_FALLBACK=1
# On the host: the calls whose output is wrong on ttsim ("max diff" in tests/ops/STATUS_ttsim.md): a wrong
# output raises nothing, so it does not fall back
export VANILLA_UNET_HOST_OPS=max_pool2d@model.py:136
# --timeout=0: one simulated conv takes minutes, past pytest.ini's 300 s for the whole test
pytest -sv --timeout=0 models/demos/vision/segmentation/vanilla_unet/quasar/tests/pcc/test_unet_model.py 2>&1 | tee vanilla_unet_qsr.log
grep -A50 "ops that ran on the host" vanilla_unet_qsr.log
```

Measured on ttsim 7e1b7027 (2 cores, 1 level, 1x3x480x640): the test passes with PCC 0.99962 in about 15
minutes, `max_pool2d` at `model.py:136` the only op on the host. With that pool on the device the run
completes with PCC 0.43: its 2x2 window gets channels wrong on ttsim (tests/ops/STATUS_ttsim.md).

A call site keeps its line number only while the model's code does: after a change, take the list again
(the call sites of the failed cases in `STATUS_ttsim.md`); an entry no call matched is listed at exit. A run that still stops on an op without
falling back, a hang or a crash, names an op to add to `VANILLA_UNET_HOST_OPS` for the next run; that op
goes in the list of Quasar gaps too:

```sh
# A conv2d that hangs at builder.py:668: every conv2d on the host, beside the list above.
VANILLA_UNET_HOST_OPS=$VANILLA_UNET_HOST_OPS,conv2d \
    pytest -sv --timeout=0 models/demos/vision/segmentation/vanilla_unet/quasar/tests/pcc/test_unet_model.py
```

The exit report gives the first line of each error. For an op's full error, run without
`VANILLA_UNET_HOST_FALLBACK=1`: the run stops at the first op Quasar cannot run, with its message and
stack:

```sh
VANILLA_UNET_HOST_FALLBACK=0 pytest -sv --timeout=0 models/demos/vision/segmentation/vanilla_unet/quasar/tests/pcc/test_unet_model.py
```

Grow the run once it passes: `VANILLA_UNET_NUM_LAYERS` up to 4, then a larger grid.

The grid override is the inclusive end coordinate of the worker grid, which starts at `[2, 2]` in
Quasar's simulator core descriptor (`tt_metal/core_descriptors/quasar_simulation_8x4_arch.yaml`) and
at `[0, 0]` on Blackhole: two cores are `3,2` on Quasar and `1,0` on Blackhole.

## Per-op tests

`tests/ops/` holds a test per op, generated from a recorded model run (1x3x480x640, 4 levels, 2 cores):
each distinct call alone, the Quasar op against the host op. 34 cases in 7 files; on Blackhole 18 pass and
16 (conv2d) are skipped, on ttsim 30 pass and the 4 `max_pool2d` cases fail (2x2 window: only the first
16-channel face of each 32-channel tile is right). How to run and regenerate them, and their last results on Blackhole and ttsim:
[tests/ops/README.md](tests/ops/README.md).
