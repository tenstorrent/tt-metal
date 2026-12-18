# RetinaNet on Quasar

A copy of `models/experimental/retinanet` that runs on Quasar, for bring-up on the Quasar simulator
(ttsim): one end-to-end run shows every op the model needs that Quasar cannot run yet.

Differences from the Blackhole model:

- **Dtypes** follow Quasar's dtype support. The Blackhole model is bfloat16 end to end already (weights,
  activations, HiFi4); the one bfloat8_b left, `TTUpsample`'s default output dtype for `reshape_output`
  (unused by the model), is bfloat16. The decoder keeps its integer paths as Blackhole has them: top-k gives
  uint16 / uint32 indices, and gather takes only uint32 / uint16 ones, so the casts to uint32 stay; the ops
  that fail on them are Quasar gaps (`tests/ops/STATUS_ttsim.md`).
- **Ops** go through `qttnn` (`tt/tt_host_fallback.py`): the `ttnn.experimental.quasar` op where one
  exists, the ttnn op otherwise.
- **Host fallback** (`RETINANET_HOST_FALLBACK=1`): an op whose device call raises runs on the host
  in torch, and its result goes back to the device in the layout the device op gives, so the run
  continues past it. Each one is logged as `[QSR] <op> (<device op>) at <file:line> on the host: <reason>`,
  and at exit `[QSR] ops that ran on the host:` lists them all: the work left for Quasar.

On a grid of fewer than 64 cores (`reduced_grid()` in `tt/utils.py`; Quasar's 8x4 is one) the model runs
every conv and pool from DRAM, as the Blackhole model does on such a grid.

| Variable | Effect |
|---|---|
| `RETINANET_HOST_OPS=op,op@file.py:line,...` | Always run these ops, or these call sites, on the host, e.g. `conv2d` or `topk@tt_postprocess.py:150`. Use it for an op that hangs or aborts ttsim, or gives a wrong output: none of them raises anything to fall back from. Entries no call matched are listed at exit. Unset: none. |
| `RETINANET_HOST_FALLBACK` unset or `0` | Default. The device error is raised, with its full message and stack, and the run stops there. |
| `RETINANET_HOST_FALLBACK=1` | An op whose device call raises runs on the host and the run goes on. |
| `RETINANET_RECORD_OPS=<dir>` | Write each distinct op call to `<dir>/index.json`, to generate the per-op tests from ([tests/ops/README.md](tests/ops/README.md)). Unset: nothing is written. |
| `RETINANET_NUM_LAYERS=N` | `N` repeats of every stack of identical layers (ResNet stage blocks after the first, head conv blocks), as in the Blackhole model (`../num_layers.py`). Unset: the full model. |

## Check on Blackhole

The host fallback needs no simulator: on Blackhole the same test runs the Quasar ops, and the ones
Quasar's ops reject there fall back the same way. The Quasar conv2d hangs on Blackhole, so it runs on
the host:

```sh
# the full grid
RETINANET_HOST_FALLBACK=1 RETINANET_HOST_OPS=conv2d \
    pytest -sv models/experimental/retinanet/quasar/tests/pcc/test_retinanet.py
# 2 cores, 1 layer: the shape of the ttsim run
TT_METAL_CORE_GRID_OVERRIDE_TODEPRECATE=1,0 RETINANET_NUM_LAYERS=1 RETINANET_HOST_FALLBACK=1 RETINANET_HOST_OPS=conv2d \
    pytest -sv models/experimental/retinanet/quasar/tests/pcc/test_retinanet.py
```

Lowest PCC over the FPN levels and both heads' levels on a Blackhole P100, 1x3x512x512,
`RETINANET_HOST_FALLBACK=1 RETINANET_HOST_OPS=conv2d` (threshold 0.99, as the Blackhole test; the
Blackhole model itself: 0.99944 on 11x10):

| Grid | full model | `RETINANET_NUM_LAYERS=1` |
|---|---|---|
| 11x10 | 0.99969 | not run |
| 2x1 | not run | 0.99986 |

The host conv2d computes in float32, hence the higher PCC than the Blackhole model's. Besides conv2d, the
decoder's binary ops on float32 broadcasts and int32 and its slice of a level's deltas fall back on
Blackhole (`tests/ops/STATUS_blackhole.md`); the float32 broadcasts run on ttsim.

With every registered op on the host at once, every PCC passes but the decoder check
(`assert_candidates_match`, `../tests/pcc/postprocess_reference.py`) can fail with "Level 0: labels
differ": its reference scores tied candidates with torch's float32 `sigmoid`, which gives two values 1 ulp
apart for equal inputs (its vectorized loop and scalar tail round differently), and it orders the tie by
score before label. A Blackhole test issue: each op alone on the host passes.

## Run on ttsim

Two worker cores, one layer of each stack, on the newest ttsim (main of `tenstorrent/ttsim-private`; a Quasar
build is `cd src && ../make.py _out/release_qsr/libttsim.so`, which writes `soc_descriptor.yaml` beside it):
its stricter models are closer to the hardware, and the point of the run is what Quasar cannot do yet. The
release `tt_metal/ttsim-version` names is for triage only (`tests/ops/README.md`, Triage).

```sh
export TT_METAL_SIMULATOR=<ttsim build>/libttsim.so   # a Quasar ttsim build, its soc_descriptor.yaml beside it
export TT_METAL_SIMULATOR_HOME=<ttsim build>
export ARCH_NAME=quasar TT_METAL_SLOW_DISPATCH_MODE=1   # leave TT_METAL_FORCE_JIT_COMPILE unset: any value forces a full rebuild
export TT_METAL_OPERATION_TIMEOUT_SECONDS=0              # no timeout (the default), in case the environment sets one: simulated ops are slow
# ttsim has no SFPLOADMACRO; NoC API v1 hangs dataflow-buffer implicit sync on ttsim
export TT_METAL_DISABLE_SFPLOADMACRO=1 TT_METAL_QUASAR_NOC_API_VERSION=2
export TT_METAL_CORE_GRID_OVERRIDE_TODEPRECATE=3,2     # end of the worker grid, which starts at [2, 2] on Quasar: a 2x1 grid
export RETINANET_NUM_LAYERS=1 RETINANET_HOST_FALLBACK=1
# On the host: the calls that abort ttsim or give no result ("killed the process" and "hang" in
# tests/ops/STATUS_ttsim.md): neither raises, so neither falls back
export RETINANET_HOST_OPS=reshape@tt_classification_head.py:194,reshape@tt_postprocess.py:149,topk@tt_postprocess.py:150
# --timeout=0: one simulated conv takes minutes, past pytest.ini's 300 s for the whole test
pytest -sv --timeout=0 models/experimental/retinanet/quasar/tests/pcc/test_retinanet.py 2>&1 | tee retinanet_qsr.log
grep -A80 "ops that ran on the host" retinanet_qsr.log
```

Measured on ttsim commit 989ca645 (2 cores, `RETINANET_NUM_LAYERS=1`, 1x3x512x512): the test passes,
lowest PCC 0.99981 (P7), in 27 minutes. On the host besides the three calls above: conv2d (width-sharded
convs at `utils.py:340`, the heads' DRAM-sliced final convs at `utils.py:83`), and in the decoder gather
(uint32 index not tile aligned), typecast and repeat (uint16 / uint32 dataflow buffers, typecast to uint32),
div, multiply and subtract on int32, and the slice at `tt_postprocess.py:196`. Each with its cause and fix:
`tests/ops/STATUS_ttsim.md`.

The host-op list is the call sites of the "killed the process" and "hang" cases in
`tests/ops/STATUS_ttsim.md` (the site comment above each case in `test_<op>.py`). A call site
keeps its line number only while the model's code does: after a change, take the list again; an entry no
call matched is listed at exit. A run that still stops on an op without falling back, a hang or a crash,
names an op to add to `RETINANET_HOST_OPS` for the next run; that op goes in the list of Quasar gaps too:

```sh
# A conv2d that hangs at utils.py:340: every conv2d on the host, beside the list above.
RETINANET_HOST_OPS=$RETINANET_HOST_OPS,conv2d \
    pytest -sv --timeout=0 models/experimental/retinanet/quasar/tests/pcc/test_retinanet.py
```

The exit report gives the first line of each error. For an op's full error, run without
`RETINANET_HOST_FALLBACK=1`: the run stops at the first op Quasar cannot run, with its message and
stack:

```sh
RETINANET_HOST_FALLBACK=0 pytest -sv --timeout=0 models/experimental/retinanet/quasar/tests/pcc/test_retinanet.py
```

Grow the run once it passes: `RETINANET_NUM_LAYERS` up, unset for the full model, then a larger grid.

The grid override is the inclusive end coordinate of the worker grid, which starts at `[2, 2]` in
Quasar's simulator core descriptor (`tt_metal/core_descriptors/quasar_simulation_8x4_arch.yaml`) and
at `[0, 0]` on Blackhole: two cores are `3,2` on Quasar and `1,0` on Blackhole.

## Per-op tests

`tests/ops/` holds a test per op, generated from a recorded model run (1x3x512x512,
`RETINANET_NUM_LAYERS=1`, 2 cores): each distinct call alone, the Quasar op against the host op. 263
cases in 27 files. On Blackhole 227 pass, 8 are xfail (the Blackhole fallbacks above) and 28 (conv2d) are
skipped; on ttsim commit 989ca645 (every ttsim run of these cases) 227 pass, 3 are xfail (int32 div, multiply, subtract) and 33 fail: conv2d (13),
gather (7), typecast (6), topk (3, no result), reshape (2, abort ttsim), repeat (1), slice (1), each with
its cause and fix in `tests/ops/STATUS_ttsim.md`. How to run and regenerate them:
[tests/ops/README.md](tests/ops/README.md).
