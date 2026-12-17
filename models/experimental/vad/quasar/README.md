# VAD on Quasar

A copy of `models/experimental/vad` (VAD-Tiny) that runs on Quasar, for bring-up on the Quasar simulator
(ttsim): one end-to-end run shows every op the model needs that Quasar cannot run yet.

Differences from the Blackhole model:

- **Dtypes** follow Quasar's dtype support: no block-float formats, so conv weights (`TtConv2D`,
  `tt/common.py`) and the layer2-4 activations (`tt/tt_backbone.py`) are bfloat16, and the bottleneck's
  bfloat8_b-only residual path is gone. Index tensors stay uint32: gather, embedding and the fused MSDA
  take only uint32 indices, and the ops Quasar cannot run on them are Quasar gaps.
- **Ops** go through `qttnn` (`tt/tt_host_fallback.py`): the `ttnn.experimental.quasar` op where one
  exists, the ttnn op otherwise. Tensor operators and indexing (`a + b`, `t[..., :2]`) call ttnn ops
  bypassing `qttnn`, so they are written as `qttnn.add(a, b)` and `index(t)[..., :2]`. Calls that run
  no kernel stay `ttnn.*`: tensors built on the host (`from_torch`, `arange`) and buffer management
  (`deallocate`, `copy_host_to_device_tensor`).
- **Host fallback** (`VAD_HOST_FALLBACK=1`): an op whose device call raises runs on the host
  in torch, and its result goes back to the device in the layout the device op gives, so the run
  continues past it. Each one is logged as `[QSR] <op> (<device op>) at <file:line> on the host: <reason>`,
  and at exit `[QSR] ops that ran on the host:` lists them all: the work left for Quasar.

| Variable | Effect |
|---|---|
| `VAD_HOST_OPS=op,op@file.py:line,...` | Always run these ops, or these call sites, on the host. Use it for an op that hangs or aborts ttsim: neither raises anything to fall back from. An entry names the op as the `[QSR]` log does; the aliases `mul`, `sub` match too. Entries no call matched are listed at exit. Unset: none. |
| `VAD_HOST_FALLBACK` unset or `0` | Default. The device error is raised, with its full message and stack, and the run stops there. |
| `VAD_HOST_FALLBACK=1` | An op whose device call raises runs on the host and the run goes on. |
| `VAD_RECORD_OPS=<dir>` | Write each distinct op call to `<dir>/index.json`, to generate the per-op tests from ([tests/ops/README.md](tests/ops/README.md)). Unset: nothing is written. |
| `VAD_NUM_LAYERS=N` | First `N` BEV encoder, detection decoder and map decoder layers, and the first block plus `N` per ResNet stage (`../num_layers.py`). Unset: the full model. |

## Check on Blackhole

The host fallback needs no simulator: on Blackhole the same test runs the Quasar ops, and the ones
Quasar's ops reject there fall back the same way. The Quasar conv2d hangs on Blackhole, so it runs on
the host:

```sh
# 1 layer, 2 cores
TT_METAL_CORE_GRID_OVERRIDE_TODEPRECATE=1,0 VAD_NUM_LAYERS=1 VAD_HOST_FALLBACK=1 VAD_HOST_OPS=conv2d \
    pytest -sv models/experimental/vad/quasar/tests/pcc/test_tt_vad.py
# the full model on the full grid
VAD_HOST_FALLBACK=1 VAD_HOST_OPS=conv2d pytest -sv models/experimental/vad/quasar/tests/pcc/test_tt_vad.py
```

Lowest output PCC on a Blackhole P150, full 11x10 grid or the 2x1 override, `VAD_HOST_FALLBACK=1 VAD_HOST_OPS=conv2d`
(gate 0.99):

| Grid | `VAD_NUM_LAYERS=1` | full model |
|---|---|---|
| 11x10 | 0.99922 | 0.99849 |
| 2x1 | 0.99939 | not run |

## Run on ttsim

Two worker cores and one layer of each kind, on the newest ttsim (ttsim-private main): its stricter
models are closer to the hardware, and the point of the run is what Quasar cannot do yet. The results
below come from ttsim-private 9b025a55. The release
`tt_metal/ttsim-version` names is for triage only (`tests/ops/README.md`, Triage).

```sh
export TT_METAL_SIMULATOR=<ttsim build>/libttsim.so   # release_qsr build, soc_descriptor.yaml beside it
export TT_METAL_SIMULATOR_HOME=<ttsim build>
export ARCH_NAME=quasar TT_METAL_SLOW_DISPATCH_MODE=1 TT_METAL_FORCE_JIT_COMPILE=0
export TT_METAL_OPERATION_TIMEOUT_SECONDS=0              # no timeout (the default), in case the environment sets one: simulated ops are slow
export TT_METAL_DISABLE_SFPLOADMACRO=1 TT_METAL_QUASAR_NOC_API_VERSION=2   # v1 hangs dataflow-buffer implicit sync on ttsim
export TT_METAL_CORE_GRID_OVERRIDE_TODEPRECATE=3,2     # end of the worker grid, which starts at [2, 2] on Quasar: a 2x1 grid
export VAD_NUM_LAYERS=1 VAD_HOST_FALLBACK=1
# On the host: the calls that abort ttsim ("killed the process" in tests/ops/STATUS_ttsim.md) and the one
# whose output is wrong ("inf/nan" there): neither raises, so neither falls back
export VAD_HOST_OPS=concat@tt_backbone.py:99,permute@tt_deformable_attention.py:84,permute@tt_encoder.py:172,\
permute@tt_encoder.py:179,permute@tt_transformer.py:237,reshape@matmul_helpers.py:40,reshape@matmul_helpers.py:43,\
reshape@tt_mha.py:136,reshape@tt_mha.py:139,softmax@tt_mha.py:167,typecast@tt_utils.py:76
pytest -sv models/experimental/vad/quasar/tests/pcc/test_tt_vad.py 2>&1 | tee vad_qsr.log
grep -A200 "ops that ran on the host" vad_qsr.log
```

The end-to-end run on ttsim has not been run yet; the list above comes from the per-op tests. ttsim
aborts the process on a feature it lacks, and a wrong output raises nothing either, so the run puts the
calls that abort ttsim or give a wrong output in the per-op tests on the host. A call site keeps its line
number only while the model's code does: after a change, take the list again from `STATUS_ttsim.md`, every
call site of each such case, not only the one its id names; an
entry no call matched is listed at exit. A run that still stops on an op without falling back, a hang or
a crash, names an op to add to `VAD_HOST_OPS` for the next run; that op goes in the list of Quasar gaps
too:

```sh
# A conv2d that hangs at common.py:322: that call, or every conv2d, on the host, beside the list above.
VAD_HOST_OPS=$VAD_HOST_OPS,conv2d@common.py:322 pytest -sv models/experimental/vad/quasar/tests/pcc/test_tt_vad.py
VAD_HOST_OPS=$VAD_HOST_OPS,conv2d pytest -sv models/experimental/vad/quasar/tests/pcc/test_tt_vad.py
```

The exit report gives the first line of each error. For an op's full error, run without
`VAD_HOST_FALLBACK=1`: the run stops at the first op Quasar cannot run, with its message and stack:

```sh
VAD_HOST_FALLBACK=0 pytest -sv models/experimental/vad/quasar/tests/pcc/test_tt_vad.py
```

Grow the run once it passes: `VAD_NUM_LAYERS` up (unset for the full model), then a larger grid.

The grid override is the inclusive end coordinate of the worker grid, which starts at `[2, 2]` in
Quasar's simulator core descriptor (`tt_metal/core_descriptors/quasar_simulation_8x4_arch.yaml`) and
at `[0, 0]` on Blackhole: two cores are `3,2` on Quasar and `1,0` on Blackhole.

## Per-op tests

`tests/ops/` holds a test per op, generated from a recorded model run (`VAD_NUM_LAYERS=1`, 2 cores):
each distinct call alone, the Quasar op against the host op. 931 cases in 61 files; on Blackhole 863
pass, 32 xfail and 36 conv2d cases are skipped; on ttsim 879 pass, 10 xfail and 42 fail, each with its
cause in [tests/ops/STATUS_ttsim.md](tests/ops/STATUS_ttsim.md). How to run and regenerate them:
[tests/ops/README.md](tests/ops/README.md).
