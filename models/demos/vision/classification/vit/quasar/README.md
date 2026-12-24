# ViT on Quasar

A copy of the Blackhole sharded ViT (`blackhole/tt/ttnn_optimized_sharded_vit_bh.py`) that runs on Quasar, for
bring-up on the Quasar simulator (ttsim): one end-to-end run shows the ops of the model's DRAM path that Quasar
cannot run yet. The sharded path is not reached there: see [Sharded path](#sharded-path).

Differences from the Blackhole model:

- **Dtypes**: bfloat8_b is mxint8 (MXINT8), for weights, biases and activations. Quasar has no block-float formats.
  MXINT8 is the closest to bfloat8_b: 8 bits per value under a shared scale, for 32 values instead of 16, at about the
  same memory (a tile is 1056 bytes against 1088). MXFP8P takes as much and is less precise: see
  [Precision](#precision).
- **Ops** go through `qttnn` (`tt/tt_host_fallback.py`): the `ttnn.experimental.quasar` op where one exists, the
  ttnn op otherwise.
- **Fold**: the Quasar `fold` has no `collapse_output`, so a reshape follows it.
- **Softmax**: the Quasar `softmax` has no in-place form and no program config, so the scores are freed after it.
- **Host fallback** (`VIT_HOST_FALLBACK=1`): an op whose device call raises runs on the host, with the op's ttnn
  golden function, and its result goes back to the device in the layout the device op gives, so the run continues
  past it. Each one is logged as `[QSR] <op> (<device op>) at <file:line> on the host: <reason>`, and at exit
  `[QSR] ops that ran on the host:` lists them all: the work left for Quasar. Only a `RuntimeError` falls back: a
  `TypeError` means the call passes an argument the Quasar op does not have.

| Variable | Effect |
|---|---|
| `VIT_HOST_OPS=op,op@file.py:line,...` | Always run these ops, or these call sites, on the host, e.g. `VIT_HOST_OPS=softmax` or `VIT_HOST_OPS=matmul@ttnn_optimized_sharded_vit_quasar.py:366`. Use it for an op that hangs: a hang raises nothing to fall back from. Entries no call matched are listed at exit. Unset: no op is forced to the host. |
| `VIT_HOST_FALLBACK` unset or `0` | Default. The device error is raised, with its full message and stack, and the run stops there. |
| `VIT_HOST_FALLBACK=1` | An op whose device call raises runs on the host and the run goes on. |
| `VIT_RECORD_OPS=<dir>` | Write each distinct op call to `<dir>/index.json`, to generate the per-op tests from ([tests/ops/README.md](tests/ops/README.md)). Unset: nothing is written. |

The model has one size (`google/vit-base-patch16-224`, 12 layers, batch 10) and no setting for fewer layers. Like
the Blackhole model, it runs from DRAM when the L1 of a core cannot hold its activations or a core row holds more
than one image, and is sharded in L1 otherwise.

## Run on ttsim

Two worker cores, on the newest ttsim (main of the private repo `tenstorrent/ttsim-private`): its stricter models are closer to the hardware, and the
point of the run is what Quasar cannot do yet. Use the ttsim release named in `tt_metal/ttsim-version` only for
triage (`tests/ops/README.md`, Triage).

```sh
export TT_METAL_SIMULATOR=<ttsim build>/libttsim.so   # release_qsr build, soc_descriptor.yaml beside it
export TT_METAL_SIMULATOR_HOME=<ttsim build>
export ARCH_NAME=quasar TT_METAL_SLOW_DISPATCH_MODE=1
export TT_METAL_OPERATION_TIMEOUT_SECONDS=0              # no timeout (the default), in case the environment sets one: simulated ops are slow
export TT_METAL_DISABLE_SFPLOADMACRO=1 TT_METAL_QUASAR_NOC_API_VERSION=2   # v1 hangs dataflow-buffer implicit sync on ttsim
export TT_METAL_CORE_GRID_OVERRIDE_TODEPRECATE=3,2     # end of the worker grid, which starts at [2, 2] on Quasar: a 2x1 grid
export VIT_HOST_FALLBACK=1
# --timeout=0: the run takes about 7 minutes, over pytest.ini's limit
pytest -sv --timeout=0 models/demos/vision/classification/vit/quasar/tests/pcc/test_ttnn_optimized_sharded_vit_quasar.py::test_vit 2>&1 | tee vit_qsr.log
grep -A200 "ops that ran on the host" vit_qsr.log
```

Run one test per pytest process: on ttsim the first program after a device is closed and opened again hangs.

Measured on ttsim 20635b9c with the settings above: `test_vit` passes, the lowest PCC of its 10 images 0.9976. No
op aborts ttsim or gives a wrong output, so `VIT_HOST_OPS` stays unset. These ran on the host:

| Op | Call site (`ttnn_optimized_sharded_vit_quasar.py`) | Why |
|---|---|---|
| `linear` | `:277`, `:340`, `:401`, `:422`, `:434`, `:561` | Every linear of the model: the matmul refuses an MX bias. With a bfloat16 bias all six run on the device: see [Precision](#precision). |
| `matmul` | `:386` | Attention probabilities by value: K is the 197 tokens, and an MX matmul needs a multiple of 32. |
| `multiply_` | `:377` | The binary op refuses a scalar beside an MX input. |
| `reshape` | `:322` | The head split changes the tiles, which the reshape cannot do for MX. |
| `concatenate_heads` | `:396` | Accepts only float32, bfloat16 and bfloat8_b. |

Causes and fixes: [tests/ops/STATUS_ttsim.md](tests/ops/STATUS_ttsim.md), Triage.

The exit report gives the first line of each error. For an op's full error, run without `VIT_HOST_FALLBACK=1`: the
run stops at the first op Quasar cannot run, with its message and stack. A run that stops on an op without falling
back, a hang or a crash, names an op to add to `VIT_HOST_OPS` for the next run; that op goes in the list of Quasar
gaps too. A call site keeps its line number only while the model's code does.

The grid override is the inclusive end coordinate of the worker grid, which starts at `[2, 2]` in Quasar's simulator
core descriptor (`tt_metal/core_descriptors/quasar_simulation_8x4_arch.yaml`) and at `[0, 0]` on Blackhole: two cores
are `3,2` on Quasar and `1,0` on Blackhole.

## Precision

Lowest PCC against torch on 2 cores. All seven tests pass the Blackhole model's thresholds:

| Test | Threshold | ttsim | ttsim, every op on the host | ttsim, bfloat16 bias | Blackhole model, bfloat8_b |
|---|---|---|---|---|---|
| `test_vit_patch_embeddings` | 0.999 | 0.9999 | 0.9999 | 0.9999 | 0.9999 |
| `test_vit_embeddings` | 0.999 | 0.9999 | 0.9999 | 0.9999 | 0.9998 |
| `test_vit_attention` | 0.999 | 0.9995 | 0.9996 | 0.9995 | 0.9990 |
| `test_vit_mlp` | 0.999 | 0.9999 | 0.9999 | 0.9998 | 0.9998 |
| `test_vit_layer` | 0.99 | 0.9997 | 0.9998 | 0.9997 | 0.9995 |
| `test_vit_encoder` | 0.96 | 0.9924 | 0.9934 | 0.9913 | 0.9847 |
| `test_vit` (lowest of 10 images) | 0.95 | 0.9976 | 0.9983 | 0.9982 | 0.9894 |

The first ttsim column includes the host fallbacks above, every linear among them. In the bfloat16-bias column the six
linears run on the device.

With mxfp8_e4m3 (MXFP8P) in place of mxint8, five of the seven tests miss their thresholds: attention 0.9835, encoder
0.9191, `test_vit` 0.9782. MXFP8P keeps 3 mantissa bits, and it clips the largest
value of a block to 1.75 times a power of two: 1.99 becomes 1.75. The same calls fall back to the host with either format.

The every-op-on-the-host column is a run with:

```sh
export VIT_HOST_OPS=add,concat,concatenate_heads,fold,layer_norm,linear,matmul,multiply_,permute,reallocate,reshape,\
slice,softmax,to_layout,to_memory_config
```

## Sharded path

With batch 10 the model always runs from DRAM on Quasar's 8x4 grid: a core row holds five images. The sharded path
runs only on a grid with ten rows, such as Blackhole's, and is not tested with MXINT8. Gaps it would meet on Quasar:

| Op | Call site | Why |
|---|---|---|
| `softmax` | `:383` | Refuses sharded input. Seen on Blackhole. |
| `linear` | `:422` | The 2D matmul fuses only RELU, and this config fuses GELU. Seen on Blackhole. |
| `split_query_key_value_and_split_heads` | `:356` | `create_qkv_heads` accepts only float32, bfloat16 and bfloat8_b (from its source). The host version takes interleaved input only, so nothing falls back. |

## Check on Blackhole

Only Quasar has MXINT8, so this copy does not run on Blackhole. Its code and its host ops were checked there with
bfloat8_b in its place (`ttnn.mxint8 = ttnn.bfloat8_b` set before the model is imported) and
`VIT_HOST_FALLBACK=1`: all seven tests pass their thresholds on the full grid and on 2 cores. `add` at `:307`,
`multiply_` and `softmax` ran on the host in both runs, and `linear` at `:422` on the full grid. Those runs say nothing
about MXINT8 precision.

## Per-op tests

`tests/ops/` holds a test per op, generated from a recorded model run: each distinct call alone, the Quasar op against
the host op. How to run and regenerate them, and their last results on ttsim:
[tests/ops/README.md](tests/ops/README.md).
