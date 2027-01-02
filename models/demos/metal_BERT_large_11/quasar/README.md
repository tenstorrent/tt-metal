# BERT-Large on Quasar

A copy of `models/demos/metal_BERT_large_11` that runs on Quasar, for bring-up on the Quasar simulator
(ttsim): one end-to-end run shows every op the model needs that Quasar cannot run yet.

Differences from the Blackhole model:

- **Dtypes** follow Quasar's dtype support: Quasar has no bfloat8_b, so every config runs in bfloat16.
  The configs keep their Blackhole names and memory plans (`BFLOAT8_B-SHARDED` is a bfloat16 model with
  that config's shards). The bfloat16 activations and blocks are twice the size, so three plans that
  overflowed L1 move a buffer:
  - `BFLOAT8_B-SHARDED`: FF2's `in0_block_w` is 8, not 16;
  - `BFLOAT8_B-L1`: the pre-softmax matmul and FF1 outputs are in DRAM, as `BFLOAT16-L1` has them;
  - `MIXED_PRECISION_BATCH9` / `_BATCH8`: the FF1 output is in DRAM.

  The `BFLOAT8_B` configs also keep their matmul program configs, which the `BFLOAT16` ones do not have:
  the two differ in the matmuls' math fidelity (below), not in dtype.

  The input, token type and position ids stay uint32: `ttnn.embedding` takes uint32 or bfloat16 indices, and
  bfloat16 does not hold token ids up to 30521 exactly.
- **Ops** go through `qttnn` (`tt/tt_host_fallback.py`): the `ttnn.experimental.quasar` op where one
  exists, the ttnn op otherwise. The matmul program configs are the fork's classes.
  `ttnn.experimental.split_query_key_value_and_split_heads` shares its name with the `ttnn.transformer` op
  of another signature: `qttnn` calls it `experimental_split_query_key_value_and_split_heads`.
- **Host fallback** (`BERT_HOST_FALLBACK=1`): an op whose device call raises runs on the host
  in torch, and its result goes back to the device in the layout the device op gives, so the run
  continues past it. Each one is logged as `[QSR] <op> (<device op>) at <file:line> on the host: <reason>`,
  and at exit `[QSR] ops that ran on the host:` lists them all: the work left for Quasar.
- The PCC test is `tests/pcc/test_bert_batch_dram.py::test_bert_batch_dram`. The program-cache test is
  left out: the number of programs it expects changes with every op that runs on the host.

| Variable | Effect |
|---|---|
| `BERT_HOST_OPS=op,op@file.py:line,...` | Always run these ops, or these call sites, on the host, e.g. `linear` or `linear@ffn.py:32`. Use it for an op that hangs or aborts ttsim, or gives a wrong output: none of them raises anything to fall back from. Entries no call matched are listed at exit. Unset: none. |
| `BERT_HOST_FALLBACK` unset or `0` | Default. The device error is raised, with its full message and stack, and the run stops there. |
| `BERT_HOST_FALLBACK=1` | An op whose device call raises runs on the host and the run goes on. |
| `BERT_RECORD_OPS=<dir>` | Write each distinct op call to `<dir>/index.json`, to generate the per-op tests from ([tests/ops/README.md](tests/ops/README.md)). Unset: nothing is written. |
| `BERT_NUM_LAYERS=N` | The first `N` of the 24 encoder layers, in the reference and the TT model, as in the Blackhole model. Unset: all 24. |

## Check on Blackhole

The host fallback needs no simulator: on Blackhole the same test runs the Quasar ops, and the ones
Quasar's ops reject there fall back the same way.

```sh
# the full grid, every config
BERT_HOST_FALLBACK=1 pytest -sv models/demos/metal_BERT_large_11/quasar/tests/pcc/test_bert_batch_dram.py
# 2 cores, 1 layer: the shape of the ttsim run
TT_METAL_CORE_GRID_OVERRIDE_TODEPRECATE=1,0 BERT_NUM_LAYERS=1 BERT_HOST_FALLBACK=1 \
    pytest -sv "models/demos/metal_BERT_large_11/quasar/tests/pcc/test_bert_batch_dram.py::test_bert_batch_dram[BERT_LARGE-batch_7-BFLOAT8_B-SHARDED]"
```

Start / end logits PCC on a Blackhole P150 (11x10), `BERT_HOST_FALLBACK=1`, 24 layers (threshold 0.97, as
the Blackhole test; the Blackhole model itself, bfloat8_b, `batch_7-BFLOAT8_B-SHARDED`: 0.99797 / 0.99774):

| Config | 11x10 |
|---|---|
| `batch_9-BFLOAT8_B-DRAM` | 0.99390 / 0.99443 |
| `batch_9-BFLOAT16-DRAM` | 0.99375 / 0.99421 |
| `batch_9-BFLOAT8_B-L1` | 0.99390 / 0.99443 |
| `batch_9-BFLOAT16-L1` | 0.99375 / 0.99421 |
| `batch_9-MIXED_PRECISION_BATCH9` | 0.99375 / 0.99421 |
| `batch_8-MIXED_PRECISION_BATCH8` | 0.99375 / 0.99421 |
| `batch_7-BFLOAT8_B-SHARDED` | 0.99172 / 0.99310 |
| `batch_12-BFLOAT8_B-SHARDED` (the DRAM plan without matmul program configs: 11x10 has no 8 x 12 cores) | 0.99870 / 0.99862 |

On 2x1 with `BERT_NUM_LAYERS=1`, `batch_7-BFLOAT8_B-SHARDED` (which runs the DRAM plan there): 0.99974 / 0.99985.

On the full grid one op falls back on Blackhole: FF1's linear, whose program config fuses GELU, which the
Quasar 2D matmul does not (`Quasar 2D matmul fused activation only supports RELU`; `ffn.py:32` in
`BFLOAT8_B-DRAM`, `BFLOAT8_B-L1` and `BFLOAT8_B-SHARDED`, `custom_matmuls.py:111` in the others). On 2 cores
no matmul has a program config, GELU runs as its own op, and nothing falls back.

The matmuls and linears keep Blackhole's compute settings: no `compute_kernel_config`. The fork matmul
then runs `packer_l1_acc` on and `fp32_dest_acc_en` off for a bfloat16 output, accumulating over K in
bfloat16, at LoFi when the call has a program config and HiFi2 when it has none (the QA matmul,
`bert_model.py:84`; every matmul of the `BFLOAT16` configs, of `batch_12` and of the 2-core runs). Most of
the PCC lost against the host comes from that accumulation. On Blackhole, `batch_7-BFLOAT8_B-SHARDED`, with
one `ttnn.WormholeComputeKernelConfig(math_fidelity=..., packer_l1_acc=..., fp32_dest_acc_en=...)` given to
every `qttnn.linear` and `qttnn.matmul` call through a pytest plugin that sets it as the
`compute_kernel_config` default (all ops on the host: 0.99994 / 0.99996):

| math_fidelity | packer_l1_acc | fp32_dest_acc_en | PCC |
|---|---|---|---|
| default (LoFi; HiFi2 for the QA matmul) | default (on) | default (off) | 0.99172 / 0.99310 |
| LoFi | on | off | 0.99187 / 0.99239 |
| LoFi | off | off | 0.99856 / 0.99752 |
| HiFi2 | off | off | 0.99314 / 0.99573 |
| HiFi4 | off | off | 0.99282 / 0.99531 |
| HiFi2 | on | off | 0.99977 / 0.99950 |
| HiFi4 | on | off | 0.99976 / 0.99950 |
| HiFi2 | off or on | on | 0.99978 / 0.99975 |
| LoFi | on | on | 0.99983 / 0.99979 |

In every row FF1's linear runs on the host (its fused GELU), and the explicit config also sets
`math_approx_mode`, which the default leaves off. fp32 accumulation in dest recovers the host's PCC at any
fidelity; why LoFi without `packer_l1_acc` beats HiFi2 without it is not explained yet.

Open for the Blackhole model: it runs mainline `ttnn.matmul` with bfloat8_b inputs and the same kind of
defaults (no fp32 accumulation), and gives 0.99797 / 0.99774 on `batch_7-BFLOAT8_B-SHARDED`, below the host's
0.99994. Whether `fp32_dest_acc_en=True` raises it as it does here is not measured; the run that settles it
is the Blackhole model with that config on its matmuls.

## Run on ttsim

Two worker cores, one encoder layer, on the newest ttsim (main of `tenstorrent/ttsim-private`; a Quasar
build is `cd src && ../make.py _out/release_qsr/libttsim.so`): its stricter models are closer to the
hardware, and the point of the run is what Quasar cannot do yet. The release that `tt_metal/ttsim-version`
names is for triage only (`tests/ops/README.md`, Triage).

```sh
export TT_METAL_SIMULATOR=<ttsim build>/libttsim.so
export TT_METAL_SIMULATOR_HOME=<ttsim build>
export ARCH_NAME=quasar TT_METAL_SLOW_DISPATCH_MODE=1   # leave TT_METAL_FORCE_JIT_COMPILE unset: any value forces a full rebuild
export TT_METAL_OPERATION_TIMEOUT_SECONDS=0              # no timeout (the default), in case the environment sets one: simulated ops are slow
# ttsim has no SFPLOADMACRO; NoC API v1 hangs dataflow-buffer implicit sync on ttsim
export TT_METAL_DISABLE_SFPLOADMACRO=1 TT_METAL_QUASAR_NOC_API_VERSION=2
export TT_METAL_CORE_GRID_OVERRIDE_TODEPRECATE=3,2     # end of the worker grid, which starts at [2, 2] on Quasar: a 2x1 grid
export BERT_NUM_LAYERS=1 BERT_HOST_FALLBACK=1
# --timeout=0: simulated ops are slow, past pytest.ini's 300 s for the whole test
pytest -sv --timeout=0 \
    "models/demos/metal_BERT_large_11/quasar/tests/pcc/test_bert_batch_dram.py::test_bert_batch_dram[BERT_LARGE-batch_7-BFLOAT8_B-SHARDED]" \
    2>&1 | tee bert_qsr.log
grep -A40 "ops that ran on the host" bert_qsr.log
```

On ttsim-private main 989ca645 (library built 2026-12-18): passed, 0.99980 / 0.99986, 163 s, no op on the
host.

No call aborts ttsim, hangs or gives a wrong output in the per-op tests, so `BERT_HOST_OPS` needs nothing.
A run that still stops on an op without falling back, a hang or a crash, names an op to add to
`BERT_HOST_OPS` for the next run; that op goes in the list of Quasar gaps too:

```sh
# A linear that hangs at custom_matmuls.py:111: that call, or every linear, on the host.
BERT_HOST_OPS=linear@custom_matmuls.py:111 pytest -sv --timeout=0 models/demos/metal_BERT_large_11/quasar/tests/pcc/test_bert_batch_dram.py
BERT_HOST_OPS=linear pytest -sv --timeout=0 models/demos/metal_BERT_large_11/quasar/tests/pcc/test_bert_batch_dram.py
```

The exit report gives the first line of each error. For an op's full error, run without
`BERT_HOST_FALLBACK=1`: the run stops at the first op Quasar cannot run, with its message and stack.

Grow the run once it passes: `BERT_NUM_LAYERS` up, unset for all 24 layers, then a larger grid. Quasar's
8x4 grid has no 8 x 7 cores, so `BFLOAT8_B-SHARDED` runs the DRAM plan on it at every batch the test
covers; 8 x 4 holds the sharded plan from a batch of 4 down.

The grid override is the inclusive end coordinate of the worker grid, which starts at `[2, 2]` in
Quasar's simulator core descriptor (`tt_metal/core_descriptors/quasar_simulation_8x4_arch.yaml`) and
at `[0, 0]` on Blackhole: two cores are `3,2` on Quasar and `1,0` on Blackhole.

## Per-op tests

`tests/ops/` holds a test per op, generated from a recorded model run (batch 7, `BERT_NUM_LAYERS=1`,
2 cores): each distinct call alone, the Quasar op against the host op, values and output placement. 25
cases in 14 files; current results in [STATUS_blackhole.md](tests/ops/STATUS_blackhole.md) and
[STATUS_ttsim.md](tests/ops/STATUS_ttsim.md). The recorded run uses the 2-core DRAM plan, so no case covers
a call only the full-grid plans make: every matmul and linear with a program config (FF1 with a fused GELU
among them), the sharded layer norm and softmax, the sharded head split and head concat,
`interleaved_to_sharded`, `sharded_to_interleaved`, and `move` (`MIXED_PRECISION_BATCH8`). Their host ops
were checked on the full Blackhole grid instead, on `batch_7-BFLOAT8_B-SHARDED`: each op alone on the host
with every other op on the device, which then takes the host result as placed, passes the test's threshold. How to run and regenerate them: [tests/ops/README.md](tests/ops/README.md).
