# High-batch MoE on a Blackhole Galaxy

This is a fixed-shape inference layer for a single 8 × 4 Galaxy with both torus axes enabled.
It computes a BF16 router projection, selects 12 of 640 routed experts per token, normalizes
their softmax scores over the selected set, then returns the weighted SwiGLU sum plus one
unweighted shared SwiGLU. The hidden size is 3,840. Routed and shared intermediate sizes are
640 and 2,944 respectively.

## Build and run

Build TT-Metal and its Python bindings from this branch. The layer needs the fabric mux v2
bindings and the sparse dispatch row offset included in the branch. Use the usual TT-Metal
Python environment. From the repository root on an idle Galaxy, run

```bash
export TT_METAL_HOME="$PWD"
export TT_MESH_GRAPH_DESC_PATH="$TT_METAL_HOME/tt_metal/fabric/mesh_graph_descriptors/single_bh_galaxy_torus_xy_graph_descriptor.textproto"
scripts/run_safe_pytest.sh --run-all models/demos/high_batch_moe/tests/test_layer.py -sv
```

The replay tests use deterministic router logits and small repeated weight pools. They compare
sampled outputs with independent PyTorch top-k and expert math, change the input at the same
device address, and check EP32 overflow reporting. The packing test loads all 640 expert
matrices from host tensors and checks eager output. Expect substantial host memory use during
packing. The BF16 staging tensor alone is about 9.4 GB.

## Uniform routing performance

With the same environment, run the [performance sweep](tests/perf.py) explicitly on an idle Galaxy.
The full sweep compiles many kernel shapes. Allow time for the first run.

```bash
PYTEST_ADDOPTS=--timeout=6800 scripts/run_safe_pytest.sh --run-all models/demos/high_batch_moe/tests/perf.py -sv
```

For a shorter comparison, prefix the command with `MOE_TOKENS="76800 480000 1000000"`.
Lengths are global token counts, in multiples of 32 from 5,120 to 1,000,000. The default covers
15 lengths. Each token picks 12 distinct experts uniformly at random. All implementations and
both precisions see the same input and routing at a given length. Repeated synthetic weight
pools keep setup small. Expert placement can change which pool values an expert reads.

Read the final table by row. It reports full-layer latency in milliseconds for every supported
method, the fastest method and its throughput in millions of tokens per second. BFP4 uses LoFi
and BFP8 uses HiFi2. A dash marks a length outside the method's allocation limits. The individual
`PERF` lines include median sampled AICLK in MHz when sysfs exposes it.

Each time is the median of three blocks of five asynchronous trace replays, with one mesh
synchronization per block. Weight preparation, trace capture, two warm-up replays, routing
capacity checks and a finite, nonzero output check on one row are outside the timed interval.
Use `test_layer.py` for comparison with PyTorch.

## Data contract

The mesh is **fully sequence sharded** at both boundaries. Each chip owns consecutive tokens
and the full hidden dimension. Attention must produce or convert to this layout and consume it
again. All chips supply the same number of valid tokens. In row-major mesh order the local
input is `[TX,3840]`, where `TX = ceil((T+1)/32)*32` and T is the tokens per chip.
Zero every padding row, including row T. Output is `[T,3840]` on each chip. Both tensors use
BF16 row-major interleaved DRAM.

Every method stores 20 distinct routed experts per chip, with one permanent copy of each
expert on the Galaxy. Router and shared weights are replicated. Pack weights for the chosen
plan because the mapping to devices and the packet layout depend on the method and precision.

| Method | Token movement | Weight movement | CQ0 traces |
| --- | --- | --- | --- |
| WS | Tokens stay on their source chip | All 32 chips stream the routed weights | 1 |
| EP4WS8 | Dispatch across four columns and reduce back to the source | Each column streams 160 experts across eight chips | 3 |
| EP8WS4 | Dispatch across eight rows and reduce back to the source | Each row streams 80 experts across four chips | 3 |
| EP32 | Dispatch across both axes and sum along the reversed tree | All 20 experts per chip stay local | 1 |

The two hybrid methods overlap dispatch with the shared expert and list building. A sub-device
manager switch separates that work from the preceding router and following expert/combine
trace. All methods use the same four 25-core groups for routed experts.

EP4WS8 and EP8WS4 automatically rotate BFP4 weights through all four L1 slots in expert
compute order. This gives each slot more time to become free when a hot expert takes longer
to finish. The weight layout and expert order stay the same. BFP8 uses two weight slots.

Routed and shared experts use the same precision. BFP4 uses LoFi with BFP8 X/H multicast.
BFP8 uses HiFi2 with BF16 X/H multicast. Partial return rows are BF16. The final sum accumulates in
FP32 before packing to BF16.

## Use

Open the 8 × 4 mesh with the parameters returned by `device_params()` in [layer.py](layer.py).
Supply CPU tensors in input-by-output order. The router is `[3840,640]`. The shared gate and
up are `[3840,2944]` and down is `[2944,3840]`. Routed gate and up are `[640,3840,640]` and
down is `[640,640,3840]`. Expert IDs index the leading dimension.

```python
from models.demos.high_batch_moe import MoE

layer = MoE(mesh, tokens_per_chip=728, method="EP4WS8", bits=8)
weights = layer.pack(gate, up, down)
layer.bind(router, shared_gate, shared_up, shared_down, weights)

# x is already on this mesh. See tests/test_layer.py for host input sharding.
try:
    layer.capture(x)
    # Each subsequent producer must write to the same x buffer on CQ0.
    y = layer.replay()
    layer.check_capacity()
    # Consume y before the next call. The layer reuses its output buffer.
finally:
    layer.release()
```

Use `layer.forward(x)` for eager execution. Capture warms programs before recording. Replay
enqueues asynchronously on CQ0 without host routing or a host copy of the tokens. Keep buffers
alive, serialize calls and avoid conflicting L1 allocations during the trace lifetime.
Release traces before rebinding weights and before closing the mesh.

## Code map

| Module | What it builds |
|---|---|
| `layer.py` | `MoE`: picks the configs for a method and shape, owns the buffers, and runs the programs in order |
| `tuning.py` | every shape-dependent knob (per-precision rings, special cases such as EP4WS8 BFP8 at 1M tokens): add rows here, not `if`s in `layer.py` |
| `config.py` | the dataclasses (`LayerConfig`, `GroupConfig`, `StreamConfig`) and the chip layout (`GROUP_ORIGINS`, mux rows and columns, `DRAM_EAST_X`) |
| `kernel_args.py` | the order of every kernel argument list, by name; the builders pack by name and the kernels read `CT_<NAME>` / `RT_<NAME>` |
| `head.py`, `router.py` | the router: top-K, the per-expert token lists (WS), the route words (EP) |
| `stream.py`, `schedule.py`, `weights.py` | the routed experts: weight streaming over the torus lanes, its static schedule, and the packed weight layout |
| `shared.py` | the shared expert, and the fold that adds it and the routed rows into y |
| `ep.py`, `tree.py` | expert parallel: dispatch, lists, combine (EP4WS8, EP8WS4) and the EP32 reduction tree |

Kernel arguments: to add or move one, change its `Layout` in `kernel_args.py`, pack it by name in the builder, and read it
by name in the kernel. `python3 kernel_args.py --check OLD/kernels` shows that a refactor kept every kernel reading the
same slots.

Shared L1: the shared expert's two rings are reused while it is idle, by the EP lists (`ep.check_lists_arena`) and by
the fold's end ring (`shared.check_fold_ring`). `MoE()` runs both checks when it is built, so a config that does not
fit fails there with the sizes, not on an assert deep in a builder.

## Glossary

Sizes (`config.LayerConfig`, `GroupConfig`, `ep.EPConfig`, `shared.SharedConfig`):

| Name | Meaning |
|---|---|
| `T` | tokens a chip (`GroupConfig.T`: rows the chip's experts see, `C` x `TX` under EP) |
| `TX` | `T` + 1 rounded up to 32: the x rows, the last ones zero (row `T` is the lists' pad) |
| `H`, `I`, `IS` | hidden size, routed expert inner size, shared expert inner size |
| `nexp`, `K` | routed experts (on this chip's group under EP), routed experts a token (top-K) |
| `G`, `GC` | expert groups a chip (lanes of the stream), cores a group (`NR` x `NCOL` = 5 x 5) |
| `KT`, `HT`, `KTD` | H in tiles (K of gate/up, N of down), IS in tiles (K of the shared down) |
| `PAIRS` | inner-size tiles: one gate/up column pair each |
| `MMAX`, `RMAX`, `RS` | most rows an expert takes, in rows and in row tiles; an expert's token-list width |
| `C` | chips that share one copy of the experts (1 WS, 4 EP4WS8, 8 EP8WS4, 32 EP32) |
| `EPC` | experts a chip owns under EP (`nexp / C`) |
| `SP`, `KP` | dispatch piece (tokens a call) and the number of pieces |
| `CAP`, `EPO` | the lists' record capacity and experts an owner core sorts (`ep.LISTS_CAP`, `LISTS_EPO`) |
| `S`, `KSH` | result rows a token, and the row the shared expert writes |

Rings and staging (L1, in slots):

| Name | Meaning |
|---|---|
| `NS` | h ring rows (routed: `GroupConfig.NS`; shared: `SharedConfig.NS`) |
| `NX`, `BK` | shared x ring blocks, K tiles a block |
| `CHT` | tiles a weight packet on the fabric (20 BFP4, 10 BFP8) |
| `NL` | logical lanes a cycle edge and direction |
| `slots`, `keep` | the weight slots of a core and the experts each takes; slots an owner leaves free when it injects |
| `fk_*` | full-K stream knobs: `fk_x_ring` x ring rows, `fk_xst` tilized x staging, `fk_tl` tilizers, `fk_t4` row-4 tilizers and `fk_t4_reads` their reads in flight, `fk_feed` a spare core that feeds x (`fk_feed_*` its staging and reads), `hub_x` the x hub reads K blocks itself |

Placement:

| Name | Meaning |
|---|---|
| `origins` | top-left core of each group (`config.GROUP_ORIGINS`) |
| `mux_cols`, `mux_rows` | column and rows of each group's fabric muxes |
| `oside` | EP-4's result layout: which DRAM side a core writes (its half: `config.east_half`) |
| `striped` | WS with each lane's slices split across both links of an edge (the same method, another link layout) |

## Capacity and validation

The plan accepts 160–31,250 tokens per chip. EP8WS4 also needs `8*TX <= 131072`. EP32 is
bounded to 3,488 tokens per chip and targets approximately uniform routing. These bounds are
allocation limits. Only a subset of lengths and distributions has been tested.

**Check capacity on every new EP input before using its output.** The check reads the latest
device status and synchronizes with the queue. It is separate from the device trace. A failed
check invalidates the result. Discard it and use WS with its own packed weights for unbounded
routing skew. No automatic fallback is performed.

- EP4WS8 and EP8WS4 reserve a finite number of expert result rows and list records. See
  [ep.py](ep.py) for the row and list limits.
- EP32 reserves 3,072 rows per expert, TX assignments per source and owner, and at most eight
  matches per token on one owner. Per-source expert lists, port metadata and the three-bank
  transit ring are also bounded. See [tree.py](tree.py) and [lists.cpp](kernels/lists.cpp).
- This package contains correctness tests. Synthetic test inputs and seeded routing are not
  model accuracy measurements.
