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

`MoE(mesh, T, "WS", bits, striped=True)` selects one-way weight streaming over both links of each
torus edge. Each of the two edge-disjoint cycles carries two compute groups, one per direction, and
even and odd workers of a group receive their slices over different physical links. BFP4 also rotates
incoming experts over all four weight slots. The expert-to-chip mapping differs from plain WS, so pack
weights with the striped plan. On one 160 W Galaxy with uniform top-12 routing, striped BFP8 took
46.4 ms per layer at 1M tokens against 54.3 ms for EP4WS8 and 70.6 ms for plain WS, and striped BFP4
took 31.0 ms against 31.5 ms for plain WS. EP4WS8 remains faster with BFP8 at 588K tokens and below,
and when each chip favours a different set of experts.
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
