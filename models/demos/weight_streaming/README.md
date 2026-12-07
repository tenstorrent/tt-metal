# Weight-streaming MoE layer

A MoE layer for very long prefill chunks (about 1M tokens over a 32-chip Galaxy: T = 31,250 tokens a chip).
Instead of moving tokens to the chips that hold their experts, **every chip keeps its tokens and the expert
weights travel**: each chip computes every routed expert on its own tokens while the experts stream around the
mesh. With 640 experts of 4.15 MB (bfp4) and ~586 routed rows per expert per chip, moving the weights (2.6 GB a
chip) is far cheaper than moving the tokens' activations, and the chips never wait on each other's tokens.

Model shape (the defaults): H 3840, 640 routed experts with I 640, top-12 routing (softmax), one shared expert with
IS 2944. Weights bfp4, activations bf16 / bfp8.

## The layer

Three programs a chip, back to back (`layer.py`); each chip works on its own T tokens, and only the expert stream
crosses chips. The phases meet in DRAM.

| phase | file | what it does | Galaxy (traced, ms; the 20-core lane, WORKLOG stage 19) |
|---|---|---|---|
| head | `head.py`, `kernels/head_*` | router logits x W_r, each token's top 12 and gate weights w, and per expert its token list, result-row list and count | 2.7 |
| stream | `stream.py`, `kernels/stream_*` | every routed expert on the chip's tokens: gate/up, SwiGLU, down; each down row written straight to its token's result row | 28.6 |
| fold | `fold.py`, `kernels/shared_*`, `kernels/fold_*` | the shared expert, and y[t] = sum_k w[t, k] row[t, k] + shared(x[t]) | 9.4 |

The result buffer is row-major `[T * 12 + 16, H]` bf16: row `t * 12 + k` holds token t's k-th routed expert's output
(the 16 spare rows absorb the posted writes' fence).

### The stream (`stream.py`)

- **Groups and lanes.** A chip's routed-expert cores form G = 4 groups of 25 cores (5 x 5, in logical columns 1-5 /
  7-11, rows 0-4 / 5-9; each group's fabric muxes in the column west of it). Group g serves lane g: one Hamiltonian
  cycle through every chip on one link. On the Galaxy torus two edge-disjoint cycles x 2 links give 4 bidirectional
  lanes; on a 4-chip ring, one cycle x 2 links x 2 directions gives 4 one-way lanes. Lane g carries experts g, g + 4,
  g + 8, ... Each chip places its lanes on the group rectangles by the ethernet cores they send on
  (`stream.place_lanes`), so the muxes' paths to their routers share as few links as possible.
- **Weights.** Each chip holds 1 / N of the experts in DRAM (`weights.py`: each expert sliced per group core).
  Core j of a group holds slice j of an expert in one of 4 weight slots (the same L1 address on every core and
  chip). A chip's own experts are read from DRAM into a slot; every expert is forwarded on by the group cores
  themselves, packet by packet (20 tiles, 11.5 KB), into the same core and slot of the next chip, through the group's
  fabric mux.
- **Schedule** (`schedule.py`). A static schedule, computed on the host by a lock-step model of a lane, fixes per
  chip and slot the experts it holds in turn and the compute order. A slot's next occupant is only sent once the slot
  has freed its previous one (a credit back one hop); every wait is on an earlier event in the model, so the lanes
  cannot deadlock. The kernels follow per-chip tables built from it.
- **Compute: 5 x 5 K-split groups** (`config.GroupConfig`). The gate/up's K (120 tiles) is split over the rows (rows
  0-3 25 tiles, row 4 the last 20) and its 20 pairs over the columns (4 a column). Core (c, r) gathers and tilizes
  the expert's rows q with q % 5 == c and sends them to its row; it computes the partials of its column's 4 pairs
  over its K slice and sends them to the column's 4 owners (rows 0-3), each of which folds the 5 partials of its pair
  into an h tile; the owners send their h tiles to the group's hub (core 0), which multicasts each 20-tile h row to
  the group. Owners run 4 down columns, row 4 runs 8, so every core does about the same work a row. Each core writes
  its part of each down row straight to the token's result row (posted, fenced at the end).
- **NoC split.** Inside a group's rectangle NOC0 carries only transfers that stay in it (the BRISC's: x rows east,
  partials and credits south, the hub's multicasts); everything crossing its border (DRAM, fabric) or going west /
  north runs on NOC1 from the NCRISC.

### Tracing

The traced layer (`layer.layer_programs`, `TRACED_PHASES`) has no host writes: the programs' L1 state words are zeroed
on device (`common.DEVICE_ZERO`). The stream is built once to zero its state, the chips pass a device barrier (two
tiny all-gathers, so no stream's fabric writes land on a chip before that chip's zeros), and it is built again - at
the same addresses, which is asserted - and run.

## Running

Device tests on this repo go through `./scripts/run_safe_pytest.sh`.

| machine | test | notes |
|---|---|---|
| Galaxy (8 x 4) | `test_layer_galaxy`, `test_layer_trace_galaxy`, `test_layer_soak_galaxy` | FABRIC_2D_TORUS_XY |
| QuietBox (4 x p300c) | `test_layer_qb`, `test_layer_qb_perf`, `test_layer_trace_qb` | a 1 x 4 RING mesh graph descriptor in `TT_MESH_GRAPH_DESC_PATH` (2 channels a pair); `WS_QB_LANES=bidir` for 2 bidirectional lanes (G 2). The stream's 12 x 10 grid needs `TT_METAL_SLOW_DISPATCH_MODE=1` on p300c (fast dispatch leaves 11 x 10), so no traces there |
| host only | `test_schedule` | the Galaxy and QuietBox schedules replayed with random step costs (no deadlock) |

Environment: `WS_WARM` / `WS_MEAS` (layers or replays), `WS_TOKENS` (tokens a chip checked against torch),
`WS_CHIPS` (chips checked), `WS_T` (tokens a chip), `WS_HASH=1` (output hashes logged), `WS_CHECK=0` / `full`
(timing only / exhaustive), `WS_PERF=1` (timing only),
`WS_CAPTURE=<path>` (every kernel build and program's arguments captured: the no-change check used when this
package was cleaned up).

## Where things stand

| | head | stream | fold | layer |
|---|---|---|---|---|
| Galaxy, traced, 5 x 5 lane (ws_expert `WSY_L5=1`, b08u02, 130 W) | | | | 39.2 |
| Galaxy, traced, the earlier 20-core K split (WORKLOG stage 19, b08u08) | 2.69 | 28.63 | 9.44 | 41.9 |
| QuietBox ring, G 4 one-way, eager device times | 3.53 | 29.6 | 9.86 | |
| QuietBox ring, G 2 bidirectional, eager device times | 3.54 | 44.1 | 9.87 | |
| targets (WORKLOG) | | 14.8 | 7.5 | |

On the QuietBox each chip takes in 480 experts over 4 link directions (1.6 x the Galaxy's load per link); weight
delivery alone (no compute) takes ~20 ms there at ~22-24 GB/s a link direction, at 200G and 400G alike: the mux ->
router path, not the links, sets it. Under load the chips sit at their power limit and AICLK drops from 1350 to
~1300-1325 MHz.

## Test inputs

`layer.make_layer` keeps a run's setup to seconds: the tokens and the router's and the shared expert's weights are
drawn on the host (small), the routed experts' weights are built on the device - each chip's slices tensor is a pool
of 7919 random tiles repeated (`expert_slices`), every value exact in bfp4 - and the reference rebuilds only the
experts it needs from the pools (`expert_weights`). The checks and hashes read back only sampled token windows
(64 tokens checked, 128 hashed a chip); `WS_CHECK=full` adds the exhaustive list check and hashes every output row
(minutes: the full readback runs at ~32 MB/s). On the QuietBox: `test_layer_qb_perf` (both lane kinds, timing only)
~19 s, `test_layer_qb` checked and hashed ~23 s.

## History

`models/demos/ws_expert/` holds the experiments that led here (`WORKLOG.md`: the numbers and the dead ends;
`FABRIC_FINDINGS.md`: fabric bandwidth findings) and the EP-4 work, which still uses it. This package is the
weight-streaming layer only, with the 5 x 5 lane (ws_expert's `ws_lane5.py` and `l5h_*` / `l5_compute` kernels in
the configuration the layer runs). The port was checked in two steps against ws_expert's `WSY_L5=1` layer on the
QuietBox ring (one-way and bidirectional): the restructure with every program's arguments unchanged built the same
binaries, arguments, CBs and semaphores and the same outputs bit for bit; the cleanup (unused arguments and
diagnostics dropped) gave bit-identical outputs at the same or lower device times.
