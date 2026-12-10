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
  fabric mux: a fabric mux V2 (`ttnn.experimental.fabric_mux_v2`; a forwarder RISC on NOC0 and a manager RISC a mux
  core), its map at the L1 allocator base of the mux cores (the group cores' L1 tensors leave too little
  circular-buffer space for it); one-way lanes carry their credits on header-only channels of the partner lane's mux.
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
(timing only / exhaustive), `WS_PERF=1` (timing only), `WS_WDT=bfp8` (bfp8 routed weights, below), `WS_FID=lofi` /
`hifi2` / `hifi4` (the stream's math fidelity),
`WS_CAPTURE=<path>` (every kernel build and program's arguments captured: the no-change check used when this
package was cleaned up).

## Where things stand

| | head | stream | fold | layer |
|---|---|---|---|---|
| Galaxy, traced, 5 x 5 lane (ws_expert `WSY_L5=1`, b08u02, 130 W) | | | | 39.2 |
| Galaxy, traced, the earlier 20-core K split (WORKLOG stage 19, b08u08) | 2.69 | 28.63 | 9.44 | 41.9 |
| QuietBox ring, G 4 one-way, eager device times (400G) | 3.52 | 30.0 | 9.86 | |
| QuietBox ring, G 2 bidirectional, eager device times (400G) | 3.52 | 45.4 | 9.84 | |
| targets (WORKLOG) | | 14.8 | 7.5 | |

On the QuietBox each chip takes in 480 experts over 4 link directions (1.6 x the Galaxy's load per link); weight
delivery alone (no compute, 1024 tokens a chip) takes 16.2 ms there at 400G (30.7 GB/s a link direction; 14.3 ms
with the four muxes on four NoC rows, `mux_rows` ((1, 3), (6, 8), (3, 1), (8, 6)), which costs the compute-bound
full run ~2 ms: the muxes' NOC0 paths cross the groups' rows). With the V1 mux it took 20.1 ms (24.8 GB/s): its
~185 cycles a packet on one RISC (credit back to the client, a blocking flush, the channel scan) cap one mux at
~42 GB/s with 11.5 KB packets and ~25 GB/s with 4.6 KB; V2 reaches the link (~48 GB/s) with 11.5 KB packets and
keeps 5.8 KB packets as fast in the stream (floor 16.6 ms, full 28.9 ms). Under load the chips sit at their power
limit and AICLK drops from 1350 to ~1300-1325 MHz.

The QuietBox stream is not compute bound: with every matmul compiled out it runs as long. At 200G (G 4 one-way, bfp4,
T 31250) it ran 29.5 ms against 22.6 ms of weight delivery (T 1024) and 24.8 ms with no DRAM traffic; the rest is
its DRAM traffic (6.43 GB a chip: x reads 2.88, result rows 2.88, own weights 0.66), all on NOC1:
- Result rows: a row's bank is its index mod 8, so half of every core's posted writes crossed the chip to the far DRAM
  column. `LayerConfig.side_rows` has the head give each expert slots whose rows sit on banks of the half its lane's
  group runs on (0-3 west, 4-7 east; 82% of rows with S = 12 under even routing): stream 29.4 -> 28.2 ms, head +0.2.
- Read bounds: a row tile's 32 x reads at once (and 4 weight chunks) congest NOC1; `StreamConfig.x_reads` 3 and
  `own_reads` 2 (`ring_stream`'s defaults; Galaxy's `torus_stream` keeps the old behaviour) took the one-way stream
  28.0 -> 26.7 ms (bidirectional 45.2 -> 45.0).
- Result-row writes: about 94k posted 256 / 512 B writes a core a layer, and one core issues 256 B writes at ~8 GB/s
  (~43 cycles each, the same at 512 B), so the NCRISC spends ~5 ms issuing them; writing them to local L1 instead
  still costs ~2.8 ms. Programming the command buffer once a row tile, or alternating two command buffers, gained
  nothing measurable; a 3-deep CB 17 (`y_ring` 3, `ring_stream`'s default, +32 KB L1) took 0.3 ms off one-way bfp4,
  0.4 bidirectional, 0.8 bfp8. 100% near-side rows (S = 16 slots) would take a further ~0.6 ms.
- Bench on the stream's cores (one chip, the stream's read / write mix): today's placement moves 339 GB/s; reads on
  NOC0 with the writes on NOC1 would move ~425 (512 peak), but the group's h multicast must stay on NOC0 (the fabric
  lands packets on NOC1, and nothing may enter a multicast rectangle from outside on its NoC), and sending the h rows
  as 24 unicasts from the hub instead cost 6 ms.

## bfp8 weights

`LayerConfig(w_dt=ttnn.bfloat8_b)` with `config.bfp8_stream(sc)` (tests: `WS_WDT=bfp8`). A bfp8 tile is 1088 B, 1.89 x
bfp4's 576, which changes three things:

- packets: 20 bfp8 tiles (21.8 KB) pass the router's 15232 B payload; 10 (10.6 KB) is the largest count that fits and
  divides every core's slice (200 / 80 owner, 160 / 160 row 4);
- weight slots: 4 x 320 bfp8 tiles (1.39 MB) do not fit a group core's L1 next to the ~600 KB of rings and CBs; 2 do
  (680 KB). With 2 slots one-way lanes schedule ("d0,any"), bidirectional ones deadlock in the schedule model (every
  2-slot spec tried); their smallest working spec, "d0,d1,any", needs ~180 KB more than a core has. So bfp8 runs
  one-way lanes only: the QuietBox's default, not the Galaxy's bidirectional torus lanes (`bfp8_stream` asserts);
- math fidelity: the weights are the matmuls' srcA, whose low mantissa bits LoFi drops. bfp4's 3 bits survive LoFi,
  bfp8's 7 do not, so bfp8 runs HiFi2 by default (`GroupConfig.math_fidelity`).

QuietBox ring, G 4 one-way, 400G, stream (eager device ms, median over chips 0 / 3), and the checked run's PCC against
torch on the same (exact) weights; the stream times with the V1 mux (V2: bfp4 LoFi 30.0, bfp8 HiFi2 39.3 - with 3
slots and the muxes on four rows 40.2 HiFi2 / 38.3 LoFi):

| weights | fidelity | stream | rows PCC | y PCC |
|---|---|---|---|---|
| bfp4 | LoFi | 29.7 | 0.99988 | 0.99988 |
| bfp4 | HiFi2 | 30.3 | | |
| bfp8 | LoFi | 44.6 | 0.99964 | 0.99984 |
| bfp8 | HiFi2 | 46.9 | 0.99988 | 0.99988 |

With the V1 mux the bfp8 stream is fabric bound: HiFi2 costs bfp4 0.8 ms and bfp8 2.3 ms; bfp8's 1.89 x bytes
cost ~15 ms (with V2 ~9). The device's
PCC is the same for both formats because the test weights are exact in each (the checks measure the device's
arithmetic, not the weights' quantization). The quantization itself, on random N(0, 1 / fan-in) weights of one expert
(256 random tokens, host): bfp4 weights give the expert's output PCC 0.97959 (20 % relative error) against bf16
weights, bfp8 0.99991 (1.4 %).

## Test inputs

`layer.make_layer` keeps a run's setup to seconds: the tokens and the router's and the shared expert's weights are
drawn on the host (small), the routed experts' weights are built on the device - each chip's slices tensor is a pool
of 7919 random tiles repeated (`expert_slices`), every value exact in the weights' format - and the reference rebuilds only the
experts it needs from the pools (`expert_weights`). The checks and hashes read back only sampled token windows
(64 tokens checked, 128 hashed a chip); `WS_CHECK=full` adds the exhaustive list check and hashes every output row
(minutes: the full readback runs at ~32 MB/s). On the QuietBox: `test_layer_qb_perf` (both lane kinds, timing only)
~19 s, `test_layer_qb` checked and hashed ~23 s.

## History

`WORKLOG.md` here: this package's changes since it left ws_expert, dated, with their numbers and dead ends (full K
and the QuietBox work of 2026-12-10 included); append to it.
`models/demos/ws_expert/` holds the experiments that led here (`WORKLOG.md`: the numbers and the dead ends;
`FABRIC_FINDINGS.md`: fabric bandwidth findings) and the EP-4 work, which still uses it. This package is the
weight-streaming layer only, with the 5 x 5 lane (ws_expert's `ws_lane5.py` and `l5h_*` / `l5_compute` kernels in
the configuration the layer runs). The port was checked in two steps against ws_expert's `WSY_L5=1` layer on the
QuietBox ring (one-way and bidirectional): the restructure with every program's arguments unchanged built the same
binaries, arguments, CBs and semaphores and the same outputs bit for bit; the cleanup (unused arguments and
diagnostics dropped) gave bit-identical outputs at the same or lower device times.
