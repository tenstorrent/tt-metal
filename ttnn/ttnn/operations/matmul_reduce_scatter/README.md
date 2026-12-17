# matmul_reduce_scatter

## What it computes

Each device in a group of G devices along `cluster_axis` holds a K-slice of the activations and the
matching K-slice of the weight. The op multiplies them, sums the G partial products across the group and leaves
each device with its own 1/G of the sum:

```
P      = Σ_g  A[g] @ W[g]                                       # (..., M, N)
out[p] = P[..., p·M/G:(p+1)·M/G, :]    (scatter_dim = -2)       # (..., M/G, N)
out[p] = P[..., :, p·N/G:(p+1)·N/G]    (scatter_dim = -1)       # (..., M, N/G)
```

`p` is the device's position in its group (its column for `cluster_axis=1`, its row for `cluster_axis=0`). Groups
along the other mesh axis run independently, at the same time.

| Tensor | Per-device shape | Dtype | Layout / placement |
|---|---|---|---|
| `input_tensor` (A) | `(..., M, K)`, rank 2–4, leading dims 1 | bfloat16 or bfloat8_b | TILE, DRAM interleaved |
| `weight` (W) | `(K, N)` | bfloat16, bfloat8_b or bfloat4_b | TILE, DRAM interleaved |
| output | `(..., M/G, N)` or `(..., M, N/G)` | always bfloat16 | TILE, interleaved (`memory_config`, default DRAM) |

Shapes and dtypes must be identical on every device. The scattered dim must split into G tile-aligned blocks
(`M % (32·G) == 0` for −2, `N % (32·G) == 0` for −1). The output is bfloat16 whatever the activation dtype, because
it is a reduced sum that feeds the residual stream.

This is the tensor-parallel row-parallel linear: the attention output projection and the MLP down projection of a
transformer layer. The target workload is DeepSeek-family prefill, where it replaces
`ttnn.experimental.matmul_reduce_scatter_prefill` (MLA o_proj and q_a_proj, dense FFN down_proj, DFlash/DSpark fc,
MiMo o_proj and MLP down) at TP = G = 4 with 640 rows per chip, or 1280 / 2560 rows when prefill is packed.

## API

<!-- generated:api -->
```python
ttnn.operations.matmul_reduce_scatter.matmul_reduce_scatter(input_tensor, weight, *, cluster_axis, scatter_dim=-2, topology=Topology.Linear, num_links=None, compute_kernel_config=None, memory_config=None)
```

Fused matmul + reduce-scatter (SUM) over the devices along `cluster_axis`, in one dispatch.

Default `compute_kernel_config` (`default_compute_kernel_config()`): `math_fidelity=HiFi2`, `fp32_dest_acc_en=True`, `math_approx_mode=False`, `dst_full_sync_en=False`, `bfp8_pack_precise=False`.
<!-- /generated:api -->

## Support

<!-- generated:support -->
| Axis | Supported values |
|---|---|
| `dtype` | `BFLOAT16`, `BFLOAT8_B` |
| `weight_dtype` | `BFLOAT16`, `BFLOAT8_B`, `BFLOAT4_B` |
| `layout` | `TILE` |
| `alignment` (derived from the input shapes) | `tile_aligned` |
| `cluster_axis` | `0`, `1` |
| `scatter_dim` | `-2`, `-1` |
| `topology` | `Linear`, `Ring` |
| `num_links` | `1`, `2` |

No excluded combinations.

`validate()` raises `NotImplementedError` for any input outside this table.
<!-- /generated:support -->

## Performance

<!-- generated:performance -->
No optimization ledger: this op has no recorded performance cases.
<!-- /generated:performance -->

## How it works

Everything runs in one `ttnn.generic_op` dispatch. The program is a `MeshProgramDescriptor` with one
program per device, because peers, fabric connections and the position `p` differ per device. The host plan
(`make_plan` in `matmul_reduce_scatter_program_descriptor.py`) derives every block size, CB depth, runtime-arg table
and semaphore count. No kernel holds a literal core or block count.

**Core layout.** The worker grid is `gx × gy`. Column `gx−1` is the *strip*, which holds `2·L` port cores (one per
direction and link, `L = num_links`). They sit in strip rows `[0, 2L)`, next to the Ethernet row
(`PORT_ROWS = "top"`). The other strip cells stay idle. The `(gx−1) × gy` rectangle does the matmul and is cut into
two halves: rows `[0, gy/2)` compute half 0 of every output block and send it East (forward), rows `[gy/2, gy)`
compute half 1 and send it West (backward). On the 640×2048×7168 development shape each half is 10 × 5 = 50 cores.

**Work split.** Each owner's output block (1/G of the scattered dim) is cut along its long side into `2·C` strips
("pieces"), C per half. `C ∈ {1, 2, 4}` is chosen on the host as `argmin max(t_matmul, t_dram)`, with ties within 3%
going to the larger C, then raised if a piece does not fit in L1. A piece is split over its half by a ceil split
into whole-tile per-core rectangles (`core_extent`, shared by host and kernels in
`kernels/matmul_reduce_scatter_common.hpp`). The orientation (M on the 5 rows or on the 10 columns) is the one with
the fewest tiles on the busiest core. On a STREAMed axis the short remainder strip rotates across lines from piece to
piece (`LINE_ROTATE = "piece"`), which takes the busiest core of the 640×2048×7168 shape from 48 to 46 tiles. K is
never split across cores. It is accumulated in DEST in K-blocks of `kb` tiles (the largest divisor of Kt that fits),
with an fp32 spill CB between K-blocks.

**Transport schedule.** With `topology=Ring` and G ≥ 3, each half runs a bidirectional ring. At step t, chip s
computes the piece of owner `(s ∓ (1+t)) mod G`: it adds the partial that arrived from its upstream neighbour and
forwards the sum, and its own block comes last. Linear (and a G = 2 Ring) uses the line schedule. A piece of owner b
moves toward b from both ends of the line. Items are ordered by estimated arrival time (`LINE_ORDER = "arrival"`),
farthest owner first within a direction and the own block last. A piece is handed to its port as soon as it is
finished, so transport of early pieces overlaps the matmul of later ones.

**Kernels.**

| Kernel | Runs on | What it does |
|---|---|---|
| `matmul_reduce_scatter_reader.cpp` | matmul cores, NCRISC / NoC0 | DRAM reads of A and W. One sender per line reads the line's tiles. Senders are staggered on a diagonal (`SENDER_PLACEMENT = "Staggered"`) so they do not share one NoC0 link. When Nt is a multiple of the DRAM bank count, W is read with bank-column addressing. A is multicast to its line. When both halves need the same A rows, the A line is the whole rectangle column and A is read once per chip. A resident operand is reused by credit-only CB re-pushes. |
| `matmul_reduce_scatter_compute.cpp` | matmul cores | `compute_kernel_lib::matmul_block` per piece in fp32 DEST. On the last K-block a `PostComputeFn` hook waits for the arrival(s) and runs `add_tiles(landing, zero)` with `acc_to_dest`, so each cross-chip add accumulates in fp32 DEST before the bf16 pack into `cb_finished`. On Line end chips the finish is `hold`: the whole matmul is packed fp32 to `cb_hold`, then reloaded losslessly into DEST and the same adds run. |
| `matmul_reduce_scatter_writer.cpp` | matmul cores, BRISC / NoC1 | One non-blocking polling loop with three duties. It lands arrivals (global arrival semaphore → `cb_landing_*` credits), hands finished pieces to a port or stores the core's final pieces to the output, and issues the W-line multicast on NoC1 for the windows its reader read on NoC0. |
| `matmul_reduce_scatter_port_reader.cpp` | strip ports | Pulls finished piece tiles from the served matmul cores' `cb_finished` slots into `cb_port_stage`, with up to `PORT_READ_DEPTH = 4` reads in flight across cores. |
| `matmul_reduce_scatter_port_sender.cpp` | strip ports | Does a one-time ready fence with the neighbour's port, then sends each stage page as one fabric packet into the same logical core's landing slot on the neighbour. Up to `STAGE_BATCH = 4` packets go out per flush. Only every 8th served core (`ARRIVAL_FLUSH_GROUP = 8`) gets a flushed fused write + increment, and its writer forwards a local increment to the other 7. |

A port's sender runs on NoC0 and its reader on NoC1 when its link's Ethernet core is nearer eastward
(`PORT_NOC = "far"`). Other ports keep the sender on NoC1. Matmul core k is served by link `k % L`.

**Circular buffers that matter.**

| CB | Holds | Depth |
|---|---|---|
| 0 `cb_act_window` / 1 `cb_weight_window` | A / W windows. The owner-invariant operand is resident when it fits (CALL, or STEP per ring step); otherwise it streams in `kb`-wide K-windows. | resident: exactly the slab set. Streamed: `D_STREAM = 2` windows. |
| 2 `cb_partial_spill` | fp32 partial between K-blocks (`UnpackToDestFp32`) | one piece, only if `Kt/kb > 1` |
| 3 `cb_finished` | bf16 finished pieces, backed by an L1 scratch tensor so ports can read them remotely | `D_FIN = 2` piece slots (`LINE_D_FIN = 4` on Line when the K-block still fits) |
| 4 / 5 `cb_landing_fwd` / `_bwd` | arrivals written directly by the fabric, scratch-backed, same address on every chip | all arrivals per call where L1 allows, so upstream credits are not needed |
| 7 `cb_hold` | fp32 matmul result on Line end chips (hold finish) | one piece |
| 8 `cb_port_stage` | one fabric packet per page (`min(max payload / 2048, core tiles)`: 7 tiles at the production 14 KiB payload) | `D_STAGE = 8` |

**Knobs at their current values.** `HALVES = 2`, `C` from the host rule, `kb` the largest fitting divisor of Kt
(Ring with one K-block: the largest divisor `≤ Kt/2`; end chips on Line: `≤ Kt/4`, `END_POLICY = "first_send"`),
`D_STREAM = 2`, `D_FIN = 2` (Line: 4 when the K-block still fits), `D_STAGE = 8`,
`PORT_READ_DEPTH = 4`, `STAGE_BATCH = 4`, `ARRIVAL_FLUSH_GROUP = 8`, `PORT_ROWS = "top"`, `PORT_NOC = "far"`,
`LINE_ORDER = "arrival"`, `LINE_ROTATE = "piece"`, `SENDER_PLACEMENT = "Staggered"`, `ASYNC_MCAST = True`,
`MCAST_ROUND_TILES = 0` (one multicast round per window), `DEST_SYNC = "caller"`.

**Why it is fast.** There are no ledger cases yet. The development measurements were taken on 640×2048×7168
(A bf16, W bf8b, HiFi2, scatter_dim −1, 2 links), run as a Linear G = 4 line on a 2×4 Blackhole box because the
target Ring cannot close there. On that shape the op runs in 135.0 µs on the fastest chip (138.9 µs slowest),
2.18× its 61.8 µs matmul-bound SOL. The 1×8 ring mock runs the same shape on the Ring path in 119.6 µs. Measured
stage by stage on the Line stand-in:

| Stage alone | Fastest chip (µs) |
|---|---|
| transport | 114.1 |
| local work (operand path + matmul, no transport) | 96.6 |
| matmul | 79.1 |
| operand path (DRAM reads + multicast) | 64.0 |

On Line the binding resource is the end chip's outgoing link, which carries G−1 = 3 blocks (6.9 MB) at about
32.8 GB/s per link. That is the rate the fabric examples measure for FABRIC_2D on 2 links. The remaining ~21 µs
is time to the first send. On a Ring each link carries half as much, so local work binds. The matmul is at its
whole-tile floor: 46 tiles × Kt 64 × 32 HiFi2 cycles plus about 9 µs of fixed scaffolding.

## Limits and remaining headroom

**Not supported.**

| Item | Kind |
|---|---|
| Non-tile-aligned M, K or N (`alignment = non_aligned`) | not attempted; refused by `validate()` |
| ROW_MAJOR layout | not attempted |
| Sharded input or output | input must be DRAM interleaved. A sharded `memory_config` raises `ValueError`. |
| Leading (batch) dims other than 1 | outside the input contract; raises `ValueError` |
| A scattered dim that does not split into G tile blocks | caller error (`ValueError`) |
| `num_links` above what the cluster discovered, or `2·L` ports that do not fit the strip | caller error (`ValueError`) |
| Ring on an axis with no wrap link or on a non-torus fabric config | caller error (`ValueError`). A G = 2 Ring runs the line schedule. |
| G > 32 | host assert (fixed-width schedule tables in runtime args) |

**Precision.** The matmul always runs with fp32 DEST, and every cross-chip add accumulates in fp32 DEST.
`fp32_dest_acc_en=False` is accepted and still runs fp32; a bf16-DEST probe measured no speed difference. Partials
travel between chips in bf16, which is the main error source. Measured worst device: PCC 0.999991 and relative RMS
0.0051 with bf16 activations, and PCC ≥ 0.999995 and relative RMS 0.0030 with bf8b activations. These held on shapes
up to 640×8448×7168, including the K-blocked spill paths. Output is always bf16.

**L1 bound.** Per-core L1 stays bounded for any M, N or K. When the resident slabs do not fit, the owner-invariant
operand streams (STREAM regime) and is re-read once per piece that uses it: A up to G·C× for −1, W up to G× for −2.
That is the cost of the bound. The 2560×8448×7168 STREAM shape takes about 1836 µs on the Linear stand-in.

**Remaining headroom.** There is no ledger case, so no SOL gap is recorded on a ledger case. On the 640×2048×7168
Linear stand-in, 135.0 µs against the 61.8 µs SOL leaves 73.2 µs:

- *Transport (Line edge link), 114 µs alone.* The link already runs at the FABRIC_2D example rate. FABRIC_1D would be
  faster on a line, but the caller owns the fabric config. Tried without gain: packets of 14 KiB spanning two cores
  (scatter write: null), a port under its Ethernet core (not possible with the matmul rectangle intact), and stage
  depth / pull depth / batch variations (flat). Splitting cores unevenly between the two links (54% on the near link)
  measured null after the other changes; nearby splits regressed.
- *Time to the first send, ~21 µs.* Tried without gain: gating half 1 behind half 0, prefetching all of item 0's A,
  `C = 4` (smaller pieces send sooner, but are slower on the link and in the matmul), and the hold finish or smaller
  `kb` on middle chips.
- *Operand path, 64.0 µs vs 40.1 µs DRAM SOL.* Tried without gain: multicast on NoC1 through dynamic-NoC mode
  (+5 µs on its own), every line member reading and multicasting a slice (read −11.5%, multicast nearly 2×),
  multicast rounds within a window, and stateful column-major W reads.
- *Matmul, 79.1 µs vs 61.8 µs.* DEST full sync was flat on this shape and +3.8% on the K-blocked STREAM shape, so
  it is parked. Using the idle strip cells as matmul cores cannot lower the busiest core's tile count on this
  shape. Going further needs non-rectangular work splits or a smaller fixed per-window cost.

**Next levers named.** On the Ring target, where local work binds: deeper W windows (`D_STREAM`) now that the W
multicast runs on BRISC, and fewer bytes in the end chip's first item. `finish_lag` (matmul of item i+1 before
waiting on arrival i) and dedicated adder cores have not been built.

## Testing

<!-- generated:testing -->
```bash
scripts/run_safe_pytest.sh eval/golden_tests/matmul_reduce_scatter/   # golden suite
python3 -m eval.ledger measure matmul_reduce_scatter                  # re-measure the ledger cases
```
<!-- /generated:testing -->
