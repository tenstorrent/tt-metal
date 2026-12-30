# moe_tail

```python
ttnn.experimental.moe_block.moe_tail(
    y_own, shared_expert, *, resources, row_blocks, w_up=None, math_fidelity=HiFi2,
    output=None, actual_start=None, actual_end=None, metadata=None, split=0, active_blocks=0,
)
```

The last op of the MoE block returns the routed experts' combined rows to the residual layout
`[1, 1, S/SP, H/TP]` and adds the shared expert's output when present. Each mesh row is a TP group.
Pass the head's `row_blocks` to both weight preparation and the tail. Use one block for a standalone call.
For a chunk-aligned pack, also pass the head's `active_blocks`. Zero selects all blocks.
Both paths limit compute and communication to the live prefix. Output writers zero the
remaining blocks so a reused residual buffer keeps its packed shape without stale rows.

The optional grouped schedule for whole groups of live chunks plans the latent projection with BF8
`W_up` weights. Use the primary schedule for BF16 weights. Activations and outputs remain BF16.

Workers that read the shared expert and write output on the same NoC use posted DRAM writes.
They flush before releasing each source page. After the last read, each worker rewrites the
first word of its last tile in each touched bank on the same VC and waits for the acknowledgments.

## What it does

The model's `resources.dims().latent_dim` selects the implementation.

| case | models | equivalent ops |
|---|---|---|
| all-to-all (most models) | GLM-5.3, K2.7, GLM-Flash, DSv4.1-Flash | `tilize(y_own) + shared_expert`, then a TP all-to-all (each chip keeps its `H/TP` column block of every chip's rows) |
| latent engine | Kimi-K3 and K3.1 | a TP all-gather of the latent rows, `rmsnorm(latent) @ W_up[:, this chip's H/TP columns] + shared_expert` |

The combine output `y_own` contains this chip's rows in row-major order. Its shape is
`[1, 1, S/N, H]` for all-to-all or `[1, 1, S/N, latent_dim]` for the latent engine.
The head supplies `shared_expert` in standard 32×32 BF16 tiles. It is optional for all-to-all.
Both inputs must use compact storage. The kernels compute row strides from the logical width.
The latent engine also requires `w_up`. Call
`prepare_moe_tail_weights(latent_up, latent_norm, *, resources, row_blocks, dtype=bfloat8_b)`
once per layer to fold the norm weights into the projection and pack the result.

## How

`ttnn::prim::moe_block_tail` selects one of two program factories. Each builds one program for the whole mesh.

**All-to-all** (`TailAllToAllFactory`, `device/kernels/all_to_all/`)

All models using this factory send from worker L1. The input and final output live in DRAM.
The workers read the combined rows on NoC 0 and the optional shared expert output on NoC 1.
Compute tilizes each row and adds the shared contribution when present. A worker owns up to eight
tile columns. Local workers write directly to the output. Each remote worker signals only the
ports that read its destination, and only those ports release the worker for the next window.

Each port reads a destination's tiles as soon as its workers finish. The port alternates two NoC
transaction IDs to overlap reads and sends each packet with an inline fabric header. The packet layout
follows the model's payload limit and the destination's DRAM bank layout. The sender tracks the
ready handshake and the arrival count across all row blocks.

The planner sizes the output window against free L1 on both workers and ports. It reserves
space for packet staging, counters, padding and arguments. Each worker holds up to 20 tile rows
(at most 320 KiB). Larger calls reuse these slots. Planning fails if even one slot cannot fit.
Each remote writer holds its compute output until each carrying port finishes
its last read, clears the counters and signals the workers. Only then can compute overwrite the window.

For packed or padded calls the workers and ports read the live rows from device metadata on every
replay. They advance through the same compact sequence of live tile rows across block boundaries.
A skipped tile consumes no L1 slot. Local workers zero the corresponding output. The sender
combines any remaining arrival counts into one flushed increment per destination at the end of
the block. A partly live tile is processed in full.

**All-to-all scheduling**

Each direction sends its farthest destination first. The planner reads routes from the mesh's
first-hop table. A peer has one route and two target cores. On a ring tie the peer may send
its reply through a different port from the one that receives our packets.
Workers start the first destination in each direction together, space subsequent DRAM bursts by
2,100 cycles and start local work last. The counters enforce all dependencies independently of
these timing offsets.

Each worker gets the largest divisor of the destination width up to eight tile columns.
When a destination needs several passes over the banks, the planner reduces wider assignments
to six columns if six divides the width and the grid has room. This lets more workers read in
parallel and reduces each worker's write burst when clearing skipped rows.
Each link traverses its assigned DRAM banks in order. Further passes over those banks carry
the remaining tiles, including a partial packet if needed. The model determines the payload limit.

Each port has 16 packet slots. The sender prepares one route per destination during the handshake.
If a port has one destination or holds an integral number of live rows, every slot always uses
the same route. Otherwise the sender copies the destination's route into the slot before sending.
Padding consumes no packet slots.

**Latent engine** (`TailEngineFactory`, `device/kernels/latent_engine/`):
- Pairs of workers each project one K half. The gather ports send latent rows into L1.
  `engine_row_exchange_writer` shares them across each logical row, and
  `engine_norm_projection_compute` accumulates the squares and projection in FP32.
  Both data movers can load disjoint rows of the first block. The reader loads W' and
  shared-expert tiles, exchanges projection partials and writes output over NoC 0.
- The general layout uses the last column for the four gather ports. On Blackhole, the
  seven-tile layout places the ports on both edges or folds the first projection row to make
  room for them alongside five output workers.

The host prepares each TP weight shard once and replicates it across SP rows.
The planner builds and caches geometry, schedules and port assignments per resource and block count. The mesh runs
one program. Data-movement kernels read per-core arguments from a DRAM table on each chip
(`common/args_table.hpp`). On cache hits, `write_program_addresses` updates the tensor addresses
in the common arguments. Counters are cumulative or re-armed by their waiters, so traced replays
need no reset.

## Tests

- `models/demos/deepseek_v3_d_p/tests/moe_block/test_moe_tail_all_to_all.py` checks the all-to-all
  against PyTorch on 4×4, 4×2 and 8×4 meshes, including a TP line. It covers dense calls,
  preallocated output, metadata changes on replay, empty tiles, restarts after a gap within
  a block, the full 64-tile live mask and worker window reuse.

- `tests/ttnn/unit_tests/operations/experimental/moe_block/test_moe_tail_lb.py` (a LoudBox, SP 2 x TP 4; GLM-5.3 and
  Kimi-K3): accuracy vs torch, determinism and traced device time.

- `tests/ttnn/unit_tests/operations/experimental/moe_block/moe_tail/test_moe_tail_loops_galaxy.py`
  compares consecutive one-block calls with a single multi-block call on an 8×4 torus.

## Selecting the Blackhole latent schedule

The head divides each split into row blocks. The tail uses the rows per TP group per block,
`split_tokens / SP / row_blocks`. For example, 2,560 tokens on 4×4 and 5,120 on 8×4
both give a single 640-row block. Always use the head's actual block count. At 10,240
tokens it can give two 1,280-row blocks on 4×4 and two 640-row blocks on 8×4.

The seven-tile layout requires a 12×10 Blackhole worker grid, SP on axis 0, TP 4, two links,
a 3,584-wide latent input, 1,792 local output columns, BFP8_B weights and the model's
7,232-byte payload. The planner checks local memory before widening any landing slot.
The block requires a torus on at least one axis for latent models.

| Rows per block | Blocks | TP ring | TP line |
|---:|---:|---|---|
| 640 | 1 | Four steps with staged sends | Four steps with staged sends |
| 640 | 3 | Three independent windows if they fit | Reuse one window |
| 640 | Other multi-block | Reuse one window | Reuse one window |
| 1,280 | 1 | Eight steps with local output | Same |
| 1,280 | 2 | Folded layout with two windows if they fit | Rectangular layout with one window |

Other row shapes retain the general schedule. On a TP line an endpoint has only one
neighbor and intermediate chips forward complete rows. Only a ring can relay the opposite
chip's rows in two directions. The ports use one 24-packet staging buffer. They publish groups
of three packets for the seven-tile layout and eight packets for the general layout.

### Three 640-row blocks

At 7,680 tokens on a 4×4 TP ring the head supplies three four-step blocks.
One projection slot holds 56 BF16 tiles and 11 FP32 tiles (159,744 bytes).
Trading one of four slots leaves three projection slots and pays for two extra
landing windows of 57,344 bytes plus 896 bytes of counters each. The host
also checks the ports' separate staging budget.

The ports wait for the initial gate once. While the engine projects one block,
the reader fetches the next block's local rows and compute tilizes them at step one.
The writer publishes their readiness to the next window. It carries the number
of rows already published and multicast into that block, then resets both
counts before preparing the following block. Each block retains its own counters
and data until the call completes. The output layout and payload remain unchanged.

## Synchronization in the latent engine

Each projection worker owns one contiguous K range. A worker publishes a panel only
after the corresponding gather shares have landed. Compute can square its local range
and start the projection as each panel becomes available. Weight multicasts stay in K order.
The reducer sums the FP32 squares in column order. Each partner exchanges its partial
projection and row sum before applying the normalization and adding the shared output.

Projection workers alternate between two four-tile FP32 DEST halves. They split
the matmul at the existing partner boundary, retaining the full weight row stride.
Between groups, PACK normalizes the previous step's output one tile at a time.
Each half holds both row sums in one tile, two partials and the shared output.
The second matmul can start while PACK finishes the last tile. Normally the worker
publishes the partner's partials after both groups finish. On the last step of the last
block, each partner projects the columns needed by its peer first. The reader can then
exchange those partials while compute finishes the previous output and projects the
local columns. Each dot product still accumulates in the same K order.
Dedicated output workers use full DEST and retain their usual column order.

Each pair exchanges partials through two alternating receive slots. Before sending step
`g`, the reader has received step `g-1` from its partner. The partner consumed `g-2`
before publishing `g-1`, so its slot for `g` is free. Only the final exchange may
publish before consuming the previous output, since no future exchange needs that
slot. The writer signals the reader when the sum is ready. Only the reader sends
partials and publishes received tiles.

Only the folded two-block ring uses dedicated output workers. The first worker row hosts
four ports and five output workers. Each output worker finishes column zero and the
reduction column for its pair on every step. The displaced projection cores occupy the
rightmost column and the gap between the ports.

## Timing the isolated tail

From the repository root in the release environment, run the following on the high-power Galaxy.

```bash
tests=models/demos/deepseek_v3_d_p/tests
MOE_TAIL_RUNS=151 "$tests/run_subtorus_4x4_tests.sh" --expect 8 -s "$tests/perf/benchmark_moe_tail.py"
```

Use `-k kimi_k3_1` or `-k glm53` with `--expect 4` for a single model.
Both use 2,560, 5,120, 7,680 and 10,240 tokens in 1, 1, 3 and 2 row blocks.
The benchmark compares eager and traced results on all 16 chips using seeded inputs.
Each `TAIL_RESULT` JSON record reports the slowest chip per replay, excluding the mesh barrier.
Compare the SHA-256 values across builds to catch numerical changes. Latency thresholds are
reported independently of correctness.

For dense GLM the benchmark also checks a call with all-live metadata. For T tokens, each chip
owns B = (T / 16) × 6,144 × 2 bytes. One quarter stays local and the other three travel 1, 1
and 2 hops. With balanced routes and four outgoing 25 GB/s links, the ideal fabric time is
B / 100,000 µs, excluding protocol overhead. With the shared input, DRAM traffic is 3 B
for the two reads and the final write.

For Kimi at `T` tokens, each chip receives three remote BF16 shards of shape `[T/16, 3584]`. Four directed links at
25 GB/s give a link-only lower bound of `0.01344 × T` microseconds. The median budget is 1.25× that bound and the
p90 budget is 1.35×. Passing this isolated check alone does not establish full-block performance.

| Tokens | Link SOL (µs) | Median limit (µs) | p90 limit (µs) |
|---:|---:|---:|---:|
| 2,560 | 34.41 | 43.01 | 46.45 |
| 5,120 | 68.81 | 86.02 | 92.90 |
| 7,680 | 103.22 | 129.02 | 139.35 |
| 10,240 | 137.63 | 172.03 | 185.79 |
