# moe_head

The MoE head runs routing and the shared expert in one mesh program. Each tensor-parallel
(TP) rank starts with a slice of the input columns. Three tasks overlap on each chip.

- **Routing.** Matrix cores compute partial logits from local input. Fabric ports deliver the
  partials to the ranks that own the tokens. Router cores sum in a fixed FP32 order, select
  the top experts and build the route and combine plans.
- **Shared expert.** Ports gather the remaining input columns. Matrix cores can start gate
  and up as groups arrive. Each rank projects its local activated columns through its share of
  the down weights, then reduce-scatter sums the partial outputs.
- **Dispatch input.** For a latent model such as Kimi K3.1, the matrix cores also project the
  input and ports exchange the latent slices. GLM 5.3 uses the original input. On the last
  live chunk of each row block the engine prepares dispatch rows for all live chunks.

## Concepts

Each kernel loops over **row blocks**. Within a block the matrix grid handles one **row chunk**
at a time. A TP rank supplies one **shard** of the input columns (K). A **K step** is the
width of X multicast to the matrix cores for one multiply.

A **segment** determines compute order. The engine sweeps the same steps once per **pass**,
where each pass covers a subset of output columns. A **gather group** determines readiness.
Ports release a group of steps together, so compute can start before the whole segment arrives.

```text
for segment in K order:
    for pass in output columns:
        for step in segment:
            sums[pass] += X[step] @ W[pass, step]
        if last segment: activate gate/up and pack H for this pass
```

SiTU keeps a pass in DEST over a segment and stores FP32 partial sums in L1 between
segments. Wider passes for other activations span multiple DEST windows. The packer
accumulates their FP32 partial sums in L1 after each accumulation step.

The planner ranks feasible grid and K-step choices with `head_cost`. The chosen step,
pass count and X owners determine the segment length (`x_segment_steps`).
`x_gather_steps()` then sets the release granularity within each segment.

For a 2,560-token forward on the 4×4 Ring × Ring mesh, both plans use one block
and one row chunk. These are the selected layouts.

| Model | Shard (tiles) | K step (tiles) | Segment (steps) | Gather group (steps) | Gate/up passes |
|---|---:|---:|---:|---:|---:|
| Kimi K3.1 | 56 | 14 | 4 | 2 | 6 |
| GLM 5.3 | 48 | 6 | 2 | 1 | 1 |

## Pieces

| Piece | Where |
|---|---|
| Layout planner and its sizing | `device/head_plan.*`, `device/head_sizing.*` |
| Block-level plan (`model_checks`, the shape, `plan_moe_head`) cached in `MoEBlockResources` | `moe_head.*` |
| Kernels | `device/kernels/` |
| Mesh coordinates, core placement and gather schedules | `device/head_model.*` |
| Per-chip kernel arguments and shared program | `device/head_{engine,gather,router}_program.cpp`, `device/head_program.cpp` |
| Bank layout and packing | `device/head_weights.cpp` |
| Device operation (cached mesh workload, address-only cache hits) and host entry | `device/moe_head_device_operation.*`, `moe_head.*` |

## The device operation

`ttnn.experimental.moe_block.moe_head(x, weights, resources=, dtypes=, accumulators=)` runs one program for the mesh
and returns `MoEHeadOutputs` (shared_expert_output, routing_rows, dispatch_buffer, route_words and the combine
plan: counts, regions, token_index, table, plan - the resources' tensors). `prepare_moe_head_weights` lays out the
shared expert's and the router's weights in the head's layouts (`prepare_head_weights`) from host tensors. The first call plans the head, builds the host model and
creates the persistent words in the resources (`moe_head/...`); later calls only launch.

### Weight layout and reuse

Each tensor-parallel rank owns the input rows of the shared expert's down matrix
that correspond to its local gate/up outputs. It projects those activations locally,
then reduce-scatter sums the partial results and delivers each output shard to its rank.
The same protocol handles one or more row chunks.

`prepare_head_weights` stores gate/up, optional latent and down tiles in one bank-sharded tensor.
Each bank stores its regions consecutively. Only the end of each bank needs padding
to match the busiest bank. The router weights, bias and expert indices stay separate.
Reuse the pack on the same mesh and layer when the engine grid, tiles per core, K step,
weight dtype and fabric packet capacity match. Packet boundaries affect the down projection's
column split. Changing only the row chunks or router iterations does not require another pack.
Keep the tensors alive while any captured trace references them.

On an eight-bank Blackhole 4×4 Ring × Ring mesh, both examples use an 11×10 matrix grid
and two tile rows per core. The table gives the combined BF8 pack per chip per layer,
including bank padding. Each model keeps one pack across one, two and four requests of
2,560 tokens. Router tensors, routed experts and workspace are separate.

| Model | K step in tiles | BF8 tiles per bank | Resident MiB |
|---|---:|---:|---:|
| Kimi K3.1 | 14 | 5,042 | 41.85 |
| GLM 5.3 | 6 | 1,208 | 10.03 |

Each BF8 tile occupies 1,088 bytes. Multiply the tiles per bank by eight banks and the tile
size to get the allocation. Changing lengths adds no weight storage when the pack is reused.

Design notes:
- the arena is an L1 tensor given to the op (`arena=`; by default one the resources keep, which holds that L1 for
  good - a block passes one arena it shares between its ops), not one allocated each call: the CBs over its regions
  bind to it at their offsets, and the kernels take its base plus the region's offset. No holes or settling;
- the persistent words (mailboxes, flags, counters) are word tensors of the resources;
- every address argument is recorded with its source (a tensor, the arena, a word tensor) and offset. Every kernel's
  runtime and common args then move to per-chip DRAM tables (`head_args_to_dram`, common/args_table.hpp): the table
  holds an address arg's offset, the kernel adds its source's address (a common arg) when it loads its block into the
  arena's args region (`kHeadArgsBytes` past the regions); a compute kernel gets its block as a CB page from its
  core's BRISC. The chips' programs are then alike: one program for the mesh. A cache hit (override_runtime_arguments)
  writes every source's address into each kernel's common args and re-points the arena's CBs
  (`write_program_addresses`, common/args_table.hpp; the row blocks' words address too): no descriptor is rebuilt,
  nothing per chip or per core is written. The program hash holds no address;
- addresses are common runtime args, read once by each kernel into its args struct (`RouterCommonArgs`, the shared
  expert dataflow kernels' phase words address), never defines;
- fabric connections are main's (`append_fabric_connection_rt_args`, opened with `build_from_args`): their args stay
  runtime args (kept by the args table), the eth channel a per-device runtime arg of the one program for the mesh;
- the routing exchange's and the planner's ports follow the fabric's own first hop between every pair of chips
  (`MoEBlockResources::first_hops`, asked of the fabric's routing tables), and the gather's ring ties follow the
  fabric too: nothing assumes how the fabric routes;
- the routing exchange's Y hello (routing_exchange_y_sender) waits for the hellos that actually land on the chip (one more runtime
  arg, after the fabric connection's: `HeadModel::y_hellos_in`), not for one: on an unwrapped SP axis (a Y line,
  e.g. FABRIC_2D 8x4 or a 4x4 tray half) every row says hello Y+ except the far end, so the near end gets none (a
  wait for one would hang there) and the row before the far end two. A ring or 2 rows: one each.

## Padded chunks

`moe_head(..., actual_start=s, actual_end=e)`: main's chunked-prefill metadata scalars as they are (one-element uint32
DRAM tensors, replicated: the chunk's first real token's absolute position, one past its last). The chunk is in main's
KV-pad-aware rotated layout over the SP rows: an SP row's real rows are a
prefix of its rows, their count main's closed form (boundary slab / row / offset, two runs on the boundary row); TP chip
`p` owns the row's tokens `p S ..`, so its real tokens are that count less `p S`, clamped to `[0, S]`. With `s` chunk
aligned it is the natural order: the first `e - s` tokens real. The router kernels read both on device every call
(the named arg `padded_chunk`, common args 2..11), so a trace replays with the values of the moment. A chip's
padding tokens get no routes: the planner (`routing_planner::plan`) counts, stages and plans only the real ones
(counts, regions, token index, table, plan hold no padding row) and the route words of the rest are zero (no dispatch). The combine's accumulators write zeros for
a token with no rows. The shared expert uses a fixed matrix layout for the trace. Changing the live token count does not replan it.
Padded and unpadded calls use separate program cache entries.

## Row blocks

A call whose rows do not fit the head's L1 at once runs as k row blocks: one launch whose kernels loop over k blocks of
the call's rows (`device/kernels/row_block.hpp`: every kernel's `kernel_main` runs `row_block::begin` / its work /
`row_block::end` in a plain `for` loop; k is each kernel's named compile-time arg `row_blocks`). The head's planner
picks k (`plan_moe_head`, `HeadFit.row_blocks`): 1 wherever the rows fit, else the count whose plan fits with the least
predicted time; a pick of more than two row chunks a block gives way to the least predicted plan of at most two (any
count, within 1.3x of its predicted time). The counts give every block whole tile rows and whole pages of every DRAM
bank of x and the shared expert's output (the kernels step a block's stride a bank).
`MoEBlockConfig.force_head_row_blocks` defaults to zero for automatic planning. A caller that sets it must
supply a legal count satisfying these tile and page constraints. Flash F4 selects four blocks of 640 local rows
each to retain the F1 router's per-token TP ownership and sum order.

For packed forwards, `MoEBlockConfig.chunk_aligned` requests whole chunks per split and one or more
equal row blocks per chunk. The head first tries one block per chunk. When that does not fit, it tries
equal subdivisions before falling back to the ordinary masked schedule. `live_chunks` selects a prefix
within a split. Omitting the count and passing the full count select the same program.

The automatic schedule may group whole chunks when the prefix ends on a group boundary and both schedules
can share the weights, router and planner cores, and persistent buffers. The planner can increase the router
iteration count to retain the same cores. Both schedules use one arena sized to the larger requirement.
Use `allow_grouping=False` to run the ungrouped reference. Pass both `MoEHeadOutputs.row_blocks` (layout
capacity) and `active_blocks` (executed prefix) to the tail. The final active block clears unused routes
before dispatch so a shorter replay can safely reuse the buffers.

The dispatch, the routed experts and the combine run once on the call's rows whatever k is, so every expert's weights
are read once. The owner-order outputs are in the block layout: block b's owned tokens after block b - 1's (a chip owns
`S` tokens a block - `p S ..` of the block's `S C` rows of its SP row), in the routing rows, route words, dispatch rows
(`b S` on), the combine's rows and the shared expert's output; `MoEHeadOutputs.row_blocks` carries k to the tail, which
maps the owner rows back to the residual in the same layout (`moe_tail(row_blocks=)`).

What moves from one block to the next - x / y (`row_block_x_stride_bytes` / `row_block_y_stride_bytes` bytes a
bank), the dispatch rows (`row_block_dispatch_row_stride`), the padded span's first row (`row_block_padded_row_stride`,
block b's first SP row = b S C), the router's owner page and route words (`row_block_router_page_stride` /
`row_block_route_words_stride`) - each kernel adds `block x delta` itself.
Each intermediate block sends a 64-byte synchronization packet per destination. The same parity counters and
arrival barrier protect the next block. Only the last active block builds the routing plan. It reads the active prefix of routing rows
and reuses the router's dead buffers up to the bias (`router_layout(arrivals_first)`) when the planner fits.
For packed or padded requests, `TokenRows::real` selects the live spans of each row block. Heads with blocks also take planner-only cores
(`dataflow/routing_planner_core.cpp`, up to `kPlannerCores`) so the planner does not share a router core's L1 with the
router's buffers. The host builds block 0's program; a cache miss also builds block 1's and the last block's and checks
that every argument that differs by the block is one of those deltas (`row_block_detail::check_row_block_args`).

CBs advance across blocks as they do across row chunks. Between blocks, `row_block::end` drains outstanding
operations and runs one chip barrier. Each core's lead waits for its local processors and signals the coordinator.
The coordinator releases the next block by multicasting the block number to the participating cores.

Each X port opens its fabric connection on first use and keeps the connection and packet headers until the end
of the launch. Neighbor and latent destinations stay fixed. The sender updates routing and logits headers as
destinations change. Each block still exchanges readiness signals and returns buffer credits before reuse.
After the final send, the port overlaps connection teardown with resetting its local counters.

With multiple chunks per block and at least two cached X steps, the row BRISC can start the next block's first
chunk after the last live chunk exchanges H. It stages the first local step of each X family in the last two
streaming slots of `xin`, one slot per family. Keep these slots separate from the H gather and reduce-scatter
buffers until the next block starts. Single-chunk blocks can reuse `xin` for reduction and skip this prefetch.
The barrier drains the reads. The next block copies the staged steps into `xown` before signaling input readiness.

Splits (`MoEBlockConfig.chunk_splits`, MoEBlock's choice when the chunk does not fit in one call): the whole block runs
the chunk as pieces, each piece one head call (`moe_head(..., split=j)`: x the piece's rows; a padded chunk's real rows
offset by the piece).

`MoEBlockConfig.pad_tokens`: a chunk whose rows a mesh row are not a multiple of 32 x TP runs with each SP row padded
up to it (`MoEBlock` pads x and drops those rows of the output); the padding rows are a padded chunk's padding tokens
(the head always takes actual_start / actual_end then: `(0, chunk)` when the caller has none; common arg 6 is the
caller's SP row, `HeadShape.row_tokens`).

For a single chunk with row reduce-scatter, the matrix grid can skip tiles beyond the maximum
number of rows that can hold real tokens. The two gather directions need whole pairs of tile rows.
For example, 320 rows per SP rank occupy ten tiles. TP4 reserves twelve tiles so each rank has
three routing slots. The matrix grid can use ten core rows with one tile each while keeping the
three-tile routing stride. The planner preserves the K segment boundaries and the order of FP32
additions. Latent heads scatter columns and keep the full grid to preserve their reduction order.

## Host plan

The planner returns a `HeadFit`: `ok`, the planned layouts (best first, each with its layout and predicted us),
`reason` (the requirement that failed, with its numbers and the largest rows that fit), `note` (what L1 forced) and
`row_blocks` (a chunk no layout fits runs as row blocks).
`plan_moe_head(resources, dtypes, A, l1_free)` builds the shape from the block's dims / config / topology / compute
grid / fabric payload and caches the answer in the resources, so a program-cache hit never re-plans.

`l1_free` is the free L1 a core the head plans on: by default measured once at the block's first head (the L1 under
the lowest occupied address, less the planner's margin `kL1Margin`); `kL1Free - kL1Margin` only for host-only plans
(no device).

Each router core handles one owned tile of 32 tokens per iteration. The planner first tries
the column shared with the ports and watcher. If those cells are full, it places the router
cores together in the rows below the matrix grid. The TP coordinate sets each rank's
position in the gather schedule. A line ends at the outer ranks. On an even ring with
more than two ranks, the two directions split the opposite rank's shard.

## Kernels

The kernels, all under `device/kernels/` (one program a chip; a builder a core role builds every kernel's compile-time
args (named args, the accessors' positional args), the few defines and the runtime / common args next to the host
model's value behind each: head_engine_program.cpp for the matmul cores, head_gather_program.cpp for the port cores
and the watcher, head_router_program.cpp for the router and planner cores):

| Kernel | Cores | RISC, NoC | Responsibility |
|---|---|---|---|
| `dataflow/shared_expert_row_dataflow.cpp` | matmul cores | RISCV_0 (BRISC), NoC 0 | loads local X steps into L1, multicasts router X, gate/up X and H along the row, and signals the port cores when latent and reduce-scatter outputs are ready |
| `dataflow/shared_expert_column_dataflow.cpp` | matmul cores | RISCV_1 (NCRISC), NoC 1 | reads W_r^T (column lead) and its W blocks from DRAM and multicasts them down the column; sends the partial logits to the router cores / ports; feeds the reduce-scatter arrivals to the compute and writes y; writes the dispatch prep's rows to DRAM |
| `compute/shared_expert_compute.cpp` | matmul cores | compute | gate / up, the GLU, down, the router's partial logits, the dispatch prep's untilize |
| `dataflow/fabric_port_stager.cpp` | port cores (a direction and link each) | RISCV_0 (BRISC), NoC 1 | stages what the port sends into CB 0 from the matmul cores' L1: the chip's own and the relayed x shards, the reduce-scatter sub-blocks (FINB), the latent rows |
| `dataflow/fabric_port_sender.cpp` | port cores | RISCV_1 (NCRISC), NoC 0 | sends CB 0 over the fabric (x into the neighbour's matmul cores, reduce-scatter zones, latent rows), the router's logits partials and the routing exchange's X packets; fabric fences and credits |
| `dataflow/x_gather_watcher.cpp` | the watcher core | RISCV_1 (NCRISC), NoC 1 | counts fabric arrivals and raises XREADY on the first multicast owner of each ready row; with a second Y direction, that direction's routing exchange send |
| `dataflow/routing_exchange_y_sender.cpp` | the watcher core | RISCV_0 (BRISC), NoC 0 | the routing exchange's first Y direction (fabric writes into the destination chips' DRAM slots) and its Y hello |
| `dataflow/router_input_feeder.cpp` | router cores | RISCV_1 (NCRISC), NoC 0 | reads the bias and expert-index tiles from DRAM; hands the compute the HOLD-ready page and the other chips' logits partials in a fixed order; builds tokens 8 .. 15 of the joint routing rows |
| `compute/router_compute.cpp` | router cores | compute | the logits' sum, the scores, top-K, the route words |
| `dataflow/router_output_writer.cpp` | router cores | RISCV_0 (BRISC), NoC 1 | builds tokens 0 .. 7 of the joint routing rows, writes the routing rows and route words to DRAM, the router iterations' go words; runs the core's routing planner instance |
| `dataflow/routing_planner_core.cpp` | planner-only cores (row blocks) | RISCV_0 (BRISC), NoC 1 | waits for all router rows, then runs the routing planner |

In this op the side that reads into a core runs on BRISC (RISCV_0) and the side that sends out of it on NCRISC
(RISCV_1) - the opposite of tt-metal's Reader / Writer config convention - and the NoCs are pinned per kernel: row and
column multicasts go on different NoCs (on one NoC they stall each other), and DRAM that the fabric wrote is read on
NoC 1, the fabric routers' NoC (a read through the other NoC's DRAM endpoint can return stale data). Each
data-movement kernel's header comment states its cores, RISC, NoC and responsibilities.

Each column projects a contiguous range of expert tiles. The host gives every column the same base count
and distributes the remainder one tile per column. When a row block has one chunk and every column has
work, the extra tiles go in the middle. This keeps the first H senders light and reduces the time the
row waits for the last columns to release X. With multiple chunks or idle columns, the extra tiles go at the end.
The weight reader and compute kernel use the same range boundaries.

During router logits, each column lead can prefetch its entire slice of router weights into the unused shared
expert arena starting at `wown` and ending before the earlier of `rx` and `xin`. Each K chunk gets its own NoC
read transaction ID. The first iteration waits for that chunk before multicasting it. Later iterations reuse the
same weights until the row block ends. If the slice or transaction IDs do not fit, the lead reads each chunk
directly into a credited receiver slot. Router and shared-expert weights use the same column transfer.
The sender links each payload to a ready signal and waits for its own copy of the signal before reusing
the source word. The receivers acknowledge slot reuse separately.

For each direction, the host stripes FP32 router partials across links in bank, destination and router core
order. It visits the farthest destination first and continues the stripe across destinations. The stripe
uses at most one link per router core so each destination uses the same links for data and credits. The port
reads the destination and remote core from one word per slot.

A port can send ready logits between activation packet groups. This frees router slots when the
head needs several chunks or router iterations. For a single chunk and iteration, ports on a TP
line prioritize relays. On a TP ring, a port with logits priority can interleave even a segmented
gather when every column has router work and gate/up takes one pass. In that case there is little
shared-expert compute left to hide scoring after the gather.

The host picks the largest prefix up to half a partial that keeps the packet count unchanged.
If no split fits, the port sends the whole partial.

Within a bank, the port sends each part across all slots before moving to the next part. Each part ends with
a fused arrival increment. The feeder releases one ready page per part once every source has delivered it,
and clears the source counters after the last part. Scoring preserves the FP32 order and uses the supplied
expert index tensor for tie breaking. Padded rows consume every ready page even when they skip scoring. Each
iteration keeps its slots until scoring finishes.

For multi-pass gate/up with partial sums in L1, the planner can transfer two K steps together.
It prefers the wider layout when both fit, their predicted costs tie, each original X step fills a
packet, both layouts retain X for every pass, and the gather segments and router chunks cover the
same K tiles. A single chunk on a TP line keeps the smaller step for earlier relays.

A shard contains one or more K segments. The engine finishes all gate/up passes for a segment
before moving to the next. A gather group is the set of K steps released together within a
segment. The engine and data movement kernels derive the total step count from the same
segment count and length.

The gather uses the same row order for every shard. For each group the watcher waits for all incoming
lanes, notifies any relaying ports and releases the first K-step owner on each engine row. Padding advances
the same counters.

The router, gate/up projections and H gather share the row multicast flags. For a reused X slot, each
receiver reserves buffer space and credits the step owner. The owner waits for the whole row and resets
its counter before sending the payload and its linked ready signal. Each receiver clears the signal
before it can credit the next transfer, so credits from successive transfers cannot mix. H reserves
the whole row at once and only its first sender collects credits.

For column reduce-scatter, each producer sends its own contiguous block of down-projection results. A packet
cannot span producers. The planner groups output columns so each block fills whole packets where possible.
It keeps the even split unless the new one saves packets, keeps the same maximum width and pass count, and
does not increase the busiest link's payload per row.

On a four-rank ring, packet alignment can give the same producers the widest blocks on every
destination. When each row stays within one reduction half and the link assignment repeats evenly
across rows, the planner tries rotating the widths by a fixed number of columns per destination.
It keeps the original assignment unless rotation reduces the busiest producer's total width.
Ties between improvements favor the smallest peak link payload within a row.

Down weights, matrix passes, port handoffs and output writes follow the same assignment.
Prepare weights with the target fabric's packet capacity and the consuming head's planner.

### Latent and shared projections

A producer with multiple latent-only passes can run those passes first while other columns
compute gate and up. The packer publishes the contiguous latent group once the last K shard
is complete. The row processor signals the ports while feeding the remaining passes.
Both port kernels visit the early columns first, so an unfinished column cannot hold up that group.

On a four-rank ring with the relay overlapped, the final chunk can send the first destination one pass at a
time. The planner checks the packet count for each producer. It keeps the producer's tiles together whenever
splitting them would require an extra packet. Only the last packet signals arrival. The output writer
converts pass order back to the original tensor order.

Each column packs its activated gate/up pairs in `[K][row]` tile order. The row
multicast concatenates only the live tiles from each sender. The first down pass can consume each complete K
step as soon as it arrives. Later passes reuse the same buffer. Tile `(k, row)` is at `k *
row_tiles_per_core + row`, so the down projection keeps its K order and accumulation boundaries. UNPACK
releases H after reading the last down pass. The next chunk can then reuse the tail of H for X while packing
and reduction finish.

Without a latent projection, columns with fewer pairs go first in the multicast. They can send while
the other columns finish activation. With a latent projection, the scheduler fills spare slots with
latent work and keeps the original pair order. Prepare weights with the same column assignment as
the head that consumes them.

Shared pieces are headers, one a component:
- `x_gather.hpp`: the x all-gather's compile-time args, its walk, the destination tables and the live row chunks;
- `reduce_scatter.hpp` and `latent_all_to_all.hpp`: the port stager's and the port sender's halves of each;
- `router_fabric_sends.hpp`: the router's logits stream and the routing exchange's send;
- `router_common.hpp`: the router's routing rows, route words and common args;
- `routing_accessors.hpp`: the routing kernels' DRAM tensors' accessors (every routing kernel);
- `routing_planner.hpp`: a padded chunk's metadata read and the planner, for the kernels that run an instance
  (`routing_planner::read_planner_args` / `routing_planner::plan(args, region_base)`; nothing under the named arg
  `routing_planner_none`);
- `head_named_args.hpp`: the kernels' named compile-time args - one name for each meaning, shared by the host and the
  kernels;
- `shared_expert.hpp` defines `global_row_tile`. In shared expert compute, router logits use
  `matmul_block_init_at` / `matmul_block_at`. Gate/up and down use `matmul_block_init` / `matmul_block_k`.
- `padded_rows.hpp` (a padded forward's real rows) and `row_block.hpp` (every kernel's `kernel_main` runs
  `row_block::begin` / its work / `row_block::end` in a plain `for` loop).

The host packs per-core arguments into a DRAM table for each chip in `head_args_to_dram`
(`head_workload.cpp`). Each kernel calls `moe_block_args::load()` once and reads its arguments
into a role-specific struct. Variable-length tables stay in place as views through
`moe_block_args::arg_pointer` or `common_pointer`. The shared expert's BRISC uses the same table
for step owners and their NoC coordinates. It supplies the compute kernel's arguments as a page
of CB 31. The table addresses and row-block barrier arguments remain runtime arguments.
`row_block_barrier_arg` identifies the first common argument for the barrier.

The host sets the named compile-time arguments in `kernels/head_named_args.hpp` with
`named_arg(kernel, moe_head_named_args::kName, value)`. The kernel reads them with
`get_named_compile_time_arg_val`. Disabled features retain their names and default values so
both branches of `if constexpr` compile. The `TensorAccessorArgs` chains remain positional,
with named starting offsets. Preprocessor definitions supply the list initializers
(`ROUTE_WORDS_*_INIT`) and select SFPU headers (`ROUTER_SOFTMAX`, `ROUTER_SQRTSOFTPLUS` and the LLK's
`INP_FLOAT32`). The program hash includes structural values. Addresses stay in runtime
arguments so the same program can serve different buffers. A
value that differs by chip (`ROUTING_EXCHANGE_MY_CHIP`, `ROUTING_PLANNER_MY_CHIP`, `ROUTING_PLANNER_PORTS`,
`ROUTING_PLANNER_NUM_PORTS`, `ROUTER_MY_CHIP`, `ROUTER_TP_POSITION`, `WATCHER_ROUTING_ARGS_OFFSET`) becomes a common
arg of the chip's block (`ChipProgram::chip_values`), so one program serves the mesh.

The kernels name the model's and the layout's values as the host does (`row_tiles_per_core`, `k_step_tiles`,
`row_chunks`, `engine_columns` / `engine_rows`, `gate_up_passes`, `down_passes`, `expert_tiles`, `top_k`,
`router_iterations`, ...), each documented where it is declared. The shared expert's activation is
common/kernels/expert_activation.hpp, shared with the routed experts: the compute kernel's named compile-time arg
`expert_activation` (its `expert_activation::Kind`) and its constants as named compile-time args holding fp32 bit
patterns (`expert_activation_*_bits`; common/moe_block_config.hpp `expert_activation_code` /
`expert_activation_constant_args`). Tile sizes come from `common/kernels/tile_bytes.hpp` (`moe_block_tiles`, on the
host and in the kernels) and `tt::constants`. A compute kernel calls `compute_kernel_hw_startup` once in `kernel_main`;
everything after it reconfigures with the specific `*_init` / `reconfig_data_format` calls.

## Tests

- `models/demos/deepseek_v3_d_p/tests/moe_block/test_moe_block_ffn_packing.py` checks packing and cache reuse.
- In the same directory, `test_moe_block_models.py::test_moe_block_chunk_switch` compares a reused
  adapter with a freshly packed one. The `xy4` cases cover Kimi K3.1 and GLM 5.3 on 4×4 Ring × Ring.
  `test_moe_block_perf` times the head inside a traced MoE block.
- `tests/ttnn/unit_tests/operations/experimental/moe_block/test_moe_head_lb.py` (a LoudBox, SP 2 x TP 4; GLM-5.3 and Kimi-K3): accuracy vs torch,
  determinism and traced device time.
