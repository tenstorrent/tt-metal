# flat_routed_expert

One Blackhole program runs the GLU FFNs for all local experts on a chip. It streams each active
expert's gate/up weights once. The device reads token counts and region
offsets on every call so the same cached program can serve different routings.

    y_e = act(x_e @ Wg_e, x_e @ Wu_e) @ Wd_e      for every local expert e
    y_e = act(x_e @ Wu_e) @ Wd_e                  with two matrices an expert (Mistral 5 Flash)

## Entry points

| | Use |
|---|---|
| `ttnn.experimental.moe_block.flat_routed_expert` | The plain op: y as bfp8 tiles or row-major bf16 in DRAM. |
| `device/flat_program.hpp` (C++) | The program-building form: `add_flat_routed_expert_program` adds the flat expert's kernels, CBs and semaphores to a caller's per-chip `Program` (routed_experts_combine composes flat + combine in one program); its address args are recorded as (source, offset) and written on every launch (`write_program_addresses`, common/args_table.hpp); `with_combine_overlap` / `set_flat_combine_report` wire the y writers' reports to the combine. The header documents the contract (cores, semaphores, CB ids, arena, hash). |
| `ensure_flat_routed_expert_resources(MoEBlockResources&, config)` (C++) | The plan and persistent done words, owned by the MoE block's resources. |
| `flat_routed_expert_plan`, `create_flat_routed_expert_done_words`, `FlatLayoutOptions` | The plan's layout facts (`as_dict()`), the done words, the layout choices. |

`flat_routed_expert_weights.py` (Python, here until it moves under `ttnn/ttnn/_experimental`): `FlatRoutedExpert`
(plan, weights packed into the plan's bank layout by `flat_weight_regions` + `bank_sharded`, expert id table, done
words), `act_ref`. The packing is host torch work done once per weight set, so it stays in Python.

The program hash is the attributes (`FlatRoutedExpertParams`, including `FlatLayoutOptions`) and the tensors' specs:
no buffer address. Every address (x, y, counts, regions, ids, weights, done words and the per-call arena)
is re-applied on a cache hit by `override_runtime_arguments`. Plans are cached per mesh device and shape.

## Gate/up weight reads

Every gate/up core reads its own weight blocks from its weight slot's bank (`gate_up_weight_read.hpp`): the receiver loop
(`gate_up_core_reader.cpp`) grants free landing slots by count, the reads fill granted slots in order and publish a landed-blocks
count the receiver and compute consume.

The number of workers sharing a DRAM bank determines the number of outstanding gate/up reads per worker.
With seven or more workers, each issues one request at a time to leave bandwidth for down. With fewer workers,
two requests help hide latency.

The planner tries four equal, tile-aligned pieces per block, then two. Each piece must be at least 6 KiB.
If neither split fits, the worker reads the whole block. For example, with eight workers per bank, a 9 KiB block
takes one request and a 13.5 KiB block takes two successive 6.75 KiB requests. The receiver publishes a block
only when every piece has landed.

There is one weight slot per DRAM bank. Slot r lives in
bank r and holds that bank's share of every local expert's gate/up weights, so the gate/up core count is a multiple of
the bank count and every bank serves the same bytes.
The reads are the core's NCRISC's, on NOC0 beside the x forwarder; each slot's cores are the gate/up cores fewest NOC0
hops from the bank's anchor, its optimal worker core (`get_optimal_dram_bank_to_logical_worker_assignment`; hops from
`experimental::Device::get_worker_noc_hop_distance`, the reads' response direction), all (slot, core) pairs taken
nearest first, then swapped between slots while that lowers the worst slot's mean hops (min-max). Every core waits for
the whole expert, so the slot whose readers are farthest on average is the one to improve - and nearest-first leaves the
last bank the cores no other bank took. The swaps only change which core reads which slot, not the weights' layout.

## Routing skew

The schedule compares the largest expert with the mean of the others in units of row sub-blocks.
When both projections can reuse weights, it can split a long run at lower skew and interleave short
loads with two successive long runs. The second long run can prefetch into the region freed by the
last short load of the first run. Once the first long run retires, its region serves the remaining short loads.
If the weight ring cannot sustain the proposed load order, the schedule falls back to the ordinary order.

When no run is split, a busy chip can alternate long and short expert loads while keeping the shortest
load last. The streaming BFP4 path considers this on 16 chips with at least 16 local experts and 64-row
sub-blocks. Each chip checks its routed counts on every call. It needs at least 64 sub-blocks in total
and an average of at least three per load. Short replays can keep the ordinary order in the same program.

## Gate/up weight ring and column passes

* The gate/up weight ring holds two experts' slices where they fit (with `pin`: the pinned expert's and a cycling one), else
  the largest of 1.75 / 1.5 / 1.25 / 1 (`kGateUpRingExperts`). A ring that is not whole experts is a stream ring: block b
  of the call's stream sits in slot b % ring (a load can wrap around the ring's end; `gate_up_weight_read.hpp` lands it
  there, `gate_up_compute.cpp` reads it there). A ring smaller than two experts disables pinning.
  With space for just one expert, the next expert's weights wait for the current expert's last row
  tile. A 1.75-expert ring hides most of that wait (Mistral Large 4 -19% at 8K tokens, M4 -18% at 16K).
* 16-column units wider than 4 tiles (Mistral Large 4's 6, MiniMax-M4's 5) would run a full-sync DST, whose matmul costs ~30%
  more per tile. With one row tile a sub-block and an x ring of the whole K row they run in half-sync column passes (up to 4
  units: 4+2 for 6, 2+3/3+2 for 5) (`plan.gate_up_col_pass_units`): each pass runs every K block over its columns, and the x blocks
  stay in the ring until the last pass.

## Down weight reads

For tiled output with full-width gate/up pairs, down uses one read per barrier when gate/up keeps one request
in flight. Half-width layouts keep two down reads per barrier. Row-major output also keeps two because the same
RISC sends Y between batches.

The down cores are the free cores in row-major order (row by row, left to right), with the DRAM banks' anchor cores and
their east neighbours last. They are not picked by distance to DRAM: that would take exactly the anchor-side cores, and
the combine places its ports on the cores the flat expert leaves free.

Distance to DRAM is handled by where each down core's weights live: each core reads from the bank(s) nearest it on NoC 1,
aiming at an even column load across the banks (a target a bank; leftover entries may push a bank past it). Its bank pattern (`down_bank_pattern`) has one entry per
bank, entry j naming the bank of its blocks k with k % banks == j - most cores name one bank in every entry, the rest a
few nearby banks. In each bank the core's blocks sit in order from its region base (`down_weight_region_base`); the
exact layout is defined next to these fields in `flat_routed_expert_plan.hpp`.
`down_weight_blocks.hpp` reads by this layout and `flat_weight_regions` packs by it. The layout follows the plan - the
chip's DRAM endpoints (firmware) and harvesting place the banks' anchors - so a cache of packed weights is keyed on the
plan's packing fields (`down_bank_patterns`, `down_weight_region_bases`, `down_weight_regions_per_bank`), not on the
layout options.

## The down projection K split

A down core multiplies `intermediate` K tiles by its output columns, and the output columns do not always divide evenly
over the down cores: K3's 112 over 32 cores leave the busiest with four, and more work than a gate/up core. With
`down_projection_k_split` k, teams of k down cores share their output columns: each member multiplies one k-th of the K
tiles by all of the team's columns, then the members exchange BF16 partials over NoC 0
(`down_projection_k_split_reduce.hpp`) and each reduces its share of the columns. The partials wait in CB 17 and land in
CB 18, both in the down cores' arena.

`choose_down_projection_k_split` (`flat_routed_expert_plan.cpp`) picks k from the shape. A core's load is its tile
products a row tile. The even split over columns stays while its busiest down core has no more load than a gate/up core.
Otherwise the plan takes the teams that lower the busiest core's load the most, then the fewest cores, then the smallest
team. A team has at least four output columns (five when it relays), and an even split with fewer is replaced by a K split
that is no busier: a core receives its K slice's h once for all of them, and with fewer it
waits for h.

| | gate/up load | down load, even split | choice | down load |
|---|---|---|---|---|
| K3 | 336 | 384 | 16 teams of 2, 7 columns | 336 |
| GLM-5.3 | 384 | 384 | none | 384 |
| K2.7 | 448 | 448 | none | 448 |
| Mistral 5 Flash | 192 | 448 | 6 teams of 8, 8 columns | 224 |

The MoE block logs the choice when it is built, next to the block's own (unrelated) chunk splits:

```
MOE_BLOCK_CHUNK_SPLITS: none - 2560 tokens in one call
DOWN_PROJECTION_K_SPLIT: 2 (auto) - 16 teams x 2 cores, 7 output columns a team; down load 384 -> 336, gate/up 336
```

The combine takes at most 32 y writers. With more down cores each member reduces one column, and half of
them relay it to a partner that writes both. A split changes the packed down weights, so the packing keys include every
core's first K tile and K length. It needs row-major y, the op's default; a call with tile y takes a layout with
`down_projection_k_split` 1.

## Two matrices an expert

With the softcapped ReLU squared activation (`ExpertActivationKind::Relu2Softcap`, code 4) an expert has no gate matrix.
Its intermediate is `relu(c * tanh((x @ Wu) / c)) ** 2` with the configured softcap `c` (16 for Mistral 5 Flash). The plan
follows from the activation (`plan.nongated`): the gate/up cores hold whole up tiles only, so gate/up has half the work of
a gated expert with the same shape, and the down projection usually needs its K split. The packed weights differ too, so
`nongated` is one of the packing fields. The schedule, the weight rings and the combine's row format are the same as for
gated experts.

## The down weights' NoC

The down cores read their weights on NoC 1, one read at a time, so the gate/up weights have NoC 0's bank ports to
themselves. The BRISC reads them (`down_core_writer.cpp`), because it owns NoC 1. In a call whose loads average ten or
more row tiles the NCRISC reads them on NoC 0 instead (`down_weight_reader.cpp`): past about that the chip waits on its
math, not on DRAM, and the reads only slow the h chains on NoC 1. The choice is per call (`down_weight_blocks.hpp`); the
packed weights are the same either way.

## Roles and kernels (`device/kernels`)

| Role | Cores | Kernels |
|---|---|---|
| x feeders: 4 symmetric direct feeders | the columns east of the bank anchors (1, E + 1), row offsets 6 and 5 preferred | `x_injector_reader.cpp`, `x_injector_tilize_compute.cpp`, `x_injector_writer.cpp` |
| gate/up | two full rectangles (64 cores, 48 on DSv4.1-Flash) | `gate_up_core_reader.cpp`, `gate_up_x_forwarder.cpp` (+ `gate_up_weight_read.hpp`), `gate_up_compute.cpp` (+ `glu_faces.hpp`) |
| down | <= 32 cores, 4 H chains by default, 8 for dense row passes | `down_core_writer.cpp`, `down_weight_reader.cpp`, `down_compute.cpp` (+ `down_weight_blocks.hpp`, `down_projection_k_split_reduce.hpp`, `y_row_major.hpp`, `combine_done.hpp`) |

Feeder 0 reads counts, regions and expert IDs once from DRAM on NoC 0. It sets `SCHED_READY` locally
and sends one unicast increment to each other worker. Workers pull the inputs from its L1. Each kernel
builds the same schedule in `expert_schedule.hpp`, including any splits of the two longest runs.

Compile-time configuration is all named: every kernel gets the program's options (`kernels/flat_options.hpp`, one name a
meaning, shared by every kernel) plus its own named values (CBs, semaphores; each kernel's header lists them); no
preprocessor defines. The only positional compile-time args are the DRAM tensors' accessor args (`flat_accessors.hpp`:
a `TensorAccessorArgs` chain is offset-based), from index 0 of every data-movement kernel.

## The plan (fixed)

* The gate/up cores read their own weights; even splits (gate/up: the 2 It weight tiles of a K row over <= 64 cores, pairs where possible, else
  16-column units; down: the H tile columns over <= 32 cores). An intermediate size without an even split fails.
* Four feeders split X super-blocks round-robin. Feeder `i % 4` sends super-block `i` directly to both
  snake heads. Each head publishes consecutive super-blocks in order. Along the snake, each core forwards
  pieces of a K block to its successor by unicast. It returns credit for a whole block once both local
  consumption and forwarding have finished.
* With streaming combine, Y writers take turns preparing row trailers. For each granted range a writer
  jumps to its first owned row and advances by the writer count. Every writer still sends its data
  slice for every row in the range.
* The planner starts with up to 128 rows per sub-block. Within the L1 budget (`arena_bytes`), it tries
  three H buffers per down core, then two, before reducing the row count.
  A K split that relays takes 128 rows and up to four h buffers. Otherwise half-sync row passes use at most 64 rows when streaming Y to combine or running 16 or more experts per
  chip. Standalone calls with fewer experts can use 128 rows to amortize the H handoff on long runs.
  With 16 or more experts, one gate/up pair per core and 32 down cores, the 64-row path uses eight shorter
  H chains. Down can start on the first half of H when the K blocks divide evenly.

| | GLM-5.3 | GLM-5.3-Flash | K2.7 | K3 | DSv4.1-Flash | M3 | Mistral-Large-4 | MiniMax-M4 | Mistral 5 Flash |
|---|---|---|---|---|---|---|---|---|---|
| gate/up cores x tiles | 64 x 2 | 64 x 2 | 64 x 2 | 64 x 3 (units) | 48 x 3 (units) | 64 x 3 | 64 x 6 (units) | 64 x 5 (units) | 56 x 4 (up only) |
| down cores x columns | 32 x 6 | 32 x 4 | 32 x 7 | 16 teams of 2 x 7 | 32 x 5 | 32 x 6 | 32 x 6 | 32 x 7 | 6 teams of 8 x 8 |

## FlatLayoutOptions

| Field | Default | Meaning |
|---|---|---|
| `arena_bytes` | -1 (the L1 bank) | the arena's L1 budget a core (the MoE block: the combine's arena, when the plan does not fit it as it is) |
| `x_bf16`, `h_bf16` | false | Use BF16 for the tilized input or intermediate. |
| `down_projection_k_split` | 0 (from the shape) | Down cores in teams of this many that split the intermediate axis; 1: no split. |

## Tests

`tests/ttnn/unit_tests/operations/experimental/moe_block/flat_routed_expert/`: `test_flat_routed_expert.py` (device:
PCC vs torch), `test_flat_routed_expert_checks.py` (one chip: accuracy, determinism and device time over models and
routings), `test_flat_routed_expert_host.py` (host only: weight layout).
