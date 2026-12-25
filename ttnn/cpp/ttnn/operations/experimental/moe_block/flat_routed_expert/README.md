# flat_routed_expert

Flat spatially pipelined routed experts on Blackhole: every local expert's GLU FFN of one chip in **one program**,
each expert's weights streamed once through a spatial pipeline. Per-expert token counts and region rows are read on
device, so one cached program serves every routing.

    y_e = act(x_e @ Wg_e, x_e @ Wu_e) @ Wd_e      for every local expert e

## Entry points

| | Use |
|---|---|
| `ttnn.experimental.moe_block.flat_routed_expert` | The plain op: y as bfp8 tiles or row-major bf16 in DRAM. |
| `device/flat_program.hpp` (C++) | The program-building form: `add_flat_routed_expert_program` adds the flat expert's kernels, CBs and semaphores to a caller's per-chip `Program` (routed_experts_combine composes flat + combine in one program); its address args are recorded as (source, offset) and written on every launch (`write_program_addresses`, common/args_table.hpp); `with_combine_overlap` / `set_flat_combine_report` wire the y writers' reports to the combine. The header documents the contract (cores, semaphores, CB ids, arena, hash). |
| `ensure_flat_routed_expert_resources(MoEBlockResources&, config)` (C++) | The plan and persistent done / relay words, owned by the MoE block's resources. |
| `flat_routed_expert_plan`, `create_flat_routed_expert_done_words`, `FlatLayoutOptions` | The plan's layout facts (`as_dict()`), the done words, the layout choices. |

`flat_routed_expert_weights.py` (Python, here until it moves under `ttnn/ttnn/_experimental`): `FlatRoutedExpert`
(plan, weights packed into the plan's bank layout by `flat_weight_regions` + `bank_sharded`, expert id table, done
words), `act_ref`. The packing is host torch work done once per weight set, so it stays in Python.

The program hash is the attributes (`FlatRoutedExpertParams`, including `FlatLayoutOptions`) and the tensors' specs:
no buffer address. Every address (x, y, counts, regions, ids, weights, done words, the per-call arena and relay
words) is re-applied on a cache hit by `override_runtime_arguments`; plans are cached per mesh device and shape.

## Gate/up weight reads

Every gate/up core reads its own weight blocks from its weight slot's bank (`gate_up_weight_read.hpp`): the receiver loop
(`gate_up_core_reader.cpp`) grants free landing slots by count, the reads fill granted slots in order and publish a landed-blocks
count the receiver and the compute consume, two reads in flight. There is one weight slot per DRAM bank: slot r lives in
bank r and holds that bank's share of every local expert's gate/up weights, so the gate/up core count is a multiple of
the bank count and every bank serves the same bytes.
The reads are the core's NCRISC's, on NOC0 beside the x forwarder; each slot's cores are the gate/up cores fewest NOC0
hops from the bank's anchor, its optimal worker core (`get_optimal_dram_bank_to_logical_worker_assignment`; hops from
`experimental::Device::get_worker_noc_hop_distance`, the reads' response direction), all (slot, core) pairs taken
nearest first, then swapped between slots while that lowers the worst slot's mean hops (min-max). Every core waits for
the whole expert, so the slot whose readers are farthest on average is the one to improve - and nearest-first leaves the
last bank the cores no other bank took. The swaps only change which core reads which slot, not the weights' layout.

## Gate/up weight ring and column passes

* The gate/up weight ring holds two experts' slices where they fit (with `pin`: the pinned expert's and a cycling one), else
  the largest of 1.75 / 1.5 / 1.25 / 1 (`kGateUpRingExperts`). A ring that is not whole experts is a stream ring: block b
  of the call's stream sits in slot b % ring (a load can wrap around the ring's end; `gate_up_weight_read.hpp` lands it
  there, `gate_up_compute.cpp` reads it there), and the schedule stays in plain order - `plan.pin` is 0 below two whole
  experts. One expert alone serialises the weight read and the compute (the next expert's blocks wait for the last row
  tile); 1.75 hides most of it (Mistral Large 4 -19% at 8K tokens, M4 -18% at 16K).
* 16-column units wider than 4 tiles (Mistral Large 4's 6, MiniMax-M4's 5) would run a full-sync DST, whose matmul costs ~30%
  more per tile. With one row tile a sub-block and an x ring of the whole K row they run in half-sync column passes (up to 4
  units: 4+2 for 6, 2+3/3+2 for 5) (`plan.gate_up_col_pass_units`): each pass runs every K block over its columns, and the x blocks
  stay in the ring until the last pass.

## Down weight reads

The down cores are the free cores in row-major order (row by row, left to right), with the DRAM banks' anchor cores and
their east neighbours last. They are not picked by distance to DRAM: that would take exactly the anchor-side cores, and
the combine places its ports on the cores the flat expert leaves free.

Distance to DRAM is handled by where each down core's weights live: each core reads from the bank(s) nearest it,
aiming at an even column load across the banks (a target a bank; leftover entries may push a bank past it). Its bank pattern (`down_bank_pattern`) has one entry per
bank, entry j naming the bank of its blocks k with k % banks == j - most cores name one bank in every entry, the rest a
few nearby banks. In each bank the core's blocks sit in order from its region base (`down_weight_region_base`); the
exact layout is defined next to these fields in `flat_routed_expert_plan.hpp`.
`down_weight_reader.cpp` reads by this layout and `flat_weight_regions` packs by it. The layout follows the plan - the
chip's DRAM endpoints (firmware) and harvesting place the banks' anchors - so a cache of packed weights is keyed on the
plan's packing fields (`down_bank_patterns`, `down_weight_region_bases`, `down_weight_regions_per_bank`), not on the
layout options.

## Flash two-matrix projection

With `relu2_softcap`, each expert uses two matrices. Its intermediate is
`relu(16 * tanh((x @ Wu) / 16)) ** 2`. The optional `split_down_k` layout adapts the
[Flash experiment](https://github.com/tenstorrent/tt-metal/commit/25184ecc2111010f3c737cdbe31ffaf7c7d52d56)
for the 1,536 × 7,168 BFP4_B weights, BFP8_B x and h, four row tiles, and row-major BF16 output.

The 56 up cores feed six teams of eight down cores. Within a team, each core multiplies 28 of the
224 K tiles by the team's eight output columns. The NCRISC in `ksplit_rs.hpp` exchanges BF16
partials over NoC 0, with credits for two buffers. Each worker reduces one column. Four partners
relay their reduced column to the four writers, which each emit two adjacent columns.
This keeps the combine's row and trailer format. A different K slice changes the packed weights,
so the packing keys include the starting tile and length for every worker.

The split schedule orders experts by token count and pins the busiest one when its sub-block count
reaches four times the other active experts' mean. The ordinary schedule orders by sub-block count
with an eight-times threshold. Both schedules preserve each expert's dispatch rows and placement.

The optional Flash `pin_two_experts` schedule uses the same trigger. When a second run has at
least four 128-row sub-blocks and two other loads each have at most two sub-blocks, share the
short loads between the long runs. The first run retires before the second takes over. This
requires two resident regions in each projection and `pin=1`. The program key includes the
option. The weight packing key is unchanged.

## Roles and kernels (`device/kernels`)

| Role | Cores | Kernels |
|---|---|---|
| x relays: 2 primaries + 2 helpers | the columns east of the bank anchors (1, E + 1) | `x_injector_reader.cpp`, `x_injector_tilize_compute.cpp`, `x_injector_helper_writer.cpp`, `x_injector_writer.cpp` |
| gate/up | two full rectangles (64 cores, 48 on DSv4.1-Flash) | `gate_up_core_reader.cpp`, `gate_up_x_forwarder.cpp` (+ `gate_up_weight_read.hpp`), `gate_up_compute.cpp` (+ `glu_faces.hpp`) |
| down | <= 32 cores, chains of 7 (4 with units) | `down_core_writer.cpp`, `down_weight_reader.cpp`, `down_compute.cpp` (+ `y_row_major.hpp`, `combine_done.hpp`) |

`expert_schedule.hpp` builds the per-call schedule (active experts, sub-blocks, pinning of a dominant expert) identically on
every core; its kernels are built with the same schedule options (`flat_schedule_options`).

Compile-time configuration is all named: every kernel gets the program's options (`kernels/flat_options.hpp`, one name a
meaning, shared by every kernel) plus its own named values (CBs, semaphores; each kernel's header lists them); no
preprocessor defines. The only positional compile-time args are the DRAM tensors' accessor args (`flat_accessors.hpp`:
a `TensorAccessorArgs` chain is offset-based), from index 0 of every data-movement kernel.

## The plan (fixed)

* The gate/up cores read their own weights; even splits (gate/up: the 2 It weight tiles of a K row over <= 64 cores, pairs where possible, else
  16-column units; down: the H tile columns over <= 32 cores). An intermediate size without an even split fails.
* x read once by the helper relays, fed along one unicast snake per gate/up rectangle (both rectangles full).
* Sub-blocks up to 128 rows, the arena under its L1 budget (`arena_bytes`, default the L1 bank): 3 down-core h buffers,
  then 2, then fewer sub-block rows.

| | GLM-5.3 | GLM-5.3-Flash | K2.7 | K3 | DSv4.1-Flash | M3 | Mistral-Large-4 | MiniMax-M4 |
|---|---|---|---|---|---|---|---|---|
| gate/up cores x tiles | 64 x 2 | 64 x 2 | 64 x 2 | 64 x 3 (units) | 48 x 3 (units) | 64 x 3 | 64 x 6 (units) | 64 x 5 (units) |
| down cores x columns | 32 x 6 | 32 x 4 | 32 x 7 | 28 x 4 | 32 x 5 | 32 x 6 | 32 x 6 | 32 x 7 |

## FlatLayoutOptions

| Field | Default | Meaning |
|---|---|---|
| `arena_bytes` | -1 (the L1 bank) | the arena's L1 budget a core (the MoE block: the combine's arena, when the plan does not fit it as it is) |
| `x_bf16`, `h_bf16` | false | Use BF16 for the tilized input or intermediate. |
| `relu2_softcap` | false | Use the two-matrix clamped activation. |
| `split_down_k` | false | Use the Flash eight-way down projection. |
| `pin_two_experts` | false | Split two long expert runs on the Flash eight-way path. |

## Tests

`tests/ttnn/unit_tests/operations/experimental/moe_block/flat_routed_expert/`: `test_flat_routed_expert.py` (device:
PCC vs torch), `test_flat_routed_expert_checks.py` (one chip: accuracy, determinism and device time over models and
routings), `test_flat_routed_expert_host.py` (host only: weight layout).
