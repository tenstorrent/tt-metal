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
count the receiver and the compute consume, two reads in flight (pieces; per core, `gate_up_read_depth`). There is one weight slot per DRAM bank: slot r lives in
bank r and holds that bank's share of every local expert's gate/up weights, so the gate/up core count is a multiple of
the bank count and every bank serves the same bytes.
The reads are the core's NCRISC's, on NOC0 beside the x forwarder; each slot's cores are the gate/up cores fewest NOC0
hops from the bank's anchor, its optimal worker core (`get_optimal_dram_bank_to_logical_worker_assignment`; hops from
`experimental::Device::get_worker_noc_hop_distance`, the reads' response direction), all (slot, core) pairs taken
nearest first.

M3 (H 6144, I 3072) and MiMo-V2.6-Flash (H 4096, I 2048), the shapes measured so far, balance the slots by NOC0 link
load instead (`balance_gate_up_slots`): a read's response travels east along its bank anchor's row, then south down
the core's column, and on M3 nearest-first put ~18 cores' worth of reads on one row link (a west bank's row also carrying an east bank's reads to
the west) while half the cores of three slots, off their bank's row, read at ~4.3 GB/s against 7-8 on it. The plan
counts the gate/up and down cores' reads on every link and anneals swaps of two cores of different slots (a fixed seed)
for the least loaded busiest link, then the least sum of squares, then the fewest cores off their bank's row; the cores
on their bank's row then read one piece at a time (`gate_up_read_depth`), the others two, so the banks serve the
turning ones more. Flat us at the 2x4 load: M3 c5120 / c2048 1405 / 1289 nearest-first, 1248 / 1127 balanced; MiMo
c5120, the real layer's busiest chip / a random-routing chip, 1322 / 1220 -> 1248 / 1149.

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

| | GLM-5.3 | GLM-5.3-Flash | K2.7 | K3 | DSv4.1-Flash | M3 |
|---|---|---|---|---|---|---|
| gate/up cores x tiles | 64 x 2 | 64 x 2 | 64 x 2 | 64 x 3 (units) | 48 x 3 (units) | 64 x 3 |
| down cores x columns | 32 x 6 | 32 x 4 | 32 x 7 | 28 x 4 | 32 x 5 | 32 x 6 |

## FlatLayoutOptions

| Field | Default | Meaning |
|---|---|---|
| `arena_bytes` | -1 (the L1 bank) | the arena's L1 budget a core (the MoE block: the combine's arena, when the plan does not fit it as it is) |

## Tests

`tests/ttnn/unit_tests/operations/experimental/moe_block/flat_routed_expert/`: `test_flat_routed_expert.py` (device:
PCC vs torch), `test_flat_routed_expert_checks.py` (one chip: accuracy, determinism and device time over models and
routings), `test_flat_routed_expert_host.py` (host only: weight layout).
