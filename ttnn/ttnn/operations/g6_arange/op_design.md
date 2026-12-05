# Operation Design: g6_arange

## Overview

| Field | Value |
|-------|-------|
| Classification | data_movement (creation: writes only; no tensor is read, no engine arithmetic) |
| Goal | Allocate a new rank-1 DRAM-interleaved tensor of `N = ceil((end - start) / step)` elements on every device of `device`, and have ONE device program make every value `start + i*step` in core L1 and write it to its place in the output, in `dtype` and `layout`. |
| Math | `out[i] = round_dtype(start + i*step)`, `0 <= i < N`; float32: one round-to-nearest-even of the exact integer (+0.0 for zero); uint32: the integer itself, in `[0, 2**32)` |
| References | `eval/golden_tests/g6_arange/feature_spec.py`, `eval/golden_tests/g6_arange/helpers.py`, `docs/explorations/g6_arange/{DOSSIER,math,tensix,risks,lessons}.md`, `.claude/references/{blocking-model,l1-footprint-discipline,op-design-template}.md`, `ttnn/cpp/ttnn/operations/generic/` (generic_op cache + SPMD mesh dispatch) |

## Parameters

| Name | Type | Required | Valid Range | Default | CT/RT |
|------|------|----------|-------------|---------|-------|
| `start` | Python `int` (not `bool`) | yes, positional | any int; see value caps below | — | common RT (int64 as lo/hi words) |
| `end` | Python `int` (not `bool`) | yes, positional | `end != start`; `end - start` has the sign of `step` | — | host only (derives `N`) |
| `step` | Python `int` (not `bool`) | no, positional | `!= 0` | `1` | common RT (int64 as lo/hi words) |
| `dtype` | `ttnn.DataType`, keyword-only | yes | `ttnn.float32`, `ttnn.uint32` | — | CT (`value_encoding` flag) |
| `layout` | `ttnn.Layout`, keyword-only | no | `ttnn.TILE_LAYOUT`, `ttnn.ROW_MAJOR_LAYOUT` | `ttnn.ROW_MAJOR_LAYOUT` | CT (`store_mapping` flag) |
| `device` | `ttnn.MeshDevice` (or single device), keyword-only | yes | an open device / mesh device | — | host (allocation + dispatch target) |

Derived on the host (not parameters): `N = -((start - end) // step)` (exact integer ceiling), `tensor_units = ceil_div(N, UNIT_ELEMS)`.

Value caps (mechanism caps of the int64 value generator — see Mechanism caps): let `last_padded = start + (tensor_units*UNIT_ELEMS - 1)*step`; the host raises `ValueError` if `start` or `last_padded` lies outside `[-2**63, 2**63)`, or if `N >= 2**32`. For uint32 the Validation-section range check (`start` and `start + (N-1)*step` in `[0, 2**32)`) is stricter and applies first.

### Entry point and validate()

| Item | Decision |
|------|----------|
| Signature | `g6_arange(start, end, step=1, *, dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device) -> ttnn.Tensor` |
| First line | `validate(start, end, step, dtype=dtype, layout=layout, device=device)` |
| `validate()` order | (1) argument checks of the Validation section → `ValueError` (non-int / bool / float scalars; `step == 0`; sign mismatch; `start == end`; dtype not in {float32, uint32}; layout not in {TILE, RM}; uint32 value outside `[0, 2**32)`; value caps above; `device` not an open `ttnn.MeshDevice`/device); (2) build `inputs = ({"start","end","step","dtype","layout"},)`, run INPUT_TAGGERS, then `SUPPORTED` per axis → `UnsupportedAxisValue`, then `EXCLUSIONS` → `ExcludedCell`. Nothing is allocated or launched before `validate()` returns. |
| INPUT_TAGGERS | exactly `{"dtype": tag_dtype, "layout": tag_layout}`; `tag_dtype` returns `inputs[0]["dtype"]`, `tag_layout` returns `inputs[0]["layout"]`. No other tagger (no size/length/value/rank axis). |
| SUPPORTED (Phase 0) | `{"dtype": [ttnn.float32], "layout": [ttnn.TILE_LAYOUT]}` |
| EXCLUSIONS (Phase 0) | `[]` |
| INVALID | not declared, not checked (lives in feature_spec.py; it is `[]`). |
| Output | `ttnn.allocate_tensor_on_device(ttnn.Shape([N]), dtype, layout, device, ttnn.DRAM_MEMORY_CONFIG)` — new storage every call, on every device of the mesh. |
| Dispatch | `ttnn.generic_op([output], program_descriptor)` — one program; generic_op wraps it SPMD over the whole mesh (`ttnn/cpp/ttnn/operations/generic/generic_op.cpp:13-22`). No other ttnn op is called (no to_layout / tilize / pad / slice / fill / typecast / from_torch). |

## Tensors

### Input

| Property | Requirement |
|----------|-------------|
| Shape | none — the op takes no input tensor and reads no tensor data |
| Dtype | — |
| Layout | — |
| Memory | — |

### Output

| Property | Value |
|----------|-------|
| Shape | `(N,)`, `N = ceil((end - start) / step)` |
| Dtype | `dtype` (float32 Phase 0; uint32 refinement) |
| Layout | `layout`. TILE: one row of `tensor_units = ceil(N/32)` tiles (4096 B per float32/uint32 tile, four 16×16 faces); element `i` at row 0 of tile `i // 32`, word offset `((i % 32) // 16) * 256 + (i % 16)`; rows 1..31 and columns ≥ N of the last tile are padding (content free). ROW_MAJOR: ONE page holding the whole row, `N*4` B (page 0, one DRAM bank). |
| Memory | DRAM interleaved, on every device of `device` |

## Blocking Model

The op's index space is one axis, `elem` (the element index `i`). No element depends on another, on
any input, or on any other core: every value is a closed form of `(start, step, i)`. The blocking
question is therefore only *how elements are grouped into transfer units, how units are dealt to
cores, and how many units one core stages in L1 at once.*

**Unit.** The atom of work is the **column unit** = `UNIT_ELEMS = 32` consecutive elements = one
tile column (TILE) = one 128-B contiguous run of the row (ROW_MAJOR). Its L1 image is the same in
both layouts: a 128-B **staged unit**, words 0..15 = elements `32u+0..15`, words 16..31 = elements
`32u+16..31`. In TILE those two 64-B halves are exactly row 0 of face 0 and row 0 of face 1 of tile
`u`; in ROW_MAJOR they are bytes `[128u, 128u+128)` of page 0. Only the *store mapping* differs
between layouts (a CT flag), so the RM refinement is a knob-turn on the same scheme.

### Axes

| Axis | Character (+ one-clause reason) | Extent knob | Phase 0 value | Knob source | Core-assignment | Later unlock |
|------|--------------------------------|-------------|---------------|-------------|-----------------|--------------|
| `elem` (element index `i`, grouped into column units) | **independent** — `out[i]` depends only on `i` and the scalars; no result spans the axis | `block_units` (= `block_extent[elem]` in column units; elements per block = `block_units * UNIT_ELEMS`) | `min(max_units_per_core, MAX_BLOCK_UNITS)` = the **whole per-core assignment** for every INPUTS case (c1: 1 unit per core; c2–c4: 1 unit) | host constant `MAX_BLOCK_UNITS = 256` + derived `block_units`, passed as ONE CT arg; staging CB size and per-core block counts derive from it | contiguous unit ranges dealt over the grid by `ttnn.split_work_to_cores(grid, tensor_units, row_wise=True)`; `cores_used = min(grid_cores, ceil_div(tensor_units, MIN_UNITS_PER_CORE))`, `MIN_UNITS_PER_CORE = 1` → c1 runs on 2 cores, 1 tile each | knob-turn (`MIN_UNITS_PER_CORE`, `MAX_BLOCK_UNITS`, grid) |
| scalars `start`, `step` (not a data axis; recorded for the operand-reuse check) | **reuse-shared by construction** — identical on every core of the split | none (4 words) | — | host, as **common** runtime args (written once per kernel, not per core) | every used core reads the same common RT args | none needed — common RT args already are the broadcast |

`UNIT_ELEMS = 32` is not a tuning knob: it is the tile width (TILE) and the alignment unit of the RM
run (see Mechanism caps). It is one host constant passed as a CT arg; every offset derives from it.

Work-assignment check on derived data: the staged values are the op's only intermediate; they have
the same single `elem` axis, already dealt with above. There is no coordinating core and no stage
computed on one core while others wait — every used core makes and stores its own units.

### Buffer-depth knobs

| CB | Depth knob | Phase 0 value | What the depth buys |
|----|------------|---------------|---------------------|
| `cb_value_staging` | `STAGING_DEPTH` (host constant); effective depth `staging_depth_eff = min(STAGING_DEPTH, max_blocks_per_core)` | `STAGING_DEPTH = 2` → effective 1 for every INPUTS case (one block per core) | with ≥2 blocks per core: making block `k+1` in the second slot overlaps the in-flight NoC writes of block `k`. Effective depth collapses to 1 when a core has a single block, so no L1 is spent on a slot that can never be used. |

### Mechanism caps

| Mechanism | Cap on which extent | Clamp | What happens unclamped |
|-----------|--------------------|-------|------------------------|
| int64 value generator (`v = start + i*step` computed in int64 on the RISC-V) | the value range of `start` and of the padded last value `start + (tensor_units*32 - 1)*step` | host refuses (`ValueError`) outside `[-2**63, 2**63)` | silent int64 wrap → wrong float/uint pattern |
| uint32 element index / unit index in RT args | `N` | host refuses `N >= 2**32` | index wrap → elements written to wrong places |
| L1 staging budget (BB-05: 1347776 B per core) | `block_units` | `block_units = min(max_units_per_core, MAX_BLOCK_UNITS)`, `MAX_BLOCK_UNITS = 256` → staging ≤ `2 * 256 * 128 B = 64 KiB` (4.9 % of the budget) | staging CB grows with `N` → L1 overflow for very long ranges |
| NoC write alignment (DRAM alignment 64 B on Blackhole, L1 alignment 16 B — `tt_metal/hw/inc/internal/tt-1xx/blackhole/core_config.h:42-43`) | write offsets / sizes | every write starts at a 64-B-aligned offset inside its DRAM page (TILE: 0 and `FACE_BYTES = 256*4 = 1024`; RM: `128u`) and at the matching 64-B-aligned offset inside the staged unit; staging CB base is ≥16-B aligned so `src ≡ dst (mod 16)`; sizes are multiples of 4 B (RM tail: `(N - 32u)*4` B exactly) | misaligned DRAM writes corrupt neighbouring bytes or hang |
| TILE face geometry (32×32 tile = four 16×16 faces) | position of element `i` in its tile | element `i` → word `((i%32)//16)*256 + i%16` of tile `i//32`; staged unit halves are written to face 0 row 0 and face 1 row 0 | writing a tile's 32 values as one contiguous run puts elements 16..31 into face-0 row 1 (padding) → c1 elements 16..31, 48..63 wrong |
| float32 exactness | value magnitude | none needed: the conversion is a correct RNE of the int64 for any magnitude < 2**63; exact up to 2**24 | — |

### Regimes

| Regime | Status | Predicate | Block | Data movement vs. minimum | What a bigger block buys |
|--------|--------|-----------|-------|---------------------------|--------------------------|
| **R-TILE: make-in-L1, face-row store** — each core makes its units' 32 values in its own L1 (int64 ramp → dtype bit pattern), writes each tile's row 0 as two 64-B NoC writes (face 0 row 0, face 1 row 0) | **built** (Phase 0) | `layout == TILE_LAYOUT` | `block_units` column units = `block_units` tiles | Named boundary: DRAM. Minimum = every logical element crosses DRAM once, nothing read. Actual: 128 B per tile written = logical bytes + ≤ 124 B of row-0 tail padding in the last tile; 0 B read; no cross-core traffic. Page-granular writes would be 4096 B/tile (32× more); padding rows 1..31 are never written (their content is free). | per block: one staging-slot reuse wait (`noc_async_writes_flushed`) and one RT-arg-derived base computation (`v_block = start + first_elem*step`, one 64×64 multiply); per kernel: one final `noc_async_write_barrier`. With one block per core (all INPUTS), these occur once per core. |
| **R-RM: make-in-L1, contiguous-run store** — same kernel, same staged unit image; a block of `block_units` units is contiguous in DRAM page 0, so it is stored as ONE write of `min(block_units*128, (N - 32*first_unit_of_block)*4)` B at offset `128*first_unit_of_block` of page 0 | **deferred** — positive reason: SUPPORTED (Phase 0) is `{float32, TILE}`; this row serves exactly the uint32 ROW_MAJOR production cells (c2–c4), which the refinement adds together with `ttnn.uint32`. Reachable: the kernel already takes the `store_mapping` CT flag and the staged unit image is shared; the refinement adds the RM branch of `store_block` and the uint32 branch of `make_values_block`, nothing else. | `layout == ROW_MAJOR_LAYOUT` | `block_units` units = `block_units*128` B of the row | Minimum reached: exactly `N*4` B written (tail trimmed), 0 read. All writes target page 0 = one DRAM bank (structural for a one-page RM tensor). | per block one write instead of one per unit; same fixed costs as R-TILE |
| R-PAGE: whole-tile page store (4096 B per tile incl. padding) | **rejected** — superseded by R-TILE (same structure, 32× fewer bytes; padding content is free). Kept only as a perf lamp's alternative (1 write/tile vs 2). | — | — | 32× the minimum per tile | — |
| R-ENGINE: values through the compute engine (fill a DEST tile, pack) | **rejected** — dead end: no per-element index (iota) primitive exists in the compute API (`docs/explorations/g6_arange/tensix.md` §Gaps: only `fill_tile*` constants, `tt_metal/hw/inc/api/compute/eltwise_unary/fill.h:29,51,81`); it would add a compute kernel, a CB handshake and three more binaries to make ≤ 32 scalars per tile that the data-movement core stores directly | — | — | same DRAM bytes, more kernels | — |
| R-HOST: values made on the host and written | **rejected** — forbidden by contract (values must be made on device; host writes are refused under trace capture, `tt_metal/distributed/fd_mesh_command_queue.cpp:921`) | — | — | — | — |
| R-SPLIT-DEP: split a dependent axis + cross-core combine | **rejected** — no dependent axis exists (`elem` is independent; nothing to combine) | — | — | — | — |
| R-MCAST: make once on an injector core, multicast to others | **rejected** — no reuse-shared *data* exists: each core's values are distinct, and the only shared operands (start, step) are 4 words already broadcast as common RT args | — | — | adds NoC traffic and a semaphore round trip for nothing | — |

**Regime-selection function** (host, exact): `store_mapping = TILE if layout == ttnn.TILE_LAYOUT else ROW_MAJOR`; `value_encoding = FLOAT32 if dtype == ttnn.float32 else UINT32`. Both are CT args of the one kernel (so they are part of the program-cache key). Regime-pinned tests: c1 (and the two scalar loose cases) pin R-TILE; c2–c4 pin R-RM once it is built. Neither selection depends on the grid.

### Traffic ranking

| Candidate split | DRAM bytes written | DRAM bytes read | Cross-core traffic | Rank |
|-----------------|--------------------|-----------------|--------------------|------|
| Split `elem` in contiguous column-unit ranges over cores (built) | `128 B × tensor_units` (TILE) / `N*4 B` (RM) | 0 | none | **1 (chosen)** — minimum; no combine |
| Same split, interleaved (unit `u` → core `u % cores`) | same | 0 | none | 2 — same bytes; for RM it breaks the one-write-per-block coalescing (B writes instead of 1); no gain for TILE |
| Make everything on one core (no split) | same | 0 | none | tied on bytes — differs only in occupancy/start cost; it is the `MIN_UNITS_PER_CORE` grid-sync lamp, not a separate regime |
| Dependent-axis split + combine | — | — | — | not applicable (no dependent axis) |

Bytes moved are constant in the block extent (no operand is re-fetched per block, no footprint
overlap), so the extent is decided by the extent ranking: coarsest block that fits, clamped by
`MAX_BLOCK_UNITS`.

Stall-shadow check: the only waits are (a) `noc_async_writes_flushed` before a staging slot is
reused and (b) the final `noc_async_write_barrier`. The independent work that fills (a) is making
the next block's values into the other slot (depth 2); nothing is independent of (b) — it is the
kernel's last action and is required by BB-03. No floating-point reordering is involved (values are
made from exact integers).

### Block schedule

Logical schedule per used core (one data-movement kernel; no compute kernel, no reader):

```cpp
// per core: first_unit, units_this_core (per-core RT); start, step, N, out addr (common RT)
for (uint32_t block_idx = 0; block_idx < num_blocks_this_core; ++block_idx) {
    make_values_block(block_idx);   // int64 ramp -> dtype bit patterns into staging slot (block_idx % depth)
    store_block(block_idx);         // async NoC writes of the slot to the output pages
}
drain_writes();                     // one noc_async_write_barrier before return (BB-03)
```

| Operation | Block shape | Resident across it | Intended frequency of fixed costs |
|-----------|-------------|--------------------|-----------------------------------|
| `make_values_block` | `this_block_units` × 32 elements (`this_block_units = min(block_units, units_this_core - block_idx*block_units)`; ragged last block narrows the count only) | the staging slot of this block; the int64 running value carried from the previous block (no recomputation) | once per block: wait for the slot to be free (`noc_async_writes_flushed`, skipped for the first `depth` blocks). Once per kernel: compute `v = start + (first_unit*32)*step` in int64. Per element: one int64 add (`v += step`) and one encode (float32: integer-only RNE int64→binary32; uint32: low 32 bits). Padding elements of the last unit (TILE) are encoded like the rest (values free; they are inside the int64 cap). |
| `store_block` | the same `this_block_units` units | slot stays live until its writes are flushed | TILE: 2 writes of 64 B per unit — face-0 row 0 → `(page u, offset 0)`, face-1 row 0 → `(page u, offset FACE_BYTES)` — issued back-to-back with no per-write barrier. RM (refinement): 1 write per block, size trimmed at the tensor tail. No barrier inside the block. |
| `drain_writes` | — | — | once per kernel: `noc_async_write_barrier()`. |

float32 encode (integer-only, specified so the result is the one RNE of the exact integer):
`v == 0 → 0x00000000` (+0.0); else `s = v < 0`, `m = |v|` (uint64, `< 2**63`), `e = 63 - clz64(m)`;
if `e <= 23`: `mant = m << (23 - e)`; else `sh = e - 23`, `mant = m >> sh`, `rem = m & ((1<<sh)-1)`,
`half = 1 << (sh-1)`, `mant += (rem > half) || (rem == half && (mant & 1))`, and if `mant == 1<<24`
then `mant >>= 1, e += 1`; bits = `(s<<31) | ((e+127)<<23) | (mant & 0x7FFFFF)`. No hardware or
soft-float conversion is relied on.

### Perf lamps

| Lamp | Why the default may be wrong here | Nearby alternative to measure |
|------|-----------------------------------|-------------------------------|
| **Grid synchronization** — `MIN_UNITS_PER_CORE = 1` (c1 on 2 cores) | c1 is 2 tiles = 256 B written per device; the program's fixed cost and start gap dominate (risks R7, lessons RB-036/RB-040); a second core adds per-core RT args and launch work but both cores sit in ONE core range | `MIN_UNITS_PER_CORE = 2` (c1 on one core) — one knob-turn; judge by host-visible time per call and traced start gap, not kernel time |
| Store shape for TILE | 2 writes of 64 B per tile vs 1 write of 4096 B per tile: at 2 tiles, per-transaction issue cost may matter more than bytes | R-PAGE store (stage the full tile image, one write per tile) |
| Kernel placement | the single kernel runs on BRISC / NoC1 (writer default, catalog `noc_placement`: writes on NoC1) | NCRISC / NoC0 — only if a traced profile shows a NoC hot spot; it does not change the core range |
| Row-wise placement | `split_work_to_cores(..., row_wise=True)` puts the used cores along a row (catalog `noc_placement`: row lines beat column lines for DRAM traffic) | `row_wise=False` — only relevant once `tensor_units` exceeds one grid row |

Catalog entries consulted: `noc_placement` (row-wise core line, writes on NoC1 → core-assignment
and kernel config), `width_split` (one-tile-row tensors split along tile columns → core-assignment
along `elem`), `double_buffer` (async writes, one barrier per batch, depth 2 → `STAGING_DEPTH`,
no per-write barrier). `bank_stagger` does not apply: consecutive tiles already rotate banks.

## Dataflow Strategy

| Stage | Format | Mechanism | Notes |
|-------|--------|-----------|-------|
| Host → kernel | `start`, `step` (int64 split lo/hi), `N`, output address as **common** RT args; `first_unit`, `units_this_core` as per-core RT args | `KernelDescriptor.common_runtime_args` / `runtime_args` | Never values, never a table. RT args (not CT) so a cache hit with another `start` uses the call's own scalars (rule 5, R4). |
| make (L1) | staged units: 32 × 32-bit words per unit, dtype bit pattern | plain 32-bit stores by the data-movement RISC-V into `cb_value_staging` | float32: integer RNE encode; uint32: the integer (refinement) |
| L1 → DRAM | TILE: two 64-B segments per unit to face rows; RM: one contiguous run per block | `noc_async_write(src_l1, accessor.get_noc_addr(page, offset), size)` | `TensorAccessor` over the output (`TensorAccessorArgs(output)` as CT args) |
| completion | — | `noc_async_write_barrier()` once at kernel end | BB-03 |
| mesh | identical program on every chip | generic_op SPMD (`generic_op.cpp:13-22`) | output allocated per device by `allocate_tensor_on_device` on the mesh |

TARGET axes as regime rows: `layout = ROW_MAJOR_LAYOUT` → R-RM (knob-turn: `store_mapping` CT flag);
`dtype = uint32` → `value_encoding` CT flag in `make_values_block` (knob-turn). No sharded placement
is in TARGET (output is always DRAM interleaved). No inter-Tensix communication in any row.

Structural impossibilities: none to add (INVALID = [] is correct).

## Work Distribution

| Field | Value |
|-------|-------|
| Work unit | column unit = 32 elements (one tile / one 128-B run); a block = `block_units` units |
| Grid | `device.compute_with_storage_grid_size()` (runtime value, not a literal); `cores_used = min(grid.x*grid.y, ceil_div(tensor_units, MIN_UNITS_PER_CORE))` |
| Per-core work | `ttnn.split_work_to_cores(grid, tensor_units, row_wise=True)` restricted to `cores_used` → each used core gets a contiguous range `[first_unit, first_unit + units_this_core)`; group-1 cores get one more unit than group-2 cores |
| Remainder | `tensor_units = ceil_div(N, 32)` (ceil, never floor); last unit holds `N - 32*(tensor_units-1)` logical elements; TILE: the rest of row 0 is padding (written with continued-ramp values, content free); RM: the tail write is trimmed to the logical bytes |
| Kernel groups / ranges | ONE kernel descriptor over the union of used cores (both split groups) — per-core differences are RT args only, so there is a single kernel group; with `row_wise=True` the used cores form 1 range when `cores_used <= grid.x` and ≤ 2–3 ranges otherwise (BB-17) |
| c1 (64 elements) | `tensor_units = 2` → cores (0,0),(1,0), 1 tile each, 1 block each, effective depth 1; one core range |
| c2–c4 (1 element) | `tensor_units = 1` → core (0,0), 1 unit, 1 write of 4 B |
| Derived counts | `max_units_per_core = ceil_div(tensor_units, cores_used)`; `block_units = min(max_units_per_core, MAX_BLOCK_UNITS)`; `max_blocks_per_core = ceil_div(max_units_per_core, block_units)`; `staging_depth_eff = min(STAGING_DEPTH, max_blocks_per_core)`; per core `num_blocks_this_core = ceil_div(units_this_core, block_units)` (computed in-kernel from RT args) |

Assert on host: `output.buffer_num_pages() == tensor_units` for TILE, `== 1` for RM.

## Circular Buffers

| Semantic Name | Index | Page Size | Num Pages | Sizing rationale | Format | Producer | Consumer | Lifetime |
|---------------|-------|-----------|-----------|------------------|--------|----------|----------|-----------|
| `cb_value_staging` | 0 | `UNIT_STAGE_BYTES = UNIT_ELEMS * 4 = 128` B (one staged unit) | `staging_depth_eff * block_units` | spans `elem` → `block_units` per slot; `staging_depth_eff` slots; streams over the core's blocks | `dtype` (Float32 / UInt32) — dataflow-only payload, never passes DEST | writer (make_values_block) | writer (store_block) | whole kernel; used as a raw L1 scratch ring addressed from `get_write_ptr(cb_value_staging)` — producer and consumer are the same thread, so no reserve/push/wait/pop handshake is used |

No other CB: there is no reader, no compute kernel, no scaler, no intermediate.

## Block Operation Realization

| # | Block operation | Block shape | Helper? | Input CB (semantic name, pages, state) | Output CB (semantic name, pages) | CB state after |
|---|-----------------|-------------|---------|----------------------------------------|----------------------------------|----------------|
| 1 | `make_values_block` | `this_block_units` units × 32 elements | no (raw stores) | — (scalars from RT args; int64 running value in registers) | `cb_value_staging`, slot `block_idx % staging_depth_eff`, `this_block_units` pages written | slot holds the block's bit patterns |
| 2 | `store_block` | `this_block_units` units | no (raw NoC writes) | `cb_value_staging`, same slot, read by NoC | DRAM output pages (TILE: pages `u`; RM: page 0) | slot busy until the next `noc_async_writes_flushed` |
| 3 | `drain_writes` | — | no | — | — | all writes acknowledged before return |

## API Mapping

| Block operation | Type | Function | File:Line | Template Params / Args | Input CB | Output CB | Which params are block knobs |
|-----------------|------|----------|-----------|------------------------|----------|-----------|------------------------------|
| (setup) | raw_api | `get_arg_val<uint32_t>` / `get_common_arg_val<uint32_t>` | `tt_metal/hw/inc/api/dataflow/dataflow_api.h:148` | per-core: `first_unit`, `units_this_core`; common: `out_addr, start_lo, start_hi, step_lo, step_hi, N` | — | — | — |
| (setup) | raw_api | `get_write_ptr(cb_value_staging)` | `tt_metal/hw/inc/api/dataflow/dataflow_api.h:325` | staging base | `cb_value_staging` | — | — |
| `make_values_block` | raw_api | plain `volatile uint32_t*` stores + integer RNE encode | — (core code) | `value_encoding` CT flag | — | `cb_value_staging` | `block_units` (CT) |
| `store_block` | raw_api | `TensorAccessor::get_noc_addr(page_id, offset)` | `tt_metal/hw/inc/api/tensor/tensor_accessor.h:165` | TILE: `(u, 0)`, `(u, FACE_BYTES)`; RM: `(0, 128*u0)` | — | — | — |
| `store_block` | raw_api | `noc_async_write(src_l1, dst_noc_addr, size)` | `tt_metal/hw/inc/api/dataflow/dataflow_api.h:876` | TILE: size 64; RM: `min(this_block_units*128, tail_bytes)` | `cb_value_staging` | DRAM | `block_units` |
| `make_values_block` (slot reuse) | raw_api | `noc_async_writes_flushed()` | `tt_metal/hw/inc/api/dataflow/dataflow_api.h:1980` | before overwriting a slot | — | — | `STAGING_DEPTH` |
| `drain_writes` | raw_api | `noc_async_write_barrier()` | `tt_metal/hw/inc/api/dataflow/dataflow_api.h:1951` | once at end | — | — | — |
| host | helper (host) | `ttnn.split_work_to_cores(grid, tensor_units, row_wise=True)` | `ttnn/cpp/ttnn-nanobind/operations/core.cpp:471` (`row_wise` arg `:475`) | with `MIN_UNITS_PER_CORE = 1` the call already yields `min(tensor_units, grid cores)` cores; for `MIN_UNITS_PER_CORE > 1` pass the restricted grid `CoreRangeSet` overload (`:505`) | — | — | `MIN_UNITS_PER_CORE`, grid |
| host | helper (host) | `ttnn.TensorAccessorArgs(output).get_compile_time_args()`, `ttnn.generic_op([output], desc)` | `.claude/references/generic_op_template/template_op_program_descriptor.py` | output last (only) in io list | — | — | — |

**Helpers considered and rejected** (for every `raw_api` row above):

| Candidate | File:Line | Why it cannot express the shape |
|-----------|-----------|----------------------------------|
| `fill_l1_range<4>` | `ttnn/cpp/ttnn/kernel_lib/l1_helpers.hpp:101` | fills a range with ONE 32-bit value; the block needs a ramp (a distinct value per word) |
| compute `fill_tile` / `fill_tile_int` / `fill_tile_bitcast` | `tt_metal/hw/inc/api/compute/eltwise_unary/fill.h:29`, `:51`, `:81` | one constant per tile, no per-element index; would also require a compute kernel (R-ENGINE, rejected) |
| `tilize` / `untilize` / `eltwise_*` / `reduce` / `matmul_block` helpers | `ttnn/cpp/ttnn/kernel_lib/*` | compute-side, consume input CBs; this op has no input data and no engine arithmetic |
| `noc_async_write_page` | `tt_metal/hw/inc/api/dataflow/dataflow_api.h:1418` | writes a whole page from L1; R-TILE writes two 64-B sub-page segments per tile and R-RM a sub-page run — `noc_async_write` + `get_noc_addr(page, offset)` expresses both |
| `McastArgs` / `ttnn.Mcast` | `ttnn/cpp/ttnn/kernel_lib/mcast/` | no reuse-shared data (R-MCAST rejected) |

No compute kernel exists, so `compute_kernel_hw_startup()` does not apply.

## Key Risks and Gotchas

| Risk | Why it bites here | Mitigation in this design |
|------|-------------------|---------------------------|
| Element left unwritten (R1) | the op reads nothing; a fresh buffer may hold the right values by chance | every unit of `[0, tensor_units)` is owned by exactly one core and stored once; acceptance test poisons a freed range first (dirty destination) |
| Wrong 32-bit pattern (R2) | float32 vs uint32 share the staged unit | `value_encoding` CT flag; float32 encode is integer RNE (+0.0 for 0); uint32 (refinement) stores the low word |
| Face position (R3) | elements 16..31 of a tile belong to face 1, offset 1024 B, not to word 16 of the page | `store_block` writes the second 64-B half to `FACE_BYTES = 256 * element_size` |
| Cached program with old scalars (R4) | generic_op hashes RT-arg *counts*, not values (`ttnn/cpp/ttnn/operations/generic/device/generic_op_device_operation.cpp:83-100`) | start/step/N/addr are (common) RT args, never CT; acceptance test runs (0,64,1) → (5,133,2) → (0,64,1) in one process |
| Writes in flight at return (R5, BB-03) | the op is nothing but writes and another program follows | single `noc_async_write_barrier` as the last action |
| Mesh: only device 0 written (R9) | single-device test cannot see it | generic_op SPMD over the full mesh range; test reads every device tensor via `ttnn.get_device_tensors` |
| Host descriptor rebuild per call (BB-07) | generic_op takes a fresh `ProgramDescriptor` per call | the descriptor construction is pure Python over derived ints; the implementer memoizes everything except RT-arg values (address, scalars) keyed on `(tensor_units, dtype, layout, grid)`; CT args and core ranges are a function of that key only |
| int64 on rv32 | the RISC-V is 32-bit: int64 add/multiply lower to libgcc helpers; `clz64` via `__builtin_clzll` | one 64×64 multiply per kernel (first value), one 64-bit add per element; no division |
| uint32 RM page = whole row | all RM writes hit one DRAM bank (page 0) | structural; c2–c4 are one 4-B write |
| Zero-element call | would launch nothing | refused in `validate()` (`start == end`) before allocation |
