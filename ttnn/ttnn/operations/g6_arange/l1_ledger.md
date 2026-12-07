# L1 Ledger: g6_arange

Schema: `.claude/references/l1-footprint-discipline.md`. Block axes (from `op_design.md` Blocking
Model): `elem` (column units of 32 elements; block extent `block_units`).

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| `cb_value_staging` (page = `UNIT_STAGE_BYTES = 128` B) | `staging_depth_eff * block_units`, with `block_units = min(max_units_per_core, MAX_BLOCK_UNITS)` and `staging_depth_eff = min(STAGING_DEPTH, max_blocks_per_core)` | `staging_depth_eff * block_units` pages: one block being made while (with ≥2 blocks per core) the previous block's NoC writes are still in flight from the other slot | `{elem: spans → block_units per slot; streams over → the core's num_blocks_this_core blocks through staging_depth_eff slots}` | Float32 (Phase 0) / UInt32 (refinement) — a dataflow-only payload written by RISC-V stores and read by the NoC; it never passes DEST, so the DEST-width audit does not apply (mechanism reason: dataflow-only payload) | writer (`make_values_block`) | writer (`store_block`, via NoC) | whole kernel | **No other buffer exists to share with.** Considered: pack-into-destination — the destination is DRAM, so values must exist in L1 for the NoC to read them; this CB *is* the minimal source buffer. Transform-in-place — no prior phase. Capacity = live set: the second slot exists only when a core has ≥2 blocks (`staging_depth_eff` collapses to 1 otherwise, as in every INPUTS case). |

## Symbol table

| Symbol | Bound | Predicate establishing it |
|--------|-------|---------------------------|
| `UNIT_STAGE_BYTES` | `= UNIT_ELEMS * 4 = 128` | constant: tile width × 4-B element |
| `MAX_BLOCK_UNITS` | `= 256` | host constant (L1 clamp, Mechanism caps) |
| `max_units_per_core` | `= ceil_div(tensor_units, cores_used)`, unbounded by itself | enters capacity only through `min(·, MAX_BLOCK_UNITS)` |
| `block_units` | `1 ≤ block_units ≤ 256` | `block_units = min(max_units_per_core, MAX_BLOCK_UNITS)` |
| `STAGING_DEPTH` | `= 2` | host constant |
| `staging_depth_eff` | `1 ≤ · ≤ 2` | `min(STAGING_DEPTH, max_blocks_per_core)` |
| `tensor_units` | `< 2**27` | host refuses `N ≥ 2**32` (Mechanism caps) |

## Total per-core footprint

`L1 = staging_depth_eff * block_units * 128 B ≤ 2 * 256 * 128 B = 65536 B` (4.9 % of the model's
1347776 B per core). Scales with `block_units` (the `elem` extent knob) and `STAGING_DEPTH`; nothing
scales with `N` beyond the clamp. INPUTS cases: c1 = `1 * 1 * 128 = 128 B` per used core; c2–c4 =
`128 B`.

## Data-movement budget

| Tensor | DRAM crossings | Why that many | Cross-core traffic added |
|--------|----------------|---------------|--------------------------|
| `out` (TILE, Phase 0) | 1 write of row 0 per tile (128 B/tile); 0 reads | values are made in the writing core's own L1 and written once; padding rows 1..31 are never written (content free) | none |
| `out` (ROW_MAJOR, refinement) | 1 write of exactly `N*4` B; 0 reads | one contiguous run per block, tail trimmed | none |
| (no input tensors) | 0 | the op reads no tensor data | — |

Totals per device: c1 — DRAM written 256 B (2 tiles × 2 × 64 B), read 0 B, NoC cross-core 0 B.
c2–c4 — DRAM written 4 B, read 0 B, cross-core 0 B. Host → device per call: RT args only (6 common
words + 2 words per used core).

> Cheapest-traffic split considered: contiguous column-unit ranges over cores, values made in place
> — 0 B read, minimum bytes written (logical row-0 bytes, ≤ 124 B tail padding). Implemented: the
> same split. The implemented split is also the cheapest; every alternative (whole-page store,
> interleaved unit dealing, compute-engine fill, injector + multicast) moves the same or more bytes.

## Refinement 2 (every ttnn.arange call)
- `cb_value_staging` page = `UNIT_ELEMS * elem_bytes`: 128 B for 4-byte dtypes (float32, uint32, int32), 64 B for
  2-byte dtypes (bfloat16, uint16). Capacity formula unchanged (×`NUM_DM_RISCS` since Perf 1); the 2-byte footprint
  is half the 4-byte one. No CB added.
- Data movement: `out` TILE writes row 0 of each tile as two `16 * elem_bytes` face-row writes; ROW_MAJOR writes
  `N * elem_bytes` B as one run per block, cut at page boundaries (one page interleaved; one page per shard width
  when the output is sharded, L1 target cores reached over the NoC). Output may be DRAM or L1, interleaved or
  sharded. Empty ranges and `device=None` calls move nothing on the device (no program).
- Common RT args: 7 words (the 7th is the ROW_MAJOR page width in elements).
