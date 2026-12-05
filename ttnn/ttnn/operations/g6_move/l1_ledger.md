# L1 Ledger: g6_move

Schema: `.claude/references/l1-footprint-discipline.md`. Regimes: `no_program` (d = 0, no program,
no L1 beyond the output), `disjoint_copy` and `ordered_copy` (one program, one dataflow kernel per
shard-grid core, **zero circular buffers**).

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| (none) | 0 | 0 — the bytes move `src → dst` by a self-aimed NoC read; nothing is staged | `{shard_row: streams → 1 shard (pinned by shard spec, no storage); shard_col: streams → 1 shard (pinned, no storage); intra_shard_bytes: streams → chunk_bytes = min(MAX_CHUNK_BYTES, abs(d), S), in flight on the NoC only, no L1 copy}` | n/a (raw bfloat8_b tile bytes, never unpacked; audit 2 does not apply) | — | — | — | No buffer exists to share. Inventory was minimized to zero: a staging CB would double L1 traffic (`staged_copy`, rejected) and would be placed in the program CB region, which the launch check lets grow over released source bytes when the input was the lowest L1 buffer (risks.md R2). The phase boundary "read source / write destination" is the NoC read itself — pack-into-destination with no intermediate |

Non-CB L1 the call touches (for BB-05 accounting, not op-owned scratch):

| Region | Size per core | Owner | Note |
|--------|---------------|-------|------|
| output shard `[dst, dst+S)` | `S` | allocator (the op's result) | replaces the input's `S` released by the call: net L1 change of the call is 0 |
| input's former shard `[src, src+S)` | `S` (released) | free after the release; read once by the kernel before any overlapping byte is written | — |
| kernel binary + 2 common RT words | kernel-config region | dispatch (reserved, below the allocator) | not allocator L1 |

## Symbol table

| Symbol | Bound | Predicate establishing it |
|--------|-------|---------------------------|
| `S` (`shard_bytes`) | `(shard_h/32)·(shard_w/32)·page_size`; 8704 B in production | shard spec (validated: shard dims multiples of 32); `page_size` = 1088 B (bfloat8_b, SUPPORTED) |
| `MAX_CHUNK_BYTES` | `16 ≤ MAX_CHUNK_BYTES ≤ S`, multiple of 16; Phase 0 = `S` | host constant |
| `d` | any multiple of 16 (allocator alignment) | runtime; never sizes L1 |
| `NUM_MOVERS` (R) | 1 or 2; default 2 (Refinement 1) | host constant → kernel count + CT arg; mover 0 NCRISC/NoC0, mover 1 BRISC/NoC1. Partitions bytes (halves when disjoint, residue mod `abs(d)` when ordered); adds no L1 |
| `INFLIGHT_DEPTH` (m) | `1 ≤ m ≤ 15`; default 1 (Refinement 1) | host constant → CT arg; ordered sub-chunks under trids, in-flight NoC bytes only; adds no L1 |
| `chunk_bytes` | `≤ min(MAX_CHUNK_BYTES, mover segment ≤ abs(d), S)`, further `/ m` when m > 1 | kernel clamp; in-flight NoC bytes only |

## Total per-core footprint

`L1_op = 0` bytes of CB/scratch, for every shape and every `d`. The output's `S` bytes replace the
input's released `S` bytes. Nothing scales with any knob: `MAX_CHUNK_BYTES`, `INFLIGHT_DEPTH`,
`NUM_MOVERS` and `d` change the NoC transaction count / which RISC issues it, not L1. BB-05 (1347776 B) holds for every golden INPUT; no host refusal is
needed.

## Data-movement budget (chosen split: each core moves its own shard in its own L1)

| Tensor | DRAM crossings | Why that many | Cross-core traffic added |
|--------|----------------|---------------|--------------------------|
| x | 0 (L1-resident; read once, `S` per core, L1-local NoC self-loop); 0 reads when `d = 0` | the shard is already on the core that owns the output shard; read once, in place, chunked only by the overlap clamp | none |
| out | 0 (written once, `S` per core, same L1); 0 writes when `d = 0` | each output byte is the image of exactly one input byte | none |

Totals per tier (production, `d ≠ 0`): DRAM 0 B; cross-core NoC 0 B; core-local L1 557056 B read +
557056 B written (8704 B + 8704 B per core × 64). With `NUM_MOVERS = 2` the same bytes are split
over NoC0 (NCRISC) and NoC1 (BRISC), each byte still read once and written once. `d = 0`: 0 B everywhere, no program.

> Cheapest-traffic split considered: each core moves its own shard in place — minimum (one local
> read + one local write per byte, 0 DRAM, 0 cross-core). Implemented: the same split. The
> implemented split is the cheapest; no deferred alternative exists.
