# Operation Design: gen_move

## Overview

| Field | Value |
|-------|-------|
| Classification | data_movement (L1-local, per-core; no arithmetic, no CB, no compute kernel) |
| Goal | Release `input_tensor`'s L1 BLOCK_SHARDED storage, allocate the output with the input's spec where the allocator then puts it, and move every shard's stored bytes into it inside the L1 of its own core, in an order that is correct for any `d = dst - src` (overlap from above, from below, disjoint). When `d = 0` no program runs. |
| Math | `bits(out[i]) = bits(x[i])` for every logical `i`; per core: `L1[dst + k] ← L1[src + k]` for `k ∈ [0, S)` with memmove semantics (`S` = per-core shard bytes) |
| References | `docs/explorations/gen_move/{DOSSIER,math,tensix,risks,lessons}.md`; `eval/golden_tests/gen_move/{feature_spec,helpers}.py`; `ttnn/cpp/ttnn/kernel_lib/local_copy_helpers_dataflow.hpp`; `tt_metal/hw/inc/api/dataflow/noc.h`; `ttnn/api/ttnn/mesh_device_operation_adapter.hpp` (cache-hit RT-arg refresh); `.claude/references/{blocking-model,l1-footprint-discipline}.md` |

## Parameters

| Name | Type | Required | Valid Range | Default | CT/RT |
|------|------|----------|-------------|---------|-------|
| `input_tensor` | `ttnn.Tensor` | yes | rank 4, TILE, bfloat8_b (Phase 0), L1 BLOCK_SHARDED, shard H/W multiples of 32, allocated, on device | — | — (consumed: released by the call) |

No `memory_config`, `dtype`, `memory_format` or compute config exists (spec: a change of placement/dtype is a conversion; the op does no arithmetic).

Kernel-visible values (derived by the host; listed so the single source of each is fixed — the implementer owns the exact arg layout):

| Value | Source (single) | CT/RT | Why that kind |
|-------|-----------------|-------|---------------|
| `shard_bytes` (S) | host: `tiles_per_shard * page_size`, `tiles_per_shard = (shard_h/32)*(shard_w/32)`, `page_size = input_tensor.buffer_page_size()` (1088 B for bfloat8_b) read **before** release | CT | fixed by spec → already in the cache key |
| `MAX_CHUNK_BYTES` | host module constant, Phase 0 = `shard_bytes` (expressed as "whole shard", i.e. `0` sentinel or `S` — implementer's choice, one place) | CT | block-extent knob |
| `src_addr` | `input_tensor.buffer_address()` read before release | **common RT** | changes every call |
| `dst_addr` | `out.buffer_address()` after allocation | **common RT** | changes every call |

`d`, direction, effective chunk and chunk count are **derived in the kernel** from `src_addr`, `dst_addr`, `shard_bytes`, `MAX_CHUNK_BYTES` — never passed as separate host literals, never compile-time.

## Tensors

### Input

| Property | Requirement |
|----------|-------------|
| Shape | `(N, C, H, W)`, rank 4; 2-D view `(N*C*H, W)` with both extents multiples of 32. Production `(1, 1, 2048, 256)` |
| Dtype | `ttnn.bfloat8_b` (Phase 0 SUPPORTED = TARGET) |
| Layout | `TILE_LAYOUT` |
| Memory | L1, `BLOCK_SHARDED`, shard spec present, shard H and W multiples of 32; any grid, any orientation (not refused). Production: grid (0,0)-(7,7), shard (256, 32), ROW_MAJOR |
| State | allocated, on device. Released by the call (`is_allocated()` is False afterwards) |

### Output

| Property | Value |
|----------|-------|
| Shape | `input_tensor.shape` |
| Dtype | `input_tensor.dtype` |
| Layout | `input_tensor.layout` |
| Memory | `input_tensor.memory_config()` — created as `ttnn.allocate_tensor_on_device(input_tensor.spec, device)` **after** `ttnn.deallocate(input_tensor, force=True)`, with nothing allocated, reserved or freed in between. Address = the allocator's answer (may overlap / equal the former input storage) |

### Registry axes (names match `feature_spec.TARGET`)

| Axis | Read from | TARGET | Phase 0 SUPPORTED | Gate |
|------|-----------|--------|-------------------|------|
| `dtype` | `input_tensor.dtype` | `[bfloat8_b]` | `[bfloat8_b]` | `validate()` → `UnsupportedAxisValue` |
| `layout` | `input_tensor.layout` | `[TILE_LAYOUT]` | `[TILE_LAYOUT]` | `validate()` → `UnsupportedAxisValue` |

`INPUT_TAGGERS = {}` (no shape-derived axis), `EXCLUSIONS = []`. No index axis. Placement is not an axis: it is an argument every cell carries; the structural checks below are `ValueError`/`RuntimeError`, not support refusals.

### Validation (`validate()`, first line of the entry point; everything runs **before** the release, so a refused input is left untouched)

| Check | Error |
|-------|-------|
| `input_tensor` is not a `ttnn.Tensor`, not on device (`storage_type() != DEVICE`), or `not input_tensor.is_allocated()` | `RuntimeError` |
| `memory_config().buffer_type != L1` or `memory_layout != BLOCK_SHARDED` or `shard_spec is None` | `ValueError` |
| rank ≠ 4; `N*C*H % 32 != 0` or `W % 32 != 0`; shard H or W `% 32 != 0` | `ValueError` |
| `dtype ∉ SUPPORTED["dtype"]`, `layout ∉ SUPPORTED["layout"]` | `UnsupportedAxisValue` (then EXCLUSIONS → `ExcludedCell`, empty) |

### Structural impossibilities

None beyond `feature_spec.INVALID = []`.

## Blocking Model

The op is a per-core memmove. The data already sits in the exact core-assignment the output needs (output shard (r, c) lives on the core of input shard (r, c)), so the **shard is the block**, the **shard grid is the core-assignment**, and the only design freedom is how one core's `S` bytes are cut into NoC transfers and in which order.

### Axes

| Axis | Character (+ one-clause reason) | Extent knob | Phase 0 value | Knob source | Core-assignment | Later unlock |
|------|--------------------------------|-------------|---------------|-------------|-----------------|--------------|
| shard row `r` (2-D view height / shard_h; 8 in prod) | independent — `out[i]` reads `x[i]` only, and shard (r,·) of out lies on x's core | `shard_rows_per_core` | 1 (fixed by the caller's shard spec — a physical shard pins it) | `memory_config().shard_spec` | spread: one shard row per grid row (whole grid, day 1) | none — the caller owns it; rule 8 forbids moving a shard to another core |
| shard column `c` (W / shard_w; 8 in prod) | independent — same reason | `shard_cols_per_core` | 1 (fixed by shard spec) | `memory_config().shard_spec` | spread: one shard column per grid column | none — as above |
| tiles inside a shard (8 tiles in prod, as one contiguous byte range `[0, S)`) | independent for the values; **order-constrained** when `0 < |d| < S` (a byte of `dst` may be written only after the source bytes it covers are read) — not a reduction, so not "dependent" | `MAX_CHUNK_BYTES` → effective `chunk_bytes = min(MAX_CHUNK_BYTES, |d|, S)` | `MAX_CHUNK_BYTES = S` (the whole resident shard = one block; the overlap clamp is a mechanism cap, below) | host constant → CT arg; clamp computed in kernel from the RT addresses | not split across cores (bytes must stay on their core, rule 8); within a core: one RISC (NCRISC) in Phase 0 | knob-turn (raise/lower `MAX_CHUNK_BYTES`; split the range over NCRISC+BRISC — perf lamp) |
| byte inside a tile | independent | none (subsumed by the chunk, which is a byte range) | — | — | not split | — |

**Every axis is decided**: the two shard axes are pinned by the caller's physical shard (core-assignment and per-core extent both fixed — Phase 0 is 64-core, the full shard grid, by construction); the intra-shard range is one block per core. There is no intermediate data and no designated "coordinator" core: the host computes `d`, every core moves its own shard.

### Buffer-depth knobs

| CB | Depth knob | Phase 0 value | What the depth buys |
|----|------------|---------------|---------------------|
| — (no CB) | `chunks_in_flight` (NoC transactions outstanding before a barrier) | disjoint (`|d| ≥ S`): all chunks (= 1 at Phase 0); overlapping: 1 (barrier after every chunk — forced by the hazard chain, see Mechanism caps) | overlap of NoC transfers; there is no producer/consumer pair to pipeline |

There is **no circular buffer**: the copy is a self-aimed NoC read from `src` into `dst` in the same L1. A CB would be (a) a staging copy the regime does not need and (b) placed in the program CB region, which the launch check lets grow over released source bytes when the input was the lowest L1 buffer (risks.md R2). Zero CBs removes R2 by construction.

### Mechanism caps

| Mechanism | Cap on which extent | Clamp | What happens unclamped |
|-----------|--------------------|-------|------------------------|
| Overlapping source/destination (memmove) | `chunk_bytes` | `chunk_bytes ≤ |d|` whenever `0 < |d| < S`; transfer order descending (high → low) for `d > 0`, ascending for `d < 0`; full `noc_async_read_barrier` between consecutive chunks | a transfer whose own src and dst overlap is undefined (tensix.md); a wrong order or a missing barrier writes `dst` over source bytes not yet read → wrong bytes in a fixed part of every shard, only for overlapping calls |
| L1 / NoC alignment (16 B on Blackhole, `tt_metal/hw/inc/internal/tt-1xx/blackhole/core_config.h:43`) | `chunk_bytes`, chunk offsets | `S`, `src`, `dst`, hence `|d|`, are multiples of 16 (allocator alignment, tile 1088 = 68·16); kernel `ASSERT(d % 16 == 0)` under `--dev`; `MAX_CHUNK_BYTES` must be a multiple of 16 (host assert) | misaligned NoC read → corrupted / hung transfer |
| `NOC_MAX_BURST_SIZE` (`noc_parameters.h:289-290`, 16 KiB) | none for us | `Noc::async_read` (default `max_page_size = NOC_MAX_BURST_SIZE + 1`) splits a chunk into packets internally; every packet stays inside one chunk, so packets are src/dst-disjoint too | — (only the stateful `set_read_state` path is single-packet; not used) |
| Kernel-config region / runtime args (BB-04) | arg count | 2 common RT words + ≤ 2 CT args | — trivially within limits in every build flavour |

### Regimes

`d = dst - src` (same on every core; known only at call time). `S = shard_bytes`.

| Regime | Status | Predicate | Block | Data movement vs. minimum | What a bigger block buys |
|--------|--------|-----------|-------|---------------------------|--------------------------|
| **no_program** | built | `d == 0` (host) | — | minimum is 0 bytes and 0 programs: nothing launched, `out` is the input's storage | — |
| **disjoint_copy** | built | `|d| ≥ S` (kernel, from RT args) | `chunk_bytes = min(MAX_CHUNK_BYTES, S)`; Phase 0 = one chunk = whole shard | each shard byte read once / written once inside its own L1 (minimum: 1 read + 1 write of `S` per core; 0 DRAM, 0 cross-core) | fewer NoC command issues and one barrier per core instead of one per chunk; at Phase 0 the whole shard is one `async_read` + one barrier |
| **ordered_copy** (memmove) | built | `0 < |d| < S` (kernel) | `chunk_bytes = min(MAX_CHUNK_BYTES, |d|)`; `num_chunks = ceil(S / chunk_bytes)`; descending for `d > 0`, ascending for `d < 0`, barrier after each chunk | same bytes as minimum; adds `num_chunks − 1` serialized barriers (production `d = +4352`: 2 chunks, 2 barriers) | each chunk ≤ `|d|` is forced; the largest legal chunk (`|d|`) minimizes barrier count, which is the only fixed per-chunk cost |
| staged_copy (whole shard to scratch, then write) | rejected — superseded by ordered_copy | any `d ≠ 0` | `S` scratch per core | reads `S` into scratch + writes `S` out = 2× the L1 traffic of the minimum, plus an `S`-byte scratch that must lie outside both ranges; the only place for it is the CB region, which may cover released source bytes (R2) | — dead end: ordered_copy does the same work with half the traffic and no placement hazard |
| RISC-V word-wise memmove (no NoC) | rejected — superseded by ordered_copy | any `d ≠ 0` | 4 B per load/store | same bytes, but 2176 RISC-V loads+stores per core at L1 latency vs. 1–2 NoC transfers | — dead end at every `|d|` the allocator produces (multiples of 16, here ≥ 4352) |
| cross-core / DRAM staging | rejected — forbidden by rule 8 | — | — | ≥ 2× bytes across NoC or DRAM | — |

Selection: `no_program` vs. *one program* is decided on the host (`d == 0`). `disjoint_copy` vs. `ordered_copy` is decided **inside the kernel** from the current call's RT args, so one cached program serves every `d ≠ 0` (rule 7, BB-07). `disjoint_copy` is the `|d| ≥ S` specialisation of the same loop (`chunk_bytes` clamps to `S`, one chunk, no inter-chunk hazard), not separate code.

### Traffic ranking

| Candidate split | Bytes moved per core | Cross-core / DRAM | Rank |
|-----------------|---------------------|-------------------|------|
| each core moves its own shard in place (chosen) | `S` read + `S` written, L1-local NoC self-loop | none | 1 — the minimum |
| one core (or a subset) fetches and returns other cores' shards | same total, plus 2 NoC crossings per foreign shard | `2·S` per foreign shard | rejected — rule 8, and strictly more traffic |
| stage via DRAM / another tensor | `S` to DRAM + `S` back | 2 DRAM crossings | rejected — rule 8, BB-01 |
| split the intra-shard range over both DM RISCs | same bytes | none | same traffic as rank 1; an issue-rate question → perf lamp, not a split decision |

No axis is dependent; no operand is reuse-shared (operand-reuse check: `x` varies along both split axes — every core reads only its own bytes). Stall-shadow check: the only wait is the inter-chunk barrier of `ordered_copy`; the next chunk's write is exactly the hazard, so nothing independent of it exists on that core except the *read* half of the next chunk, which the NoC read primitive cannot separate from its write (a read lands directly in `dst`). Nothing to schedule into the stall in Phase 0.

### Block schedule

Per core (all cores of the shard grid run the same schedule):

```cpp
// host: d == 0  -> no program (no_program)
// device, one dataflow kernel, per core:
derive_move_plan(src_addr, dst_addr, shard_bytes, MAX_CHUNK_BYTES); // d, dir, chunk_bytes, num_chunks
for (uint32_t chunk_idx = 0; chunk_idx < num_chunks; ++chunk_idx) {
    move_chunk(chunk_idx);           // self-aimed NoC read src_chunk -> dst_chunk, order by dir
    retire_chunk_if_overlapping();   // barrier when 0 < |d| < S
}
retire_all();                        // final barrier: no transaction left in flight (BB-03)
```

| Block operation | Block shape | Resident across it | Intended frequency |
|-----------------|-------------|--------------------|--------------------|
| `derive_move_plan` | scalars | — | once per kernel |
| `move_chunk` | `chunk_bytes` contiguous bytes at offset `o_k` (ranges below; the last chunk is the remainder `S − (num_chunks−1)·chunk_bytes`) | source bytes not yet read; nothing staged | `num_chunks` NoC read issues per core (1 at Phase 0 disjoint, `ceil(S/|d|)` overlapping) |
| `retire_chunk_if_overlapping` | — | — | once per chunk when `0 < |d| < S`; never when disjoint |
| `retire_all` | — | — | once per kernel |

Descending order precisely (d > 0): chunk k covers `[max(0, S − (k+1)·c), S − k·c)`; ascending (d < 0): `[k·c, min(S, (k+1)·c))`. Proof of safety: with `c ≤ |d|`, chunk k's own src and dst are disjoint, and chunk k+1's destination intersects only source bytes of chunks ≤ k, which the barrier has retired.

### Perf lamps

| Lamp | Why the default may be wrong here | Nearby alternative to measure |
|------|-----------------------------------|-------------------------------|
| Grid-synchronization / launch overhead (R7, RB-036) | 8704 B per core is ~100 ns of NoC time; the call is launch-bound. Default: one kernel on the shard grid as **one core range** (one rectangle in production), args as **common** RT args (written once, not per core) | per-core RT args vs. common RT args; `custom_program_hash` set from (shape, dtype, shard spec) to skip descriptor hashing; confirm the core range count = 1 |
| Host-side descriptor rebuild (BB-07) | the generic-op cache hit for raw-address RT args rebuilds runtime args from the descriptor every call (`mesh_device_operation_adapter.hpp:958-963`) | cache the Python `ProgramDescriptor` per (shape, dtype, layout, memory_config) and only replace the two common RT values per call; measure host time vs. rebuilding |
| Single DM RISC | one NCRISC issues all transfers; for disjoint `S` = 8704 B this is 1 transfer, so the second RISC buys nothing (catalog `split_reader`: only if issue-bound) | split `[0, S)` in halves over NCRISC (NoC0) and BRISC (NoC1) in `disjoint_copy` only |
| Barrier-per-chunk in `ordered_copy` | at small `|d|` (e.g. 16 B → 544 chunks) the serialized barriers dominate | sub-chunk `c = |d|/m` with `m` transaction ids in flight (`set_read_trid` / `async_read_barrier_with_trid`, `local_copy_helpers_dataflow.hpp:147,158`): chunk j's write only conflicts with chunk j−m's source; catalog `trid_double_issue` |

## Dataflow Strategy

| Stage | Format | Mechanism | Notes |
|-------|--------|-----------|-------|
| host: snapshot | — | read `spec`, `memory_config`, `buffer_address()` (src), `buffer_page_size()`, shard spec, device; fetch/build the cached descriptor | all before the release; nothing is allocated |
| host: release | — | `ttnn.deallocate(input_tensor, force=True)`; `RuntimeError` if `input_tensor.is_allocated()` still | rule 2, rule 10 |
| host: allocate | — | `out = ttnn.allocate_tensor_on_device(spec, device)` immediately after | rule 9: no other allocate/reserve/free in between |
| host: dispatch decision | — | `d = out.buffer_address() − src`; `d == 0` → return `out` (no program) | rule 5 |
| device: per-core move | raw stored bytes (bfloat8_b tiles incl. shared exponents, never unpacked) | one dataflow kernel (NCRISC, NoC0): `Noc::async_read(UnicastEndpoint, CoreLocalMem<uint32_t>(dst_chunk), chunk_bytes, local_addr(src_chunk, noc.get_noc_id()), {})`, barriers per regime | L1 → NoC self-loop → same L1. No CB, no compute kernel, no writer |
| host: return | — | `ttnn.generic_op([out], descriptor)` returns `out` | `io_tensors = [out]` (the released input is not passed; its address travels as a raw common RT arg) |

Physical-shard statement: the block **is** the resident shard, consumed in its own L1 — there is no TensorAccessor and no DRAM / cross-core read. `memory_layout` is not a TARGET axis; other grids/orientations/shard shapes are the same scheme (each shard moves on its own) — a knob-turn of nothing.

## Work Distribution

| Field | Value |
|-------|-------|
| Work unit | one shard (`S` bytes) |
| Grid | `input_tensor.memory_config().shard_spec.grid` as the kernel's `core_ranges` (production: one rectangle (0,0)-(7,7), 64 cores) — BB-17 satisfied by construction |
| Per-core work | its own shard: `S = (shard_h/32)·(shard_w/32)·page_size` bytes (8704 B in production) |
| Remainder | none: every grid core holds a full-size physical shard region (partial edge shards are padded to the shard size in the allocation), so every core moves `S` bytes; moving pad bytes is harmless |
| Plan report (BB-08) | module-level `last_plan()` returns `"no_program"` or `"one_program"` (+ `d`) of the latest call; the in-kernel regime (`disjoint_copy`/`ordered_copy`) is a function of `d` and is reported alongside as `"disjoint"` if `abs(d) >= S` else `"ordered_up"` (`d>0`) / `"ordered_down"` (`d<0`) |
| Role dump (BB-21) | `core_roles(input_tensor)` → `{core: "shard_mover"}` for every grid core; kernel wraps `derive_move_plan`, the chunk loop and `retire_all` in named `DeviceZoneScopedN` zones (`G6_MOVE_PLAN`, `G6_MOVE_COPY`, `G6_MOVE_BARRIER`, `G6_MOVE_TRID_BARRIER` per trid wait, `G6_MOVE_RETIRE`), compiled out of the plain build |

Regime-pinned tests required: `d = 0` (setup `none`), `d = +S` disjoint (`above_full`), `d = +S/2` overlapping (`above_half`), input lowest in L1 (`lowest`), and `d` varying across calls with the program cache on — all in the acceptance test and the golden LOOSE_CASES. Overlap from below cannot be built with the checkout's top-down allocator (suite_decisions S3); the kernel's ascending branch is the mirror of the descending one and is covered by reading.

## Circular Buffers

None.

| Semantic Name | Index | Page Size | Num Pages | Sizing rationale | Format | Producer | Consumer | Lifetime |
|---------------|-------|-----------|-----------|------------------|--------|----------|----------|----------|
| — | — | — | — | the copy is NoC self-read `src → dst` in place; a CB would be staging (2× traffic) placed where it may cover released source bytes (R2) | — | — | — | — |

## Block Operation Realization

| # | Block operation | Block shape | Helper? | Input CB (semantic name, pages, state) | Output CB (semantic name, pages) | CB state after |
|---|-----------------|-------------|---------|----------------------------------------|----------------------------------|----------------|
| 1 | `derive_move_plan` | scalars | no (arithmetic on args) | — | — | — |
| 2 | `move_chunk` | `chunk_bytes` | yes: `dataflow_kernel_lib::local_addr` + `Noc::async_read` | — (raw L1 `src` range) | — (raw L1 `dst` range) | — |
| 3 | `retire_chunk_if_overlapping` | — | `Noc::async_read_barrier` | — | — | — |
| 4 | `retire_all` | — | `Noc::async_read_barrier` | — | — | — |

## API Mapping

| Block operation | Type | Function | File:Line | Template Params / Args | Input CB | Output CB | Which params are block knobs |
|-----------------|------|----------|-----------|------------------------|----------|-----------|------------------------------|
| `move_chunk` (source endpoint) | helper | `dataflow_kernel_lib::local_addr(addr, noc_id)` | `ttnn/cpp/ttnn/kernel_lib/local_copy_helpers_dataflow.hpp:57` (impl `.inl:30-34`) | `addr = src_addr + o_k`, `noc_id = noc.get_noc_id()` | — | — | — |
| `move_chunk` (transfer) | raw_api | `Noc::async_read(src, dst, size_bytes, src_args, dst_args)` | `tt_metal/hw/inc/api/dataflow/noc.h:252` | `src = UnicastEndpoint{}`, `dst = CoreLocalMem<uint32_t>(dst_addr + o_k)` (`tt_metal/hw/inc/api/core_local_mem.h:31`), `size_bytes = chunk bytes`, default `max_page_size` (multi-packet) | — | — | `size_bytes` ← `chunk_bytes = min(MAX_CHUNK_BYTES, |d|, S)` |
| `retire_*` | raw_api | `Noc::async_read_barrier()` | `tt_metal/hw/inc/api/dataflow/noc.h:739` | — | — | — | barrier frequency follows the regime |
| args | raw_api | `get_common_arg_val<uint32_t>(i)` | `tt_metal/hw/inc/api/dataflow/dataflow_api.h:168` | `i = 0: src_addr, 1: dst_addr` | — | — | — |

Helpers considered and rejected:

| Candidate | File:Line | Why it cannot express this |
|-----------|-----------|----------------------------|
| `set_read_state<transfer_size>` + `read_with_state` (stateful single-packet loop) | `local_copy_helpers_dataflow.hpp:75,95`, size `static_assert` at `local_copy_helpers_dataflow.inl:66` | `transfer_size` is a compile-time template parameter, while `chunk_bytes` depends on the runtime `d` (rule 7: one cached program for every `d`). A per-`d` CT value would put `d` in the cache key. The amortisation it buys matters only for many equal-size reads; Phase 0 issues 1–2 |
| `set_read_trid` / `async_read_barrier_with_trid` | `local_copy_helpers_dataflow.hpp:147,158` | not needed at Phase 0 (one transaction in flight is forced by the hazard chain at `c = |d|`); kept as the small-`|d|` perf lamp |
| tilize / untilize / eltwise `copy` / any compute helper | `ttnn/cpp/ttnn/kernel_lib/eltwise_convenience.hpp` | rule 1: passing tiles through unpacker/packer re-quantizes bfloat8_b; forbidden — the op is a byte move |
| CB-based reader/writer pair | — | needs a staging CB (rejected regime `staged_copy`, R2) |

Host-side mechanisms:

| Step | Function | Note |
|------|----------|------|
| release | `ttnn.deallocate(input_tensor, force=True)` | `force=True`: no second handle may keep the storage counted (rule 10) |
| allocate | `ttnn.allocate_tensor_on_device(spec, device)` | the spec overload — the same call the golden replay uses to predict the address |
| dispatch | `ttnn.generic_op([out], program_descriptor)` | `io_tensors = [out]` (`generic_op_device_operation.cpp:339`: only the output is required). Addresses as **plain uint32 common RT args, never buffer bindings**: with no `emplace_runtime_args` Buffer* binding the cache-hit path rebuilds and bulk-copies every RT arg from the current descriptor (`mesh_device_operation_adapter.hpp:958-963`), so `src` and `dst` are fresh each call |

## Key Risks and Gotchas

| Risk | Why it bites here | Mitigation in this design |
|------|-------------------|---------------------------|
| R1 copy order through an overlapping output | allocator is top-down best fit: a released half-size neighbour above gives `d = +S/2` | `ordered_copy`: `chunk ≤ |d|`, descending for `d>0` / ascending for `d<0`, full barrier between chunks; tested at `d = +4352` |
| R2 op's own L1 placements over released source | the CB-region launch check counts released storage as free | zero CBs, zero scratch; only the allocator-placed output and the kernel-config region (reserved, below the allocator) |
| Stale `src` on a cache hit | if `dst` were bound as a Buffer* (`emplace_runtime_args`), the adapter takes the binding fast path (`mesh_device_operation_adapter.hpp:936-941`) and patches only bound buffers — `src` (not a tensor of the call) would replay the first call's address | both addresses are raw uint32 common RT args; no buffer bindings; no CB `.buffer`. Tested by the varying-`d` case |
| Direction / chunk baked into the program | a CT direction or chunk would replay an earlier call's `d` | direction and chunk derived in-kernel from RT args; CT args are spec-only (`S`, `MAX_CHUNK_BYTES`) |
| Release ordering vs. validation | a refused input must not be released | `validate()` (and every host read of the input) runs before `deallocate` |
| Anything allocated between release and allocation | steers the allocator (rule 9) | descriptor fetch/build happens before the release; it allocates no device memory |
| `d = 0` launching a program | rule 5 | host returns `out` without `generic_op` |
| In-flight transactions at kernel exit (BB-03) | next program starts immediately | `retire_all` barrier in every regime |
| Re-quantization | eltwise copy would pass value tests | no compute kernel at all |

## Refinement 2 — plans for every ttnn.move call

`gen_move(input_tensor, *, memory_config=None)` takes ttnn.move's signature. The output config is
the input's by default. A sharded input keeps its own shard spec and takes only the requested
memory layout and buffer type (stock semantics). The plan is fixed by the placement. Only the choice
between `l1_self` and `l1_stage`, and the relayout mode, depend on the addresses of the call:

| Placement | Plan | Kernels | Hazard handling |
|-----------|------|---------|-----------------|
| same placement, `d = 0` or empty | none | — | the output is the storage |
| same placement, L1 (any sharding / interleaved) | `l1_self` | Phase 0 / Refinement 1 kernel on the bank cores | residue chains, chunk ≤ \|d\| |
| same, L1, `B/|d| ≥ STAGE_MIN_CHAIN`, ring below both buffers | `l1_stage` | `gen_move_stage_reader/writer` (own L1 bank) | sequential walk through the ring, chunk ≫ \|d\| |
| same placement, DRAM | `dram_stage` | `gen_move_stage_reader/writer` (DRAM bank) | residue slices (≤ 13 cores per bank) or the sequential walk |
| another config → L1 shards on ≤ `PULL_MAX_SHARD_CORES` cores | `relayout` pull / pull_stash | `gen_move_relayout_pull` | stash + multicast barrier when an L1 source can be overwritten |
| another config, otherwise | `relayout` stream / stash / two_phase | `gen_move_relayout_reader/writer` | stash (L1-interleaved source) or two-phase (read all, barrier) when the storage can overlap |

Mirrored stock behaviour: a DRAM-sharded move that has to copy raises (stock: "Only L1 buffers can
have an associated circular buffer!"). Sharded → interleaved raises. A ROW_MAJOR page cut into
width/block shards raises. When a program runs, the output carries the input's tensor topology.
The kernels all walk `kernels/gen_move_walk.hpp`. The profiler zones are opt-in (`PROFILE_ZONES`).
