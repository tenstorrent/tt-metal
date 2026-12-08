# Operation Requirements: aten_compare

## Definition
- **Formula**: `out[i] = op(conv(a[bcast_a(i)]), conv(b[bcast_b(i)])) ? 1.0 : 0.0`
  - The walk is over torch's broadcast shape of `a` and `b`; a Python number counts as 0-dim, and rank is 1–5.
  - `conv` converts an operand to `promote(a, b)`'s dtype as torch does:
    - bfloat16 → float32: exact (`bits << 16`);
    - int32 → float32: round to nearest even;
    - int32 → bfloat16: through float32, two roundings;
    - a number: float32 rounded once, bfloat16 through float32, an int exactly.
  - Comparisons use IEEE order on bits: NaN is unordered (only `ne` is true), `+0 == -0`, ±inf are ordered, and subnormals are numbers.
  - Logical ops read `x != 0` on bits.
  - Result: torch.bool held as BFLOAT16, exactly `0x3f80` / `0x0000`, with zeros in the output's tile padding.
- **PyTorch Reference**:
  ```python
  def pytorch_aten_compare(a, b, op):
      # a: torch tensor in its torch dtype; b: torch tensor or a Python number (bool / int / float)
      if isinstance(b, (bool, int, float)) and op in ("logical_and", "logical_or", "logical_xor"):
          b = torch.tensor(b)  # torch's logical ops take no number: a 0-dim tensor of it
      return getattr(torch, op)(a, b).to(torch.bfloat16)  # bool as bfloat16 1.0 / 0.0
  ```
- **Import Path**: `from ttnn.operations.aten_compare import aten_compare`
- **Function Signature**: `aten_compare(a: ttnn.Tensor, b: ttnn.Tensor | bool | int | float, *, op: str, memory_config: ttnn.MemoryConfig | None = None) -> ttnn.Tensor`
  - `op` ∈ {eq, ne, lt, le, gt, ge, logical_and, logical_or, logical_xor}.
  - Output: broadcast shape, BFLOAT16, TILE, interleaved (DRAM by default), always a new buffer, exactly one `generic_op` dispatch per call.
  - The signature is fixed by the prompt: there is no `compute_kernel_config` argument.

## Phases

> **Non-regression rule**: Every refinement must pass all tests from prior phases.
> **Drift signal**: XPASS-strict failures mean the implementer added support but forgot to update SUPPORTED. The implementer fixes by updating SUPPORTED.
> **Checkbox protocol**: Implementer marks `[x]` when the refinement is complete and all tests pass, `[~]` when real work landed but at least one named axis value is deferred (treated as completed by the queue, surfaced as partial), `[ ]` only when nothing usable was produced.
> **Refinement ID + follow-up naming (mandatory — the runner parses this)**: Primary refinements are `Refinement N` (e.g. `Refinement 1`, `Refinement 2`). When you ship `[~]` partial and file the sharper follow-up the partial-tick protocol requires, name it by appending a lowercase letter to the parent's number: `Refinement 1b`, `Refinement 1c`, … (never `Refinement 1.5`, `Refinement 1 (follow-up)`, or a fresh number). Order follow-ups immediately after their parent so the queue runs them before later refinements — a partial's remaining-blocker follow-up must be picked next, not leapfrogged. The runner's parser matches exactly `Refinement \d+[a-z]?`; any other shape is invisible to the queue and silently skipped.

> **Queue rationale (verifier).** No `LOOSE_CASES` entry carries an `attention:` perf flag, so the perf targets are
> free-selected from the prompt's Performance section (`eval/prompts/aten_compare.txt`). Only cells of more than 32 tiles
> count (`eval/prompts/perf_rules.txt`).
>
> - **Perf 1 (Refinement 3)** takes the headline target: the top-k / top-p warpers, (1, 151936) float32, 4748 tiles,
>   172.8 µs stock vs a ≤ 30 µs target. Its full contract is op `lt` / `le`, dtype float32, promotion none, a_bcast
>   none, b_bcast scalar / number, output operand_shape, alignment non_aligned.
> - **Refinements 1 and 2** exist to land that contract. R1 lands the broadcast kinds and partial tiles; R2 lands the
>   32-bit holders and numbers.
> - **R1 before R2** is hardest-first: the dataflow reshaping comes before the dtype axis that extends it.
> - **Refinement 4** completes the `op` and `promotion` axes and is the last generality refinement. After it the queue
>   is all perf.
> - **SUPPORTED stays a rectangle** (prompt): every new axis value must work with every value already supported.

### [x] Phase 0 — Core Implementation

- **SUPPORTED op**: eq, ne, lt, le, gt, ge
- **SUPPORTED dtype**: bfloat16 (both operands BFLOAT16)
- **SUPPORTED promotion**: none
- **SUPPORTED layout**: TILE
- **SUPPORTED shape-derived axes**: a_bcast = b_bcast = none (one shape, leading ones aside); output = operand_shape; alignment = tile_aligned
- **Cores**: full grid. S1 contiguous output-tile runs, `split_work_to_cores(..., row_wise=True)`, 110 cores on p150b. Regime `tile_stream`.
- **Blocking**: `BLOCK_TILES_MAX = 2`, `CB_DEPTH = 4`, `READ_AHEAD_BLOCKS = 3` (trid read-ahead), `MIN_TILES_PER_CORE = 1`. All are measured on device and single-source host knobs.
- **Compute config**: not user-exposed. The bf16 holder runs `fp32_dest_acc_en = False`, because UInt16-held bf16 bits need a 16-bit DEST (probed). The custom `CompareBits` chain element works on 16-bit sign-magnitude keys.
- **Golden baseline**: 4 / 46 items pass (3 P0 LOOSE_CASES + `test_special_values[bfloat16-compare]`) and 41 are `xfail_expected`; loud categories are all 0.
  - `test_invalid_call_raises_value_error` passes its body but is failed by the eval runner's L1-capture hook. This is a harness defect (`verification_report.md`, Harness findings #1).
- **Precision**: bit-exact on 4 shapes × 6 ops. Perf: 384 tiles 8.7 µs (floor 4.6–5.3 µs); 4096 tiles 62.1 µs (≈ 405 GB/s, DRAM-bound).

### [x] Refinement 1 — Broadcast operands, outer outputs and partial tiles

**Goal**: add the broadcast kinds, outer outputs and partial tiles to SUPPORTED, all in-kernel inside the built `tile_stream` regime:

- **SUPPORTED changes**: `batch`, `row`, `col`, `scalar` to `SUPPORTED["a_bcast"]` and `SUPPORTED["b_bcast"]`; `outer` to `SUPPORTED["output"]`; `non_aligned` to `SUPPORTED["alignment"]`.
- **Design reference**: `op_design.md`, TARGET growth R2 + R3, and the Block schedule / Dataflow tables.
- **Per-operand tile index map**:
  - leading-dim strides, with 0 for broadcast dims;
  - `op_Ht > 1 ? ht : 0` and `op_Wt > 1 ? wt : 0`;
  - passed as per-core RT args and stepped with counters, not per-tile div/mod;
  - walk order as a CT variant.
- **`expand_bcast_block`**: reads only the valid row / col faces / element of a row / col / scalar tile and replicates it in L1.
- **Compute**: pins a resident broadcast page (`WaitPolicy::Upfront`, `PopPolicy::None`, `InputTileMapping::Scalar`) and pops it when its run ends. Reader and compute compute run lengths identically.
- **Writer**: `zero_padding_block` zeroes each edge output tile's padding from a one-page `cb_zero_fill`.
- **Reader**: valid-row reads on bottom-edge tiles.
- **Rank 1**: `(W,)` counts as `(1, W)`.
- **Either operand may broadcast**: `outer` is a row tile of one operand against a col tile of the other.
- **Cells moved from xfail to pass (8)**, all bfloat16:
  - `(2,8,64,128) ge (1,8,64,128)` none/batch
  - `(1,16,128,128) lt (1,1,1,128)` none/row
  - `(1,16,128,128) eq (1,16,128,1)` none/col (rowmax)
  - `(1,) le (1,128,3072)` scalar/none
  - `(1,1,1,128) le (1,1,128,1)` row/col outer
  - `(3,50,200) ne (3,50,1)` none/col non_aligned
  - `(1,1,15,1) ge (1,1,1,46)` col/row outer non_aligned
  - `(1,1,1024) lt (1,1,1024)` none/none non_aligned

**Implementation skill**: /memory-layouts, /interleaved-parallel

**Verifier notes**:
- **Skill scope.**
  - Layout stays TILE. `/memory-layouts` applies for its non-aligned rule: zero the output padding in-kernel, and never let operand padding reach the output. The golden suite poisons every operand's padding so that `op(poison)` is true.
  - `/interleaved-parallel` applies to the per-core RT wiring of the new index maps. Phase 0's full-grid S1 split (`row_wise=True`) must be carried, never dropped to fewer cores.
- **Anchor for Refinement 3.** R1 supplies `scalar` and `non_aligned` for the warper contract.
- **Build the performant path**, because Refinement 3 starts from it:
  - Read only the valid rows of bottom-edge tiles. A 1-row output then reads row 0 of each tile, not the whole tile; this is what keeps the warpers at 0.58 MiB read instead of 18.55 MiB.
  - Keep a broadcast page resident across its run. Never re-read or re-expand it per output tile; the ledger budget is ≤ `num_cores` × one tile's valid bytes of duplication per broadcast operand.
  - Keep one barrier per block (the broadcast pieces share the block's barrier) and one writer flush per block.
  - Issue zero-fill copies with the block, with no extra barrier.
- **Ordering.** Hardest first: R2 then extends this dataflow to 4-byte holders. Write the expansion / piece byte math against the operand holder's element size (a CT arg) from the start, not as 2-byte literals. That way R2 only adds holders.
- **NoC alignment.** On Blackhole, a DRAM read needs `l1 % 64 == dram % 64` (`.claude/references/noc-alignment-in-tt-metal.md:43`), and L1→L1 copies need equal offsets mod 16. Pieces must land at their own offset in the CB page. Violations corrupt silently, so run the R1 cells once under `--dev` (watcher NoC sanitizer).
- **Prompt rules (MUST).**
  - No broadcast operand is materialized to the output shape in DRAM.
  - Zeros in every partial output tile's padding.
  - One dispatch per call.
  - No `ttnn.to_layout` / `ttnn.fill_implicit_tile_padding` / `ttnn.to_memory_config` wrapper. The padding handling is native in the writer.
- **Partial tick.** If the outer (row × col) walk does not land in this pass, ship `[~]` and file `Refinement 1b` immediately after this entry. `scalar` and `non_aligned` are not deferrable: Refinement 3 needs them.
- **Ledger.** `cb_zero_fill` becomes a live row. Move it into the live table of `l1_ledger.md`.

**Done when**: the 8 cells pass; Phase 0 cells, `test_aten_compare.py` and `test_aten_compare_blocking.py` still pass; `verify_supported` reports `supported_fail = xpass_drift = xfail_wrong_mode = 0`; and edge-tile tests cover both a single-core and a multi-core split.

### [x] Refinement 2 — float32 and int32 comparisons, and Python numbers

**Goal**: add the two 32-bit holders and Python numbers, each with every broadcast kind, output and alignment from Refinement 1 (rectangle):

- **SUPPORTED changes**: `float32`, `int32` to `SUPPORTED["dtype"]`; `number` to `SUPPORTED["b_bcast"]`.
- **Holders**:
  - CB pages are Float32 / Int32, with `UnpackToDestFp32` for those CBs.
  - `fp32_dest_acc_en = True` for the 32-bit holders only. The bf16 holder keeps its UInt16 / 16-bit-DEST path.
  - `CompareBits` float32 variant: integer load of the raw pattern, `key = sign ? −mag : mag`.
  - `CompareBits` int32 variant: signed order and XOR equality.
- **Numbers**:
  - A `CompareNumber` element (UnaryOp base, runtime bits + `number_class`); no `cb_b_tiles` is allocated, and the dispatch is `generic_op([a, out])`.
  - Host conversion follows `op_design.md` "Number conversion": float32 rounded once, bfloat16 through float32, int exactly, with `number_class ∈ {in_range, above_all, below_all}` for ints past int32's range.
  - The number is an RT arg, so a second call with a different number must hit the program cache.
- **Items moved from xfail to pass (18)**:
  - LOOSE, bfloat16 number:
    - `(1,128,3072) gt 0`
    - `(2,3,64,512) lt 1.001`
    - `(1,1,128,128) bool == False`
  - LOOSE, float32:
    - top-k `(1,151936) lt (1,1)`
    - top-p `(1,151936) le 0.050000000000000044`
    - `(2,3,64,512) ge`
  - LOOSE, int32:
    - causal mask prefill `(1,1,1,1024) le (1,1,128,1)`
    - decode `(1,1,1,1024) le (1,1,1,1)`
    - `(2,3,64,512) lt`
    - `(1,) eq 0`
  - Numerics items:
    - `test_special_values[float32-compare]`
    - `test_numbers_converted_as_torch[bfloat16-not_held]`, `[bfloat16-specials]`, `[float32-not_held]`, `[float32-specials]`
    - `test_int32_extremes[tensors]`, `[numbers]`, `[int64_past_int32]`

**Implementation skill**: /numeric-formats-metal

**Verifier notes**:
- **Skill scope.** Apply the skill's dtype / CB-format / `UnpackToDestFp32` / DEST-width parts. Do **not** expose `compute_kernel_config`: the signature is fixed by the prompt and it is not a TARGET axis. Keep the per-holder tables (`HOLDER_CB_FORMAT`, `HOLDER_FP32_DEST`, `HOLDER_CODE`) as the single source. Nothing goes to EXCLUSIONS: there is no bf8b.
- **Prompt MUSTs.**
  - float32 is never read through the 19-bit source registers (`1 + 2^-23` must stay above 1.0).
  - int32 is never read through float32 (`16777217 != 16777216`).
  - A number is never a CB, never a DRAM tensor, and never a define or CT arg.
- **32-bit keys overflow.** Phase 0's 16-bit keys are overflow-free (±0x7FFF), but float32 keys span ±0x7FFFFFFF and int32 covers its full range, so a plain `kx − ky` sign test is wrong. Use the overflow-safe sequence (`ckernel_sfpu_binary_comp.h:191-221`) or the sign-magnitude SFPGT/SFPLE path (`op_design.md` API Mapping).
- **DEST capacity.** fp32 DEST halves DEST capacity. The chain clamps `block_size × lanes` (2 lanes); re-check the block knobs on the 32-bit holders rather than assuming the bf16 optimum.
- **Ordering.** This extends Refinement 1's reader. The row-piece / expansion byte math now runs on 4-byte elements (a row piece is 64 B), so re-run the broadcast and non-aligned cells under `--dev`.
- **Anchor.** After this refinement every knob of Refinement 3's warper contract is in SUPPORTED. The warpers will run through `tile_stream`: row-0 reads from R1, one compute pass and one whole-tile write per output tile. Measure both warpers' device-ns and record them in `changelog.md` as Refinement 3's baseline.
- Refinement 5's causal-mask shape (int32, row/col, outer) also becomes SUPPORTED here.
- **Tests.** Add a unit test that two calls with different numbers (same shapes / dtypes / op) add no program-cache entry. The prompt makes this a MUST.

**Done when**: the 18 items pass; everything from Phase 0 and Refinement 1 is still green; the program-cache test passes; loud categories are 0.

### [x] Refinement 3 — Speed up the top-k / top-p warpers (row-0 gather)

**Type**: perf

**Goal**: speed up the two warper cells.

- **Target selection.** Free-selected: no LOOSE_CASES perf flag. The targets come from the prompt's Performance section.
- **Shapes**: the (1, 151936) float32 warper cells, 4748 output tiles, one valid row per tile.
  - top-k: `scores lt kth (1, 1)`.
  - top-p: `cumprobs le 0.050000000000000044`.
- **Targets**:
  - **≤ 30 µs device each** (40,500 cycles at 1350 MHz).
  - Row-0 floor: 20.2–23.2 µs. Whole-tile floor: 57.0–65.4 µs.
  - Stock: 172.8 µs (top-k) and 166.1 µs (top-p) as two programs; `ttnn.lt(dtype=bfloat16)` alone is 80.6 µs.
- **Where the time goes after Refinement 2.** The cells run through `tile_stream`: one compute pass per output tile for a single valid row, plus whole-tile writes.
- **Lever: build the designed-but-deferred `row1_gather` regime** (`op_design.md` Regimes / Block schedule / Dataflow).
  - The reader gathers row 0 of `GATHER_TILES` operand tiles into one working tile: 32 for 4-byte holders, 16 for 2-byte holders (NoC alignment cap).
  - Compute then runs once per `GATHER_TILES` output tiles.
  - The writer scatters result rows into a pre-zeroed `STAGING_TILES` ring and writes whole output tiles.
  - Selection is host-side, at compile time: `row1_gather if _last2(out)[0] == 1 else tile_stream`.
- **Relevant catalog patterns** (`ttnn/ttnn/operations/examples/master.md`):
  - `read_coalescing` / `split_reader`: two 64-B piece reads per tile are transaction-bound. This is the design's row-piece lamp; one contiguous `[0, face_bytes + 16 × elem)` read per tile is the alternative to measure.
  - `tile_reorder`: whole-page writes.
  - `trid_double_issue`: batch write flushes across blocks.
- **Difficulty.** This is ⭐⭐⭐ (a new regime), so it is the whole phase. No SUPPORTED change.

**Done when**:
- Measured device-ns improves on both warper shapes toward the ≤ 30 µs target.
- SOL / measured / gap, plus per-call time in a replayed trace, are recorded in `changelog.md`.
- The golden suite is green.
- Regime-pinned tests per the design exist: an `out_H == 1` and an `out_H > 1` case for each of bfloat16 / float32 / int32, each on a single-core and a multi-core split.
- No regression across the config-spanning guard set: one representative per regime × holder × operand kind × alignment.

**Outcome**: `row1_gather` is built, and its DRAM traffic is split across both NoCs (1/3 of the output pages written on NoC0, half the row-0 pieces read on NoC1, `DM_DYNAMIC_NOC`; live knobs `GATHER_NOC0_WRITE_SHARE` / `GATHER_NOC1_READ_SHARE`). Device time went from 47.8 → 34.6–34.9 µs (top-k) and 42.3 → 35.3–36.0 µs (top-p); trace per call went from 49.0 → 36.0 and 45.9 → 36.5 µs (SOL 20.2–23.2 µs; target ≤ 30 µs not reached). Guard set unchanged within noise. The op is now data-movement bound at the DRAM channels' NoC endpoints (compute + sync is 3–5 µs). Whole-tile writes are NoC-route bound (≈ 26.5 µs alone even when split), and the 9,496 64-B row-0 reads are request-count bound (≈ 14 µs alone, split); both share the same endpoints, so the full op sits near 35 µs. Working-tile size, staging depth / batch, read-ahead, same-bank write bursts and coalesced 1088-B reads were measured and are flat or worse. Next: route a share of reads / writes through each channel's third NoC endpoint (unused by workers per the `dram_views` in `blackhole_140_arch.yaml`), or pick the NoC per (core, bank) by route length instead of a fixed share. Not done because both need DRAM endpoint coordinates outside the TensorAccessor (fragile across harvesting), and no Blackhole route model (NPE CLI / tt-npe) is available here to predict the win.

### [x] Refinement 4 — Logical ops and mixed-dtype promotion

**Goal**: add the logical ops and mixed-dtype promotion, both as `compare_block` element variants inside the one program:

- **SUPPORTED changes**: `logical_and`, `logical_or`, `logical_xor` to `SUPPORTED["op"]`; `mixed` to `SUPPORTED["promotion"]`.
- **`LogicalBits` element**: reads `truth(x)` on bits per holder, then applies and / or / xor.
  - float: `mag != 0`, so NaN, ±inf and subnormals are true and ±0 is false.
  - int32: `x != 0`, so −2³¹ is true.
  - A number's truth comes from its host-converted bits.
- **Mixed promotion**: a conversion element runs on the converting operand's DEST slot before `CompareBits`.
  - bfloat16 → float32: exact (`bits << 16`).
  - int32 → float32: round to nearest even.
  - int32 → bfloat16: through float32, two RNE roundings.
  - Logical ops read each operand's truth in its own holder, with no conversion.
- **Items moved from xfail to pass (15)**:
  - LOOSE, logical ops:
    - `(1,1,128,1024) & (1,1,1,1024)` bool
    - `(1,1,1,1) & (1,1,128,1024)` bool
    - `(1,1,15,15) & (2,1,1,15)` bool, outer
    - `(1,) | (1,)` bool
    - `(1,128,1024) logical_xor` float32
  - LOOSE, mixed:
    - `(1,128,1024) bf16 lt (1,128,1) f32`
    - `(1,128,1024) int32 eq f32`
    - `(1,1,128,1024) bool | (1,1,1,1024) int64`
  - Numerics items:
    - `test_special_values[bfloat16-logical]`, `[float32-logical]`, `[bfloat16_vs_float32-compare]`
    - `test_numbers_converted_as_torch[bfloat16-logical]`, `[int32-float_numbers]`
    - `test_int32_extremes[logical]`, `[vs_float32]`

**Implementation skill**: /numeric-formats-metal

**Verifier notes**:
- **Hard part first: the DEST-width conflict.** The bf16 holder's UInt16 path needs a 16-bit DEST: Phase 0's probe found that a UInt16 tile copied into a 32-bit DEST leaves datums only in rows 0–7 of face 0. float32 / int32 need a 32-bit DEST with `UnpackToDestFp32`. A bf16 × float32 call needs both in one chain.
  - Probe a bf16-under-fp32-DEST load path before writing the conversion element, e.g. `UnpackToDestFp32` on the UInt16 CB (straight to DEST, bypassing srcA) and check datum placement.
  - Use a Float16_b label for the bf16 operand only if a probe shows it keeps subnormals and −0. The prompt measured the unpacker flushing subnormals and canonicalizing −0 on that path for `aten_where`.
  - Never add a second dispatch (typecast) — one program per call.
- **Order inside the refinement.** Mixed is the hard half; the logical ops are a cheap element variant. Land mixed first.
- **Rectangle.** Both new values must work with every dtype, broadcast kind, number and alignment already supported, **including Refinement 3's `row1_gather` regime**. Check one logical and one mixed call with `out_H == 1`; the gather is element-agnostic, but verify it.
- **Two CB formats in one chain.** These reconfigure the unpacker per tile. That is accepted, since compute is not the bound. Confirm the chain's reconfig fold handles UInt16 and Float32 operands together.
- **Skill scope.** `/numeric-formats-metal` applies to the mixed-format CB / DEST configuration. The logical-op element has no skill.

**Done when**: the 15 items pass; all earlier cells and items are still green; loud categories are 0. At that point every TARGET value is in SUPPORTED.

**Outcome**: all 15 items pass, and every TARGET value is in SUPPORTED. A mixed program runs a 32-bit DEST and keeps its bf16 operand a UInt16 CB: probed, its datum is the DEST word's low half, so `word << 16` is the exact widening; Float16_b flushes subnormals and turns NaN into inf. The conversions and the logical truth are per-operand load kinds inside `CompareBits` / `CompareNumber`. Bit-exact across every mixed pair, broadcast kind, number and both regimes (`test_aten_compare_logical_mixed.py`, 168); clean under `--dev`.

### [x] Refinement 5 — Speed up HF's causal mask at prefill

**Type**: perf

**Goal**: speed up the causal-mask cell.

- **Target selection.** Free-selected from the prompt's Performance section; it is a gated target.
- **Shape**: `kv_idx (1,1,1,1024) le q_idx (1,1,128,1)`, int32 (int64 held in int32), row / col outer, 128 output tiles.
  - The data is 0.39 MiB, with a floor of 0.80–0.92 µs, so the program's fixed cost dominates.
- **Targets**:
  - **≤ 2.2 µs device** (2970 cycles), the time of a `ttnn.clone` of the output.
  - Also report per-call time in a replayed trace (clone: 5.30 µs).
  - Stock is 12.35 µs as two programs.
- **Levers**: several ⭐/⭐⭐ levers fit in one phase (`ttnn/ttnn/operations/examples/master.md`).
  - **Size the grid to the work.** Turn the `MIN_TILES_PER_CORE` knob (the design's grid-synchronization lamp; catalog `width_split`).
  - **Make each core's row and col tiles resident across its run**: one expansion per distinct broadcast tile per core.
  - **Hoist the compute chain's init / reconfig out of the per-block loop** (`InitReconfigOwner::Caller`; catalog `compute_block_size`, "second lever").
  - **Use `bank_stagger`.**
- **Secondary shape (report only, no gate).** Also measure the mask & key-padding `logical_and`, `(1,1,128,1024) & (1,1,1,1024)` bool (128 tiles; stock 4.38 µs), which shares the regime.
- No SUPPORTED change.

**Done when**:
- Measured device-ns improves on the causal-mask shape toward ≤ 2.2 µs; the trace per-call time is recorded.
- The golden suite is green.
- No regression across the config-spanning guard set: one representative per regime × holder × operand kind × alignment, plus the 4096-tile same-shape cell.

**Outcome**: the causal mask (int32) went from 7.03 to 3.65 µs device and from 8.58 to 5.72 µs per call in a replayed trace. That is below a stock clone of the output (≈ 6.0 µs per call, 2.15 µs device); the ≤ 2.2 µs device target is not reached. Same-session A/B against Refinement 4's kernels: the bf16 twin went 6.44 → 3.75 µs and the mask & key-padding `logical_and` 4.13 → 3.24 µs (stock 4.38). The other broadcast cells also improved (col 256 tiles −30 %, row −11 %, f32 / bf16 × f32 col −29 / −36 %), and the guard set is otherwise within the ±4 % run-to-run band. Levers, all live host knobs:
- **Broadcast in the compute's load** (`BCAST_IN_COMPUTE`, library `UnaryBcast`). The reader reads only the source bytes; the L1 expansion was ~2.4 µs of the reader path (col RISC-V fill 1.6 µs).
- **Grid sized for broadcast cells** (`MIN_TILES_PER_CORE_BCAST = 2`: 64 cores, so each of the 4 col pages' DRAM banks serves 16 cores instead of 27).
- **Two pipelined blocks per short run** (`MIN_BLOCKS_PER_CORE = 2`).
- **The library's int32 subtract-fold** for 32-bit ordered compares (15 → 12 SFPU instructions per row pair).
- **Both-NoC split of resident source reads** (`RESIDENT_NOC1_READ_SHARE`): parked at (0, 1). It wins at 110 cores (int32 4.62 → 4.04 µs) but is within noise at 64, where DM_DYNAMIC_NOC's ~0.1–0.2 µs later start cancels it.
- **`bank_stagger`**: not applicable. Each core's row pages already start on different banks, and the hot spot is 4 fixed col pages.
- **Init hoist**: not available. `InitReconfigOwner::Caller` needs a uniform math MOP, and the two loads differ per tile.

Bottleneck now (ablations at 64 cores): the sync-only floor is 1.12 µs, 0.57 µs of it launch spread. Data movement alone is 2.56 µs; compute alone is 2.36 µs (≈ 0.5 µs per tile: SFPU 0.32, broadcast loads + pack + sync the rest). They overlap only partly, because every tile needs the col page, whose 2 KiB read is the reader's long pole. Next: keep the resident col operand in DEST across the core's run, so only the row load and the compare repeat per tile (needs a chain variant that skips a slot's reload); multicast each col page to its run's cores (`bcast_operand_mcast`); fold the SFPU store's shift + and. Not done here: each is a ⭐⭐⭐ restructure (a new chain lifecycle or a semaphore scheme), past this refinement's ⭐/⭐⭐ levers.

### [x] Refinement 6 — Short same-shape streams: pipeline fill and per-core fixed cost

**Type**: perf

**Goal**: speed up the already-supported short same-shape bfloat16 compares.

- **Headroom today**:
  - `(1,128,3072) gt` (384 tiles) measures 8.7–9.3 µs against a 4.6–5.3 µs DRAM floor (stock 8.82 µs).
  - `(64,4096)` (256 tiles) measures 5.3–5.7 µs against a 3.1–3.5 µs floor.
  - `(2,3,64,512)` (192 tiles) measures 4.8–4.9 µs against a 2.3–2.6 µs floor.
  - With 2–4 tiles per core, per-core fill/drain and DRAM latency dominate: the Phase-0 ablation found the DM-only variant alone takes 7.3 µs at 384 tiles.
  - The 4096-tile case is DRAM-bound (≈ 405 GB/s), so it is guard-only.
- **Levers to co-tune** (several ⭐/⭐⭐, `master.md`):
  - `bank_stagger` (1.04–1.07× measured at one block per core).
  - Write batching: flush every k blocks (the write twin of `trid_double_issue`).
  - The `BLOCK_TILES_MAX = 1` / `CB_DEPTH = 5` / `READ_AHEAD_BLOCKS = 4` knob point: Phase 0 measured it up to 5% faster on 128–256 tiles and within noise elsewhere.
  - The compute-init hoist, if Refinement 5 did not already land it.
- **Rules.** Block size stays whole tiles, and the trade-off is block size and buffer depth against L1. No SUPPORTED change.

**Done when**:
- Measured device-ns improves on the 384-tile cell (and on the 192/256-tile ones) beyond the 2–3% noise band.
- The golden suite is green.
- No regression across the config-spanning guard set: one representative per regime × holder × operand kind × alignment, including the 4096-tile DRAM-bound cell and Refinement 3's warpers.

**Outcome**: same-session A/B against Refinement 5's knobs (device kernel ns, bf16 `gt`):
- **Targets**: 384 tiles 9.05–9.28 → 6.03–6.23 µs (DRAM floor 4.6–5.3 µs); 256 tiles 5.39–5.40 → 4.70 µs; 192 tiles 4.46–4.47 → 3.86–3.93 µs.
- **Other stream-only cells**: the 384-tile float32 cell 14.9–15.1 → 10.2–10.4 µs and the 384-tile number cell 5.4–5.5 → 4.0 µs. The 4096-tile cells are 2–4 % faster, and every other guard cell is within the ±4 % band (warpers, causal mask, broadcast cells).
- **Levers, all live host knobs**:
  - **`bank_stagger` as a cyclic split** of walk_linear cells (`LINEAR_SPLIT_CYCLIC`; the contiguous 4-tile runs read only banks 0-3 or 4-7): 384 tiles 9.0–9.5 → 7.2–7.4 µs.
  - **The BT1 / D5 / RA4 knob point**, gated to stream-only programs (`STREAM_*`): 256 tiles −6 %.
  - **Both-NoC reads 1/2 + writes 1/3**, gated to burst programs whose runs fit the read-ahead window (`STREAM_NOC1_READ_SHARE`, `STREAM_NOC0_WRITE_SHARE`): 384 tiles 7.73 → 5.93 µs, 256 tiles 5.09 → 4.66 µs, 192 tiles 4.13 → 3.83 µs. In steady streams it costs 7 %, hence the gate.
  - **Write batching** (`WRITE_FLUSH_BLOCKS`): parked at 1, within noise at 2 and 4.
- **Compute-init hoist**: unavailable. The library rejects `InitReconfigOwner::Caller` for two `CopyTile` loads, and compute-only time does not depend on the chain-call count.
- **Bottleneck now**: 384 tiles is data-movement bound (≈ 470 GB/s above a 1.07 µs all-stubbed floor). 192 and 256 tiles are bound by the per-core tail, the last tile's compute (SFPU ≈ 0.43 of ≈ 0.62 µs per tile; `no_sfpu` −0.65 µs) plus the last write.
- **Next**: a cheaper bf16 `CompareBits`, now 22 SFPU instructions per row. Hoist the INF key out of the replay, use a branch-free sign-magnitude key, and fold the store's shift + and. Not done here: rewriting a bit-exact SFPU element is outside this refinement's ⭐/⭐⭐ levers.
