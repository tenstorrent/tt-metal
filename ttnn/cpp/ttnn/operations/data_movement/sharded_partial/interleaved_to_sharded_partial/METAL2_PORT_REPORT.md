# Port Report — interleaved_to_sharded_partial

## Outcome

**PORTED** — `InterleavedToShardedPartialProgramFactory` (the op's only factory) is on
`CustomProgramSpecFactoryConcept`. Build green; the op's tests give the same results before and after the
port on a Wormhole n150, with `validate_program_args` and Watcher on (see [Testing](#testing)).

## Provenance

- **Recipe docs (this port):** `2057de4d672 2026-12-03 docs(metal_2.0): add relaxation analysis for interleaved_to_sharded_partial`
- **Audit docs (inherited):** `2057de4d672 2026-12-03 docs(metal_2.0): add relaxation analysis for interleaved_to_sharded_partial`

## TTNN ProgramFactory

### Concept realized
`CustomProgramSpecFactoryConcept`, as the audit chose. `create_descriptor` is replaced by
`create_program_artifacts`; the `void` override becomes a `ProgramRunArgs`-returning one. The variant in
the device-op header is unchanged.

Override translation (legacy `program_factory.cpp:430-484`), bucket by bucket:

| legacy write | Metal 2.0 |
|---|---|
| reader RTA 0 = input address | `tensor_args[input]` |
| reader RTA 7 = `starting_idx_h`, every core of `shard_spec.grid` | reader `start_id_base`, same cores (TILE only — see Open items) |
| DRAM writer RTA 0 = output address | `tensor_args[output]` (writer's `tensor::dst`) |
| L1 output CB address | `tensor_args[output]` (the `out` DFB is `borrowed_from` output) |

Nothing else is refreshed. The DRAM writer's constant-0 `start_id_base` is not refreshed, as before.

### Device-op-class edits
- Pybind entry points removed: none (no binding referenced `create_descriptor`).
- Custom `compute_program_hash` at `device/interleaved_to_sharded_partial_op.cpp:92-123`: logic untouched;
  one comment updated after review (see Open items for downstream).
- Otherwise the diff touches only the factory `.cpp` / `.hpp`.

### Open items
- Relaxations applied per the analysis (`input`: `match_padded_shape_only` + `relax_tensor_layout_alignment`;
  `output`: `match_padded_shape_only`). All five validity checks held: no change to the op directory or the
  borrowed kernels since the audit commit `63777b7017f`, one factory, no `validate_on_program_cache_hit`.
  The three cache tests the analysis names pass with `validate_program_args` on.

## Handoff points

none — no capitulation, no boundary-rule violation, no kernel-lib gap, no pybind surface removed.

## Successes

- **Caution: Porting a shared kernel, rung 1.** All six borrowed kernels already had `_metal2` forks, and
  the already-ported `data_movement/sharded/interleaved_to_sharded` factory binds exactly the same set, so
  the named-arg sets were known up front. No kernel file is in the diff.
- **Translating `override_runtime_arguments`.** The three-bucket table (RTA value / broadcast / address →
  `TensorArgument`) mapped the legacy override directly, including the CB-address patch, which becomes the
  `output` tensor argument because the DFB borrows from it.
- **Compiler options.** `grep opt_level` on the legacy factory found nothing; the compute kernel gets an
  explicit `O3` (`program_factory.cpp:297`).
- **Relaxation analysis doc.** Gave the exact declaration and validity checks; no re-derivation needed.

## Friction

- **Gap — the RM reader fork binds its scratchpad unconditionally.** `reader_unary_stick_layout_sharded_blocks_interleaved_start_id_metal2.cpp`
  constructs `Scratchpad(scratch::scratch)` at kernel scope. Its first consumer (full `interleaved_to_sharded`)
  always allocates the scratch (`keep_l1_aligned = true`), but this op allocates it only under
  `(src DRAM && unit % dram_align) || BH || Quasar` (legacy `:171`). The port keeps that condition as the
  brief says, so on WH with an L1 input or DRAM-aligned rows the RM path would fail to JIT. The path is
  unreachable today (validate forces TILE). If the TILE restriction is ever lifted, either the fork needs an
  `#ifdef` guard or this op must always declare the scratch (which changes L1 use on WH).
- **Confusion — sibling port's DM config.** The full `interleaved_to_sharded` port passes
  `disable_dfb_implicit_sync_for_all = true` to the DM helpers; the recipe says Gen1 only, default helpers.
  This port follows the recipe (as the `sharded_to_interleaved_partial` port did).
- **Environment.** The workspace build was stale against the source (`ttnn` import failed), so a full
  rebuild was needed just to take a baseline. Worth a line in the recipe: build at the pre-port commit
  first, then take the baseline.

## Open items for downstream

- **Legacy override wrote reader RTA 7 regardless of layout.** On the RM path slot 7 is `aligned_offset`, so a
  cache hit on RM would have overwritten it with `starting_idx_h` (legacy `:463`). The RM reader has no
  `start_id_base`, so the port refreshes it on TILE only. No behaviour change today (RM unreachable); flagged
  for the owner.
- **Stale comment in the cache key (fixed in a follow-up commit).** `device/interleaved_to_sharded_partial_op.cpp:100-102`
  talked about "the scratch CB" and "TensorAccessorArgs compile-time words". The port left it alone; it was
  updated afterwards, at review, to say scratchpad, tensor binding and DFB. Comment only, no code change.
- **Dropped dead resource.** The scratch CB c_1 was allocated on the TILE path on BH/Quasar
  (legacy `:171-184`) but no TILE kernel reads it. The port declares no scratchpad there; this frees L1 on
  BH and changes nothing else.
- **Shared kernel touches** (all rung 1, reused, no file created):
  - `data_movement/sharded/device/kernels/dataflow/reader_unary_sharded_blocks_interleaved_start_id_metal2.cpp`
  - `.../dataflow/reader_unary_stick_layout_sharded_blocks_interleaved_start_id_metal2.cpp`
  - `.../dataflow/writer_unary_sharded_metal2.cpp`
  - `.../dataflow/writer_unary_sharded_blocks_start_id_metal2.cpp`
  - `.../dataflow/writer_unary_sharded_stick_layout_start_id_metal2.cpp`
  - `.../compute/eltwise_copy_metal2.cpp`

  Remaining legacy binders of the originals: `tests/tt_metal/tt_metal/data_movement/interleaved_to_sharded_hardcoded/test_interleaved_to_sharded_hardcoded.cpp`
  (the four `*_start_id` kernels). With this port and `sharded_to_interleaved_partial`, no file under
  `ttnn/cpp/ttnn/operations/` (outside `experimental/quasar/`) binds the legacy
  `data_movement/sharded/device/kernels/compute/eltwise_copy.cpp` any more; several `tests/tt_metal/` files
  bind an `eltwise_copy.cpp` and should be checked before anyone deletes it.
- **Test coverage.** Nothing exercises the RM path or the DRAM-output TILE path with a format change.

## Testing

Wormhole n150, `TTNN_CONFIG_OVERRIDES='{"validate_program_args": true}'` (confirmed `True`), `TT_METAL_WATCHER=10`.
Baseline taken on the unported code at `744c9227364` after a fresh build; same set after the port.

| test | before | after |
|---|---|---|
| `unit_tests_ttnn --gtest_filter='*InterleavedToShardedPartial*'` (DRAM output) | 1 passed | 1 passed |
| `tests/tt_eager/.../misc/test_sharded.py -k partial` | 37 passed | 37 passed |
| `tests/ttnn/.../data_movement/test_interleaved_to_sharded.py` + `test_zero_divisor_guards.py -k partial` | 11 passed | 11 passed |
| `tests/ttnn/.../matmul/test_experimental.py -k partial` | 1 passed | 1 passed |

No skips. The `test_sharded.py` set includes mixed input/output dtypes (format-change path with the compute
kernel), height/width/block sharding, and the three cache tests (`program_cache_reuse`,
`same_padded_shape_different_alignment`, `width_overpadded_input_gets_own_program`).
