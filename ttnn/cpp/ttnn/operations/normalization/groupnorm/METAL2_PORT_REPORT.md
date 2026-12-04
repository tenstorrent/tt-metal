# Metal 2.0 Port Report — normalization/groupnorm

## Outcome
**PORTED — all three factories.** Pass 1 ported `GroupNormShardedProgramFactory` (sections below up to *Pass 2*). Pass 2 ported `GroupNormMcastProgramFactory` and `GroupNormNoMcastProgramFactory` (section *Pass 2 — interleaved factories* at the end). Tests on one Wormhole n150; each pass has its own *Verification*.

## Provenance
- **Recipe docs (this port):** `9df4aa1e011 2026-11-27 docs(metal_2.0): fix-ups from an adversarial review of the trial-port fixes`
- **Audit docs (inherited):** `9df4aa1e011 2026-11-27 docs(metal_2.0): fix-ups from an adversarial review of the trial-port fixes`

## Verification
- Environment: `TTNN_CONFIG_OVERRIDES='{"validate_program_args": true}'` (checked: `True`), `TT_METAL_WATCHER=10`.
- Baseline (pre-port kernels and host): `unit_tests_ttnn --gtest_filter='*GroupNorm*'` 5/5 passed; unit pytests (`test_group_norm.py`, `test_group_norm_DRAM.py`, `test_norm_cache_second_call.py`, `test_norm_zero_divisor_guards.py`) 448 passed, 23 skipped.
- Post-port: gtests 5/5 passed; the same unit pytests 448 passed, 23 skipped (identical). Skips are Blackhole-only cases and grids larger than the n150 (8x8).
- Nightly files (`tests/ttnn/nightly/.../fused/test_group_norm.py`, `test_group_norm_DRAM.py`, `test_two_pass_group_norm.py`, `test_two_pass_group_norm_dram.py`, `operations_compute_only/fused/test_group_norm.py`): post-port only (to save the baseline time): combined with the unit set, 1344 passed, 53 skipped, 1 failed. The failure, `operations_compute_only/fused/test_group_norm.py::test_validate_dram_grid[invalid_grid_for_padded_channels]`, expects a "Requested core_grid ... is invalid" error but gets the earlier `groupnorm.cpp:322` check "Number of channels (48) must be a multiple of the tile width" (added by #66800). That check is in the op's front end, which this port does not touch, and fires before any program is built, so the test is stale on `main`, not a port regression. Not re-run against the pre-port build.
- Not covered on this machine: Blackhole (the BH-specific tests skip), grids wider than 8x8.

## TTNN ProgramFactory

### Concept realized
`ProgramSpecFactoryConcept` for `GroupNormShardedProgramFactory` (`create_program_artifacts`, `device/groupnorm_sharded_program_factory.cpp`), as the audit chose. The `program_factory_t` variant now mixes concepts (sharded on Metal 2.0, mcast / no-mcast on `ProgramDescriptor`); it builds and dispatches per factory.

### Device-op-class edits
- `device/groupnorm_device_operation.hpp`: the sharded factory struct's method changed from `create_descriptor` to `create_program_artifacts`, plus `#include "ttnn/metal_v2_artifacts.hpp"`. No other device-op change.
- Pybind entry points removed: none (the op never bound `create_descriptor`).
- Custom `compute_program_hash`: left intact at `device/groupnorm_device_operation.cpp:151` (sharded branch hashes the full tensor args; no `TensorSpec` failure on cache hits with `validate_program_args` on).

### Open items
- No relaxation candidates noticed.

## Handoff points
none — no capitulation, no out-of-op change required, no pybind surface removed.

## Successes
- **Kernel-side whitelist rule 6 / Conditional bindings pattern ("Promote a CTA gate to a define")** steered the gamma / beta / pad-correction / welford-fp32 handling: the legacy kernels gated those buffers with `if constexpr` on CTAs, which still name-looks-up `dfb::gamma` etc. Promoting to `FUSE_GAMMA` / `FUSE_BETA` / `PAD_CORRECTION` / `WELFORD_FP32_ALIAS` / `FP32_SFPU_NORMALIZER` and sending the define to every kernel that references the buffer worked first time.
- **Same-FIFO aliasing, path-dependent variant**: the legacy `rowvalid` / `mask_last` fallbacks (to `ones` / `input_mask` when no row mask) and the Welford `cb_in0_welford`-style named CTAs (base buffer when the fp32 alias is off) mapped directly onto `#ifdef`-selected handle aliases (`groupnorm_sharded_v2.cpp:135-143`, `welford_groupnorm_sharded_v2.cpp:69-92`).
- **Caution: named fields stay named / arrays**: the sender readers' NOC coordinate blocks became `noc_coord_x` / `noc_coord_y` runtime arrays; the conditionally present first/last mcast-rectangle fields became named RTAs supplied as 0 when absent (the value the kernel already held for an absent group), so the four positional-offset branches kept their structure with no new logic.
- **Caution: Porting a shared kernel, rung 1**: `generate_bcast_scalar_metal2.hpp` (beside `ttnn/cpp/ttnn/kernel/dataflow/generate_bcast_scalar.hpp`) fit the writers as-is.
- **Validate before trusting**: the recipe's `validate_program_args` instruction meant the cache-hit legality checks ran on every test; the custom hash held.

## Friction

### Gaps
1. **Mixed per-node census on one DFB.** Non-Welford `ex_global` (c_15): on sender nodes the compute kernel alone reserves/pushes and waits/pops it (a one-toucher self-loop); on receiver nodes the reader pushes and compute pops (1P+1C). The validator requires a self-looped DFB's producer set to equal its consumer set (`validation/resource/dfb.cpp`, `ValidateDFBSelfLoop`), so the faithful labelling is not expressible. Port: sender reader bound as a cosmetic PRODUCER, sender compute as CONSUMER (`groupnorm_sharded_program_factory.cpp`, `ex_global` block). Gen1 roles have no runtime effect for a non-borrowed DFB, but this breaks the recipe's "a locked kernel keeps its FIFO role" rule. The CB-endpoints table classifies per node but does not say what to do when nodes of one DFB fall into different rows. **Reviewer sign-off wanted.**
2. **Audit "conditional DFB" vs kernels that reference the token in every config.** The audit listed several CBs as dead in some configs (c_1 for TILE without gamma/beta; c_15 for non-Welford no-mcast; c_9 / c_10 on receivers). The kernels construct those `DataflowBuffer`s and name the ids in every config, and c_9 / c_15 share an allocation whose members must cover the same node set. The port keeps each DFB exactly where legacy allocated it, with role-holding bindings on kernels that do not touch it on that node, so L1 layout is unchanged. Only DFBs no kernel references in a config were left out (Welford: c_9 `ex`, c_26 `ones`; one tile of L1 for `ones`). The audit recipe could say that a dead-in-some-config CB whose token the kernel still names is kept, not made conditional.
3. **Borrowed-DFB roles are not purely cosmetic.** `Kernel` records producer / consumer sides of borrowed DFBs as tensor writes / reads (`tt_metal/impl/kernels/kernel.cpp:586-603`). With `in0` borrowed from the input, the readers (which only peek it under repack) are its PRODUCER, so that inference will say the readers write the input tensor. The recipe calls sync-free roles cosmetic.
4. **`ProgramSpec` validation of compute `unpack_modes`.** Legacy set `UnpackToDestFp32` on c_20 / c_21 whenever `welford_fp32_alias`, regardless of the intermediate format; the port does the same. If an intermediate format is bf16 with Float32 input and fp32 dest, the Gen1 validator would reject `UnpackToDest` on a 16-bit DFB. Not hit by the test set.

### Confusion
- The patterns doc says alias-group members must be "bound to the same set of kernels"; the header and validator only require the same node set (`advanced_options.hpp`, `dfb.cpp` rule 3). The port relies on the header.
- The recipe's `cb` grep expects zero hits across the op directory; with only one of three factories ported the unported factories and shared helpers (`static_cb.*_CB_size` from `groupnorm_program_utils.hpp`, `zero_whole_cb` in `groupnorm_zero_fill.hpp`) still carry `cb` names. Swept to zero in the sharded factory and its eight kernels except those two shared names.

## Open items for downstream
- **Remaining factories:** ported in pass 2 (below).
- **Shared kernel touches (this pass):** `ttnn/cpp/ttnn/kernel/dataflow/generate_bcast_scalar.hpp` — rung 1, reused the existing fork `generate_bcast_scalar_metal2.hpp`; no new file. The eight sharded kernels are bound only by this factory and were converted in place.
- **Intra-op shared helpers left unchanged (pass 1):** `groupnorm_zero_fill.hpp` was still used by the legacy mcast reader. Done in pass 2: it now uses the DFB size getter and is renamed `zero_whole_dfb`.
- **Gen1-only `constexpr` token metadata sites** (whitelist §A): `get_tile_size(dfb::ex_partial)` in both Welford sharded readers; `get_tile_size(dfb::gamma)` / `get_tile_size(dfb::beta)` in the Welford sharded writer.
- **Legacy quirks preserved (not fixed):**
  - `groupnorm_sharded_program_factory.cpp`, first/last mcast rectangle: under `reader_noc == NOC_1` the code swaps the *mid* group's start/end again instead of the first/last group's (`std::swap(mcast_start, mcast_end)`). Inert today (the reader NOC is NOC_0 on WH/BH) but wrong if NOC_1 is ever chosen.
  - The non-Welford compute kernel constructs two `DataflowBuffer` objects on one buffer when there is no row mask (`dfb_rowvalid` over `ones`, `dfb_mask_last` over `input_mask`), as legacy did.
  - Writer CTA `gamma_beta_stick_size` and RTAs `pad_scaler_bits` / `rows_valid_this_core` (Welford) are declared but unread, as legacy.
- **RTA → CRTA candidates (not converted):** writer `eps` and `pad_scaler_bits` are the same on every node.

---

# Pass 2 — interleaved factories

## Outcome
**PORTED — `GroupNormMcastProgramFactory` and `GroupNormNoMcastProgramFactory`.** Both on `ProgramSpecFactoryConcept`; no factory of this op uses `create_descriptor` any more.

## Provenance
- **Recipe docs (this port):** `9df4aa1e011 2026-11-27 docs(metal_2.0): fix-ups from an adversarial review of the trial-port fixes`
- **Audit docs (inherited):** `9df4aa1e011 2026-11-27 docs(metal_2.0): fix-ups from an adversarial review of the trial-port fixes`

## Verification
- Test set: the same set pass 1 used (no new set confirmed with the invoker; the earlier pass's set was reused as the standing rule). C++ `unit_tests_ttnn --gtest_filter='*GroupNorm*'`; pytest `tests/ttnn/unit_tests/operations/fused/{test_group_norm.py, test_group_norm_DRAM.py, test_norm_cache_second_call.py, test_norm_zero_divisor_guards.py}` and `tests/ttnn/nightly/unit_tests/operations/fused/{test_group_norm.py, test_group_norm_DRAM.py, test_two_pass_group_norm.py, test_two_pass_group_norm_dram.py}`, `tests/ttnn/nightly/unit_tests/operations_compute_only/fused/test_group_norm.py`.
- Environment: `TTNN_CONFIG_OVERRIDES='{"validate_program_args": true}'` (checked: `True`), `TT_METAL_WATCHER=10`.
- Baseline (pre-pass-2 build, commit `053a7d95b8c`): gtests 5/5 passed; pytest 1344 passed, 53 skipped, 1 failed (`operations_compute_only/fused/test_group_norm.py::test_validate_dram_grid[invalid_grid_for_padded_channels]`, the stale test pass 1 already reported).
- Post-port: gtests 5/5 passed (incl. `GroupNormNoMcastInterleaved`, `GroupNormMcastInterleaved`, `GroupNormWelfordInterleaved`); pytest 1344 passed, 53 skipped, 1 failed — identical to the baseline, and the one failure is the same stale `test_validate_dram_grid[invalid_grid_for_padded_channels]`. Skips are Blackhole-only cases and grids larger than the n150.
- Wall time was 75 min against the baseline's 17 min. Most of that is likely JIT compiling every new kernel variant on a cold cache (with Watcher on); a warm-cache timing comparison was not run, so this is not evidence either way about device performance.
- First post-port run: the no-mcast gtests failed at spec validation (`Kernel 'reader_group_1' binds semaphore 'reduce_sender' more than once`, from `collect_metadata.cpp:272`). Fixed (Friction #1) and re-run from a clean build; the numbers above are from the re-run.
- Not covered here: Blackhole, grids wider than 8x8.

## TTNN ProgramFactory
- **Concept realized:** `ProgramSpecFactoryConcept` for both, via `create_program_artifacts` (`device/groupnorm_mcast_program_factory.cpp`, `device/groupnorm_no_mcast_program_factory.cpp`).
- **Device-op-class edits:** `device/groupnorm_device_operation.hpp` — both structs' method changed to `create_program_artifacts`; the now-unused `program_descriptors.hpp` include removed. Nothing else.
- **Pybind entry points removed:** none.
- **Custom `compute_program_hash`:** left intact at `device/groupnorm_device_operation.cpp:151`. Interleaved Welford's L1-dependent replay flags still feed the key; no `TensorSpec` rejection on cache hits.
- **Open items:** no relaxation candidates noticed.

## Handoff points
none — no capitulation, no change outside the op directory, no pybind surface removed.

## Successes
- **Caution: Porting a shared kernel, rung 2.** The census found the four Welford kernels lent to `experimental/ccl/dit_fused_distributed_groupnorm`; the forks went beside the originals with the pointer comment, and the dit op builds unchanged against the legacy files. The census step also caught that the NW kernels' dit "hits" were only substring matches of the Welford names, so those convert in place.
- **Pattern: Conditional bindings via defines.** The legacy compute selected DFBs through CB-index named CTAs (`cb_in0_welford`, `cb_normalize_in_fp32`, `cb_ex_global_fp32`, `cb_ex2pe_fp32`). Promoting the two gates to `WELFORD_FP32_ALIAS` / `FP32_SFPU_NORMALIZER` with `#ifdef`-selected handle aliases matched the pass 1 shape directly.
- **Validator as backstop.** The per-node census and self-loop rules forced each DFB's roles to be worked out per config (`out0`, `reread_out`, `reread_write_out` switch between 1P+1C and compute self-loop with layout and gamma/beta); the plan's per-config table made those host conditions mechanical.

## Friction
### Gaps
1. **One semaphore under two kernel names is rejected — and the rule lives where the semaphore docs don't point.** The no-mcast legacy reader read one semaphore id under both `reduce_sender_semaphore_id` and `reduce_receiver_semaphore_id`. `validation/resource/semaphore.cpp` only rejects duplicate accessor names, so binding one `SemaphoreSpec` twice looked legal; the actual rejection is in `collection/collect_metadata.cpp:272`. Fix (kernel-side handle alias, as the error suggests): no-mcast binds only `reduce_sender` and sends a new `SINGLE_REDUCE_SEMAPHORE` define, under which the sender readers alias the receiver handle (`reader_mcast_sender_unary_gn.cpp`, `welford_reader_mcast_sender_unary_gn_metal2.cpp`). One semaphore, as legacy. The recipe / migration guide could state the rule next to the DFB "one buffer, two names" rule.
2. **A DFB spec has one size, but legacy CB indices were sized per core group.** The no-mcast factory allocated c_0, c_16, c_29, c_17, c_30, c_20, c_24, c_25, c_23, c_22 with different sizes on its two core groups. Expressed as one `DataflowBufferSpec` per group (`<name>`, `<name>_group_2`) bound under the same accessor name by that group's kernels. Legal (accessor names are per kernel), but no pattern entry covers it.
3. **Mixed census on one DFB (pass 1 #1 again).** mcast non-Welford `ex_global` / `ex2_global`: the sender compute fills and drains, the receiver reader fills. Sender reader bound as a cosmetic PRODUCER. In no-mcast no reader touches them, so they are a compute self-loop there.

### Confusion
- **Shared-kernel fork with code for its other consumer.** `welford_reader_mcast_sender_unary_gn.cpp` carries `GN_DISTRIBUTED_AG` blocks only `dit_fused_distributed_groupnorm` enables (positional CTAs / RTAs, CB ids as named CTAs, fabric). The brief said to leave them to that consumer. The fork keeps them verbatim and unconverted (with a comment saying so), because converting them would mean guessing a binding layout for an op this port cannot test, and dropping them would leave the dit porter nothing to convert. The recipe does not say which of the three is wanted; the anti-pattern greps (`TensorAccessorArgs`, `get_arg_val`) hit those blocks by design.
- **Placeholder CB-index locals.** The readers declared an unused `dfb_x_id` (c_24) and the writers an unused `dfb_in_id` (c_29). Converting them to tokens would force a binding on a kernel that never touches the buffer, so they were removed. The recipe covers unused args and dead CBs, not unused index locals for live CBs.

## Open items for downstream
- **Shared kernel touches (pass 2):**
  - `device/kernels/dataflow/welford_reader_mcast_sender_unary_gn.cpp` → created `welford_reader_mcast_sender_unary_gn_metal2.cpp`; pointer comment added.
  - `device/kernels/dataflow/welford_reader_mcast_receiver_unary_gn.cpp` → created `…_metal2.cpp`; pointer comment added.
  - `device/kernels/dataflow/welford_writer_unary_gn_rm_gb.cpp` → created `…_metal2.cpp`; pointer comment added.
  - `device/kernels/compute/welford_groupnorm.cpp` → created `welford_groupnorm_metal2.cpp`; pointer comment added.
  - Remaining unmigrated consumer of all four originals: `experimental/ccl/dit_fused_distributed_groupnorm`. When it ports, its `GN_DISTRIBUTED_AG` blocks in the sender fork need converting, and it will need the `SFPU_OP_*ACTIVATION` define path the compute fork still carries.
  - `ttnn/cpp/ttnn/kernel/dataflow/generate_bcast_scalar.hpp` — rung 1, reused `generate_bcast_scalar_metal2.hpp`.
  - The four NW kernels were converted in place (bound only by this op's interleaved factories).
- **`groupnorm_zero_fill.hpp`:** now uses `get_total_size_bytes()` (equal to the old `fifo_size` read on Gen1 DM cores) and is renamed `zero_whole_dfb`; both callers (sharded and interleaved sender readers) updated.
- **Guard added by the port:** `groupnorm_no_mcast_program_factory.cpp`, `TT_FATAL` that every core is an mcast sender (sender sets == all-core sets per group). The spec places each group's reader, writer and compute on one work unit, which needs those sets equal; legacy relied on the same fact implicitly. Holds by construction whenever no-mcast is selected.
- **Kept-allocated "dead in some config" DFBs:** out0 without gamma/beta, `in` outside non-Welford gamma+beta, `reread_write_out` under Welford with gamma or beta, no-mcast `ex` / `ex2`. Kernels name the token in every config; legacy allocated them always, so L1 is unchanged. Welford `ex` (no Welford kernel names it) is dropped; it shared `ex_global`'s allocation.
- **Unreachable paths ported without coverage:** `READER_REPACK` (both factories) and Welford `TILIZE_IN` / `UNTILIZE_OUT` (rejected by validation). Their bindings are derived (repack, `out0` under repack + row-major) but never built by the test set.
- **`unpack_modes` risk (pass 1 #4 again):** legacy sets UnpackToDestFp32 on `ex_global_fp32` / `ex2pe_fp32` whenever the Float32 Welford path is on, regardless of the intermediate format. A bf16 intermediate with Float32 input would now be rejected by the Gen1 validator instead of silently running. Not hit by the test set.
- **Not ported (outside scope):** `cb`-named identifiers and comments remain in `groupnorm_program_utils.{hpp,cpp}` (shared host helpers, also used by the dit op) and `groupnorm_device_operation.cpp` (off-limits).
- **Legacy quirks preserved:** the first/last mcast-rectangle blocks again swap the *mid* group's start/end under `NOC_1` (inert on WH/BH); the writer's `page_size` CTA and the Welford writer's last RTA are unread, as legacy.

---

# Adversarial review (after pass 2)

Read-only review of all three factories and every kernel they bind, against `fd2f1209496`. No bug that changes results on WH/BH was found, so no code changed. Checked: every named CTA/RTA value, every define against the legacy CTA it replaces, DFB sizes / formats / order, alias groups (incl. the `ex` → `ex_global` multicast address match), per-node RTAs, semaphores, compute config and unpack modes, cache-hit behaviour, the four `_metal2` forks against their originals (binding swaps only), and the dit op (still builds against the untouched originals; `zero_whole_cb` has no caller left). The recipe's citation grep and legacy-guard diff are clean; pre-commit passes on all changed files.

Items for reviewers, none acting on WH/BH today:
- **`out0` roles under `READER_REPACK` + `UNTILIZE_OUT` (interleaved).** With gamma or beta, compute both writes `out0` and untilizes from it, but it is bound PRODUCER only; the readers are bound CONSUMER yet only take its write pointer as repack scratch (`groupnorm_mcast_program_factory.cpp:915-917`, the same branch in no-mcast). The faithful labelling (compute self-loop plus the readers) fails the self-loop rule, the same gap as pass 1 #1. The path is unreachable today (see the brief), so it was left as is.
- **Nominal reader roles on borrowed buffers (sharded).** `in0` is bound PRODUCER on the readers, which only read it under repack; `out0` is bound CONSUMER on the readers, which only write it under repack. Same class as pass 1 #3.
- **Equal mcast group sizes now enforced.** `noc_coord_x` / `noc_coord_y` are declared with length `mcast_groups[0].size()` and filled per sender with `group.size()`; a group of a different size would now fail at run-args validation. Legacy read a fixed `mcast_groups[0].size()` entries, so such a case was already wrong; the grid maths makes all groups equal today.
- **Welford sharded drops `ones` (c_26).** One bf16 tile less L1, and the DFBs after it move down by that much. No Welford kernel names it (as already listed in pass 1 Gap 2); noted again because it is the one place the L1 layout differs.
- **Repack in0 / out0 sizing (sharded).** Under repack, `num_entries = aligned_size_per_bank / page_size` rounds down, so when a row is not a multiple of the L1 alignment the DFB can end up as much as one row short of the legacy CB's total. The kernels address those rows by pointer and never wrap, so behaviour is unchanged.
- **Ruled out:** Welford with a caller-supplied `negative_mask` and row-major output (the sharded `out_rm` DFB is skipped when a negative mask is present) cannot reach the factory: `groupnorm_device_operation.cpp:381` rejects `negative_mask` with `use_welford`.

---

# Rebase onto #67872 (reader fills `ex_global` on every core)

#67872 moved the group statistics hand-off so the reader is the only kernel that fills `ex_global` / `ex2_global` on every core: the sender compute now writes `ex` / `ex2`, and the sender reader copies that into its own `ex_global` and multicasts it to the receivers. `ex` / `ex2` got their own one-tile allocations (non-Welford). This removes the mixed-role problem (pass 1 Gap 1, pass 2 Gap 3).

Changes on rebase:
- **Sharded and mcast:** `ex_global` / `ex2_global` are bound reader PRODUCER, compute CONSUMER, which now matches what the kernels do. `ex` / `ex2` are separate one-tile DFBs (compute PRODUCER, reader CONSUMER), no longer aliased with the global buffers. The sender PRODUCER binding is no longer a placeholder.
- **One core per mcast group (always in no-mcast; also handled in mcast):** compute still fills and drains `ex_global` / `ex2_global` itself, so those stay a compute self-loop, and the reader must not be bound to them. The sender reader now names them only under a new `READER_FILLS_EX_GLOBAL` define, which the mcast factory sets when `num_cores_per_mcast_group > 1`. The kernel `static_assert`s that the define matches `num_mcast_cores`.
- **Also picked up from main:** #67211 (sharded negative-mask pack/unpack race), ported into the `FUSE_NEGATIVE_MASK` branch of `groupnorm_sharded_v2.cpp`.

Remaining nominal roles (no effect on WH/BH, unchanged from earlier passes): `ex` / `ex2` in no-mcast (named by both kernels, untouched at run time), and the borrowed `in0` / `out0` reader roles under repack.

Verification (WH n150, `validate_program_args` on, watcher on): gtests 5/5 passed; the pass 2 pytest set 1369 passed, 53 skipped, 1 failed (the same stale `test_validate_dram_grid[invalid_grid_for_padded_channels]`). The pass count is higher than before because main added tests (including #67211's short-shard negative-mask test).
