# Metal 2.0 Port Report — normalization/groupnorm

## Outcome
**PORTED — `GroupNormShardedProgramFactory` only.** `GroupNormMcastProgramFactory` and `GroupNormNoMcastProgramFactory` remain on `create_descriptor` for a later pass (see Open items). Tests on one Wormhole n150: see *Verification* below.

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
- **Remaining factories:** `GroupNormMcastProgramFactory` and `GroupNormNoMcastProgramFactory` (shared kernels `reader_mcast_*_unary_gn.cpp`, `writer_unary_gn_rm_gb.cpp`, `compute/groupnorm.cpp` and their Welford variants). Four of the Welford ones are lent to `experimental/ccl/dit_fused_distributed_groupnorm` and need `_metal2` forks (rung 2); see the brief.
- **Shared kernel touches (this pass):** `ttnn/cpp/ttnn/kernel/dataflow/generate_bcast_scalar.hpp` — rung 1, reused the existing fork `generate_bcast_scalar_metal2.hpp`; no new file. The eight sharded kernels are bound only by this factory and were converted in place.
- **Intra-op shared helpers left unchanged:** `groupnorm_zero_fill.hpp` (`zero_whole_cb(uint32_t, const Noc&)`, reads `get_local_cb_interface(id).fifo_size`) is still used by the legacy mcast reader; the sharded reader passes `dfb::ex_external` through the `uint32_t` conversion. When the interleaved factories port, this helper can move to the DFB size getter.
- **Gen1-only `constexpr` token metadata sites** (whitelist §A): `get_tile_size(dfb::ex_partial)` in both Welford sharded readers; `get_tile_size(dfb::gamma)` / `get_tile_size(dfb::beta)` in the Welford sharded writer.
- **Legacy quirks preserved (not fixed):**
  - `groupnorm_sharded_program_factory.cpp`, first/last mcast rectangle: under `reader_noc == NOC_1` the code swaps the *mid* group's start/end again instead of the first/last group's (`std::swap(mcast_start, mcast_end)`). Inert today (the reader NOC is NOC_0 on WH/BH) but wrong if NOC_1 is ever chosen.
  - The non-Welford compute kernel constructs two `DataflowBuffer` objects on one buffer when there is no row mask (`dfb_rowvalid` over `ones`, `dfb_mask_last` over `input_mask`), as legacy did.
  - Writer CTA `gamma_beta_stick_size` and RTAs `pad_scaler_bits` / `rows_valid_this_core` (Welford) are declared but unread, as legacy.
- **RTA → CRTA candidates (not converted):** writer `eps` and `pad_scaler_bits` are the same on every node.
