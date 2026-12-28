# ttsim verification of the compute-kernel API ordering checker

Date: 2026-12-29

## Environment

- `ttsim` v1.18.0, Wormhole B0 (`libttsim_wh.so`) and Blackhole
  (`libttsim_bh.so`), CPU only.  The rebased tree's `tt_metal/ttsim-version`
  pin is v1.19.0; these runs use the requested v1.18.0 release assets.  No
  Tenstorrent card and no GPU work were used.
- tt-metal built locally from the rebased branch with host GCC and SFPI
  8.7.0 (`tenstorrent/sfpi:8.7.0[1171]`, GCC 16.2.0); runtime firmware
  objects were rebuilt with the same SFPI.
- SOC descriptors are the repository's `wormhole_b0_80_arch.yaml` and
  `blackhole_140_arch.yaml`, copied next to each `libttsim.so`.
- Slow dispatch (`TT_METAL_SLOW_DISPATCH_MODE=1`) and forced JIT compilation
  (`TT_METAL_FORCE_JIT_COMPILE=1`) so every kernel compile command is captured
  (`TT_METAL_LOG_KERNELS_COMPILE_COMMANDS=1`).  Blackhole runs also set
  `TT_METAL_DISABLE_SFPLOADMACRO=1` as required by ttsim.

## Clean workloads

| Arch | Example | ttsim result | Captured compute TUs | Checker findings |
| --- | --- | --- | ---: | ---: |
| Wormhole | `metal_example_add_2_integers_in_riscv` | `Success: Result is 21` | 0 | 0 |
| Wormhole | `metal_example_eltwise_binary` | `Test Passed` | 3 (UNPACK/MATH/PACK) | 0 |
| Wormhole | `metal_example_matmul_single_core` | `Metalium vs Golden -- PCC = 0.98048806`, `Test Passed` | 3 (UNPACK/MATH/PACK) | 0 |
| Blackhole | `metal_example_eltwise_binary` | `Test Passed` | 3 (UNPACK/MATH/PACK) | 0 |
| Blackhole | `metal_example_matmul_single_core` | `Metalium vs Golden -- PCC = 0.9806756`, `Test Passed` | 3 (UNPACK/MATH/PACK) | 0 |

The eltwise and matmul logs were replayed through the checker's real-compile
path (`--log`), not the synthesized `--kernel` flags.  Every run produced its
three thread units, zero checker findings, and zero coverage holes on both
architectures.  The captured SFPI commands were translated with their real
flags and parsed with the analysis prelude; the pinned SFPI 8.7.0 headers
produce known clang analysis diagnostics on SFPI's own headers, but those do
not prevent the kernel walk (the real-compile units report the same findings
as the synthesized-flag fixtures).

## Paired buggy-vs-fixed runs for every active error rule

A single-core TT-Sim v1.18.0 harness (`eltwise_binary` dataflow interface,
one 32x32 input tile pair, `TT_METAL_LLK_ASSERTS=1`) was compiled against the
rebased tree for both `libttsim_wh.so` and `libttsim_bh.so` (Blackhole also with
`TT_METAL_DISABLE_SFPLOADMACRO=1`).  For each error-severity rule in the
checker, a valid fixed kernel and a minimal buggy variant were compiled and run
on both architectures; the checker was also run on every variant.  All 22 fixed
runs completed with the checker clean.  The unmodified add kernel result hash is
`10d970bdbf8b81c8`; the SFPU result uses its own fixed hash shown below.
Hash/status results come from `/tmp/opencode/ttsim_all.json`; buggy `dst-balance`
and `cb-balance` runs timed out after 15 s because the missing synchronization
stalls the PACK thread.

| Active error rule | Arch | Buggy checker | Buggy TT-Sim | Fixed checker | Fixed TT-Sim |
| --- | --- | --- | --- | --- | --- |
| `missing-init` (omit `add_init`) | Wormhole | `missing-init` | failed (rc=1) | clean | ok `10d970bdbf8b81c8` |
| `missing-init` (omit `add_init`) | Blackhole | `missing-init` | failed (rc=1) | clean | ok `10d970bdbf8b81c8` |
| `wrong-init` (binary init then matmul init) | Wormhole | `wrong-init` | failed (rc=1) | clean | ok `10d970bdbf8b81c8` |
| `wrong-init` (binary init then matmul init) | Blackhole | `wrong-init` | failed (rc=1) | clean | ok `10d970bdbf8b81c8` |
| `init-arg-mismatch` (`add_init` then `sub_tiles`) | Wormhole | `init-arg-mismatch` | ok `10d970bdbf8b81c8` | clean | ok `10d970bdbf8b81c8` |
| `init-arg-mismatch` (`add_init` then `sub_tiles`) | Blackhole | `init-arg-mismatch` | ok `10d970bdbf8b81c8` | clean | ok `10d970bdbf8b81c8` |
| `operand-format-mismatch` (`reconfig_data_format(0,1)` vs `(1,0)`) | Wormhole | `operand-format-mismatch` | ok `10dbd9083dc271b1` | clean | ok `10dbd9083dc271b1` |
| `operand-format-mismatch` (`reconfig_data_format(0,1)` vs `(1,0)`) | Blackhole | `operand-format-mismatch` | ok `10dbd9083dc271b1` | clean | ok `10dbd9083dc271b1` |
| `missing-uninit` (omit `tilize_uninit`) | Wormhole | `missing-uninit` | ok `f18b704f6f218980` | clean | ok `f18b704f6f218980` |
| `missing-uninit` (omit `tilize_uninit`) | Blackhole | `missing-uninit` | ok `f18b704f6f218980` | clean | ok `f18b704f6f218980` |
| `deprecated-init` (deprecated init wrapper) | Wormhole | `deprecated-init` | ok `10d970bdbf8b81c8` | clean | ok `10d970bdbf8b81c8` |
| `deprecated-init` (deprecated init wrapper) | Blackhole | `deprecated-init` | ok `10d970bdbf8b81c8` | clean | ok `10d970bdbf8b81c8` |
| `deprecated-api` (`copy_dest_values(0,1)`) | Wormhole | `deprecated-api` | ok `10d970bdbf8b81c8` | clean | ok `10d970bdbf8b81c8` |
| `deprecated-api` (`copy_dest_values(0,1)`) | Blackhole | `deprecated-api` | ok `10d970bdbf8b81c8` | clean | ok `10d970bdbf8b81c8` |
| `dst-balance` (omit `tile_regs_commit`) | Wormhole | `dst-balance` | timeout (>15 s) | clean | ok `10d970bdbf8b81c8` |
| `dst-balance` (omit `tile_regs_commit`) | Blackhole | `dst-balance` | timeout (>15 s) | clean | ok `10d970bdbf8b81c8` |
| `cb-balance` (`cb_pop_front` before wait) | Wormhole | `cb-balance` | timeout (>15 s) | clean | ok `10d970bdbf8b81c8` |
| `cb-balance` (`cb_pop_front` before wait) | Blackhole | `cb-balance` | timeout (>15 s) | clean | ok `10d970bdbf8b81c8` |
| `sfpu-clobber` (`exp_tile_init`, `recip_tile_init`, `exp_tile`) | Wormhole | `sfpu-clobber` | ok, wrong hash `eff7672cc8e3cb76` | clean | ok `a1845dfd398983a2` |
| `sfpu-clobber` (`exp_tile_init`, `recip_tile_init`, `exp_tile`) | Blackhole | `sfpu-clobber` | ok, wrong hash `5215eaf35b725eb0` | clean | ok `a1845dfd398983a2` |
| `llk-assert-failed` (`LLK_ASSERT(0 == 1)`) | Wormhole | `llk-assert-failed` | failed (rc=1, assert trap) | clean | ok `10d970bdbf8b81c8` |
| `llk-assert-failed` (`LLK_ASSERT(0 == 1)`) | Blackhole | `llk-assert-failed` | failed (rc=1, assert trap) | clean | ok `10d970bdbf8b81c8` |

The `sfpu-clobber` pair is the clearest output-difference check: `exp_tile`
reads the shared programmable constants overwritten by `recip_tile_init`, so
the buggy kernel produces a different result hash than the re-initialized fixed
kernel on both architectures.  `missing-init`, `wrong-init`, and
`llk-assert-failed` fail at runtime on both; `dst-balance` and `cb-balance`
stall because the missing DST commit or premature CB pop breaks the producer/
consumer handshake.  `init-arg-mismatch` and `operand-format-mismatch` complete
with the init-seated hardware configuration in this single-tile bf16 harness
(the configuration is still rejected statically), and `missing-uninit`,
`deprecated-init`, and `deprecated-api` complete while the checker isolates the
contract violation.  The mutation-testing script additionally compiles the
six mutation classes for both architectures and checks equivalent mutants stay
clean.

## Issue #59276: transpose init/execute agreement

A ttsim kernel exercising the current compute API sequence
`compute_kernel_hw_startup` -> `transpose_init` -> `transpose_tile` ->
`pack_tile` (matching `history_59276_transpose_init.cpp`) was run on two
32x32 bfloat16 tiles on both Wheel architectures.  Output bytes matched the
mathematical 32x32 transpose in tile layout exactly on both architectures
(FNV-1a 64-bit hash `b8d3f3fdf4c4162c` for the deterministic input), with no
LLK assert or runtime error.  The checker also reports the historical
`history_59276_transpose_init.cpp` fixture clean on both architectures, while
`history_59276_unpack_a_mismatch.cpp` reproduces the old mismatch as
`init-arg-mismatch`.

## Issue #61146: tilize pack reconfiguration is Blackhole-only

A ttsim kernel exercised `compute_kernel_hw_startup` -> `tilize_init` ->
`tilize_block` -> `tilize_uninit` over two 32x32 bfloat16 tiles.  The same
kernel was run with and without `pack_reconfig_data_format(cb_out)` between
`tilize_init` and `tilize_block`.

| Arch | Variant | Output hash | Matches clean tilize golden |
| --- | --- | --- | --- |
| Wormhole | clean tilize | `2e976634cb6c39e8` | yes |
| Wormhole | + `pack_reconfig_data_format` after `tilize_init` | `2e976634cb6c39e8` | yes |
| Blackhole | clean tilize | `2e976634cb6c39e8` | yes |
| Blackhole | + `pack_reconfig_data_format` after `tilize_init` | `8a130eedee86d3ac` | no: 1,024 of 2,048 words differ (second half of every output tile) |

Wormhole's output is bit-identical with and without the pack reconfiguration,
confirming that the #61146 stale-stride hazard is Blackhole-only.  Blackhole's
reconfigured output differs in exactly faces 2 and 3 of each tile, matching the
reset of the two-face Tilize Z stride.  This corresponds to the rule-table
`compute.tilize_pack` invalidation scoped to `architectures: [blackhole]` and
the checker fixture pair.

## Injected bug

The programming example kernel was temporarily changed to comment out
`add_init(cb_in0, cb_in1)`; source was restored immediately afterwards.
Earlier verification with the same checker path showed ttsim failing with
`UnimplementedFunctionality` and the checker reporting `missing-init` for
`llk_math_eltwise_binary` (MATH) and `llk_unpack_AB` (UNPACK).  The regression
test now also covers a real captured log/compile-db replay with the analysis
prelude injected.
