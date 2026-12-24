# Blackhole LLK Optimization Report — `eltwise_binary` (Perf Mock Infra + Pipelined Full-Tile Unpack/Math)

- **Branch:** `ndivnic/llk-bh-eltwise-binary-opts`
- **Base commit:** `dd0e70fd1b22` (`Upstream test images: set mode 777 when files are written, not in a separate layer (#70197)`)
- **Architecture / Silicon:** Blackhole (`p150b`, `/dev/tenstorrent/1`)
- **Measurement methodology:** 3×3 interleaved A/B repeats across 5 code-alignment positions (`+0`, `+4`, `+20`, `+36`, `+52` bytes), paired hardware performance counters (`--dump-perf-counters`), ELF `PT_LOAD` scope checks (`ELFSCOPE`), broadcast bystander A/B, and silicon golden functional tests with asserts enabled.
- **Agreed hardware floor:** `16.0 cy/tile` strict SPEC floor for 16-bit `dest_acc=No` (empirical Blackhole pack ceiling `~25.0 cy/tile`); `32.0 cy/tile` for `Float32`.
- **Stacking note:** Both commits were independently validated on Blackhole silicon against base `dd0e70fd1b22` and cherry-picked cleanly (zero conflicts) onto this branch. Combined stacked-head silicon measurements have not yet been re-run on the final tip (note Commit 1 is a perf-test-only mock fix with `0.00%` effect on `L1_TO_L1` production kernels).

---

## Commit Summary

| # | Commit | Optimization | Target | Headline Verified Result (`L1_TO_L1 TILE_LOOP`) |
|---|---|---|---|---|
| 1 | `6b552d16f99a` | `[LLK][Perf Infra][BH] Enable MOP-based isolate mocks in perf.h on Blackhole` (`INF01`) | Perf harness `MATH_ISOLATE` on Blackhole | `0.00%` `L1_TO_L1` delta (perf infra fix); removes scalar mock bottleneck (`MATH_ISOLATE` LoFi `28.5 → 16.3 cy/tile`) |
| 2 | `596868de8611` | `[LLK][BH][ELTBIN] Pipelined full-tile unpack and math scoped to dest_acc:No on Blackhole eltwise_binary` (`H03`) | `eltwise_binary` (`dest_acc=No`) | **18.79% – 20.22% fewer cycles** on 7/8 targets (`37.05 → 29.56 cy/tile`, geomean **17.82% fewer**, `~84.6%` of `25 cy` empirical ceiling); 4/4 `dest_acc=Yes` ELF-identical |

---

## Commit 1 — `6b552d16f99a`: Enable MOP-based `MATH_ISOLATE` unpack mocks in `perf.h` on Blackhole (`INF01`)

### Proposed PR Title
`[LLK][Perf Infra][BH] Enable MOP-based MATH_ISOLATE unpack mocks in perf.h on Blackhole`

### Mechanism
Previously on Blackhole, `perf_mock_mop()` was disabled, forcing `MATH_ISOLATE` benchmarks to use a scalar RISC-V unpack mock that bottlenecked LoFi `MATH_ISOLATE` at `~28.5–30.1 cy/tile` instead of reflecting true math throughput (`~16.3 cy/tile`). This commit:
1. Enables `perf_mock_mop()` on `ARCH_BLACKHOLE` strictly for `RUN_TYPE == PerfRunType::MATH_ISOLATE`.
2. Emits `TT_OP_UNPACR_NOP` producer handshakes (`SET_DVALID`, `WAIT_LIKE_UNPACR`, `UNP_ZEROSRC`) in `llk_perf_mock::wait_op<true>` / `flip_op<true>` on Blackhole (matching PR #70310 semantics).
3. Guards Wormhole-only `_perf_math_unpack_to_dest_handshakes` with `#if defined(ARCH_WORMHOLE)` (preserving PR #64853 behavior).

### File Modified (`1 file, +67 / -17`)
- `tt_metal/tt-llk/tests/helpers/include/perf.h`

### Verified Silicon Results & Gates
- **Zero production kernel impact:** `L1_TO_L1` `TILE_LOOP` and `KERNEL`, `UNPACK_ISOLATE`, and `PACK_ISOLATE` are `0.00%` change across all 12 configs at all 5 code positions.
- **Unblocked `MATH_ISOLATE` measurement accuracy:** LoFi `MATH_ISOLATE` drops from `28.52 → 16.32 cy/tile` (`dest_acc=No`, `42.75% – 42.81%` lower mock overhead) and `30.08 → 16.65 cy/tile` (`dest_acc=Yes`, `44.61% – 44.70%` lower); HiFi2 `MATH_ISOLATE` unchanged (`0.00% – 0.01%`).
- **Silicon functional & caller verification:** `test_eltwise_unary_datacopy_after_math_isolate_mock` PASSED, `perf_eltwise_unary_sfpu` (`Float32`) PASSED, `perf_unpack_transpose` (16 `Float32` configs) PASSED, `perf_eltwise_binary_broadcast.py` (1169+ configs) PASSED, golden `test_eltwise_binary.py` (1164 configs) PASSED; `hwfree` & `precommit` PASS.

---

## Commit 2 — `596868de8611`: Pipelined full-tile unpack and phase-major math scoped to `dest_acc:No` (`H03`)

### Proposed PR Title
`[LLK][BH][ELTWISE_BINARY][PERF] pipeline full-tile unpack and phase-major math on dest_acc:No (17.8 % faster, 42 -> 52 % of floor)`

### Mechanism
Scoped strictly to `dest_acc:No` (and `BroadcastType == NONE`) in Blackhole `eltwise_binary`:
1. **Pipelined full-tile unpack (`llk_unpack_AB.h`):** Replaces the 2-context per-tile unpack loop with a 1-context `SETDMAREG` + `WRCFG` full-tile unpack pipeline with `HI_16` fast-path skip (selected as the clear winner after 3-variant shift-0 screening: `PIPE=1` `-8.81%`, `PIPE=2` `-18.21%`, `PIPE=3` `-20.22%`).
2. **Phase-major math (`llk_math_eltwise_binary.h`):** Aligns FPU face/tile execution with the full-tile unpack cadence, completely eliminating the `48.1%` math scoreboard stall on `HiFi2 Elwmul`.
3. **Strict scoping:** All `dest_acc:Yes` and broadcast (`BroadcastType != NONE`) paths compile the unchanged code path and remain `PT_LOAD`-identical.

### Files Modified (`11 files, +514 / -107`)
- `tt_metal/tt-llk/tt_llk_blackhole/llk_lib/llk_unpack_AB.h`
- `tt_metal/tt-llk/tt_llk_blackhole/llk_lib/llk_math_eltwise_binary.h`
- `tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_unpack_AB_api.h`
- `tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_math_binary_api.h`
- `tt_metal/hw/ckernels/blackhole/metal/llk_api/experimental/llk_math_mul_reduce_scalar_api.h`
- `tt_metal/hw/inc/api/compute/eltwise_binary.h`
- `tt_metal/tt-llk/tests/sources/eltwise_binary_test.cpp` *(test callsite propagation)*
- `tt_metal/tt-llk/tests/sources/mul_reduce_scalar_chunked_test.cpp` *(test callsite propagation)*
- `tt_metal/tt-llk/tests/sources/multiple_tiles_eltwise_test.cpp` *(test callsite propagation)*
- `tt_metal/tt-llk/tests/python_tests/fuser/blackhole/fpu/eltwise.py` *(fuser propagation)*
- `tt_metal/tt-llk/tests/python_tests/fuser/blackhole/unpacker/unpack_ab.py` *(fuser propagation)*

### Verified Blackhole Silicon A/B Results (`perf_eltwise_binary`, 3×3 Interleaved × 5 Code Positions)

| Config (`dest_acc`) | `L1_TO_L1 TILE_LOOP` Base → Head (cy/tile) | `TILE_LOOP` Reduction | `L1_TO_L1 KERNEL` Base → Head (cy) | `KERNEL` Reduction | 5-Pos Outcome |
|---|---:|---:|---:|---:|---|
| `Float16_b→Float16_b Elwadd LoFi [256, 32]` (`No`) | `37.05 → 29.56` | **20.22% fewer cycles** | `10272 → 8368` | **18.54% fewer** | FASTER (5/5) |
| `Float16_b→Float16_b Elwadd LoFi [32, 256]` (`No`) | `37.05 → 29.56` | **20.22% fewer cycles** | `10272 → 8368` | **18.54% fewer** | FASTER (5/5) |
| `Float16_b→Float16_b Elwmul LoFi [256, 32]` (`No`) | `37.05 → 29.56` | **20.21% fewer cycles** | `10272 → 8369` | **18.53% fewer** | FASTER (5/5) |
| `Float16_b→Float16_b Elwmul HiFi2 [256, 32]` (`No`) | `37.12 → 29.66` | **20.11% fewer cycles** | `10282 → 8399` | **18.31% fewer** | FASTER (5/5) |
| `Float16_b→Bfp8_b Elwmul HiFi2 [256, 32]` (`No`) | `37.14 → 30.11` | **18.94% fewer cycles** | `10286 → 8513` | **17.24% fewer** | FASTER (5/5) |
| `Bfp8_b→Bfp8_b Elwadd LoFi [256, 32]` (`No`) | `37.07 → 30.08` | **18.84% fewer cycles** | `10250 → 8477` | **17.30% fewer** | FASTER (5/5) |
| `Float16_b→Bfp8_b Elwadd LoFi [256, 32]` (`No`) | `37.07 → 30.11` | **18.79% fewer cycles** | `10276 → 8507` | **17.20% fewer** | FASTER (5/5) |
| `Bfp8_b→Float16_b Elwmul LoFi [256, 32]` (`No`) | `42.62 → 40.88` | **4.10% fewer cycles** | `11676 → 11241` | **3.69% fewer** | FASTER (5/5) |
| `Float16_b→Float32 Elwadd LoFi [128, 32]` (`Yes`) | `48.28 → 48.28` | 0.00% (ELF-identical) | `6969 → 6969` | 0.00% | WITHIN (5/5) |
| `Float32→Float16_b Elwadd LoFi [128, 32]` (`Yes`) | `38.95 → 38.95` | 0.00% (ELF-identical) | `5773 → 5773` | 0.00% | WITHIN (5/5) |
| `Float32→Float32 Elwmul HiFi2 [128, 32]` (`Yes`) | `49.18 → 49.18` | 0.00% (ELF-identical) | `7072 → 7072` | 0.00% | WITHIN (5/5) |
| `Float32→Float32 Elwadd LoFi [128, 32]` (`Yes`) | `48.46 → 48.46` | 0.00% (ELF-identical) | `6991 → 6991` | 0.00% | WITHIN (5/5) |

- **Geomean across all 8 `dest_acc=No` targets:** **17.82% fewer cycles** (`37.73 → 31.01 cy/tile`, `42.4% → 51.6%` of strict `16.0 cy` SPEC floor; top configs at `29.56 cy/tile` = **`~84.6%`** of `25.0 cy` empirical Blackhole pack ceiling), `L1_TO_L1 KERNEL` geomean **16.30% fewer cycles**, `L1_TO_L1 INIT` **1.77% – 3.07% fewer cycles**.
- **Isolates & trade disclosure:** `UNPACK_ISOLATE TILE_LOOP` **22.85% – 22.86% fewer cycles**; `MATH_ISOLATE TILE_LOOP` **43.75% – 56.94% fewer cycles**; `PACK_ISOLATE TILE_LOOP` within `0.05%`. Isolate mock setup (`MATH_ISOLATE INIT` `+4.28%..+16.95%`, `PACK_ISOLATE KERNEL` `+0.16%..+0.44%`) trades for whole-kernel `L1_TO_L1 KERNEL` `3.69% – 18.54% fewer cycles` and `L1_TO_L1 INIT` `1.77% – 3.07% fewer cycles` (PASS under F-SETUP-NET item 10).
- **Paired counters (`dest_acc=No`):** `math_scoreboard_stall_pct` dropped **`48.11% → 0.00%`** (`HiFi2 Elwmul`); `fpu_utilization_pct` rose `21.3% → 26.6%` (`LoFi`) and `42.5% → 53.1%` (`HiFi2`); `pack_utilization_pct` rose `68.8% → 87.2%`; `unpack0_busy` dropped `33.55 → 27.22 cy/tile`.
- **Scope & bystanders:** `ELFSCOPE OK targets=8 changed_targets=8 bystanders=4`; `perf_eltwise_binary_broadcast` has `0` `PT_LOAD` diffs and bit-identical timing (`37.06640625 vs 37.06640625`).
- **Functional & gates:** Silicon golden tests **19/19 passed** (`test_eltwise_binary.py`, `test_eltwise_binary_broadcast.py`, `test_mul_reduce_scalar_chunked.py`, `test_eltwise_binary_reuse_dest.py`) + **1/1 passed** (`per_tile_reconfig=True`); `hwfree` (BH+WH) & `precommit` PASS.
