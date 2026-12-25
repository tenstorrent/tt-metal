# Blackhole LLK Optimization Report — `eltwise_binary` (MOP Isolate Mocks + Pipelined Full-Tile Unpack/Math + SFPLOADMACRO Binary SFPU)

- **Branch:** `ndivnic/llk-bh-eltwise-binary-opts`
- **Base commit:** `dd0e70fd1b22` (`Upstream test images: set mode 777 when files are written, not in a separate layer (#70197)`)
- **Architecture / Silicon:** Blackhole (`p150b`, `/dev/tenstorrent/1`)
- **Measurement methodology:** Paired Blackhole silicon A/B across 5 code-alignment positions (`+0`, `+4`, `+20`, `+36`, `+52` bytes; `llk-perf-gate` Stage 2 bar: `max(base spread, 1.0%)` and `> 0.1 cy/tile`, requiring agreement at every position) on `perf_eltwise_binary` and `perf_eltwise_binary_sfpu` (`L1_TO_L1 TILE_LOOP`, `L1_TO_L1 KERNEL`, `L1_TO_L1 INIT`, and `MATH_ISOLATE TILE_LOOP`), plus full asserts-ON silicon golden functional sweeps across all 5 `eltwise_binary` / `eltwise_binary_sfpu` test files (**29,587 passed, 0 failed**).
- **Agreed hardware floor:** `16.0 cy/tile` strict SPEC floor for 16-bit `dest_acc=No` (empirical Blackhole pack ceiling `~25.0 cy/tile`); `32.0 cy/tile` for `Float32`.

---

## Commit Summary

| # | Commit | Optimization | Target | Headline Verified Result (`L1_TO_L1 TILE_LOOP`, 5-Pos Stacked Tip) |
|---|---|---|---|---|
| 1 | `6b552d16f99a` | `[LLK][Perf Infra][BH] Enable MOP-based isolate mocks in perf.h on Blackhole` (`INF01`) | Perf harness `MATH_ISOLATE` on Blackhole | `0.00%` `L1_TO_L1` delta (perf infra fix); removes scalar mock bottleneck (`MATH_ISOLATE` LoFi `30.10 → 16.65 cy/tile`) |
| 2 | `596868de8611` | `[LLK][BH][ELTBIN] Pipelined full-tile unpack and math scoped to dest_acc:No on Blackhole eltwise_binary` (`H03`) | `eltwise_binary` (`dest_acc=No`) | **+19.47% – +19.57% fewer cycles** on `Float16_b` `dest_acc:No` (`37.05 → 29.84`, `37.12 → 29.86 cy/tile`); `dest_acc:Yes` ELF-identical (`+0.00%`) |
| 3 | `295afd5f37be` | `[LLK][BH][eltwise_binary] Add optimization report.md` | Initial report commit (fast-forward ancestor) | Updated on tip with full stacked validation |
| 4 | `3db9b6ab4d8` | `[LLK][BH][ELTBIN] Fix partial-face (face_r_dim < 16) handoff in dest_acc:No eltwise_binary` | Tiny tiles (`[1,32]`, `[2,32]`, `[4,32]`, `[8,32]`, `[8,16]`) | Uses per-face handoff `REPLAY` MOP for `face_r_dim < 16` matching `detail::program_eltwise_binary_mop`, fixing all tiny-tile tests (`test_eltwise_binary.py` `8,180 / 8,180 PASSED`) |
| 5 | `8a54ee52481a` | `[LLK][BH][ELTBIN] Self-contained SFPLOADMACRO fastpath for SFPU binary ADD/SUB/MUL/RSUB` (`H04`) | `ckernel_sfpu_binary.h` (`Float32` / `BF16 Default` SFPU binary) | **+13.82% fewer cycles** (`210.70 → 181.58 cy/tile` `L1_TO_L1 TILE_LOOP`, **+13.74%** `KERNEL`, **+23.90%** `MATH_ISOLATE`) across `SfpuElwadd`/`SfpuElwmul`/`SfpuElwsub` |
| 6 | `9a5126ec254` | `[LLK][BH][ELTBIN] Drain partial-face REPLAY and sync context for reuse_dest` | `llk_unpack_AB.h` partial-face `reuse_dest` handoff | Appends `STALLWAIT(STALL_CFG \| STALL_TDMA \| STALL_SYNC, UNPACK)` to partial-face `REPLAY` and gates `wait_for_next_context(2)` on a per-init flag; fixes all 38 partial-face `Elwmul` `reuse_dest` tests (`4,384 / 4,384 PASSED`) while keeping `+19.47%..+19.57%` on `32×32` |

### Stacked Headline Summary (Tip vs `dd0e70fd1b22`, 5 Code Positions: `+0 +4 +20 +36 +52`)
- **`L1_TO_L1 TILE_LOOP`:** **7/9 FASTER (`+13.82%` to `+19.57%`), 2/9 WITHIN (`+0.00%`, ELF-identical `dest_acc:Yes`), 0 SLOWER**
- **`L1_TO_L1 KERNEL`:** **7/9 FASTER (`+13.74%` to `+17.85%`), 2/9 WITHIN (`+0.00%`), 0 SLOWER**
- **`L1_TO_L1 INIT`:** **3/9 FASTER (`+2.44%`), 1 PLACEMENT (`+2.11%`), 5 WITHIN (`+0.00%`), 0 SLOWER**
- **`MATH_ISOLATE TILE_LOOP`:** **8/9 FASTER (`+23.90%` to `+56.85%`), 1 WITHIN (`+0.00%`), 0 SLOWER**
- **Silicon Golden (Asserts ON, 5 test files / 10 suites):** **29,587 PASSED, 1,294 SKIPPED, 0 FAILED**

---

## Stacked Blackhole Silicon A/B Results (Tip `9a5126ec254` vs Base `dd0e70fd1b22`, 5 Code Positions)

### 1. `L1_TO_L1 TILE_LOOP` (cy/tile) and `L1_TO_L1 KERNEL` (cy)

| Suite | Config (`formats`, `op`, `fidelity`, `dest_acc`, `grid`) | `TILE_LOOP` Base → Head | `TILE_LOOP` Δ | `KERNEL` Base → Head | `KERNEL` Δ | Per-Position `TILE_LOOP` (`+0/+4/+20/+36/+52`) | Outcome |
|---|---|---:|---:|---:|---:|---|---|
| `perf_eltwise_binary` | `Float16_b→Float16_b Elwmul HiFi2` (`No`, `8×1`) | `37.12 → 29.86` | **+19.57%** | `10282 → 8447` | **+17.85%** | `+19.58 / +19.57 / +19.57 / +19.57 / +19.57` | **FASTER (5/5)** |
| `perf_eltwise_binary` | `Float16_b→Float16_b Elwadd LoFi` (`No`, `1×8`) | `37.05 → 29.84` | **+19.47%** | `10272 → 8441` | **+17.83%** | `+19.48 / +19.47 / +19.47 / +19.47 / +19.47` | **FASTER (5/5)** |
| `perf_eltwise_binary` | `Float16_b→Float16_b Elwadd LoFi` (`No`, `8×1`) | `37.05 → 29.84` | **+19.47%** | `10272 → 8441` | **+17.83%** | `+19.48 / +19.47 / +19.47 / +19.47 / +19.47` | **FASTER (5/5)** |
| `perf_eltwise_binary` | `Float16_b→Float16_b Elwmul LoFi` (`No`, `8×1`) | `37.05 → 29.84` | **+19.47%** | `10272 → 8441` | **+17.83%** | `+19.48 / +19.47 / +19.47 / +19.47 / +19.47` | **FASTER (5/5)** |
| `perf_eltwise_binary` | `Float32→Float32 Elwmul HiFi2` (`Yes`, `4×1`) | `49.18 → 49.18` | `+0.00%` | `7072 → 7072` | `+0.00%` | `+0.00 / +0.00 / +0.00 / +0.00 / +0.00` | WITHIN (ELF-identical) |
| `perf_eltwise_binary` | `Float32→Float32 Elwadd LoFi` (`Yes`, `4×1`) | `48.46 → 48.46` | `+0.00%` | `6991 → 6991` | `+0.00%` | `+0.00 / +0.00 / +0.00 / +0.00 / +0.00` | WITHIN (ELF-identical) |
| `perf_eltwise_binary_sfpu` | `Float32→Float32 SfpuElwadd` (`Yes`, `4×4`) | `210.70 → 181.58` | **+13.82%** | `108494 → 93588` | **+13.74%** | `+13.82 / +13.82 / +13.81 / +13.82 / +13.82` | **FASTER (5/5)** |
| `perf_eltwise_binary_sfpu` | `Float32→Float32 SfpuElwmul` (`Yes`, `4×4`) | `210.70 → 181.58` | **+13.82%** | `108494 → 93588` | **+13.74%** | `+13.82 / +13.82 / +13.81 / +13.82 / +13.82` | **FASTER (5/5)** |
| `perf_eltwise_binary_sfpu` | `Float32→Float32 SfpuElwsub` (`Yes`, `4×4`) | `210.70 → 181.58` | **+13.82%** | `108494 → 93588` | **+13.74%** | `+13.82 / +13.82 / +13.81 / +13.82 / +13.82` | **FASTER (5/5)** |

### 2. `MATH_ISOLATE TILE_LOOP` (cy/tile) and `L1_TO_L1 INIT` (cy)

| Suite | Config | `MATH_ISOLATE` Base → Head | `MATH_ISOLATE` Δ | `L1_TO_L1 INIT` Base → Head | `INIT` Δ |
|---|---|---:|---:|---:|---:|
| `perf_eltwise_binary` | `Float16_b Elwmul HiFi2` (`No`) | `34.26 → 19.32` | **+43.60%** | `284 → 278` | `+2.11%` (PLACEMENT) |
| `perf_eltwise_binary` | `Float16_b Elwadd/Elwmul LoFi` (`No`, ×3) | `28.52 → 12.30` | **+56.85%** | `287 → 280` | **+2.44%** (FASTER) |
| `perf_eltwise_binary` | `Float32 Elwmul HiFi2` (`Yes`) | `35.33 → 35.33` | `+0.00%` | `275 → 275` | `+0.00%` |
| `perf_eltwise_binary` | `Float32 Elwadd LoFi` (`Yes`) | `30.10 → 16.65` | **+44.69%** | `275 → 275` | `+0.00%` |
| `perf_eltwise_binary_sfpu` | `Float32 SfpuElwadd/Mul/Sub` (`Yes`, ×3) | `89.11 → 67.82` | **+23.90%** | `137 → 137` | `+0.00%` |

---

## Optimization Details

### 1. `INF01` (`6b552d16f99a`) — MOP-based `MATH_ISOLATE` unpack mocks in `perf.h`
Enables `perf_mock_mop()` on `ARCH_BLACKHOLE` strictly for `RUN_TYPE == PerfRunType::MATH_ISOLATE`, emitting `TT_OP_UNPACR_NOP` producer handshakes (`SET_DVALID`, `WAIT_LIKE_UNPACR`, `UNP_ZEROSRC`) so `MATH_ISOLATE` measures true FPU/SFPU throughput rather than scalar RISC-V mock overhead. `0.00%` effect on `L1_TO_L1`.

### 2. `H03` (`596868de8611`) + Partial-Face & `reuse_dest` Fixes (`3db9b6ab4d8`, `9a5126ec254`)
Scoped strictly to `BroadcastType::NONE && !is_fp32_dest_acc_en` (`dest_acc:No`):
- **Full-tile unpack (`llk_unpack_AB.h`):** Replaces the 2-context per-tile unpack loop with a 1-context `SETDMAREG` + `WRCFG` full-tile unpack pipeline with `HI_16` fast-path skip for `face_r_dim == 16`.
- **Phase-major math (`llk_math_eltwise_binary.h`):** Aligns FPU face/tile execution with the full-tile unpack cadence, eliminating the `48.11%` math scoreboard stall on `HiFi2 Elwmul`.
- **Partial-face correctness (`face_r_dim < 16`):**
  - `3db9b6ab4d8`: Uses per-face handoff `REPLAY` MOP for `face_r_dim < 16` (with `UNPACR_NOP CLR_SRC` when `face_r_dim < MAX_FPU_ROWS`), matching `detail::program_eltwise_binary_mop`.
  - `9a5126ec254`: In `test_eltwise_binary_reuse_dest`, `_llk_unpack_A_init_` runs immediately after `_llk_unpack_AB_` and can overwrite `X_END` / `Haloize_mode` / `MOP` while the final partial-face `UNPACR` is still draining under `HiFi2/3/4 Elwmul` backpressure. Appending `TTI_STALLWAIT(STALL_CFG | STALL_TDMA | STALL_SYNC, UNPACK)` to the partial-face `REPLAY` buffer and gating `hal_lib::wait_for_next_context(2)` on a per-init flag (`sync_partial_face_replay`, false for `32×32`) fixes all 38 partial-face `reuse_dest` failures (`4,384 / 4,384 PASSED`) while keeping full-face `32×32` free of `PC_BUF` MMIO semaphore stalls (`+19.47%..+19.57%` `L1_TO_L1 TILE_LOOP`).
- **Strict scoping:** All `dest_acc:Yes` and broadcast (`BroadcastType != NONE`) paths remain `PT_LOAD`-identical (`+0.00%`).

### 3. `H04` (`8a54ee52481a`) — Self-contained `SFPLOADMACRO` Fastpath for SFPU Binary `ADD`/`SUB`/`MUL`/`RSUB`
Replaces the `sfpi::dst_reg++` loop in `tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_sfpu/ckernel_sfpu_binary.h` with a self-contained 5-instruction single-macro `SFPLOADMACRO` fastpath (`2 cy/row` in-place, `3 cy/row` out-of-place; `ADDR_MOD_6/7` fallback for `ITERATIONS < 4` or `DISABLE_SFPLOADMACRO`) for `Float32` `ADD`/`SUB`/`MUL`/`RSUB` and `BF16 Default` `ADD`/`SUB`/`RSUB`. Programming `InstructionTemplate[0]` + Macro `0/1` inline avoids any `sfpu_binary_init()` ordering hazard when kernels switch SFPU ops without re-calling `add/sub/mul/rsub_binary_tile_init()`. Delivers **`+13.82%` `L1_TO_L1 TILE_LOOP`** (`210.70 → 181.58 cy/tile`), **`+13.74%` `KERNEL`** (`108494 → 93588 cy`), and **`+23.90%` `MATH_ISOLATE`** (`89.11 → 67.82 cy/tile`) across all 5 code positions.

---

## Functional Validation (Blackhole Silicon, Asserts ON)

Executed across all 5 `eltwise_binary` and `eltwise_binary_sfpu` test files on Blackhole silicon:

| Test File | Passed | Skipped | Failed |
|---|---:|---:|---:|
| `test_eltwise_binary.py` | `8,180` | `0` | `0` |
| `test_eltwise_binary_broadcast.py` | `16,386` | `420` | `0` |
| `test_eltwise_binary_reuse_dest.py` *(re-run in full on final tip `9a5126ec254`)* | `4,384` | `0` | `0` |
| `test_eltwise_binary_sfpu.py` *(6 suites: float, mixed, bf16_rne, mul_prod, edges, shallow)* | `601` | `874` | `0` |
| `test_mul_reduce_scalar_chunked.py` | `36` | `0` | `0` |
| **Total** | **`29,587`** | **`1,294`** | **`0`** |

- Formatting verified clean (`clang-format --dry-run --Werror`) against `tt_metal/tt-llk/.clang-format` and repo `.clang-format`.
