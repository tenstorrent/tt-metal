# Blackhole LLK Optimization Report — `sfpu` (`exp`, `add_rsqrt`, `clamped_silu`)

- **Branch:** `ndivnic/llk-bh-sfpu-opts`
- **Base commit:** `dd0e70fd1b22` (`Upstream test images: set mode 777 when files are written, not in a separate layer (#70197)`)
- **Architecture / Silicon:** Blackhole (`p150b`, `/dev/tenstorrent/1`)
- **Measurement methodology:** 3×3 interleaved A/B repeats across 5 code-alignment positions (`+0`, `+4`, `+20`, `+36`, `+52` bytes), paired hardware performance counters (`--dump-perf-counters`), ELF `PT_LOAD` scope checks (`ELFSCOPE`), and silicon golden functional tests with asserts enabled.
- **Floor note:** The `40/48 cy/tile` figures in `FLOORS_r1` reflect data-movement / SFPU-port transport only; real SFPU unary kernels are compute-instruction-bound inside the SFPU vector pipeline.
- **Stacking & composition note:**
  - Each commit below was independently validated on Blackhole silicon against base and composed cleanly onto this branch.
  - Commits 4 (`H01`, BF16 `dest_acc=No`) and 5 (`H07`, FP32 `dest_acc=Yes`) operate on strictly orthogonal `if constexpr (is_fp32_dest_acc_en)` branches of `calculate_clamped_silu_gate`.
  - Earlier `KEEP` candidate `H05-clamped-silu-gate-fp32-schedule` (`992e6252056c`, `-1.67%` `1852.62 → 1821.62 cy/tile`) targeted the exact same `is_fp32_dest_acc_en` FP32 gate branch and is strictly superseded by Commit 5 (`H07`, `-17.11%`), so `H05` is omitted as dead code.
  - Combined stacked-head silicon re-run across the final tip has not yet been executed.

---

## Commit Summary

| # | Commit | Optimization | Target Kernel | Headline Verified Result (`L1_TO_L1 TILE_LOOP`) |
|---|---|---|---|---|
| 1 | `2e72899f7918` | `[LLK][BH] sfpu: exp_21f_bf16 trunc form with silu_exp2 split (H04-exp-bf16-trunc-form)` | `Exp` (`approx=No`, `dest_acc=No`) | **5.48% fewer cycles** (`583.50 → 551.50 cy/tile`), `KERNEL` **5.38% fewer** |
| 2 | `9bc8be230f7b` | `[LLK][BH] Optimize calculate_add_rsqrt approx pipeline (H06-add-rsqrt-approx-pipeline)` | `add_rsqrt` (`approx=Yes`, `dest_acc=No/Yes`) | **12.45% – 13.03% fewer cycles** (`666.50 → 579.66`, `698.66 → 611.66 cy/tile`) |
| 3 | `65bb38f54621` | `[LLK][BH] sfpu: clamped_silu UP and CLAMP_ONLY clamp unroll (H02-clamped-silu-up-clamp-unroll)` | `clamped_silu` (`UP` / `CLAMP_ONLY`) | **17.29% fewer cycles** (`439.62 → 363.62 cy/tile`), `PACK_ISOLATE` **18.43% fewer** |
| 4 | `0671d7e46ab0` | `[LLK][BH] Scope clamped SiLU gate to BF16 dest_acc=No with hoisted constants and ADDR_MOD_6 store` (`H01`) | `clamped_silu` (`GATE`, `dest_acc=No`) | **21.15% fewer cycles** (`1465.62 → 1155.62 cy/tile`), `KERNEL` **20.85% fewer** |
| 5 | `22ab54679d34` | `[LLK][BH] sfpu: clamped_silu gate fp32 tti schedule with fp16a constants (H07-clamped-silu-gate-fp32-tti)` | `clamped_silu` (`GATE`, `dest_acc=Yes`) | **17.11% fewer cycles** (`1852.62 → 1535.62 cy/tile`), `PACK_ISOLATE` **17.39% fewer** |

---

## Commit 1 — `2e72899f7918`: `exp_21f_bf16` trunc form with `silu_exp2` split (`H04`)

### Proposed PR Title
`[LLK][BH] sfpu: replace exp_21f_bf16 int32 split with silu_exp2 trunc form`

### Mechanism
Replaces the `int32` range-reduction split inside `exp_21f_bf16` (`ckernel_sfpu_exp.h`) with the shorter `silu_exp2` truncation form, eliminating 2 SFPU instructions per row (`ELFDIFF text_B = -80 B, insns = -20` on Math) while preserving full BF16 accuracy across both regular and scaled `Exp` modes.

### File Modified (`1 file, +36 / -38`)
- `tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_sfpu/ckernel_sfpu_exp.h`

### Verified Silicon A/B Results
- **`Exp` (`approx_mode=No`, `dest_acc=No`):**
  - `L1_TO_L1 TILE_LOOP`: `583.50 → 551.50 cy/tile` (**5.48% fewer cycles than base**, `-32.0 cy/tile` at all 5 positions).
  - `L1_TO_L1 KERNEL`: `38037 → 35989 cy` (**5.38% fewer cycles than base** at all 5 positions).
- **Counters:** `L1_TO_L1 math_thread_stall_pct` dropped `5.48% → 0.99%`; `any_thread_stall_pct` dropped `11.40% → 2.07%`.
- **Scope & functional:** `ELFSCOPE OK targets=2 changed_targets=1 bystanders=8`; all 9 non-target configs `0.00%` delta. Silicon golden tests: **27 passed, 2 skipped, 0 failed** (`test_eltwise_unary_sfpu.py` + `test_sfpu_exp_scaled.py`). `hwfree` & `precommit` PASS.

---

## Commit 2 — `9bc8be230f7b`: Pipelined `calculate_add_rsqrt` approx-mode SFPU loop (`H06`)

### Proposed PR Title
`[LLK][BH] Pipeline calculate_add_rsqrt approx-mode SFPU loop`

### Mechanism
Restructures the `approx_mode=Yes` (`fast_approx=True`) loop in `ckernel_sfpu_add_rsqrt.h` to pipeline SFPU vector instructions across rows, hiding SFPU arithmetic latencies and eliminating per-row overhead without affecting the exact (`approx_mode=No`) path.

### File Modified (`1 file, +172 / -24`)
- `tt_metal/hw/ckernels/blackhole/metal/llk_api/experimental/llk_sfpu/ckernel_sfpu_add_rsqrt.h`

### Verified Silicon A/B Results

| Config (`perf_sfpu_add_rsqrt`, `approx=Yes`) | `L1_TO_L1 TILE_LOOP` Base → Head | `TILE_LOOP` Reduction | `L1_TO_L1 KERNEL` Base → Head | `KERNEL` Reduction | `MATH_ISOLATE TILE_LOOP` |
|---|---:|---:|---:|---:|---:|
| `dest_acc=Yes` | `666.50 → 579.66 cy/tile` | **13.03% fewer cycles** | `21928 → 19144 cy` | **12.70% fewer cycles** | **13.21% fewer** (`653.47 → 567.12`) |
| `dest_acc=No` | `698.66 → 611.66 cy/tile` | **12.45% fewer cycles** | `22950 → 20166 cy` | **12.13% fewer cycles** | **12.55% fewer** (`685.47 → 599.44`) |

- **Counters:** `sfpu_utilization_pct` rose `84.90% → 92.41%` (`dest_acc=Yes`) and `84.19% → 91.99%` (`dest_acc=No`); `thread1_ipc_pct` rose `93.18% → 96.56%` / `92.88% → 96.37%`.
- **Scope & functional:** `ELFSCOPE OK targets=2 changed_targets=2 bystanders=8`; all 8 bystanders `0.00%` delta. Silicon golden tests (`test_sfpu_add_rsqrt.py`): **78 passed, 26 skipped, 0 failed** (`104` total). `hwfree` & `precommit` PASS.

---

## Commit 3 — `65bb38f54621`: Branchless magnitude clamp + 2-row unroll for `clamped_silu UP` and `CLAMP_ONLY` (`H02`)

### Proposed PR Title
`[LLK][BH] Optimize clamped_silu UP and CLAMP_ONLY with branchless magnitude clamp and 2-row unroll`

### Mechanism
In `calculate_clamped_up` and `calculate_clamped`:
1. Hoists `limit_f` outside the row loop.
2. Replaces two stalling `SFPSWAP` instructions (`sfpi::clamp`) with symmetric magnitude clamping (`sfpi::abs` + predicated clamp + `sfpi::copysgn(a, x)`).
3. Interleaves 2 rows per iteration (`dst_reg[0]`, `dst_reg[1]`, `dst_reg += 2`, `#pragma GCC unroll 4`, with `if constexpr (ITERATIONS % 2 != 0)` remainder), eliminating `SFPSWAP` and `SFPADD → SFPSTOCHRND` stalls and halving `TTI_INCRWC`.

### File Modified (`1 file, +80 / -18`)
- `tt_metal/hw/ckernels/blackhole/metal/llk_api/experimental/llk_sfpu/ckernel_sfpu_clamped_silu.h`

### Verified Silicon A/B Results
- **`perf_sfpu_clamped_silu` `UP` (`Float16_b → Float16_b`, `dest_acc=No`):**
  - `L1_TO_L1 TILE_LOOP`: `439.62 → 363.62 cy/tile` (**17.29% fewer cycles than base** at all 5 positions).
  - `L1_TO_L1 KERNEL`: `14740 → 12318 cy` (**16.43% fewer cycles than base** at all 5 positions).
  - `PACK_ISOLATE TILE_LOOP`: `417.66 → 340.69 cy/tile` (**18.43% fewer cycles than base**).
- **Setup trade disclosure:** `L1_TO_L1 INIT` uses `7.44% more cycles than base` (`242 → 260 cy`, `+18 cy`), amortized by `-2422 cy` (`16.43% fewer cycles`) in whole-kernel `L1_TO_L1 KERNEL` (PASS under F-SETUP-NET).
- **Counters:** `PACK_ISOLATE sfpu_utilization_pct` rose `61.0% → 84.38%` (`thread2_ipc_pct = 96.93%`); `L1_TO_L1 sfpu_utilization_pct` `61.0% → 78.61%`, `data_hazard_stall_pct = 0.0%`.
- **Scope & functional:** `ELFSCOPE OK targets=1 changed_targets=1 bystanders=9` (all 9 bystanders `0.00%` delta). Silicon golden tests (`test_sfpu_clamped_silu.py`): **96/96 passed**. `hwfree` & `precommit` PASS.

---

## Commit 4 — `0671d7e46ab0`: Hoisted constants & `ADDR_MOD_6` store for `clamped_silu GATE` BF16 `dest_acc=No` (`H01`)

### Proposed PR Title
`[LLK][BH] Optimize calculate_clamped_silu_gate BF16 dest_acc=No SFPU path`

### Mechanism
Adds a dedicated `_sfpu_clamped_silu_gate_bf16_<ALPHA_NEG>` fast path inside `if constexpr (!is_fp32_dest_acc_en)` of `calculate_clamped_silu_gate`:
1. Hoists `-|alpha| / ln(2)` and polynomial constants (`EXP_21F_C0`, `SILU_C1F`, `SILU_C2F`) outside the row loop.
2. Evaluates `clamp(x, limit) * sigmoid(alpha * clamp(x, limit))` using `_silu_exp2_` + Newton-Raphson reciprocal refinement and single-instruction `dst_reg[0].mode(ADDR_MOD_6)` store+advance.

### File Modified (`1 file, +64 / -12`)
- `tt_metal/hw/ckernels/blackhole/metal/llk_api/experimental/llk_sfpu/ckernel_sfpu_clamped_silu.h`

### Verified Silicon A/B Results
- **`perf_sfpu_clamped_silu` `GATE` (`Float16_b → Float16_b`, `dest_acc=No`):**
  - `L1_TO_L1 TILE_LOOP`: `1465.62 → 1155.62 cy/tile` (**21.15% fewer cycles than base** at all 5 positions).
  - `L1_TO_L1 KERNEL`: `47579 → 37659 cy` (**20.85% fewer cycles than base** at all 5 positions).
  - `L1_TO_L1 INIT`: `0.00%` change (zero setup cost).
- **Scope & functional:** `ELFSCOPE OK targets=1 changed_targets=1 bystanders=9` (all 9 bystanders `0.00%` delta). Silicon golden tests (`test_sfpu_clamped_silu.py`): **96/96 passed**. `hwfree` & `precommit` PASS.

---

## Commit 5 — `22ab54679d34`: Hand-scheduled TTI replay & FP16A Horner constants for `clamped_silu GATE` FP32 `dest_acc=Yes` (`H07`)

### Proposed PR Title
`[LLK][BH][SFPU][PERF] Hand-schedule FP32 clamped SiLU gate with TTI replay and FP16A Horner constants (17.1 % faster)`

### Mechanism
Replaces the compiler-emitted `is_fp32_dest_acc_en` branch of `calculate_clamped_silu_gate` with `_calculate_clamped_silu_gate_fp32_tti<ALPHA_NEG, LIMIT_BF16_EXACT, ITERATIONS>`:
1. Zero-stall 31-instruction TTI head recorded once via `load_replay_buf<Exec>` and replayed across rows (`#ifdef DISABLE_SFPLOADMACRO` fallback preserved).
2. 1-cycle `SFPLOADI_MOD0_FLOATA` / `FLOATB` Horner constants (`max_rel = 2.07e-6` over `[-ln2/2, ln2/2]`).
3. 1-instruction `SFPCAST INT32_TO_SM32` and software-pipelined preload of row `d+1` `limit` and `x` into the tail.
4. Strictly supersedes earlier `H05` (`992e6252056c`, `-1.67%`) on the same FP32 branch.

### File Modified (`1 file, +122 / -13`)
- `tt_metal/hw/ckernels/blackhole/metal/llk_api/experimental/llk_sfpu/ckernel_sfpu_clamped_silu.h`

### Verified Silicon A/B Results
- **`perf_sfpu_clamped_silu` `GATE` (`dest_acc=Yes`):**
  - `L1_TO_L1 TILE_LOOP`: `1852.62 → 1535.62 cy/tile` (**17.11% fewer cycles than base**, `-317.0 cy/tile` at all 5 positions).
  - `L1_TO_L1 KERNEL`: `59967 → 49821 cy` (**16.92% fewer cycles than base** at all 5 positions).
  - `PACK_ISOLATE TILE_LOOP`: `1829.09 → 1511.03 cy/tile` (**17.39% fewer cycles than base**); `PACK_ISOLATE KERNEL` **17.23% fewer cycles**.
- **Setup trade disclosure:** `L1_TO_L1 INIT` uses `2.00% more cycles than base` (`250 → 255 cy`, `+5 cy`), amortized by `-10146 cy` (`16.92% fewer cycles`) in whole-kernel `L1_TO_L1 KERNEL` (PASS under F-SETUP-NET).
- **Counters:** `PACK_ISOLATE sfpu_utilization_pct = 93.47%` (base `92.7%`), `thread2_ipc_pct = 95.26%`, `pack_thread_stall_pct = 0.13%`; active SFPU cycles/tile dropped from `~1717 → ~1410` (~10.4 fewer dynamic TRISC2 instructions/row).
- **Scope & functional:** `ELFSCOPE OK targets=1 changed_targets=1 bystanders=9` (all 9 bystanders `0.00%` delta). Silicon golden tests (`test_sfpu_clamped_silu.py`): **96/96 passed**. `hwfree` & `precommit` PASS.
