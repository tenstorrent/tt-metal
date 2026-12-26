# Blackhole LLK Optimization Report — `sfpu` (`exp`, `sigmoid`, `tanh`, `logit_softcap`, `add_rsqrt`, `clamped_silu`)

- **Branch:** `ndivnic/llk-bh-sfpu-opts`
- **Base commit:** `dd0e70fd1b22` (`Upstream test images: set mode 777 when files are written, not in a separate layer (#70197)`)
- **Architecture / Silicon:** Blackhole (`p150b`, `/dev/tenstorrent/1`)
- **Measurement methodology:** Each individual commit was verified via 3×3 interleaved A/B repeats across 5 code-alignment positions (`+0`, `+4`, `+20`, `+36`, `+52` bytes), paired hardware performance counters (`--dump-perf-counters`), ELF `PT_LOAD` scope checks (`ELFSCOPE`), and silicon golden functional tests with asserts enabled. The full 9-commit stacked tip (`40f6551ed6c4`) was then re-verified end-to-end on Blackhole silicon against base `dd0e70fd1b22` across all 16 runnable SFPU perf cells, 631 asserts-ON golden functional tests, `hwfree`, and `precommit`.
- **Floor note:** The `40/48 cy/tile` figures in `FLOORS_r1` reflect data-movement / SFPU-port transport only; real SFPU unary kernels are compute-instruction-bound inside the SFPU vector pipeline.
- **Stacking & composition note:**
  - All 9 optimization commits compose cleanly with zero interference across files and orthogonal `if constexpr` template branches:
    - Commits 1 (`H04`, BF16 `exp_21f_bf16`) and 7 (`H10`, FP32 `dest_acc=Yes` accurate `Exp`) operate on disjoint `is_fp32_dest_acc_en` paths in `ckernel_sfpu_exp.h`.
    - Commits 2 (`H06`, `approx=Yes, fast_approx=True`) and 9 (`H14`, `approx=No, fast_approx=False, fp32_dest_acc_en=True`) operate on disjoint `if constexpr` / `else if constexpr` branches of `calculate_add_rsqrt` in `ckernel_sfpu_add_rsqrt.h`.
    - Commits 4 (`H01`, BF16 `dest_acc=No`) and 5 (`H07`, FP32 `dest_acc=Yes`) operate on strictly orthogonal `if constexpr (is_fp32_dest_acc_en)` branches of `calculate_clamped_silu_gate`.
  - Earlier `KEEP` candidate `H05-clamped-silu-gate-fp32-schedule` (`992e6252056c`, `-1.67%` `1852.62 → 1821.62 cy/tile`) targeted the exact same `is_fp32_dest_acc_en` FP32 gate branch and is strictly superseded by Commit 5 (`H07`, `-17.11%`), so `H05` is omitted as dead code.
  - Combined stacked-head silicon verification (`40f6551ed6c4` vs `dd0e70fd1b22`) confirmed **12/12 targeted cells FASTER, 0 SLOWER, 4/4 bystander cells `+0.00%`**, and **631 passed / 105 skipped / 0 failed** asserts-ON golden functional tests (`hwfree` PASS, `precommit` PASS).

---

## Commit Summary

| # | Commit | Optimization | Target Kernel | Headline Verified Result (`L1_TO_L1 TILE_LOOP`) |
|---|---|---|---|---|
| 1 | `2e72899f7918` | `[LLK][BH] sfpu: exp_21f_bf16 trunc form with silu_exp2 split (H04-exp-bf16-trunc-form)` | `Exp` (`BF16`, `approx=No`, `dest_acc=No`) | **5.48% fewer cycles** (`583.50 → 551.50 cy/tile`), `KERNEL` **5.38% fewer** |
| 2 | `9bc8be230f7b` | `[LLK][BH] Optimize calculate_add_rsqrt approx pipeline (H06-add-rsqrt-approx-pipeline)` | `add_rsqrt` (`approx=Yes`, `dest_acc=No/Yes`) | **12.45% – 13.06% fewer cycles** (`698.50 → 611.56`, `666.53 → 579.50 cy/tile`) |
| 3 | `65bb38f54621` | `[LLK][BH] sfpu: clamped_silu UP and CLAMP_ONLY clamp unroll (H02-clamped-silu-up-clamp-unroll)` | `clamped_silu` (`UP` / `CLAMP_ONLY`) | **17.29% fewer cycles** (`439.62 → 363.62 cy/tile`), `PACK_ISOLATE` **18.43% fewer** |
| 4 | `0671d7e46ab0` | `[LLK][BH] Scope clamped SiLU gate to BF16 dest_acc=No with hoisted constants and ADDR_MOD_6 store` (`H01`) | `clamped_silu` (`GATE`, `dest_acc=No`) | **21.15% fewer cycles** (`1465.62 → 1155.62 cy/tile`), `KERNEL` **20.85% fewer** |
| 5 | `22ab54679d34` | `[LLK][BH] sfpu: clamped_silu gate fp32 tti schedule with fp16a constants (H07-clamped-silu-gate-fp32-tti)` | `clamped_silu` (`GATE`, `dest_acc=Yes`) | **17.11% fewer cycles** (`1852.66 → 1535.59 cy/tile`), `PACK_ISOLATE` **17.39% fewer** |
| 6 | `201f390aac97` | `[LLK][BH] sfpu: sigmoid fp32 tti 2-row lockstep with cubic newton recip (H08-sigmoid-fp32-tti)` | `Sigmoid` (`FP32`, `approx=No`, `dest_acc=Yes`) | **17.95% fewer cycles** (`1640.05 → 1345.64 cy/tile`), `KERNEL` **17.89% fewer** |
| 7 | `94114ca70886` | `[LLK][BH] sfpu: exp fp32 accurate tti 2-row lockstep interleave (H10-exp-fp32-interleave)` | `Exp` (`FP32`, `approx=No`, `dest_acc=Yes`) | **7.93% fewer cycles** (`1096.40 → 1009.45 cy/tile`), `KERNEL` **7.89% fewer** |
| 8 | `ac05180d6488` | `[LLK][BH] sfpu: tanh and logit_softcap fp32 interleaved tti 2-row zero-replay (H15-tanh-fp32-interleaved-tti-noreplay)` | `Tanh` & `logit_softcap` (`FP32`, `approx=No`, `dest_acc=Yes`) | **10.63% fewer cycles** on `Tanh` (`1559.39 → 1393.66`), **9.38% fewer** on `logit_softcap` (`1517.38 → 1375.03`) |
| 9 | `40f6551ed6c4` | `[LLK][BH] sfpu: add_rsqrt exact zero-stall tti schedule (H14-add-rsqrt-exact-tti-clean)` | `add_rsqrt` (`BF16`, `approx=No`, `dest_acc=Yes`) | **13.12% fewer cycles** (`1146.56 → 996.09 cy/tile`), `KERNEL` **12.90% fewer** |

---

## Combined Stacked-Head Silicon Verification (`40f6551ed6c4` vs `dd0e70fd1b22`)

Paired Blackhole silicon timing across all 16 runnable SFPU cells (`L1_TO_L1`, `CARD-OUTCOME FASTER cells=16 faster=12 slower=0 within=4 missing=0 best=+21.15 worst=+0.00`):

| Perf Cell | `TILE_LOOP` Base → Head (`cy/tile`) | `TILE_LOOP` Delta | `KERNEL` Base → Head (`cy`) | `KERNEL` Delta | Status |
|---|---:|---:|---:|---:|---|
| `clamped_silu` `GATE` (`BF16`, `dest_acc=No`) | `1465.62 → 1155.62` | **-21.15%** | `47578 → 37658` | **-20.85%** | FASTER (`H01`) |
| `Sigmoid` (`FP32`, `approx=No`, `dest_acc=Yes`) | `1640.05 → 1345.64` | **-17.95%** | `210601 → 172922` | **-17.89%** | FASTER (`H08`) |
| `clamped_silu` `UP` (`BF16`, `dest_acc=No`) | `439.62 → 363.62` | **-17.29%** | `14746 → 12321` | **-16.45%** | FASTER (`H02`) |
| `clamped_silu` `GATE` (`BF16`, `dest_acc=Yes`) | `1852.66 → 1535.59` | **-17.11%** | `59966 → 49824` | **-16.91%** | FASTER (`H07`) |
| `add_rsqrt` (`BF16`, `approx=No`, `dest_acc=Yes`, `addend=1e-6`) | `1146.56 → 996.09` | **-13.12%** | `37281 → 32472` | **-12.90%** | FASTER (`H14`) |
| `add_rsqrt` (`BF16`, `approx=No`, `dest_acc=Yes`, `addend=1e-5`) | `1146.56 → 996.09` | **-13.12%** | `37281 → 32472` | **-12.90%** | FASTER (`H14`) |
| `add_rsqrt` (`BF16`, `approx=Yes`, `dest_acc=Yes`) | `666.53 → 579.50` | **-13.06%** | `21920 → 19140` | **-12.68%** | FASTER (`H06`) |
| `add_rsqrt` (`BF16`, `approx=Yes`, `dest_acc=No`) | `698.50 → 611.56` | **-12.45%** | `22944 → 20162` | **-12.13%** | FASTER (`H06`) |
| `Tanh` (`FP32`, `approx=No`, `dest_acc=Yes`) | `1559.39 → 1393.66` | **-10.63%** | `200277 → 179063` | **-10.59%** | FASTER (`H15`) |
| `logit_softcap` (`FP32`, `dest_acc=Yes`, `cap=30.0`) | `1517.38 → 1375.03` | **-9.38%** | `49246 → 44696` | **-9.24%** | FASTER (`H15`) |
| `Exp` (`FP32`, `approx=No`, `dest_acc=Yes`) | `1096.40 → 1009.45` | **-7.93%** | `141018 → 129888` | **-7.89%** | FASTER (`H10`) |
| `Exp` (`BF16`, `approx=No`, `dest_acc=No`) | `583.48 → 551.48` | **-5.48%** | `38039 → 35995` | **-5.37%** | FASTER (`H04`) |
| `Exp` (`BF16`, `approx=Yes`, `dest_acc=No`) | `100.81 → 100.81` | `0.00%` | `7154 → 7154` | `0.00%` | WITHIN (bystander) |
| `Reciprocal` (`BF16`, `approx=No`, `dest_acc=Yes`) | `200.81 → 200.81` | `0.00%` | `13532 → 13532` | `0.00%` | WITHIN (bystander) |
| `Reciprocal` (`FP32`, `approx=No`, `dest_acc=Yes`) | `298.58 → 298.58` | `0.00%` | `38888 → 38888` | `0.00%` | WITHIN (bystander) |
| `add_rsqrt` (`BF16`, `approx=No`, `dest_acc=No`) | `1178.56 → 1178.56` | `0.00%` | `38306 → 38306` | `0.00%` | WITHIN (bystander) |

- **Golden functional tests on stacked tip (`40f6551ed6c4`, Blackhole silicon, asserts ON):**
  - `test_eltwise_unary_sfpu.py` (`Exp`, `Sigmoid`, `Tanh`): **299 passed, 79 skipped, 0 failed**.
  - `test_sfpu_add_rsqrt.py` + `test_sfpu_clamped_silu.py` + `test_sfpu_exp_scaled.py` + `test_sfpu_logit_softcap.py`: **332 passed, 26 skipped, 0 failed**.
  - Combined: **631 passed, 105 skipped, 0 failed**.
- **Static & repo gates (`fanout_checks.py`):** `hwfree` **PASS**, `precommit` **PASS** (`FANOUT PASS ok=2/2`).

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

---

## Commit 6 — `201f390aac97`: FP32 `Sigmoid` 2-row lockstep TTI schedule with cubic Newton reciprocal (`H08`)

### Proposed PR Title
`[LLK][BH] sfpu: sigmoid fp32 tti 2-row lockstep with cubic newton recip`

### Mechanism
Adds a hand-scheduled 2-row lockstep TTI fast path for FP32 accurate `Sigmoid` (`dest_acc=Yes`, `approx_mode=No`) in `ckernel_sfpu_sigmoid.h`, interleaving pairs of rows to hide SFPU MAD/MUL latencies and replacing the slower reciprocal sequence with a cubic Newton refinement.

### File Modified (`1 file, +132 / -9`)
- `tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_sfpu/ckernel_sfpu_sigmoid.h`

### Verified Silicon A/B Results
- **`Sigmoid` (`Float32 → Float32`, `approx_mode=No`, `dest_acc=Yes`):**
  - `L1_TO_L1 TILE_LOOP`: `1640.02 → 1345.61 cy/tile` (**17.95% fewer cycles than base** at all 5 positions).
  - `L1_TO_L1 KERNEL`: `210627 → 172928 cy` (**17.90% fewer cycles than base** at all 5 positions).
- **Scope & functional:** `ELFSCOPE OK targets=1 changed_targets=1 bystanders=5`; all 5 bystander cells `0.00%` delta. Silicon golden tests (`test_eltwise_unary_sfpu.py`, Sigmoid): **13 passed, 25 skipped, 0 failed**. `hwfree` & `precommit` PASS.

---

## Commit 7 — `94114ca70886`: FP32 accurate `Exp` 2-row lockstep interleaved TTI schedule (`H10`)

### Proposed PR Title
`[LLK][BH] sfpu: exp fp32 accurate tti 2-row lockstep interleave`

### Mechanism
Adds a 2-row lockstep interleaved TTI schedule for FP32 accurate `Exp` (`dest_acc=Yes`, `approx_mode=No`) in `ckernel_sfpu_exp.h`, keeping the BF16 `exp_21f_bf16` path from Commit 1 (`H04`) completely separate and preserving full FP32 accuracy.

### File Modified (`1 file, +123 / -48`)
- `tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_sfpu/ckernel_sfpu_exp.h`

### Verified Silicon A/B Results
- **`Exp` (`Float32 → Float32`, `approx_mode=No`, `dest_acc=Yes`):**
  - `L1_TO_L1 TILE_LOOP`: `1096.38 → 1009.44 cy/tile` (**7.93% fewer cycles than base** at all 5 positions).
  - `L1_TO_L1 KERNEL`: `141041 → 129912 cy` (**7.89% fewer cycles than base** at all 5 positions).
- **Scope & functional:** `ELFSCOPE OK targets=1 changed_targets=1 bystanders=5`; all 5 bystander cells `0.00%` delta. Silicon golden tests (`test_eltwise_unary_sfpu.py` + `test_sfpu_exp_scaled.py`): **57 passed, 5 skipped, 0 failed**. `hwfree` & `precommit` PASS.

---

## Commit 8 — `ac05180d6488`: FP32 `Tanh` and `logit_softcap` 2-row interleaved zero-replay TTI schedule (`H15`)

### Proposed PR Title
`[LLK][BH] sfpu: tanh and logit_softcap fp32 interleaved tti 2-row zero-replay`

### Mechanism
Replaces the FP32 `Tanh` inner loop with a zero-replay 2-row interleaved TTI schedule (`#pragma GCC unroll 4`) in `ckernel_sfpu_tanh.h` and wires `ckernel_sfpu_logit_softcap.h` to use the same interleaved path, eliminating SFPU pipeline bubbles and replay overhead on both kernels.

### Files Modified (`2 files, +153 / -3`)
- `tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_sfpu/ckernel_sfpu_tanh.h`
- `tt_metal/hw/ckernels/blackhole/metal/llk_api/experimental/llk_sfpu/ckernel_sfpu_logit_softcap.h`

### Verified Silicon A/B Results
- **`Tanh` (`Float32 → Float32`, `approx_mode=No`, `dest_acc=Yes`):**
  - `L1_TO_L1 TILE_LOOP`: `1559.36 → 1393.61 cy/tile` (**10.63% fewer cycles than base** at all 5 positions).
  - `L1_TO_L1 KERNEL`: `200298 → 179082 cy` (**10.59% fewer cycles than base** at all 5 positions).
- **`logit_softcap` (`Float32 → Float32`, `dest_acc=Yes`, `cap=30.0`):**
  - `L1_TO_L1 TILE_LOOP`: `1517.41 → 1375.03 cy/tile` (**9.38% fewer cycles than base** at all 5 positions).
  - `L1_TO_L1 KERNEL`: `49252 → 44693 cy` (**9.26% fewer cycles than base** at all 5 positions).
- **Scope & functional:** All 4 bystander cells `0.00%` delta. Verified on stacked tip across `test_eltwise_unary_sfpu.py` (`Tanh`) and `test_sfpu_logit_softcap.py` with 0 failures. `hwfree` & `precommit` PASS.

---

## Commit 9 — `40f6551ed6c4`: Exact `add_rsqrt` (`dest_acc=Yes`) zero-stall TTI schedule (`H14`)

### Proposed PR Title
`[LLK][BH] sfpu: add_rsqrt exact zero-stall tti schedule`

### Mechanism
Adds a zero-stall TTI schedule with pipelined stores inside the orthogonal `(!APPROXIMATION_MODE && !FAST_APPROX && fp32_dest_acc_en && INPUT_SCALE == 0x3f800000u)` branch of `calculate_add_rsqrt` (`ckernel_sfpu_add_rsqrt.h`), complementing Commit 2 (`H06`) on the exact FP32-dest path without affecting `approx=Yes` or `dest_acc=No`.

### File Modified (`1 file, +92 / -0`)
- `tt_metal/hw/ckernels/blackhole/metal/llk_api/experimental/llk_sfpu/ckernel_sfpu_add_rsqrt.h`

### Verified Silicon A/B Results
- **`add_rsqrt` (`Float16_b → Float16_b`, `approx=No`, `fast_approx=False`, `dest_acc=Yes`):**
  - `L1_TO_L1 TILE_LOOP`: `1146.53 → 996.09 cy/tile` (**13.12% fewer cycles than base** at all 5 positions, both `addend=1e-6` and `addend=1e-5`).
  - `L1_TO_L1 KERNEL`: `37289 → 32474 cy` (**12.91% fewer cycles than base** at all 5 positions).
- **Scope & functional:** `add_rsqrt` `dest_acc=No` and all other bystanders `0.00%` delta. Silicon golden tests (`test_sfpu_add_rsqrt.py`): **78 passed, 26 skipped, 0 failed**. `hwfree` & `precommit` PASS.
