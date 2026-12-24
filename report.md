# Blackhole LLK Optimization Report — `matmul` (Math HiFi & Unpack AB)

- **Branch:** `ndivnic/llk-bh-matmul-opts`
- **Base commit:** `12b92d233edb` (`[Cleanup] LLK test helpers: remove TT_METAL_TTSIM branches ttsim no longer needs (#71128) (#71181)`)
- **Architecture / Silicon:** Blackhole (`p150b`, `/dev/tenstorrent/1`)
- **Measurement methodology:** 3×3 interleaved A/B repeats across 5 code-alignment positions (`+0`, `+4`, `+20`, `+36`, `+52` bytes), paired hardware performance counters (`--dump-perf-counters`), large-block bystanders (`4×2 k=32`, `8×1 k=32`), ELF `PT_LOAD` scope checks, and silicon golden functional tests with asserts enabled.
- **Agreed hardware floors:** `16.0 cy/tile-MAC` (LoFi FPU), `32.0 cy/tile-MAC` (HiFi2 FPU & `Float32` UNPACK).
- **Stacking & composition note:**
  - Each commit below was independently validated on Blackhole silicon against base.
  - Commit 3 (`H06`) is composed cleanly on top of Commit 2 (`H01`) in `llk_unpack_AB_matmul.h`, preserving 100% of `H01`'s 2-instruction `CFGSHIFTMASK` MOP advance, `SCRATCH_SEC0` `WRCFG` hoist, and `direct_unpack` bypass while replacing the per-iteration `wait_for_next_context` / `_llk_unpack_configure_addresses_` / `sync::semaphore::post` block with `H06`'s branchless `cfg_ptr` MMIO writes and non-aliasing inline-asm `sw zero` semaphore post.
  - Combined stacked-head silicon measurements have not yet been re-run on the final stacked tip.

---

## Commit Summary

| # | Commit | Optimization | Target | Headline Verified Result (`L1_TO_L1 TILE_LOOP`) |
|---|---|---|---|---|
| 1 | `e4283684e9f9` | `[LLK][BH] In llk_math_matmul.h fold HiFi release into MVMUL and use Dest CR auto-increment` (`H02`) | `HiFi` math (`llk_math_matmul.h`) | **5.05% fewer cycles** on `2×2 k=32 HiFi2` (`34.63 → 32.88 cy/tMAC`, **97.3%** of `32 cy` FPU floor) |
| 2 | `2f3522d702a9` | `[LLK][BH] Matmul unpack: 2-insn CFGSHIFTMASK advance and hoisted loop invariants` (`H01`) | Matmul unpack (`llk_unpack_AB_matmul.h`) | **15.92% fewer cycles** on `1×1 k=32` (`42.16 → 35.45`; `Float32` **90.2%** of `32 cy` floor); **10.80% fewer** on `2×2 k=32` (10/12 FASTER) |
| 3 | `54bc5e84f96f` | `[LLK][BH] H06-unpack-matmul-wrcfg-pipelined: pipelined 2-context non-aliasing MMIO unpack` (`H06`) | Matmul unpack (`llk_unpack_AB_matmul.h`) | **12.32% fewer cycles** on `2×2 k=32 LoFi` (`20.42 → 17.91`, **89.3%** of `16 cy` floor); **3.72% – 12.32% fewer** across 8/12 configs |

---

## Commit 1 — `e4283684e9f9`: Fold HiFi source release into `MVMUL` and use Dest CR auto-increment (`H02`)

### Proposed PR Title
`[LLK][BH] Fold HiFi release into MVMUL and use Dest CR auto-increment in llk_math_matmul.h`

### Mechanism
In `tt_metal/tt-llk/tt_llk_blackhole/llk_lib/llk_math_matmul.h`:
1. Folds the trailing HiFi source release directly into the final `MVMUL` (`AddrMod3` / `SourceRelease`) instead of emitting a separate release instruction.
2. Uses Dest CR auto-increment (`AddrMod5` `dest.cr=1`, `AddrMod3` `dest.incr=64, cr=1`, `replay_buf_len=15`) across linear multi-K blocks, reducing config/addressing overhead on `TRISC1`.

### File Modified (`1 file, +88 / -18`)
- `tt_metal/tt-llk/tt_llk_blackhole/llk_lib/llk_math_matmul.h`

### Verified Silicon A/B Results
- **Target `Float16_b → Float16_b`, `dest_acc=Yes`, `HiFi2`, `2×2 k=32`:**
  - `L1_TO_L1 TILE_LOOP`: `34.63 → 32.88 cy/tile-MAC` (**5.05% fewer cycles than base** at all 5 positions; reaches **97.3%** of the `32.0 cy` HiFi2 FPU hardware floor).
  - `L1_TO_L1 KERNEL`: **5.04% fewer cycles than base** at all 5 positions.
- **All 11 other primary configs:** `WITHIN` (`0 SLOWER`).
- **Isolate trade disclosure:** `MATH_ISOLATE` `LoFi` shows up to `26.77% more cycles than base` on `1×1 k=1`, while whole-kernel `L1_TO_L1 TILE_LOOP` and `KERNEL` have zero regressions across all 12 configs and gain `5.05%` on the HiFi target (PASS under F-SETUP-NET item 10).
- **Paired counters (`2×2 k=32 HiFi2`):** `L1_TO_L1_fpu_utilization_pct` rose `92.35% → 97.26%`; `math_instrn_avail_t1_pct` `96.76% → 98.86%`; `cfg_instrn_avail_t1_pct` dropped `2.91% → 0.78%`.
- **Functional & gates:** **43/43** golden `HiFi` functional tests passed (`HiFi2`/`HiFi3`/`HiFi4`, `reuse_a`/`!reuse_a`, tiny/partial tiles, `dest_sync=Half/Full`, transpose, `test_matmul_custom.py`) + **22/22** baseline golden tests passed; `precommit` PASS.

---

## Commit 2 — `2f3522d702a9`: 2-insn `CFGSHIFTMASK` MOP advance, `SCRATCH_SEC0` hoist, and `direct_unpack` (`H01`)

### Proposed PR Title
`[LLK][BH][MATMUL][PERF] use CFGSHIFTMASK address advance and hoist loop invariants in matmul unpack`

### Mechanism
In `tt_metal/tt-llk/tt_llk_blackhole/llk_lib/llk_unpack_AB_matmul.h`:
1. Replaces the multi-instruction scalar/THCON tile-address advance inside the matmul unpack replay buffer with a 2-instruction `CFGSHIFTMASK` advance.
2. Hoists `reuse_a` (`ct_dim >= rt_dim`) outside the `for (t)` loop, strength-reduces tile address stepping, and writes `SCRATCH_SEC0` (`TILE_SIZE_A` or `KT_DIM * TILE_SIZE_B`) once per `_llk_unpack_AB_matmul_` call before the loop (remaining fully safe across `reconfig_data_format`, `in1_column_stride`, and interleaved `tilize`/`untilize` ops).
3. Adds a `direct_unpack` fast path (`ct_dim == 1 && !partial_face && kernel_broadcast == 0`) that issues `MatmulUnpackA::tile` / `MatmulUnpackB::tile` directly without running MOP replay.

### File Modified (`1 file, +146 / -60`)
- `tt_metal/tt-llk/tt_llk_blackhole/llk_lib/llk_unpack_AB_matmul.h`

### Verified Silicon A/B Results (`perf_matmul`, 12 Primary + 2 Large-Block Bystanders)
- **Primary `L1_TO_L1 TILE_LOOP` (10 FASTER, 1 placement, 1 WITHIN, 0 SLOWER):**
  - `Float16_b→Bfp8_b 1×1 k=32 LoFi`: `42.16 → 35.45 cy/tMAC` (**15.92% fewer cycles**, `KERNEL` **15.79% fewer**).
  - `Float16_b→Float16_b 1×1 k=32 LoFi` & `Float32→Float32 1×1 k=32 LoFi`: **15.91% fewer cycles** (`Float32` reaches **90.2%** of `32.0 cy` UNPACK floor).
  - `1×1 k=32 HiFi2`: **15.71% fewer cycles**.
  - `2×2 k=32 LoFi`: `20.42 → 18.22 cy/tMAC` (**10.80% fewer cycles**).
  - `1×1 k=4 LoFi`: **10.16% fewer cycles**; `2×2 k=4 LoFi`: **8.93% fewer cycles**; `2×2 k=1 LoFi`: **2.97% fewer**; `4×2 k=1 Bfp8_b`: **2.49% fewer**.
- **`UNPACK_ISOLATE TILE_LOOP`:** **9.24% – 38.47% fewer cycles than base** (`16.55 → 10.19 cy/tMAC` on `4×2 k=1`).
- **Setup trade disclosure:** `L1_TO_L1 INIT` uses `0.18% – 0.63% more cycles than base` (`+2..+7` raw cycles at p0, `0` at p4/p20/p36/p52; PASS under F-SETUP-NET).
- **Large-block bystanders:** `4×2 k=32 LoFi` (`+0.004%`, `WITHIN`) and `8×1 k=32 LoFi` (`+0.021%`, `WITHIN`), **0 regressions**.
- **Paired counters:** `L1_TO_L1_thcon_idle_wait_t0_pct` dropped `11.77% → 0.00%` (`1×1 k=32 LoFi`), `24.46% → 1.37%` (`2×2 k=32 LoFi`), `16.86% → 0.43%` (`4×2 k=1 Bfp8_b`).
- **Functional & gates:** **22/22** silicon golden tests passed (`Float16_b`/`Float32`/`Bfp8_b`, `LoFi..HiFi4`, transpose, partial faces, `in1_column_stride`, `!reuse_a` `kt_dim > 1`); `hwfree` PASS (1459 WH + 34 BH + 470 BH accuracy); `clang-format` PASS.

---

## Commit 3 — `54bc5e84f96f`: Pipelined 2-context non-aliasing MMIO `cfg_ptr` + inline-asm `SEMPOST` (`H06`)

### Proposed PR Title
`[LLK][BH] Optimize matmul unpack loop with hoisted reuse branches and non-aliasing semaphore post`

### Mechanism
Composed on top of Commit 2 (`H01`) in `tt_metal/tt-llk/tt_llk_blackhole/llk_lib/llk_unpack_AB_matmul.h`:
1. Replaces `_llk_unpack_configure_addresses_` with branchless `cfg_ptr[THCON_SEC0_REG3_Base_address_ADDR32 + unp_cfg_context]` and `cfg_ptr[THCON_SEC1_REG3_Base_address_ADDR32 + unp_cfg_context]` stores (exact `+1` offset verified against `Base_cntx1_address_ADDR32`).
2. Replaces `sync::semaphore::post` with a non-aliasing `asm volatile("sw zero, %1(%0)" ...)` store to `pc_buf_base`, keeping strict ordering against the preceding volatile MMIO stores and trailing `STALLWAIT` while avoiding GCC `"memory"` clobbers and loop-carried register spills.

### File Modified (`1 file, +16 / -12` on top of Commit 2)
- `tt_metal/tt-llk/tt_llk_blackhole/llk_lib/llk_unpack_AB_matmul.h`

### Verified Silicon A/B Results (Measured Independently Against Base `12b92d233edb`)

| Config (`perf_matmul`, `dest_sync=Half`) | Role | `L1_TO_L1 TILE_LOOP` Base → Head | `TILE_LOOP` Reduction | `L1_TO_L1 KERNEL` Reduction | % of Floor |
|---|---|---:|---:|---:|---:|
| `Float16_b→Bfp8_b acc=Yes LoFi 2×2 k=32` | target | `20.42 → 17.91` | **12.32% fewer cycles** | **12.26% fewer** | **89.3%** (`16 cy`) |
| `Float16_b→Float16_b acc=No LoFi 2×2 k=32` | target | `20.42 → 17.91` | **12.32% fewer cycles** | **12.26% fewer** | **89.3%** (`16 cy`) |
| `Float16_b→Float16_b acc=No LoFi 2×2 k=4` | target | `21.51 → 18.88` | **12.20% fewer cycles** | **12.00% fewer** | **84.7%** (`16 cy`) |
| `Float16_b→Float16_b acc=No LoFi 1×1 k=4` | target | `46.37 → 44.35` | **4.37% fewer cycles** | **4.24% fewer** | 36.1% (`16 cy`) |
| `1×1 k=32` (`Float16_b`, `Bfp8_b`, `HiFi2`, `Float32`) | target | `42.16 → 40.59` | **3.72% fewer cycles** | **3.69% fewer** | 78.8% (`Float32 32 cy`) |
| `Float16_b→Float16_b acc=No LoFi 1×1 k=1` | target | `51.17 → 50.65` | 1.01% fewer (placement) | 0.91% fewer | — |
| `2×2 k=1`, `4×2 k=1`, `2×2 k=32 HiFi2` | excluded | unchanged | 0.00% – 0.08% (`WITHIN`) | 0.00% – 0.08% | — |

- **Setup trade disclosure:** `L1_TO_L1 INIT` uses `2.71% – 4.05% more cycles than base` (`+6..+9` raw cycles), fully amortized in `KERNEL` (`3.69% – 12.26% fewer cycles`; PASS under F-SETUP-NET).
- **Large-block bystanders:** `4×2 k=32` (`0.00%`, `WITHIN`) and `8×1 k=32` (`+0.01%`, `< 0.002 cy/tile`, `WITHIN`), **0 regressions**.
- **Paired counters (`2×2 k=32 LoFi`):** `l1_unpacker_util_pct` rose `78.65% → 89.78%`, `fpu_utilization_pct` rose `78.27% → 89.26%`, `unpack_instrn_avail_t0_pct` rose `22.01% → 29.09%`.
- **Functional & gates:** **22/22** `test_matmul.py` + **18,928/18,928** `test_unpack_matmul.py` & `test_matmul_unpack_tilize.py` silicon golden tests passed; `hwfree` & `precommit` PASS.
