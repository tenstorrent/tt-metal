# Blackhole LLK Optimization Report — `datacopy` (Unpack-to-Dest & Packer)

- **Branch:** `ndivnic/llk-bh-datacopy-opts`
- **Base commit:** `12b92d233edb` (`[Cleanup] LLK test helpers: remove TT_METAL_TTSIM branches ttsim no longer needs (#71128) (#71181)`)
- **Architecture / Silicon:** Blackhole (`p150b`, `/dev/tenstorrent/1`)
- **Measurement methodology:** 3×3 interleaved A/B repeats across 5 code-alignment positions (`+0`, `+4`, `+20`, `+36`, `+52` bytes), paired hardware performance counters (`--dump-perf-counters`), ELF `PT_LOAD` scope checks (`ELFSCOPE`), shared-caller bystander A/B, and silicon golden functional tests with asserts enabled.
- **Agreed hardware floors:** `16.0 cy/tile` strict SPEC floor for 16-bit datacopy (empirical Blackhole pack ceiling `~25.0 cy/tile`); `32.0 cy/tile` for `Float32` `unpack_to_dest`.
- **Stacking note:** Each commit below was independently verified on Blackhole silicon against base and cherry-picked cleanly (zero conflicts) into this branch in order. Combined stacked-head silicon measurements have not yet been re-run on the final stacked tip.

---

## Commit Summary

| # | Commit | Optimization | Target Configs | Headline Verified Result (`L1_TO_L1 TILE_LOOP`) |
|---|---|---|---|---|
| 1 | `f5c55650ae4c` | `[LLK][BH][DATACOPY] Unpack directly to dest full tile for 32-bit datums` (`H02`) | `Float32` `unpack_to_dest` | **1.04% fewer cycles** (`118.80 → 117.56 cy/tile`); 4× fewer `UNPACR` issues, 100% eliminated `SETDMAREG`, 30% lower `WRCFG` |
| 2 | `f6701b04f446` | `[LLK][BH] Replace TRISC1 MMIO spin-wait with Tensix semaphore handoff in unpack-to-dest` (`H06`) | `Float32` `unpack_to_dest` | **24.97% – 25.64% fewer cycles** (`118.80 → 88.35 cy/tile`, `117.12 → 87.87 cy/tile`; `27% → 36.4%` of `32 cy` floor) |
| 3 | `f6f6cabb04a0` | `[LLK][BH] Drop redundant per-tile SETADCZW and OUTPUT_ADDR clear in pack` (`H05`) | Shared packer (`llk_pack.h`) | Up to **5.74% fewer cycles** (`33.11 → 31.21 cy/tile`, 5/12 FASTER); `PACK_ISOLATE` **7.77% – 10.94% fewer cycles** |
| 4 | `8dcbe1b05200` | `[LLK][BH] Branchless normalization of Bfp8_b to Float16_b in packer config and strides` (`H07`) | `Bfp8_b → Float16_b` pack | **25.11% fewer cycles** (`44.68 → 33.45 cy/tile`; `KERNEL` **22.15% fewer cycles**); 0 bystander regressions |

---

## Commit 1 — `f5c55650ae4c`: Full-tile `UNPACR` and redundant `Zstride` removal for 32-bit `unpack_to_dest` (`H02`)

### Proposed PR Title
`[LLK][BH] Full-tile unpack-to-dest and drop redundant Z-stride writes for 32-bit datacopy`

### Mechanism
Replaces the 4 separate face-level `UNPACR` issues on 32-bit `unpack_to_dest` tiles with a single full-tile `UNPACR` and removes two redundant per-tile `Unp0Ch1.Zstride` `SETDMAREG`/`WRCFG` pairs in `set_dst_write_addr` / `unpack_to_dest_tile_done`. All other Blackhole callers (`llk_unpack_tilize.h`, `llk_unpack_A_topk_xl_copy.h`, `llk_unpack_A_top32_rm.h`, `llk_unpack_fast_tilize.h`) were audited to preserve the canonical `Zstride` invariant.

### Files Modified (`3 files`)
- `tt_metal/tt-llk/tt_llk_blackhole/llk_lib/llk_unpack_A.h`
- `tt_metal/tt-llk/tt_llk_blackhole/common/inc/cunpack_common.h`
- `tt_metal/tt-llk/tt_llk_blackhole/llk_lib/hal_lib/unpack_common.h`

### Verified Silicon A/B Results
- **`Float32 → Float32` (`unpack_to_dest=True`):** `L1_TO_L1 TILE_LOOP` `118.80 → 117.56 cy/tile` (**1.04% fewer cycles than base** at all 5 positions); `UNPACK_ISOLATE TILE_LOOP` **1.09% fewer cycles than base**.
- **`Float32 → Float16_b` (`unpack_to_dest=True`):** `L1_TO_L1 TILE_LOOP` `117.11 → 117.09 cy/tile` (WITHIN); `UNPACK_ISOLATE TILE_LOOP` **1.09% fewer cycles than base**.
- **Setup trade disclosure:** `UNPACK_ISOLATE INIT` uses `2.95% more cycles than base`, while whole-kernel `L1_TO_L1 TILE_LOOP` uses `1.04% fewer cycles than base` on `Float32 → Float32` (PASS under F-SETUP-NET).
- **Paired counters (`Float32 → Float32`, `TILE_LOOP`):**
  - `L1_TO_L1_unpack_instrn_avail_t0_pct`: `6.67% → 1.69%` (**74.72% lower**, exact 4× reduction in `UNPACR` issues).
  - `L1_TO_L1_thcon_instrn_avail_t0_pct`: `1.67% → 0.00%` (**100% eliminated** `SETDMAREG`).
  - `L1_TO_L1_cfg_instrn_avail_t0_pct`: `10.84% → 7.59%` (**30.03% lower** `WRCFG` traffic).
- **Scope & functional:** All 10 non-target configs `PT_LOAD`-identical (`0.00%` change). Silicon golden tests: **11/11 passed** (`test_eltwise_unary_datacopy`, `test_unpack_A` `16×16`/`32×32`, `test_unpack_tilize`). `hwfree` & `precommit` PASS.

---

## Commit 2 — `f6701b04f446`: Hardware Tensix semaphore handoff replacing TRISC1 MMIO spin-wait in `unpack_to_dest` (`H06`)

### Proposed PR Title
`[LLK][BH][DATACOPY][PERF] replace TRISC1 MMIO spin-wait with Tensix semaphore handoff in unpack-to-dest (25.3 % faster, 27 -> 36 % of floor)`

### Mechanism
Previously, `math_unpack_to_dest_math_ready()` stalled `TRISC1` with a scalar RISC-V MMIO poll loop (`while (semaphore_read(MATH_DONE) == 0)` + MMIO `SEMGET`) plus a redundant `STALLWAIT(STALL_SYNC, MathIdle|SfpuIdle)` in `math_unpack_to_dest_tile_ready()`. This commit:
1. Moves `MATH_DONE_SEM` (`S7`) into `hal_lib/semaphores.h` alongside `UNPACK_TO_DEST_SEM`.
2. Replaces the `TRISC1` MMIO spin-wait with hardware Tensix `SEMWAIT(STALL_UNPACK | STALL_SYNC, WhileZero, MATH_DONE)` + `SEMGET(MATH_DONE)` on Thread 0 inside `wait_for_dest_available()`.
3. Drops the redundant `STALLWAIT` in `math_unpack_to_dest_tile_ready()` (all 4 callers issue only `set_dst_write_addr` between `math_ready` and `tile_ready`).
4. Reorders `math_unpack_to_dest_math_ready()` in `_llk_math_topk_xl_copy_()` after `-inf` padding so padding drains before releasing Unpacker 0.

### Files Modified (`6 files`)
- `tt_metal/tt-llk/tt_llk_blackhole/llk_lib/hal_lib/semaphores.h`
- `tt_metal/tt-llk/tt_llk_blackhole/llk_lib/hal_lib/math_common.h`
- `tt_metal/tt-llk/tt_llk_blackhole/common/inc/cmath_common.h`
- `tt_metal/tt-llk/tt_llk_blackhole/llk_lib/hal_lib/unpack_common.h`
- `tt_metal/tt-llk/tt_llk_blackhole/common/inc/cunpack_common.h`
- `tt_metal/tt-llk/tt_llk_blackhole/llk_lib/experimental/llk_math_eltwise_unary_datacopy_topk_xl_copy.h`

### Verified Silicon A/B Results

| Config (`unpack_to_dest=True`) | `L1_TO_L1 TILE_LOOP` Base → Head | `TILE_LOOP` Reduction | `L1_TO_L1 KERNEL` Base → Head | `KERNEL` Reduction | % of `32 cy` Floor |
|---|---:|---:|---:|---:|---:|
| `Float32 → Float32` | `118.80 → 88.35 cy/tile` | **25.64% fewer cycles** | `15910 → 12012 cy` | **24.50% fewer cycles** | 36.2% |
| `Float32 → Float16_b` | `117.12 → 87.87 cy/tile` | **24.97% fewer cycles** | `15693 → 11949 cy` | **23.86% fewer cycles** | 36.4% |

- **`UNPACK_ISOLATE TILE_LOOP`:** `113.65 → 86.86 cy/tile` (**23.58% fewer cycles than base**) on both targets.
- **`L1_TO_L1 INIT`:** `0.7% fewer cycles than base` (zero setup overhead).
- **Paired counters (`L1_TO_L1 TILE_LOOP`):** `unpack0_busy_t0_pct` rose `39.19% → 52.60%` (`Float32→Float32`) and `39.78% → 53.44%` (`Float32→Float16_b`); `thread0_instrn_per_ready_cycle_ratio` `0.291 → 0.528`; `thread1_instrn_per_ready_cycle_ratio` `0.318 → 0.671`.
- **Scope & functional:** `ELFSCOPE OK targets=2 changed_targets=2 bystanders=10` (all 10 non-target configs `PT_LOAD`-identical, `0.00%` delta); `ELFDIFF text_B=-340 B, insns=-85`. Silicon golden tests: **11/11 passed**; `hwfree` & `precommit` PASS.

---

## Commit 3 — `f6f6cabb04a0`: Drop redundant per-tile `SETADCZW` and `OUTPUT_ADDR` clear in pack (`H05`)

### Proposed PR Title
`[LLK][BH] Drop redundant per-tile SETADCZW and OUTPUT_ADDR clear in pack`

### Mechanism
Removes two redundant per-tile scalar/Tensix instructions on the Blackhole packer hot path in `llk_pack.h` and `hal_lib/pack_common.h`:
1. Drops the redundant per-tile `SETADCZW` reset when the packer MOP already leaves Z/W counters properly positioned.
2. Drops the redundant per-tile `SETDMAREG` clear of `p_gpr_pack::OUTPUT_ADDR` inside `program_packer_destination` (verified safe for all Blackhole callers, including `experimental/llk_pack_fast_tilize.h` bit-31 `ADDDMAREG` contract).

### Files Modified (`2 files, +1 / -8`)
- `tt_metal/tt-llk/tt_llk_blackhole/llk_lib/llk_pack.h`
- `tt_metal/tt-llk/tt_llk_blackhole/llk_lib/hal_lib/pack_common.h`

### Verified Silicon A/B Results
- **Primary `perf_eltwise_unary_datacopy` (12 configs × 5 positions × 3 repeats):**
  - `L1_TO_L1 TILE_LOOP`: **5 FASTER**, 7 WITHIN, **0 SLOWER** — best **5.74% fewer cycles than base** (`33.11 → 31.21 cy/tile` on `Float16_b→Float16_b dest_acc=Yes 32×256`, `~80.1%` of `25 cy` empirical Blackhole pack ceiling), `2.64% fewer cycles` on `Float16_b→Float32 acc=Yes`, `1.04% – 1.36% fewer cycles` on `Bfp8_b` outputs.
  - `L1_TO_L1 KERNEL`: 3 FASTER (best **5.37% fewer cycles than base**), 8 WITHIN, 1 placement, **0 SLOWER**.
  - `PACK_ISOLATE TILE_LOOP`: **7.77% – 10.94% fewer cycles than base** across all 7 target configs.
- **Paired counters:** `PACK_ISOLATE_thcon_instrn_avail_t2_pct` dropped `14.42% → 12.12%` (`da=Yes 1×8`) and `15.68% → 12.74%` (`da=No 1×8`); `L1_TO_L1_unpack_thread_stall_pct` dropped `1.63% → 0.01%`.
- **Code size:** `ELFDIFF -600 B / -150 insns` in `pack.elf`.
- **Bystanders (`perf_eltwise_binary`, `perf_unpack_tilize`, 4 configs):** 4/4 WITHIN on `L1_TO_L1 TILE_LOOP` and `KERNEL` (`PACK_ISOLATE` `4.85% – 7.93% fewer cycles than base`), **0 SLOWER**.
- **Functional & gates:** **679 passed, 0 failed** (`test_pack_untilize.py` 409 passed, `test_pack_rows.py` 256 passed, `datacopy` 14 passed); `hwfree` & `precommit` PASS.

---

## Commit 4 — `8dcbe1b05200`: Branchless normalization of `Bfp8_b` to `Float16_b` in packer config and strides (`H07`)

### Proposed PR Title
`[LLK][BH] Normalize Bfp8_b packer source format and stride branchlessly to Float16_b`

### Mechanism
When Dest holds `Float16_b` datums originating from a `Bfp8_b` input and packs out to `Float16_b`, configuring the packer source format as `Bfp8_b` incurs extra packer overhead. This commit normalizes `Bfp8_b` packer source format and strides branchlessly to `Float16_b` during packer configuration (`hal_lib/pack_common.h`, `cpack_common.h`), preserving exact numerical output while eliminating the slow packer path.

### Files Modified (`2 files`)
- `tt_metal/tt-llk/tt_llk_blackhole/llk_lib/hal_lib/pack_common.h`
- `tt_metal/tt-llk/tt_llk_blackhole/common/inc/cpack_common.h`

### Verified Silicon A/B Results
- **Target `Bfp8_b → Float16_b` (`perf_eltwise_unary_datacopy`):**
  - `L1_TO_L1 TILE_LOOP`: `44.68 → 33.45 cy/tile` (**25.11% fewer cycles than base** at all 5 positions; `47.8%` of `16 cy` SPEC floor / `~74.7%` of `25 cy` empirical pack ceiling).
  - `L1_TO_L1 KERNEL`: `6427.80 → 5003.60 cy` (**22.15% fewer cycles than base** at all 5 positions).
- **Non-target primary configs (11/11):** All `WITHIN` at every code position, **0 SLOWER**.
- **Setup trade disclosure:** `L1_TO_L1 INIT` uses `2.77% – 6.37% more cycles than base` (`+7..+19` raw cycles across primary and bystander configs), while whole-kernel `L1_TO_L1 KERNEL` on target `Bfp8_b → Float16_b` uses `22.15% fewer cycles than base` with zero primary or bystander regressions (PASS under F-SETUP-NET).
- **Shared-packer bystanders (`perf_eltwise_binary` 4 configs + `perf_unpack_tilize` 4 configs, 3×3 × 5 positions):** All 8/8 `WITHIN` on `L1_TO_L1 TILE_LOOP` and `KERNEL`, **0 SLOWER**.
- **Functional & gates:** Silicon golden tests **14/14 passed**; `hwfree` & `precommit` PASS.
