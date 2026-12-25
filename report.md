# Blackhole LLK Optimization Report — `datacopy` (Unpack-to-Dest & Packer)

- **Branch:** `ndivnic/llk-bh-datacopy-opts`
- **Base commit:** `12b92d233edb` (`[Cleanup] LLK test helpers: remove TT_METAL_TTSIM branches ttsim no longer needs (#71128) (#71181)`)
- **Architecture / Silicon:** Blackhole (`p150b`, `/dev/tenstorrent/1`)
- **Run status:** **Completed (Exhausted)** — all 5 accepted `KEEP` optimizations (`H02`, `H06`, `H05`, `H07`, `H12`) plus 2 stacked-correctness fixes are landed on this branch and verified together on Blackhole silicon. Wave-2 follow-up hypotheses (`H11`, `H14`, `H15`, `H16`, `H17`) were evaluated and rejected on silicon (primarily due to `perf_transpose_dest` bystander regressions on 2-context `unpack_to_dest` paths), after which `datacopy` was declared exhausted.
- **Measurement methodology:** Per-commit 3×3 interleaved A/B repeats across 5 code-alignment positions (`+0`, `+4`, `+20`, `+36`, `+52` bytes), paired hardware performance counters (`--dump-perf-counters`), ELF `PT_LOAD` scope checks (`ELFSCOPE`), shared-caller bystander A/B, plus full stacked-head Blackhole silicon A/B timing (`12b92d233edb` vs `9271d0346d6`) and 10 asserts-ON silicon golden test suites (**5,840 passed, 0 failed**).
- **Agreed hardware floors:** `16.0 cy/tile` strict SPEC floor for 16-bit datacopy (empirical Blackhole pack ceiling `~25.0 cy/tile`); `32.0 cy/tile` for `Float32` `unpack_to_dest`.

---

## Commit Summary

| # | Commit | Optimization / Fix | Target Configs | Verified Result |
|---|---|---|---|---|
| 1 | `f5c55650ae4c` | `[LLK][BH][DATACOPY] Unpack directly to dest full tile for 32-bit datums` (`H02`) | `Float32` `unpack_to_dest` | **1.04% fewer cycles** standalone (`118.80 → 117.56 cy/tile`); 4× fewer `UNPACR`, 100% fewer `SETDMAREG`, 30% lower `WRCFG`; unlocks super-additive stacking with `H06` |
| 2 | `f6701b04f446` | `[LLK][BH] Replace TRISC1 MMIO spin-wait with Tensix semaphore handoff in unpack-to-dest` (`H06`) | `Float32` `unpack_to_dest` | **24.97% – 25.64% fewer cycles** standalone (`118.80 → 88.35 cy/tile`, `117.12 → 87.87 cy/tile`) |
| 3 | `f6f6cabb04a0` | `[LLK][BH] Drop redundant per-tile SETADCZW and OUTPUT_ADDR clear in pack` (`H05`) | Shared packer (`llk_pack.h`) | Up to **5.74% fewer cycles** (`33.11 → 31.21 cy/tile`, 5/12 FASTER); `PACK_ISOLATE` **7.77% – 10.94% fewer cycles** |
| 4 | `8dcbe1b05200` | `[LLK][BH] Branchless normalization of Bfp8_b to Float16_b in packer config and strides` (`H07`) | `Bfp8_b → Float16_b` pack | **25.11% fewer cycles** (`44.68 → 33.45 cy/tile`; `KERNEL` **22.15% fewer cycles**); 0 bystander regressions |
| 5 | `3936ed4a7e7` | `[LLK][BH][DATACOPY] Fastpath math datacopy init on 32-bit unpack-to-dest` (`H12`) | `Float32` `unpack_to_dest` (`reinit_per_tile=True`) | **8.11% fewer cycles** standalone on `reinit_per_tile=True`; **`67.04%` fewer `MATH_ISOLATE` cycles** |
| 6 | `46075745e1e` | `[LLK][BH] Rewind packer z_src on PackMode::Tilize tile close via AddrMod3` | `PackMode::Tilize` (`H05` follow-up fix) | Fixes all 144 multi-tile `tilize:Yes` / `test_unpack_tilize` golden failures introduced when `H05` removed per-tile `SETADCZW` (0 performance overhead) |
| 7 | `9271d0346d6` | `[LLK][BH] Share packer_src_datum_size_in_bytes across all packer DEST stride paths` | `Bfp8_b` `untilize` / `custom_mm` / `fast_*` (`H07` follow-up fix) | Fixes all 28 `Bfp8_b` `test_pack_untilize` golden failures by aligning `llk_pack_untilize.h` and experimental pack stride helpers with `H07`'s normalized `Bfp8_b → Float16_b` packer source format (0 performance overhead) |

---

## Combined Stacked-Head Silicon Verification (`12b92d233edb` → `9271d0346d6`)

All 13 `perf_eltwise_unary_datacopy` configs measured back-to-back on Blackhole silicon (`/dev/tenstorrent/1`): **8 FASTER, 5 WITHIN, 0 SLOWER**.

| Config (`in → out`, `dest_acc`, shape, `reinit_per_tile`, `u2d`) | `L1_TO_L1 TILE_LOOP` Base → Head (`cy/tile`) | `TILE_LOOP` Speedup | `L1_TO_L1 KERNEL` Base → Head (`cy`) | `KERNEL` Speedup |
|---|---:|---:|---:|---:|
| `Float32 → Float32`, `da=Yes`, `[64,64]`, `reinit=False`, `u2d=True` | `118.82 → 79.94` | **+32.72%** | `15917 → 10937` | **+31.29%** |
| `Float32 → Float16_b`, `da=Yes`, `[64,64]`, `reinit=False`, `u2d=True` | `117.14 → 79.42` | **+32.20%** | `15702 → 10871` | **+30.77%** |
| `Bfp8_b → Float16_b`, `da=No`, `[64,64]`, `reinit=False`, `u2d=False` | `44.68 → 33.40` | **+25.25%** | `6424 → 4993` | **+22.28%** |
| `Float32 → Float32`, `da=Yes`, `[128,256]`, `reinit=True`, `u2d=True` | `136.24 → 103.91` | **+23.73%** | `140218 → 107103` | **+23.62%** |
| `Float16_b → Float16_b`, `da=Yes`, `[32,256]`, `reinit=False`, `u2d=False` | `33.12 → 31.22` | **+5.73%** | `9174 → 8692` | **+5.25%** |
| `Float16_b → Float32`, `da=Yes`, `[64,64]`, `reinit=False`, `u2d=False` | `48.24 → 47.00` | **+2.57%** | `6869 → 6716` | **+2.23%** |
| `Bfp8_b → Bfp8_b`, `da=No`, `[64,64]`, `reinit=False`, `u2d=False` | `33.88 → 33.45` | **+1.29%** | `5042 → 4999` | +0.85% |
| `Float16_b → Bfp8_b`, `da=Yes`, `[64,64]`, `reinit=False`, `u2d=False` | `33.84 → 33.48` | **+1.06%** | `5027 → 4985` | +0.84% |
| `Float16_b → Bfp8_b`, `da=No`, `[64,64]`, `reinit=False`, `u2d=False` | `33.83 → 33.49` | +0.99% | `5038 → 5006` | +0.64% |
| `Float16_b → Float16_b`, `da=No`, `[32,256]`, `reinit=False`, `u2d=False` | `31.62 → 31.56` | +0.19% | `8803 → 8799` | +0.05% |
| `Float16_b → Float32`, `da=No`, `[64,64]`, `reinit=False`, `u2d=False` | `44.38 → 44.32` | +0.14% | `6389 → 6392` | -0.05% |
| `Float16_b → Float16_b`, `da=No`, `[64,64]`, `reinit=False`, `u2d=False` | `33.46 → 33.41` | +0.14% | `4991 → 4996` | -0.10% |
| `Float16_b → Float16_b`, `da=Yes`, `[64,64]`, `reinit=False`, `u2d=False` | `33.47 → 33.42` | +0.14% | `4980 → 4978` | +0.04% |

### Stacked-Head Correctness & Gate Verification (`9271d0346d6`)
- **Asserts-ON Blackhole silicon golden tests (10 suites, `TT_LLK_DISABLE_ASSERTS=0`):** **5,840 passed, 931 skipped, 0 failed**:
  - `test_eltwise_unary_datacopy.py`: 1,205 passed, 0 failed
  - `test_fast_untilize.py`: 2,229 passed, 0 failed
  - `test_pack.py`: 1,092 passed, 588 skipped, 0 failed
  - `test_pack_untilize.py`: 409 passed, 284 skipped, 0 failed
  - `test_unpack_tilize.py`: 278 passed, 56 skipped, 0 failed
  - `test_custom_mm.py`: 257 passed, 0 failed
  - `test_pack_rows.py`: 256 passed, 0 failed
  - `test_transpose_dest.py`: 110 passed, 0 failed
  - `test_unpack_A.py`: 4 passed, 1 skipped, 0 failed
  - `test_fast_tilize.py`: 0 passed, 2 skipped, 0 failed
- **Static & repo gates (`fanout_checks.py` on `9271d0346d6`):** `hwfree` **PASS**, `precommit` **PASS** (`ok=2/2`, `skip=1` non-quasar).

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

### Verified Silicon A/B Results (Standalone vs Base)
- **`Float32 → Float32` (`unpack_to_dest=True`):** `L1_TO_L1 TILE_LOOP` `118.80 → 117.56 cy/tile` (**1.04% fewer cycles than base** at all 5 positions); `UNPACK_ISOLATE TILE_LOOP` **1.09% fewer cycles than base**.
- **`Float32 → Float16_b` (`unpack_to_dest=True`):** `L1_TO_L1 TILE_LOOP` `117.11 → 117.09 cy/tile` (WITHIN); `UNPACK_ISOLATE TILE_LOOP` **1.09% fewer cycles than base**.
- **Setup trade disclosure:** `UNPACK_ISOLATE INIT` uses `2.95% more cycles than base`, while whole-kernel `L1_TO_L1 TILE_LOOP` uses `1.04% fewer cycles than base` on `Float32 → Float32` (PASS under F-SETUP-NET).
- **Paired counters (`Float32 → Float32`, `TILE_LOOP`):**
  - `L1_TO_L1_unpack_instrn_avail_t0_pct`: `6.67% → 1.69%` (**74.72% lower**, exact 4× reduction in `UNPACR` issues).
  - `L1_TO_L1_thcon_instrn_avail_t0_pct`: `1.67% → 0.00%` (**100% eliminated** `SETDMAREG`).
  - `L1_TO_L1_cfg_instrn_avail_t0_pct`: `10.84% → 7.59%` (**30.03% lower** `WRCFG` traffic).
- **Scope & functional:** All 10 non-target configs `PT_LOAD`-identical (`0.00%` change). Silicon golden tests: **11/11 passed**; `hwfree` & `precommit` PASS.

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

### Verified Silicon A/B Results (Standalone vs Base)

| Config (`unpack_to_dest=True`) | `L1_TO_L1 TILE_LOOP` Base → Head | `TILE_LOOP` Reduction | `L1_TO_L1 KERNEL` Base → Head | `KERNEL` Reduction | % of `32 cy` Floor |
|---|---:|---:|---:|---:|---:|
| `Float32 → Float32` | `118.80 → 88.35 cy/tile` | **25.64% fewer cycles** | `15910 → 12012 cy` | **24.50% fewer cycles** | 36.2% (40.0% stacked) |
| `Float32 → Float16_b` | `117.12 → 87.87 cy/tile` | **24.97% fewer cycles** | `15693 → 11949 cy` | **23.86% fewer cycles** | 36.4% (40.3% stacked) |

- **`UNPACK_ISOLATE TILE_LOOP`:** `113.65 → 86.86 cy/tile` (**23.58% fewer cycles than base**) on both targets.
- **`L1_TO_L1 INIT`:** `0.7% fewer cycles than base` (zero setup overhead).
- **Paired counters (`L1_TO_L1 TILE_LOOP`):** `unpack0_busy_t0_pct` rose `39.19% → 52.60%` (`Float32→Float32`) and `39.78% → 53.44%` (`Float32→Float16_b`); `thread0_instrn_per_ready_cycle_ratio` `0.291 → 0.528`; `thread1_instrn_per_ready_cycle_ratio` `0.318 → 0.671`.
- **Scope & functional:** `ELFSCOPE OK targets=2 changed_targets=2 bystanders=10` (all 10 non-target configs `PT_LOAD`-identical, `0.00%` delta); `ELFDIFF text_B=-340 B, insns=-85`. Silicon golden tests: **11/11 passed**; `hwfree` & `precommit` PASS.

---

## Commit 3 — `f6f6cabb04a0` (+ Fix `46075745e1e`): Drop redundant per-tile `SETADCZW` and `OUTPUT_ADDR` clear in pack (`H05`)

### Proposed PR Title
`[LLK][BH] Drop redundant per-tile SETADCZW and OUTPUT_ADDR clear in pack`

### Mechanism
Removes two redundant per-tile scalar/Tensix instructions on the Blackhole packer hot path in `llk_pack.h` and `hal_lib/pack_common.h`:
1. Drops the redundant per-tile `SETADCZW` reset when the packer MOP already leaves Z/W counters properly positioned.
2. Drops the redundant per-tile `SETDMAREG` clear of `p_gpr_pack::OUTPUT_ADDR` inside `program_packer_destination` (verified safe for all Blackhole callers, including `experimental/llk_pack_fast_tilize.h` bit-31 `ADDDMAREG` contract).
3. **Follow-up correctness fix (`46075745e1e`):** When `PackMode::Tilize` closed a tile (`tile_close` / `both_faces`), it had previously relied on `_llk_pack_()`'s per-tile `SETADCZW` to rewind `z_src` back to face 0 because it reused `AddrMod2` (`z_src.incr = 1`). Programming `AddrMod3` with `rewind_tile {.y_src = {.clr = 1}, .z_src = {.clr = 1}}` and using it for `tile_close` / `both_faces` preserves zero-cycle per-tile pack execution while fixing all 144 multi-tile `tilize:Yes` and `test_unpack_tilize` golden tests.

### Files Modified (`2 files`)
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

---

## Commit 4 — `8dcbe1b05200` (+ Fix `9271d0346d6`): Branchless normalization of `Bfp8_b` to `Float16_b` in packer config and strides (`H07`)

### Proposed PR Title
`[LLK][BH] Normalize Bfp8_b packer source format and stride branchlessly to Float16_b`

### Mechanism
When Dest holds `Float16_b` datums originating from a `Bfp8_b` input and packs out to `Float16_b`, configuring the packer source format as `Bfp8_b` incurs extra packer overhead. This commit normalizes `Bfp8_b` packer source format and strides branchlessly to `Float16_b` during packer configuration (`hal_lib/pack_common.h`, `cpack_common.h`), preserving exact numerical output while eliminating the slow packer path.
- **Follow-up correctness fix (`9271d0346d6`):** Extracted `ckernel::packer::packer_src_datum_size_in_bytes()` next to `normalize_pack_hw_src_format()` in `cpack_common.h` and applied it consistently across `hal_lib/pack_common.h`, `llk_pack_untilize.h` (`_llk_pack_untilize_init_` and `_llk_pack_untilize_uninit_` `Zstride`), `experimental/llk_pack_custom_mm.h`, `experimental/llk_pack_fast_tilize.h`, and `experimental/llk_pack_fast_untilize.h`. This fixed all 28 `Bfp8_b` `test_pack_untilize` golden failures where `llk_pack_untilize.h` had still computed 1-byte strides while hardware `in_data_format` was normalized to 2-byte `Float16_b`.

### Files Modified (`6 files`)
- `tt_metal/tt-llk/tt_llk_blackhole/common/inc/cpack_common.h`
- `tt_metal/tt-llk/tt_llk_blackhole/llk_lib/hal_lib/pack_common.h`
- `tt_metal/tt-llk/tt_llk_blackhole/llk_lib/llk_pack_untilize.h`
- `tt_metal/tt-llk/tt_llk_blackhole/llk_lib/experimental/llk_pack_custom_mm.h`
- `tt_metal/tt-llk/tt_llk_blackhole/llk_lib/experimental/llk_pack_fast_tilize.h`
- `tt_metal/tt-llk/tt_llk_blackhole/llk_lib/experimental/llk_pack_fast_untilize.h`

### Verified Silicon A/B Results
- **Target `Bfp8_b → Float16_b` (`perf_eltwise_unary_datacopy`):**
  - `L1_TO_L1 TILE_LOOP`: `44.68 → 33.40 cy/tile` (**25.25% fewer cycles than base** stacked; `25.11%` standalone at all 5 positions).
  - `L1_TO_L1 KERNEL`: `6424 → 4993 cy` (**22.28% fewer cycles than base** stacked; `22.15%` standalone at all 5 positions).
- **Non-target primary configs (11/11):** All `WITHIN` at every code position, **0 SLOWER**.
- **Setup trade disclosure:** `L1_TO_L1 INIT` uses `2.77% – 6.37% more cycles than base` (`+7..+19` raw cycles across primary and bystander configs), while whole-kernel `L1_TO_L1 KERNEL` on target `Bfp8_b → Float16_b` uses `22.28% fewer cycles than base` with zero primary or bystander regressions (PASS under F-SETUP-NET).
- **Shared-packer bystanders (`perf_eltwise_binary` 4 configs + `perf_unpack_tilize` 4 configs, 3×3 × 5 positions):** All 8/8 `WITHIN` on `L1_TO_L1 TILE_LOOP` and `KERNEL`, **0 SLOWER**.

---

## Commit 5 — `3936ed4a7e7`: Fastpath math datacopy init on 32-bit `unpack_to_dest` (`H12`)

### Proposed PR Title
`[LLK][BH][DATACOPY] Fastpath math datacopy init on 32-bit unpack-to-dest`

### Mechanism
In `_llk_math_eltwise_unary_datacopy_init_()` (`llk_math_eltwise_unary_datacopy.h`), when `type == A2D` and `is_32bit_input(dst_format, is_fp32_dest_acc_en)` is true, the unpacker writes full tiles directly into `Dest` (`unpack_to_dest`) and the math thread executes only semaphore handoff (`math_unpack_to_dest_math_ready` / `math_unpack_to_dest_tile_ready`) without invoking any `MOVD2A`/`MOVB2D`/`ELWADD` datacopy MOP or addrmods. Returning early after `reset_counters` skips redundant math MOP, replay, and AddrMod programming on every tile when `reinit_per_tile=True`.

### Files Modified (`1 file, +10 / -1`)
- `tt_metal/tt-llk/tt_llk_blackhole/llk_lib/llk_math_eltwise_unary_datacopy.h`

### Verified Silicon A/B Results
- **`Float32 → Float32 [128,256]` (`reinit_per_tile=True`, `unpack_to_dest=True`):**
  - Standalone vs base: `L1_TO_L1 TILE_LOOP` **8.11% fewer cycles than base**; **`MATH_ISOLATE TILE_LOOP` 67.04% fewer cycles than base**.
  - Combined stacked (`12b92d233edb → 9271d0346d6`): `L1_TO_L1 TILE_LOOP` `136.24 → 103.91 cy/tile` (**+23.73%**), `L1_TO_L1 KERNEL` `140218 → 107103 cy` (**+23.62%**), `MATH_ISOLATE TILE_LOOP` **-67.03%**.
- **Scope & functional:** Non-target configs `PT_LOAD`-identical; silicon golden tests & `hwfree`/`precommit` PASS.

---

## Wave-2 Exploration Summary (Closed as Exhausted)
Following `H12`, 5 additional `unpack_to_dest` / unpack-init hypotheses (`H11`, `H14`, `H15`, `H16`, `H17`) targeting 2-context `WRCFG` / direct `UNPACR` / MMIO-fold on the `Float32` `unpack_to_dest` path were built and tested on Blackhole silicon. Each either failed to improve `L1_TO_L1` or caused measurable bystander regressions on `perf_transpose_dest` and was rejected, leaving no further safe speedup opportunities on this op (`exhausted`).
