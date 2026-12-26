# Blackhole LLK Optimization Report — `pack` (Batched MMIO Init, RMWCIB Strides & 24-bit Dest Addr + Tilize AddrMod3 Rewind)

- **Branch:** `ndivnic/llk-bh-pack-opts`
- **Base commit:** `0ac6fdce8fd7` (`[LLK] Pass TensorShape to unpack hardware setup (WH/BH) (#63303)`)
- **Architecture / Silicon:** Blackhole (`p150b`, `/dev/tenstorrent/1`)
- **Measurement methodology:** Paired Blackhole silicon A/B across 5 code-alignment positions (`+0`, `+4`, `+20`, `+36`, `+52` bytes; `llk-perf-gate` Stage 2 bar: `max(base spread, 1.0%)` and `> 0.1 cy/tile`, requiring agreement at every position) on `perf_pack` and `perf_pack_l1_acc` (`L1_TO_L1 INIT`, `L1_TO_L1 TILE_LOOP`, `L1_TO_L1 KERNEL`, and `PACK_ISOLATE TILE_LOOP`), plus full asserts-ON silicon golden functional sweeps across 11 pack/tilize/untilize/datacopy suites.
- **Files modified (`2 files, +110 / -63`):**
  - `tt_metal/tt-llk/tt_llk_blackhole/llk_lib/hal_lib/pack_common.h`
  - `tt_metal/tt-llk/tt_llk_blackhole/llk_lib/llk_pack.h`

---

## Commit Summary

| # | Commit | Optimization | Target | Headline Stacked Verified Result (5-Pos Silicon A/B) |
|---|---|---|---|---|
| 1 | `058117699940` | `perf(pack): H03-pack-init-batch-mmio-cfg` | `configure_pack` / `set_packer_config` (`pack_common.h`) | Batches all MMIO `cfg[]` stores while Tensix is idle, consolidates `R1` RMWCIBs inside one `REG_RMW` mutex, and removes cold branch on `round_10b_mant` |
| 2 | `cba99c289bf2` | `perf(pack): H07-pack-strides-rmwcib` | `set_packer_strides` (`pack_common.h`) | Replaces `SETDMAREG` + `STALLWAIT(Config, ScalarIdle)` with `WRCFG(ZERO)` + 3 atomic byte `RMWCIB`s for `Ystride`/`Zstride`/`Wstride` |
| 3 | `562338469444` | `perf(pack): H01-pack-rmwcib-dest-addr` | `pack_init_apply` / `_llk_pack_` (`llk_pack.h`) | Clears `L1_Dest_addr` byte 3 once in init and writes 24-bit L1 dest address via 3 single-cycle `RMWCIB`s; removes redundant trailing `SETADCZW` |
| 4 | `10c91f171b89` | `[LLK][BH][PACK] Rewind Y/Z via AddrMod3 on PackMode::Tilize tile close` | `_llk_pack_configure_addrmod_` / `_llk_pack_mop_config_` (`llk_pack.h`) | Programs `AddrMod3 = {y_src.clr=1, z_src.clr=1}` on `PackMode::Tilize` tile close so every `PackMode` leaves `z_src == 0` with zero extra runtime cycles |
| 5 | `2c6169f2094d` | `[LLK][BH][PACK] Format pack_common.h and llk_pack.h with tt-llk .clang-format` | Formatting polish | Zero `clang-format` violations under `tt_metal/tt-llk/.clang-format` |

### Stacked Headline Summary (vs `0ac6fdce8fd7`, 5 Code Positions)
- **`L1_TO_L1 INIT`:** **5/5 FASTER (`+6.10%` to `+10.30%` fewer cycles, 0 SLOWER)**
- **`PACK_ISOLATE TILE_LOOP`:** **5/5 FASTER (`+4.10%` to `+9.57%` fewer cycles, 0 SLOWER)**
- **`L1_TO_L1 TILE_LOOP`:** **1/5 FASTER (`+2.38%`, `43.66 → 42.62 cy/tile` on `perf_pack_l1_acc Float16_b → Float32`), 4/5 positive (`+0.11%` to `+0.37%`), 0 SLOWER**
- **`L1_TO_L1 KERNEL`:** **1/5 FASTER (`+2.40%`, `6332 → 6180 cy`), 4/5 positive (`+0.07%` to `+0.44%`), 0 SLOWER**
- **Silicon Golden (Asserts ON, 11 suites):** **4,919 PASSED, 930 SKIPPED, 0 FAILED**

---

## Stacked Silicon A/B Results (`0ac6fdce8fd7` → Stacked Tip, 5 Code Positions: `+0 +4 +20 +36 +52`)

### 1. `L1_TO_L1 INIT` (cycles)

| Test | Formats (`in → out`, `dest_acc`, `unpack_to_dest`) | Base (cy) | Head (cy) | Reduction | Per-Position (`+0 / +4 / +20 / +36 / +52`) | Outcome |
|---|---|---:|---:|---:|---|---|
| `perf_pack` | `Float16_b → Float16_b` (`Yes`, `False`) | `254.00` | `237.00` | **+6.69%** | `+8.56 / +6.69 / +6.69 / +6.69 / +6.69` | FASTER (5/5) |
| `perf_pack` | `Float32 → Float16_b` (`Yes`, `True`) | `247.00` | `231.00` | **+6.48%** | `+6.48 / +6.48 / +6.48 / +6.48 / +6.48` | FASTER (5/5) |
| `perf_pack` | `Float32 → Float32` (`Yes`, `True`) | `246.00` | `231.00` | **+6.10%** | `+5.71 / +6.10 / +6.10 / +6.10 / +6.10` | FASTER (5/5) |
| `perf_pack_l1_acc` | `Float16_b → Float16_b` (`Yes`, `False`) | `300.00` | `270.00` | **+10.00%** | `+8.42 / +10.00 / +10.00 / +10.00 / +10.00` | FASTER (5/5) |
| `perf_pack_l1_acc` | `Float16_b → Float32` (`Yes`, `False`) | `301.00` | `270.00` | **+10.30%** | `+9.03 / +10.30 / +10.30 / +10.30 / +10.30` | FASTER (5/5) |

### 2. `PACK_ISOLATE TILE_LOOP` (cy/tile)

| Test | Formats (`in → out`, `dest_acc`, `unpack_to_dest`) | Base (cy/tile) | Head (cy/tile) | Reduction | Per-Position (`+0 / +4 / +20 / +36 / +52`) | Outcome |
|---|---|---:|---:|---:|---|---|
| `perf_pack` | `Float16_b → Float16_b` (`Yes`, `False`) | `27.29` | `25.04` | **+8.25%** | `+8.21 / +8.25 / +8.22 / +8.25 / +8.25` | FASTER (5/5) |
| `perf_pack` | `Float32 → Float16_b` (`Yes`, `True`) | `27.29` | `25.04` | **+8.25%** | `+8.27 / +8.25 / +8.25 / +8.25 / +8.25` | FASTER (5/5) |
| `perf_pack` | `Float32 → Float32` (`Yes`, `True`) | `40.64` | `36.75` | **+9.57%** | `+9.69 / +9.56 / +9.57 / +9.57 / +9.53` | FASTER (5/5) |
| `perf_pack_l1_acc` | `Float16_b → Float16_b` (`Yes`, `False`) | `18.84` | `17.93` | **+4.68%** | `+4.62 / +4.68 / +4.85 / +4.83 / +4.49` | FASTER (5/5) |
| `perf_pack_l1_acc` | `Float16_b → Float32` (`Yes`, `False`) | `35.48` | `34.03` | **+4.10%** | `+3.25 / +4.10 / +4.23 / +3.70 / +4.43` | FASTER (5/5) |

### 3. `L1_TO_L1 TILE_LOOP` (cy/tile) and `L1_TO_L1 KERNEL` (cy)

| Test | Formats (`in → out`) | `TILE_LOOP` Base → Head | `TILE_LOOP` Δ | `KERNEL` Base → Head | `KERNEL` Δ | 5-Pos Outcome |
|---|---|---:|---:|---:|---:|---|
| `perf_pack` | `Float16_b → Float16_b` | `33.47 → 33.34` | `+0.37%` | `4996 → 4974` | `+0.44%` | WITHIN (5/5 positive) |
| `perf_pack` | `Float32 → Float16_b` | `117.13 → 117.02` | `+0.11%` | `15714 → 15693` | `+0.13%` | WITHIN (5/5 positive) |
| `perf_pack` | `Float32 → Float32` | `118.82 → 118.70` | `+0.11%` | `15920 → 15909` | `+0.07%` | WITHIN (5/5 positive) |
| `perf_pack_l1_acc` | `Float16_b → Float16_b` | `31.21 → 31.17` | `+0.15%` | `8739 → 8704` | `+0.38%` | WITHIN |
| `perf_pack_l1_acc` | `Float16_b → Float32` | `43.66 → 42.62` | **+2.38%** | `6332 → 6180` | **+2.40%** | **FASTER (5/5)** |

*(Note: `perf_pack` `L1_TO_L1` is unpack/math-bound for `Float32` inputs and datacopy-bound at `33.34 cy/tile` for `Float16_b`; the packer gains manifest directly in `PACK_ISOLATE` (`+4.10%` to `+9.57%`) and in `perf_pack_l1_acc Float16_b → Float32` (`+2.38%` `TILE_LOOP`, `+2.40%` `KERNEL`), where packer latency is on the critical path.)*

---

## Stacked Validation Discoveries & Decisions

### 1. Exclusion of `H06` (`perf(pack): H06-pack-dest-offset-rmwcib-safe`)
During stacked 5-position validation, combining all four individually-accepted candidates (`H03 + H06 + H07 + H01`) produced a deterministic **`-22.78%` regression (`43.66 → 53.61 cy/tile`, SLOWER at all 5 code positions)** on `perf_pack_l1_acc Float16_b → Float32`. Bisecting both 3-commit subsets across all 5 code positions isolated the interaction to `H06 + H01` (combining `RMWCIB1` in `_llk_pack_dest_section_done_` with `RMWCIB` in `_llk_pack_` shifted the `L1_ACC` pipe phase by ~10 cy/tile):

| Stack Variant (5-Pos A/B vs `0ac6fdce8fd7`) | `INIT` | `PACK_ISOLATE TILE_LOOP` | `L1_TO_L1 TILE_LOOP` (`l1_acc F16b→F32`) | `L1_TO_L1 KERNEL` (`l1_acc F16b→F32`) | Regressions |
|---|---|---|---|---|---|
| `H03 + H06 + H07 + H01` | 5/5 `+9.35%..+11.96%` | 5/5 `+4.10%..+9.57%` | **SLOWER `-22.78%` (`53.61`)** | **SLOWER `-21.29%` (`7680`)** | 1 SLOWER |
| `H03 + H06 + H07` (no `H01`) | 5/5 `+8.54%..+11.96%` | `0.00%` | FASTER `+2.11%` (`42.69`) | FASTER `+2.28%` (`6188`) | 0 SLOWER |
| **`H03 + H07 + H01 + Tilize` (selected)** | **5/5 `+6.10%..+10.30%`** | **5/5 `+4.10%..+9.57%`** | **FASTER `+2.38%` (`42.62`)** | **FASTER `+2.40%` (`6180`)** | **0 SLOWER** |

Dropping `H06` preserves the strictly larger `PACK_ISOLATE` (`+4.10%..+9.57%`), `L1_TO_L1 TILE_LOOP` (`+2.38%`), and `L1_TO_L1 KERNEL` (`+2.40%`) wins while retaining `5/5 FASTER` `INIT` (`+6.10%..+10.30%`) with zero regressions.

### 2. Proactive `PackMode::Tilize` Correctness Fix (`10c91f171b89`)
`H01` removed the trailing `SETADCZW(z=0)` in `_llk_pack_()` because `PackMode::Default` (`AddrMod1`) and `PackMode::Untilize` (`AddrMod2`) already rewind `y_src`/`z_src` on tile close. Code audit showed `PackMode::Tilize` previously used `AddrMod2` (`z_src.incr = 1`) on `tile_close` (and on `both_faces` for `face_r_dim == 1`), which would leave `ch0.z != 0` across tiles. Commit `10c91f171b89` programs `AddrMod3 = rewind_tile {.y_src = {.clr = 1}, .z_src = {.clr = 1}}` and uses it on `PackMode::Tilize` tile close so every `PackMode` leaves `z_src == 0` with zero extra runtime cycles.

---

## Functional Validation (Blackhole Silicon, Asserts ON)

Executed across 11 full pack / tilize / untilize / datacopy test suites on Blackhole silicon:
- `test_pack.py`
- `test_pack_dest_reinit.py`
- `test_pack_l1_acc.py`
- `test_pack_reconfig_read_int8.py`
- `test_pack_rows.py`
- `test_pack_rows_to_addr.py`
- `test_pack_tiny_tile_block.py`
- `test_pack_tiny_tile_reconfig.py`
- `test_pack_untilize.py`
- `test_unpack_tilize.py`
- `test_eltwise_unary_datacopy.py`

**Result:** **4,919 PASSED, 930 SKIPPED, 0 FAILED** (zero functional regressions; `clang-format` clean against `tt_metal/tt-llk/.clang-format`).
