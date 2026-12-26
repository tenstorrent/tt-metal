# Blackhole LLK Optimization Report — `pack_untilize`

- **Branch:** `ndivnic/llk-bh-pack-untilize-zstep-ydst-mop-scoped`
- **Base commit:** `12b92d233edb` (`[Cleanup] LLK test helpers: remove TT_METAL_TTSIM branches ttsim no longer needs (#71128) (#71181)`)
- **Architecture / Silicon:** Blackhole (`p150b`, `/dev/tenstorrent/1`)
- **Measurement methodology:** 3×3 interleaved A/B repeats across 5 code-alignment positions (`+0`, `+4`, `+20`, `+36`, `+52` bytes), paired hardware performance counters (`--dump-perf-counters`), ELF `PT_LOAD` scope checks (`ELFSCOPE`), strided wide (`full_ct_dim = 12, 16`) & bystander (`perf_dense_pack_untilize`) A/B suites, and silicon golden functional tests with asserts enabled (`TT_LLK_DISABLE_ASSERTS=0`).
- **Agreed hardware floor:** `32.0 cy/tile` (PACK 16-bit datapath floor; `32–64 cy/tile` for `Float32` output).

---

## Commit Summary

| # | Commit | Title | Headline Verified Result (`L1_TO_L1 TILE_LOOP`) |
|---|---|---|---|
| 1 | `e89438eba0e6` | `[LLK][BH][pack_untilize] H01: Z-based tile stepping, contiguous L1 streaming and Ystride advance in pack_untilize (scoped)` | **25.00% – 63.44% fewer cycles vs `main`** across 9/9 target configs (`1×8` reaches `37.97 cy/tile`); 0 regressions |
| 2 | `3511d2d43eef` | `[LLK][BH][pack_untilize] H03: 24-bit RMWCIB L1_Dest_addr and epilogue hoist on top of H01` | **+1.67% – +6.91% additional cycle reduction on top of H01** across all 9/9 target configs (`+12.16%` in `PACK_ISOLATE`); **combined vs `main`: 26.27% – 65.96% fewer cycles** (`1×1`: `200.25 → 68.16 cy/tile`, `1×8`: `81.66 → 37.34 cy/tile` = **85.7%** of `32 cy` HW floor); 0 regressions |

---

## Combined Stack Verification (`12b92d233edb` → `3511d2d43eef`)

### Primary Suite (`perf_pack_untilize`, 3×3 Interleaved × 5 Code Positions)

| Config (`unpack_to_dest`, `dest_acc`, `full_rt×full_ct`) | Role | `L1_TO_L1 TILE_LOOP` Base → H01 → H01+H03 (cy/tile) | Combined vs `main` | Incremental H03 vs H01 | % of `32 cy` Floor | 5-Pos Outcome |
|---|---|---:|---:|---:|---:|---|
| `Float16_b→Float16_b` (`No`, `No`, `1×1`) | target | `200.25 → 73.22 → 68.16` | **+65.96%** | **+6.91%** | 46.9% | FASTER (5/5) |
| `Float16_b→Float16_b` (`No`, `No`, `2×2`) | target | `130.53 → 52.02 → 49.50` | **+62.08%** | **+4.84%** | 64.6% | FASTER (5/5) |
| `Float16_b→Float16_b` (`No`, `No`, `1×2`) | target | `131.55 → 53.03 → 50.48` | **+61.62%** | **+4.80%** | 63.4% | FASTER (5/5) |
| `Float16_b→Float16_b` (`No`, `No`, `2×4`) | target | `97.62 → 42.25 → 40.99` | **+58.01%** | **+2.97%** | 78.1% | FASTER (5/5) |
| `Float16_b→Float16_b` (`No`, `No`, `1×4`) | target | `98.37 → 43.05 → 41.78` | **+57.53%** | **+2.96%** | 76.6% | FASTER (5/5) |
| `Float16_b→Float16_b` (`No`, `Yes`, `1×4`) | target | `98.36 → 43.05 → 41.78` | **+57.52%** | **+2.96%** | 76.6% | FASTER (5/5) |
| `Float16_b→Float32` (`No`, `No`, `1×4`) | target | `99.10 → 44.36 → 43.31` | **+56.29%** | **+2.36%** | 73.9% | FASTER (5/5) |
| `Float16_b→Float16_b` (`No`, `No`, `1×8`) | target | `81.66 → 37.97 → 37.34` | **+54.27%** | **+1.67%** | **85.7%** | FASTER (5/5) |
| `Float16_b→Float32` (`No`, `Yes`, `1×4`) | target | `99.39 → 74.55 → 73.28` | **+26.27%** | **+1.70%** | 43.7% | FASTER (5/5) |
| `Float32→Float16_b` (`Yes`, `Yes`, `1×4`) | excluded | `125.26 → 125.26 → 125.26` | 0.00% (ELF-identical) | 0.00% | — | WITHIN (5/5) |
| `Float32→Float32` (`Yes`, `Yes`, `1×4`) | excluded | `131.34 → 131.34 → 131.34` | 0.00% (ELF-identical) | 0.00% | — | WITHIN (5/5) |

- **Whole-kernel `L1_TO_L1 KERNEL`:** **24.82% – 59.39% fewer cycles than `main`** across all 9 target configs at all 5 code positions (`0.00%` on both excluded configs; `0 SLOWER`).
- **Packer-isolated `PACK_ISOLATE TILE_LOOP`:** **9/9 target configs FASTER** — up to **76.38% fewer cycles vs `main`** and up to **+12.16% incremental vs H01** (`0 SLOWER`).
- **Setup `L1_TO_L1 INIT`:** **6/11 FASTER (up to +4.52% vs `main`), 0 SLOWER**.

### Strided Wide Blocks (`perf_pack_untilize`, `full_ct_dim = 12, 16`, 3×3 Interleaved × 5 Code Positions)

| Config (`dest_acc`, `full_rt×full_ct`) | `L1_TO_L1 TILE_LOOP` Base → Head (cy/tile) | `TILE_LOOP` Reduction | `KERNEL` Reduction | 5-Pos Outcome |
|---|---:|---:|---:|---|
| `Float16_b→Float16_b` (`No`, `1×12`) | `86.64 → 47.81` | **+44.82%** | **+43.80%** | FASTER (5/5) |
| `Float16_b→Float16_b` (`No`, `1×16`) | `81.15 → 43.97` | **+45.81%** | **+45.00%** | FASTER (5/5) |
| `Float16_b→Float16_b` (`Yes`, `1×12`) | `97.42 → 55.26` | **+43.28%** | **+42.38%** | FASTER (5/5) |
| `Float16_b→Float16_b` (`Yes`, `1×16`) | `97.23 → 55.14` | **+43.29%** | **+42.66%** | FASTER (5/5) |
| `Float16_b→Float32` (`No`, `1×12`) | `87.06 → 49.35` | **+43.31%** | **+42.35%** | FASTER (5/5) |
| `Float16_b→Float32` (`No`, `1×16`) | `81.47 → 44.45` | **+45.44%** | **+44.66%** | FASTER (5/5) |

### Bystander Suite (`perf_dense_pack_untilize.py`, 25 configs × 5 Positions × 3 Repeats)
- **`TILE_LOOP`:** **10 FASTER (up to +58.58% fewer cycles vs `main`, up from +54.62% on H01)**, 14 WITHIN, 1 placement (faster direction, `+0.05%` worst), **0 SLOWER**.
- **`KERNEL`:** **12 FASTER (up to +48.13% fewer cycles vs `main`, up from +44.90% on H01)**, 12 WITHIN, 1 placement (`+0.07%` worst), **0 SLOWER**.
- **`INIT`:** **25/25 FASTER (+1.45% to +8.71% vs `main`)**, **0 SLOWER**.

### Verification Gates
- **Asserts-ON silicon golden functional tests (`TT_LLK_DISABLE_ASSERTS=0`, Blackhole `/dev/tenstorrent/1`):**
  - `test_pack_untilize.py` (including `test_pack_untilize`, `test_pack_untilize_wide_blocks`, `test_pack_untilize_fp32_block_boundary`): **`409 passed, 284 skipped, 0 failed`** (`rc=0`).
  - `test_dense_pack_untilize.py` (including `test_dense_pack_untilize_remap_state_restore`) + `test_matmul_pack_untilize.py`: **`74 passed, 24 skipped, 0 failed`** (`rc=0`).
  - **Total: `483 passed, 308 skipped, 0 failed`.**
- **Formatting (`git clang-format`):** CLEAN (0 violations across all modified lines).

---

## Commit Details

### Commit 1 — `e89438eba0e6`: Z-based tile stepping, contiguous L1 streaming, and Ystride advance (scoped)
Restructures the `pack_untilize` packer MOP and addressing for `unpack_to_dest == false` (`Float16_b -> *`):
1. **Z-based tile stepping:** Steps across tiles within a block using hardware Z-counter increments instead of scalar L1/Dest address reprogramming per tile.
2. **Contiguous L1 streaming (`block_ct_dim == full_ct_dim`):** Streams contiguous full rows directly to L1 without redundant per-row address updates.
3. **`Ch1.Ystride` row advance (`full_ct_dim <= 64`):** Advances rows via hardware `Ystride` in the packer MOP rather than scalar `WRCFG` / `ADDDMAREG` per row.
4. **Strict scoping:** Keeps `unpack_to_dest == true` (`Float32` source formats) compile-time untouched and `PT_LOAD`-identical (`ELFSCOPE OK targets=9 changed_targets=9 bystanders=2`).

### Commit 2 — `3511d2d43eef`: 24-bit `RMWCIB` `L1_Dest_addr` & per-block epilogue hoist
Eliminates the remaining per-block `TRISC2` scalar and config-unit overhead in `_llk_pack_untilize_<..., unpack_to_dest=false>`:
1. **24-bit `RMWCIB` L1 destination programming:** Defines compile-time-verified `hal::cfg::Field` descriptors (`L1DestAddrLo24` bits `0..23` and `L1DestAddrHi8` bits `24..31`) matching `THCON_SEC0_REG1_L1_Dest_addr_ADDR32`. Clears the top 8 bits once in `_llk_pack_untilize_init_` and writes only the low 24 bits in `_llk_pack_untilize_` (3 single-cycle `RMWCIB` ops instead of `STALLWAIT` + `SETDMAREG` + `WRCFG`, with `LLK_ASSERT((address >> 24) == 0)` and `LLK_ASSERT(is_valid_L1_address(address))`).
2. **Per-block ADC epilogue hoist:** Removes the redundant per-block epilogue `SETADC` / `SETADCZW` resets from `_llk_pack_untilize_` (the next block overwrites `x`/`y` on entry and the `H01` Z-step MOP leaves `W` unchanged) and performs final `channel0.{y,z}` / `channel1.{y,z}` cleanup once in `_llk_pack_untilize_uninit_`.

### Files Modified (`5 code files + report.md`)
- `tt_metal/tt-llk/tt_llk_blackhole/llk_lib/llk_pack_untilize.h`
- `tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_pack_untilize_api.h`
- `tt_metal/hw/inc/api/compute/pack_untilize.h`
- `tt_metal/tt-llk/tests/helpers/include/llk_lib_pack_wrappers.h` *(test wrapper propagation)*
- `tt_metal/tt-llk/tests/sources/pack_untilize_test.cpp` *(test callsite propagation)*
- `report.md`

---

## Follow-Up Notes (Intentionally Excluded From This PR)
- **`Float32` `unpack_to_dest=true` path (`H06`, +14.10% on `Float32→Float32`):** Standalone silicon A/B on `main` confirmed that enabling the Z-step MOP for `unpack_to_dest=true` *without* `datacopy` PR [#71546](https://github.com/tenstorrent/tt-metal/pull/71546)'s hardware Tensix semaphore handoff regresses `Float32→Float32` by `-2.15%` (`131.34 → 134.17 cy/tile`) at all 5 positions. Once [#71546](https://github.com/tenstorrent/tt-metal/pull/71546) merges, unifying `unpack_to_dest=true` onto this same path turns that `-2.15%` into **+14.10%** on `Float32→Float32` and **+10.00%** on `Float32→Float16_b`, and allows removing the `unpack_to_dest` template parameter split entirely.
- **Shared `INIT` MMIO batching (`H05`, +12.79% `INIT`):** Touches `hal_lib/pack_common.h` and `llk_pack_common.h`; omitted here to avoid overlapping `pack` PR [#71542](https://github.com/tenstorrent/tt-metal/pull/71542).
