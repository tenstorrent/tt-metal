// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// epilogue_sfpu_fast: SFPU addcmul variants for out = R + s * Z * g (fp32 SFPU math).
//
// RAW-LLK (bypasses compute_kernel_lib::Addcmul / addcmul_tile): addcmul_tile reads all three operands from DEST for
// every one of the tile's 32 SFPU rows and multiplies by the scalar per row (3 SFPLOAD + SFPMUL + SFPMAD + SFPSTORE
// per row). For a ROW-broadcast gate every row of a face carries the same gate values, so the gate is read once per
// face (two SFPLOADs: the even / odd lane groups), pre-scaled once, and held in LREGs; each row is then
// 2 SFPLOAD + 1 SFPMAD + 1 SFPSTORE. The helper library's Addcmul / MulBinary elements have no "operand is
// row-constant within a face" contract, so they cannot express it.
//
// All DEST offsets are template parameters: every SFPLOAD / SFPSTORE gets an immediate address, no dst_reg increments.
#pragma once

#include <cstdint>
#include "sfpi.h"
#include "sfpu/ckernel_sfpu_converter.h"
#include "ckernel.h"
#include "ckernel_addrmod.h"
#include "lltt.h"

namespace epi {

constexpr uint32_t SFPI_TILE_ROWS = 32;  // sfpi dst_reg rows per 32x32 tile (BH, VectorMode::None)
constexpr uint32_t SFPI_FACE_ROWS = 8;

// Bcast gate held in LREGs. Z at slot DZ, R at slot DR, the row-broadcast gate at slot DG, result to DO.
// SCALE: fold s into the gate once per face (g' = s * g); for s == 1.0 the caller picks SCALE = false and the result is
// bit-identical to addcmul_tile (fma(1*Z, g, R) == fma(Z, g, R)).
template <uint32_t DZ, uint32_t DR, uint32_t DG, uint32_t DO, bool SCALE, bool FP32_DEST>
inline void addcmul_bcast_lreg(const uint32_t scalar_bits) {
    sfpi::vFloat s;
    if constexpr (SCALE) {
        s = ckernel::sfpu::Converter::as_float(scalar_bits);
    }
#pragma GCC unroll 4
    for (uint32_t f = 0; f < 4; ++f) {
        const uint32_t fb = f * SFPI_FACE_ROWS;
        sfpi::vFloat ge = sfpi::dst_reg[DG * SFPI_TILE_ROWS + fb];
        sfpi::vFloat go = sfpi::dst_reg[DG * SFPI_TILE_ROWS + fb + 1];
        if constexpr (SCALE) {
            ge = ge * s;
            go = go * s;
        }
#pragma GCC unroll 4
        for (uint32_t k = 0; k < SFPI_FACE_ROWS; k += 2) {
            sfpi::vFloat z0 = sfpi::dst_reg[DZ * SFPI_TILE_ROWS + fb + k];
            sfpi::vFloat z1 = sfpi::dst_reg[DZ * SFPI_TILE_ROWS + fb + k + 1];
            sfpi::vFloat r0 = sfpi::dst_reg[DR * SFPI_TILE_ROWS + fb + k];
            sfpi::vFloat r1 = sfpi::dst_reg[DR * SFPI_TILE_ROWS + fb + k + 1];
            sfpi::vFloat o0 = z0 * ge + r0;
            sfpi::vFloat o1 = z1 * go + r1;
            if constexpr (FP32_DEST) {
                sfpi::dst_reg[DO * SFPI_TILE_ROWS + fb + k] = o0;
                sfpi::dst_reg[DO * SFPI_TILE_ROWS + fb + k + 1] = o1;
            } else {
                sfpi::dst_reg[DO * SFPI_TILE_ROWS + fb + k] =
                    sfpi::convert<sfpi::vFloat16b>(o0, sfpi::RoundMode::Nearest);
                sfpi::dst_reg[DO * SFPI_TILE_ROWS + fb + k + 1] =
                    sfpi::convert<sfpi::vFloat16b>(o1, sfpi::RoundMode::Nearest);
            }
        }
    }
}

// Same, gate loaded only from faces 0 / 1 (a row broadcast makes face 2 == face 0 and face 3 == face 1 column-wise):
// 4 gate loads per tile instead of 8.
template <uint32_t DZ, uint32_t DR, uint32_t DG, uint32_t DO, bool SCALE, bool FP32_DEST>
inline void addcmul_bcast_lreg2(const uint32_t scalar_bits) {
    sfpi::vFloat s;
    if constexpr (SCALE) {
        s = ckernel::sfpu::Converter::as_float(scalar_bits);
    }
#pragma GCC unroll 2
    for (uint32_t c = 0; c < 2; ++c) {  // column half: faces c and c + 2
        sfpi::vFloat ge = sfpi::dst_reg[DG * SFPI_TILE_ROWS + c * SFPI_FACE_ROWS];
        sfpi::vFloat go = sfpi::dst_reg[DG * SFPI_TILE_ROWS + c * SFPI_FACE_ROWS + 1];
        if constexpr (SCALE) {
            ge = ge * s;
            go = go * s;
        }
#pragma GCC unroll 2
        for (uint32_t h = 0; h < 2; ++h) {
            const uint32_t fb = (c + 2 * h) * SFPI_FACE_ROWS;
#pragma GCC unroll 4
            for (uint32_t k = 0; k < SFPI_FACE_ROWS; k += 2) {
                sfpi::vFloat z0 = sfpi::dst_reg[DZ * SFPI_TILE_ROWS + fb + k];
                sfpi::vFloat z1 = sfpi::dst_reg[DZ * SFPI_TILE_ROWS + fb + k + 1];
                sfpi::vFloat r0 = sfpi::dst_reg[DR * SFPI_TILE_ROWS + fb + k];
                sfpi::vFloat r1 = sfpi::dst_reg[DR * SFPI_TILE_ROWS + fb + k + 1];
                sfpi::vFloat o0 = z0 * ge + r0;
                sfpi::vFloat o1 = z1 * go + r1;
                if constexpr (FP32_DEST) {
                    sfpi::dst_reg[DO * SFPI_TILE_ROWS + fb + k] = o0;
                    sfpi::dst_reg[DO * SFPI_TILE_ROWS + fb + k + 1] = o1;
                } else {
                    sfpi::dst_reg[DO * SFPI_TILE_ROWS + fb + k] =
                        sfpi::convert<sfpi::vFloat16b>(o0, sfpi::RoundMode::Nearest);
                    sfpi::dst_reg[DO * SFPI_TILE_ROWS + fb + k + 1] =
                        sfpi::convert<sfpi::vFloat16b>(o1, sfpi::RoundMode::Nearest);
                }
            }
        }
    }
}

// Full (per-element) gate, immediate addresses: 3 SFPLOAD + [SFPMUL] + SFPMAD + SFPSTORE per row. SCALE keeps
// addcmul_tile's evaluation order (s * Z first), so it is bit-identical to addcmul_tile for every s.
template <uint32_t DZ, uint32_t DR, uint32_t DG, uint32_t DO, bool SCALE, bool FP32_DEST>
inline void addcmul_full_imm(const uint32_t scalar_bits) {
    sfpi::vFloat s;
    if constexpr (SCALE) {
        s = ckernel::sfpu::Converter::as_float(scalar_bits);
    }
#pragma GCC unroll 16
    for (uint32_t k = 0; k < SFPI_TILE_ROWS; k += 2) {
        sfpi::vFloat z0 = sfpi::dst_reg[DZ * SFPI_TILE_ROWS + k];
        sfpi::vFloat z1 = sfpi::dst_reg[DZ * SFPI_TILE_ROWS + k + 1];
        sfpi::vFloat g0 = sfpi::dst_reg[DG * SFPI_TILE_ROWS + k];
        sfpi::vFloat g1 = sfpi::dst_reg[DG * SFPI_TILE_ROWS + k + 1];
        sfpi::vFloat r0 = sfpi::dst_reg[DR * SFPI_TILE_ROWS + k];
        sfpi::vFloat r1 = sfpi::dst_reg[DR * SFPI_TILE_ROWS + k + 1];
        if constexpr (SCALE) {
            z0 = s * z0;
            z1 = s * z1;
        }
        sfpi::vFloat o0 = z0 * g0 + r0;
        sfpi::vFloat o1 = z1 * g1 + r1;
        if constexpr (FP32_DEST) {
            sfpi::dst_reg[DO * SFPI_TILE_ROWS + k] = o0;
            sfpi::dst_reg[DO * SFPI_TILE_ROWS + k + 1] = o1;
        } else {
            sfpi::dst_reg[DO * SFPI_TILE_ROWS + k] = sfpi::convert<sfpi::vFloat16b>(o0, sfpi::RoundMode::Nearest);
            sfpi::dst_reg[DO * SFPI_TILE_ROWS + k + 1] = sfpi::convert<sfpi::vFloat16b>(o1, sfpi::RoundMode::Nearest);
        }
    }
}

// out = P * s + R (SCALE) or P + R, P = Z * g already in DEST (the FPU product, exact for tf32 x bf16 at HiFi2+).
// 2 SFPLOAD + 1 SFPMAD + 1 SFPSTORE per row; one rounding of the exact s * Z * g + R.
template <uint32_t DP, uint32_t DR, uint32_t DO, bool SCALE, bool FP32_DEST>
inline void add_scaled_product(const uint32_t scalar_bits) {
    sfpi::vFloat s;
    if constexpr (SCALE) {
        s = ckernel::sfpu::Converter::as_float(scalar_bits);
    }
#pragma GCC unroll 16
    for (uint32_t k = 0; k < SFPI_TILE_ROWS; k += 2) {
        sfpi::vFloat p0 = sfpi::dst_reg[DP * SFPI_TILE_ROWS + k];
        sfpi::vFloat p1 = sfpi::dst_reg[DP * SFPI_TILE_ROWS + k + 1];
        sfpi::vFloat r0 = sfpi::dst_reg[DR * SFPI_TILE_ROWS + k];
        sfpi::vFloat r1 = sfpi::dst_reg[DR * SFPI_TILE_ROWS + k + 1];
        sfpi::vFloat o0, o1;
        if constexpr (SCALE) {
            o0 = p0 * s + r0;
            o1 = p1 * s + r1;
        } else {
            o0 = p0 + r0;
            o1 = p1 + r1;
        }
        if constexpr (FP32_DEST) {
            sfpi::dst_reg[DO * SFPI_TILE_ROWS + k] = o0;
            sfpi::dst_reg[DO * SFPI_TILE_ROWS + k + 1] = o1;
        } else {
            sfpi::dst_reg[DO * SFPI_TILE_ROWS + k] = sfpi::convert<sfpi::vFloat16b>(o0, sfpi::RoundMode::Nearest);
            sfpi::dst_reg[DO * SFPI_TILE_ROWS + k + 1] = sfpi::convert<sfpi::vFloat16b>(o1, sfpi::RoundMode::Nearest);
        }
    }
}

// ------------------------------------------------------------------------------------------------------------------
// SFPLOADMACRO variant (raw LLK). Row-broadcast gate held in LREGs; per SFPU row one plain SFPLOAD of Z and one
// SFPLOADMACRO of R that schedules  R = Z * g + R  on the MAD unit and the store back to R's DEST row:
//
//   t | Load            | MAD                        | Store
//   0 | z_e = Z[k]      |                            |
//   1 | [r_e] = R[k]    |                            |
//   2 | z_o = Z[k+1]    | [r_e] = z_e * g_e + r_e    |
//   3 | [r_o] = R[k+1]  |                            | (r_e -> R[k])
//   4 | (next z_e)      | [r_o] = z_o * g_o + r_o    |
//   5 |                 |                            | (r_o -> R[k+1])
//
// 2 issued SFPU instructions per row (vs 4: load, load, mad, store), replayed from the replay buffer with the DEST
// counter advancing by ADDR_MOD_6 (+2 per R load). Even / odd lane groups (column parity) need their own gate LREG,
// so two instruction templates: T0 = mad(z_e, g_e, VD), T1 = mad(z_o, g_o, VD). The result lands in R's slot.
constexpr uint32_t LZE = 0, LRE = 1, LGE = 2, LGO = 3, LZO = 4, LRO = 5, LS = 6;

inline void addcmul_macro_init() {
    // ADDR_MOD_7: no increment (gate / Z loads); ADDR_MOD_6: dest += 2 (each R macro load closes a row).
    ckernel::addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}}.set(ckernel::ADDR_MOD_7);
    ckernel::addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 2}}.set(ckernel::ADDR_MOD_6);
    // InstructionTemplate[0] / [1]: VC := VD (the loaded R), result -> VD.
    TTI_SFPMAD(LZE, LGE, 0, 12, 0);
    TTI_SFPMAD(LZO, LGO, 0, 13, 0);
    // Macro 0 -> template 0, Macro 1 -> template 1: MAD right away, store VD two instructions later.
#pragma GCC unroll 2
    for (uint32_t m = 0; m < 2; ++m) {
        const uint32_t simple_bits = 0;
        const uint32_t mad_bits = (0 << 3) | (4 + m);
        const uint32_t round_bits = 0;
        const uint32_t store_bits = (2 << 3) | 3;
        TT_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, (mad_bits << 8) | simple_bits);
        TT_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, (store_bits << 8) | round_bits);
        TT_SFPCONFIG(0, 4 + m, 0);
    }
    // Misc: StoreMod0 DEFAULT, UsesLoadMod0ForStore {1,1}, UnitDelayKind {1,1} (WaitForElapsedInstructions).
    TTI_SFPCONFIG(0x330, 8, 1);
}

// Z at slot DZ, R at DR (result written there), row-broadcast gate at DG. DEST base counter must be 0 on entry.
template <uint32_t DZ, uint32_t DR, uint32_t DG, bool SCALE>
inline void addcmul_macro(const uint32_t scalar_bits) {
    constexpr uint32_t z_off = (DZ * SFPI_TILE_ROWS) << 1;
    constexpr uint32_t r_off = (DR * SFPI_TILE_ROWS) << 1;
    constexpr uint32_t g_off = (DG * SFPI_TILE_ROWS) << 1;
    static_assert(DG >= 1, "gate offsets are relative to the advancing DEST counter");
    if constexpr (SCALE) {
        TT_SFPLOADI(LS, sfpi::SFPLOADI_MOD0_LOWER, scalar_bits & 0xffff);
        TT_SFPLOADI(LS, sfpi::SFPLOADI_MOD0_UPPER, scalar_bits >> 16);
    }
    lltt::record(0, 4);
    TTI_SFPLOAD(LZE, 0, ckernel::ADDR_MOD_7, z_off);
    TTI_SFPLOADMACRO((0 << 2) | (LRE & 3), 0, ckernel::ADDR_MOD_6, r_off | (LRE >> 2));
    TTI_SFPLOAD(LZO, 0, ckernel::ADDR_MOD_7, z_off);
    TTI_SFPLOADMACRO((1 << 2) | (LRO & 3), 0, ckernel::ADDR_MOD_6, r_off | (LRO >> 2));
#pragma GCC unroll 4
    for (uint32_t f = 0; f < 4; ++f) {
        // The counter sits at face f's first row: the gate row of this face's column half, relative to it.
        constexpr uint32_t face_rows = SFPI_FACE_ROWS << 1;
        const uint32_t g_addr = g_off + (f & 1) * face_rows - f * face_rows;
        TTI_SFPNOP;  // the previous face's last MAD has read g_o
        TT_SFPLOAD(LGE, 0, ckernel::ADDR_MOD_7, g_addr);
        TT_SFPLOAD(LGO, 0, ckernel::ADDR_MOD_7, g_addr + 2);
        if constexpr (SCALE) {
            TTI_SFPMAD(LGE, LS, ckernel::p_sfpu::LCONST_0, LGE, 0);
            TTI_SFPMAD(LGO, LS, ckernel::p_sfpu::LCONST_0, LGO, 0);
            TTI_SFPNOP;
        }
#pragma GCC unroll 4
        for (uint32_t m = 0; m < SFPI_FACE_ROWS / 2; ++m) {
            lltt::replay(0, 4);
        }
    }
    TTI_SFPNOP;
    TTI_SFPNOP;
    TTI_SFPNOP;
}

// Full (per-element) gate: per row SFPLOAD z, SFPLOAD g, SFPLOADMACRO r -> 3 issued instructions per row (vs 5-6).
// The templates read the gate from LGE / LGO, which the plain loads refresh every row. s == 1 only.
template <uint32_t DZ, uint32_t DR, uint32_t DG>
inline void addcmul_macro_full() {
    constexpr uint32_t z_off = (DZ * SFPI_TILE_ROWS) << 1;
    constexpr uint32_t r_off = (DR * SFPI_TILE_ROWS) << 1;
    constexpr uint32_t g_off = (DG * SFPI_TILE_ROWS) << 1;
    lltt::record(0, 6);
    TTI_SFPLOAD(LZE, 0, ckernel::ADDR_MOD_7, z_off);
    TTI_SFPLOAD(LGE, 0, ckernel::ADDR_MOD_7, g_off);
    TTI_SFPLOADMACRO((0 << 2) | (LRE & 3), 0, ckernel::ADDR_MOD_6, r_off | (LRE >> 2));
    TTI_SFPLOAD(LZO, 0, ckernel::ADDR_MOD_7, z_off);
    TTI_SFPLOAD(LGO, 0, ckernel::ADDR_MOD_7, g_off);
    TTI_SFPLOADMACRO((1 << 2) | (LRO & 3), 0, ckernel::ADDR_MOD_6, r_off | (LRO >> 2));
#pragma GCC unroll 16
    for (uint32_t m = 0; m < SFPI_TILE_ROWS / 2; ++m) {
        lltt::replay(0, 6);
    }
    TTI_SFPNOP;
    TTI_SFPNOP;
    TTI_SFPNOP;
}

}  // namespace epi
