// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// MXFP4 codes -> bfp8 tiles, on the PACK thread's SFPU, in the packer's half of DEST, while MATH runs a matmul in the
// other half. Unit (4608 B in L1 = 8 tiles x 576 B): codes (1024 32-bit words, 8 codes a word), then 8 x 64 B of
// exponents. Out: 8 bfp8 tiles (8704 B). A half of DEST holds three areas of 80 rows (codes 64, exponents 8, 8 unused),
// used in turn: the SFPU decodes unit k in its area c(k) (the even elements' bytes in place, the odd ones' into o(k) =
// c(k - 1), packed by then) while the packer takes unit k - 1 and the unpacker fills c(k + 1) = o(k - 1).
#pragma once
#include <cstdint>
#ifndef MX_SYNC1
#define MX_SYNC1 tensix_sync()
#endif
#ifndef MX_SYNC2
#define MX_SYNC2                                                         \
    TTI_STALLWAIT(ckernel::p_stall::STALL_TDMA, ckernel::p_stall::PACK); \
    ckernel::tensix_sync()
#endif
namespace mx {
#ifdef MX_RING
#ifndef MX_ABL
#define MX_ABL "mx_abl"
#endif
constexpr uint32_t abl = get_named_compile_time_arg_val(MX_ABL);  // LAB, timing only: 1 no SFPU work, 2 no pack either
#else
constexpr uint32_t abl = 0;
#endif
constexpr uint32_t loops = abl == 1 ? 0 : abl >= 10 ? abl - 10 : 8;
// LAB: cycles a thread spends in each phase (lap(i) books the time since the last lap), reported by the profiler
#ifdef MX_RING
constexpr bool prof = get_named_compile_time_arg_val("mx_prof") != 0;
#else
constexpr bool prof = false;
#endif
uint32_t lap_t[8] = {}, lap_last = 0;
inline __attribute__((always_inline)) void lap(uint32_t i, bool sync = false) {
    if constexpr (prof) {
        if (sync) {
            ckernel::tensix_sync();
        }
        const uint32_t now = *reinterpret_cast<volatile uint32_t tt_reg_ptr*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
        lap_t[i] += now - lap_last;
        lap_last = now;
    }
}
constexpr uint32_t sem_free = ckernel::semaphore::FPU_SFPU, sem_landed = ckernel::semaphore::UNPACK_MATH_DONE;
constexpr uint32_t unit_tiles = 8, area_rows = 80;
// Area of unit k's codes, by k % 3
constexpr uint32_t code_area(uint32_t k) { return (k % 3 == 0 ? 0 : k % 3 == 1 ? 2 : 1) * area_rows; }
#ifdef TRISC_PACK
#define MX_SHL(d, c, n) TTI_SFPSHFT((n) & 0xfff, c, d, 5)
#define MX_AND(d, c) TTI_SFPAND(0, c, d, 0)
#define MX_ADD(d, c) TTI_SFPIADD(0, c, d, 4)
#define MX_RSUB(d, c) TTI_SFPIADD(0, c, d, 6)
inline void lconst(uint32_t reg, uint32_t v) {
    TT_SFPLOADI(0, 10, v & 0xffff);
    TT_SFPLOADI(0, 8, v >> 16);
    TT_SFPCONFIG(0, reg, 0);
}
inline void decode_begin() {
    lconst(12, 0x11111111);
    lconst(13, 0x78787878);
    lconst(14, 0xF0F0F0F0);
    // SFPU address modifiers of this thread: 6 steps DEST by 2, 7 stays
    TTI_SETC16(ADDR_MOD_DST_SEC6_DestIncr_ADDR32, 2);
    TTI_SETC16(ADDR_MOD_DST_SEC7_DestIncr_ADDR32, 0);
    TTI_REPLAY(0, 17, 0, 1);
    MX_SHL(1, 0, -2);
    MX_AND(1, 0);
    MX_AND(1, 12);
    MX_SHL(2, 1, 1);
    MX_AND(2, 0);
    MX_ADD(2, 1);
    MX_SHL(1, 1, 3);
    MX_ADD(2, 1);
    MX_SHL(3, 2, -1);
    MX_AND(3, 13);
    MX_SHL(2, 2, 3);
    MX_AND(2, 13);
    MX_SHL(4, 0, 4);
    MX_AND(4, 14);
    MX_AND(0, 14);
    MX_RSUB(3, 0);
    MX_RSUB(2, 4);
}
// One tile: 64 B of exponents (row T of the 16 at Exps), then 16 rows of bytes
template <uint32_t Row, uint32_t Exps, uint32_t T, bool Last>
inline __attribute__((always_inline)) void pack_one() {
    TTI_SETADCZW(ckernel::p_setadc::PAC, 0, 0, Exps / 64, Exps % 64 / 16, 0b0011);
    TTI_SETADC(ckernel::p_setadc::PAC, ckernel::p_setadc::CH_0, ckernel::p_setadc::SET_Y, T);
    TTI_PACR(0, 0, 0, ADDR_MOD_1, 0, 0, 1, 0, 0, 0, 0, 0);
    TTI_SETADCZW(ckernel::p_setadc::PAC, 0, 0, Row / 64, Row % 64 / 16, 0b0011);
    TTI_PACR(0, 0, 0, ADDR_MOD_0, 0, 0, 15, 0, 0, 0, 0, 0);
    TTI_PACR(0, 0, 0, ADDR_MOD_0, 0, 0, 15, 0, 0, 0, 0, 0);
    TTI_PACR(0, 0, 0, ADDR_MOD_0, 0, 0, 15, 0, 0, 0, 0, 0);
    TTI_PACR(0, 0, 0, ADDR_MOD_1, 0, 0, 15, 0, 0, 0, 0, Last);
}
template <uint32_t Codes, uint32_t Odd>
inline __attribute__((always_inline)) void sfpu_quarter() {
#pragma GCC unroll 8
    for (uint32_t i = 0; i < loops; ++i) {
        TTI_SFPLOAD(0, 4, ADDR_MOD_7, Codes);
        TTI_REPLAY(0, 17, 0, 0);
        TTI_SFPSTORE(3, 4, ADDR_MOD_7, Odd);
        TTI_SFPSTORE(2, 4, ADDR_MOD_6, Codes);
    }
}
template <uint32_t Codes, uint32_t Odd, uint32_t Q>
inline __attribute__((always_inline)) void pack_quarter() {
    TTI_STALLWAIT(ckernel::p_stall::STALL_PACK, ckernel::p_stall::WAIT_SFPU);
    pack_one<Codes + 16 * Q, Codes + 64, 2 * Q, false>();
    pack_one<Odd + 16 * Q, Codes + 64, 2 * Q + 1, Q == 3>();
}
// `between()`: once unit k - 1 is packed and the SFPU is done with this unit's first quarter
template <uint32_t K, class F>
__attribute__((noinline)) void decode_unit(F between) {
    constexpr uint32_t c = code_area(K), o = code_area(K + 2);
    sfpu_quarter<c, o>();
    between();
    pack_quarter<c, o, 0>();
    sfpu_quarter<c, o>();
    pack_quarter<c, o, 1>();
    sfpu_quarter<c, o>();
    pack_quarter<c, o, 2>();
    sfpu_quarter<c, o>();
    pack_quarter<c, o, 3>();
    TTI_SETRWC(ckernel::p_setrwc::CLR_NONE, 0, 0, 0, 0, ckernel::p_setrwc::SET_D);
}
// n units into `cb` (the packer set up for Int32 -> Int32)
inline void decode_units(uint32_t cb, uint32_t n) {
    MX_SYNC2;
    lap(1);                             // PACK: own output packed
    ckernel::semaphore_post(sem_free);  // the first two units' areas are free: the unpacker may fill them
    if (n > 1) {
        ckernel::semaphore_post(sem_free);
    }
    uint32_t area = 0;
    for (uint32_t k = 0; k < n; ++k) {
        lap(3);  // PACK: decode and pack
        while (ckernel::semaphore_read(sem_landed) == 0) {
        }
        ckernel::semaphore_get(sem_landed);
        lap(2);  // PACK: the unit's landing
        auto between = [&] {
            TTI_STALLWAIT(
                ckernel::p_stall::STALL_SYNC | ckernel::p_stall::STALL_CFG | ckernel::p_stall::STALL_THCON,
                ckernel::p_stall::PACK);
            if (k != 0) {
                llk_push_tiles(cb, unit_tiles);
                if (k + 1 < n) {
                    TTI_SEMPOST(ckernel::semaphore::t6_sem(sem_free));
                }
            }
            llk_wait_for_free_tiles(cb, unit_tiles);
            hal_lib::program_packer_destination(get_local_cb_interface(cb).fifo_wr_ptr - 1);
        };
        if (area == 0) {
            decode_unit<0>(between);
        } else if (area == 1) {
            decode_unit<1>(between);
        } else {
            decode_unit<2>(between);
        }
        area = area == 2 ? 0 : area + 1;
    }
    TTI_STALLWAIT(ckernel::p_stall::STALL_TDMA, ckernel::p_stall::PACK);
    ckernel::tensix_sync();
    llk_push_tiles(cb, unit_tiles);
    lap(3);
}
#endif
#ifdef TRISC_UNPACK
// One unit from L1 into DEST rows [dst_row, dst_row + 80) (the last 8: whatever follows it in L1) between two matmul
// calls, then the matmul's unpack state back.
inline void raw_to_dest(uint32_t addr, uint32_t dst_row, uint32_t wsrc, uint32_t wdst, uint32_t transpose) {
    using namespace ckernel;
    using namespace ckernel::unpacker;
    volatile uint32_t tt_reg_ptr* cfg = get_cfg_pointer();
    while (semaphore_read(semaphore::UNPACK_SYNC) != 0) {
    }
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::UNPACK0);
    cfg_reg_rmw_tensix<THCON_SEC0_REG0_TileDescriptor_ADDR32, 0, 0x0f>(8);
    cfg_reg_rmw_tensix<THCON_SEC0_REG2_Out_data_format_RMW>(8);
    cfg_reg_rmw_tensix<THCON_SEC0_REG2_Haloize_mode_RMW>(0);
    TTI_SETC16(SRCA_SET_Base_ADDR32, 0);
    TT_SETDMAREG(
        0,
        LOWER_HALFWORD(canonical_unpA_z_stride(8) << UNP0_ADDR_CTRL_ZW_REG_1_Zstride_SHAMT),
        0,
        LO_16(p_gpr_unpack::TMP_LO));
    TTI_WRCFG(p_gpr_unpack::TMP_LO, p_cfg::WRCFG_32b, UNP0_ADDR_CTRL_ZW_REG_1_Zstride_ADDR32);
    if (unp_cfg_context == 0) {
        cfg_reg_rmw_tensix<THCON_SEC0_REG2_Unpack_if_sel_cntx0_RMW>(1);
        cfg_reg_rmw_tensix<THCON_SEC0_REG5_Dest_cntx0_address_RMW>(16 * (4 + dst_row));
        cfg[THCON_SEC0_REG3_Base_address_ADDR32] = addr - 1;
    } else {
        cfg_reg_rmw_tensix<THCON_SEC0_REG2_Unpack_if_sel_cntx1_RMW>(1);
        cfg_reg_rmw_tensix<THCON_SEC0_REG5_Dest_cntx1_address_RMW>(16 * (4 + dst_row));
        cfg[THCON_SEC0_REG3_Base_cntx1_address_ADDR32] = addr - 1;
    }
    semaphore_post(semaphore::UNPACK_SYNC);
    TTI_SETADCXX(p_setadc::UNP_A, 256 - 1, 0);
    TTI_SETADCZW(p_setadc::UNP_A, 0, 0, 0, 0, 0b1111);
    TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG | p_stall::THCON);
#pragma GCC unroll 5
    for (int f = 0; f < 5; ++f) {
        TTI_UNPACR(p_srcs::SrcA, 0b00010001, 0, 0, 0, 1, 0, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
    }
    TTI_STALLWAIT(p_stall::STALL_SYNC | p_stall::STALL_CFG, p_stall::UNPACK0);
    MX_SYNC1;
    TTI_SEMPOST(semaphore::t6_sem(sem_landed));
    if (unp_cfg_context == 0) {
        cfg_reg_rmw_tensix<THCON_SEC0_REG2_Unpack_if_sel_cntx0_RMW>(0);
        cfg_reg_rmw_tensix<THCON_SEC0_REG5_Dest_cntx0_address_RMW>(4 * 16);
    } else {
        cfg_reg_rmw_tensix<THCON_SEC0_REG2_Unpack_if_sel_cntx1_RMW>(0);
        cfg_reg_rmw_tensix<THCON_SEC0_REG5_Dest_cntx1_address_RMW>(4 * 16);
    }
    TT_SETDMAREG(
        0,
        LOWER_HALFWORD(canonical_unpA_z_stride(wdst) << UNP0_ADDR_CTRL_ZW_REG_1_Zstride_SHAMT),
        0,
        LO_16(p_gpr_unpack::TMP_LO));
    TTI_WRCFG(p_gpr_unpack::TMP_LO, p_cfg::WRCFG_32b, UNP0_ADDR_CTRL_ZW_REG_1_Zstride_ADDR32);
    TTI_SETC16(SRCA_SET_Base_ADDR32, 4);
    cfg_reg_rmw_tensix<THCON_SEC0_REG2_Haloize_mode_RMW>(transpose);
    cfg_reg_rmw_tensix<THCON_SEC0_REG0_TileDescriptor_ADDR32, 0, 0x0f>(wsrc & 15);
    cfg_reg_rmw_tensix<THCON_SEC0_REG2_Out_data_format_RMW>(wdst & 15);
    TTI_SETADCXX(p_setadc::UNP_A, 1024 - 1, 0);
    TTI_SETADCZW(p_setadc::UNP_A, 0, 0, 0, 0, 0b1111);
    t6_semaphore_get(semaphore::UNPACK_SYNC);
}
#endif
}  // namespace mx
