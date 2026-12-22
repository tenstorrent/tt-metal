// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once
#ifdef TRISC_UNPACK
#include "llk_unpack_common.h"
#include "ckernel_template.h"
// ROW_BFP4: the gathered staging block [K_CHUNK rows' exponents | their nibbles] is a row-major bfloat4_b
// tensor; the unpacker reads it by datum index with the tile descriptor x = 16, y = K_DIM / 16 groups, z = K_CHUNK
// rows: datum ((z y_dim) + y) 16 is group y of row z, its exponent byte z y_dim + y of the section. One UNPACR reads a
// face row (16 values, 1 exponent) into the next SrcA row (z += 1, SrcA row += 1); the MOP does a face: 16 of them, the
// last with SrcA valid, then SrcB valid (as the plain copy's MOP). No data-movement RISC touches the bytes.
namespace row_bfp4_unpack {
using namespace ckernel;
using namespace ckernel::unpacker;

template <uint32_t K_DIM, uint32_t K_CHUNK>
inline void init() {
    static constexpr uint32_t row = TT_OP_UNPACR(
        p_srcs::SrcA, 0b01000001 /*SrcA row += 1, z += 1*/, 0, 0, 0, 1, 0, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
    static constexpr uint32_t row_valid =
        TT_OP_UNPACR(p_srcs::SrcA, 0b01000001, 0, 0, 0, 1, 1, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
    static constexpr uint32_t srcb_valid = TT_OP_UNPACR_NOP(
        p_srcs::SrcB,
        0,
        0,
        p_unpacr_nop::SET_DVALID,
        0,
        p_unpacr_nop::WAIT_LIKE_UNPACR,
        0,
        0,
        p_unpacr_nop::UNP_ZEROSRC);
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::UNPACK);
    TTI_RDCFG(p_gpr_unpack::SR_UNPACK_UNTILIZER_STATE_0, UNP0_ADDR_CTRL_XY_REG_1_Ystride_ADDR32);
    TTI_RDCFG(p_gpr_unpack::SR_UNPACK_UNTILIZER_STATE_1, THCON_SEC0_REG5_Tile_x_dim_cntx0_ADDR32);
    TTI_RDCFG(p_gpr_unpack::SR_UNPACK_UNTILIZER_STATE_2, THCON_SEC0_REG0_TileDescriptor_ADDR32 + 1);
    cfg_reg_rmw_tensix<THCON_SEC0_REG5_Tile_x_dim_cntx0_ADDR32, 0, 0xFFFFFFFF>(16 | (16 << 16));
    cfg_reg_rmw_tensix<THCON_SEC0_REG0_TileDescriptor_ADDR32 + 1, 0, 0xFFFFFFFF>((K_DIM / 16) | (K_CHUNK << 16));
    cfg_reg_rmw_tensix<
        UNP0_ADDR_CTRL_XY_REG_1_Ystride_ADDR32,
        UNP0_ADDR_CTRL_XY_REG_1_Ystride_SHAMT,
        UNP0_ADDR_CTRL_XY_REG_1_Ystride_MASK>(16);  // one SrcA row
    TTI_SETADCXX(p_setadc::UNP_A, 16 - 1, 0x0);
    // the matmul's unpack steps tiles through the offset register (InAddr = base + offset): start from the base
    TTI_WRCFG(p_gpr::ZERO, p_cfg::WRCFG_32b, THCON_SEC0_REG7_Offset_address_ADDR32);
    TTI_WRCFG(p_gpr::ZERO, p_cfg::WRCFG_32b, THCON_SEC0_REG7_Offset_cntx1_address_ADDR32);
    TTI_NOP;
    ckernel_template mop(1, 16, row);
    // with one outer iteration the last-outer replacement is the one that applies to the 16th UNPACR: set both
    mop.set_last_inner_loop_instr(row_valid);
    mop.set_last_outer_loop_instr(row_valid);
    mop.set_end_op(srcb_valid);
    mop.program();
}

inline void uninit() {
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::UNPACK);
    TTI_WRCFG(p_gpr_unpack::SR_UNPACK_UNTILIZER_STATE_0, p_cfg::WRCFG_32b, UNP0_ADDR_CTRL_XY_REG_1_Ystride_ADDR32);
    TTI_WRCFG(p_gpr_unpack::SR_UNPACK_UNTILIZER_STATE_1, p_cfg::WRCFG_32b, THCON_SEC0_REG5_Tile_x_dim_cntx0_ADDR32);
    TTI_WRCFG(p_gpr_unpack::SR_UNPACK_UNTILIZER_STATE_2, p_cfg::WRCFG_32b, THCON_SEC0_REG0_TileDescriptor_ADDR32 + 1);
    TTI_NOP;
    TTI_SETADCXX(p_setadc::UNP_A, FACE_R_DIM * FACE_C_DIM - 1, 0x0);
    TTI_SETADCXY(0b001, 0, 0, 0, 0, 0b1010);  // ch0 / ch1 Y
    TTI_SETADCZW(0b001, 0, 0, 0, 0, 0b1111);
}

// tile (r0 / 32, g0 / 2): faces (rows r0.., group g0), (r0.., g0 + 1), (r0 + 16.., g0), (r0 + 16.., g0 + 1)
inline void tile(uint32_t base16, uint32_t r0, uint32_t g0) {
    volatile uint tt_reg_ptr* cfg = get_cfg_pointer();
    TTI_SETADCZW(0b011, 0, 0, 0, 0, 0b1111);
    wait_for_next_context(2);
    _llk_unpack_configure_single_address_(base16, cfg);
    semaphore_post(semaphore::UNPACK_SYNC);
    TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG);
    for (uint32_t f = 0; f < 4; ++f) {
        TTI_SETADCXY(0b001, 0, 0, 0, 0, 0b1000);  // SrcA row = 0
        TT_SETADC(p_setadc::UNP0, p_setadc::CH_0, p_setadc::SET_Z, r0 + (f >> 1) * 16);
        TT_SETADC(p_setadc::UNP0, p_setadc::CH_0, p_setadc::SET_Y, g0 + (f & 1));
        ckernel_template::run();
    }
    t6_semaphore_get(semaphore::UNPACK_SYNC);
    switch_config_context(unp_cfg_context);
}
}  // namespace row_bfp4_unpack
#endif

// Only the source format changes. Write ordinary BF16 K tiles so QK, PV and all
// reductions use exactly the same code and operand formats as a decoded table.
template <uint32_t Skt, uint32_t DHt>
ALWI void row_bfp4_to_tiles(uint32_t rows, uint32_t packed_view, uint32_t tiles) {
    constexpr uint32_t K_CHUNK = Skt * tt::constants::TILE_HEIGHT;
    cb_wait_front(rows, K_CHUNK);
    cb_reserve_back(tiles, Skt * DHt);
    reconfig_data_format_srca(packed_view);
    pack_reconfig_data_format(tiles);
    pack_init(tiles);
    pack_reconfig_l1_acc(0);
    copy_init(packed_view);
    UNPACK((row_bfp4_unpack::init<DHt * tt::constants::TILE_WIDTH, K_CHUNK>()));
    for (uint32_t tr = 0; tr < Skt; ++tr) {
        for (uint32_t c = 0; c < DHt; ++c) {
            tile_regs_acquire();
            UNPACK((row_bfp4_unpack::tile(
                (((get_local_cb_interface(rows).fifo_rd_ptr << 4) + 63) & ~63u) / 16 - 1, tr * 32, 2 * c)));
            MATH((llk_math_eltwise_unary_datacopy<DataCopyType::A2D, DST_ACCUM_MODE, BroadcastType::NONE, false>(
                0, packed_view)));
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, tiles);
            tile_regs_release();
        }
    }
    UNPACK((row_bfp4_unpack::uninit()));
    cb_push_back(tiles, Skt * DHt);
    cb_pop_front(rows, K_CHUNK);
}
