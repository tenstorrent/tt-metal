// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// Flat expert x injector tilizer (an x helper relay's TRISC). Each super-block (XR row tiles x super_block_tiles K
// tiles of one virtual expert) arrives as XR row-major chunks of 32 rows x 32 tiles (x_injector_reader.cpp) and leaves
// as XR x 32 bfp8 tiles, row tile major, for the relay's multicaster (x_injector_writer.cpp). Named CT args:
// x_row_major_cb (the read chunks' CB), x_super_block_cb (the tiles' CB), flat_options (XR = x_row_tiles, an x block's
// row tiles); RT: 0 super-blocks in total
#include <cstdint>
#include "api/compute/tilize.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "flat_options.hpp"

constexpr uint32_t sbt = flat_options::super_block_tiles;  // K tiles per super-block

void kernel_main() {
    constexpr uint32_t rm_cb = get_named_compile_time_arg_val("x_row_major_cb");
    constexpr uint32_t sb_cb = get_named_compile_time_arg_val("x_super_block_cb");
    constexpr uint32_t xr = flat_options::x_row_tiles;
    cb_wait_front(tt::CBIndex::c_6, 1);  // this relay's super-block count (from x_injector_reader.cpp)
    const uint32_t meta = read_tile_value(tt::CBIndex::c_6, 0, 0);
    const uint32_t num_sb = meta & 0xffff;
    const uint32_t first = (meta >> 16) & 0xff;
    const uint32_t stride = meta >> 24;
    constexpr uint32_t gathered_tiles = 32;
    cb_pop_front(tt::CBIndex::c_6, 1);
    compute_kernel_hw_startup(rm_cb, sb_cb);
    fast_tilize_init(rm_cb, sbt, sb_cb);
    // One contiguous exponent plane followed by a plane of 32 rows of BFP8 mantissas.
    // A fixed base keeps the two planes in sync as Y advances four tile columns at a time.
    static_assert(sbt % 4 == 0);
    UNPACK((
        []() {
            TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::UNPACK);
            cfg_reg_rmw_tensix<UNP0_ADDR_CTRL_ZW_REG_1_Zstride_RMW>(4 * TILE_C_DIM);
            TT_SETDMAREG(0, gathered_tiles, 0, LO_16(p_gpr_unpack::TMP0));
            TT_SETDMAREG(0, 32, 0, HI_16(p_gpr_unpack::TMP0));
            TTI_WRCFG(p_gpr_unpack::TMP0, 0, THCON_SEC0_REG0_TileDescriptor_ADDR32 + 1);
            TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::UNPACK);
        }()));
    for (uint32_t b = 0; b < num_sb; ++b) {
        cb_reserve_back(sb_cb, xr * sbt);
        for (uint32_t m = 0; m < xr; ++m) {
            cb_wait_front(rm_cb, gathered_tiles);
            PACK((llk_pack_fast_tilize_row_begin(sb_cb, m * sbt)));
            for (uint32_t col = 0; col < sbt; col += 4) {
                MATH((llk_math_wait_for_dest_available()));
                PACK((llk_packer_wait_for_math_done()));
                UNPACK((
                    [&]() {
                        volatile uint32_t tt_reg_ptr* cfg = get_cfg_pointer();
                        const uint32_t addr = get_local_cb_interface(get_operand_id(rm_cb)).fifo_rd_ptr - 1;
                        wait_for_next_context(2);
                        _llk_unpack_configure_single_address_(addr, cfg);
                        semaphore_post(semaphore::UNPACK_SYNC);
                        TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG);
                        if (col == 0) {
                            TTI_SETADCXY(p_setadc::UNP_A, 0, 0, 0, 0, 0b0011);
                            if constexpr (sbt == 16) {
                                const uint32_t segment = (first + b * stride) % flat_options::super_blocks_per_sub_block;
                                if (segment & 1) {
                                    TTI_INCADCXY(p_setadc::UNP_A, 0, 0, 4, 0);
                                    TTI_INCADCXY(p_setadc::UNP_A, 0, 0, 4, 0);
                                    TTI_INCADCXY(p_setadc::UNP_A, 0, 0, 4, 0);
                                    TTI_INCADCXY(p_setadc::UNP_A, 0, 0, 4, 0);
                                }
                            }
                        } else {
                            TTI_INCADCXY(p_setadc::UNP_A, 0, 0, 4, 0);
                        }
                        TTI_SETADCZW(p_setadc::UNP_A, 0, 0, 0, 0, 0b1111);
                        constexpr uint32_t zmask = 0x80808080;
                        TT_MOP_CFG(zmask >> 16);
                        TT_MOP(0, 31, zmask & 0xffff);
                        t6_semaphore_get(semaphore::UNPACK_SYNC);
                        switch_config_context(unp_cfg_context);
                    }()));
                MATH((llk_math_fast_tilize_block_<DST_ACCUM_MODE>(0, rm_cb, 4)));
                PACK((llk_pack_fast_tilize_row_chunk(0, sb_cb, 4)));
                MATH((llk_math_dest_section_done<DST_ACCUM_MODE>()));
                PACK((llk_pack_dest_section_done<DST_ACCUM_MODE>()));
            }
            PACK((llk_pack_fast_tilize_row_end()));
            cb_pop_front(rm_cb, gathered_tiles);
        }
        cb_push_back(sb_cb, xr * sbt);
    }
    fast_tilize_uninit(rm_cb, sb_cb, sbt);
}
