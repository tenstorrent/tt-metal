// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Bring-up fork (deepseek_v41_flash_d_p IX.6, option qk_blocked_mac; needs qk_transposed): the S^T gate MAC of one
// score tile as ONE blocked call instead of one standard mul_tiles_bcast_rows a head.
//
//   dest[0] += sum_h qk[h] * w[h]   (qk[h]: head h's fp32 relu tile in cb_qk; w[h]: its row-0 gate tile in cb_w)
//
// The standard path (32 x mul_tiles_bcast_rows) unpacks each head's operands face by face (4 SrcA + 4 SrcB faces, a
// dvalid handshake each) under its own unpack-context handshake, ~47 unpacker cycles a head (IL.1 zones, call-overhead
// bound). Here one unpack context covers every head of the tile: per head one whole-tile SrcA unpack (the 1024 values
// of qk[h], faces at SrcA rows 0 / 16 / 32 / 48) and one SrcB unpack of the gate tile's first row of faces (faces 0 / 1
// at SrcB rows 0 / 16), each tile reached by stepping the L1 W counter (as the blocked bcast-col sub of SDPA does).
// The math thread issues the SAME ELWMUL row-broadcast instructions as the standard MOP, in the same head order and
// the same fidelity phases a head: face f reads SrcA rows 16 f.. and the gate row at SrcB row 16 (f % 2), so every
// DEST value sees the same sequence of MACs: the bytes of the standard path (checked by the IX.6 probe).

#include <cstdint>

#include "api/compute/common.h"

#if defined(TRISC_UNPACK)
#include "experimental/llk_unpack_AB_sub_bcast_col_custom_api.h"  // (brings the unpack LLK internals used below)
#endif
#if defined(TRISC_MATH)
#include "experimental/llk_math_eltwise_binary_custom_api.h"  // (brings the math LLK internals used below)
#endif

namespace indexer_gate_mac_rows {

#if defined(TRISC_UNPACK)
/** After the standard llk_unpack_AB_init<ROW>: SrcA unpacks a whole tile (1024 values), SrcB the gate tile's first
 *  row of faces (512 values: faces 0 and 1). (Transient: every later unpack init sets its own x span.) */
inline void unpack_init() {
    cfg_reg_rmw_tensix<THCON_SEC0_REG2_Haloize_mode_RMW>(0);  // no transpose within the face
    TT_SETADCXX(p_setadc::UNP0, 4 * FACE_R_DIM * FACE_C_DIM - 1, 0x0);
    TT_SETADCXX(p_setadc::UNP1, 2 * FACE_R_DIM * FACE_C_DIM - 1, 0x0);
}

/** Unpack `heads` (qk, gate) pairs, head h = tiles (tile_a + h, tile_b + h), in one unpack context. */
inline void unpack(uint32_t cb_a, uint32_t cb_b, uint32_t tile_a, uint32_t tile_b, uint32_t heads) {
    const uint32_t id_a = get_operand_id(cb_a);
    const uint32_t id_b = get_operand_id(cb_b);
    const uint32_t address_a =
        get_local_cb_interface(id_a).fifo_rd_ptr - 1 + get_local_cb_interface(id_a).fifo_page_size * tile_a;
    const uint32_t address_b =
        get_local_cb_interface(id_b).fifo_rd_ptr - 1 + get_local_cb_interface(id_b).fifo_page_size * tile_b;

    TTI_SETADCZW(0b011, 0, 0, 0, 0, 0b1111);  // reset counters
    volatile uint32_t tt_reg_ptr* cfg = get_cfg_pointer();
    wait_for_next_context(2);
    _llk_unpack_configure_addresses_(address_a, address_b, cfg);
    semaphore_post(semaphore::UNPACK_SYNC);
    TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG);
    for (uint32_t h = 0; h < heads; ++h) {
        // the gate row (faces 0 / 1 of w[h]) into SrcB, then qk[h] whole into SrcA; each sets its dvalid
        TTI_UNPACR(p_srcs::SrcB, 0b00000000, 0, 0, 0, 1, 1 /*dvalid*/, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
        TTI_UNPACR(p_srcs::SrcA, 0b00000000, 0, 0, 0, 1, 1 /*dvalid*/, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
        TTI_INCADCZW(p_setadc::UNP_A, 0, 0, 1, 0);  // L1: the next tile (W += 1)
        TTI_INCADCZW(p_setadc::UNP_B, 0, 0, 1, 0);
    }
    t6_semaphore_get(semaphore::UNPACK_SYNC);
    switch_config_context(unp_cfg_context);
}
#endif

#if defined(TRISC_MATH)
/** `heads` row-broadcast ELWMULs MAC'd into DEST tile 0 (after the standard ELWMUL ROW init, which sets the zero
 *  flag and the SrcA dvalid behaviour; this programs its own ADDR_MOD 1 / 2 / 4 / 5 every call). */
template <ckernel::MathFidelity math_fidelity>
inline void math(uint32_t heads) {
    // ADDR_MOD_1: 8 rows on, the same gate row; _2: the face's second half, then the odd face's gate row (SrcB 16);
    // _5: the same, back to the even face's gate row (SrcB 0, 6-bit wrap); _4: a non-final fidelity phase's end:
    // SrcA / SrcB / DEST back to the tile start, the next phase.
    addr_mod_t{.srca = {.incr = 8}, .srcb = {.incr = 0}, .dest = {.incr = 8}}.set(ADDR_MOD_1);
    addr_mod_t{.srca = {.incr = 8}, .srcb = {.incr = 16}, .dest = {.incr = 8}}.set(ADDR_MOD_2);
    addr_mod_t{.srca = {.incr = 8}, .srcb = {.incr = 0x3F & -16}, .dest = {.incr = 8}}.set(ADDR_MOD_5);
    constexpr uint32_t num_phases = is_high_fidelity(math_fidelity) ? to_underlying(math_fidelity) : 1;
    if constexpr (num_phases > 1) {
        addr_mod_t{
            .srca = {.incr = 0, .clr = 1},
            .srcb = {.incr = 0, .clr = 1},
            .dest = {.incr = 0, .clr = 1},
            .fidelity = {.incr = 1},
        }
            .set(ADDR_MOD_4);
    }
    math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(0);
    math::clear_dst_reg_addr();
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_ABD_F);
    for (uint32_t h = 0; h < heads; ++h) {
        for (uint32_t phase = 0; phase < num_phases; ++phase) {
            // face 0 (SrcB row 0) -> face 1 (row 16) -> face 2 (row 0) -> face 3 (row 16)
            TTI_ELWMUL(p_setrwc::CLR_NONE, 0, p_elwise::SRCB_BCAST_ROW, ADDR_MOD_1, 0);
            TTI_ELWMUL(p_setrwc::CLR_NONE, 0, p_elwise::SRCB_BCAST_ROW, ADDR_MOD_2, 0);
            TTI_ELWMUL(p_setrwc::CLR_NONE, 0, p_elwise::SRCB_BCAST_ROW, ADDR_MOD_1, 0);
            TTI_ELWMUL(p_setrwc::CLR_NONE, 0, p_elwise::SRCB_BCAST_ROW, ADDR_MOD_5, 0);
            TTI_ELWMUL(p_setrwc::CLR_NONE, 0, p_elwise::SRCB_BCAST_ROW, ADDR_MOD_1, 0);
            TTI_ELWMUL(p_setrwc::CLR_NONE, 0, p_elwise::SRCB_BCAST_ROW, ADDR_MOD_2, 0);
            TTI_ELWMUL(p_setrwc::CLR_NONE, 0, p_elwise::SRCB_BCAST_ROW, ADDR_MOD_1, 0);
            if (num_phases > 1 && phase + 1 < num_phases) {
                TTI_ELWMUL(p_setrwc::CLR_NONE, 0, p_elwise::SRCB_BCAST_ROW, ADDR_MOD_4, 0);
            } else {
                TTI_ELWMUL(p_setrwc::CLR_NONE, 0, p_elwise::SRCB_BCAST_ROW, ADDR_MOD_1, 0);
            }
        }
        // release this head's SrcA / SrcB banks; counters (and the fidelity phase) back to the tile start
        TTI_SETRWC(p_setrwc::CLR_AB, 0, 0, 0, 0, p_setrwc::SET_ABD_F);
    }
    math::clear_dst_reg_addr();
}
#endif

}  // namespace indexer_gate_mac_rows
