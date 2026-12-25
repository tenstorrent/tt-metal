// Routed experts, LLK level: the down projection as one MOP per block of 3 x 4 half tiles, and the gated activation with
// the routing weights on the pack thread's SFPU.
//
// Down: SrcB holds the three 16x16 activation tiles of an expert at once (rows 0-47), SrcA streams the block's 12 half
// tiles, 12 being [3 in-tiles x 4 out-tiles] in memory order. matmul_block takes 16x32 weight tiles face by face with a
// zeroing step and one call per in-tile (40 cycles a tile); a 16x32 tile has the same bytes as a 32x16 one, which
// unpacks whole. Two fidelity phases, 0 and 2: bfp4 has no low SrcA bits (phases 1, 3), and phase 2 is what brings in
// the low bits of the activation, which HiFi2 (0 and 1) drops.
#pragma once
#include <cstdint>

#ifndef X_PHASE
#define X_PHASE 2  // the second fidelity phase; 1 is plain HiFi2, for comparison
#endif

#ifdef TRISC_MATH
#include "ckernel_template.h"
#include "cmath_common.h"
namespace xp {
using namespace ckernel;

// after matmul_block_init at HiFi2: phases 0, 2 instead of 0, 1
inline void phases_0_2() {
    addr_mod_t{
        .srca = {.incr = 0, .clr = 1, .cr = 1},
        .srcb = {.incr = 0, .clr = 1, .cr = 1},
        .dest = {.incr = 0, .clr = 1, .cr = 1},
        .fidelity = {.incr = X_PHASE, .clr = 0},
    }
        .set(ADDR_MOD_5);
}

template <uint32_t ROWS>
inline void down_init() {
    // carriage returns: SrcB to the first row of activation tile k, DEST to the first row of output tile c
    if constexpr (ROWS > 8) {
        addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 8}, .dest = {.incr = 8}}.set(ADDR_MOD_0);
        addr_mod_t{.srca = {.incr = 16}, .srcb = {.incr = 0, .clr = 0, .cr = 1}, .dest = {.incr = 8}}.set(ADDR_MOD_1);
    } else {
        addr_mod_t{.srca = {.incr = 16}, .srcb = {.incr = 0}, .dest = {.incr = 16}}.set(ADDR_MOD_1);
    }
    // end of phase 0
    addr_mod_t{.srca = {.incr = 0, .clr = 1, .cr = 1}, .srcb = {.incr = 0, .clr = 0, .cr = 1}, .dest = {.incr = 0, .clr = 0, .cr = 1}, .fidelity = {.incr = X_PHASE, .clr = 0}}.set(ADDR_MOD_2);
    // next output tile
    addr_mod_t{.srca = {.incr = 0, .clr = 1, .cr = 1}, .srcb = {.incr = 0, .clr = 0, .cr = 1}, .dest = {.incr = 64, .clr = 0, .cr = 1}, .fidelity = {.incr = 0, .clr = 1}}.set(ADDR_MOD_3);
    // next activation tile, output tile 0
    addr_mod_t{.srca = {.incr = 0, .clr = 1, .cr = 1}, .srcb = {.incr = 16, .clr = 0, .cr = 1}, .dest = {.incr = 0, .clr = 1, .cr = 1}, .fidelity = {.incr = 0, .clr = 1}}.set(ADDR_MOD_4);
    // end of block
    addr_mod_t{.srca = {.incr = 0, .clr = 1, .cr = 1}, .srcb = {.incr = 0, .clr = 1, .cr = 1}, .dest = {.incr = 0, .clr = 1, .cr = 1}, .fidelity = {.incr = 0, .clr = 1}}.set(ADDR_MOD_5);
    constexpr uint32_t len = ROWS > 8 ? 7 : 3;
    load_replay_buf(ckernel::math::replay_buf_offset, len, [] {
        if constexpr (ROWS > 8) {
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_1, 0);
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_2, 0);
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_1, 0);
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
        } else {
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_1, 0);
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_2, 0);
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_1, 0);
        }
    });
    ckernel_template t(3, 4, TT_OP_REPLAY(ckernel::math::replay_buf_offset, len, 0, 0), TT_OP_MVMUL(p_setrwc::CLR_A, 0, ADDR_MOD_3, 0));
    t.set_last_inner_loop_instr(TT_OP_MVMUL(p_setrwc::CLR_A, 0, ADDR_MOD_4, 0));
    t.set_last_outer_loop_instr(TT_OP_MVMUL(p_setrwc::CLR_AB, 0, ADDR_MOD_5, 0));
    t.program();
    math::reset_counters(p_setrwc::SET_ABD_F);
}

inline void down_block() {
    math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(0);
    ckernel_template::run();
}
}  // namespace xp
#endif

#ifdef TRISC_UNPACK
#include "llk_unpack_AB_matmul.h"
namespace xp {
using namespace ckernel;

inline void down_init() {
    // the streamed tile as 32x16 (unpacked whole, contiguous tiles), the activations as three faces of a 32x32 tile
    _llk_unpack_AB_matmul_init_(0, 12, 1, 3, ckernel::DEFAULT_TENSOR_SHAPE, ckernel::make_tensor_shape(FACE_R_DIM, FACE_C_DIM, 2, 1));
    TTI_SETADCXX(p_setadc::UNP_B, 3 * FACE_R_DIM * FACE_C_DIM - 1, 0x0);
}

// addresses in 16 B units, minus 1
inline void down_block(uint32_t y, uint32_t w) {
    volatile uint32_t* cfg = get_cfg_pointer();
    wait_for_next_context(2);
    _llk_unpack_configure_addresses_(w, y, cfg);
    semaphore_post(semaphore::UNPACK_SYNC);
    TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG);
    TTI_UNPACR(p_srcs::SrcB, 0, 0, 0, 0, 1, 1, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
    TT_MOP(0, 12 - 1, unp_cfg_context == 0 ? 0 : 0xffff);
    t6_semaphore_get(semaphore::UNPACK_SYNC);
    switch_config_context(unp_cfg_context);
}
}  // namespace xp
#endif

#ifdef TRISC_PACK
#include "sfpu/ckernel_sfpu_converter.h"
#include "ckernel_sfpu_silu_glu.h"
#include "llk_math_eltwise_binary_sfpu_macros.h"
namespace ckernel::sfpu {

// DEST tiles 0-2 hold [gate | up] of 16 intermediates each in faces 0 and 1. Leaves in face 0
// silu(min(gate, 10)) * clamp(up, -10, 10) * weight of the row's user. Tile 3 is scratch for the weights.
template <uint32_t ROWS>
inline void x_activation(const volatile uint32_t* weight) {
    using namespace sfpi;
    constexpr uint32_t GROUPS = (ROWS + 3) / 4, W = 3 * 32, UP = 8;
    for (uint32_t g = 0; g < GROUPS; ++g) {
        vFloat a = Converter::as_float(weight[g * 4]);
        if constexpr (ROWS > 1) {  // a constant per row: broadcast four values, transpose rows and registers
            vFloat b = Converter::as_float(weight[g * 4 + 1]);
            vFloat c = Converter::as_float(weight[g * 4 + 2]);
            vFloat d = Converter::as_float(weight[g * 4 + 3]);
            vFloat z0 = 0.0f, z1 = 0.0f, z2 = 0.0f, z3 = 0.0f;
            subvec_transp(a, b, c, d, z0, z1, z2, z3);
        }
        dst_reg[W + 2 * g] = a;
    }
    for (uint32_t g = 0; g < GROUPS; ++g) {
        for (uint32_t t = 0; t < 6; ++t) {  // tile t / 2, even or odd columns
            const uint32_t at = 2 * g + (t >> 1) * 32 + (t & 1);
            vFloat gate = sfpi::min(vFloat(dst_reg[at]), 10.0f);
            // e^-|gate| and one Newton step for the reciprocal: the body of calculate_silu_glu
            vFloat mag = sfpi::setsgn(gate, 0);
            vFloat z = sfpi::max(mag * vConstFloatPrgm0 + 127.0f, 0.5f);
            vInt m = sfpi::exman(z, MantissaMode::ImplicitOne);
            vInt s = sfpi::shft(m, sfpi::exexp(z), ShiftMode::Logical);
            vFloat y = sfpi::as<vFloat>(s);
            vFloat f = sfpi::convert<vFloat>(sfpi::exman(y), RoundMode::Nearest);
            vFloat e = 1.305414094153441e-22f;
            e = e * f + 3.235038207097512e-15f;
            e = e * f + 8.286510677635306e-08f;
            e = e * f + 1.0f;
            e = sfpi::setexp(e, sfpi::exexp(y, ExponentMode::Biased));
            v_if(gate < 0.0f) { gate = gate * e; }
            v_endif;
            gate = gate * _silu_glu_reciprocal_(e + 1.0f);
            vFloat up = sfpi::clamp(vFloat(dst_reg[at + UP]), -10.0f, 10.0f);
            gate = gate * up;
            dst_reg[at] = gate * vFloat(dst_reg[W + 2 * g]);
        }
    }
}
}  // namespace ckernel::sfpu
#endif
