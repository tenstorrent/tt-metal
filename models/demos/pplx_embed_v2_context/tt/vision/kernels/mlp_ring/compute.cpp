// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// mlp_ring, compute: hidden = 2 gelu(x @ w1) for this core's rows and hidden columns (the gelu table of gelu_lut runs on
// the PACK thread, next to the matmul of the following subblock), then for every output piece of the ring
// piece += hidden @ w2 (the packer accumulates in L1), at last piece += residual, in place.
// Both matmuls take their products in the order of zigzag.h.
// Every piece travels in two parts (its first CUT tiles, the rest): the next part arrives while this core works on the one before.
// CTAs: Kt1, Kt, G, SL, NR. RTAs: nrows, hidden columns, hidden stride (= rows of w2), CUT, then for each of the G steps the
// NR runs of its piece: (pair of output columns, first row, rows)

#include <cstdint>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"
#include "ttnn/operations/experimental/minimal_matmul/device/kernels/swiglu_sfpu.hpp"
#include "../global_attention/zone.h"
#include "../zigzag.h"

#if defined(TRISC_PACK) || defined(TRISC_MATH)
namespace ckernel::sfpu {
// 2 gelu_tanh(x) = x (2 g(|x|) sign(x)) + x with g from a table of six lines: one multiply-add after the look-up. The factor 2 is taken out of
// the second weight (mlp_ring_weights). Five cycles per 32 values: the multiply-add waits one for the table, and the load of the next values
// fills the one between it and its store.
constexpr uint32_t GELU_VECTORS = 4, GELU_LENGTH = 4 * GELU_VECTORS;  // of a replay
inline void gelu_init() {
    sfpi::l_reg[sfpi::LRegs::LReg0] = sfpi::vLut16ss(2 * 0.373291f, 2 * 0.294434f);
    sfpi::l_reg[sfpi::LRegs::LReg4] = sfpi::vLut16ii(2 * 0.00542450f, 2 * 0.0493164f);
    sfpi::l_reg[sfpi::LRegs::LReg1] = sfpi::vLut16ss(2 * 0.180786f, 2 * 0.0871582f);
    sfpi::l_reg[sfpi::LRegs::LReg5] = sfpi::vLut16ii(2 * 0.164795f, 2 * 0.305176f);
    sfpi::l_reg[sfpi::LRegs::LReg2] = sfpi::vLut16ss(2 * 0.0202637f, 0.0f);
    sfpi::l_reg[sfpi::LRegs::LReg6] = sfpi::vLut16ii(2 * 0.440430f, 2 * 0.5f);
    addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 2}}.set(ADDR_MOD_6);
    addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}}.set(ADDR_MOD_7);
    load_replay_buf(0, GELU_LENGTH, [] {
#define GELU_VECTOR                                                         \
    TTI_SFPLUTFP32(p_sfpu::LREG7, 6);  /* six lines, the sign of LREG3 */    \
    TTI_SFPMAD(p_sfpu::LREG7, p_sfpu::LREG3, p_sfpu::LREG3, p_sfpu::LREG7, 0); \
    TTI_SFPLOAD(p_sfpu::LREG3, InstrModLoadStore::FP16B, ADDR_MOD_7, 2);      \
    TTI_SFPSTORE(p_sfpu::LREG7, InstrModLoadStore::FP16B, ADDR_MOD_6, 0);
        GELU_VECTOR GELU_VECTOR GELU_VECTOR GELU_VECTOR
#undef GELU_VECTOR
    });
}
// DEST tiles 0 .. tiles - 1 of the half the pack thread is at
inline void gelu_tiles(uint32_t tiles) {
    TTI_SFPLOAD(p_sfpu::LREG3, InstrModLoadStore::FP16B, ADDR_MOD_7, 0);
    for (uint32_t i = 0; i < tiles * 32 / GELU_VECTORS; ++i) {
        TTI_REPLAY(0, GELU_LENGTH, 0, 0);
    }
    math::clear_dst_reg_addr();
}
}  // namespace ckernel::sfpu
#endif

void kernel_main() {
    constexpr uint32_t Kt1 = get_compile_time_arg_val(0);
    constexpr uint32_t Kt = get_compile_time_arg_val(1);
    constexpr uint32_t G = get_compile_time_arg_val(2);
    constexpr uint32_t SL = get_compile_time_arg_val(3);
    constexpr uint32_t NR = get_compile_time_arg_val(4);
    constexpr uint32_t DST = 8;
    const uint32_t nr = get_arg_val<uint32_t>(0);
    const uint32_t hw = get_arg_val<uint32_t>(1);
    const uint32_t hs = get_arg_val<uint32_t>(2);
    const uint32_t cut = get_arg_val<uint32_t>(3);
    constexpr uint32_t x = 0, w1 = 1, w2 = 2, tok = 3, res = 4, done = 5, hid = 24, part = 25;
    CircularBuffer cb_x(x), cb_w1(w1), cb_w2(w2), cb_tok(tok), cb_res(res), cb_h(hid), cb_p(part);

    compute_kernel_hw_startup<SrcOrder::Reverse>(x, w1, hid);
    PACK((minimal_matmul_swiglu_tile_init()));
    PACK((ckernel::sfpu::gelu_init()));
    cb_h.reserve_back(nr * hs);
    {
        ZONE("W1 WAIT");
        cb_w1.wait_front(Kt1 * hw);
    }
    const uint32_t np = (hw + DST / 2 - 1) / (DST / 2);  // panels of up to 4 columns, as even as possible
    zigzag_begin<true>(x, w1);
    for (uint32_t r = 0; r < nr; r += 2) {
        const uint32_t h = (nr - r) < 2 ? 1 : 2;
        {
            ZONE("X WAIT");
            cb_x.wait_front(2 * Kt1);
        }
        ZONE("HIDDEN");
        for (uint32_t j = 0; j < np; ++j) {
            const uint32_t c0 = j * hw / np, ct = (j + 1) * hw / np - c0, n = h * ct;
            if (h == 1) {  // the last row alone: the usual order
                if (j == 0) {
                    zigzag_end();
                }
                mm_no_mop_init_short_fidelity<MathFidelity::LoFi>(x, w1, false, ct, 1, Kt1);
            }
            tile_regs_acquire();
            if (h == 2) {
                zigzag_rows(x, w1, 0, Kt1, c0, hw, ct, Kt1);
            } else {
                for (uint32_t k = 0; k < Kt1; ++k) {
                    matmul_block_no_mop_fidelity<MathFidelity::LoFi>(x, w1, k, c0 + k * hw, 0, false, ct, 1, Kt1);
                }
            }
            tile_regs_commit();
            PACK(TTI_SEMWAIT(
                p_stall::STALL_TDMA | p_stall::STALL_CFG, semaphore::t6_sem(semaphore::MATH_PACK), p_stall::STALL_ON_ZERO));
            PACK(TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::packer::get_packer_dest_offset()));
            PACK((ckernel::sfpu::gelu_tiles(n)));
            PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
            for (uint32_t t = 0; t < n; ++t) {
                const uint32_t i = h == 2 ? zigzag_pair(t) : 0, c = h == 2 ? t / 2 : t;
                pack_tile<true>(t, hid, (r + i) * hs + c0 + c);
            }
            tile_regs_release();
        }
        cb_x.pop_front(2 * Kt1);
    }
    cb_h.push_back(nr * hs);
    {
        ZONE("W2 WAIT");
        cb_h.wait_front(nr * hs);
        cb_w2.wait_front(hs * Kt);
    }

    reconfig_data_format<SrcOrder::Reverse>(hid, w2);
    pack_reconfig_data_format(part);
    zigzag_end();
    zigzag_begin<false>(hid, w2);
    uint32_t n = 0;  // tiles of the piece
    for (uint32_t s = 0; s < G; ++s) {
        const bool last = s + 1 == G;
        ZONE("STEP");
        cb_p.reserve_back(SL);
        auto arrive = [&]() {
            if (s > 0) {
                ZONE("PIECE WAIT");
                cb_tok.wait_front(1);
                cb_tok.pop_front(1);
            }
        };
        arrive();
        uint32_t pushed = 0;
        bool whole = false;  // the second part of the piece has arrived too
        pack_reconfig_l1_acc(s > 0);
        n = 0;
        for (uint32_t q = 0; q < NR; ++q) {
            const uint32_t a = 4 + (s * NR + q) * 3;
            const uint32_t c0 = 2 * get_arg_val<uint32_t>(a), r0 = get_arg_val<uint32_t>(a + 1);
            const uint32_t cnt = get_arg_val<uint32_t>(a + 2);
            for (uint32_t r = 0; r < cnt; r += DST / 2) {
                const uint32_t h = (cnt - r) < DST / 2 ? (cnt - r) : DST / 2;
                if (n == cut) {
                    if (!last) {
                        cb_p.push_back(cut);
                        pushed = cut;
                    }
                    arrive();
                    whole = true;
                }
                tile_regs_acquire();
                zigzag_columns(hid, w2, (r0 + r) * hs, hs, c0, Kt, h, hs);
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t t = 0; t < 2 * h; ++t) {
                    pack_tile<true>(t, part, n - pushed + t - t % 2 + zigzag_pair(t));
                }
                tile_regs_release();
                n += 2 * h;
            }
        }
        if (!whole) {  // nothing after the first part
            if (!last) {
                cb_p.push_back(cut);
                pushed = cut;
            }
            arrive();
        }
        if (!last) {
            cb_p.push_back(SL - pushed);
        }
    }
    zigzag_end();

    // the residual on top of the finished piece, in place; then the writer sends it off
    ZONE("RESIDUAL");
    reconfig_data_format_srca(res);
    copy_init(res);
    cb_res.wait_front(SL);
    for (uint32_t t = 0; t < n; t += DST) {
        const uint32_t nb = (n - t) < DST ? (n - t) : DST;
        tile_regs_acquire();
        for (uint32_t i = 0; i < nb; ++i) {
            copy_tile(res, t + i, i);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < nb; ++i) {
            pack_tile<true>(i, part, t + i);
        }
        tile_regs_release();
    }
    pack_reconfig_l1_acc(0);
    cb_p.push_back(SL);
    CircularBuffer(done).reserve_back(1);
    CircularBuffer(done).push_back(1);  // for the reader
    cb_res.pop_front(SL);
    cb_h.pop_front(nr * hs);
    cb_w1.pop_front(Kt1 * hw);
    cb_w2.pop_front(hs * Kt);
}
