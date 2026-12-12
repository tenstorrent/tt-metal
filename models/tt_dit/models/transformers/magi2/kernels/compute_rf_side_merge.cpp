// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// rf_kernels.side_merge, compute: the merge of the SP per-device side partials of one (head, row tile) unit, in fp32:
//   m'_s = m_s if l_s > 0 else m_s - 1e30          (a partial with no kept key takes no part)
//   mx   = max_s m'_s
//   w_s  = l_s * exp(scale * (m'_s - mx))
//   out  = bf16(sum_s O_s * (w_s / sum_s w_s))
// The stats tiles hold m (tile 2s) and l (tile 2s + 1) in column 0 (the other columns are carried along, unused).
// The weights are fp32 in dest; the FPU's column-broadcast multiply takes its B operand at tf32, so each normalized
// weight is split into hi = bf16(w) (exact in tf32) and lo = w - hi, and both products accumulate into the fp32 dest
// (HiFi4: exact bf16 x tf32 products): the weights' effective precision is ~fp32.
// Dest (fp32, half sync): 4 tiles.

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/binary_max_min.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/comp.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/circular_buffer.h"
#include "work_split.hpp"

// The dest register file is not cleared when a kernel starts (_llk_math_pack_sync_init_ only resets the
// section pointers); each pack release clears the half it used. A kernel that accumulates into dest from its first
// acquire (matmul, eltwise with acc_to_dest) therefore adds whatever an earlier kernel on the core left there. Call
// dest_zero_all() once at kernel start (math thread, before any dest use): both halves cleared, in 16- and 32-bit
// mode.
FORCE_INLINE void dest_zero_all() {
    MATH(({
        using namespace ckernel;
        addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}}.set(ADDR_MOD_1);
        TTI_ZEROACC(p_zeroacc::CLR_ALL, 0, 0, ADDR_MOD_1, 0);
        TTI_ZEROACC(p_zeroacc::CLR_ALL, 1, 0, ADDR_MOD_1, 0);
        TTI_STALLWAIT(p_stall::STALL_SFPU | p_stall::STALL_SYNC, p_stall::MATH);
    }));
}

namespace {
constexpr uint32_t CB_O = get_compile_time_arg_val(0);     // SP * DT bf16 output tiles of the unit
constexpr uint32_t CB_ST = get_compile_time_arg_val(1);    // 2 * SP bf16 stats tiles
constexpr uint32_t CB_MX = get_compile_time_arg_val(2);    // 1 fp32: mx
constexpr uint32_t CB_W = get_compile_time_arg_val(3);     // SP fp32: w_s
constexpr uint32_t CB_RD = get_compile_time_arg_val(4);    // 1 fp32: 1 / sum w
constexpr uint32_t CB_WN = get_compile_time_arg_val(5);    // SP fp32: normalized weights
constexpr uint32_t CB_WHI = get_compile_time_arg_val(6);   // SP bf16: hi parts
constexpr uint32_t CB_WLO = get_compile_time_arg_val(7);   // SP fp32: lo parts
constexpr uint32_t CB_OUT = get_compile_time_arg_val(8);   // DT bf16 merged tiles
constexpr uint32_t SP = get_compile_time_arg_val(9);
constexpr uint32_t DT = get_compile_time_arg_val(10);
static_assert(DT <= 4, "one dest half (fp32: 4 tiles) holds the unit's output tiles");

// m'_s of partial s into dest d (dest t is a scratch tile)
FORCE_INLINE void gated_max(uint32_t s, uint32_t d, uint32_t t) {
    reconfig_data_format_srca(CB_ST);
    copy_init(CB_ST);
    copy_tile(CB_ST, 2 * s + 1, t);
    copy_tile(CB_ST, 2 * s, d);
    gtz_tile_init();
    gtz_tile(t);  // 1 if l > 0 else 0
    binop_with_scalar_tile_init();
    add_unary_tile(t, BM1);   // 0 or -1
    mul_unary_tile(t, BBIG);  // 0 or -1e30
    add_binary_tile_init();
    add_binary_tile(d, t, d);
}

FORCE_INLINE void pack_one(uint32_t d, uint32_t cb) {
    CircularBuffer c(cb);
    c.reserve_back(1);
    pack_reconfig_data_format(cb);
    pack_tile(d, cb);
    c.push_back(1);
}
}  // namespace

void kernel_main() {
    compute_kernel_hw_startup(CB_O, CB_WHI, CB_OUT);
    dest_zero_all();
    const uint32_t num_pos = core_work().count;
    CircularBuffer cbo(CB_O), cbst(CB_ST), cbmx(CB_MX), cbw(CB_W), cbrd(CB_RD), cbwn(CB_WN), cbwhi(CB_WHI),
        cbwlo(CB_WLO), cbout(CB_OUT);
    for (uint32_t p = 0; p < num_pos; ++p) {
        cbst.wait_front(2 * SP);
        // 1: mx
        tile_regs_acquire();
        gated_max(0, 0, 1);
        for (uint32_t s = 1; s < SP; ++s) {
            gated_max(s, 2, 1);
            binary_max_tile_init();
            binary_max_tile(0, 2, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_one(0, CB_MX);
        tile_regs_release();
        cbmx.wait_front(1);
        // 2: w_s
        for (uint32_t s = 0; s < SP; ++s) {
            tile_regs_acquire();
            gated_max(s, 0, 1);
            reconfig_data_format_srca(CB_MX);
            copy_init(CB_MX);
            copy_tile(CB_MX, 0, 1);
            sub_binary_tile_init();
            sub_binary_tile(0, 1, 0);
            binop_with_scalar_tile_init();
            mul_unary_tile(0, BSCALE);
            exp_tile_init();
            exp_tile(0);
            reconfig_data_format_srca(CB_ST);
            copy_init(CB_ST);
            copy_tile(CB_ST, 2 * s + 1, 1);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_one(0, CB_W);
            tile_regs_release();
        }
        cbmx.pop_front(1);
        cbst.pop_front(2 * SP);
        cbw.wait_front(SP);
        // 3: 1 / sum_s w_s
        tile_regs_acquire();
        reconfig_data_format_srca(CB_W);
        copy_init(CB_W);
        copy_tile(CB_W, 0, 0);
        for (uint32_t s = 1; s < SP; ++s) {
            copy_init(CB_W);
            copy_tile(CB_W, s, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
        }
        recip_tile_init();
        recip_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_one(0, CB_RD);
        tile_regs_release();
        cbrd.wait_front(1);
        // 4: normalized weights, fp32 and their bf16 hi parts
        for (uint32_t s = 0; s < SP; ++s) {
            tile_regs_acquire();
            reconfig_data_format_srca(CB_W);
            copy_init(CB_W);
            copy_tile(CB_W, s, 0);
            reconfig_data_format_srca(CB_RD);
            copy_init(CB_RD);
            copy_tile(CB_RD, 0, 1);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_one(0, CB_WN);
            pack_one(0, CB_WHI);
            tile_regs_release();
        }
        cbrd.pop_front(1);
        cbw.pop_front(SP);
        cbwn.wait_front(SP);
        cbwhi.wait_front(SP);
        // 5: lo = w - hi
        for (uint32_t s = 0; s < SP; ++s) {
            tile_regs_acquire();
            reconfig_data_format_srca(CB_WN);
            copy_init(CB_WN);
            copy_tile(CB_WN, s, 0);
            reconfig_data_format_srca(CB_WHI);
            copy_init(CB_WHI);
            copy_tile(CB_WHI, s, 1);
            sub_binary_tile_init();
            sub_binary_tile(0, 1, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_one(0, CB_WLO);
            tile_regs_release();
        }
        cbwn.pop_front(SP);
        cbwlo.wait_front(SP);
        // 6: out[c] = sum_s O_s[c] * hi_s + O_s[c] * lo_s (column broadcast, accumulated in dest)
        cbo.wait_front(SP * DT);
        tile_regs_acquire();
        reconfig_data_format(CB_O, CB_WHI);
        mul_bcast_cols_init(CB_O, CB_WHI, true);
        for (uint32_t c = 0; c < DT; ++c) {
            for (uint32_t s = 0; s < SP; ++s) {
                mul_tiles_bcast_cols(CB_O, CB_WHI, s * DT + c, s, c);
            }
        }
        reconfig_data_format(CB_O, CB_WLO);
        mul_bcast_cols_init(CB_O, CB_WLO, true);
        for (uint32_t c = 0; c < DT; ++c) {
            for (uint32_t s = 0; s < SP; ++s) {
                mul_tiles_bcast_cols(CB_O, CB_WLO, s * DT + c, s, c);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        cbout.reserve_back(DT);
        pack_reconfig_data_format(CB_OUT);
        for (uint32_t c = 0; c < DT; ++c) {
            pack_tile(c, CB_OUT);
        }
        cbout.push_back(DT);
        tile_regs_release();
        cbo.pop_front(SP * DT);
        cbwhi.pop_front(SP);
        cbwlo.pop_front(SP);
    }
}
