// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// GR up, compute: for this member's row tiles the low rank: the sum of the devices' partials, silu on the rank tiles, 2
// sigmoid(x) on the injection tile.  Then per row tile of the group the gates sigmoid(low rank x weight), their product
// with the normalized tiles (in L1 since the down program), and the group sum over the branches, packed bf16.  The SFPU
// is the packer thread's alone, so the FPU goes on with the next tiles meanwhile.
#include "slices_compute.h"
#include "sigmoid_polynomial.h"
#ifdef TRISC_PACK
#include "ckernel_sfpu_sigmoid.h"
#include "ckernel_sfpu_silu.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
#endif

namespace {
// The packer thread takes DEST for its SFPU once math has committed it: between tile_regs_commit and pack_tile, in the
// place of tile_regs_wait.
FORCE_INLINE void sfpu_begin() {
    PACK(TTI_SEMWAIT(
        p_stall::STALL_TDMA | p_stall::STALL_CFG, semaphore::t6_sem(semaphore::MATH_PACK), p_stall::STALL_ON_ZERO));
    PACK(TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::packer::get_packer_dest_offset()));
}
FORCE_INLINE void sfpu_end() { PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU)); }
}  // namespace

void kernel_main() {
    const uint32_t count = get_arg_val<uint32_t>(0), self = get_arg_val<uint32_t>(1), branch = get_arg_val<uint32_t>(2);
    constexpr uint32_t slice = get_named_compile_time_arg_val("slice"), rank = get_named_compile_time_arg_val("rank"),
                       devices = get_named_compile_time_arg_val("devices"),
                       members = get_named_compile_time_arg_val("members"),
                       branches = get_named_compile_time_arg_val("branches");
    constexpr uint32_t cb_partial = 0, cb_rank = 1, cb_inject = 2, cb_low = 3, cb_weight = 5, cb_norm = 6, cb_part = 7,
                       cb_sum = 8, cb_gate = 9, cb_out = 16;
    CircularBuffer partial(cb_partial), low(cb_low), part(cb_part), gate(cb_gate);
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_low, cb_weight, cb_rank);
    const auto low_rank = [&]() {
        reconfig_data_format(cb_partial, cb_partial);
        pack_reconfig_data_format(cb_rank);
        partial.wait_front(devices * (rank + 1));
        for (uint32_t c = 0; c <= rank; ++c) {
            static_assert(devices % 2 == 0);
            add_init(cb_partial, cb_partial, true);
            tile_regs_acquire();
            for (uint32_t d = 0; d < devices; d += 2) {
                add_tiles(cb_partial, cb_partial, c * devices + d, c * devices + d + 1, 0);
            }
            tile_regs_commit();
            sfpu_begin();
            if (c == rank) {
                PACK(SFPU_UNARY_INIT_FN(sigmoid, sfpu::sigmoid_init, (false)));
                PACK(SFPU_UNARY_CALL(
                    DST_SYNC_MODE, DST_ACCUM_MODE, calculate_sigmoid, (false, false, 8), 0, ::ckernel::VectorMode::RC));
                PACK(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, twice, (8), 0, ::ckernel::VectorMode::RC));
            } else {
                if (c == 0) {
                    PACK(SFPU_UNARY_INIT_FN(silu, sfpu::silu_init, (false)));
                }
                PACK(SFPU_UNARY_CALL(
                    DST_SYNC_MODE, DST_ACCUM_MODE, calculate_silu, (false, 8), 0, ::ckernel::VectorMode::RC));
            }
            sfpu_end();
            const uint32_t cb = c == rank ? cb_inject : cb_rank;
            CircularBuffer(cb).reserve_back(1);
            pack_tile(0, cb);
            tile_regs_release();
            CircularBuffer(cb).push_back(1);
        }
        partial.pop_front(devices * (rank + 1));
        PACK(SFPU_UNARY_INIT_FN(sigmoid, sfpu::sigmoid_polynomial_init, (0)));
    };
    PACK(SFPU_UNARY_INIT_FN(sigmoid, sfpu::sigmoid_polynomial_init, (0)));
    for (uint32_t r = 0; r < count; ++r) {
        if (r % members == 0) {
            if (r + self < count) {
                low_rank();
            }
            low.wait_front(members * rank);
            CircularBuffer(cb_weight).wait_front(rank * slice);
        }
        reconfig_data_format<SrcOrder::Reverse>(cb_low, cb_weight);
        pack_reconfig_data_format(cb_gate);
        for (uint32_t c = 0; c < slice; c += 4) {
            const uint32_t n = slice - c < 4 ? slice - c : 4;
            if (c == 0 || n != 4) {
                matmul_block_init<true>(cb_low, cb_weight, 0, n, 1, 1);
            }
            tile_regs_acquire();
            matmul_block_k<true>(cb_low, cb_weight, r % members * rank, c, 0, 0, n, 1, 1, rank, slice);
            tile_regs_commit();
            gate.reserve_back(n);
            sfpu_begin();
            for (uint32_t j = 0; j < n; ++j) {
                PACK(SFPU_UNARY_CALL(
                    DST_SYNC_MODE, DST_ACCUM_MODE, sigmoid_polynomial, (8), j, ::ckernel::VectorMode::RC));
            }
            sfpu_end();
            for (uint32_t j = 0; j < n; ++j) {
                pack_tile(j, cb_gate);
            }
            tile_regs_release();
            gate.push_back(n);
        }
        reconfig_data_format(cb_norm, cb_gate);
        pack_reconfig_data_format(cb_part);
        mul_init(cb_norm, cb_gate);
        for (uint32_t c = 0; c < slice; c += 4) {
            const uint32_t n = slice - c < 4 ? slice - c : 4;
            gate.wait_front(n);
            tile_regs_acquire();
            for (uint32_t j = 0; j < n; ++j) {
                mul_tiles(cb_norm, cb_gate, r * slice + c + j, j, j);
            }
            gate.pop_front(n);
            tile_regs_commit();
            tile_regs_wait();
            part.reserve_back(n);
            for (uint32_t j = 0; j < n; ++j) {
                pack_tile(j, cb_part);
            }
            tile_regs_release();
            part.push_back(n);
        }
        if (r % members == members - 1) {
            low.pop_front(members * rank);
        }
        group_sums<branches, slice>(branch, r, count, cb_sum, cb_out);
    }
}
