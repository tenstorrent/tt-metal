// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/cumsum.h"
#include "api/compute/matmul.h"
#include "api/compute/transpose.h"
#include "mamba_compute.hpp"
#if SCAN_FAST & 1
#include "scan_grid.hpp"
#endif
#ifdef SCAN_STATE_BITS
#include "scan_time_grid.hpp"
#endif
#ifdef MAMBA_FUSED_POST
#include "prompt_math.hpp"
#endif

#if defined(TRISC_MATH) && (SCAN_READOUT & 1)
namespace ckernel::sfpu {
// The causal W row can use the entire group to set its K8 exponent.
// X cannot use a future row. Use each value's own magnitude, with
// a common minimum exponent for small SiLU terms. With a third X
// plane we can coarsen the first grid and still resolve small terms.
template <int bands>
inline void split_readout_x() {
#pragma GCC unroll 2
    for (int i = 0; i < bands; ++i) {
        const sfpi::vFloat x = sfpi::dst_reg[0];
#if SCAN_READOUT & 4
        const sfpi::vFloat scale = sfpi::max(sfpi::abs(x), sfpi::vFloat(0.5f));
        const sfpi::vFloat offset = sfpi::addexp(sfpi::copyexp(sfpi::vFloat(1.5f), scale), 19);
        const sfpi::vFloat limit = sfpi::copyexp(sfpi::vFloat(1.9375f), scale);
#else
        const sfpi::vFloat scale = sfpi::max(sfpi::abs(x), sfpi::vFloat(0.125f));
        const sfpi::vFloat offset = sfpi::addexp(sfpi::copyexp(sfpi::vFloat(1.5f), scale), 18);
        const sfpi::vFloat limit = sfpi::copyexp(sfpi::vFloat(1.96875f), scale);
#endif
        const sfpi::vFloat high = sfpi::min(limit, sfpi::max(-limit, (x + offset) - offset));
        sfpi::dst_reg[0] = high;
        sfpi::dst_reg[32] = x - high;
        sfpi::dst_reg++;
    }
}
}  // namespace ckernel::sfpu
#endif

namespace cascade_ssm {
#ifdef MAMBA_WIDE
#include "scan_split.hpp"
#endif
__attribute__((noinline, noclone)) void matrix(
    uint32_t a, uint32_t b, uint32_t ai, uint32_t bi, uint32_t n, bool transpose, uint32_t dst) {
    reconfig_data_format<SrcOrder::Reverse>(a, b);
    matmul_init(a, b, transpose);
    for (uint32_t i = 0; i < n; ++i) {
        matmul_tiles(a, b, ai + i, bi + i, dst);
    }
}

inline void prefix() {
    tile_regs_acquire();
#ifdef COMPACT_SCAN
    copy_from(4, 1, 0);
#else
    copy_from(4, 80, 0);
#endif
    copy_from(25, 0, 1);
    add_binary_tile_init();
    add_binary_tile(0, 1, 0);
    softplus_tile_init();
    softplus_tile(0, 0x3f800000, 0x3f800000, 0x41a00000);
    copy_tile(25, 1, 1);
    mul_binary_tile_init();
    mul_binary_tile(0, 1, 1);
    cumsum_tile_init<CumsumMode::Compensated>();
    cumsum_tile<CumsumMode::Compensated>(1);
    output(16, 2);
}

inline void decay_matrix(uint32_t B, uint32_t C) {
    // W[i,j] = (C[i] @ B[j]^T) * exp(prefix[i] - prefix[j]), j <= i.
#ifdef MAMBA_WIDE
    split_operand<(SCAN_FACE & 4) != 0, true>(15, B, 40, 4);
    split_operand<(SCAN_FACE & 1) != 0, true>(15, C, 42, 4);
    tile_regs_acquire();
    compensated_product(42, 40, 0, 4, true, 0);
#else
    tile_regs_acquire();
    matrix(15, 15, C, B, 4, true, 0);
#endif
    copy_from(19, 0, 1);
    copy_from(18, 1, 2);
    copy_tile(18, 2, 3);
    sfpu_bcast_col_init();
    sfpu_add_bcast_col(1, 2);
    sfpu_bcast_row_init();
    sfpu_sub_bcast_row(1, 3);
    exp_tile_init<false>();
    exp_tile<false>(1);
    mul_binary_tile_init();
    mul_binary_tile(0, 1, 0);
#ifdef SCAN_DT_ROW
    // Move dt onto columns of the causal readout. Unlike grouping
    // the X operand across several time rows, this cannot expose a
    // future value to the rounding of an earlier output.
    copy_from(18, 0, 1);
    sfpu_bcast_row_init();
    sfpu_mul_bcast_row(0, 1);
#endif
    output(33);
#ifdef MAMBA_WIDE
    // C is used again to read out the prior state.
    retire_operands(40, 4);
#endif
}

inline void scale_decay(uint32_t B, uint32_t total) {
    cb_reserve_back(26, 4);
    pack_reconfig_data_format(26);
#ifdef COMPACT_SCAN
    // All columns share exp(prefix[last] - prefix). Reuse the vector
    // twice while retaining unrounded products until the BF16 pack.
    for (uint32_t base = 0; base < 4; base += 2) {
        tile_regs_acquire();
        copy_from(18, 1, 2);
        binop_with_scalar_tile_init();
        rsub_unary_tile(2, total, VectorMode::C);
        exp_tile_init<false>();
        exp_tile<false>(2, VectorMode::C);
#ifdef SCAN_STATE_BITS
        copy_from(18, 0, 3);
        MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, true, mask_carry_decay, (8), 2, VectorMode::C));
#endif
        copy_from(15, B + base, 0);
        copy_tile(15, B + base + 1, 1);
        sfpu_bcast_col_init();
        sfpu_mul_bcast_col(0, 2);
        sfpu_mul_bcast_col(1, 2);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, 26);
        pack_tile(1, 26);
        tile_regs_release();
    }
#else
    for (uint32_t i = 0; i < 4; ++i) {
        tile_regs_acquire();
        copy_from(15, B + i, 0);
        copy_from(18, 1, 1);
        binop_with_scalar_tile_init();
        rsub_unary_tile(1, total);
        exp_tile_init<false>();
        exp_tile<false>(1);
        sfpu_bcast_col_init();
        sfpu_mul_bcast_col(0, 1);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, 26);
        tile_regs_release();
    }
#endif
    cb_push_back(26, 4);
}

#ifdef SHARE_SCAN_DECAY
inline void decay_helper(uint32_t core) {
    const uint32_t B = 32 + ((core - decay_base) / 8) * 4;
    cb_wait_front(15, 48);
    cb_wait_front(18, 3);
#if SHARE_SCAN_DECAY == 2
    decay_matrix(B, B + 8);
#ifdef MAMBA_WIDE
    retire_operands(42, 4);
#endif
#endif
    scale_decay(B, read_tile_value(18, 1, 512 + 15 * 16));
    cb_pop_front(15, 48);
    cb_pop_front(18, 3);
}
#endif

inline void scan(uint32_t core, uint32_t prior, uint32_t next) {
    cb_wait_front(prior, 4);
#ifndef GATHER_PIPELINE
    cb_wait_front(15, 48);
#endif
    const uint32_t B = 32 + (core / 16) * 4, C = B + 8;
    const uint32_t skip = read_tile_value(13, 6, 0) << 16;
#ifndef MAMBA_WIDE
    // Keep the carried matrix fp32. Only the read-only C @ S^T operand
    // is rounded at the same precision as the rest of the GEMMs.
    tile_regs_acquire();
    copy_from(prior, 0, 0);
    for (uint32_t i = 1; i < 4; ++i) {
        copy_tile(prior, i, i);
    }
    output(28, 4);
#endif
#ifdef GATHER_PIPELINE
    cb_wait_front(15, 48);
#endif
    cb_wait_front(18, 3);
#if SHARE_SCAN_DECAY != 2
    decay_matrix(B, C);
#elif defined(MAMBA_WIDE)
    split_operand<(SCAN_FACE & 1) != 0, true>(15, C, 42, 4);
#endif

    tile_regs_acquire();
    copy_from(15, core, 0);
    copy_from(18, 0, 1);
    sfpu_bcast_col_init();
    sfpu_mul_bcast_col(0, 1);
    output(22);  // dt * X
    tile_regs_acquire();
    copy_from(18, 1, 0);
    exp_tile_init<false>();
#ifdef COMPACT_SCAN
    exp_tile<false>(0, VectorMode::C);
#else
    exp_tile<false>(0);
#endif
    output(31);  // exp(prefix)
    cb_wait_front(22, 1);
#ifdef MAMBA_WIDE
    split_operand<(SCAN_FACE & 4) != 0, true>(prior, 0, 40, 4);
#ifdef SCAN_DT_ROW
    split_operand<false, false, false, (SCAN_READOUT & 1) != 0>(15, core, 46, 1);
#else
    split_operand(22, 0, 46, 1);
#endif
#else
    cb_wait_front(28, 4);
#endif
    cb_wait_front(31, 1);
    cb_wait_front(33, 1);
#ifdef EARLY_GATE
    cb_wait_front(38, 1);
#endif
#ifdef MAMBA_WIDE
    split_operand<(SCAN_FACE & 1) != 0, false, false, (SCAN_READOUT & 2) != 0>(33, 0, 44, 1);
    tile_regs_acquire();
    compensated_product(44, 46, 0, 1, false, 0);
#if SCAN_READOUT & 2
    matmul_tiles(55, 46, 0, 0, 0);
    matmul_tiles(55, 47, 0, 0, 0);
#endif
#if SCAN_READOUT & 4
    matmul_tiles(44, 56, 0, 0, 0);
    matmul_tiles(45, 56, 0, 0, 0);
    matmul_tiles(55, 56, 0, 0, 0);
#endif
    compensated_product(42, 40, 0, 4, true, 1);
#else
    tile_regs_acquire();
    matrix(33, 22, 0, 0, 1, false, 0);
    matrix(15, 28, C, 0, 4, true, 1);
#endif
    copy_from(31, 0, 2);
    sfpu_bcast_col_init();
    sfpu_mul_bcast_col(1, 2);
    add_binary_tile_init();
    add_binary_tile(0, 1, 0);
    copy_from(15, core, 1);
#ifdef EARLY_GATE
    copy_from(38, 0, 2);
#elif defined(COMPACT_SCAN)
    copy_tile(4, 0, 2);
#else
    copy_tile(4, core, 2);
#endif
    binop_with_scalar_tile_init();
    mul_unary_tile(1, skip);
    add_binary_tile_init();
    add_binary_tile(0, 1, 0);
#ifndef EARLY_GATE
    silu_tile_init();
    silu_tile(2);
#endif
    mul_binary_tile_init();
    mul_binary_tile(0, 2, 0);
    output(20);
#ifdef EARLY_GATE
    cb_pop_front(38, 1);
#endif
    cb_pop_front(33, 1);
#ifdef MAMBA_WIDE
    retire_operands(40, 4);
    retire_operands(42, 4);
    retire_operands(44, 1);
#if SCAN_READOUT & 2
    cb_pop_front(55, 1);
#endif
#if SCAN_READOUT & 4
    cb_pop_front(56, 1);
#endif
#else
    cb_pop_front(28, 4);
#endif

    // S' = exp(prefix[-1]) S + (dt X)^T @ (exp(prefix[-1]-prefix) B)
    constexpr uint32_t last = 512 + 15 * 16;
#ifndef SHARE_SCAN_DECAY
    const uint32_t total = read_tile_value(18, 1, last);
#endif
    const uint32_t carry = read_tile_value(31, 0, last);
    cb_pop_front(31, 1);
#ifdef MAMBA_WIDE
#ifdef SCAN_DT_ROW
    // Reuse these CB slots only after W @ X. The carry keeps the
    // original dt * X product and compensated transpose bit for bit.
    retire_operands(46, 1);
    split_operand(22, 0, 46, 1);
#endif
    // Transpose the two components independently. The BF16 transpose
    // primitive would otherwise discard low bits of this rank update.
    for (uint32_t i = 0; i < 2; ++i) {
        tile_regs_acquire();
        reconfig_data_format_srca(46 + i);
        transpose_init(46 + i);
        transpose_tile(46 + i, 0, 0);
        output(((SCAN_FACE & 2) ? 44 : 48) + i);
    }
    retire_operands(46, 1);
#if SCAN_FACE & 2
    split_transposed_time();
#endif
#else
    tile_regs_acquire();
    reconfig_data_format_srca(22);
    transpose_init(22);
    transpose_tile(22, 0, 0);
    output(23);
#endif
    cb_pop_front(22, 1);
#ifndef SHARE_SCAN_DECAY
    scale_decay(B, total);
#endif
    cb_pop_front(15, 48);
    cb_pop_front(18, 3);
#ifdef MAMBA_WIDE
    cb_wait_front(48, 1);
    cb_wait_front(49, 1);
#else
    cb_wait_front(23, 1);
#endif
    cb_wait_front(26, 4);
#ifdef MAMBA_WIDE
#ifdef SCAN_STATE_BITS
    split_operand<false, false, true>(26, 0, 40, 4);
#else
    split_operand(26, 0, 40, 4);
#endif
#endif
#ifdef WIDE_CARRY
    // Eight FP32 Dst tiles. Keep the same four products and sums,
    // reconfiguring the two unpackers once per carry matrix.
    tile_regs_acquire();
    reconfig_data_format<SrcOrder::Reverse>(23, 26);
    matmul_init(23, 26);
    for (uint32_t i = 0; i < 4; ++i) {
        matmul_tiles(23, 26, 0, i, i);
    }
    copy_from(prior, 0, 4);
    for (uint32_t i = 1; i < 4; ++i) {
        copy_tile(prior, i, 4 + i);
    }
    binop_with_scalar_tile_init();
    for (uint32_t i = 0; i < 4; ++i) {
        mul_unary_tile(4 + i, carry);
    }
    add_binary_tile_init();
    for (uint32_t i = 0; i < 4; ++i) {
        add_binary_tile(i, 4 + i, i);
    }
    output(next, 4);
#elif defined(PAIR_CARRY)
    // Two rank updates and two previous states fit in one half of
    // Dst. Overlap packing with the next pair of matrix products.
    cb_reserve_back(next, 4);
    pack_reconfig_data_format(next);
    for (uint32_t i = 0; i < 4; i += 2) {
        tile_regs_acquire();
#ifdef MAMBA_WIDE
#if SCAN_FAST & 4
        reconfig_data_format<SrcOrder::Reverse>(48, 40);
        matmul_init(48, 40);
        for (uint32_t j = 0; j < 2; ++j) {
            matmul_tiles(48, 40, 0, i + j, j);
            matmul_tiles(49, 40, 0, i + j, j);
            matmul_tiles(48, 41, 0, i + j, j);
            matmul_tiles(49, 41, 0, i + j, j);
        }
#else
        compensated_product(48, 40, i, 1, false, 0);
        compensated_product(48, 40, i + 1, 1, false, 1);
#endif
#else
        reconfig_data_format<SrcOrder::Reverse>(23, 26);
        matmul_init(23, 26);
        matmul_tiles(23, 26, 0, i, 0);
        matmul_tiles(23, 26, 0, i + 1, 1);
#endif
        copy_from(prior, i, 2);
        copy_tile(prior, i + 1, 3);
        binop_with_scalar_tile_init();
        mul_unary_tile(2, carry);
        mul_unary_tile(3, carry);
        add_binary_tile_init();
        add_binary_tile(0, 2, 0);
        add_binary_tile(1, 3, 1);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, next);
        pack_tile(1, next);
        tile_regs_release();
    }
    cb_push_back(next, 4);
#else
    cb_reserve_back(next, 4);
    pack_reconfig_data_format(next);
    for (uint32_t i = 0; i < 4; ++i) {
        tile_regs_acquire();
#ifdef MAMBA_WIDE
        compensated_product(48, 40, i, 1, false, 0);
#else
        matrix(23, 26, 0, i, 1, false, 0);
#endif
        copy_from(prior, i, 1);
        binop_with_scalar_tile_init();
        mul_unary_tile(1, carry);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, next);
        tile_regs_release();
    }
    cb_push_back(next, 4);
#endif
    cb_pop_front(prior, 4);
#ifdef MAMBA_WIDE
    retire_operands(40, 4);
    retire_operands(48, 1);
#else
    cb_pop_front(23, 1);
#endif
    cb_pop_front(26, 4);
}
}  // namespace cascade_ssm

void kernel_main() {
    const uint32_t core = get_arg_val<uint32_t>(0);

    compute_kernel_hw_startup(4, 13, 14);
    const uint32_t channel = core - scan_norm_offset;
#ifdef SHARE_SCAN_DECAY
    if (decay_worker(core)) {
#ifdef COUNTED_SCAN
        cb_wait_front(9, 1);
        const uint32_t count = read_tile_value(9, 0, 0);
        cb_pop_front(9, 1);
#else
        const uint32_t count = get_arg_val<uint32_t>(1);
#endif
#if SHARE_SCAN_DECAY == 2
        cb_wait_front(19, 1);
#endif
        for (uint32_t b = 0; b < count; ++b) {
            cascade_ssm::decay_helper(core);
        }
#if SHARE_SCAN_DECAY == 2
        cb_pop_front(19, 1);
#endif
        return;
    }
#endif
    if (core > 48 && channel >= 32) {
#ifdef MAMBA_FUSED_POST
        if (core < 84) {
            for (uint32_t group = 0; group < GROUPS; ++group) {
                project_columns<32>(core);
            }
            cb_pop_front(3, 32);
        }
#endif
        return;
    }
#ifdef COUNTED_SCAN
    cb_wait_front(9, 1);
    const uint32_t blocks = read_tile_value(9, 0, 0);
    cb_pop_front(9, 1);
#elif defined(MAMBA_FUSED_POST)
    constexpr uint32_t blocks = GROUPS * 4;
#else
    const uint32_t blocks = get_arg_val<uint32_t>(1);
#endif
#if SHARE_SCAN_DECAY != 2
    if (core < 32) {
        cb_wait_front(19, 1);
    }
#endif
    if (core == 48) {
        cb_wait_front(25, 2);
    }
#ifdef COMPACT_SCAN
    constexpr uint32_t input_tiles = 2;
#else
    constexpr uint32_t input_tiles = 81;
#endif
    if (core > 48) {
        cb_wait_front(13, 7);
    }
    uint32_t prior = 10;
    for (uint32_t b = 0; b < blocks; ++b) {
        if (core <= 48) {
            cb_wait_front(4, input_tiles);
            if (core == 48) {
                cascade_ssm::prefix();
#ifdef LOOKAHEAD_CONV
            } else if (core >= 32) {
#else
            } else {
#endif
                cascade_ssm::conv(core);
            }
            if (core < 32) {
                const uint32_t next = b + 1 == blocks ? 11 : 29 + (b % 2);
                cascade_ssm::scan(core, prior, next);
                prior = next;
#ifdef LOOKAHEAD_CONV
                if (b + 1 < blocks) {
                    // The writer can only snapshot a complete carry.
                    cb_reserve_back(14, 1);
                    cb_push_back(14, 1);
                }
#endif
            }
        }
        if (channel < 32) {
#ifdef LOOKAHEAD_CONV
            // Start X[b+1] while the corresponding head is reading out b.
            // The pack to CB14 waits for the writer to release X[b].
            // Do not look through a projection or across the final row.
#ifdef MAMBA_FUSED_POST
            const bool first = b % 4 == 0;
            const bool more = b + 1 < blocks && b % 4 != 3;
#else
            const bool first = b == 0;
            const bool more = b + 1 < blocks;
#endif
            for (uint32_t t = 0; t < uint32_t(first) + uint32_t(more); ++t) {
                cb_wait_front(4, input_tiles);
#ifdef EARLY_GATE
                // Move the gate to the same lookahead worker as X.
                // Retain FP32 until the original product with the readout.
                tile_regs_acquire();
                cascade_ssm::copy_from(4, 0, 0);
                silu_tile_init();
                silu_tile(0);
                cascade_ssm::output(37);
#endif
                cascade_ssm::conv(channel);
                cb_pop_front(4, input_tiles);
            }
#endif
            cb_wait_front(21, 32);
            cascade_ssm::group_norm(channel);
            cb_pop_front(21, 32);
        }
        if (core <= 48) {
            cb_pop_front(4, input_tiles);
        }
#ifdef MAMBA_FUSED_POST
        if (b % 4 == 3 || b + 1 == blocks) {
            project_columns<32>(core);
        }
#endif
    }
#ifdef MAMBA_FUSED_POST
    cb_pop_front(3, 32);
#endif
#if SHARE_SCAN_DECAY != 2
    if (core < 32) {
        cb_pop_front(19, 1);
    }
#endif
    if (core < 48 || channel < 32) {
        cb_pop_front(13, 7);
    }
    if (core == 48) {
        cb_pop_front(25, 2);
    }
}
