// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// OpenVDN delta-rule solve, one 128x128 matrix pair at a time per core:
//
//     X = (I + A)^-1      Newton-Schulz in residual form from X0 = c I:  E = I - M X,  X <- X + X E
//     transition = Diag(alpha) (X + X^T) / 2      (has_alpha)
//     injection  = B X
//
// Same arithmetic as `linear_ops_openvdn.spd_inverse` / `vdn_factor_apply`, fused. Every fp32 matmul operand is split,
// `x = hi + lo` with `hi = bf16(x)` (rounded to nearest) and `lo = bf16(x - hi)`, and `a b ~= a_hi b_hi + a_hi b_lo +
// a_lo b_hi` is accumulated in fp32 DST. The splits run in DST on the SFPU. X is kept as its bf16 hi and lo parts plus
// its exact fp32 remainder `x - hi` (the seed of the update X + X E). M is kept negated, so E = I + (-M) X: the
// identity enters DST by an identity x identity block matmul ahead of the products.
//
// The Newton-Schulz products run in half row blocks (2 output tiles, their lo parts in DST tiles 2, 3 for the split);
// a half block's three split products share one matmul init (all operands are bf16 tiles of one shape).
//
// Converged stop (stop): from iteration stop_from on, the SFPU also sums the squares of E per lane; one iteration after
// |E|_F <= 2^-6 the core stops (then |E|_2 <= 2^-24). The iteration count stays the upper bound.
//
// Compile-time args: iterations, has_alpha, split_t (the transition out as bf16 hi / lo parts), units, main cores,
// grid width (this core's matrices as in delta_solve_reader.cpp), stop, stop_from.

#include <cstdint>

#include "api/compute/cb_api.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/negative.h"
#include "api/compute/matmul.h"
#include "api/compute/transpose_dest.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"

#ifdef TRISC_MATH
#include "llk_math_eltwise_unary_sfpu_macros.h"
#include "sfpi.h"

namespace ckernel::sfpu {

constexpr int TILE_VECS = 32;  // SFPU vectors in a 32x32 fp32 tile
constexpr int UNROLL = 2;      // vectors per loop step

// DST tiles 0, 1 (plus tiles 2, 3 when ADD_LO) -> x; hi = bf16(x) rounded to nearest in tiles 0, 1, lo = x - hi
// (exact in fp32) in tiles 2, 3. NORM 1: also adds x^2 to the per-lane sums kept in LReg7 across calls (NORM 2:
// starting them from 0), for the residual's Frobenius norm.
template <bool ADD_LO, int NORM>
__attribute__((noinline)) void vdn_split_pair() {
    sfpi::vFloat acc = 0.0f;
    if constexpr (NORM == 1) {
        acc = sfpi::l_reg[sfpi::LRegs::LReg7];
    }
#pragma GCC unroll 1
    for (int v = 0; v < TILE_VECS; v += UNROLL) {
#pragma GCC unroll 4
        for (int k = 0; k < 2 * UNROLL; ++k) {
            const int t = k / UNROLL, u = k % UNROLL;
            sfpi::vFloat x = sfpi::dst_reg[t * TILE_VECS + u];
            if constexpr (ADD_LO) {
                x = x + sfpi::dst_reg[(t + 2) * TILE_VECS + u];
            }
            if constexpr (NORM != 0) {
                acc = x * x + acc;
            }
            const sfpi::vFloat hi = sfpi::convert<sfpi::vFloat16b>(x, sfpi::RoundMode::Nearest);
            sfpi::dst_reg[t * TILE_VECS + u] = hi;
            sfpi::dst_reg[(t + 2) * TILE_VECS + u] = x - hi;
        }
        sfpi::dst_reg += UNROLL;
    }
    if constexpr (NORM != 0) {
        sfpi::l_reg[sfpi::LRegs::LReg7] = acc;
    }
}

// DST tile 0 (fp32) -> hi = bf16(x) rounded to nearest in tile 0, lo = x - hi in tile 1.
__attribute__((noinline)) void vdn_split_one() {
#pragma GCC unroll 1
    for (int v = 0; v < TILE_VECS; ++v) {
        const sfpi::vFloat x = sfpi::dst_reg[0];
        const sfpi::vFloat hi = sfpi::convert<sfpi::vFloat16b>(x, sfpi::RoundMode::Nearest);
        sfpi::dst_reg[0] = hi;
        sfpi::dst_reg[TILE_VECS] = x - hi;
        sfpi::dst_reg++;
    }
}

// Every vector of DST tile 0 <- the per-lane sums in LReg7.
__attribute__((noinline)) void vdn_store_norm() {
    const sfpi::vFloat acc = sfpi::l_reg[sfpi::LRegs::LReg7];
#pragma GCC unroll 1
    for (int v = 0; v < TILE_VECS; ++v) {
        sfpi::dst_reg[0] = acc;
        sfpi::dst_reg++;
    }
}

}  // namespace ckernel::sfpu
#endif  // TRISC_MATH

namespace {

constexpr uint32_t NT = 4;  // tiles per side
constexpr uint32_t TILES = NT * NT;

// fp32 inputs (unpacked to DST)
constexpr uint32_t cb_a = 0;
constexpr uint32_t cb_b = 1;
constexpr uint32_t cb_alpha = 2;  // column-broadcast alpha / 2, one tile per row of tiles
constexpr uint32_t cb_const = 3;  // tiles: 0 identity, 1 zeros, 2 c * identity
constexpr uint32_t cb_norm = 5;   // fp32, the residual's per-lane sums of squares (read by the unpack thread)
// X: hi, lo (bf16) and x - hi (fp32), two sets (current and next iterate) used alternately: an index into a buffer
// is only valid up to its end, so the next iterate cannot sit behind the current one in the same buffer.
constexpr uint32_t cb_x_rem[2] = {7, 20};
constexpr uint32_t cb_x_hi[2] = {10, 21};
constexpr uint32_t cb_x_lo[2] = {11, 22};
// bf16 split parts
constexpr uint32_t cb_m_hi = 8;
constexpr uint32_t cb_m_lo = 9;
constexpr uint32_t cb_e_hi = 12;
constexpr uint32_t cb_e_lo = 13;
constexpr uint32_t cb_b_hi = 14;
constexpr uint32_t cb_b_lo = 15;
// outputs
constexpr uint32_t cb_tr = 16;     // fp32
constexpr uint32_t cb_inj = 17;    // fp32
constexpr uint32_t cb_tr_hi = 18;  // bf16, with split_t
constexpr uint32_t cb_tr_lo = 19;
constexpr uint32_t cb_eye = 23;  // bf16 [I, 0, I]

constexpr uint32_t IDENTITY = 0, ZEROS = 1, START = 2;

// Exact copy of one tile into DST slot `dst`.
FORCE_INLINE void copy_to(uint32_t cb, uint32_t tile, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, tile, dst);
}

// Pack DST slot `dst` as the next tile of `cb` (between tile_regs_wait and tile_regs_release).
FORCE_INLINE void pack_to(uint32_t dst, uint32_t cb) {
    cb_reserve_back(cb, 1);
    pack_reconfig_data_format(cb);
    pack_tile(dst, cb);
    cb_push_back(cb, 1);
}

template <bool ADD_LO, int NORM = 0>
FORCE_INLINE void split_pair_in_dst() {
    MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
    MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::vdn_split_pair<ADD_LO, NORM>, 0, VectorMode::RC_custom)));
}

// DST[0 .. NT) += row block i of (a b), the a_lo b_lo term dropped: three block matmuls (a's row block reused in SrcB
// across b's four column tiles, the k loop in one call).
FORCE_INLINE void split_matmul_row(uint32_t a_hi, uint32_t a_lo, uint32_t b_hi, uint32_t b_lo, uint32_t i) {
    const uint32_t terms[3][2] = {{a_hi, b_hi}, {a_hi, b_lo}, {a_lo, b_hi}};
    for (const auto& term : terms) {
        reconfig_data_format<SrcOrder::Reverse>(term[0], term[1]);
        matmul_block_init(term[0], term[1], 0, NT, 1, NT);
        matmul_block_k(term[0], term[1], i * NT, 0, 0, 0, NT, 1, NT, NT, NT);
    }
}

// The half-block matmul init (ct = 2): shared by all products of a half block.
FORCE_INLINE void half_init(uint32_t a, uint32_t b) {
    reconfig_data_format<SrcOrder::Reverse>(a, b);
    matmul_block_init(a, b, 0, 2, 1, NT);
}

// DST[0, 1] += half h (columns 2 h, 2 h + 1) of row block i of (a b), the a_lo b_lo term dropped; after half_init.
FORCE_INLINE void split_matmul_half(uint32_t a_hi, uint32_t a_lo, uint32_t b_hi, uint32_t b_lo, uint32_t i, uint32_t h) {
    const uint32_t terms[3][2] = {{a_hi, b_hi}, {a_hi, b_lo}, {a_lo, b_hi}};
    for (const auto& term : terms) {
        matmul_block_k(term[0], term[1], i * NT, 2 * h, 0, 0, 2, 1, NT, NT, NT);
    }
}

// The per-lane sums of squares (LReg7) as a tile into cb_norm.
FORCE_INLINE void emit_norm() {
    tile_regs_acquire();
    MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
    MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::vdn_store_norm, 0, VectorMode::RC_custom)));
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, cb_norm);
    tile_regs_release();
}

// Whether |E|_F^2 <= 2^-12 (|E|_F <= 2^-6), on every thread: the unpack thread reads the per-lane sums from cb_norm
// (rows 0..7 of face 0 hold every lane: each vector of the tile is the same 32 lanes) and requires each lane's sum
// <= 2^-17 (32 lanes), comparing the non-negative fp32 bits as integers (a NaN fails), then hands the verdict to the
// math and pack threads.
FORCE_INLINE bool residual_small() {
    uint32_t verdict = 0;
    cb_wait_front(cb_norm, 1);
    UNPACK({
        const auto* sums = reinterpret_cast<volatile uint32_t*>(get_tile_l1_byte_address(get_operand_id(cb_norm), 0));
        uint32_t worst = 0;
        for (uint32_t k = 0; k < 128; ++k) {
            worst = sums[k] > worst ? sums[k] : worst;
        }
        verdict = worst <= 0x37000000u ? 1 : 0;  // 2^-17
        mailbox_write(ckernel::ThreadId::MathThreadId, verdict);
        mailbox_write(ckernel::ThreadId::PackThreadId, verdict);
    })
    MATH(verdict = mailbox_read(ckernel::ThreadId::UnpackThreadId);)
    PACK(verdict = mailbox_read(ckernel::ThreadId::UnpackThreadId);)
    cb_pop_front(cb_norm, 1);
    return verdict != 0;
}

// Split an fp32 matrix streamed through `in` (negated, plus the identity on the diagonal tiles, for M) into hi / lo,
// two tiles at a time. Leaves TILES tiles in each of hi and lo.
FORCE_INLINE void split_input(uint32_t in, bool minus_identity_plus, uint32_t hi, uint32_t lo) {
    for (uint32_t t = 0; t < TILES; t += 2) {
        cb_wait_front(in, 2);
        tile_regs_acquire();
        reconfig_data_format_srca(in);
        copy_init(in);
        copy_tile(in, 0, 0);
        copy_tile(in, 1, 1);
        if (minus_identity_plus) {
            for (uint32_t c = 0; c < 2; ++c) {
                if ((t + c) / NT == (t + c) % NT) {
                    copy_to(cb_const, IDENTITY, 2);
                    add_binary_tile_init();
                    add_binary_tile(c, 2, c);
                }
            }
            negative_tile_init();  // exact
            negative_tile(0);
            negative_tile(1);
        }
        split_pair_in_dst<false>();
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, hi);
        pack_to(1, hi);
        pack_to(2, lo);
        pack_to(3, lo);
        tile_regs_release();
        cb_pop_front(in, 2);
    }
    cb_wait_front(hi, TILES);
    cb_wait_front(lo, TILES);
}

}  // namespace

void kernel_main() {
    constexpr uint32_t iterations = get_compile_time_arg_val(0);
    constexpr bool split_t = get_compile_time_arg_val(2) != 0;
    constexpr uint32_t units = get_compile_time_arg_val(3);
    constexpr uint32_t main_cores = get_compile_time_arg_val(4);
    constexpr uint32_t grid_x = get_compile_time_arg_val(5);
    constexpr uint32_t stop_from = get_compile_time_arg_val(7);
    const uint32_t index = get_absolute_logical_y() * grid_x + get_absolute_logical_x();
    // A core of the second set of matrices (no alpha, see delta_solve's `extra`) computes no transition and runs the
    // full count (it never sets the launch time).
    const bool in_main = index < main_cores;
    const uint32_t num_matrices = in_main ? units / main_cores + (index < units % main_cores ? 1 : 0) : 1;
    const bool has_alpha = get_compile_time_arg_val(1) != 0 && in_main;
    const bool stop = get_compile_time_arg_val(6) != 0 && in_main;

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_m_hi, cb_x_hi[0], cb_x_rem[0]);
    cb_wait_front(cb_const, 3);
    for (uint32_t t = 0; t < 3; ++t) {  // [I, 0, I] as bf16 tiles (exact)
        tile_regs_acquire();
        copy_to(cb_const, t == 1 ? ZEROS : IDENTITY, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, cb_eye);
        tile_regs_release();
    }
    cb_wait_front(cb_eye, 3);

    for (uint32_t m = 0; m < num_matrices; ++m) {
        split_input(cb_a, true, cb_m_hi, cb_m_lo);  // -M = -(A + I)

        // X0 = c I: hi = c I (c is bf16-exact), lo = remainder = 0.
        uint32_t cur = 0;
        for (uint32_t t = 0; t < TILES; ++t) {
            tile_regs_acquire();
            copy_to(cb_const, (t / NT == t % NT) ? START : ZEROS, 0);
            copy_to(cb_const, ZEROS, 1);
            tile_regs_commit();
            tile_regs_wait();
            pack_to(0, cb_x_hi[cur]);
            pack_to(1, cb_x_rem[cur]);
            pack_to(1, cb_x_lo[cur]);
            tile_regs_release();
        }
        cb_wait_front(cb_x_rem[cur], TILES);
        cb_wait_front(cb_x_hi[cur], TILES);
        cb_wait_front(cb_x_lo[cur], TILES);

        uint32_t stop_at = iterations;
        for (uint32_t it = 0; it < iterations; ++it) {
            const uint32_t x_rem = cb_x_rem[cur], x_hi = cb_x_hi[cur], x_lo = cb_x_lo[cur];
            const uint32_t nx_rem = cb_x_rem[1 - cur], nx_hi = cb_x_hi[1 - cur], nx_lo = cb_x_lo[1 - cur];
            const bool check = stop && it >= stop_from;
            // E = I - M X: I by the identity matmul on the diagonal tile, then the products, then the SFPU split.
            for (uint32_t i = 0; i < NT; ++i) {
                for (uint32_t h = 0; h < 2; ++h) {
                    tile_regs_acquire();
                    half_init(cb_m_hi, x_hi);
                    if (i / 2 == h) {
                        matmul_block_k(cb_eye, cb_eye, 0, i % 2, 0, 0, 2, 1, NT, 1, 1);
                    }
                    split_matmul_half(cb_m_hi, cb_m_lo, x_hi, x_lo, i, h);
                    if (!check) {
                        split_pair_in_dst<false>();
                    } else if (i == 0 && h == 0) {
                        split_pair_in_dst<false, 2>();
                    } else {
                        split_pair_in_dst<false, 1>();
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_to(0, cb_e_hi);
                    pack_to(1, cb_e_hi);
                    pack_to(2, cb_e_lo);
                    pack_to(3, cb_e_lo);
                    tile_regs_release();
                }
            }
            if (check) {
                emit_norm();
            }
            cb_wait_front(cb_e_hi, TILES);
            cb_wait_front(cb_e_lo, TILES);
            // X_next = X + X E: DST starts at X's hi half row block with its fp32 remainder in tiles 2, 3 (added by
            // the split, exact: X = hi + remainder).
            for (uint32_t i = 0; i < NT; ++i) {
                for (uint32_t h = 0; h < 2; ++h) {
                    tile_regs_acquire();
                    reconfig_data_format_srca(x_hi);
                    copy_init(x_hi);
                    for (uint32_t c = 0; c < 2; ++c) {
                        copy_tile(x_hi, i * NT + 2 * h + c, c);
                    }
                    reconfig_data_format_srca(x_rem);
                    copy_init(x_rem);
                    for (uint32_t c = 0; c < 2; ++c) {
                        copy_tile(x_rem, i * NT + 2 * h + c, 2 + c);
                    }
                    half_init(x_hi, cb_e_hi);
                    split_matmul_half(x_hi, x_lo, cb_e_hi, cb_e_lo, i, h);
                    split_pair_in_dst<true>();
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_to(0, nx_hi);
                    pack_to(1, nx_hi);
                    pack_to(2, nx_rem);
                    pack_to(3, nx_rem);
                    pack_to(2, nx_lo);
                    pack_to(3, nx_lo);
                    tile_regs_release();
                }
            }
            cb_pop_front(cb_e_hi, TILES);
            cb_pop_front(cb_e_lo, TILES);
            cb_pop_front(x_rem, TILES);
            cb_pop_front(x_hi, TILES);
            cb_pop_front(x_lo, TILES);
            cb_wait_front(nx_rem, TILES);
            cb_wait_front(nx_hi, TILES);
            cb_wait_front(nx_lo, TILES);
            cur = 1 - cur;
            if (check) {
                const bool small = residual_small();  // always read: the norm tile must leave cb_norm
                if (it == stop_at) {
                    break;
                }
                if (small && stop_at == iterations) {
                    stop_at = it + 1;
                }
            }
        }
        cb_pop_front(cb_m_hi, TILES);
        cb_pop_front(cb_m_lo, TILES);
        const uint32_t x_rem = cb_x_rem[cur], x_hi = cb_x_hi[cur], x_lo = cb_x_lo[cur];

        // transition = Diag(alpha) (X + X^T) / 2 (the transposed tile transposed in DST, exact; the reader supplies
        // alpha / 2): row-tile i scaled by alpha's column-broadcast tile i, then split for the scan (split_t).
        if (has_alpha) {
            cb_wait_front(cb_alpha, NT);
            for (uint32_t i = 0; i < NT; ++i) {
                for (uint32_t j = 0; j < NT; ++j) {
                    tile_regs_acquire();
                    copy_to(x_hi, i * NT + j, 0);  // X = hi + remainder, both tiles
                    copy_to(x_rem, i * NT + j, 1);
                    add_binary_tile_init();
                    add_binary_tile(0, 1, 0);
                    copy_to(x_hi, j * NT + i, 1);
                    copy_to(x_rem, j * NT + i, 2);
                    add_binary_tile_init();
                    add_binary_tile(1, 2, 1);
                    transpose_dest_init<true>();
                    transpose_dest<true>(1);
                    add_binary_tile_init();
                    add_binary_tile(0, 1, 0);
                    copy_to(cb_alpha, i, 1);
                    mul_binary_tile_init();
                    mul_binary_tile(0, 1, 0);
                    if constexpr (split_t) {
                        MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
                        MATH((_llk_math_eltwise_unary_sfpu_params_(
                            ckernel::sfpu::vdn_split_one, 0, VectorMode::RC_custom)));
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    if constexpr (split_t) {
                        pack_to(0, cb_tr_hi);
                        pack_to(1, cb_tr_lo);
                    } else {
                        pack_to(0, cb_tr);
                    }
                    tile_regs_release();
                }
            }
            cb_pop_front(cb_alpha, NT);
        }

        // injection = B X.
        split_input(cb_b, false, cb_b_hi, cb_b_lo);
        for (uint32_t i = 0; i < NT; ++i) {
            tile_regs_acquire();
            split_matmul_row(cb_b_hi, cb_b_lo, x_hi, x_lo, i);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < NT; ++j) {
                pack_to(j, cb_inj);
            }
            tile_regs_release();
        }
        cb_pop_front(cb_b_hi, TILES);
        cb_pop_front(cb_b_lo, TILES);
        cb_pop_front(x_rem, TILES);
        cb_pop_front(x_hi, TILES);
        cb_pop_front(x_lo, TILES);
    }
}
