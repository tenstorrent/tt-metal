// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// OpenVDN delta-rule solve, one 128x128 matrix pair at a time per core:
//
//     X = (I + A)^-1      Newton-Schulz in residual form from X0 = c I:  E = I - M X,  X <- X + X E
//     transition = Diag(alpha) X      (HAS_ALPHA)
//     injection  = B X
//
// Same arithmetic as `linear_ops_openvdn.spd_inverse` / `vdn_factor_apply`, fused: every fp32 product is split, each
// fp32 operand `x = hi + lo` with `hi = bf16(x)`, `lo = bf16(x - hi)`, and `a b ~= a_hi b_hi + a_hi b_lo + a_lo b_hi`
// is accumulated in fp32 DST. The Newton-Schulz products run a row block at a time (three block matmuls) onto DST
// seeded with the added term (I, or X; M is kept negated so E = I + (-M) X), so no separate add; the alpha scaling
// and symmetrisation run on the SFPU in fp32; fp32 tiles enter DST unpacked to DST (exact). The whole matrix and its
// split parts stay in L1 between iterations.
//
// Compile-time args: iterations, has_alpha, split_t, e_split, units, main cores, grid width (this core's matrices as in
// delta_solve_reader.cpp), dst_split, stop (see kernel_main), SKIP (timing probes), ONE_INIT, GROUP_SEED, FAST_ONCE,
// EYE_MM.

#include <cstdint>

#include "api/compute/cb_api.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/fill.h"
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

// DST tiles 0, 1 (plus tiles 2, 3 when ADD_LO) -> x; hi = bf16(x) rounded to nearest in tiles 0, 1, lo = x - hi
// (exact in fp32) in tiles 2, 3. NORM 1: also adds x^2 to the per-lane sums kept in LReg7 across calls (NORM 2:
// starting them from 0), for the residual's Frobenius norm.
template <bool ADD_LO, int NORM, int UNROLL = 1>
__attribute__((noinline)) void vdn_split_pair() {
    sfpi::vFloat acc = 0.0f;
    if constexpr (NORM == 1) {
        acc = sfpi::l_reg[sfpi::LRegs::LReg7];
    }
    // UNROLL vectors per loop step (less loop overhead; the SFPU issues one instruction a cycle).
#pragma GCC unroll 1
    for (int v = 0; v < TILE_VECS; v += UNROLL) {
#pragma GCC unroll 8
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
// Timing probes only (wrong results), in the iterations: 1 no matmuls, 2 no SFPU splits, 4 no DST seeds, 8 no packs,
// 16 no seeds of E, 32 no seeds of X.
constexpr uint32_t SKIP = get_compile_time_arg_val(9);
// ONE_INIT: a half block's three split products share one matmul init and format reconfig (all operands are bf16
// tiles of the same shape, so the init is the same; only the buffers differ, and each call names them).
constexpr bool ONE_INIT = get_compile_time_arg_val(10) != 0;
// GROUP_SEED: a half block's seed copies grouped by source buffer, one reconfig + copy init per group.
constexpr bool GROUP_SEED = get_compile_time_arg_val(11) != 0;
// FAST_ONCE: the once-per-matrix splits (M, B, the transition) in DST on the SFPU instead of through L1.
constexpr bool FAST_ONCE = get_compile_time_arg_val(12) != 0;
// EYE_MM: E = I - M X starts from an empty DST, I added by one more block matmul (identity x identity, bf16, exact)
// instead of seed copies of I and zeros.
constexpr bool EYE_MM = get_compile_time_arg_val(13) != 0;
constexpr uint32_t cb_eye = 23;  // bf16 [I, 0, I] (EYE_MM)
// SFPU_UNROLL: vectors per step of the split's loop (1, 2 or 4).
constexpr int SFPU_UNROLL = get_compile_time_arg_val(14);
// STOP_FROM: the converged stop's residual check from this iteration on (it costs ~2 us an iteration).
constexpr uint32_t STOP_FROM = get_compile_time_arg_val(15);

// fp32 inputs and work buffers (unpacked to DST)
constexpr uint32_t cb_a = 0;
constexpr uint32_t cb_b = 1;
constexpr uint32_t cb_alpha = 2;  // column-broadcast alpha, one tile per row of tiles
constexpr uint32_t cb_const = 3;  // tiles: 0 identity, 1 zeros, 2 c * identity
constexpr uint32_t cb_tmp = 6;  // fp32 staging for a split (16 tiles)
// X and its split parts, two sets (current and next iterate) used alternately: an index into a buffer is only valid
// up to its end, so the next iterate cannot sit behind the current one in the same buffer.
constexpr uint32_t cb_x32[2] = {7, 20};
constexpr uint32_t cb_x_hi[2] = {10, 21};
constexpr uint32_t cb_x_lo[2] = {11, 22};
// bf16 split parts
constexpr uint32_t cb_m_hi = 8;
constexpr uint32_t cb_m_lo = 9;
constexpr uint32_t cb_e_hi = 12;
constexpr uint32_t cb_e_lo = 13;
constexpr uint32_t cb_b_hi = 14;
constexpr uint32_t cb_b_lo = 15;
// outputs, fp32
constexpr uint32_t cb_tr = 16;
constexpr uint32_t cb_inj = 17;
constexpr uint32_t cb_tr_hi = 18;  // bf16, with split_t
constexpr uint32_t cb_tr_lo = 19;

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

// DST[0 .. NT) += row block i of (a b), the a_lo b_lo term dropped: three block matmuls (a's row block reused in SrcB
// across b's four column tiles, the k loop in one call) instead of 48 tile matmuls with an init per output tile.
FORCE_INLINE void split_matmul_row(uint32_t a_hi, uint32_t a_lo, uint32_t b_hi, uint32_t b_lo, uint32_t i) {
    const uint32_t terms[3][2] = {{a_hi, b_hi}, {a_hi, b_lo}, {a_lo, b_hi}};
    for (const auto& term : terms) {
        reconfig_data_format<SrcOrder::Reverse>(term[0], term[1]);
        matmul_block_init(term[0], term[1], 0, NT, 1, NT);
        matmul_block_k(term[0], term[1], i * NT, 0, 0, 0, NT, 1, NT, NT, NT);
    }
}

// DST[0 .. NT) += row block i of (a b) with a split and b bf16 only: a_hi b + a_lo b.
FORCE_INLINE void split_matmul_row2(uint32_t a_hi, uint32_t a_lo, uint32_t b, uint32_t i) {
    const uint32_t terms[2] = {a_hi, a_lo};
    for (const auto a : terms) {
        reconfig_data_format<SrcOrder::Reverse>(a, b);
        matmul_block_init(a, b, 0, NT, 1, NT);
        matmul_block_k(a, b, i * NT, 0, 0, 0, NT, 1, NT, NT, NT);
    }
}

// lo[t] = f32[base + t] - hi[base + t] for the TILES tiles of a matrix, pushed to `lo`. Both inputs must be waited for.
FORCE_INLINE void make_lo(uint32_t f32, uint32_t hi, uint32_t lo, uint32_t base) {
    for (uint32_t t = 0; t < TILES; ++t) {
        tile_regs_acquire();
        copy_to(f32, base + t, 0);
        copy_to(hi, base + t, 1);
        sub_binary_tile_init();
        sub_binary_tile(0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, lo);
        tile_regs_release();
    }
}

// DST tiles 0, 1 (+ tiles 2, 3 with add_lo) split in place: hi in 0, 1, lo (fp32) in 2, 3.
template <bool ADD_LO, int NORM = 0>
FORCE_INLINE void split_pair_in_dst() {
    if constexpr ((SKIP & 2) != 0) {
        return;
    }
    MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
    MATH((_llk_math_eltwise_unary_sfpu_params_(
        ckernel::sfpu::vdn_split_pair<ADD_LO, NORM, SFPU_UNROLL>, 0, VectorMode::RC_custom)));
}

constexpr uint32_t cb_norm = 5;  // fp32, the residual's per-lane sums of squares (read by the unpack thread)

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

// DST[0, 1] += half h (columns 2 h, 2 h + 1) of row block i of (a b), the a_lo b_lo term dropped (ct = 2 blocks).
FORCE_INLINE void split_matmul_half(
    uint32_t a_hi, uint32_t a_lo, uint32_t b_hi, uint32_t b_lo, uint32_t i, uint32_t h, bool init = true) {
    if constexpr ((SKIP & 1) != 0) {
        return;
    }
    const uint32_t terms[3][2] = {{a_hi, b_hi}, {a_hi, b_lo}, {a_lo, b_hi}};
    bool first = init;
    for (const auto& term : terms) {
        if (!ONE_INIT || first) {
            reconfig_data_format<SrcOrder::Reverse>(term[0], term[1]);
            matmul_block_init(term[0], term[1], 0, 2, 1, NT);
            first = false;
        }
        matmul_block_k(term[0], term[1], i * NT, 2 * h, 0, 0, 2, 1, NT, NT, NT);
    }
}

// Iteration-loop wrappers for the timing probes.
FORCE_INLINE void seed_to(uint32_t cb, uint32_t tile, uint32_t dst) {
    if constexpr ((SKIP & 4) == 0) {
        copy_to(cb, tile, dst);
    }
}

FORCE_INLINE void it_pack(uint32_t dst, uint32_t cb) {
    if constexpr ((SKIP & 8) == 0) {
        pack_to(dst, cb);
    } else {
        cb_reserve_back(cb, 1);
        cb_push_back(cb, 1);
    }
}

// Split an fp32 matrix streamed through `in` (plus the identity on the diagonal tiles when `add_identity`) into
// hi/lo. Leaves TILES tiles in each of hi and lo.
FORCE_INLINE void split_input(uint32_t in, bool add_identity, uint32_t hi, uint32_t lo, bool negate = false) {
    for (uint32_t t = 0; t < TILES; ++t) {
        cb_wait_front(in, 1);
        tile_regs_acquire();
        copy_to(in, 0, 0);
        if (add_identity) {
            copy_to(cb_const, (t / NT == t % NT) ? IDENTITY : ZEROS, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
        }
        if (negate) {  // exact; its bf16 parts are the negated parts
            negative_tile_init();
            negative_tile(0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, cb_tmp);
        pack_to(0, hi);
        tile_regs_release();
        cb_pop_front(in, 1);
    }
    cb_wait_front(cb_tmp, TILES);
    cb_wait_front(hi, TILES);
    make_lo(cb_tmp, hi, lo, 0);
    cb_pop_front(cb_tmp, TILES);
    cb_wait_front(lo, TILES);
}

// split_input in DST: tiles in pairs, hi / lo split on the SFPU (FAST_ONCE).
FORCE_INLINE void split_input_dst(uint32_t in, bool add_identity, uint32_t hi, uint32_t lo, bool negate = false) {
    for (uint32_t t = 0; t < TILES; t += 2) {
        cb_wait_front(in, 2);
        tile_regs_acquire();
        reconfig_data_format_srca(in);
        copy_init(in);
        copy_tile(in, 0, 0);
        copy_tile(in, 1, 1);
        if (add_identity) {
            for (uint32_t c = 0; c < 2; ++c) {
                if ((t + c) / NT == (t + c) % NT) {
                    copy_to(cb_const, IDENTITY, 2);
                    add_binary_tile_init();
                    add_binary_tile(c, 2, c);
                }
            }
        }
        if (negate) {
            negative_tile_init();
            negative_tile(0);
            negative_tile(1);
        }
        MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
        MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::vdn_split_pair<false, 0>, 0, VectorMode::RC_custom)));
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
    constexpr bool split_t = get_compile_time_arg_val(2) != 0;  // transition out as bf16 hi / lo parts
    constexpr bool e_split = get_compile_time_arg_val(3) != 0;  // the update X E with E split too (the old way)
    constexpr uint32_t units = get_compile_time_arg_val(4);
    constexpr uint32_t main_cores = get_compile_time_arg_val(5);
    constexpr uint32_t grid_x = get_compile_time_arg_val(6);
    const uint32_t index = get_absolute_logical_y() * grid_x + get_absolute_logical_x();
    // A core of the second set of matrices (no alpha, see delta_solve's `extra`) computes no transition.
    const bool in_main = index < main_cores;
    const uint32_t num_matrices = in_main ? units / main_cores + (index < units % main_cores ? 1 : 0) : 1;
    const bool has_alpha = get_compile_time_arg_val(1) != 0 && in_main;
    // dst_split: E and X are split into hi / lo in DST on the SFPU (half row blocks of 2 tiles, the lo parts in DST
    // tiles 2, 3), and X is kept as hi (bf16) + lo (fp32, exact) instead of fp32 + the two parts; without it the
    // split goes through L1 (pack fp32, unpack it and the packed hi again, subtract on the SFPU, pack lo).
    constexpr bool dst_split = get_compile_time_arg_val(7) != 0;
    // stop (with dst_split): end the iterations one after the residual's Frobenius norm is <= 2^-6, instead of always
    // running the count for the worst start (eigenvalues of I + A spread over all of [1, max_eig]).
    // The main set's cores only: the extra set (the text state, see delta_solve) runs on cores of its own and never
    // sets the launch time, so it keeps the full count.
    const bool stop = get_compile_time_arg_val(8) != 0 && dst_split && in_main;

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_m_hi, cb_x_hi[0], cb_x32[0]);
    cb_wait_front(cb_const, 3);
    if constexpr (EYE_MM) {  // [I, 0, I] as bf16 tiles (exact)
        for (uint32_t t = 0; t < 3; ++t) {
            tile_regs_acquire();
            copy_to(cb_const, t == 1 ? ZEROS : IDENTITY, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_to(0, cb_eye);
            tile_regs_release();
        }
        cb_wait_front(cb_eye, 3);
    }

    for (uint32_t m = 0; m < num_matrices; ++m) {
        // M = A + I, split.
        // -M = -(A + I), so E = I + (-M) X accumulates in DST
        if constexpr (FAST_ONCE) {
            split_input_dst(cb_a, true, cb_m_hi, cb_m_lo, true);
        } else {
            split_input(cb_a, true, cb_m_hi, cb_m_lo, true);
        }

        // X0 = c I (c is bf16-exact, so X0's lo part is zero).
        uint32_t cur = 0;
        if constexpr (dst_split) {  // hi = c I, lo = 0
            for (uint32_t t = 0; t < TILES; ++t) {
                tile_regs_acquire();
                copy_to(cb_const, (t / NT == t % NT) ? START : ZEROS, 0);
                copy_to(cb_const, ZEROS, 1);
                tile_regs_commit();
                tile_regs_wait();
                pack_to(0, cb_x_hi[cur]);
                pack_to(1, cb_x32[cur]);
                pack_to(1, cb_x_lo[cur]);
                tile_regs_release();
            }
        } else {
        for (uint32_t t = 0; t < TILES; ++t) {
            tile_regs_acquire();
            copy_to(cb_const, (t / NT == t % NT) ? START : ZEROS, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_to(0, cb_x32[cur]);
            pack_to(0, cb_x_hi[cur]);
            tile_regs_release();
        }
        cb_wait_front(cb_x32[cur], TILES);
        cb_wait_front(cb_x_hi[cur], TILES);
        make_lo(cb_x32[cur], cb_x_hi[cur], cb_x_lo[cur], 0);
        }
        cb_wait_front(cb_x32[cur], TILES);
        cb_wait_front(cb_x_hi[cur], TILES);
        cb_wait_front(cb_x_lo[cur], TILES);

        uint32_t stop_at = iterations;
        for (uint32_t it = 0; it < iterations && dst_split; ++it) {
            const uint32_t xlo32 = cb_x32[cur], x_hi = cb_x_hi[cur], x_lo = cb_x_lo[cur];
            const uint32_t nxlo32 = cb_x32[1 - cur], nx_hi = cb_x_hi[1 - cur], nx_lo = cb_x_lo[1 - cur];
            // E = I - M X: DST starts at I's half row block, the matmuls add (-M) X, the SFPU splits it.
            for (uint32_t i = 0; i < NT; ++i) {
                for (uint32_t h = 0; h < 2; ++h) {
                    tile_regs_acquire();
                    if constexpr ((SKIP & 16) == 0 && !EYE_MM) {
                        if constexpr (GROUP_SEED) {
                            if constexpr ((SKIP & 4) == 0) {
                                reconfig_data_format_srca(cb_const);
                                copy_init(cb_const);
                                for (uint32_t c = 0; c < 2; ++c) {
                                    copy_tile(cb_const, i == 2 * h + c ? IDENTITY : ZEROS, c);
                                }
                            }
                        } else {
                            for (uint32_t c = 0; c < 2; ++c) {
                                seed_to(cb_const, i == 2 * h + c ? IDENTITY : ZEROS, c);
                            }
                        }
                    }
                    if constexpr (EYE_MM && (SKIP & 1) == 0) {
                        // I first (as the seed was: the products then add to it), by a block matmul whose init the
                        // split products share (same shapes and formats).
                        reconfig_data_format<SrcOrder::Reverse>(cb_m_hi, x_hi);
                        matmul_block_init(cb_m_hi, x_hi, 0, 2, 1, NT);
                        if (i / 2 == h) {  // the diagonal tile is in this half
                            matmul_block_k(cb_eye, cb_eye, 0, i % 2, 0, 0, 2, 1, NT, 1, 1);
                        }
                        split_matmul_half(cb_m_hi, cb_m_lo, x_hi, x_lo, i, h, !ONE_INIT);
                    } else {
                        split_matmul_half(cb_m_hi, cb_m_lo, x_hi, x_lo, i, h);
                    }
                    if (!stop || it < STOP_FROM) {
                        split_pair_in_dst<false>();
                    } else if (i == 0 && h == 0) {
                        split_pair_in_dst<false, 2>();
                    } else {
                        split_pair_in_dst<false, 1>();
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    it_pack(0, cb_e_hi);
                    it_pack(1, cb_e_hi);
                    if constexpr (e_split) {
                        it_pack(2, cb_e_lo);
                        it_pack(3, cb_e_lo);
                    }
                    tile_regs_release();
                }
            }
            if (stop && it >= STOP_FROM) {
                emit_norm();
            }
            cb_wait_front(cb_e_hi, TILES);
            if constexpr (e_split) {
                cb_wait_front(cb_e_lo, TILES);
            }
            // X_next = X + X E: DST starts at X's hi half row block, its fp32 lo in tiles 2, 3 (added by the split,
            // exact: X = hi + lo).
            for (uint32_t i = 0; i < NT; ++i) {
                for (uint32_t h = 0; h < 2; ++h) {
                    tile_regs_acquire();
                    if constexpr ((SKIP & 32) == 0) {
                        if constexpr (GROUP_SEED) {
                            if constexpr ((SKIP & 4) == 0) {
                                reconfig_data_format_srca(x_hi);
                                copy_init(x_hi);
                                for (uint32_t c = 0; c < 2; ++c) {
                                    copy_tile(x_hi, i * NT + 2 * h + c, c);
                                }
                                reconfig_data_format_srca(xlo32);
                                copy_init(xlo32);
                                for (uint32_t c = 0; c < 2; ++c) {
                                    copy_tile(xlo32, i * NT + 2 * h + c, 2 + c);
                                }
                            }
                        } else {
                            for (uint32_t c = 0; c < 2; ++c) {
                                seed_to(x_hi, i * NT + 2 * h + c, c);
                                seed_to(xlo32, i * NT + 2 * h + c, 2 + c);
                            }
                        }
                    }
                    if constexpr (e_split) {
                        split_matmul_half(x_hi, x_lo, cb_e_hi, cb_e_lo, i, h);
                    } else {
                        const uint32_t terms[2] = {x_hi, x_lo};
                        for (const auto a : terms) {
                            reconfig_data_format<SrcOrder::Reverse>(a, cb_e_hi);
                            matmul_block_init(a, cb_e_hi, 0, 2, 1, NT);
                            matmul_block_k(a, cb_e_hi, i * NT, 2 * h, 0, 0, 2, 1, NT, NT, NT);
                        }
                    }
                    split_pair_in_dst<true>();
                    tile_regs_commit();
                    tile_regs_wait();
                    it_pack(0, nx_hi);
                    it_pack(1, nx_hi);
                    it_pack(2, nxlo32);
                    it_pack(3, nxlo32);
                    it_pack(2, nx_lo);
                    it_pack(3, nx_lo);
                    tile_regs_release();
                }
            }
            cb_pop_front(cb_e_hi, TILES);
            if constexpr (e_split) {
                cb_pop_front(cb_e_lo, TILES);
            }
            cb_pop_front(xlo32, TILES);
            cb_pop_front(x_hi, TILES);
            cb_pop_front(x_lo, TILES);
            cb_wait_front(nxlo32, TILES);
            cb_wait_front(nx_hi, TILES);
            cb_wait_front(nx_lo, TILES);
            cur = 1 - cur;
            if (stop && it >= STOP_FROM) {
                // Converged stop: once |E|_F <= 2^-6 the update just made leaves a residual E^2 <= 2^-12, and one
                // more iteration E^4 <= 2^-24 (|E|_2 <= |E|_F); the fixed count stays the upper bound.
                const bool small = residual_small();  // always read: the norm tile must leave cb_norm
                if (it == stop_at) {
                    break;
                }
                if (small && stop_at == iterations) {
                    stop_at = it + 1;
                }
            }
        }

        for (uint32_t it = 0; it < iterations && !dst_split; ++it) {
            const uint32_t x32 = cb_x32[cur], x_hi = cb_x_hi[cur], x_lo = cb_x_lo[cur];
            const uint32_t nx32 = cb_x32[1 - cur], nx_hi = cb_x_hi[1 - cur], nx_lo = cb_x_lo[1 - cur];
            // E = I - M X, split (fp32 staging in cb_tmp): DST starts at I's row block and the matmuls add (-M) X.
            for (uint32_t i = 0; i < NT; ++i) {
                tile_regs_acquire();
                for (uint32_t j = 0; j < NT; ++j) {
                    copy_to(cb_const, i == j ? IDENTITY : ZEROS, j);
                }
                split_matmul_row(cb_m_hi, cb_m_lo, x_hi, x_lo, i);
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t j = 0; j < NT; ++j) {
                    if constexpr (e_split) {
                        pack_to(j, cb_tmp);
                    }
                    pack_to(j, cb_e_hi);
                }
                tile_regs_release();
            }
            cb_wait_front(cb_e_hi, TILES);
            if constexpr (e_split) {
                cb_wait_front(cb_tmp, TILES);
                make_lo(cb_tmp, cb_e_hi, cb_e_lo, 0);
                cb_pop_front(cb_tmp, TILES);
                cb_wait_front(cb_e_lo, TILES);
            }

            // X_next = X + X E into the other set, then its lo part; the current X is dropped. Without e_split the
            // update takes E as bf16 only (X_hi E + X_lo E): the residual form corrects the update's error at the next
            // step (E' = E^2 - M X dE, |dE| <= 2^-9 |E|), so only the residual E = I - M X needs full precision; the
            // quadratic phase is unchanged and the last steps still contract by 2^-9 each.
            for (uint32_t i = 0; i < NT; ++i) {
                tile_regs_acquire();
                for (uint32_t j = 0; j < NT; ++j) {
                    copy_to(x32, i * NT + j, j);
                }
                if constexpr (e_split) {
                    split_matmul_row(x_hi, x_lo, cb_e_hi, cb_e_lo, i);
                } else {
                    split_matmul_row2(x_hi, x_lo, cb_e_hi, i);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t j = 0; j < NT; ++j) {
                    pack_to(j, nx32);
                    pack_to(j, nx_hi);
                }
                tile_regs_release();
            }
            cb_pop_front(cb_e_hi, TILES);
            if constexpr (e_split) {
                cb_pop_front(cb_e_lo, TILES);
            }
            cb_pop_front(x32, TILES);
            cb_pop_front(x_hi, TILES);
            cb_pop_front(x_lo, TILES);
            cb_wait_front(nx32, TILES);
            cb_wait_front(nx_hi, TILES);
            make_lo(nx32, nx_hi, nx_lo, 0);
            cb_wait_front(nx_lo, TILES);
            cur = 1 - cur;
        }
        cb_pop_front(cb_m_hi, TILES);
        cb_pop_front(cb_m_lo, TILES);
        const uint32_t x32 = cb_x32[cur], x_hi = cb_x_hi[cur], x_lo = cb_x_lo[cur];

        // transition = Diag(alpha) (X + X^T) / 2 (symmetrised as the composite does; the transposed tile is transposed
        // in DST, exact): row-tile i scaled by alpha's column-broadcast tile i (fp32, exact product).
        if (has_alpha) {
            cb_wait_front(cb_alpha, NT);
            for (uint32_t i = 0; i < NT; ++i) {
                for (uint32_t j = 0; j < NT; ++j) {
                    tile_regs_acquire();
                    if constexpr (dst_split) {  // X = hi + lo (fp32), both tiles
                        copy_to(x_hi, i * NT + j, 0);
                        copy_to(x32, i * NT + j, 1);
                        add_binary_tile_init();
                        add_binary_tile(0, 1, 0);
                        copy_to(x_hi, j * NT + i, 1);
                        copy_to(x32, j * NT + i, 2);
                        add_binary_tile_init();
                        add_binary_tile(1, 2, 1);
                    } else {
                        copy_to(x32, i * NT + j, 0);
                        copy_to(x32, j * NT + i, 1);
                    }
                    transpose_dest_init<true>();
                    transpose_dest<true>(1);
                    add_binary_tile_init();
                    add_binary_tile(0, 1, 0);
                    if constexpr (!FAST_ONCE) {  // with FAST_ONCE the reader halves alpha instead (exact)
                        fill_tile_init();
                        fill_tile(1, 0.5f);
                        mul_binary_tile_init();
                        mul_binary_tile(0, 1, 0);
                    }
                    copy_to(cb_alpha, i, 1);
                    mul_binary_tile_init();
                    mul_binary_tile(0, 1, 0);
                    if constexpr (split_t && FAST_ONCE) {
                        MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
                        MATH((_llk_math_eltwise_unary_sfpu_params_(
                            ckernel::sfpu::vdn_split_one, 0, VectorMode::RC_custom)));
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    if constexpr (split_t && FAST_ONCE) {
                        pack_to(0, cb_tr_hi);
                        pack_to(1, cb_tr_lo);
                    } else if constexpr (split_t) {
                        pack_to(0, cb_tmp);
                        pack_to(0, cb_tr_hi);
                    } else {
                        pack_to(0, cb_tr);
                    }
                    tile_regs_release();
                }
            }
            cb_pop_front(cb_alpha, NT);
            if constexpr (split_t && !FAST_ONCE) {
                // The scan's operand split, once here rather than in each of its cores at every step.
                cb_wait_front(cb_tmp, TILES);
                cb_wait_front(cb_tr_hi, TILES);
                make_lo(cb_tmp, cb_tr_hi, cb_tr_lo, 0);
                cb_pop_front(cb_tmp, TILES);
            }
        }

        // injection = B X.
        if constexpr (FAST_ONCE) {
            split_input_dst(cb_b, false, cb_b_hi, cb_b_lo);
        } else {
            split_input(cb_b, false, cb_b_hi, cb_b_lo);
        }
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
        cb_pop_front(x32, TILES);
        cb_pop_front(x_hi, TILES);
        cb_pop_front(x_lo, TILES);
    }
}
