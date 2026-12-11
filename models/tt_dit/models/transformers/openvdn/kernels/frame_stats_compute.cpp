// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// OpenVDN frame statistics, one unit (frame, head) at a time per core:
//
//     A = sym(K^T diag(beta) K)      B = (V beta)^T K       (K, V: S x 128 bf16; A, B: 128 x 128 fp32)
//
// The matrix unit contracts SrcB's columns with SrcA's rows, and the contraction here (tokens) is the row index of
// every input tile, so the left operand must reach SrcB transposed. It is made by a prep step whose multiply already
// runs through SrcA, where the unpacker transposes for free: SrcA = K^T (or V^T) tile, SrcB = beta^T as a row
// broadcast, ELWMUL at HiFi4 gives (beta K)^T exactly in fp32 DST. That is packed to bf16 (hi); a second multiply
// plus DST += 0 - hi gives the exact residual (lo, at most 8 bits, so bf16-exact). (V beta)^T is one multiply
// packed to bf16, the reference's rounding. The matmuls then take in0 (SrcB) = hi / lo / (V beta) tiles and
// in1 (SrcA) = K as read, so A and B come out in place; A's lower blocks are its upper blocks transposed in DST, its
// diagonal blocks (X + X^T) / 2.
//
// Fidelity (SrcA multiplies 5 + 5 bits, SrcB 7 + 4): hi x K and (V beta) x K at HiFi3 (the dropped phase is below
// the lane rounding of every matmul), lo x K at LoFi (lo <= 2^-8 of the product). Sums in fp32 DST; the packer adds
// each chunk's partial sums to the fp32 accumulators in L1.
//
// Rows are taken CHUNK row tiles at a time: prep of the chunk, then 7 DST groups of up to 4 fp32 tiles
// (A_{0..3,3}; A_{0..2,2} + A_{0,0}; A_{0,1}, A_{1,1}; B_{0..3,J} for each J).
//
// The row tiles of all units are dealt to the cores in whole chunks, so a unit can span cores: each core works through
// its segments (a run of chunks of one unit), the one holding a unit's last chunk finishes it, the others send it
// their partial sums (writer) and it adds them before writing A and B. A core does its sending segment first, so the
// partial sums arrive while the finishing core still works.
//
// Compile-time args: CHUNK (row tiles per chunk), ROW_MOP, uniform, chunks per unit, SFPU_SPLIT. Runtime args: see
// kernel_main.

#include <cstdint>

#include "api/compute/bcast.h"
#include "api/compute/cb_api.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/fill.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/transpose_dest.h"
#include "api/debug/kernel_profiler.hpp"

#ifdef TRISC_MATH
#include "llk_math_eltwise_unary_sfpu_macros.h"
#include "sfpi.h"

namespace ckernel::sfpu {

// DST tiles 0, 1 (fp32) -> hi = bf16(x) rounded to nearest in tiles 0, 1, lo = x - hi (exact) in tiles 2, 3.
__attribute__((noinline)) void stats_split_pair() {
#pragma GCC unroll 1
    for (int v = 0; v < 32; ++v) {
#pragma GCC unroll 2
        for (int t = 0; t < 2; ++t) {
            const sfpi::vFloat x = sfpi::dst_reg[t * 32];
            const sfpi::vFloat hi = sfpi::convert<sfpi::vFloat16b>(x, sfpi::RoundMode::Nearest);
            sfpi::dst_reg[t * 32] = hi;
            sfpi::dst_reg[(t + 2) * 32] = x - hi;
        }
        sfpi::dst_reg++;
    }
}

}  // namespace ckernel::sfpu
#endif  // TRISC_MATH

namespace {

constexpr uint32_t NT = 4;  // tiles per 128 channels
// bf16
constexpr uint32_t cb_k = 0;
constexpr uint32_t cb_v = 1;
constexpr uint32_t cb_bt = 2;
constexpr uint32_t cb_zero = 3;
constexpr uint32_t cb_hi = 8;
constexpr uint32_t cb_lo = 9;
constexpr uint32_t cb_vb = 10;
// fp32
constexpr uint32_t cb_out = 16;
constexpr uint32_t cb_acc = 24;   // a unit this core finishes; unpacked to DST
constexpr uint32_t cb_part = 25;  // partial sums of a unit another core finishes (sent by the writer)
constexpr uint32_t cb_in[2] = {26, 27};  // partial sums received from other cores; unpacked to DST

// Accumulators: A_{I,J} (I <= J) at J (J + 1) / 2 + I, B_{I,J} at 10 + 4 J + I.
constexpr uint32_t A_TILES = 10;
constexpr uint32_t ACC_TILES = A_TILES + NT * NT;
constexpr uint32_t a_index(uint32_t i, uint32_t j) { return j * (j + 1) / 2 + i; }
constexpr uint32_t b_index(uint32_t i, uint32_t j) { return A_TILES + NT * j + i; }

// Timing probes only (wrong results): 1 no matmuls, 2 no prep arithmetic (the prep packs whatever DST holds), 32 no
// prep packs, 64 no emit work (the out tiles pushed as they are), 128 no partial-sum adds.
constexpr uint32_t SKIP = get_compile_time_arg_val(5);

// Timing probe 32: the prep pushes its buffers without packing.
ALWI void prep_pack(uint32_t d, uint32_t cb) {
    if constexpr ((SKIP & 32) == 0) {
        pack_tile(d, cb);
    }
}

// SrcA = transpose(tile), SrcB = row 0 of beta^T broadcast; exact product (HiFi4).
ALWI void prep_mul(uint32_t a, uint32_t b, uint32_t ta, uint32_t tb, uint32_t d) {
    if constexpr ((SKIP & 2) == 0) {
        mul_tiles_bcast_rows(a, b, ta, tb, d);
    }
}

ALWI void prep_mul_init() {
    UNPACK((llk_unpack_AB_init<BroadcastType::ROW>(cb_k, cb_bt, ckernel::Transpose::Both)));
    MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWMUL, BroadcastType::ROW, MathFidelity::HiFi4>(
        cb_k, cb_bt, 0)));
}

// in0 tiles (row tile s, column tile i0 + r) times K (row tile s, column tile j) into DST d + r, r < rt, summed
// over the chunk's n row tiles. Both buffers hold the chunk row tile by row tile, NT tiles each.
// ROW_MOP: each row tile's rt products run as one math MOP (bit-identical to one MOP per tile).
constexpr bool ROW_MOP = get_compile_time_arg_val(1) != 0;
// SFPU_SPLIT: the hi / lo split of (beta K)^T in DST on the SFPU (hi rounded to nearest) instead of a second multiply
// and a subtraction of the packed hi.
constexpr bool SFPU_SPLIT = get_compile_time_arg_val(4) != 0;

template <MathFidelity fidelity>
ALWI void mm_rows(uint32_t in0, uint32_t i0, uint32_t j, uint32_t d, uint32_t rt, uint32_t n) {
    if constexpr ((SKIP & 1) != 0) {
        return;
    }
    UNPACK((llk_unpack_AB_matmul_init(in0, cb_k, 0, 1, rt, 1)));
    MATH((llk_math_matmul_init<fidelity, MM_THROTTLE, ROW_MOP>(in0, cb_k, 0, 1, rt)));
    UNPACK(({
        for (uint32_t s = 0; s < n; ++s) {
            llk_unpack_AB_matmul(in0, cb_k, s * NT + i0, s * NT + j, 1, rt, 1);
        }
    }));
    MATH((llk_math_matmul<fidelity, MM_THROTTLE, ROW_MOP>(d, 1, rt, n)));
}

// Both split terms of A's column block j for rows i0 .. i0 + rt - 1.
ALWI void mm_a(uint32_t i0, uint32_t j, uint32_t d, uint32_t rt, uint32_t n) {
    mm_rows<MathFidelity::HiFi3>(cb_hi, i0, j, d, rt, n);
    mm_rows<MathFidelity::LoFi>(cb_lo, i0, j, d, rt, n);
}

ALWI void copy_to(uint32_t cb, uint32_t tile, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, tile, dst);
}

ALWI void pack_out(uint32_t dst) {
    cb_reserve_back(cb_out, 1);
    pack_tile(dst, cb_out);
    cb_push_back(cb_out, 1);
}

// Prep of one row tile (index s in the chunk): hi, (V beta) and lo, NT tiles each, all transposed.
ALWI void prep_row(uint32_t s) {
    const uint32_t ks = s * NT;
    {
        DeviceZoneScopedN("STATS-WAIT");
        cb_wait_front(cb_k, ks + NT);
        cb_wait_front(cb_v, NT);
        cb_wait_front(cb_bt, 1);
    }
    DeviceZoneScopedN("STATS-PREP");
    if constexpr (SFPU_SPLIT) {
        // (beta K)^T two tiles at a time, split into hi / lo in DST: 8 two-operand unpacks a row instead of 16.
        for (uint32_t c0 = 0; c0 < NT; c0 += 2) {
            prep_mul_init();
            tile_regs_acquire();
            prep_mul(cb_k, cb_bt, ks + c0, 0, 0);
            prep_mul(cb_k, cb_bt, ks + c0 + 1, 0, 1);
            if constexpr ((SKIP & 2) == 0) {
                MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
                MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::stats_split_pair, 0, VectorMode::RC_custom)));
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_hi, 2);
            pack_tile(0, cb_hi);
            pack_tile(1, cb_hi);
            cb_push_back(cb_hi, 2);
            cb_reserve_back(cb_lo, 2);
            pack_tile(2, cb_lo);
            pack_tile(3, cb_lo);
            cb_push_back(cb_lo, 2);
            tile_regs_release();
        }
        prep_mul_init();
        tile_regs_acquire();
        for (uint32_t c = 0; c < NT; ++c) {
            prep_mul(cb_v, cb_bt, c, 0, c);
        }
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_vb, NT);
        for (uint32_t c = 0; c < NT; ++c) {
            pack_tile(c, cb_vb);
        }
        cb_push_back(cb_vb, NT);
        tile_regs_release();
        cb_pop_front(cb_v, NT);
        cb_pop_front(cb_bt, 1);
        return;
    }
    prep_mul_init();

    tile_regs_acquire();
    for (uint32_t c = 0; c < NT; ++c) {
        prep_mul(cb_k, cb_bt, ks + c, 0, c);
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(cb_hi, NT);
    for (uint32_t c = 0; c < NT; ++c) {
        prep_pack(c, cb_hi);
    }
    cb_push_back(cb_hi, NT);
    tile_regs_release();

    tile_regs_acquire();
    for (uint32_t c = 0; c < NT; ++c) {
        prep_mul(cb_v, cb_bt, c, 0, c);
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(cb_vb, NT);
    for (uint32_t c = 0; c < NT; ++c) {
        prep_pack(c, cb_vb);
    }
    cb_push_back(cb_vb, NT);
    tile_regs_release();
    cb_pop_front(cb_v, NT);

    tile_regs_acquire();
    for (uint32_t c = 0; c < NT; ++c) {
        prep_mul(cb_k, cb_bt, ks + c, 0, c);
    }
    sub_init(cb_zero, cb_hi, true);
    cb_wait_front(cb_hi, ks + NT);
    for (uint32_t c = 0; c < NT && (SKIP & 2) == 0; ++c) {
        sub_tiles(cb_zero, cb_hi, 0, ks + c, c);
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(cb_lo, NT);
    for (uint32_t c = 0; c < NT; ++c) {
        prep_pack(c, cb_lo);
    }
    cb_push_back(cb_lo, NT);
    tile_regs_release();
    cb_pop_front(cb_bt, 1);
}

// The chunk's contribution to the 26 accumulators in `acc` (overwriting them for the first chunk).
ALWI void accumulate_chunk(uint32_t n, bool first, uint32_t acc) {
    DeviceZoneScopedN("STATS-MM");
    const auto pack_acc = [acc](uint32_t d, uint32_t index) {
        if constexpr ((SKIP & 256) == 0) {
            pack_tile<true>(d, acc, index);
        }
    };
    cb_wait_front(cb_lo, n * NT);
    cb_wait_front(cb_vb, n * NT);
    pack_reconfig_data_format(acc);
    pack_reconfig_l1_acc(first ? 0 : 1);

    tile_regs_acquire();
    mm_a(0, 3, 0, 4, n);
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t r = 0; r < 4; ++r) {
        pack_acc(r, a_index(r, 3));
    }
    tile_regs_release();

    tile_regs_acquire();
    mm_a(0, 2, 0, 3, n);
    mm_a(0, 0, 3, 1, n);
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t r = 0; r < 3; ++r) {
        pack_acc(r, a_index(r, 2));
    }
    pack_acc(3, a_index(0, 0));
    tile_regs_release();

    tile_regs_acquire();
    mm_a(0, 1, 0, 2, n);
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t r = 0; r < 2; ++r) {
        pack_acc(r, a_index(r, 1));
    }
    tile_regs_release();

    for (uint32_t j = 0; j < NT; ++j) {
        tile_regs_acquire();
        mm_rows<MathFidelity::HiFi3>(cb_vb, 0, j, 0, 4, n);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t r = 0; r < 4; ++r) {
            pack_acc(r, b_index(r, j));
        }
        tile_regs_release();
    }

    pack_reconfig_l1_acc(0);
    pack_reconfig_data_format(cb_hi);
    cb_pop_front(cb_hi, n * NT);
    cb_pop_front(cb_lo, n * NT);
    cb_pop_front(cb_vb, n * NT);
    cb_pop_front(cb_k, n * NT);
}

// A (symmetrised, row-major tiles) then B to the writer.
ALWI void emit_unit() {
    DeviceZoneScopedN("STATS-EMIT");
    cb_wait_front(cb_acc, ACC_TILES);
    if constexpr ((SKIP & 64) != 0) {
        for (uint32_t t = 0; t < 2 * NT * NT; ++t) {
            cb_reserve_back(cb_out, 1);
            cb_push_back(cb_out, 1);
        }
        cb_pop_front(cb_acc, ACC_TILES);
        return;
    }
    pack_reconfig_data_format(cb_out);
    for (uint32_t i = 0; i < NT; ++i) {
        for (uint32_t j = 0; j < NT; ++j) {
            tile_regs_acquire();
            if (i < j) {
                copy_to(cb_acc, a_index(i, j), 0);
            } else if (i > j) {
                copy_to(cb_acc, a_index(j, i), 0);
                transpose_dest_init<true>();
                transpose_dest<true>(0);
            } else {
                copy_to(cb_acc, a_index(i, i), 0);
                copy_to(cb_acc, a_index(i, i), 1);
                transpose_dest_init<true>();
                transpose_dest<true>(1);
                add_binary_tile_init();
                add_binary_tile(0, 1, 0);
                fill_tile_init();
                fill_tile(1, 0.5f);
                mul_binary_tile_init();
                mul_binary_tile(0, 1, 0);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_out(0);
            tile_regs_release();
        }
    }
    for (uint32_t i = 0; i < NT; ++i) {
        for (uint32_t j = 0; j < NT; ++j) {
            tile_regs_acquire();
            copy_to(cb_acc, b_index(i, j), 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_out(0);
            tile_regs_release();
        }
    }
    cb_pop_front(cb_acc, ACC_TILES);
    reconfig_data_format_srca(cb_k);
    pack_reconfig_data_format(cb_hi);
}

// Add the partial sums another core sent (in `in`, pushed by the reader once they landed) to the accumulators.
ALWI void add_partials(uint32_t in) {
    DeviceZoneScopedN("STATS-REDUCE");
    cb_wait_front(in, ACC_TILES);
    if constexpr ((SKIP & 128) != 0) {
        cb_pop_front(in, ACC_TILES);
        return;
    }
    pack_reconfig_data_format(cb_acc);
    pack_reconfig_l1_acc(1);
    for (uint32_t t = 0; t < ACC_TILES; ++t) {
        tile_regs_acquire();
        copy_to(in, t, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile<true>(0, cb_acc, t);
        tile_regs_release();
    }
    pack_reconfig_l1_acc(0);
    pack_reconfig_data_format(cb_hi);
    reconfig_data_format_srca(cb_k);
    cb_pop_front(in, ACC_TILES);
}

}  // namespace

// Runtime args (none when uniform: one whole unit, finished here): number of segments, then per segment (in
// processing order) its chunks, whether this core finishes the unit (1) or sends its partial sums to the core that
// does (0), and (finishing) how many partials it receives.
void kernel_main() {
    if constexpr ((SKIP & 512) != 0) {
        return;
    }
    constexpr uint32_t CHUNK = get_compile_time_arg_val(0);
    constexpr bool uniform = get_compile_time_arg_val(2) != 0;
    constexpr uint32_t unit_chunks = get_compile_time_arg_val(3);
    const uint32_t segments = uniform ? 1 : get_arg_val<uint32_t>(0);

    compute_kernel_hw_startup(cb_k, cb_bt, cb_hi);
    cb_wait_front(cb_zero, 1);

    for (uint32_t g = 0; g < segments; ++g) {
        const uint32_t chunks = uniform ? unit_chunks : get_arg_val<uint32_t>(1 + 3 * g);
        const bool finish = uniform || get_arg_val<uint32_t>(2 + 3 * g) != 0;
        const uint32_t partials = uniform ? 0 : get_arg_val<uint32_t>(3 + 3 * g);
        const uint32_t acc = finish ? cb_acc : cb_part;
        cb_reserve_back(acc, ACC_TILES);
        for (uint32_t c = 0; c < chunks; ++c) {
            for (uint32_t s = 0; s < CHUNK; ++s) {
                prep_row(s);
            }
            accumulate_chunk(CHUNK, c == 0, acc);
        }
        if (finish) {
            for (uint32_t p = 0; p < partials; ++p) {
                add_partials(cb_in[p]);
            }
        }
        cb_push_back(acc, ACC_TILES);
        if (finish) {
            emit_unit();
        }
    }
}
