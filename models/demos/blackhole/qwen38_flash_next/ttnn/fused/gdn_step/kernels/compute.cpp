// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// One GDN decode step for one (lane, value head, column block) work item per loop: conv + SiLU of the item's conv
// tiles; then, on the item's state columns, with the gates (beta, decay: from the reader) and the reciprocal q/k
// norms (rk, rq/sqrt(128): from the writer, from each q/k tile's per-row sum of squares that its owner computes here
// and exchanges with the tile) as fp32 scalars:
//   S' = S * decay; v_read = (k S') rk; delta = ((v - v_read) * mask) * beta * rk; S_new = S' + k^T delta;
//   o = (q S_new) * rq / sqrt(128)
// (l2-normalised q and k folded into scalars); then the gated RMSNorm of the item's columns with the reciprocal RMS
// over the head's four o tiles (from the writer, from each item's o partial sum of squares computed here):
// gated = bf16(bf16(w * bf16(o * rs)) * sigmoid(z)).
// Compile-time args: 0 block_tiles (4 whole head, 1 one of four blocks), 1 share_qk.  Runtime args: 0 items on this
// core, then per item (block, own q/k tile 0..7 or 8 = none).

#include <cstdint>

#define REDUCE_OP (PoolType::SUM)
#define REDUCE_DIM (ReduceDim::REDUCE_ROW)

#include "api/compute/compute_kernel_api.h"
#include "api/compute/reduce.h"
#include "api/compute/cb_api.h"
#include "api/debug/kernel_profiler.hpp"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/dataflow/circular_buffer.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/bcast.h"
#include "api/compute/matmul.h"
#include "api/compute/transpose.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/sqrt.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "../../kernels/source_softplus.h"

using namespace ckernel;

namespace {
constexpr uint32_t cb_p = 0, cb_s = 1, cb_t = 2, cb_z = 3, cb_ab = 4, cb_dtna = 5, cb_w = 6, cb_state = 7;
constexpr uint32_t cb_mask = 8, cb_scaler = 9, cb_convsum = 10, cb_qk = 11, cb_sq = 12, cb_part = 13, cb_unit = 14;
constexpr uint32_t cb_opart = 15;
constexpr uint32_t cb_kcol = 17, cb_gs = 18, cb_qs = 19, cb_sdec = 20, cb_sdecc = 21;
constexpr uint32_t cb_vread = 22, cb_deltab = 23, cb_snew = 24, cb_outs = 25, cb_outg = 26, cb_rs = 27;
constexpr uint32_t cb_v = 28, cb_orows = 29, cb_qkown = 30, cb_obf = 31;
// The gated norm reuses recurrence buffers of the same format and depth.
constexpr uint32_t cb_nrmw = cb_sq, cb_nrm = cb_unit, cb_sig = cb_vread;

constexpr uint32_t block_tiles = get_compile_time_arg_val(0);
constexpr uint32_t head_tiles = 4;  // 128 / 32
constexpr uint32_t share_qk = get_compile_time_arg_val(1);
constexpr uint32_t no_qk_tile = 8;
constexpr uint32_t block_state_tiles = head_tiles * block_tiles;  // state tiles per item
static_assert(block_tiles == head_tiles || block_tiles == 1, "a whole head or one of four column blocks");
constexpr uint32_t k_tile0 = 4;  // cb_qk: q tiles 0..3, k tiles 4..7
// slice_state: the state comes in the SFPU slice order and the recurrence runs on the SFPU with the state in DST (key
// row i = SFPU vector i; lane (rho, e) = state column 8 rho + e); v and o pass through cb_vp / cb_op in that lane order
constexpr uint32_t slice_state = get_named_compile_time_arg_val("slice_state");
// slice_state == 2: one DST section (full-sync DST: state tiles 0..3, v tile 4, o tile 5) instead of three
constexpr bool one_section = slice_state == 2;
// debug: the step uses the reader's soft-float gates (words 4, 5 of cb_gs) instead of the SFPU ones
constexpr uint32_t soft_gates = get_named_compile_time_arg_val("soft_gates");
// soft_gates: 1 = the step loads the soft-float gates; 2 / 3 / 4 = probes through the SFPU path (DST tile 6): both
// soft / soft beta + SFPU decay / SFPU beta + soft decay
constexpr uint32_t cb_vp = 20, cb_op = 21;
// the unpack thread's SFPLOADI words for the step (128 key + 128 query words, 1 KB) at cb_sig's free read position:
// the gated norm's buffer, idle during the recurrence (its pages are all consumed when the step starts)
constexpr uint32_t cb_kq = 22;
// the row tail (slice form): z and the norm weight's item columns in lane order (reader -> compute, two fp32 pages),
// sigmoid(z) in lane order (compute internal), the gated row in lane order (compute -> writer, bf16)
constexpr uint32_t cb_zw = 17, cb_zsig = 23;
// o again as bf16 for its row sums (cb_op is an exact-fp32 copy CB: the binary unpack of mul_tiles cannot read it)
constexpr uint32_t cb_osq = 14;
static_assert(!slice_state || block_tiles == 1, "the slice-order state is per column block");
// SiLU of the conv tiles on faces 0 and 1, this many SFPU iterations each (2: tile rows 0..3, the slice forms' row);
// 0 = the whole tile
constexpr uint32_t silu_iterations = get_named_compile_time_arg_val("silu_iterations");
static_assert(silu_iterations == 0 || (slice_state && silu_iterations <= 8), "a face is eight SFPU iterations");
// sigmoid(z) on SFPU vector 0 only (z in lane order); 0 = the whole tile
constexpr uint32_t zsig_row = get_named_compile_time_arg_val("zsig_row");

// conv[t] = silu(bf16(sum_i slot_i[t] * tap_i[t])) for the item's `tiles` conv tiles; taps broadcast row 0 (cb_s
// tile-major: tile t's slots at 3t + i; cb_t: its taps at 4t + i). Tiles below `qk_tiles` go to `qk_cb`, the rest
// (the v tiles) to cb_v.
ALWI void conv_silu(uint32_t tiles, uint32_t qk_tiles, uint32_t qk_cb) {
    for (uint32_t t = 0; t < tiles; ++t) {
        CircularBuffer(cb_p).wait_front(t + 1);
        CircularBuffer(cb_s).wait_front(3 * (t + 1));
        CircularBuffer(cb_t).wait_front(4 * (t + 1));
        tile_regs_acquire();
        reconfig_data_format(cb_s, cb_t);
        mul_bcast_rows_init(cb_s, cb_t);
        for (uint32_t tap = 0; tap < 3; ++tap) {
            mul_tiles_bcast_rows(cb_s, cb_t, 3 * t + tap, 4 * t + tap, 0);
        }
        reconfig_data_format(cb_p, cb_t);
        mul_bcast_rows_init(cb_p, cb_t);
        mul_tiles_bcast_rows(cb_p, cb_t, t, 4 * t + 3, 0);
        tile_regs_commit();
        tile_regs_wait();
        CircularBuffer(cb_convsum).reserve_back(1);
        pack_reconfig_data_format(cb_convsum);
        pack_tile(0, cb_convsum);
        CircularBuffer(cb_convsum).push_back(1);
        tile_regs_release();

        CircularBuffer(cb_convsum).wait_front(1);
        tile_regs_acquire();
        reconfig_data_format_srca(cb_convsum);
        copy_init(cb_convsum);
        copy_tile(cb_convsum, 0, 0);
        silu_tile_init();
        if constexpr (silu_iterations > 0) {
            MATH(SFPU_UNARY_CALL(
                DST_SYNC_MODE, DST_ACCUM_MODE, calculate_silu, (DST_ACCUM_MODE, silu_iterations), 0, VectorMode::R));
        } else {
            silu_tile(0);
        }
        tile_regs_commit();
        tile_regs_wait();
        const uint32_t out_cb = t < qk_tiles ? qk_cb : cb_v;
        CircularBuffer(out_cb).reserve_back(1);
        pack_reconfig_data_format(out_cb);
        pack_tile(0, out_cb);
        CircularBuffer(out_cb).push_back(1);
        tile_regs_release();
        CircularBuffer(cb_convsum).pop_front(1);
    }
}

// Per-row sums of squares of tiles first..first+count-1 of src_cb (front, not popped: the writer pops src_cb after
// it reads the sums) -> one fp32 tile of out_cb, column 0; the squares in bf16 as the l2 / RMS chains round them.
ALWI void row_sums(uint32_t src_cb, uint32_t first, uint32_t count, uint32_t out_cb) {
    reconfig_data_format(src_cb, src_cb);
    mul_init(src_cb, src_cb);
    pack_reconfig_data_format(cb_sq);
    CircularBuffer(cb_sq).reserve_back(count);
    for (uint32_t t = 0; t < count; ++t) {
        tile_regs_acquire();
        mul_tiles(src_cb, src_cb, first + t, first + t, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_sq);
        tile_regs_release();
    }
    CircularBuffer(cb_sq).push_back(count);
    CircularBuffer(cb_sq).wait_front(count);
    reconfig_data_format(cb_scaler, cb_sq);
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_sq, cb_scaler, out_cb);
    pack_reconfig_data_format(out_cb);
    tile_regs_acquire();
    for (uint32_t t = 0; t < count; ++t) {
        reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_sq, cb_scaler, t, 0, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    CircularBuffer(out_cb).reserve_back(1);
    pack_tile(0, out_cb);
    CircularBuffer(out_cb).push_back(1);
    tile_regs_release();
    reduce_uninit();
    CircularBuffer(cb_sq).pop_front(count);
}

// S' = S * decay into cb_sdec / cb_sdecc; runs before the q/k tiles are assembled.
ALWI void decay_state(uint32_t decay_bits) {
    CircularBuffer(cb_state).wait_front(block_state_tiles);
    reconfig_data_format_srca(cb_state);
    copy_init(cb_state);
    binop_with_scalar_tile_init();
    pack_reconfig_data_format(cb_sdec);
    CircularBuffer(cb_sdec).reserve_back(block_state_tiles);
    CircularBuffer(cb_sdecc).reserve_back(block_state_tiles);
    for (uint32_t t = 0; t < block_state_tiles; t += 2) {
        tile_regs_acquire();
        copy_tile(cb_state, t, 0);
        copy_tile(cb_state, t + 1, 1);
        mul_unary_tile(0, decay_bits);
        mul_unary_tile(1, decay_bits);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_sdec);
        pack_tile(1, cb_sdec);
        pack_tile(0, cb_sdecc);
        pack_tile(1, cb_sdecc);
        tile_regs_release();
    }
    CircularBuffer(cb_sdec).push_back(block_state_tiles);
    CircularBuffer(cb_sdecc).push_back(block_state_tiles);
    CircularBuffer(cb_state).pop_front(block_state_tiles);
}

// The rest of the item's state update and its o tiles (-> cb_obf); cb_qk holds the raw q and k tiles.
ALWI void recurrence(uint32_t beta_bits, uint32_t rk_bits, uint32_t rq_bits) {
    CircularBuffer(cb_mask).wait_front(1);
    CircularBuffer(cb_v).wait_front(block_tiles);
    CircularBuffer(cb_sdec).wait_front(block_state_tiles);
    CircularBuffer(cb_sdecc).wait_front(block_state_tiles);

    reconfig_data_format<SrcOrder::Reverse>(cb_qk, cb_sdec);
    matmul_init(cb_qk, cb_sdec);
    pack_reconfig_data_format(cb_vread);
    tile_regs_acquire();
    for (uint32_t j = 0; j < block_tiles; ++j) {
        for (uint32_t i = 0; i < head_tiles; ++i) {
            matmul_tiles(cb_qk, cb_sdec, k_tile0 + i, i * block_tiles + j, j);
        }
    }
    binop_with_scalar_tile_init();
    for (uint32_t j = 0; j < block_tiles; ++j) {
        mul_unary_tile(j, rk_bits);
    }
    tile_regs_commit();
    tile_regs_wait();
    CircularBuffer(cb_vread).reserve_back(block_tiles);
    for (uint32_t j = 0; j < block_tiles; ++j) {
        pack_tile(j, cb_vread);
    }
    CircularBuffer(cb_vread).push_back(block_tiles);
    tile_regs_release();

    CircularBuffer(cb_vread).wait_front(block_tiles);
    pack_reconfig_data_format(cb_deltab);
    CircularBuffer(cb_deltab).reserve_back(block_tiles);
    for (uint32_t j = 0; j < block_tiles; ++j) {
        tile_regs_acquire();
        reconfig_data_format_srca(cb_v);
        copy_init(cb_v);
        copy_tile(cb_v, j, 0);
        reconfig_data_format_srca(cb_vread);
        copy_init(cb_vread);
        copy_tile(cb_vread, j, 1);
        sub_binary_tile_init();
        sub_binary_tile(0, 1, 0);
        reconfig_data_format_srca(cb_mask);
        copy_init(cb_mask);
        copy_tile(cb_mask, 0, 1);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
        binop_with_scalar_tile_init();
        mul_unary_tile(0, beta_bits);
        mul_unary_tile(0, rk_bits);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_deltab);
        tile_regs_release();
    }
    CircularBuffer(cb_deltab).push_back(block_tiles);
    CircularBuffer(cb_vread).pop_front(block_tiles);
    CircularBuffer(cb_v).pop_front(block_tiles);

    reconfig_data_format_srca(cb_qk);
    transpose_init(cb_qk);
    pack_reconfig_data_format(cb_kcol);
    CircularBuffer(cb_kcol).reserve_back(head_tiles);
    for (uint32_t i = 0; i < head_tiles; ++i) {
        tile_regs_acquire();
        transpose_tile(cb_qk, k_tile0 + i, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_kcol);
        tile_regs_release();
    }
    CircularBuffer(cb_kcol).push_back(head_tiles);

    CircularBuffer(cb_kcol).wait_front(head_tiles);
    CircularBuffer(cb_deltab).wait_front(block_tiles);
    CircularBuffer(cb_outs).reserve_back(block_state_tiles);  // the writer has drained the previous item's state
    CircularBuffer(cb_snew).reserve_back(block_state_tiles);
    pack_reconfig_data_format(cb_snew);
    for (uint32_t i = 0; i < head_tiles; ++i) {
        tile_regs_acquire();
        reconfig_data_format_srca(cb_sdecc);
        copy_init(cb_sdecc);
        for (uint32_t j = 0; j < block_tiles; ++j) {
            copy_tile(cb_sdecc, i * block_tiles + j, j);
        }
        reconfig_data_format<SrcOrder::Reverse>(cb_kcol, cb_deltab);
        matmul_init(cb_kcol, cb_deltab);
        for (uint32_t j = 0; j < block_tiles; ++j) {
            matmul_tiles(cb_kcol, cb_deltab, i, j, j);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < block_tiles; ++j) {
            pack_tile(j, cb_snew);
        }
        tile_regs_release();
    }
    CircularBuffer(cb_snew).push_back(block_state_tiles);
    CircularBuffer(cb_sdec).pop_front(block_state_tiles);
    CircularBuffer(cb_sdecc).pop_front(block_state_tiles);
    CircularBuffer(cb_kcol).pop_front(head_tiles);
    CircularBuffer(cb_deltab).pop_front(block_tiles);
    CircularBuffer(cb_mask).pop_front(1);

    CircularBuffer(cb_snew).wait_front(block_state_tiles);
    reconfig_data_format<SrcOrder::Reverse>(cb_qk, cb_snew);
    matmul_init(cb_qk, cb_snew);
    pack_reconfig_data_format(cb_obf);
    tile_regs_acquire();
    for (uint32_t j = 0; j < block_tiles; ++j) {
        for (uint32_t i = 0; i < head_tiles; ++i) {
            matmul_tiles(cb_qk, cb_snew, i, i * block_tiles + j, j);
        }
    }
    binop_with_scalar_tile_init();
    for (uint32_t j = 0; j < block_tiles; ++j) {
        mul_unary_tile(j, rq_bits);
    }
    tile_regs_commit();
    tile_regs_wait();
    CircularBuffer(cb_obf).reserve_back(block_tiles);
    for (uint32_t j = 0; j < block_tiles; ++j) {
        pack_tile(j, cb_obf);
    }
    CircularBuffer(cb_obf).push_back(block_tiles);
    tile_regs_release();
    CircularBuffer(cb_snew).pop_front(block_state_tiles);
    CircularBuffer(cb_outs).push_back(block_state_tiles);  // same bytes as cb_snew: hands the new state to the writer
    CircularBuffer(cb_obf).wait_front(block_tiles);
    for (uint32_t j = 0; j < block_tiles; ++j) {
        row_sums(cb_obf, j, 1, cb_opart);  // one sum per o tile: the writers add them in column order for any split
    }
}

}  // namespace

#ifdef TRISC_UNPACK
// Row 0 of the item's v tile (bf16) -> fp32 SFPU vector 0 at `vp` (lane (rho, e) = column 8 rho + e: word 16 rho + 2
// e).
inline void gdn_v_lanes(uint32_t v_addr, uint32_t vp_addr) {
    const volatile uint16_t* v = reinterpret_cast<const volatile uint16_t*>(v_addr);
    volatile uint32_t* vp = reinterpret_cast<volatile uint32_t*>(vp_addr);
    for (uint32_t c = 0; c < 32; ++c) {
        vp[16 * (c >> 3) + 2 * (c & 7)] = static_cast<uint32_t>(v[(c >> 4) * 256 + (c & 15)]) << 16;
    }
    asm volatile("fence" ::: "memory");
}

// Row 0 of four bf16 tiles at `src` (128 values, eight runs of 16) -> SFPLOADI words at `dst`: value 2m to `even`,
// 2m + 1 to `odd` (LRegs), the run's eight word loads issued back to back (L1 loads take >= 8 cycles).
inline void gdn_row0_words(uint32_t src, uint32_t dst, uint32_t even, uint32_t odd) {
    volatile uint32_t* w = reinterpret_cast<volatile uint32_t*>(dst);
    for (uint32_t run = 0; run < 8; ++run) {
        const uint32_t* r = reinterpret_cast<const uint32_t*>(src + (run >> 1) * 2048 + (run & 1) * 512);
        uint32_t v[8];
#pragma GCC unroll 8
        for (uint32_t x = 0; x < 8; ++x) {
            v[x] = r[x];
        }
#pragma GCC unroll 8
        for (uint32_t x = 0; x < 8; ++x) {
            w[run * 16 + 2 * x] = even | (v[x] & 0xFFFF);
            w[run * 16 + 2 * x + 1] = odd | (v[x] >> 16);
        }
    }
    asm volatile("fence" ::: "memory");
}

// o (fp32 SFPU vector 0 at `op`) -> row 0 of the bf16 tile at `dst` in column order, rounded to nearest even.
inline void gdn_o_row(uint32_t op_addr, uint32_t dst_addr) {
    const volatile uint32_t* op = reinterpret_cast<const volatile uint32_t*>(op_addr);
    volatile uint16_t* o = reinterpret_cast<volatile uint16_t*>(dst_addr);
    for (uint32_t c = 0; c < 32; ++c) {
        const uint32_t u = op[16 * (c >> 3) + 2 * (c & 7)];
        o[(c >> 4) * 256 + (c & 15)] = static_cast<uint16_t>((u + 0x7FFF + ((u >> 16) & 1)) >> 16);
    }
    asm volatile("fence" ::: "memory");
}
#endif

#ifdef TRISC_MATH
namespace gdn_sfpu {
// LRegs: 0 / 1 state rows 2g / 2g + 1, 2 / 7 their keys, 3 decay then query 2g, 5 second accumulator then query
// 2g + 1, 4 accumulator, 6 v then d. Keys / queries: raw bf16 (the l2 norms stay folded scalars rk / rq), pushed as
// SFPLOADI immediates built from row 0 of cb_qk (pairs of bf16 per word, loaded one pair ahead: L1 loads take >= 8
// cycles).
constexpr uint32_t L0 = 0, L1 = 1, L2 = 2, L3 = 3, L4 = 4, L5 = 5, L6 = 6, L7 = 7, ZERO = 9, ONE = 10;
constexpr uint32_t FP32 = 3, FLOATB = 0, LOWER = 10, NEGATE_VA = 1;
constexpr uint32_t AM0 = ADDR_MOD_7, AM_PAIR = ADDR_MOD_6;

inline void load32(uint32_t lreg, uint32_t bits) {
    TT_SFPLOADI(lreg, FLOATB, bits >> 16);
    TT_SFPLOADI(lreg, LOWER, bits & 0xFFFF);
}

inline void load_v() {
    _llk_math_eltwise_sfpu_start_(0);
    TTI_SFPLOAD(L6, FP32, AM0, 0);
    _llk_math_eltwise_sfpu_done_();
}

inline void store_o() {
    _llk_math_eltwise_sfpu_start_(0);
    TTI_SFPSTORE(L4, FP32, AM0, 0);
    _llk_math_eltwise_sfpu_done_();
}

// rsqrt without the LLK sqrt's init-loaded constants: bit-trick seed + three Newton steps (fp32 accurate).
sfpi_inline sfpi::vFloat gdn_rsqrt(sfpi::vFloat x) {
    sfpi::vUInt seed = sfpi::as<sfpi::vUInt>(x);
    seed = sfpi::vUInt(0x5F3759DFu) - (seed >> 1);
    sfpi::vFloat y = sfpi::as<sfpi::vFloat>(seed);
    const sfpi::vFloat half_x = x * 0.5f;
    y = y * (1.5f - half_x * y * y);
    y = y * (1.5f - half_x * y * y);
    y = y * (1.5f - half_x * y * y);
    return y;
}

// The row tail's gates on the SFPU from the reader's raw inputs (a, b bf16; dt_bias, neg_exp_A fp32), into vectors 2
// (beta = bf16(sigmoid(b))) and 3 (decay = exp(neg_exp_A softplus(a + dt))) of DST tile 0 (packed with sigmoid(z)).
inline void gates(
    uint32_t a_bits, uint32_t b_bits, uint32_t dt_bits, uint32_t nea_bits, uint32_t sbeta = 0, uint32_t sdecay = 0) {
    using ckernel::sfpu::Converter;
    _llk_math_eltwise_sfpu_start_(0);
    math::clear_dst_reg_addr();
    sfpi::dst_reg[4] = Converter::as_float(a_bits << 16) + Converter::as_float(dt_bits);
    for (uint32_t j = 0; j < 4; ++j) {
        sfpi::dst_reg++;
    }
    ckernel::sfpu::qwen38_calculate_softplus_body<false, true>(1.0f, 1.0f, 20.0f);  // in place on vector 4
    const sfpi::vFloat sp = sfpi::dst_reg[0];
    math::clear_dst_reg_addr();
    sfpi::dst_reg[3] = ckernel::sfpu::qwen38_softplus_exp_negative(sp * Converter::as_float(nea_bits));
    // beta = sigmoid(b) = exp(-softplus(-b)): the same two routines as the decay
    sfpi::dst_reg[5] = Converter::as_float((b_bits << 16) ^ 0x80000000u);
    for (uint32_t j = 0; j < 5; ++j) {
        sfpi::dst_reg++;
    }
    ckernel::sfpu::qwen38_calculate_softplus_body<false, true>(1.0f, 1.0f, 20.0f);  // in place on vector 5
    const sfpi::vFloat spb = sfpi::dst_reg[0];
    math::clear_dst_reg_addr();
    sfpi::dst_reg[2] = ::float32_to_bf16_rne(ckernel::sfpu::qwen38_softplus_exp_negative(sfpi::setsgn(spb, 1)));
    if constexpr (soft_gates == 2 || soft_gates == 3) {
        sfpi::dst_reg[2] = Converter::as_float(sbeta);
    }
    if constexpr (soft_gates == 2 || soft_gates == 4) {
        sfpi::dst_reg[3] = Converter::as_float(sdecay);
    }
    _llk_math_eltwise_sfpu_done_();
}

// The row tail's q / k norms from the writer's plain sums: rk = rsqrt(sk + eps) and rq = rsqrt(sq + eps) / sqrt(128)
// into DST tile 6 vectors 0 / 1 (the raw-instruction step loads them from there).
inline void qk_norms(uint32_t sk_bits, uint32_t sq_bits) {
    _llk_math_eltwise_sfpu_start_(0);
    math::clear_dst_reg_addr();
    const sfpi::vFloat eps = ckernel::sfpu::Converter::as_float(0x358637BDu);
    sfpi::dst_reg[192] = gdn_rsqrt(ckernel::sfpu::Converter::as_float(sk_bits) + eps);
    sfpi::dst_reg[193] = gdn_rsqrt(ckernel::sfpu::Converter::as_float(sq_bits) + eps) * 0.08838834764f;
    _llk_math_eltwise_sfpu_done_();
}

// One decode row on the state in DST tiles 0..3 (v in L6): S *= decay; v_read = rk sum_i k_i S_i;
// d = (v - v_read) beta rk; S += k_i d; o = rq sum_i q_i S_i (o left in L4).
// `words`: the unpack thread's key words [0, 128) and query words [128, 256), announced by one mailbox message each.
inline void step(uint32_t words_addr, uint32_t beta, uint32_t decay, uint32_t rk, uint32_t rq, bool full) {
    const uint32_t* words = reinterpret_cast<const uint32_t*>(words_addr);
    {
        DeviceZoneScopedN("gdn-sfpu-copy");
        _llk_math_eltwise_sfpu_start_(0);  // waits for the state's datacopy into DST
    }
    addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}}.set(ADDR_MOD_7);
    addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 4}}.set(ADDR_MOD_6);
    load_replay_buf<NoExec>(0, 16, [] {
        TTI_SFPLOAD(L0, FP32, AM0, 0);
        TTI_SFPLOAD(L1, FP32, AM0, 2);
        TTI_SFPMUL(L0, L3, ZERO, L0, 0);
        TTI_SFPMUL(L1, L3, ZERO, L1, 0);
        TTI_SFPMAD(L0, L2, L4, L4, 0);
        TTI_SFPMAD(L1, L7, L5, L5, 0);
        TTI_SFPSTORE(L0, FP32, AM0, 0);
        TTI_SFPSTORE(L1, FP32, AM_PAIR, 2);
        TTI_SFPLOAD(L0, FP32, AM0, 0);
        TTI_SFPLOAD(L1, FP32, AM0, 2);
        TTI_SFPMAD(L6, L2, L0, L0, 0);
        TTI_SFPMAD(L6, L7, L1, L1, 0);
        TTI_SFPMAD(L0, L3, L4, L4, 0);
        TTI_SFPMAD(L1, L5, L4, L4, 0);
        TTI_SFPSTORE(L0, FP32, AM0, 0);
        TTI_SFPSTORE(L1, FP32, AM_PAIR, 2);
    });
    math::clear_dst_reg_addr();
    if (full) {
        TTI_SFPLOAD(L6, FP32, AM0, 256);  // v: vector 0 of DST tile 4
    }
    if (full && soft_gates != 1) {
        TTI_SFPLOAD(L3, FP32, AM0, 390);  // decay: vector 3 of DST tile 6 (gates)
    } else {
        load32(L3, decay);
    }
    TTI_SFPLOADI(L4, FLOATB, 0);
    TTI_SFPLOADI(L5, FLOATB, 0);
    {
        DeviceZoneScopedN("gdn-sfpu-wk");
        (void)mailbox_read(ckernel::ThreadId::UnpackThreadId);  // key words written
    }
    DeviceZoneScopedN("gdn-sfpu-loops");
    uint32_t k0 = words[0], k1 = words[1];
#pragma GCC unroll 2
    for (uint32_t m = 1; m <= 64; ++m) {
        const uint32_t nk0 = words[(2 * m) & 127], nk1 = words[(2 * m + 1) & 127];
        TT_INSN(k0);
        TT_INSN(k1);
        TTI_REPLAY(0, 8, 0, 0);
        k0 = nk0;
        k1 = nk1;
    }
    TTI_SFPMAD(L4, ONE, L5, L4, 0);
    if (full) {
        TTI_SFPLOAD(L7, FP32, AM0, 384);  // rk (qk_norms)
    } else {
        load32(L7, rk);
    }
    TTI_SFPMUL(L4, L7, ZERO, L4, 0);
    TTI_SFPMAD(L4, ONE, L6, L6, NEGATE_VA);  // v - v_read
    if (full && soft_gates != 1) {
        TTI_SFPLOAD(L7, FP32, AM0, 388);  // beta: vector 2 of DST tile 6
    } else {
        load32(L7, beta);
    }
    TTI_SFPMUL(L6, L7, ZERO, L6, 0);
    if (full) {
        TTI_SFPLOAD(L7, FP32, AM0, 384);
    } else {
        load32(L7, rk);
    }
    TTI_SFPMUL(L6, L7, ZERO, L6, 0);  // d
    TTI_SFPLOADI(L4, FLOATB, 0);
    math::clear_dst_reg_addr();
    {
        DeviceZoneScopedN("gdn-sfpu-wq");
        (void)mailbox_read(ckernel::ThreadId::UnpackThreadId);  // query words written
    }
    k0 = words[0];
    k1 = words[1];
    uint32_t q0 = words[128], q1 = words[129];
#pragma GCC unroll 2
    for (uint32_t m = 1; m <= 64; ++m) {
        const uint32_t j = (2 * m) & 127;
        const uint32_t nk0 = words[j], nk1 = words[j + 1], nq0 = words[128 + j], nq1 = words[129 + j];
        TT_INSN(k0);
        TT_INSN(k1);
        TT_INSN(q0);
        TT_INSN(q1);
        TTI_REPLAY(8, 8, 0, 0);
        k0 = nk0;
        k1 = nk1;
        q0 = nq0;
        q1 = nq1;
    }
    if (full) {
        TTI_SFPLOAD(L7, FP32, AM0, 386);  // rq / sqrt(128)
    } else {
        load32(L7, rq);
    }
    TTI_SFPMUL(L4, L7, ZERO, L4, 0);
    math::clear_dst_reg_addr();
    if (full) {
        TTI_SFPSTORE(L4, FP32, AM0, 320);  // o: vector 0 of DST tile 5
        TTI_SFPLOADI(L0, FLOATB, 0);
        // the rest of tile rows 0..3 = 0 (odd columns of face 0, both halves of face 1): their row sums are o's
        TTI_SFPSTORE(L0, FP32, AM0, 322);
        TTI_SFPSTORE(L0, FP32, AM0, 336);
        TTI_SFPSTORE(L0, FP32, AM0, 338);
    }
    // the invariant the SFPU ops assume: ADDR_MOD_6 advances DEST by 2
    addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 2}}.set(ADDR_MOD_6);
    _llk_math_eltwise_sfpu_done_();
}
// The gated norm on the row: DST tile 0 vector 0 = o, tile 1 = sigmoid(z), tile 2 = w (all in lane order):
// gated = bf16(bf16(w * bf16(bf16(o) * rs)) * sigmoid(z)) into tile 0 vector 0.
// `sum_bits`: the head's o sum of squares (the writer adds the four blocks' partials); rs = rsqrt(sum / 128 + eps)
// here.
inline void gated_row(uint32_t sum_bits) {
    _llk_math_eltwise_sfpu_start_(0);
    math::clear_dst_reg_addr();
    const sfpi::vFloat mean_eps =
        ckernel::sfpu::Converter::as_float(sum_bits) * 0.0078125f + ckernel::sfpu::Converter::as_float(0x358637BDu);
    const sfpi::vFloat rs = gdn_rsqrt(mean_eps);
    const sfpi::vFloat o = ::float32_to_bf16_rne(sfpi::dst_reg[0]);
    sfpi::vFloat t = ::float32_to_bf16_rne(o * rs);
    t = ::float32_to_bf16_rne(sfpi::dst_reg[64] * t);
    sfpi::dst_reg[0] = ::float32_to_bf16_rne(t * sfpi::dst_reg[32]);
    _llk_math_eltwise_sfpu_done_();
}
}  // namespace gdn_sfpu
#endif

namespace {
// The slice-order form of decay + recurrence: state (cb_state, 4 tiles), v (cb_v row 0) and the key head's raw q / k
// (cb_qk row 0) -> new state to the writer (cb_outs), o row 0 to cb_obf, its sum of squares to cb_opart.
ALWI void sfpu_recurrence(uint32_t beta_bits, uint32_t decay_bits, uint32_t rk_bits, uint32_t rq_bits) {
    CircularBuffer(cb_mask).wait_front(1);
    CircularBuffer(cb_v).wait_front(1);
    CircularBuffer(cb_state).wait_front(block_state_tiles);
    const uint32_t qk_addr = get_tile_address(cb_qk, 0);
    const uint32_t v_addr = get_tile_address(cb_v, 0);
    const uint32_t vp_addr = get_tile_address(cb_vp, 0);  // never pushed: the read pointer stays at its base
    const uint32_t kq_addr = get_tile_address(cb_kq, 0);
    if constexpr (one_section) {
        DeviceZoneScopedN("gdn-sfpu-step");
        UNPACK((gdn_v_lanes(v_addr, vp_addr)));
        tile_regs_acquire();
        reconfig_data_format_srca(cb_vp);
        copy_init(cb_vp);
        copy_tile(cb_vp, 0, 4);
        CircularBuffer(cb_zsig).wait_front(1);  // sigmoid(z) and the gates (vectors 2, 3) -> DST tile 6
        reconfig_data_format_srca(cb_zsig);
        copy_init(cb_zsig);
        copy_tile(cb_zsig, 0, 6);
        reconfig_data_format_srca(cb_state);
        copy_init(cb_state);
        for (uint32_t t = 0; t < block_state_tiles; ++t) {
            copy_tile(cb_state, t, t);
        }
        // the copies above ran while the q/k exchange was in flight; now the key head's q / k and the norm sums
        {
            DeviceZoneScopedN("gdn-wait-qk");
            CircularBuffer(cb_qk).wait_front(2 * head_tiles);
            CircularBuffer(cb_qs).wait_front(1);
        }
        const uint32_t sk_bits = read_tile_value(cb_qs, 0, 0);
        const uint32_t sq_bits = read_tile_value(cb_qs, 0, 1);
        CircularBuffer(cb_qs).pop_front(1);
        UNPACK({
            gdn_row0_words(qk_addr + 4 * 2048, kq_addr, TT_OP_SFPLOADI(2, 0, 0), TT_OP_SFPLOADI(7, 0, 0));
            mailbox_write(ckernel::ThreadId::MathThreadId, 1);
            gdn_row0_words(qk_addr, kq_addr + 512, TT_OP_SFPLOADI(3, 0, 0), TT_OP_SFPLOADI(5, 0, 0));
            mailbox_write(ckernel::ThreadId::MathThreadId, 2);
        });
        MATH((gdn_sfpu::qk_norms(sk_bits, sq_bits)));  // row tail: the writer passes the plain sums sk, sq
        MATH((gdn_sfpu::step(kq_addr, beta_bits, decay_bits, rk_bits, rq_bits, true)));
        tile_regs_commit();
        tile_regs_wait();
        CircularBuffer(cb_outs).reserve_back(block_state_tiles);
        pack_reconfig_data_format(cb_outs);
        for (uint32_t t = 0; t < block_state_tiles; ++t) {
            pack_tile(t, cb_outs);
        }
        CircularBuffer(cb_outs).push_back(block_state_tiles);
        CircularBuffer(cb_op).reserve_back(1);
        pack_reconfig_data_format(cb_op);
        pack_tile(5, cb_op);
        CircularBuffer(cb_op).push_back(1);
        CircularBuffer(cb_osq).reserve_back(1);
        pack_reconfig_data_format(cb_osq);
        pack_tile(5, cb_osq);
        CircularBuffer(cb_osq).push_back(1);
        tile_regs_release();
    } else {
        {
            DeviceZoneScopedN("gdn-sfpu-v");
            UNPACK((gdn_v_lanes(v_addr, vp_addr)));
            // v -> L6 (the LRegs survive the DST section switches)
            tile_regs_acquire();
            reconfig_data_format_srca(cb_vp);
            copy_init(cb_vp);
            copy_tile(cb_vp, 0, 0);
            MATH((gdn_sfpu::load_v()));
            tile_regs_commit();
            tile_regs_wait();
            tile_regs_release();
        }
        // the state in DST tiles 0..3, one row on the SFPU, the new state to the writer
        {
            DeviceZoneScopedN("gdn-sfpu-step");
            tile_regs_acquire();
            reconfig_data_format_srca(cb_state);
            copy_init(cb_state);
            for (uint32_t t = 0; t < block_state_tiles; ++t) {
                copy_tile(cb_state, t, t);
            }
            // the unpack thread builds the key words, then the query words, while the math thread consumes them
            UNPACK({
                gdn_row0_words(qk_addr + 4 * 2048, kq_addr, TT_OP_SFPLOADI(2, 0, 0), TT_OP_SFPLOADI(7, 0, 0));
                mailbox_write(ckernel::ThreadId::MathThreadId, 1);
                gdn_row0_words(qk_addr, kq_addr + 512, TT_OP_SFPLOADI(3, 0, 0), TT_OP_SFPLOADI(5, 0, 0));
                mailbox_write(ckernel::ThreadId::MathThreadId, 2);
            });
            MATH((gdn_sfpu::step(kq_addr, beta_bits, decay_bits, rk_bits, rq_bits, false)));
            tile_regs_commit();
            tile_regs_wait();
            CircularBuffer(cb_outs).reserve_back(block_state_tiles);
            pack_reconfig_data_format(cb_outs);
            for (uint32_t t = 0; t < block_state_tiles; ++t) {
                pack_tile(t, cb_outs);
            }
            CircularBuffer(cb_outs).push_back(block_state_tiles);
            tile_regs_release();
        }
        DeviceZoneScopedN("gdn-sfpu-o");
        // o (L4) -> cb_op in lane order
        tile_regs_acquire();
        MATH((gdn_sfpu::store_o()));
        tile_regs_commit();
        tile_regs_wait();
        CircularBuffer(cb_op).reserve_back(1);
        pack_reconfig_data_format(cb_op);
        pack_tile(0, cb_op);
        CircularBuffer(cb_op).push_back(1);
        tile_regs_release();
    }
    CircularBuffer(cb_state).pop_front(block_state_tiles);
    CircularBuffer(cb_v).pop_front(1);
    CircularBuffer(cb_mask).pop_front(1);
    if constexpr (one_section) {
        // o's sum of squares (rows 0..3 of the lane-order tile; the writer adds the four) -> cb_opart; o stays in
        // cb_op for the gated row
        CircularBuffer(cb_osq).wait_front(1);
        row_sums(cb_osq, 0, 1, cb_opart);
        CircularBuffer(cb_osq).pop_front(1);
        return;
    }
    // o row 0 in column order into the pack thread's cb_obf page (the unpack thread holds cb_op's read pointer)
    CircularBuffer(cb_obf).reserve_back(1);
    PACK((mailbox_write(ckernel::ThreadId::UnpackThreadId, CircularBuffer(cb_obf).get_write_ptr() << 4)));
    CircularBuffer(cb_op).wait_front(1);
    UNPACK({
        const uint32_t dst = mailbox_read(ckernel::ThreadId::PackThreadId);
        gdn_o_row(get_local_cb_interface(get_operand_id(cb_op)).fifo_rd_ptr << 4, dst);
        mailbox_write(ckernel::ThreadId::PackThreadId, 1);
    });
    PACK((void)mailbox_read(ckernel::ThreadId::UnpackThreadId));
    CircularBuffer(cb_obf).push_back(1);
    CircularBuffer(cb_op).pop_front(1);
    CircularBuffer(cb_obf).wait_front(1);
    row_sums(cb_obf, 0, 1, cb_opart);
}

// sigmoid(z) in lane order (off the critical path: z and w come with the projection, the step waits for q/k)
ALWI void sigmoid_z(
    uint32_t a_bits, uint32_t b_bits, uint32_t dt_bits, uint32_t nea_bits, uint32_t sbeta, uint32_t sdecay) {
    CircularBuffer(cb_zw).wait_front(2);
    tile_regs_acquire();
    reconfig_data_format_srca(cb_zw);
    copy_init(cb_zw);
    copy_tile(cb_zw, 0, 0);
    sigmoid_tile_init<false>();
    if constexpr (zsig_row) {
        sigmoid_tile<VectorMode::R, false, DST_ACCUM_MODE, 1>(0);
    } else {
        sigmoid_tile<VectorMode::RC, false>(0);
    }
    MATH((gdn_sfpu::gates(a_bits, b_bits, dt_bits, nea_bits, sbeta, sdecay)));
    tile_regs_commit();
    tile_regs_wait();
    CircularBuffer(cb_zsig).reserve_back(1);
    pack_reconfig_data_format(cb_zsig);
    pack_tile(0, cb_zsig);
    CircularBuffer(cb_zsig).push_back(1);
    tile_regs_release();
}

// The gated norm on the row: o (cb_op), sigmoid(z) (cb_zsig), w (cb_zw page 1), rs -> the gated row (cb_outg, bf16,
// lane order).
ALWI void gated_tail(uint32_t rs_bits) {
    CircularBuffer(cb_zsig).wait_front(1);
    tile_regs_acquire();
    reconfig_data_format_srca(cb_op);
    copy_init(cb_op);
    copy_tile(cb_op, 0, 0);
    reconfig_data_format_srca(cb_zsig);
    copy_init(cb_zsig);
    copy_tile(cb_zsig, 0, 1);
    reconfig_data_format_srca(cb_zw);
    copy_init(cb_zw);
    copy_tile(cb_zw, 1, 2);
    MATH((gdn_sfpu::gated_row(rs_bits)));
    tile_regs_commit();
    tile_regs_wait();
    CircularBuffer(cb_outg).reserve_back(1);
    pack_reconfig_data_format(cb_outg);
    pack_tile(0, cb_outg);
    CircularBuffer(cb_outg).push_back(1);
    tile_regs_release();
    CircularBuffer(cb_op).pop_front(1);
    CircularBuffer(cb_zsig).pop_front(1);
    CircularBuffer(cb_zw).pop_front(2);
}
}  // namespace

namespace {
// gated = bf16(bf16(w * bf16(o * rs)) * sigmoid(z)) on the item's column tiles (block * block_tiles + c); rs = the
// reciprocal RMS over the head's four o tiles, from the writer.
ALWI void gated_norm(uint32_t block, uint32_t rs_bits) {
    const uint32_t col0 = block * block_tiles;
    CircularBuffer(cb_orows).wait_front(head_tiles);
    CircularBuffer(cb_w).wait_front(head_tiles);
    CircularBuffer(cb_z).wait_front(block_tiles);

    reconfig_data_format_srca(cb_orows);
    copy_init(cb_orows);
    binop_with_scalar_tile_init();
    pack_reconfig_data_format(cb_nrm);
    CircularBuffer(cb_nrm).reserve_back(block_tiles);
    for (uint32_t c = 0; c < block_tiles; ++c) {
        tile_regs_acquire();
        copy_tile(cb_orows, col0 + c, 0);
        mul_unary_tile(0, rs_bits);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_nrm);
        tile_regs_release();
    }
    CircularBuffer(cb_nrm).push_back(block_tiles);
    CircularBuffer(cb_orows).pop_front(head_tiles);

    CircularBuffer(cb_nrm).wait_front(block_tiles);
    reconfig_data_format(cb_nrm, cb_w);
    mul_bcast_rows_init(cb_nrm, cb_w);
    pack_reconfig_data_format(cb_nrmw);
    CircularBuffer(cb_nrmw).reserve_back(block_tiles);
    for (uint32_t c = 0; c < block_tiles; ++c) {
        tile_regs_acquire();
        mul_tiles_bcast_rows(cb_nrm, cb_w, c, col0 + c, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_nrmw);
        tile_regs_release();
    }
    CircularBuffer(cb_nrmw).push_back(block_tiles);
    CircularBuffer(cb_nrm).pop_front(block_tiles);

    reconfig_data_format_srca(cb_z);
    copy_init(cb_z);
    sigmoid_tile_init<false>();
    pack_reconfig_data_format(cb_sig);
    CircularBuffer(cb_sig).reserve_back(block_tiles);
    for (uint32_t c = 0; c < block_tiles; ++c) {
        tile_regs_acquire();
        copy_tile(cb_z, c, 0);
        sigmoid_tile<VectorMode::RC, false>(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_sig);
        tile_regs_release();
    }
    CircularBuffer(cb_sig).push_back(block_tiles);
    CircularBuffer(cb_z).pop_front(block_tiles);

    CircularBuffer(cb_nrmw).wait_front(block_tiles);
    CircularBuffer(cb_sig).wait_front(block_tiles);
    pack_reconfig_data_format(cb_outg);
    CircularBuffer(cb_outg).reserve_back(block_tiles);
    mul_binary_tile_init();
    for (uint32_t c = 0; c < block_tiles; ++c) {
        tile_regs_acquire();
        reconfig_data_format_srca(cb_nrmw);
        copy_init(cb_nrmw);
        copy_tile(cb_nrmw, c, 0);
        reconfig_data_format_srca(cb_sig);
        copy_init(cb_sig);
        copy_tile(cb_sig, c, 1);
        mul_binary_tile(0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_outg);
        tile_regs_release();
    }
    CircularBuffer(cb_outg).push_back(block_tiles);
    CircularBuffer(cb_nrmw).pop_front(block_tiles);
    CircularBuffer(cb_sig).pop_front(block_tiles);
}
}  // namespace

void kernel_main() {
    const uint32_t items = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(cb_s, cb_t, cb_convsum);

    for (uint32_t item = 0; item < items; ++item) {
        const uint32_t block = get_arg_val<uint32_t>(1 + 2 * item);
        const uint32_t own_qk = get_arg_val<uint32_t>(2 + 2 * item);
        // conv tiles: share_qk = the own q/k tile (if any) then the v tiles; else q0..3, k0..3, then the v tiles
        const uint32_t qk_tiles = share_qk ? (own_qk == no_qk_tile ? 0 : 1) : 2 * head_tiles;
        const uint32_t conv_tiles = qk_tiles + block_tiles;
        {
            DeviceZoneScopedN("gdn-wait-in");
            CircularBuffer(cb_p).wait_front(1);  // the first tile's group; the conv waits for the rest tile by tile
            CircularBuffer(cb_s).wait_front(3);
            CircularBuffer(cb_t).wait_front(4);
        }
        {
            DeviceZoneScopedN("gdn-conv");
            conv_silu(conv_tiles, qk_tiles, cb_qkown);
        }
        CircularBuffer(cb_p).pop_front(conv_tiles);
        CircularBuffer(cb_s).pop_front(3 * conv_tiles);
        CircularBuffer(cb_t).pop_front(4 * conv_tiles);
        if (item == 0) {
            CircularBuffer(cb_scaler).wait_front(1);  // writer-built: 1.0 (sums)
        }
        if (qk_tiles > 0) {
            // the per-row sums of squares of the item's q/k tiles: own tile (share_qk) or q and k
            DeviceZoneScopedN("gdn-qk-sums");
            CircularBuffer(cb_qkown).wait_front(qk_tiles);
            for (uint32_t t = 0; t < qk_tiles; ++t) {
                row_sums(cb_qkown, t, 1, cb_part);  // one sum per tile: added in tile order by the writer for any split
            }
        }

        CircularBuffer(cb_gs).wait_front(1);
        // row tail: the reader's raw gate inputs a, b, dt_bias, neg_exp_A (the gates run on the SFPU); else beta, decay
        const uint32_t beta_bits = read_tile_value(cb_gs, 0, 0);
        const uint32_t decay_bits = read_tile_value(cb_gs, 0, 1);
        const uint32_t dt_bits = one_section ? read_tile_value(cb_gs, 0, 2) : 0;
        const uint32_t nea_bits = one_section ? read_tile_value(cb_gs, 0, 3) : 0;
        const uint32_t soft_beta = soft_gates ? read_tile_value(cb_gs, 0, 4) : beta_bits;
        const uint32_t soft_decay = soft_gates ? read_tile_value(cb_gs, 0, 5) : decay_bits;
        CircularBuffer(cb_gs).pop_front(1);
        if constexpr (!slice_state) {
            DeviceZoneScopedN("gdn-decay");
            decay_state(decay_bits);
        } else if constexpr (one_section) {
            DeviceZoneScopedN("gdn-sfpu-zsig");
            sigmoid_z(beta_bits, decay_bits, dt_bits, nea_bits, soft_beta, soft_decay);
        }
        uint32_t rk_bits = 0, rq_bits = 0;
        if constexpr (!one_section) {  // the one-section form waits inside its step section, after its DST copies
            {
                DeviceZoneScopedN("gdn-wait-qk");
                CircularBuffer(cb_qk).wait_front(2 * head_tiles);
                CircularBuffer(cb_qs).wait_front(1);
            }
            rk_bits = read_tile_value(cb_qs, 0, 0);
            rq_bits = read_tile_value(cb_qs, 0, 1);
            CircularBuffer(cb_qs).pop_front(1);
        }
        {
            DeviceZoneScopedN("gdn-recur");
            if constexpr (slice_state) {
                sfpu_recurrence(soft_beta, soft_decay, rk_bits, rq_bits);
            } else {
                recurrence(beta_bits, rk_bits, rq_bits);
            }
        }
        CircularBuffer(cb_qk).pop_front(2 * head_tiles);
        CircularBuffer(cb_rs).wait_front(1);
        const uint32_t rs_bits = read_tile_value(cb_rs, 0, 0);
        CircularBuffer(cb_rs).pop_front(1);
        if constexpr (one_section) {
            DeviceZoneScopedN("gdn-gnorm");
            gated_tail(rs_bits);
        } else {
            DeviceZoneScopedN("gdn-gnorm");
            gated_norm(block, rs_bits);
        }
    }
}
