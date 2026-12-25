// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The steps of the attention kernels of this folder for one chunk of keys and the query rows of one core:
//   weights [rows][stride]  = exp(q k^T / 8 - SHIFT)   matmul in DEST, exponential on the pack thread, packed once
//   acc     [rows][3]      += weights [v0 v1 ones]     accumulated in L1 over the chunks
// and at the end out = acc[:, :2] / acc[:, 2]. A tile times a tile of ones has the row sum in every column;
// only its left half is computed (values_math).

#pragma once

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/experimental/matmul_custom.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"
#include "api/debug/kernel_profiler.hpp"
#include "exp_bits.h"

#ifdef ZONES
#define ZONE(name) DeviceZoneScopedN(name)
#else
#define ZONE(name)
#endif

constexpr uint32_t q_cb = tt::CBIndex::c_0;
constexpr uint32_t w_cb = tt::CBIndex::c_3;       // weights as Float16_b: read side and flow control
constexpr uint32_t w_bits_cb = tt::CBIndex::c_4;  // the same memory as UInt16: pack side
constexpr uint32_t acc_cb = tt::CBIndex::c_5;
constexpr uint32_t out_cb = tt::CBIndex::c_16;
constexpr uint32_t Wk = 8;  // DEST block of the scores: one tile row of up to 8 keys, packed as one run

// Sets the packer up for runs of `width` tiles; formats and strides are already in place.
ALWI void pack_width(uint32_t cb, uint32_t width) {
    PACK((llk_pack_init<PackMode::Default, false, true, true>(cb, width)));
}

ALWI void pack_run(uint32_t dst, uint32_t cb, uint32_t index) {
    PACK((llk_pack<DST_ACCUM_MODE, true, PackMode::Default>(dst, cb, index)));
}

ALWI void lofi_init(uint32_t a, uint32_t b, bool transpose, uint32_t ct, uint32_t rt, uint32_t kt) {
    mm_no_mop_init_short_fidelity<MathFidelity::LoFi>(a, b, transpose, ct, rt, kt);
}

ALWI void lofi_block(
    uint32_t a, uint32_t b, uint32_t ia, uint32_t ib, bool transpose, uint32_t ct, uint32_t rt, uint32_t kt) {
    matmul_block_no_mop_fidelity<MathFidelity::LoFi>(a, b, ia, ib, 0, transpose, ct, rt, kt);
}

// Weights of all rows for `keys` valid key tiles of a chunk [d][stride]. Pushes the weights row by row.
// MathExp: DEST tiles of a full run whose exponential the math thread computes; the pack thread is the busier one of
// the two here (32 + 16 instructions per tile against 16). Needs exp_bits_init() to be done before the first call, and
// no other SFPU use on the math thread between the calls.
// pad: tiles of the weight buffer beyond max_rows * stride (here and in values()).
template <uint32_t MathExp = 0>
ALWI void scores(uint32_t k_cb, uint32_t rows, uint32_t max_rows, uint32_t keys, uint32_t stride, uint32_t pad = 0) {
    ZONE("SCORES");
    CircularBuffer cb_w(w_cb);
    cb_w.reserve_back(max_rows * stride + pad);
    reconfig_data_format(k_cb, q_cb);
    pack_reconfig_data_format(w_bits_cb);
    for (uint32_t c = 0; c < keys; c += Wk) {
        const uint32_t w = keys - c < Wk ? keys - c : Wk;
        const uint32_t m = w >= 4 ? MathExp : 0;
        pack_width(w_bits_cb, w);
        lofi_init(q_cb, k_cb, true, w, 1, 2);
        for (uint32_t r = 0; r < rows; ++r) {
            tile_regs_acquire();
            lofi_block(q_cb, k_cb, 2 * r, c, true, w, 1, 2);
            lofi_block(q_cb, k_cb, 2 * r + 1, stride + c, true, w, 1, 2);
            if (m) {
                MATH((SFPU_UNARY_CALL(
                    DST_SYNC_MODE, DST_ACCUM_MODE, exp_bits_math_tiles, (0), w - m, VectorMode::None, m)));
            }
            tile_regs_commit();
            tile_regs_wait();
            PACK((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, exp_bits_tiles, (0), 0, VectorMode::None, w - m)));
            PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
            pack_run(0, w_bits_cb, r * stride + c);
            tile_regs_release();
            if (c + w == keys) {
                cb_w.push_back(stride);  // the values of this row can start; the pack side keeps its base (w_bits_cb)
            }
        }
    }
    if (rows < max_rows || pad) {
        cb_w.push_back((max_rows - rows) * stride + pad);
    }
}

#ifdef TRISC_MATH
#include "llk_math_common.h"

// The LoFi matmul of llk_math_matmul_custom_no_mop.h for blocks of Rt x 3 tiles whose third column takes only the 8
// MVMULs of its left faces. values_math_init() follows the init of that matmul: it adds an address mode and the short
// sequence (replay slots 8-15; slots 0-7 belong to exp_bits.h).
inline void values_math_init() {
    // next: SrcB two faces on, DEST from the end of face 0 to face 2
    addr_mod_t{
        .srca = {.incr = 0, .clr = 0, .cr = 0},
        .srcb = {.incr = 32, .clr = 0, .cr = 1},
        .dest = {.incr = 24, .clr = 0, .cr = 0},
    }
        .set(ADDR_MOD_3);
    load_replay_buf(8, 8, [] {
        TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);  // B0 A0
        TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_3, 0);
        TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);  // B2 A0
        TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_4, 0);
        TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);  // B1 A2
        TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_3, 0);
        TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);  // B3 A2
        TTI_MVMUL(p_setrwc::CLR_A, 0, ADDR_MOD_5, 0);
    });
}

template <uint32_t Rt>
inline void values_math() {
    for (uint32_t r = 0; r < Rt; ++r) {
        for (uint32_t c = 0; c < 3; ++c) {
            math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(3 * r + c);
            if (c < 2) {
                TTI_REPLAY(ckernel::math::replay_buf_offset, 16, 0, 0);
            } else {
                TTI_REPLAY(8, 8, 0, 0);
            }
        }
        TTI_SETRWC(p_setrwc::CLR_B, 0, 0, 0, 0, p_setrwc::SET_ABD_F);
    }
}
#endif

#ifdef TRISC_MATH
// The products of value_pair() go to DEST tiles 0 to 5 in turn: the last MVMUL of each one moves DEST on by a tile (ADDR_MOD_5), so none
// needs an instruction to set the address. Replay slots 16-31: a whole product, 8-15: its left faces (values_math_init()).
inline void value_pair_math_init() {
    addr_mod_t{
        .srca = {.incr = 0, .clr = 1, .cr = 1},
        .srcb = {.incr = 0, .clr = 1, .cr = 1},
        .dest = {.incr = 64, .clr = 0, .cr = 1},
    }
        .set(ADDR_MOD_5);
}

// Rows r, r + 1 for one key, in the order 1 v0 v1 | v1 v0 1. The ones tile is in SrcA already, v1 stays for the second row, the ones
// tile for the next key. first: the ones tile came with a SrcB tile of its own.
inline void value_pair_math(bool first) {
    if (first) {
        TTI_REPLAY(8, 7, 0, 0);
        TTI_MVMUL(p_setrwc::CLR_AB, 0, ADDR_MOD_5, 0);
    } else {
        TTI_REPLAY(8, 8, 0, 0);
    }
    TTI_REPLAY(ckernel::math::replay_buf_offset, 16, 0, 0);
    TTI_REPLAY(ckernel::math::replay_buf_offset, 15, 0, 0);
    TTI_MVMUL(p_setrwc::CLR_B, 0, ADDR_MOD_5, 0);
    TTI_REPLAY(ckernel::math::replay_buf_offset, 16, 0, 0);
    TTI_REPLAY(ckernel::math::replay_buf_offset, 16, 0, 0);
    TTI_REPLAY(8, 7, 0, 0);
    TTI_MVMUL(p_setrwc::CLR_B, 0, ADDR_MOD_5, 0);
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
}
#endif

// Two rows at once. The unpacker, not the matmul, limits this phase when it brings v0, v1 and the ones for each row (6 tiles for
// 80 cycles of MVMULs): with v1 shared by the two rows and the ones by neighbouring keys it brings 4.
// The tiles in acc are 1 v0 v1 for the first row, v1 v0 1 for the second one, see copy_sums().
ALWI void value_pair(uint32_t v_cb, uint32_t r, uint32_t keys, uint32_t stride) {
    CircularBuffer(w_cb).wait_front((r + 2) * stride);
    tile_regs_acquire();
    MATH((math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(0)));
    UNPACK((llk_unpack_AB_matmul(w_cb, v_cb, r * stride, 2, 1, 1, stride)));
    for (uint32_t k = 0; k < keys; ++k) {
        UNPACK((llk_unpack_AB_matmul(w_cb, v_cb, r * stride + k, 3 * k, 2, 1, stride)));
        UNPACK((llk_unpack_AB_matmul_set_in1_column_stride(v_cb, 2)));
        UNPACK((llk_unpack_AB_matmul(w_cb, v_cb, (r + 1) * stride + k, 3 * k, 2, 1, stride)));
        UNPACK((llk_unpack_AB_matmul_set_in1_column_stride(v_cb, 1)));
        MATH((value_pair_math(k == 0)));
    }
    MATH((TTI_SETRWC(p_setrwc::CLR_A, 0, 0, 0, 0, p_setrwc::SET_ABD_F)));
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t i = 0; i < 2; ++i) {
        pack_run(i * 3, acc_cb, (r + i) * 3);
    }
    tile_regs_release();
}

// Row r of acc to DEST tiles d, d + 1, d + 2 as v0 v1 1. rows: all rows of acc; without a second one the last row is v0 v1 1 already.
ALWI void copy_sums(uint32_t r, uint32_t rows, uint32_t d) {
    const uint32_t v0 = r % 2 || r + 1 < rows ? 1 : 0, v1 = r % 2 ? 0 : v0 + 1;
    copy_tile(acc_cb, 3 * r + v0, d);
    copy_tile(acc_cb, 3 * r + v1, d + 1);
    copy_tile(acc_cb, 3 * r + 3 - v0 - v1, d + 2);
}

template <uint32_t Rt>
ALWI void value_rows(uint32_t v_cb, uint32_t r, uint32_t keys, uint32_t stride) {
    CircularBuffer(w_cb).wait_front((r + Rt) * stride);
    tile_regs_acquire();
    for (uint32_t k = 0; k < keys; ++k) {
        UNPACK((llk_unpack_AB_matmul(w_cb, v_cb, r * stride + k, 3 * k, 3, Rt, stride)));
        MATH((values_math<Rt>()));
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t i = 0; i < Rt; ++i) {
        pack_run(i * 3, acc_cb, (r + i) * 3);
    }
    tile_regs_release();
}

// Adds the chunk's weights times [v0 v1 ones] (tiles [stride][3]) to acc and frees the weights.
ALWI void values(
    uint32_t v_cb, uint32_t rows, uint32_t max_rows, uint32_t keys, uint32_t stride, bool first, uint32_t pad = 0) {
    ZONE("VALUES");
    const uint32_t even = rows & ~1u;
    reconfig_data_format(v_cb, w_cb);
    pack_reconfig_data_format(acc_cb);
    pack_width(acc_cb, 3);
    pack_reconfig_l1_acc(!first);
    lofi_init(w_cb, v_cb, false, 3, 2, stride);
    MATH((values_math_init()));
    MATH((value_pair_math_init()));
    for (uint32_t r = 0; r < even; r += 2) {
        value_pair(v_cb, r, keys, stride);
    }
    if (rows & 1) {
        lofi_init(w_cb, v_cb, false, 3, 1, stride);
        value_rows<1>(v_cb, even, keys, stride);
    }
    pack_reconfig_l1_acc(0);
    CircularBuffer(w_cb).wait_front(max_rows * stride + pad);
    CircularBuffer(w_cb).pop_front(max_rows * stride + pad);
}

// acc -> output tiles, two per row.
ALWI void normalize(uint32_t rows, uint32_t max_rows) {
    ZONE("NORM");
    CircularBuffer cb_acc(acc_cb), cb_out(out_cb);
    cb_acc.push_back(3 * max_rows);
    cb_acc.wait_front(3 * max_rows);
    reconfig_data_format_srca(acc_cb);
    pack_reconfig_data_format(out_cb);
    pack_width(out_cb, 1);
    copy_init(acc_cb);
    MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::reciprocal, DST_ACCUM_MODE>()));
    for (uint32_t r = 0; r < rows; r += 2) {
        const uint32_t n = r + 1 < rows ? 2 : 1;
        cb_out.reserve_back(2 * n);
        tile_regs_acquire();
        for (uint32_t i = 0; i < n; ++i) {
            copy_sums(r + i, rows, 3 * i);
        }
        for (uint32_t j = 0; j < n; ++j) {
            MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, divide_pair, (0), 3 * j, VectorMode::None)));
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < n; ++j) {
            pack_tile(3 * j, out_cb);
            pack_tile(3 * j + 1, out_cb);
        }
        tile_regs_release();
        cb_out.push_back(2 * n);
    }
    cb_acc.pop_front(3 * max_rows);
}
