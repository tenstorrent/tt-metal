// SPDX-License-Identifier: Apache-2.0
// M-core compute (TRISC): the layer's matmuls on streamed weights plus the slice-local norm / residual / activation
// work. Phases follow doc/DECODE_DESIGN.md; the ring protocol (group sizes, wrap skips) mirrors m_reader.cpp exactly.
#include <cstdint>
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/sqrt.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/eltwise_unary/gelu.h"
#include "api/compute/eltwise_unary/softcap.h"
#include "m_common.hpp"

using namespace g4;

constexpr uint32_t RING = get_named_compile_time_arg_val("ring_tiles");
constexpr uint32_t X_FROM_DRAM = get_named_compile_time_arg_val("x_from_dram");
constexpr uint32_t LMHEAD = get_named_compile_time_arg_val("lmhead");
constexpr uint32_t QKV_OUT = get_named_compile_time_arg_val("qkv_out");  // 0: no QKV phase (test of the O/MLP half)

struct RingC {
    uint32_t pos = 0;
    void begin(uint32_t g) {
        if (pos + g > RING) {
            uint32_t skip = RING - pos;
            cb_wait_front(CB_W, skip);
            cb_pop_front(CB_W, skip);
            pos = 0;
        }
        cb_wait_front(CB_W, g);
    }
    void end(uint32_t g) {
        cb_pop_front(CB_W, g);
        pos += g;
        if (pos == RING) {
            pos = 0;
        }
    }
};

// in0 index map
enum : uint32_t { MAP_LOGICAL = 0, MAP_HID = 1, MAP_ACT = 2 };
ALWI uint32_t in0_index(uint32_t map, uint32_t k) {
    if (map == MAP_HID) {
        return owner_slot(k, NSL);
    }
    if (map == MAP_ACT) {
        return (k & 7) * ACT_PB + (k >> 3);
    }
    return k;
}

ALWI void mm_setup(uint32_t in0, uint32_t out, uint32_t ct) {
    reconfig_full_operand<SrcOrder::Reverse>(in0, CB_W);
    pack_reconfig_data_format<true>(out);
    matmul_block_init(in0, CB_W, 0, ct, 1, 1);
}

// Plain segment: out[c] for own cols, blocks of ct; each block's tiles packed to `out` (reserve/push per block).
// post: 0 = plain pack, 1 = softcap (LM head)
static void mm_segment(
    RingC& ring, const Seg& s, uint32_t in0, uint32_t map, uint32_t out, uint32_t post, uint32_t pad_to = 0) {
    const uint32_t nblocks = (s.ncols + s.ct - 1) / s.ct;
    for (uint32_t blk = 0; blk < nblocks; ++blk) {
        const uint32_t c0 = blk * s.ct;
        const uint32_t w = (s.ncols - c0) < s.ct ? (s.ncols - c0) : s.ct;
        const uint32_t rpg = rows_per_group(w);
        const uint32_t g = w * rpg;
        mm_setup(in0, out, w);
        tile_regs_acquire();
        for (uint32_t k0 = 0; k0 < s.kt; k0 += rpg) {
            ring.begin(g);
            for (uint32_t r = 0; r < rpg; ++r) {
                matmul_block(in0, CB_W, in0_index(map, k0 + r), r * w, 0, false, w, 1, 1);
            }
            ring.end(g);
        }
        if (post == 1) {
            softcap_tile_init();
            for (uint32_t t = 0; t < w; ++t) {
                softcap_tile(t, 0x41F00000u /*30*/, 0x3D088889u /*1/30*/);
            }
        }
        tile_regs_commit();
        cb_reserve_back(out, w);
        tile_regs_wait();
        for (uint32_t t = 0; t < w; ++t) {
            pack_tile(t, out);
        }
        tile_regs_release();
        cb_push_back(out, w);
    }
    if (pad_to > s.ncols) {  // keep every push cycle of a slice CB equal to its capacity
        cb_reserve_back(out, pad_to - s.ncols);
        cb_push_back(out, pad_to - s.ncols);
    }
}

// Paired gate/up segment -> act = gelu_tanh(gate) * up, packed to out.
static void mm_gate_up(RingC& ring, const Seg& s, uint32_t in0, uint32_t map, uint32_t out) {
    const uint32_t nblocks = (s.ncols + s.ct - 1) / s.ct;
    for (uint32_t blk = 0; blk < nblocks; ++blk) {
        const uint32_t c0 = blk * s.ct;
        const uint32_t w = (s.ncols - c0) < s.ct ? (s.ncols - c0) : s.ct;
        const uint32_t tpr = 2 * w;
        const uint32_t rpg = rows_per_group(tpr);
        const uint32_t g = tpr * rpg;
        mm_setup(in0, out, w);
        tile_regs_acquire();
        for (uint32_t k0 = 0; k0 < s.kt; k0 += rpg) {
            ring.begin(g);
            for (uint32_t r = 0; r < rpg; ++r) {
                const uint32_t i0 = in0_index(map, k0 + r);
                matmul_block(in0, CB_W, i0, r * tpr, 0, false, w, 1, 1);
                matmul_block(in0, CB_W, i0, r * tpr + w, w, false, w, 1, 1);
            }
            ring.end(g);
        }
        gelu_tanh_tile_init();
        for (uint32_t t = 0; t < w; ++t) {
            gelu_tanh_tile(t);
        }
        mul_binary_tile_init();
        for (uint32_t t = 0; t < w; ++t) {
            mul_binary_tile(t, t + w, t);
        }
        tile_regs_commit();
        cb_reserve_back(out, w);
        tile_regs_wait();
        for (uint32_t t = 0; t < w; ++t) {
            pack_tile(t, out);
        }
        tile_regs_release();
        cb_push_back(out, w);
    }
}

// Own partial sum of squares of n tiles of cb (rows): CB_PART <- (v*v) @ ones  (every column = row sum)
static void partial_sumsq(uint32_t cb, uint32_t n) {
    reconfig_full_operand(cb, cb);
    pack_reconfig_data_format<true>(CB_SQ);
    mul_init(cb, cb);
    cb_reserve_back(CB_SQ, NSL);
    tile_regs_acquire();
    for (uint32_t t = 0; t < n; ++t) {
        mul_tiles(cb, cb, t, t, t);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t t = 0; t < n; ++t) {
        pack_tile(t, CB_SQ);
    }
    tile_regs_release();
    cb_push_back(CB_SQ, NSL);

    cb_wait_front(CB_SQ, NSL);
    reconfig_full_operand<SrcOrder::Reverse>(CB_SQ, CB_ONES);
    pack_reconfig_data_format<true>(CB_PART);
    matmul_block_init(CB_SQ, CB_ONES, 0, 1, 1, 1);
    tile_regs_acquire();
    for (uint32_t t = 0; t < n; ++t) {
        matmul_block(CB_SQ, CB_ONES, t, 0, 0, false, 1, 1, 1);
    }
    tile_regs_commit();
    cb_reserve_back(CB_PART, 1);
    tile_regs_wait();
    pack_tile(0, CB_PART);
    tile_regs_release();
    cb_push_back(CB_PART, 1);
    cb_pop_front(CB_SQ, NSL);
}

// CB_S <- rsqrt(sum_i parts[i] / 3840 + eps)
constexpr uint32_t RS_MODE = get_named_compile_time_arg_val("rs_mode");

static void row_scale(uint32_t parts) {
    cb_wait_front(parts, N_OWNERS);
    reconfig_full_operand(parts, parts);
    pack_reconfig_data_format<true>(CB_S);
    copy_init(parts);
    tile_regs_acquire();
    copy_tile(parts, 0, 0);
    add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(parts);
    for (uint32_t i = 1; i < N_OWNERS; ++i) {
        add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(parts, i, 0);
    }
    binop_with_scalar_tile_init();
    mul_unary_tile(0, 0x39888889u);  // 1/3840
    add_unary_tile(0, 0x358637BDu);  // 1e-6
    if constexpr (RS_MODE == 1) {
        sqrt_tile_init();
        sqrt_tile(0);
        recip_tile_init();
        recip_tile(0);
    } else {
        rsqrt_tile_init();
        rsqrt_tile(0);
    }
    tile_regs_commit();
    cb_reserve_back(CB_S, 1);
    tile_regs_wait();
    pack_tile(0, CB_S);
    tile_regs_release();
    cb_push_back(CB_S, 1);
    cb_pop_front(parts, N_OWNERS);
}

constexpr uint32_t NORM_SFPU = get_named_compile_time_arg_val("norm_sfpu");
constexpr uint32_t D_S = 7, D_T = 6, CH = 4;  // DST slots: row scale, temporary; tiles per DST chunk

static inline void copy_in(uint32_t cb, uint32_t t, uint32_t d) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, t, d);
}

// fp32 SFPU versions (FPU eltwise truncates operands: -0.6% on the row scale of large-magnitude rows, measured).
// scale_rows: out[t] = a[t] * s;  residual: out[t] = (res[t] + v[t] * s * wv[wv_off + t]) * scalar.
static void scale_rows_sfpu(uint32_t a, uint32_t out, uint32_t n) {
    cb_wait_front(CB_S, 1);
    pack_reconfig_data_format<true>(out);
    cb_reserve_back(out, NSL);
    for (uint32_t c0 = 0; c0 < n; c0 += CH) {
        const uint32_t m = n - c0 < CH ? n - c0 : CH;
        tile_regs_acquire();
        copy_in(CB_S, 0, D_S);
        for (uint32_t j = 0; j < m; ++j) {
            copy_in(a, c0 + j, j);
        }
        mul_binary_tile_init();
        for (uint32_t j = 0; j < m; ++j) {
            mul_binary_tile(j, D_S, j);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < m; ++j) {
            pack_tile(j, out);
        }
        tile_regs_release();
    }
    cb_push_back(out, NSL);
    cb_pop_front(CB_S, 1);
}

static void residual_sfpu(uint32_t v, uint32_t res, uint32_t wv_off, uint32_t out, uint32_t n, uint32_t scalar_bits) {
    cb_wait_front(CB_S, 1);
    cb_wait_front(v, NSL);
    cb_wait_front(res, NSL);
    pack_reconfig_data_format<true>(out);
    cb_reserve_back(out, NSL);
    for (uint32_t c0 = 0; c0 < n; c0 += CH) {
        const uint32_t m = n - c0 < CH ? n - c0 : CH;
        tile_regs_acquire();
        copy_in(CB_S, 0, D_S);
        for (uint32_t j = 0; j < m; ++j) {
            copy_in(v, c0 + j, j);
            mul_binary_tile_init();
            mul_binary_tile(j, D_S, j);
            copy_in(CB_WV, wv_off + c0 + j, D_T);
            mul_binary_tile_init();
            mul_binary_tile(j, D_T, j);
            copy_in(res, c0 + j, D_T);
            add_binary_tile_init();
            add_binary_tile(j, D_T, j);
            if (scalar_bits != 0x3F800000u) {
                binop_with_scalar_tile_init();
                mul_unary_tile(j, scalar_bits);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < m; ++j) {
            pack_tile(j, out);
        }
        tile_regs_release();
    }
    cb_push_back(out, NSL);
    cb_pop_front(v, NSL);
    cb_pop_front(res, NSL);
    cb_pop_front(CB_S, 1);
}

// out[t] = a[t] * s (row scale) for n real tiles; out gets a full NSL-tile slice; a not popped.
static void scale_rows(uint32_t a, uint32_t out, uint32_t n) {
    if constexpr (NORM_SFPU) {
        scale_rows_sfpu(a, out, n);
        return;
    }
    cb_wait_front(CB_S, 1);
    reconfig_full_operand(a, CB_S);
    pack_reconfig_data_format<true>(out);
    mul_bcast_cols_init(a, CB_S);
    cb_reserve_back(out, NSL);
    tile_regs_acquire();
    for (uint32_t t = 0; t < n; ++t) {
        mul_tiles_bcast_cols(a, CB_S, t, 0, t);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t t = 0; t < n; ++t) {
        pack_tile(t, out, t);
    }
    tile_regs_release();
    cb_push_back(out, NSL);
    cb_pop_front(CB_S, 1);
}

// out[t] = (res[t] + v[t] * s * wv[wv_off + t]) * scalar for n real tiles. v (n tiles) and res (NSL) popped;
// out gets a full NSL-tile slice.
static void residual(uint32_t v, uint32_t res, uint32_t wv_off, uint32_t out, uint32_t n, uint32_t scalar_bits) {
    if constexpr (NORM_SFPU) {
        residual_sfpu(v, res, wv_off, out, n, scalar_bits);
        return;
    }
    cb_wait_front(CB_S, 1);
    cb_wait_front(v, NSL);
    cb_wait_front(res, NSL);
    reconfig_full_operand(v, CB_S);
    pack_reconfig_data_format<true>(out);
    mul_bcast_cols_init(v, CB_S);
    tile_regs_acquire();
    for (uint32_t t = 0; t < n; ++t) {
        mul_tiles_bcast_cols(v, CB_S, t, 0, t);
    }
    reconfig_full_operand_srcb(CB_WV);
    mul_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(CB_WV);
    for (uint32_t t = 0; t < n; ++t) {
        mul_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(CB_WV, wv_off + t, t);
    }
    reconfig_full_operand_srcb(res);
    add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(res);
    for (uint32_t t = 0; t < n; ++t) {
        add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(res, t, t);
    }
    if (scalar_bits != 0x3F800000u) {
        binop_with_scalar_tile_init();
        for (uint32_t t = 0; t < n; ++t) {
            mul_unary_tile(t, scalar_bits);
        }
    }
    tile_regs_commit();
    cb_pop_front(v, NSL);
    cb_pop_front(res, NSL);
    cb_pop_front(CB_S, 1);
    cb_reserve_back(out, NSL);
    tile_regs_wait();
    for (uint32_t t = 0; t < n; ++t) {
        pack_tile(t, out, t);
    }
    tile_regs_release();
    cb_push_back(out, NSL);
}

void kernel_main() {
    uint32_t a = 0;
    const uint32_t nreal = get_arg_val<uint32_t>(a++);   // real hidden tiles in own slice (8 or 7)
    const uint32_t n_attn = get_arg_val<uint32_t>(a++);  // attention output tiles (128 | 256)
    const uint32_t scalar_bits = get_arg_val<uint32_t>(a++);
    const uint32_t n_seg = get_arg_val<uint32_t>(a++);
    Seg segs[8];
    for (uint32_t i = 0; i < n_seg; ++i) {
        uint32_t* p = reinterpret_cast<uint32_t*>(&segs[i]);
        for (uint32_t j = 0; j < 8; ++j) {
            p[j] = get_arg_val<uint32_t>(a++);
        }
    }
    const uint32_t start_pos = get_arg_val<uint32_t>(a++);  // ring position this layer starts at (cross-layer carry)
    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_IN, CB_W, CB_QKV);
    RingC ring;
    if (start_pos) {
        cb_wait_front(CB_W, start_pos);
        cb_pop_front(CB_W, start_pos);
        ring.pos = start_pos;
    }

    if constexpr (LMHEAD) {
        cb_wait_front(CB_IN, N_OWNERS * NSL);
        mm_segment(ring, segs[0], CB_IN, MAP_HID, CB_LOG, 1);
        cb_pop_front(CB_IN, N_OWNERS * NSL);
        return;
    }

    cb_wait_front(CB_ONES, 1);
    cb_wait_front(CB_WV, 2 * NSL);

    if constexpr (X_FROM_DRAM) {
        // prologue: xn = x * rsqrt(mean(x^2) + eps), gathered into CB_IN by the writer
        cb_wait_front(CB_XIN, NSL);
        partial_sumsq(CB_XIN, nreal);
        row_scale(CB_PA);
        scale_rows(CB_XIN, CB_XS, nreal);
    }

    uint32_t si = 0;
    if constexpr (QKV_OUT) {
        cb_wait_front(CB_IN, N_OWNERS * NSL);
        const uint32_t n_qkv = n_seg - 3;
        for (; si < n_qkv; ++si) {
            mm_segment(ring, segs[si], CB_IN, MAP_HID, CB_QKV, 0);
        }
        cb_pop_front(CB_IN, N_OWNERS * NSL);
    } else {
        si = n_seg - 3;
    }

    // O projection
    cb_wait_front(CB_ATTN, n_attn);
    mm_segment(ring, segs[si++], CB_ATTN, MAP_LOGICAL, CB_SL, 0, NSL);
    cb_pop_front(CB_ATTN, n_attn);

    // h = x + norm(o) * w_post_attn ; hn = h * rsqrt(mean(h^2)+eps)
    cb_wait_front(CB_SL, NSL);
    partial_sumsq(CB_SL, nreal);
    row_scale(CB_PB);
    residual(CB_SL, CB_XIN, 0, CB_H, nreal, 0x3F800000u);
    cb_wait_front(CB_H, NSL);
    partial_sumsq(CB_H, nreal);
    row_scale(CB_PA);
    scale_rows(CB_H, CB_XS, nreal);

    // gate/up -> act
    cb_wait_front(CB_IN, N_OWNERS * NSL);
    mm_gate_up(ring, segs[si++], CB_IN, MAP_HID, CB_ACTS);
    cb_pop_front(CB_IN, N_OWNERS * NSL);

    // down
    cb_wait_front(CB_ACT, INTER_T);
    mm_segment(ring, segs[si++], CB_ACT, MAP_ACT, CB_SL, 0, NSL);
    cb_pop_front(CB_ACT, INTER_T);

    // x_next = (h + norm(y) * w_post_ff) * layer_scalar ; xn_next = x_next * rsqrt(mean(x_next^2)+eps)
    cb_wait_front(CB_SL, NSL);
    partial_sumsq(CB_SL, nreal);
    row_scale(CB_PB);
    residual(CB_SL, CB_H, NSL, CB_X, nreal, scalar_bits);
    cb_wait_front(CB_X, NSL);
    partial_sumsq(CB_X, nreal);
    row_scale(CB_PA);
    scale_rows(CB_X, CB_XS, nreal);
}
