// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// ln_split, compute (fp32 DST): y = a + b (or a), n = y s + c with s = 1 / sqrt(mean(y^2) - mean(y)^2 + eps) and
// c = -mean(y) s per datum row. The sums run over the tiles of a row datum by datum (FPU, in DST), then over the columns
// of the one tile that is left. Rows shared with a neighbour core add its partial sums (sum y^2, sum y).
// y lives in the core-local residual, its tiles in their order t0 .. t1. a (OWN_A: the old residual, replaced in place) and b (OWN_B) lie there
// in the same way; else the reader brings them in the order of the work: head, tail, full rows.
// CTAs: Wt, ADD, -1 / W and eps as fp32 bits, OWN_A, OWN_B. RTAs: t0, t1

#include <cstdint>

#include "api/compute/bcast.h"
#include "api/compute/common.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/reduce.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"
#include "../global_attention/zone.h"

#ifdef TRISC_MATH
namespace ckernel::sfpu {
// Column 0 of DST 0 = sum of y^2 and DST 1 = sum of y (all that the broadcasts read) -> s = 1 / sqrt(variance + eps), c = -mean s.
// Needs rsqrt_tile_init. Every second SFPU row holds the even columns.
template <int ROWS>
inline void ln_scales(const uint k_bits, const uint eps_bits) {
    for (int d = 0; d < 2 * ROWS; d += 2) {
        sfpi::vFloat m = sfpi::dst_reg[32 + d] * Converter::as_float(k_bits);  // -mean
        sfpi::vFloat v = sfpi::dst_reg[d] * Converter::as_float(k_bits) + m * m;  // -variance
        sfpi::dst_reg[32 + d] = m;
        v = Converter::as_float(eps_bits) - v;
        sfpi::vFloat s = _calculate_sqrt_body_<false, true, true>(v);
        sfpi::dst_reg[d] = s;
        sfpi::vFloat c = sfpi::dst_reg[32 + d];
        sfpi::dst_reg[32 + d] = c * s;
    }
}
}  // namespace ckernel::sfpu
#endif

constexpr uint32_t Wt = get_compile_time_arg_val(0);
constexpr bool ADD = get_compile_time_arg_val(1) != 0;
constexpr uint32_t NEG_INV_W = get_compile_time_arg_val(2);
constexpr uint32_t EPS_BITS = get_compile_time_arg_val(3);
constexpr bool OWN_A = get_compile_time_arg_val(4) != 0, OWN_B = get_compile_time_arg_val(5) != 0;
constexpr uint32_t a_cb = 0, b_cb = 1, one_cb = 2, tok_cb = 3, n_out = 17, y_cb = 24, sq_cb = 25, s_cb = 26,
                   send_cb = 27, own_cb = 28, ml_cb = 29, mr_cb = 30, c_cb = 31;

// y = a + b for L tiles: from position w on in the order of the work, at offset y0 of the core's tiles
void add(uint32_t w, uint32_t y0, uint32_t L) {
    ZONE("ADD");
    CircularBuffer cb_a(a_cb), cb_b(b_cb), cb_t(tok_cb);
    reconfig_data_format(a_cb, b_cb);
    add_init(a_cb, b_cb);
    pack_reconfig_data_format(y_cb);
    const uint32_t ia = OWN_A ? y0 : w, ib = OWN_B ? y0 : w;
    for (uint32_t j = 0; j < L; j += 4) {
        if constexpr (!OWN_A) {
            cb_a.wait_front(w + j + 4);
        }
        if constexpr (!OWN_B) {
            cb_b.wait_front(w + j + 4);
        }
        tile_regs_acquire();
        for (uint32_t d = 0; d < 4; ++d) {
            add_tiles(a_cb, b_cb, ia + j + d, ib + j + d, d);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t d = 0; d < 4; ++d) {
            pack_tile<true>(d, y_cb, y0 + j + d);
        }
        tile_regs_release();
    }
    cb_t.reserve_back(1);
    cb_t.push_back(1);  // these tiles of y are there: the buffer of y itself is never pushed
    cb_t.wait_front(1);
    cb_t.pop_front(1);
}

void pack2(uint32_t cb) {
    cb_reserve_back(cb, 2);
    pack_tile(0, cb);
    pack_tile(1, cb);
    cb_push_back(cb, 2);
}

// Sums over the L tiles at offset y0 of y_cb, datum by datum: DST 0 = sum of y^2, DST 1 = sum of y; packed to cb0 (and cb1)
void sums(uint32_t y0, uint32_t L, uint32_t cb0, uint32_t cb1) {
    ZONE("SUMS");
    tile_regs_acquire();
    reconfig_data_format(y_cb, y_cb);
    mul_init(y_cb, y_cb, true);
    for (uint32_t j = 0; j < L; ++j) {
        mul_tiles(y_cb, y_cb, y0 + j, y0 + j, 0);
    }
    add_init(y_cb, y_cb, true);
    for (uint32_t j = 0; j < L; j += 2) {
        add_tiles(y_cb, y_cb, y0 + j, y0 + j + 1, 1);
    }
    tile_regs_commit();
    pack_reconfig_data_format(cb0);
    tile_regs_wait();
    pack2(cb0);
    if (cb1 != cb0) {
        pack2(cb1);
    }
    tile_regs_release();
}

// the two sum tiles in sq_cb -> s_cb, c_cb
void scales() {
    ZONE("SCALES");
    CircularBuffer cb_sq(sq_cb), cb_one(one_cb);
    cb_sq.wait_front(2);
    cb_one.wait_front(1);  // stays
    tile_regs_acquire();
    reconfig_data_format(one_cb, sq_cb);
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(sq_cb, one_cb, s_cb);
    reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(sq_cb, one_cb, 0, 0, 0);
    reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(sq_cb, one_cb, 1, 0, 1);
    reduce_uninit();
    cb_sq.pop_front(2);
    rsqrt_tile_init();
    MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, ln_scales, (4), 0, VectorMode::C, NEG_INV_W, EPS_BITS)));
    tile_regs_commit();
    cb_reserve_back(s_cb, 1);
    cb_reserve_back(c_cb, 1);
    pack_reconfig_data_format(s_cb);
    tile_regs_wait();
    pack_tile(0, s_cb);
    pack_tile(1, c_cb);
    tile_regs_release();
    cb_push_back(s_cb, 1);
    cb_push_back(c_cb, 1);
}

void normalize(uint32_t y0, uint32_t L) {
    ZONE("NORMALIZE");
    CircularBuffer cb_n(n_out), cb_s(s_cb), cb_c(c_cb);
    cb_s.wait_front(1);
    cb_c.wait_front(1);
    pack_reconfig_data_format(n_out);
    for (uint32_t j = 0; j < L; j += 4) {
        tile_regs_acquire();
        reconfig_data_format(c_cb, c_cb);
        unary_bcast_init<BroadcastType::COL>(c_cb);
        for (uint32_t d = 0; d < 4; ++d) {
            unary_bcast<BroadcastType::COL>(c_cb, 0, d);
        }
        unary_bcast_uninit<BroadcastType::COL>(c_cb);
        reconfig_data_format(y_cb, s_cb);
        mul_bcast_cols_init(y_cb, s_cb, true);
        for (uint32_t d = 0; d < 4; ++d) {
            mul_tiles_bcast_cols(y_cb, s_cb, y0 + j + d, 0, d);
        }
        tile_regs_commit();
        cb_n.reserve_back(4);
        tile_regs_wait();
        for (uint32_t d = 0; d < 4; ++d) {
            pack_tile(d, n_out);
        }
        tile_regs_release();
        cb_n.push_back(4);
    }
    cb_s.pop_front(1);
    cb_c.pop_front(1);
}

void combine(uint32_t mailbox) {  // own sums + the neighbour's -> sq_cb
    ZONE("COMBINE");
    CircularBuffer cb_o(own_cb), cb_m(mailbox);
    cb_o.wait_front(2);
    cb_m.wait_front(2);
    tile_regs_acquire();
    reconfig_data_format_srca(own_cb);
    copy_init(own_cb);
    copy_tile(own_cb, 0, 0);
    copy_tile(own_cb, 1, 1);
    copy_init(mailbox);
    copy_tile(mailbox, 0, 2);
    copy_tile(mailbox, 1, 3);
    add_binary_tile_init();
    add_binary_tile(0, 2, 0);
    add_binary_tile(1, 3, 1);
    tile_regs_commit();
    cb_o.pop_front(2);
    cb_m.pop_front(2);
    pack_reconfig_data_format(sq_cb);
    tile_regs_wait();
    pack2(sq_cb);
    tile_regs_release();
}

void kernel_main() {
    const uint32_t t0 = get_arg_val<uint32_t>(0), t1 = get_arg_val<uint32_t>(1);
    const uint32_t head = (Wt - t0 % Wt) % Wt, tail = t1 % Wt;
    compute_kernel_hw_startup(a_cb, ADD ? b_cb : a_cb, ADD ? y_cb : n_out);
    const uint32_t all = t1 - t0;
    auto load = [](uint32_t w, uint32_t y0, uint32_t L) {
        if constexpr (ADD) {
            add(w, y0, L);
        }
    };
    if (head) {
        load(0, 0, head);
        sums(0, head, send_cb, own_cb);
    }
    if (tail) {
        load(head, all - tail, tail);
        sums(all - tail, tail, send_cb, own_cb);
    }
    for (uint32_t y0 = head; y0 < all - tail; y0 += Wt) {
        load(tail + y0, y0, Wt);
        sums(y0, Wt, sq_cb, sq_cb);
        scales();
        normalize(y0, Wt);
    }
    if (head) {
        combine(ml_cb);
        scales();
        normalize(0, head);
    }
    if (tail) {
        combine(mr_cb);
        scales();
        normalize(all - tail, tail);
    }
}
