// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// Prep core of user U (32 rows: users U and U + 16, one after the other), NCRISC (NoC1): brings the user's q, k, v, g row and 1 / rms in, hands Q and the new K, V row to prep
// core 0, which multicasts all users' to the SDPA cores, collects their reduced sums and delivers the gated output row to the collector.
#include "api/dataflow/dataflow_api.h"
#include "models/autoports/meta_models_muse_glimmer_1_5_30b/tt/kernels/decode/common.hpp"
namespace {
FORCE_INLINE volatile tt_l1_ptr uint32_t* at(uint32_t a) { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a); }
FORCE_INLINE void token(uint32_t t) {
    cb_reserve_back(t, 1);
    cb_push_back(t, 1);
}
// 64 numbers -> two 16-row tiles, the same in rows 0-8
void spread(uint32_t src, uint32_t dst) {
    volatile tt_l1_ptr uint32_t* s = at(src);
    for (uint32_t f = 0; f < 4; ++f) {
        for (uint32_t r = 0; r < 9; ++r) {
            for (uint32_t i = 0; i < 16; ++i) {
                at(dst)[f * 256 + r * 16 + i] = s[f * 16 + i];
            }
        }
    }
}
constexpr uint32_t USERS = d::TWO ? 2 : 1;
}  // namespace
void kernel_main() {
    uint32_t a = 0;
    const uint32_t U = get_arg_val<uint32_t>(a++), col_x = get_arg_val<uint32_t>(a++), col_y = get_arg_val<uint32_t>(a++);
    const uint32_t tab_a = get_arg_val<uint32_t>(a++), tab_b = get_arg_val<uint32_t>(a++);
    const uint32_t x0 = get_arg_val<uint32_t>(a++), y0 = get_arg_val<uint32_t>(a++);
    const uint32_t x1 = get_arg_val<uint32_t>(a++), y1 = get_arg_val<uint32_t>(a++);
    const uint64_t all = get_noc_multicast_addr(x0, y0, x1, y1, 0);  // the whole grid
    const uint32_t q_x = get_arg_val<uint32_t>(a++), q_y = get_arg_val<uint32_t>(a++);  // prep core 0
    d::check(d::P_IN, A_P_IN);
    d::check(d::P_R2, A_P_R2);
    d::check(d::P_S2, A_P_S2);
    volatile tt_l1_ptr uint32_t* st = d::word(SYNC, d::STATE);
    uint32_t n = st[0], n_inv = st[4];
    d::await_inputs();
    // cos / sin of the position from its high and low 10 bits
    for (uint32_t i = 0; i < USERS; ++i) {
        const uint32_t pos = d::position(U + 16 * i);
        cb_reserve_back(d::P_TAB, 8);
        const uint32_t w = get_write_ptr(d::P_TAB), tmp = get_write_ptr(d::P_ROPE) + i * 4 * d::T32;
        const auto ta = TensorAccessor(tensor_accessor::make_interleaved_dspec<true>(), tab_a, 512);
        const auto tb = TensorAccessor(tensor_accessor::make_interleaved_dspec<true>(), tab_b, 512);
        noc_async_read(ta.get_noc_addr(pos >> 10), tmp, 512);
        noc_async_read(tb.get_noc_addr(pos & 1023), tmp + 512, 512);
        noc_async_read_barrier();
        invalidate_l1_cache();
        for (uint32_t i = 0; i < 4; ++i) {
            spread(tmp + 256 * i, w + 2 * i * d::T32);
        }
        cb_push_back(d::P_TAB, 8);
    }
    cb_reserve_back(d::P_SCALE, 1);
    for (uint32_t r = 0; r < 16; ++r) {
        at(get_write_ptr(d::P_SCALE))[16 * r] = r < 8 ? Q_SCALE : r == 8 ? 0x3F800000 : 0;
    }
    cb_push_back(d::P_SCALE, 1);
    d::mark(SYNC, 0);
    for (uint32_t l = 0; l < LAYERS; ++l) {
        d::mark_layer(l);
        ++n;
        for (uint32_t s = 0; s < 24; ++s) {
            d::wait_ge(d::word(SYNC, d::F_QK + s), n);
        }
        d::mark(SYNC, 1);
        d::wait_ge(d::word(SYNC, d::F_INV), n_inv + 1);
        n_inv += HALVES == 3 ? 4 : 2;
        for (uint32_t i = 0; i < USERS; ++i) {
            cb_reserve_back(d::P_INVX, 1);
            const uint32_t v = *at(A_INV + d::in_tile(U + 16 * i, 0, 4));  // pre-attention norms use the first of the two slots
            for (uint32_t r = 0; r < 16; ++r) {
                at(get_write_ptr(d::P_INVX))[16 * r] = v;
            }
            cb_push_back(d::P_INVX, 1);
            token(d::T_PIN);
        }
        for (uint32_t u = U; u < NV; u += 16) {
            // Q tiles + the bfp8 rows of k (row 8 of P_KV 0-3) and v (row 0 of 4-7)
            cb_wait_front(d::P_Q, 4);
            cb_wait_front(d::P_KV, 8);
            d::mark(SYNC, 5);
            invalidate_l1_cache();
            const uint32_t out = A_Q + u * 5 * d::H16, kv = get_read_ptr(d::P_KV), rec = out + 4 * d::H16;
            for (uint32_t f = 0; f < 8; ++f) {  // rows 0-7 of every face
                noc_async_read(get_noc_addr(get_read_ptr(d::P_Q)) + f * d::T16 / 2, out + f * d::H16 / 2, d::H16 / 2);
            }
            for (uint32_t t = 0; t < 8; ++t) {
                const uint32_t row = t < 4 ? 8 : 0;
                for (uint32_t f = 0; f < 2; ++f) {
                    const uint32_t tile = kv + t * 544, i = 2 * t + f;
                    reinterpret_cast<volatile tt_l1_ptr uint8_t*>(rec)[i] =
                        reinterpret_cast<volatile tt_l1_ptr uint8_t*>(tile)[16 * f + row];
                    for (uint32_t w = 0; w < 4; ++w) {
                        at(rec + 16 + 16 * i)[w] = at(tile + 32 + 256 * f + 16 * row)[w];
                    }
                }
            }
            noc_async_read_barrier();
            // prep core 0 gathers the queries and multicasts them at once: a multicast over the grid holds its path for ~0.8 us, and
            // one with data and one with a flag from each of 16 cores follow each other. 32 rows: in two flights, the SDPA cores work on
            // the first while the second is computed
            const uint32_t fq = SYNC + 16 * (d::F_Q + u);
            *d::word(SYNC, d::F_Q + u) = n;
            if (U) {
                noc_async_write(out, get_noc_addr(q_x, q_y, out), 4 * d::H16 + 272);
                noc_async_write(fq, get_noc_addr(q_x, q_y, fq), 4);
            } else {
                constexpr uint32_t FLIGHT = NV / USERS;
                for (uint32_t w = 1; w < FLIGHT; ++w) {
                    d::wait_ge(d::word(SYNC, d::F_Q + u + w), n);
                }
                noc_async_write_multicast(out, all | out, FLIGHT * 5 * d::H16, 109, true);
                noc_async_write_multicast(fq, all | fq, 16 * FLIGHT, 109);
            }
            if constexpr (d::TWO) {
                noc_async_writes_flushed();
            }
            cb_pop_front(d::P_Q, 4);
            cb_pop_front(d::P_KV, 8);
        }
        d::mark(SYNC, 2);
        for (uint32_t u = U; u < NV; u += 16) {
            const d::Range r = d::range(l, d::position(u));
            for (uint32_t g = 0; g < 8; ++g) {
                bool any = false;
                for (uint32_t m = 0; m < 8; ++m) {
                    any |= d::n_blocks(r, 8 * g + m) > 0;
                }
                if (any) {
                    d::wait_ge(d::word(SYNC, d::F_R2 + (d::TWO ? u / 16 * 8 : 0) + g), n);
                }
            }
            d::mark(SYNC, 3);
            token(d::T_R2);
            cb_wait_front(d::P_OUT, 4);
            const uint32_t src = get_read_ptr(d::P_OUT);
            for (uint32_t h = 0; h < 8; ++h) {
                for (uint32_t i = 0; i < 4; ++i) {
                    for (uint32_t f = 0; f < 2; ++f) {
                        noc_async_write(src + i * d::T16 + f * 512 + h * 32,
                                        get_noc_addr(col_x, col_y, A_COL + (4 * h + i) * d::TB16 + d::in_tile(u, f, 2)), 32);
                    }
                }
            }
            volatile tt_l1_ptr uint32_t* fo = d::word(SYNC, d::F_OUT + u);
            *fo = n;
            noc_async_write(reinterpret_cast<uint32_t>(fo), get_noc_addr(col_x, col_y, reinterpret_cast<uint32_t>(fo)), 4);
            noc_async_writes_flushed();
            cb_pop_front(d::P_OUT, 4);
        }
        d::mark(SYNC, 4);
    }
    noc_async_full_barrier();
    st[0] = n, st[4] = n_inv + HEAD;  // the head's norm is multicast here too
}
