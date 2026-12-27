// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// Stream core NCRISC (NoC1): moves activations. A slice goes from where the compute kernel packed it to the collector (hub
// 1), then the sender's counter the same way (same VC and route: it lands after the data).
#include "api/dataflow/dataflow_api.h"
#include "common.hpp"

namespace {
uint32_t sync, me, col_x, col_y, hub_noc_x, hub_noc_y, hub_slot, root_x, root_y, sum_addr, w_addr;
uint32_t n_act, n_inv, n_ar, n_sum, n_att, prep_xy;
constexpr uint32_t PACKETS = d::TWO ? 2 : 1;  // of a partial (hub_b.cpp)
// where cb starts; its pointers may stand elsewhere (stream_c.cpp, pop_all)
FORCE_INLINE uint32_t base_of(uint32_t cb) { return get_local_cb_interface(cb).fifo_limit - get_local_cb_interface(cb).fifo_size; }
// my tiles [me * c, (me + 1) * c) of cb, announced by token t, to the collector
void exchange(uint32_t cb, uint32_t t, uint32_t c, uint32_t mark) {
    cb_wait_front(t, 1);
    cb_pop_front(t, 1);
    d::mark(sync, mark);
    const uint32_t base = base_of(cb);
    noc_async_write(base + me * c * d::TB16, get_noc_addr(col_x, col_y, A_COL + me * c * d::TB16),
                    c * d::TB16);
    ++n_act;
    *d::word(sync, d::F_ACT + me) = n_act;
    const uint32_t f = sync + 16 * (d::F_ACT + me);
    noc_async_write(f, get_noc_addr(col_x, col_y, f), 4);
}
// every stream's slice, in order, to the compute kernel
void collect(uint32_t cb, uint32_t c, uint32_t mark) {
    for (uint32_t s = 0; s < d::STREAMS; ++s) {
        d::wait_ge(d::word(sync, d::F_COL), (n_act - 1) * d::STREAMS + s + 1);
        cb_reserve_back(cb, c);
        cb_push_back(cb, c);
    }
    d::mark(sync, mark);
}
// column 0 of the S tile -> column `me` of the root's tile, one word per valid row (sources aligned like the target)
void send_sums() {
    cb_wait_front(d::S, 1);
    invalidate_l1_cache();
    const uint32_t src = get_read_ptr(d::S);
    const uint32_t dst = sum_addr + (n_sum & 1) * d::TB32 + me % 16 * 4;
    for (uint32_t r = 0; r < NV; ++r) {
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src + d::in_tile(r, 0, 4));
        uint32_t v = p[0];
        v = v == d::EMPTY ? 0x7FC00000 : v;
        p[4 + (me & 3)] = v;  // a free place of the row with the target's offset in 16 B
        noc_async_write(src + d::in_tile(r, 0, 4) + 16 + 4 * (me & 3), get_noc_addr(root_x, root_y, dst + d::in_tile(r, me / 16, 4)), 4);
    }
    noc_async_writes_flushed();
    cb_pop_front(d::S, 1);
    ++n_sum;
}
void recv_inv() {
    ++n_inv;
    d::wait_ge(d::word(sync, d::F_INV), n_inv);
    cb_reserve_back(d::INV, 1);
    cb_push_back(d::INV, 1);
}
// my partial (packed in LAND) to my hub, then wait for the three other chips' partials
void all_reduce(uint32_t mark) {
    cb_wait_front(d::T_PART, 1);
    cb_pop_front(d::T_PART, 1);
    d::mark(sync, mark);
    const uint32_t gen = n_ar & 1;
    ++n_ar;
    const uint32_t own = get_write_ptr(d::LAND) + (gen * 32 + CHIP * 8) * d::TB16;
    const uint32_t dst = A_HUBIN + (gen * 13 + hub_slot) * 8 * d::TB16;
    noc_async_write(own, get_noc_addr(hub_noc_x, hub_noc_y, dst), 8 * d::TB16);
    volatile tt_l1_ptr uint32_t* f = d::word(sync, d::F_PROD + hub_slot);
    *f = n_ar;
    noc_async_write(reinterpret_cast<uint32_t>(f),
                    get_noc_addr(hub_noc_x, hub_noc_y, sync + 16 * (d::F_PROD + hub_slot)), 4);
    for (uint32_t c = 0; c < 4; ++c) {
        if (c != CHIP) {
            d::wait_ge(d::word(sync, d::F_LAND + c), n_ar * PACKETS);
        }
    }
    d::mark(sync, mark + 1);
    cb_reserve_back(d::T_LAND, 1);
    cb_push_back(d::T_LAND, 1);
}
void read_w(uint32_t norm) {
    constexpr uint32_t len = d::FR * 128;  // only row 0 counts: 32 rows take the tiles of 16
    const auto t = TensorAccessor(tensor_accessor::make_interleaved_dspec<true>(), w_addr, len);
    cb_reserve_back(d::W, d::HC);
    uint32_t p = get_write_ptr(d::W);
    for (uint32_t i = 0; i < d::HC; ++i, p += d::TB32) {
        noc_async_read(t.get_noc_addr((norm * d::STREAMS + me) * d::HC + i), p, len);
    }
    noc_async_read_barrier();
    cb_push_back(d::W, d::HC);
}
// row u of my three q | g | k | v columns to prep core u % 16: 32 numbers = 2 faces x 64 B per column
void send_qkvg() {
    if (me < 24) {
        cb_wait_front(d::QKV, 3);
        const uint32_t src = get_read_ptr(d::QKV);
        volatile tt_l1_ptr uint32_t* f = d::word(SYNC, d::F_QK + me);
        *f = n_att;
        for (uint32_t u = 0; u < NV; ++u) {
            const uint32_t x = get_arg_val<uint32_t>(prep_xy + 2 * u), y = get_arg_val<uint32_t>(prep_xy + 2 * u + 1);
            for (uint32_t i = 0; i < 3; ++i) {
                const uint32_t c = 3 * me + i;  // q 0-31, g 32-63: head c / 4 % 8, dims 32 (c % 4)..; k 64-67; v 68-71
                const uint32_t tile = (c < 32 || (c >= 64 && c < 68) ? 0 : c < 64 ? 4 : 8) + c % 4;
                const uint32_t row = c < 64 ? c / 4 % 8 : c < 68 ? 8 : 0;
                for (uint32_t h = 0; h < 2; ++h) {
                    noc_async_write(src + i * d::TB32 + d::in_tile(u, h, 4),
                                    get_noc_addr(x, y, A_P_IN + ((d::TWO ? u / 16 * 12 : 0) + tile) * d::T32 + h * 1024 + row * 64), 64);
                }
            }
            if (!d::TWO || u >= 16) {  // the core's last row
                noc_async_write(reinterpret_cast<uint32_t>(f), get_noc_addr(x, y, reinterpret_cast<uint32_t>(f)), 4);
            }
        }
        noc_async_writes_flushed();
        cb_pop_front(d::QKV, 3);
    }
}
// this core's 256 values of every user's embedding row, as tile rows, and the row's 1 / rms (from the host)
void embed(uint32_t rows_addr, uint32_t scale_addr) {
    d::await_inputs();
    const auto te = TensorAccessor(tensor_accessor::make_interleaved_dspec<true>(), rows_addr, 13312);
    const auto ts = TensorAccessor(tensor_accessor::make_interleaved_dspec<true>(), scale_addr, 64);
    cb_reserve_back(d::EMB, d::HC);
    cb_reserve_back(d::SCL, 1);
    const uint32_t tmp = get_write_ptr(d::EROW) + d::EROW_AT, out = get_write_ptr(d::EMB), scl = get_write_ptr(d::SCL);
    for (uint32_t u = 0; u < NV; ++u) {
        const uint32_t t = d::token_of(u);
        noc_async_read(te.get_noc_addr(t) + me * 512, tmp + 576 * u, 512);
        noc_async_read(ts.get_noc_addr(t >> 4), tmp + 576 * u + 512, 64);
    }
    noc_async_read_barrier();
    invalidate_l1_cache();
    for (uint32_t u = 0; u < NV; ++u) {
        for (uint32_t i = 0; i < 2 * d::HC; ++i) {  // 16 values: a row of one face
            noc_async_read(get_noc_addr(tmp + 576 * u + 32 * i), out + i / 2 * d::TB16 + d::in_tile(u, i % 2, 2), 32);
        }
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scl + d::in_tile(u, 0, 4)) =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tmp + 576 * u + 512)[d::token_of(u) & 15];
    }
    noc_async_read_barrier();
    cb_push_back(d::EMB, d::HC);
    cb_push_back(d::SCL, 1);
}
// this core's 256 values of a row-major fp32 tensor, a page per row
void read_x(uint32_t addr) {
    const auto t = TensorAccessor(tensor_accessor::make_interleaved_dspec<true>(), addr, 26624);
    cb_reserve_back(d::EMB, d::HC);
    for (uint32_t r = 0; r < ROWS; ++r) {
        for (uint32_t i = 0; i < 2 * d::HC; ++i) {  // 16 values: a row of one face
            noc_async_read(t.get_noc_addr(r) + me * 1024 + 64 * i, get_write_ptr(d::EMB) + i / 2 * d::TB32 + d::in_tile(r, i % 2, 4), 64);
        }
    }
    noc_async_read_barrier();
    cb_push_back(d::EMB, d::HC);
}
}  // namespace

void kernel_main() {
    uint32_t a = 0;
    sync = get_arg_val<uint32_t>(a++);
    me = get_arg_val<uint32_t>(a++);
    col_x = get_arg_val<uint32_t>(a++);
    col_y = get_arg_val<uint32_t>(a++);
    hub_noc_x = get_arg_val<uint32_t>(a++);
    hub_noc_y = get_arg_val<uint32_t>(a++);
    hub_slot = get_arg_val<uint32_t>(a++);
    root_x = get_arg_val<uint32_t>(a++);
    root_y = get_arg_val<uint32_t>(a++);
    sum_addr = get_arg_val<uint32_t>(a++);
    w_addr = get_arg_val<uint32_t>(a++);
    prep_xy = a;
    a += 2 * NV;
    const uint32_t taps = TAPS == 2 ? get_arg_val<uint32_t>(a++) : 0;
    const uint32_t rows_addr = get_arg_val<uint32_t>(a++), scale_addr = get_arg_val<uint32_t>(a++);
    *d::word(sync, d::F_BASE) = A_LAND;
    d::check(d::INV, A_INV);
    d::check(d::ACT_H, A_ACT_H);
    d::check(d::ACT_F, A_ACT_F);
    d::check(d::ACT_O, A_ACT_O);
    d::check(d::Q, A_Q);
    d::check(d::GH, A_GH);
    volatile tt_l1_ptr uint32_t* st = d::word(sync, d::STATE);
    n_act = st[0], n_inv = st[4], n_ar = st[8], n_sum = 0, n_att = st[16];
    d::mark(sync, 0);
    d::stamp(40);
    if constexpr (EMBED == 1) {
        embed(rows_addr, scale_addr);
    } else if constexpr (EMBED == 2) {
        read_x(rows_addr);
    }
    uint32_t half = 0;
    for (uint32_t l = 0; l < LAYERS; ++l) {
        d::mark_layer(l);
        d::stamp(42, l);
        if constexpr (HALVES & 1) {
            exchange(d::ACT_H, d::T_H, d::HC, 11);
            if (const int32_t tap = l ? d::tap_of(l - 1) : -1; TAPS == 2 && tap >= 0) {  // the slice is the residual after layer l - 1
                const auto t = TensorAccessor(tensor_accessor::make_interleaved_dspec<true>(), taps, d::HC * d::TB16);
                noc_async_write(A_ACT_H + me * d::HC * d::TB16, t.get_noc_addr(tap * d::STREAMS + me), d::HC * d::TB16);
                noc_async_writes_flushed();  // its place is used again
            }
            send_sums();
            collect(d::ACT_H, d::HC, 12);
            read_w(half++);
            ++n_att;
            send_qkvg();
            d::mark(sync, 13);
            recv_inv();
            d::wait_ge(d::word(sync, d::F_COLO), n_att);
            cb_reserve_back(d::ACT_O, 32);
            cb_push_back(d::ACT_O, 32);
            d::mark(sync, 14);
            all_reduce(15);
            send_sums();
            recv_inv();
            d::mark(sync, 17);
        }
        if constexpr (HALVES & 2) {
            exchange(d::ACT_H, d::T_H, d::HC, 1);
            send_sums();
            collect(d::ACT_H, d::HC, 2);
            read_w(half++);
            d::mark(sync, 21);
            recv_inv();
            d::mark(sync, 3);
            if constexpr (HELP) {
                d::wait_ge(d::word(sync, d::F_GH), n_att);
                d::wait_ge(d::word(sync, d::F_GH + 1), n_att);
                cb_reserve_back(d::T_GH, 1);
                cb_push_back(d::T_GH, 1);
            }
            exchange(d::ACT_F, d::T_F, d::FC, 4);
            collect(d::ACT_F, d::FC, 5);
            all_reduce(6);
            send_sums();
            d::mark(sync, 8);
            recv_inv();
            d::mark(sync, 9);
        }
    }
    d::stamp(42, LAYERS);
    if constexpr (HEAD) {
        exchange(d::ACT_H, d::T_H, d::HC, 18);
        send_sums();
        collect(d::ACT_H, d::HC, 19);
        recv_inv();
    }
#if defined(DUMP)  // tests: the last layer's buffers, still in place, copied to a tensor
    uint32_t to = get_arg_val<uint32_t>(a++);
    const uint32_t src[] = {get_write_ptr(d::LAND) + ((n_ar - 1) & 1) * 32 * d::TB16, get_local_cb_interface(d::INV).fifo_limit - 2 * d::TB32,
                            get_local_cb_interface(d::Y).fifo_limit - 8 * d::TB32, get_local_cb_interface(d::G).fifo_limit - 12 * d::TB32,
                            get_local_cb_interface(d::W).fifo_limit - 8 * d::TB32};
    const uint32_t len[] = {32 * d::TB16, 2 * d::TB32, 8 * d::TB32, 12 * d::TB32, 8 * d::TB32};
    for (uint32_t i = 0; i < 5; ++i) {
        noc_async_write(src[i], get_noc_addr(to), len[i]);
        to += len[i];
    }
#endif
    noc_async_full_barrier();
    st[0] = n_act, st[4] = n_inv, st[8] = n_ar, st[16] = n_att;
    d::mark(sync, 10);
    d::stamp(43);
}
