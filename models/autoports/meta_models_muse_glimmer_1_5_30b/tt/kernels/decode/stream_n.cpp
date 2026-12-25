// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// Stream core NCRISC (NoC1): moves activations. Slices are multicast from where the compute kernel packed them to the same
// address on both strips, then the sender's counter the same way (same VC and route: it lands after the data).
#include "api/dataflow/dataflow_api.h"
#include "models/autoports/meta_models_muse_glimmer_1_5_30b/tt/kernels/decode/common.hpp"

namespace {
uint32_t sync, me, strip, hub_noc_x, hub_noc_y, hub_slot, root_x, root_y, sum_addr, w_addr;
uint32_t n_act, n_inv, n_ar, n_sum;
uint64_t rect[2];  // multicast rectangles, address 0

void mcast(uint32_t addr, uint32_t bytes) {
    for (uint32_t r = 0; r < 2; ++r) {
        noc_async_write_multicast(addr, rect[r] | addr, bytes, r == strip ? 29 : 30);
    }
}
// my tiles [me * c, (me + 1) * c) of cb, announced by token t; then every stream's, in order, to the compute kernel
void exchange(uint32_t cb, uint32_t t, uint32_t c, uint32_t mark) {
    cb_wait_front(t, 1);
    cb_pop_front(t, 1);
    d::mark(sync, mark);
    const uint32_t base = get_write_ptr(cb);  // the CB holds exactly one set of tiles: always its base
    mcast(base + me * c * d::TB16, c * d::TB16);
    ++n_act;
    *d::word(sync, d::F_ACT + me) = n_act;
    const uint32_t f = sync + 16 * (d::F_ACT + me);
    for (uint32_t r = 0; r < 2; ++r) {
        noc_semaphore_set_multicast(f, rect[r] | f, r == strip ? 29 : 30);
    }
}
void collect(uint32_t cb, uint32_t c, uint32_t mark) {
    for (uint32_t s = 0; s < d::STREAMS; ++s) {
        d::wait_ge(d::word(sync, d::F_ACT + s), n_act);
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
    const uint32_t col = me < 16 ? me * 4 : ROWS * 64 + (me - 16) * 4;  // face 0 or 1
    const uint32_t dst = sum_addr + (n_sum & 1) * d::TB32 + col;
    for (uint32_t r = 0; r < NV; ++r) {
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src + 64 * r);
        uint32_t v = p[0];
        v = v == d::EMPTY ? 0x7FC00000 : v;
        p[4 + (me & 3)] = v;  // a free place of the row with the target's offset in 16 B
        noc_async_write(src + 64 * r + 16 + 4 * (me & 3), get_noc_addr(root_x, root_y, dst + 64 * r), 4);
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
    // HUBIN starts where ACT_H starts on this core (same allocation order, tt/decode.py)
    const uint32_t dst = get_write_ptr(d::ACT_H) + (gen * 13 + hub_slot) * 8 * d::TB16;
    noc_async_write(own, get_noc_addr(hub_noc_x, hub_noc_y, dst), 8 * d::TB16);
    volatile tt_l1_ptr uint32_t* f = d::word(sync, d::F_PROD + hub_slot);
    *f = n_ar;
    noc_async_write(reinterpret_cast<uint32_t>(f),
                    get_noc_addr(hub_noc_x, hub_noc_y, sync + 16 * (d::F_PROD + hub_slot)), 4);
    for (uint32_t c = 0; c < 4; ++c) {
        if (c != CHIP) {
            d::wait_ge(d::word(sync, d::F_LAND + c), n_ar);
        }
    }
    d::mark(sync, mark + 1);
    cb_reserve_back(d::T_LAND, 1);
    cb_push_back(d::T_LAND, 1);
}
void read_w(uint32_t layer) {
    const auto t = TensorAccessor(tensor_accessor::make_interleaved_dspec<true>(), w_addr, d::TB32);
    cb_reserve_back(d::W, d::HC);
    uint32_t p = get_write_ptr(d::W);
    for (uint32_t i = 0; i < d::HC; ++i, p += d::TB32) {
        noc_async_read(t.get_noc_addr((layer * d::STREAMS + me) * d::HC + i), p, d::TB32);
    }
    noc_async_read_barrier();
    cb_push_back(d::W, d::HC);
}
}  // namespace

void kernel_main() {
    uint32_t a = 0;
    sync = get_arg_val<uint32_t>(a++);
    me = get_arg_val<uint32_t>(a++);
    strip = get_arg_val<uint32_t>(a++);
    for (auto& r : rect) {  // corners in NoC1 order (from the host)
        const uint32_t x0 = get_arg_val<uint32_t>(a++), y0 = get_arg_val<uint32_t>(a++);
        const uint32_t x1 = get_arg_val<uint32_t>(a++), y1 = get_arg_val<uint32_t>(a++);
        r = get_noc_multicast_addr(x0, y0, x1, y1, 0);
    }
    hub_noc_x = get_arg_val<uint32_t>(a++);
    hub_noc_y = get_arg_val<uint32_t>(a++);
    hub_slot = get_arg_val<uint32_t>(a++);
    root_x = get_arg_val<uint32_t>(a++);
    root_y = get_arg_val<uint32_t>(a++);
    sum_addr = get_arg_val<uint32_t>(a++);
    w_addr = get_arg_val<uint32_t>(a++);
    volatile tt_l1_ptr uint32_t* st = d::word(sync, d::STATE);
    n_act = st[0], n_inv = st[4], n_ar = st[8], n_sum = st[12];
    d::mark(sync, 0);
    for (uint32_t l = 0; l < LAYERS; ++l) {
        exchange(d::ACT_H, d::T_H, d::HC, 1);
        send_sums();
        collect(d::ACT_H, d::HC, 2);
        read_w(l);
        recv_inv();
        d::mark(sync, 3);
        exchange(d::ACT_F, d::T_F, d::FC, 4);
        collect(d::ACT_F, d::FC, 5);
        all_reduce(6);
        send_sums();
        d::mark(sync, 8);
        recv_inv();
        d::mark(sync, 9);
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
    st[0] = n_act, st[4] = n_inv, st[8] = n_ar, st[12] = n_sum;
    d::mark(sync, 10);
}
