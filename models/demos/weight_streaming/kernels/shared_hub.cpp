// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// Shared expert, a cluster's x feeders: the cores of the cluster's rectangle without weights. Host side:
// fold.shared_parts(); NF = 1, so the only feeder is feeder 0, the hub, which sits at the rectangle's NOC1 multicast
// start corner and also multicasts the h rows. Feeder f takes the cluster's row tiles i = f, f + NF, .. (cluster-local;
// global row tile CL + NCL i). One source built for three RISCs (WSH_ROLE):
// - WSH_ROLE 0, BRISC (NOC0, DRAM reads): a row tile's 32 token rows (whole rows, H * 2 B each) into CB 7;
// - WSH_ROLE 1, compute: tilizes the row tile (KT tiles wide, CB 7 -> CB 8 in x's format, fp32 DEST);
// - WSH_ROLE 2, NCRISC (NOC1): a non-blocking loop over the two queues below. Every multicast goes into each NOC1
//   sub-rectangle of the cluster's rectangle (the hub's own with loopback, then the others): the payload, linked,
//   then its flag as a 4-B multicast write through the same command buffer, which lands after the payload.
//   - x blocks: the row tile's NB = KT / BK blocks (block s = NB i + b: BK tiles of CB 8) into slot s % NX of every
//     rectangle core's x ring, flag s + 1. Block s waits until every cluster core has popped block s - NX (its word
//     in this feeder's XPROG: the cores credit the feeder of the block that reuses the slot) and until block s - 2
//     has landed here: the feeders' x multicasts go out in stream order, at most two in flight (several linked
//     multicasts in flight into one rectangle starve single calls).
//   - h rows (the hub only): row q once every cluster core's h tiles of it have landed in this core's h ring slot
//     q % NS (the slot's arrival count, + GC per use): the whole row (KTD tiles) into slot q % NS of every rectangle
//     core's h ring, flag q + 1.
// Role 2 starts with the hub's state words zeroed (x flags, h flags, XPROG, h arrival counts: their L1 is another
// program's between launches), then + 1 on the start barrier master's semaphore 2; the master waits for every member,
// then sets semaphore 3 on each; all wait for it. (In the fold the master is end core 0 of cluster 0, fold_reader.cpp.)
// Stamps (wall-clock cycles, each role its words): role 0: 0 start, 1 read waits, 2 CB 7 space waits, 3 end; role 1:
// 8 start, 9 input waits, 10 output space waits, 11 end; role 2: 16 start, 17 x multicasts (issue to sent), 18 h
// multicasts, 19 x blocks waiting for credits, 20 h rows waiting for arrivals, 21 end.
// CT (role 0): 0 KT, 1 NCL, 2 x row bytes, then TensorAccessorArgs(x); (role 1): 0 KT; (role 2): 0 BK, 1 KTD, 2 NX,
//    3 NS, 4 GC, 5 x ring, 6 x flags, 7 XPROG, 8 h ring, 9 h flags, 10 h arrival counts (L1 addresses, the same on
//    every core; state words 16 B apart), 11 x tile bytes, 12 h tile bytes, 13 KT.
// RT (role 0): 0 x address, 1 CL, 2 f, 3 NF, 4 the cluster's row tiles, 8 stamps; (role 1): 0 this feeder's row
//    tiles, 8 stamps; (role 2): 0 f, 1 NF, 2 the cluster's row tiles, 3-6 the hub's NOC1 multicast sub-rectangle
//    (start x, y, end x, y), 7 its cores, 8 stamps, 9 whether this feeder is the hub, 10 sub-rectangles,
//    11 + 5 (i - 1) .. : sub-rectangle i's NOC1 corners and cores; then the start barrier master's NoC x | y << 8,
//    whether this core is the master, and (the master only) the member count and every member's NoC x | y << 8.
#include <cstdint>
#if WSH_ROLE == 1
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/compute_kernel_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/tilize_helpers.hpp"
#else
#include "api/dataflow/dataflow_api.h"
#include "mclink.hpp"
#endif

constexpr uint32_t x_rows_cb = tt::CBIndex::c_7, x_tiles_cb = tt::CBIndex::c_8;

FORCE_INLINE uint32_t wall() { return *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L); }

#if WSH_ROLE == 0
void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t NCL = get_compile_time_arg_val(1);
    constexpr uint32_t x_row_bytes = get_compile_time_arg_val(2);
    constexpr auto x_args = TensorAccessorArgs<3>();
    const auto x = TensorAccessor(x_args, get_arg_val<uint32_t>(0), x_row_bytes);
    const uint32_t CL = get_arg_val<uint32_t>(1), f = get_arg_val<uint32_t>(2), NF = get_arg_val<uint32_t>(3);
    const uint32_t rows = get_arg_val<uint32_t>(4);
    volatile tt_l1_ptr uint32_t* stamps = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(8));
    stamps[0] = wall();
    uint32_t t_read = 0, t_space = 0;
    for (uint32_t i = f; i < rows; i += NF) {
        const uint32_t row_tile = CL + NCL * i;
        uint32_t a = wall();
        cb_reserve_back(x_rows_cb, KT);
        t_space += wall() - a;
        uint32_t dst = get_write_ptr(x_rows_cb);
        for (uint32_t j = 0; j < 32; ++j, dst += x_row_bytes) {
            noc_async_read_page(row_tile * 32 + j, x, dst);
        }
        a = wall();
        noc_async_read_barrier();
        t_read += wall() - a;
        cb_push_back(x_rows_cb, KT);
    }
    stamps[1] = t_read;
    stamps[2] = t_space;
    stamps[3] = wall();
}
#elif WSH_ROLE == 1
void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    const uint32_t n = get_arg_val<uint32_t>(0);
    volatile tt_l1_ptr uint32_t* stamps = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(8));
    UNPACK(stamps[8] = wall());
    compute_kernel_hw_startup(x_rows_cb, x_tiles_cb);
    DataflowBuffer x_rows_dfb(x_rows_cb), x_tiles_dfb(x_tiles_cb);
    uint32_t t_in = 0, t_out = 0;
    for (uint32_t b = 0; b < n; ++b) {
        uint32_t a = wall();
        cb_wait_front(x_rows_cb, KT);
        t_in += wall() - a;
        a = wall();
        cb_reserve_back(x_tiles_cb, KT);
        t_out += wall() - a;
        compute_kernel_lib::tilize<KT, x_rows_cb, x_tiles_cb>(x_rows_dfb, x_tiles_dfb, 1);
    }
    UNPACK(stamps[9] = t_in);
    PACK(stamps[10] = t_out);
    PACK(stamps[11] = wall());
}
#else
void kernel_main() {
    constexpr uint32_t BK = get_compile_time_arg_val(0);
    constexpr uint32_t KTD = get_compile_time_arg_val(1);
    constexpr uint32_t NX = get_compile_time_arg_val(2);
    constexpr uint32_t NS = get_compile_time_arg_val(3);
    constexpr uint32_t GC = get_compile_time_arg_val(4);
    constexpr uint32_t x_ring = get_compile_time_arg_val(5);
    constexpr uint32_t x_flags = get_compile_time_arg_val(6);
    constexpr uint32_t x_progress = get_compile_time_arg_val(7);
    constexpr uint32_t h_ring = get_compile_time_arg_val(8);
    constexpr uint32_t h_flags = get_compile_time_arg_val(9);
    constexpr uint32_t h_arrivals = get_compile_time_arg_val(10);
    constexpr uint32_t x_tile_bytes = get_compile_time_arg_val(11);
    constexpr uint32_t h_tile_bytes = get_compile_time_arg_val(12);
    constexpr uint32_t KT = get_compile_time_arg_val(13);
    constexpr uint32_t NB = KT / BK;
    const uint32_t f = get_arg_val<uint32_t>(0), NF = get_arg_val<uint32_t>(1), rows = get_arg_val<uint32_t>(2);
    const uint32_t hub_rect_x0 = get_arg_val<uint32_t>(3), hub_rect_y0 = get_arg_val<uint32_t>(4);
    const uint32_t hub_rect_x1 = get_arg_val<uint32_t>(5), hub_rect_y1 = get_arg_val<uint32_t>(6);
    const uint32_t hub_rect_cores = get_arg_val<uint32_t>(7);
    const bool hub = get_arg_val<uint32_t>(9) != 0;
    const uint32_t n_rects = get_arg_val<uint32_t>(10);
    // the payload and then its flag into every sub-rectangle (flag_src holds the flag's value)
    // (BH-85, mclink.hpp: a chain - payload linked, flag closing it - starts only once the previous chain of this
    // hub is acknowledged; the x / h branches below poll mgate, a transfer's further sub-rectangles wait in place)
    McastGate mgate;
    auto multicast = [&](uint32_t src, uint32_t dst, uint32_t bytes, uint32_t flag_src, uint32_t flag_dst) {
        if constexpr (WS_MC_LINKED) {
            noc_async_writes_flushed();
        }
        noc_async_write_multicast_loopback_src(
            src,
            get_noc_multicast_addr(hub_rect_x0, hub_rect_y0, hub_rect_x1, hub_rect_y1, dst),
            bytes,
            hub_rect_cores,
            true);
        noc_async_write_multicast_loopback_src(
            flag_src,
            get_noc_multicast_addr(hub_rect_x0, hub_rect_y0, hub_rect_x1, hub_rect_y1, flag_dst),
            4,
            hub_rect_cores,
            false);
        mgate.issued(noc_index);
        for (uint32_t i = 1; i < n_rects; ++i) {
            const uint32_t a = 11 + 5 * (i - 1);
            const uint32_t x0 = get_arg_val<uint32_t>(a), y0 = get_arg_val<uint32_t>(a + 1);
            const uint32_t x1 = get_arg_val<uint32_t>(a + 2), y1 = get_arg_val<uint32_t>(a + 3);
            const uint32_t n = get_arg_val<uint32_t>(a + 4);
            mgate.wait(noc_index);
            noc_async_write_multicast(src, get_noc_multicast_addr(x0, y0, x1, y1, dst), bytes, n, true);
            noc_async_write_multicast(flag_src, get_noc_multicast_addr(x0, y0, x1, y1, flag_dst), 4, n, false);
            mgate.issued(noc_index);
        }
    };
    {  // the start: state words zeroed, then the barrier
        auto zero = [](uint32_t base, uint32_t n) {
            for (uint32_t i = 0; i < n; ++i) {
                *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + i * 16) = 0;
            }
        };
        zero(x_flags, NX);
        zero(h_flags, NS);
        zero(x_progress, GC);
        zero(h_arrivals, NS);
        const uint32_t barrier_args = 11 + 5 * (n_rects - 1);
        const uint32_t master_xy = get_arg_val<uint32_t>(barrier_args), count_sem = get_semaphore(2),
                       go_sem = get_semaphore(3);
        noc_semaphore_inc(get_noc_addr(master_xy & 0xFF, master_xy >> 8, count_sem), 1);
        noc_async_atomic_barrier();
        if (get_arg_val<uint32_t>(barrier_args + 1)) {
            const uint32_t n = get_arg_val<uint32_t>(barrier_args + 2);
            noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(count_sem), n);
            for (uint32_t j = 0; j < n; ++j) {
                const uint32_t member_xy = get_arg_val<uint32_t>(barrier_args + 3 + j);
                noc_inline_dw_write(get_noc_addr(member_xy & 0xFF, member_xy >> 8, go_sem), 1);
            }
            noc_async_write_barrier();
        }
        noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(go_sem), 1);
    }
    // the flags' source words (semaphores 0 and 1: this core's L1, free otherwise)
    const uint32_t x_flag_src_addr = get_semaphore(0), h_flag_src_addr = get_semaphore(1);
    volatile tt_l1_ptr uint32_t* x_flag_src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(x_flag_src_addr);
    volatile tt_l1_ptr uint32_t* h_flag_src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(h_flag_src_addr);
    auto state_word = [](uint32_t base, uint32_t i) {
        return *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + i * 16);
    };
    volatile tt_l1_ptr uint32_t* stamps = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(8));
    stamps[16] = wall();
    uint32_t t_x_mcast = 0, t_h_mcast = 0, t_credit_wait = 0, t_arrival_wait = 0, last = wall();
    bool credit_wait = false, arrival_wait = false;
    // i: this feeder's current row tile, b: its next block, q: the next h row (the hub only)
    uint32_t i = f, b = 0, q = hub ? 0 : rows;
    while (i < rows || q < rows) {
        const uint32_t now = wall();
        t_credit_wait += credit_wait ? now - last : 0;
        t_arrival_wait += arrival_wait ? now - last : 0;
        last = now;
        credit_wait = arrival_wait = false;
        if (i < rows && cb_pages_available_at_front(x_tiles_cb, KT)) {
            const uint32_t s = i * NB + b;
            invalidate_l1_cache();
            bool ready = s < 2 || state_word(x_flags, (s - 2) % NX) >= s - 1;
            if (ready && s >= NX) {
                invalidate_l1_cache();
                for (uint32_t c = 0; c < GC && ready; ++c) {
                    ready = state_word(x_progress, c) >= s - NX + 1;
                }
            }
            credit_wait = !ready;
            if (ready && mgate.ready(noc_index)) {
                const uint32_t a = wall();
                const uint32_t x_slot = s % NX;
                *x_flag_src = s + 1;
                multicast(
                    get_read_ptr(x_tiles_cb) + b * BK * x_tile_bytes,
                    x_ring + x_slot * BK * x_tile_bytes,
                    BK * x_tile_bytes,
                    x_flag_src_addr,
                    x_flags + x_slot * 16);
                noc_async_writes_flushed();
                if (++b == NB) {
                    cb_pop_front(x_tiles_cb, KT);
                    b = 0;
                    i += NF;
                }
                t_x_mcast += wall() - a;
            }
        }
        if (q < rows) {
            const uint32_t h_slot = q % NS;
            invalidate_l1_cache();
            arrival_wait = state_word(h_arrivals, h_slot) < GC * (q / NS + 1);
            if (!arrival_wait && mgate.ready(noc_index)) {
                const uint32_t a = wall();
                *h_flag_src = q + 1;
                const uint32_t slot = h_ring + h_slot * KTD * h_tile_bytes;
                multicast(slot, slot, KTD * h_tile_bytes, h_flag_src_addr, h_flags + h_slot * 16);
                noc_async_writes_flushed();
                ++q;
                t_h_mcast += wall() - a;
            }
        }
    }
    noc_async_write_barrier();
    stamps[17] = t_x_mcast;
    stamps[18] = t_h_mcast;
    stamps[19] = t_credit_wait;
    stamps[20] = t_arrival_wait;
    stamps[21] = wall();
}
#endif
