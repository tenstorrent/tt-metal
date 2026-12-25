// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// mlp_ring, reader (NOC 0): gate/up weight panels along the grid row, ring arrival tokens.
// The x rows come from the writers (NOC 1); a count per owner says how many of its rows are valid. Panel p of the row is read and multicast by sender
// p % Q into slot p % S (S = number of slots), once all cores of the row have freed that slot.
// With NB > 0 the weight is stored for long reads (mlp_ring.panels): a panel takes one read of PT / NB tiles from each of NB banks. A sender then
// reads the next panels while it multicasts, each under the transaction id of its slot.
// Semaphores: 0, 8, 14, 15 freed panels per slot (on the sender), 1 .. 4 valid panels per sender, 5 .. 7 valid x rows per
// owner, 11 arrived
// CTAs: Kt, pw, N1, S, XS, GX, GY, DBG, Q, unused, window of the weight reads, NB, TensorAccessorArgs w1
// RTAs: w1 addr, nrows, first panel, panels, panel sender index, NOC y of the row, NOC x of its first / last core, NOC x of the Q senders,
//       then the panels in the order they are sent

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "window.h"

void kernel_main() {
    uint32_t a = 0;
    const uint32_t w_addr = get_arg_val<uint32_t>(a++);
    const uint32_t nr = get_arg_val<uint32_t>(a++);
    const uint32_t p0 = get_arg_val<uint32_t>(a++);
    const uint32_t np = get_arg_val<uint32_t>(a++);
    const uint32_t wme = get_arg_val<uint32_t>(a++);
    const uint32_t ry = get_arg_val<uint32_t>(a++);
    const uint32_t rx0 = get_arg_val<uint32_t>(a++);
    const uint32_t rx1 = get_arg_val<uint32_t>(a++);
    const uint32_t senders = a, order = a + get_compile_time_arg_val(8);
#ifdef MLP_RING_LOG
    volatile tt_l1_ptr uint32_t* lg = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(4));
    const uint32_t t0 = reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L);
#define LOG(i) lg[i] = reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L) - t0
#define LOG_ADD(i, sign) lg[i] = lg[i] sign (reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L) - t0)
    lg[3] = lg[4] = lg[5] = lg[6] = 0;
#else
#define LOG(i)
#define LOG_ADD(i, sign)
#endif

    constexpr uint32_t Kt = get_compile_time_arg_val(0);
    constexpr uint32_t pw = get_compile_time_arg_val(1);
    constexpr uint32_t N1 = get_compile_time_arg_val(2);
    constexpr uint32_t S = get_compile_time_arg_val(3);
    constexpr uint32_t XS = get_compile_time_arg_val(4);
    constexpr uint32_t GX = get_compile_time_arg_val(5);
    constexpr uint32_t GY = get_compile_time_arg_val(6);
    constexpr uint32_t DBG = get_compile_time_arg_val(7);
    constexpr uint32_t Q = get_compile_time_arg_val(8);
    constexpr uint32_t WW = get_compile_time_arg_val(10);  // reads in flight
    constexpr uint32_t NB = get_compile_time_arg_val(11);
    constexpr auto w_args = TensorAccessorArgs<12>();
    constexpr uint32_t cb_x = 0, cb_w = 1, cb_tok = 3;
    constexpr uint32_t PT = Kt * pw;

    const uint32_t wb = get_tile_size(cb_w);
    const auto wa = TensorAccessor(w_args, w_addr);
    const uint32_t wbase = get_write_ptr(cb_w);
    const uint32_t freed_addr[4] = {get_semaphore(0), get_semaphore(8), get_semaphore(14), get_semaphore(15)};  // per slot
    auto sem = [](uint32_t id) { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(id)); };

    auto read_w = [&](uint32_t p) {
        const uint32_t base = wbase + (p % S) * PT * wb, first = (p0 + get_arg_val<uint32_t>(order + p)) * pw;
        if constexpr (NB > 0 && !(DBG & 1)) {
            constexpr uint32_t RUN = NB > 0 ? PT / NB : 0;
            noc_async_read_set_trid(1 + p % S);
            for (uint32_t j = 0; j < NB; ++j) {
                const uint32_t bank = NB > 0 ? (p0 + j) % NB : 0;  // the grid rows start at different ones
                noc_async_read(wa.get_noc_addr(first / pw * PT + bank), base + bank * RUN * wb, RUN * wb);
            }
        } else if constexpr (!(DBG & 1)) {
            for (uint32_t k = 0; k < Kt; ++k) {
                for (uint32_t c = 0; c < pw; ++c) {
                    read_window<WW>();
                    noc_async_read(wa.get_noc_addr(k * N1 + first + c), base + (k * pw + c) * wb, wb);
                }
            }
        }
    };

    uint32_t next_w = wme < Q ? wme : np;  // next panel this core sends
    uint32_t next_r = next_w;              // NB > 0: next panel it reads
    bool w_read = false;
    if (next_w < np && NB == 0) {
        read_w(next_w);
        w_read = true;
    }
    if (NB > 0 && next_r < np) {  // the first one alone, to have it soon
        read_w(next_r);
        next_r += Q;
    }
    auto grant = [&](uint32_t p) {  // tell the sender of panel p that its slot is free on this core
        if (p < np && p % Q != wme) {
            noc_semaphore_inc(get_noc_addr(get_arg_val<uint32_t>(senders + p % Q), ry, freed_addr[p % S]), 1);
        }
    };
    for (uint32_t p = 0; p < S; ++p) {
        grant(p);
    }
    uint32_t granted = S, xr = 0, pushed = 0, waits = 0;
    while (xr < nr || pushed < np) {
        // x rows, in order
        if (xr < nr) {
            const uint32_t o = xr % XS, idx = xr / XS + 1;
            volatile tt_l1_ptr uint32_t* cnt = sem(5 + o);
            invalidate_l1_cache();
            if (*cnt >= idx) {
                cb_push_back(cb_x, Kt);
                ++xr;
                LOG(0);
            }
        }
        // the slot of panel `granted` is free once the compute has popped the panel S before it
        if (granted < np && cb_pages_reservable_at_back(cb_w, (granted + 1 - pushed) * PT)) {
            grant(granted);
            ++granted;
        }
        // send
        if constexpr (NB > 0) {
            if (next_r < np && next_r < granted && (next_r >= S || ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1 + (next_r - Q) % S))) {
                read_w(next_r);
                next_r += Q;
            }
            invalidate_l1_cache();
            if (next_w < next_r && next_w < np &&
                *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(freed_addr[next_w % S]) >= (GX - 1) * (next_w / S + 1) &&
                ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1 + next_w % S)) {
                const uint32_t src = wbase + (next_w % S) * PT * wb, va = get_semaphore(1 + wme);
                LOG_ADD(4, -);
                if constexpr (!(DBG & 64)) {
                    noc_async_write_multicast(src, get_noc_multicast_addr(rx0, ry, rx1, ry, src), PT * wb, GX - 1);
                }
                *sem(1 + wme) = ++waits;
                noc_semaphore_set_multicast(va, get_noc_multicast_addr(rx0, ry, rx1, ry, va), GX - 1);
                noc_async_writes_flushed();
                LOG_ADD(4, +);
                next_w += Q;
            }
        } else if (next_w < np) {
            if (!w_read) {
                if (next_w < granted) {
                    LOG_ADD(3, -);
                    LOG_ADD(6, -);
                    read_w(next_w);
                    LOG_ADD(6, +);
                    w_read = true;
                }
            } else {
                invalidate_l1_cache();
                if (*reinterpret_cast<volatile tt_l1_ptr uint32_t*>(freed_addr[next_w % S]) >= (GX - 1) * (next_w / S + 1)) {
                    ++waits;
                    noc_async_read_barrier();
                    if (waits > 1) {
                        LOG_ADD(3, +);
                    }
                    LOG_ADD(4, -);
                    const uint32_t src = wbase + (next_w % S) * PT * wb;
                    if constexpr (!(DBG & 64)) {
                        noc_async_write_multicast(src, get_noc_multicast_addr(rx0, ry, rx1, ry, src), PT * wb, GX - 1);
                    }
                    *sem(1 + wme) = waits;
                    const uint32_t va = get_semaphore(1 + wme);
                    noc_semaphore_set_multicast(va, get_noc_multicast_addr(rx0, ry, rx1, ry, va), GX - 1);
                    noc_async_writes_flushed();
                    LOG_ADD(4, +);
                    next_w += Q;
                    w_read = false;
                }
            }
        }
        if (pushed < np) {
            invalidate_l1_cache();
            if (*sem(1 + pushed % Q) >= pushed / Q + 1) {
                cb_push_back(cb_w, PT);
                ++pushed;
                LOG(pushed == 1 ? 1 : 2);
            }
        }
    }

    if constexpr (NB > 0) {
        noc_async_read_barrier();
        noc_async_read_set_trid(0);
    }
    // the pack thread of the compute kernel counts these tokens; nothing pops them
    volatile tt_l1_ptr uint32_t* arrived = sem(11);
    for (uint32_t s = 1; s < GY; ++s) {
        noc_semaphore_wait_min(arrived, s);
        cb_push_back(cb_tok, 1);
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
