// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// matmul_reduce_scatter reader (NCRISC, NoC0). Role by the MRS_ROLE define:
//   0 matmul core: per piece, per K-block, the A block (the A line's first core reads DRAM and multicasts along the
//     line; resident when the CB holds mt x Kt: loaded only when the piece rows change, otherwise re-pushed without
//     data — the CB is exactly mt x Kt so the FIFO returns to the same bytes) and the W block (the W line's first core
//     reads and multicasts). Multicast: kernel_lib McastArgs pipes (handshake).
//   1 port / 2 final: per item (a piece of one lane), per packet of PK tiles: gathers this link's share of the piece
//     from the matmul cores' handoff slots (NoC reads from their L1, `done` back per core) and, when the item has
//     upstream partial sums, reads the landed arrival packet(s) from the scratch tensor once the arrival counter
//     (global semaphore) covers it. Raw NoC reads: no kernel_lib helper reads another core's L1 slot or a fabric
//     landing slot (dataflow helpers cover DRAM pages and multicast only).

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "mrs_common.hpp"

#if MRS_ROLE == 0
#include "api/dataflow/noc.h"
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp"
using namespace dataflow_kernel_lib;

void kernel_main() {
    constexpr uint32_t a_send = get_compile_time_arg_val(1);
    constexpr uint32_t w_send = get_compile_time_arg_val(2);
    constexpr uint32_t cb_act = get_compile_time_arg_val(3);
    constexpr uint32_t cb_w = get_compile_time_arg_val(4);
    constexpr uint32_t mt = get_compile_time_arg_val(5);
    constexpr uint32_t nt = get_compile_time_arg_val(6);
    constexpr uint32_t kb = get_compile_time_arg_val(7);
    constexpr uint32_t nkb = get_compile_time_arg_val(8);
    constexpr uint32_t Kt = get_compile_time_arg_val(9);
    constexpr uint32_t Nt = get_compile_time_arg_val(10);
    constexpr bool a_res = get_compile_time_arg_val(11) != 0;
    constexpr bool w_res = get_compile_time_arg_val(12) != 0;
    constexpr uint32_t ta = get_compile_time_arg_val(13);
    constexpr uint32_t tw = get_compile_time_arg_val(14);
    constexpr auto a_args = TensorAccessorArgs<15>();
    constexpr auto w_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
    constexpr auto mc_a =
        McastArgs<get_named_compile_time_arg_val("a_ct_offset"), get_named_compile_time_arg_val("a_rt_offset")>();
    constexpr auto mc_w =
        McastArgs<get_named_compile_time_arg_val("w_ct_offset"), get_named_compile_time_arg_val("w_rt_offset")>();

    const uint32_t a_addr = get_arg_val<uint32_t>(0);
    const uint32_t w_addr = get_arg_val<uint32_t>(1);
    const uint32_t gi = get_arg_val<uint32_t>(2);
    const uint32_t gj = get_arg_val<uint32_t>(3);
    const uint32_t npieces = get_common_arg_val<uint32_t>(0);

    const auto A = TensorAccessor(a_args, a_addr, ta);
    const auto W = TensorAccessor(w_args, w_addr, tw);
    Noc noc;

    // Resident operand (rows / cols constant over the lane's pieces, whole K in the CB): loaded by the first piece,
    // re-pushed without data afterwards (the CB is exactly the operand, so the FIFO returns to the same bytes).
    MaybeDeviceZoneScope("mm-rd");
    for (uint32_t k = 0; k < npieces; ++k) {
        const mrs::Piece p =
            mrs::piece_from(get_common_arg_val<uint32_t>(1 + 2 * k), get_common_arg_val<uint32_t>(2 + 2 * k));
        const uint32_t hv = mrs::clamp_extent(p.h, gi * mt, mt);
        const uint32_t wv = mrs::clamp_extent(p.w, gj * nt, nt);
        const uint32_t row0 = p.r0 + gi * mt;
        const uint32_t col0 = p.c0 + gj * nt;
        const bool load_a = !a_res || k == 0;
        const bool load_w = !w_res || k == 0;
        for (uint32_t b = 0; b < nkb; ++b) {
            cb_reserve_back(cb_act, mt * kb);
            cb_reserve_back(cb_w, kb * nt);
            const uint32_t a_dst = get_write_ptr(cb_act);
            const uint32_t w_dst = get_write_ptr(cb_w);
            // DRAM reads of both operands under one barrier (A: mt x kb row-major, W: kb x nt k-major)
            bool any = false;
            if constexpr (a_send) {
                if (load_a) {
                    for (uint32_t a = 0; a < hv; ++a) {
                        const uint32_t page = (row0 + a) * Kt + b * kb;
                        for (uint32_t kk = 0; kk < kb; ++kk) {
                            noc_async_read(A.get_noc_addr(page + kk), a_dst + (a * kb + kk) * ta, ta);
                        }
                    }
                    any = true;
                }
            }
            if constexpr (w_send) {
                if (load_w) {
                    for (uint32_t kk = 0; kk < kb; ++kk) {
                        const uint32_t page = (b * kb + kk) * Nt + col0;
                        for (uint32_t c = 0; c < wv; ++c) {
                            noc_async_read(W.get_noc_addr(page + c), w_dst + (kk * nt + c) * tw, tw);
                        }
                    }
                    any = true;
                }
            }
            if (any) {
                noc_async_read_barrier();
            }
            if (load_a) {
                if constexpr (a_send) {
                    auto pipe = mc_a.sender(noc);
                    pipe.send(a_dst, a_dst, mt * kb * ta);
                } else {
                    auto pipe = mc_a.receiver(noc);
                    pipe.receive();
                }
            }
            cb_push_back(cb_act, mt * kb);
            if (load_w) {
                if constexpr (w_send) {
                    auto pipe = mc_w.sender(noc);
                    pipe.send(w_dst, w_dst, kb * nt * tw);
                } else {
                    auto pipe = mc_w.receiver(noc);
                    pipe.receive();
                }
            }
            cb_push_back(cb_w, kb * nt);
        }
    }
}

#elif MRS_ROLE == 2
// final_gather candidate: the final's own-tile gather with (1) one NoC read per contiguous run of a core's slot (a
// core's whole share when its tiles fill the slot rows, wv == nt), split only at CB batch boundaries, and (2) two
// batches in flight (transaction ids 1 / 2): batch b is issued before batch b-1 is waited for, so the NoC read queue
// never drains between batches. `done` goes to a core after the barrier of the batch its last read was issued in.
void kernel_main() {
    constexpr uint32_t cb_own = get_compile_time_arg_val(0);
    constexpr uint32_t PK = get_compile_time_arg_val(4);
    constexpr uint32_t L = get_compile_time_arg_val(5);
    constexpr uint32_t BATCH = get_compile_time_arg_val(8);
    constexpr uint32_t sem_done = get_compile_time_arg_val(9);
    constexpr uint32_t sem_ready[4] = {
        get_compile_time_arg_val(10),
        get_compile_time_arg_val(11),
        get_compile_time_arg_val(12),
        get_compile_time_arg_val(13)};
    constexpr uint32_t sem_base[2] = {get_compile_time_arg_val(14), get_compile_time_arg_val(15)};
    constexpr uint32_t TB = mrs::TB;
    constexpr uint32_t MAX_PENDING = 64;

    const uint32_t n_items = get_arg_val<uint32_t>(0);
    if (n_items == 0) {
        return;
    }
    const uint32_t link = get_arg_val<uint32_t>(5);
    constexpr size_t items_idx = 8;

    mrs::LaneGeo lanes[mrs::MAX_LANES];
    mrs::parse_lanes(lanes);

    uint32_t slot_base[2] = {0, 0};
    uint32_t ready_cnt[2] = {0, 0};
    uint32_t pkts_own = 0;  // packets pushed (batch alignment)
    const uint32_t fifo_limit = get_local_cb_interface(cb_own).fifo_limit;
    const uint32_t fifo_size = get_local_cb_interface(cb_own).fifo_size;
    MaybeDeviceZoneScope("wk-rd");

    // batch slots: [0] = previous (in flight, issued), [1] = current (being issued)
    uint32_t b_tiles[2] = {0, 0}, b_pk[2] = {0, 0}, b_trid[2] = {1, 2};
    uint32_t pend_x[2][MAX_PENDING], pend_y[2][MAX_PENDING], npend[2] = {0, 0};
    bool b_live[2] = {false, false};
    auto flush_list = [&](uint32_t s) {
        for (uint32_t i = 0; i < npend[s]; ++i) {
            noc_semaphore_inc(get_noc_addr(pend_x[s][i], pend_y[s][i], get_semaphore(sem_done)), 1);
        }
        npend[s] = 0;
    };
    // retire batch slot s: wait for its reads, `done` to its cores, hand its packets to the compute
    auto retire = [&](uint32_t s) {
        if (!b_live[s]) {
            return;
        }
        noc_async_read_barrier_with_trid(b_trid[s]);
        flush_list(s);
        cb_push_back(cb_own, b_pk[s] * PK);
        pkts_own += b_pk[s];
        b_live[s] = false;
    };

    for (uint32_t it = 0; it < n_items; ++it) {
        const uint32_t w0 = get_arg_val<uint32_t>(items_idx + 2 * it);
        const uint32_t n = get_arg_val<uint32_t>(items_idx + 2 * it + 1);
        const uint32_t lane = w0 & 1;
        const uint32_t k = (w0 >> 1) & 0x7FF;
        const mrs::LaneGeo& g = lanes[lane];
        const mrs::Piece p = g.piece(k);
        if (slot_base[lane] == 0) {
            volatile tt_l1_ptr uint32_t* bp =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_base[lane]));
            noc_semaphore_wait_min(bp, 1);
            slot_base[lane] = *bp;
        }
        {
            const uint32_t par = ready_cnt[lane] & 1;
            volatile tt_l1_ptr uint32_t* rp =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_ready[2 * lane + par]));
            noc_semaphore_wait_min(rp, mrs::share_cores(g, link, L) * (ready_cnt[lane] / 2 + 1));
            ready_cnt[lane]++;
        }
        const uint32_t slot = slot_base[lane] + (k & 1) * g.P * TB;
        const uint32_t npk = (n + PK - 1) / PK;
        uint32_t pos = 0;      // tiles issued in this item
        uint32_t jn = 0;       // next packet index of this item to open a batch at
        uint32_t cap_end = 0;  // tile index where the current batch ends
        uint32_t wp = 0;       // L1 address of tile `pos` in the current batch
        // open a new current batch (slot 1); the previous current becomes slot 0 after the older one is retired
        auto open_batch = [&]() {
            retire(0);
            if (b_live[1]) {
                b_tiles[0] = b_tiles[1];
                b_pk[0] = b_pk[1];
                b_live[0] = true;
                const uint32_t t = b_trid[0];
                b_trid[0] = b_trid[1];
                b_trid[1] = t;
                for (uint32_t i = 0; i < npend[1]; ++i) {
                    pend_x[0][i] = pend_x[1][i];
                    pend_y[0][i] = pend_y[1][i];
                }
                npend[0] = npend[1];
                npend[1] = 0;
            }
            const uint32_t inflight_pk = b_live[0] ? b_pk[0] : 0;
            uint32_t bs = BATCH - (pkts_own + inflight_pk) % BATCH;
            bs = (npk - jn) < bs ? (npk - jn) : bs;
            cb_reserve_back(cb_own, (inflight_pk + bs) * PK);
            uint32_t a = get_write_ptr(cb_own) + inflight_pk * PK * TB;
            if (a >= fifo_limit) {
                a -= fifo_size;
            }
            wp = a;
            b_pk[1] = bs;
            b_tiles[1] = 0;
            b_live[1] = true;
            noc_async_read_set_trid(b_trid[1]);
            jn += bs;
            cap_end = jn * PK < n ? jn * PK : n;
        };
        auto read_run = [&](uint32_t cx, uint32_t cy, uint32_t src, uint32_t len) {
            while (len > 0) {
                if (pos == cap_end) {
                    open_batch();
                }
                const uint32_t room = cap_end - pos;
                const uint32_t m = len < room ? len : room;
                noc_async_read(get_noc_addr(cx, cy, src), wp, m * TB);
                wp += m * TB;
                src += m * TB;
                len -= m;
                pos += m;
            }
        };
        const uint32_t ncores = g.gm * g.gn;
        for (uint32_t q = link; q < ncores; q += L) {
            const uint32_t gi = q / g.gn, gj = q - (q / g.gn) * g.gn;
            const uint32_t hv = mrs::clamp_extent(p.h, gi * g.mt, g.mt);
            const uint32_t wv = mrs::clamp_extent(p.w, gj * g.nt, g.nt);
            const uint32_t cx = g.core_x(gi, gj), cy = g.core_y(gi, gj);
            if (wv > 0 && hv > 0) {
                if (wv == g.nt) {
                    read_run(cx, cy, slot, hv * wv);  // the core's rows are contiguous in its slot
                } else {
                    for (uint32_t a = 0; a < hv; ++a) {
                        read_run(cx, cy, slot + a * g.nt * TB, wv);
                    }
                }
            }
            // the core's last read went into the current batch (or none: `done` with the current batch anyway)
            if (npend[1] == MAX_PENDING) {
                noc_async_read_barrier();
                flush_list(0);
                flush_list(1);
            }
            pend_x[1][npend[1]] = cx;
            pend_y[1][npend[1]] = cy;
            ++npend[1];
        }
        // drain: older batch, then the current one (a core list with no live batch is flushed after a full barrier)
        retire(0);
        if (b_live[1]) {
            retire(1);
        } else {
            noc_async_read_barrier();
            flush_list(1);
        }
    }
    noc_async_read_set_trid(0);
    noc_async_atomic_barrier();
}

#else  // worker: port (1); the final (2) is above

void kernel_main() {
    constexpr uint32_t cb_own = get_compile_time_arg_val(0);
    constexpr uint32_t cb_arr_a = get_compile_time_arg_val(1);
    constexpr uint32_t cb_arr_b = get_compile_time_arg_val(2);
    constexpr uint32_t PK = get_compile_time_arg_val(4);
    constexpr uint32_t L = get_compile_time_arg_val(5);
    constexpr uint32_t E = get_compile_time_arg_val(6);
    constexpr uint32_t NB = get_compile_time_arg_val(7);
    constexpr uint32_t BATCH = get_compile_time_arg_val(8);
    constexpr uint32_t sem_done = get_compile_time_arg_val(9);
    constexpr uint32_t sem_ready[4] = {
        get_compile_time_arg_val(10),
        get_compile_time_arg_val(11),
        get_compile_time_arg_val(12),
        get_compile_time_arg_val(13)};
    constexpr uint32_t sem_base[2] = {get_compile_time_arg_val(14), get_compile_time_arg_val(15)};
    constexpr auto s_args = TensorAccessorArgs<16>();
    constexpr uint32_t TB = mrs::TB;
    constexpr uint32_t MAX_PENDING = 64;

    size_t ai = 0;
    const uint32_t n_items = get_arg_val<uint32_t>(ai++);
    if (n_items == 0) {
        return;
    }
    uint32_t base[2], flags, sem_arr[2];
#if MRS_ROLE == 1
    base[0] = get_arg_val<uint32_t>(ai++);
    base[1] = 0;
    const uint32_t s_addr = get_arg_val<uint32_t>(ai++);
    const uint32_t link = get_arg_val<uint32_t>(ai++);
    sem_arr[0] = get_arg_val<uint32_t>(ai++);
    sem_arr[1] = 0;
    flags = 0;
#else
    base[0] = get_arg_val<uint32_t>(ai++);
    base[1] = get_arg_val<uint32_t>(ai++);
    flags = get_arg_val<uint32_t>(ai++);
    const uint32_t s_addr = get_arg_val<uint32_t>(ai++);
    const uint32_t link = get_arg_val<uint32_t>(ai++);
    sem_arr[0] = get_arg_val<uint32_t>(ai++);
    sem_arr[1] = get_arg_val<uint32_t>(ai++);
#endif
    const size_t items_idx = ai;

    mrs::LaneGeo lanes[mrs::MAX_LANES];
    mrs::parse_lanes(lanes);
    const auto S = TensorAccessor(s_args, s_addr, TB);

    uint32_t slot_base[2] = {0, 0};
    uint32_t ready_cnt[2] = {0, 0};
    uint32_t slot_ctr[2] = {0, 0};                // landing slots consumed per arrival stream
    uint32_t incs[2] = {0, 0};                    // arrival increments consumed per stream
    uint32_t pkts_own = 0, pkts_arr[2] = {0, 0};  // packets pushed per CB (batch alignment)
    constexpr uint32_t cb_arr[2] = {cb_arr_a, cb_arr_b};
    MaybeDeviceZoneScope("wk-rd");

    for (uint32_t it = 0; it < n_items; ++it) {
        const uint32_t w0 = get_arg_val<uint32_t>(items_idx + 2 * it);
        const uint32_t n = get_arg_val<uint32_t>(items_idx + 2 * it + 1);
        const uint32_t lane = w0 & 1;
        const uint32_t k = (w0 >> 1) & 0x7FF;
#if MRS_ROLE == 1
        const uint32_t arr_mask = (w0 >> 12) & 1;  // relay: one arrival on stream 0
#else
        const uint32_t arr_mask = 0;  // the final's arrivals are read by its writer (BRISC, NoC1) — Perf 1
        (void)flags;
#endif
        const mrs::LaneGeo& g = lanes[lane];
        const mrs::Piece p = g.piece(k);
        if (slot_base[lane] == 0) {
            volatile tt_l1_ptr uint32_t* bp =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_base[lane]));
            noc_semaphore_wait_min(bp, 1);
            slot_base[lane] = *bp;
        }
        {
            const uint32_t par = ready_cnt[lane] & 1;
            volatile tt_l1_ptr uint32_t* rp =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_ready[2 * lane + par]));
            noc_semaphore_wait_min(rp, mrs::share_cores(g, link, L) * (ready_cnt[lane] / 2 + 1));
            ready_cnt[lane]++;
        }
        const uint32_t slot = slot_base[lane] + (k & 1) * g.P * TB;
        const uint32_t npk = (n + PK - 1) / PK;
        // Packets go in batches of up to BATCH under one barrier; a batch never crosses a BATCH boundary of any CB it
        // fills (the CBs hold 2 x BATCH packets), so its reservation never wraps.
        uint32_t pos = 0, j = 0, jb = 0, bs = 0, wp_own = 0, wp_arr[2] = {0, 0};
        // cores whose tiles are all requested; `done` goes out after the next barrier
        uint32_t pend_x[MAX_PENDING], pend_y[MAX_PENDING], npend = 0;
        auto flush_done = [&]() {
            for (uint32_t i = 0; i < npend; ++i) {
                noc_semaphore_inc(get_noc_addr(pend_x[i], pend_y[i], get_semaphore(sem_done)), 1);
            }
            npend = 0;
        };
        auto start_batch = [&]() {
            bs = BATCH - pkts_own % BATCH;
            for (uint32_t st = 0; st < 2; ++st) {
                if ((arr_mask >> st) & 1) {
                    const uint32_t r = BATCH - pkts_arr[st] % BATCH;
                    bs = r < bs ? r : bs;
                }
            }
            bs = (npk - j) < bs ? (npk - j) : bs;
            jb = j;
            cb_reserve_back(cb_own, bs * PK);
            wp_own = get_write_ptr(cb_own);
            for (uint32_t st = 0; st < 2; ++st) {
                if ((arr_mask >> st) & 1) {
                    cb_reserve_back(cb_arr[st], bs * PK);
                    wp_arr[st] = get_write_ptr(cb_arr[st]);
                }
            }
        };
        auto finish_packet = [&]() {
            const uint32_t t = pos - j * PK;  // valid tiles in this packet
            for (uint32_t st = 0; st < 2; ++st) {
                if (!((arr_mask >> st) & 1)) {
                    continue;
                }
                const uint32_t need = incs[st] + (j + 1 + E - 1) / E;
                noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_arr[st]), need);
                const uint32_t page = mrs::slot_page(base[st] + slot_ctr[st], PK, NB);
                noc_async_read(S.get_noc_addr(page), wp_arr[st] + (j - jb) * PK * TB, t * TB);
                slot_ctr[st]++;
            }
            ++j;
            if (j == jb + bs) {
                noc_async_read_barrier();
                flush_done();
                cb_push_back(cb_own, bs * PK);
                pkts_own += bs;
                for (uint32_t st = 0; st < 2; ++st) {
                    if ((arr_mask >> st) & 1) {
                        cb_push_back(cb_arr[st], bs * PK);
                        pkts_arr[st] += bs;
                    }
                }
            }
        };

        mrs::walk_share(
            g,
            p,
            link,
            L,
            [&](uint32_t, uint32_t) {},
            [&](uint32_t gi, uint32_t gj, uint32_t a, uint32_t wv) {
                uint32_t src = slot + a * g.nt * TB;
                uint32_t len = wv;
                const uint32_t cx = g.core_x(gi, gj), cy = g.core_y(gi, gj);
                while (len > 0) {
                    const uint32_t in_pkt = pos - j * PK;
                    if (in_pkt == 0 && j == jb + bs) {
                        start_batch();
                    }
                    const uint32_t room = PK - in_pkt;
                    const uint32_t m = len < room ? len : room;
                    noc_async_read(get_noc_addr(cx, cy, src), wp_own + ((j - jb) * PK + in_pkt) * TB, m * TB);
                    src += m * TB;
                    len -= m;
                    pos += m;
                    if (pos - j * PK == PK || pos == n) {
                        finish_packet();
                    }
                }
            },
            [&](uint32_t gi, uint32_t gj) {
                if (npend == MAX_PENDING) {
                    noc_async_read_barrier();
                    flush_done();
                }
                pend_x[npend] = g.core_x(gi, gj);
                pend_y[npend] = g.core_y(gi, gj);
                ++npend;
            });
        noc_async_read_barrier();
        flush_done();
        for (uint32_t st = 0; st < 2; ++st) {
            if ((arr_mask >> st) & 1) {
                incs[st] += (npk + E - 1) / E;
            }
        }
    }
    // re-arm the arrival counters (global semaphores): every increment this call has been waited for
    for (uint32_t st = 0; st < 2; ++st) {
        if (incs[st] > 0) {
            noc_semaphore_inc(get_noc_addr(sem_arr[st]), 0u - incs[st]);
        }
    }
    noc_async_atomic_barrier();
}
#endif
