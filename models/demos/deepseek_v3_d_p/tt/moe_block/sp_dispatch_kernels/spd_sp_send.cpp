// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// spd_sp_send: SP dispatch, SP phase - every token of this chip's SP shard (its own rows and, as they land, its TP
// peers') to the chips of its SP ring (its mesh row along the SP axis) that hold one of the token's experts, and to no
// other ring. The token's TP owner already sits in this chip's TP ring, so one axis is enough.
// Runs on: 2 x links cores a chip (one an SP direction and link), as two kernels (spd_common.hpp): ROLE 0 the reader
// (NCRISC, NoC 0: the cursor, the rows into the ring), ROLE 1 the sender (BRISC, NoC 1, the fabric connection).
// Per token (the same choice on every core of the chip, so each core sends its part): d1 / d2 / d3 = the route word
// names the ring chip 1 / 2 / 3 steps toward +; '+' sends RP hops (1: d1, 2: d1 and d2), '-' RM hops (1: d3, 2: d3 and
// d2); d2 alone goes + or - by a hash of the token, d1 + d2 + d3 as 2 + 1 or 1 + 2 by the same hash; link = (t ^ p) & 1.
// Order: the chip's own tokens (no wait), then segment k of every peer for k = 0 .. K - 1 - each once every TP core of
// that peer which carries rows to this chip has passed it (the hub's counter word 1 + p x 4 + j >= k + 1 for j in the
// peer's mask; the reader polls the hub over its NoC).
// After the done item, the sender sends one fin (2 hops) to the receiver core of the chips it may have written and +1 on
// this chip's own receiver (the hub; it zeroes the TP counter words at the end).
// CT: 0 PB, 1 NPK, 2 ROWB, 3 S, 4 R (TP ring), 5 C (SP ring, 4), 6 LINK, 7 PLUS (1: toward +), 8 rw_all's page bytes,
//     9 NSLOT, 10 K (segments), 11 ROWS (0: waits and fins only - LAB, the TP phase timed alone), 12 ROLE, 13 G, then
//     the accessors: xbuf, route words, rw_all
// RT: 0 mesh id, 1 chip id, 2 my TP position r (mesh row), 3 my SP position c (mesh column), 4 xbuf, 5 route words,
//     6 rw_all addresses, 7 scratch L1, 8 the counter words' address (on the hub: word 0 the receiver's, 1 + p x 4 + j
//     per TP source and core), 9 the hub (receiver) core's xy, 10 .. 10 + R the TP-core mask of each source p; the
//     sender: then the fabric connection's args
// Semaphores: 0 produced, 1 consumed.
#include "spd_common.hpp"

void kernel_main() {
    constexpr uint32_t PB = get_compile_time_arg_val(0), NPK = get_compile_time_arg_val(1);
    constexpr uint32_t ROWB = get_compile_time_arg_val(2), S = get_compile_time_arg_val(3);
    constexpr uint32_t R = get_compile_time_arg_val(4), C = get_compile_time_arg_val(5);
    constexpr uint32_t LINK = get_compile_time_arg_val(6);
    constexpr bool PLUS = get_compile_time_arg_val(7) != 0;
    constexpr uint32_t RWALL_PAGE = get_compile_time_arg_val(8);
    constexpr uint32_t NSLOT = get_compile_time_arg_val(9), K = get_compile_time_arg_val(10);
    constexpr bool ROWS = get_compile_time_arg_val(11) != 0;
    constexpr uint32_t ROLE = get_compile_time_arg_val(12), G = get_compile_time_arg_val(13);
    constexpr auto xbuf_args = TensorAccessorArgs<14>();
    constexpr auto rw_args = TensorAccessorArgs<xbuf_args.next_compile_time_args_offset()>();
    constexpr auto rwall_args = TensorAccessorArgs<rw_args.next_compile_time_args_offset()>();
    static_assert(C == 4, "the SP ring's choice is written for 4 chips");
    static_assert(S % K == 0, "whole segments");
    constexpr uint32_t SEG = S / K;
    constexpr uint32_t NFIN = 1;

    const uint16_t mesh = get_arg_val<uint32_t>(0), me = get_arg_val<uint32_t>(1);
    const uint32_t my_r = get_arg_val<uint32_t>(2), my_c = get_arg_val<uint32_t>(3);
    const auto xbuf = TensorAccessor(xbuf_args, get_arg_val<uint32_t>(4), ROWB);
    const uint32_t cnt = get_arg_val<uint32_t>(8);
    const spd::Ring<NSLOT, ROWB, NPK, NFIN> ring(get_arg_val<uint32_t>(7));
    const uint32_t sem_prod = get_semaphore(0), sem_cons = get_semaphore(1);

    if constexpr (ROLE == 0) {
        const auto rw = TensorAccessor(rw_args, get_arg_val<uint32_t>(5), S * 4);
        const auto rwall = TensorAccessor(rwall_args, get_arg_val<uint32_t>(6), RWALL_PAGE);
        const uint32_t words_l1 = ring.own;  // (the route words of every TP source: R x S)
        struct Cursor {
            // the ring chips 1, 2, 3 steps toward + (their bits in a route word's chip mask: the block's chip index, SP on
            // mesh axis 1 - mesh (r, c) is the block's chip (c, r), index c x R + r)
            uint32_t b1, b2, b3, my_r, my_c, words_l1;
            volatile tt_l1_ptr uint32_t* cw;  // (a local copy of the hub's words 0 .. 16, read by poll())
            uint64_t hub_words;
            uint32_t poll_l1;
            void poll() const {
                noc_async_read(hub_words, poll_l1, 80);
                noc_async_read_barrier();
                invalidate_l1_cache();
            }
            uint32_t mask[R];
            decltype(&rwall) rwall_p;
            bool loaded[R] = {};
            bool done = false;
            uint32_t step = 0, k = 0, t = 0;  // (step 0: own tokens; then peer (my_r + step) % R's segment k)
            uint32_t p() const { return (my_r + step) % R; }
            bool segment_ready() const {
                poll();
                const uint32_t q = p();
                for (uint32_t j = 0; j < 4; ++j) {
                    if (((mask[q] >> j) & 1) && cw[1 + q * 4 + j] < k + 1) {
                        return false;
                    }
                }
                return true;
            }
            spd::Status next(spd::Item& it) {
                if (done) {
                    return spd::kDone;
                }
                while (true) {
                    if (step == 0) {
                        if (t == S) {
                            if (R == 1) {
                                done = true;
                                return spd::kDone;
                            }
                            step = 1;
                            k = 0;
                            t = 0;
                            continue;
                        }
                    } else {
                        if (t == (k + 1) * SEG) {  // (this peer's segment k done: the next peer's, or segment k + 1)
                            if (++step == R) {
                                step = 1;
                                if (++k == K) {
                                    done = true;
                                    return spd::kDone;
                                }
                            }
                            t = k * SEG;
                            continue;
                        }
                        if (t == k * SEG) {  // (entering a peer's segment: its TP cores must have passed it)
                            if (!segment_ready()) {
                                return spd::kBlocked;
                            }
                            if (!loaded[p()]) {  // (its route words landed before its first fin)
                                noc_async_read(rwall_p->get_noc_addr(0, p() * S * 4), words_l1 + p() * S * 4, S * 4);
                                noc_async_read_barrier();
                                invalidate_l1_cache();  // (the words the NoC just wrote, not a cached line)
                                loaded[p()] = true;
                            }
                        }
                    }
                    const uint32_t q = p(), tt = t++;
                    const uint32_t m = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(words_l1)[q * S + tt] & 0xFFFF;
                    const bool d1 = (m >> b1) & 1, d2 = (m >> b2) & 1, d3 = (m >> b3) & 1;
                    if (!(d1 || d2 || d3) || ((tt ^ q) & 1) != LINK) {
                        continue;
                    }
                    const bool alt = (((tt * 2654435761u) >> 16) ^ q) & 1;
                    uint32_t rp = 0, rm = 0;
                    if (d2) {
                        if (d1 && !d3) {
                            rp = 2;
                        } else if (d3 && !d1) {
                            rm = 2;
                        } else if (d1 && d3) {
                            rp = alt ? 2 : 1;
                            rm = alt ? 1 : 2;
                        } else if (alt) {
                            rp = 2;
                        } else {
                            rm = 2;
                        }
                    }
                    if (d1 && rp == 0) {
                        rp = 1;
                    }
                    if (d3 && rm == 0) {
                        rm = 1;
                    }
                    const uint32_t range = PLUS ? rp : rm;
                    if (range == 0 || !ROWS) {
                        continue;
                    }
                    it = {(my_c * R + q) * S + tt, range - 1, 0};  // (the owner: mesh (q, my_c), the block's chip my_c R + q)
                    return spd::kGot;
                }
            }
            void wait() {
                while (!segment_ready()) {
                }
            }
        } cursor;
        cursor.my_r = my_r;
        cursor.my_c = my_c;
        cursor.b1 = ((my_c + 1) % C) * R + my_r;
        cursor.b2 = ((my_c + 2) % C) * R + my_r;
        cursor.b3 = ((my_c + 3) % C) * R + my_r;
        cursor.words_l1 = words_l1;
        const uint32_t hub = get_arg_val<uint32_t>(9);
        cursor.poll_l1 = words_l1 + R * S * 4;  // (64 B aligned: R S words, S a multiple of 16)
        cursor.cw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cursor.poll_l1);
        cursor.hub_words = get_noc_addr(hub & 0xFF, hub >> 8, cnt);
        cursor.rwall_p = &rwall;
        for (uint32_t q = 0; q < R; ++q) {
            cursor.mask[q] = get_arg_val<uint32_t>(10 + q);
        }
        noc_async_read(rw.get_noc_addr(0), words_l1 + my_r * S * 4, S * 4);  // (my own route words)
        noc_async_read_barrier();
        invalidate_l1_cache();
        cursor.loaded[my_r] = true;
        spd::produce<NSLOT, ROWB, NPK, NFIN, G>(ring, xbuf, cursor, sem_prod, sem_cons);
    } else {
        const uint32_t recv_xy = get_arg_val<uint32_t>(9);
        size_t a = 10 + R;
        const uint32_t ch = get_arg_val<uint32_t>(a);
        auto conn = tt::tt_fabric::WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(a);
        conn.open();
        const uint32_t dir = tt::tt_fabric::get_router_direction(ch);
        ring.route_all(me, mesh, dir, 1, 2, 2);
        spd::consume<PB, NSLOT, ROWB, NPK, NFIN, G>(conn, ring, xbuf, sem_prod, sem_cons, [](uint32_t, uint32_t) {});
        const uint32_t rx = recv_xy & 0xFF, ry = recv_xy >> 8;
        spd::send_fin(conn, ring.fin_header(0, 0), ring.fin_src, get_noc_addr(rx, ry, cnt + 124), get_noc_addr(rx, ry, cnt));
        noc_async_full_barrier();
        conn.close();
        noc_semaphore_inc(get_noc_addr(rx, ry, cnt), 1);  // (this core is done: the receiver counts the chip's own too)
        noc_async_atomic_barrier();
    }
}
