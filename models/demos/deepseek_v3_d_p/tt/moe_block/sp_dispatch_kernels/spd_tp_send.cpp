// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// spd_tp_send: SP dispatch, TP phase - this chip's own rows (and their route words) to its TP peers, multicast around
// the TP ring, so every chip of an SP shard ends up with the whole shard in its xbuf.
// Runs on: 2 x links cores a chip (one a TP direction and link: TP core J of 4), as two kernels (spd_common.hpp):
// ROLE 0 the reader (NCRISC, NoC 0), ROLE 1 the sender (BRISC, NoC 1, the fabric connection).
//  - the sender, first (SEND_RW): the chip's route words (one packet, RA hops) into rw_all's page at my_pos x S words
//  - own token t goes in route A (t % 4 == QA, RA hops) or B (t % 4 == QB, RB hops); the host gives the 4 cores of a
//    chip the quarters and ranges so that every quarter reaches every peer once (ring of 4: 2 hops one way, 1 the
//    other). Rows in t order.
//  - after each of the K segments of S (S / K tokens), a fin to the hub core of the chips in range (max(RA, RB) hops):
//    +1 on its counter word 1 + my_pos x 4 + J (the hub sits at the same core on every chip; the senders do not). An SP
//    sender starts on a segment once every TP core that carries rows of it to its chip has passed it.
// CT: 0 PB, 1 NPK, 2 ROWB, 3 S, 4 RA, 5 QA, 6 RB, 7 QB, 8 SEND_RW, 9 NFIN, 10 rw_all's page bytes, 11 NSLOT, 12 K,
//     13 J, 14 ROWS (0: fins only - LAB, the SP phase timed alone), 15 ROLE, 16 G, then the accessors: xbuf, route
//     words, rw_all
// RT: 0 mesh id, 1 chip id, 2 my home (xbuf slot block), 3 my TP position, 4 xbuf, 5 route words, 6 rw_all addresses,
//     7 scratch L1, 8 the counter words' address, 9 the hub core's xy (x | y << 8) (NFIN 1); the sender: then
//     the fabric connection's args (the first: its eth channel)
// Semaphores: 0 produced, 1 consumed.
#include "spd_common.hpp"

void kernel_main() {
    constexpr uint32_t PB = get_compile_time_arg_val(0), NPK = get_compile_time_arg_val(1);
    constexpr uint32_t ROWB = get_compile_time_arg_val(2), S = get_compile_time_arg_val(3);
    constexpr uint32_t RA = get_compile_time_arg_val(4), QA = get_compile_time_arg_val(5);
    constexpr uint32_t RB = get_compile_time_arg_val(6), QB = get_compile_time_arg_val(7);
    constexpr bool SEND_RW = get_compile_time_arg_val(8) != 0;
    constexpr uint32_t NFIN = get_compile_time_arg_val(9), RWALL_PAGE = get_compile_time_arg_val(10);
    constexpr uint32_t NSLOT = get_compile_time_arg_val(11), K = get_compile_time_arg_val(12);
    constexpr uint32_t J = get_compile_time_arg_val(13);
    constexpr bool ROWS = get_compile_time_arg_val(14) != 0;
    constexpr uint32_t ROLE = get_compile_time_arg_val(15), G = get_compile_time_arg_val(16);
    constexpr auto xbuf_args = TensorAccessorArgs<17>();
    constexpr auto rw_args = TensorAccessorArgs<xbuf_args.next_compile_time_args_offset()>();
    constexpr auto rwall_args = TensorAccessorArgs<rw_args.next_compile_time_args_offset()>();
    static_assert(S * 4 <= PB, "the route words go as one packet");
    static_assert(S % K == 0, "whole segments");
    constexpr uint32_t SEG = S / K;

    const uint16_t mesh = get_arg_val<uint32_t>(0), me = get_arg_val<uint32_t>(1);
    const uint32_t home = get_arg_val<uint32_t>(2), pos = get_arg_val<uint32_t>(3);
    const auto xbuf = TensorAccessor(xbuf_args, get_arg_val<uint32_t>(4), ROWB);
    const uint32_t cnt = get_arg_val<uint32_t>(8);
    const spd::Ring<NSLOT, ROWB, NPK, NFIN> ring(get_arg_val<uint32_t>(7));
    const uint32_t sem_prod = get_semaphore(0), sem_cons = get_semaphore(1);

    if constexpr (ROLE == 0) {
        struct Cursor {
            uint32_t t = 0, home = 0, k = 0;
            bool fin_due = false;
            spd::Status next(spd::Item& it) {
                while (true) {
                    if (fin_due) {
                        fin_due = false;
                        it = {0, 0, k + 1};
                        ++k;
                        return spd::kGot;
                    }
                    if (t == S) {
                        return spd::kDone;
                    }
                    const uint32_t tt = t++;
                    if (t % SEG == 0) {
                        fin_due = true;  // (after this token: the segment's fin)
                    }
                    const uint32_t q = tt % 4;
                    if (ROWS && (q == QA || q == QB)) {
                        it = {home * S + tt, q == QA ? 0u : 1u, 0};
                        return spd::kGot;
                    }
                }
            }
            void wait() {}
        } cursor;
        cursor.home = home;
        spd::produce<NSLOT, ROWB, NPK, NFIN, G>(ring, xbuf, cursor, sem_prod, sem_cons);
    } else {
        const auto rw = TensorAccessor(rw_args, get_arg_val<uint32_t>(5), S * 4);
        const auto rwall = TensorAccessor(rwall_args, get_arg_val<uint32_t>(6), RWALL_PAGE);
        size_t a = 10;
        const uint32_t ch = get_arg_val<uint32_t>(a);
        auto conn = tt::tt_fabric::WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(a);
        conn.open();
        const uint32_t dir = tt::tt_fabric::get_router_direction(ch);
        ring.route_all(me, mesh, dir, RA, RB, RA > RB ? RA : RB);
        if constexpr (SEND_RW) {  // (the route words: one packet into rw_all at my position, RA hops)
            spd::Header hw = reinterpret_cast<spd::Header>(ring.own);
            spd::route(hw, me, mesh, dir, RA);
            const uint32_t words = (ring.own + spd::kHeaderBytes + 63) & ~63u;  // (DRAM -> L1: 64 B aligned)
            noc_async_read(rw.get_noc_addr(0), words, S * 4);
            noc_async_read_barrier();
            hw->to_noc_unicast_write(
                tt::tt_fabric::NocUnicastCommandHeader{
                    rwall.get_noc_addr(0, pos * S * 4, tt::tt_fabric::edm_to_local_chip_noc)},
                S * 4);
            conn.wait_for_empty_write_slot();
            conn.send_current_slot_non_blocking(words, S * 4, reinterpret_cast<uint32_t>(hw));
        }
        const uint32_t hub = get_arg_val<uint32_t>(9), hx = hub & 0xFF, hy = hub >> 8;
        spd::consume<PB, NSLOT, ROWB, NPK, NFIN, G>(conn, ring, xbuf, sem_prod, sem_cons, [&](uint32_t s, uint32_t) {
            spd::send_fin(
                conn,
                ring.fin_header(s, 0),
                ring.fin_src,
                get_noc_addr(hx, hy, cnt + 124),
                get_noc_addr(hx, hy, cnt + 4 * (1 + pos * 4 + J)));
        });
        noc_async_full_barrier();
        conn.close();
    }
}
