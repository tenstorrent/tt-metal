// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The gather engine's port core (engine_common.hpp), one a fabric direction and link that has a neighbour, its own
// fabric connection: for every quantum, for every destination chip d of the piece's group (d != this chip) whose
// unicast route starts in this port's direction (the root direction decoded from the header the fabric's route tables
// filled: owned_port.cpp): this chip's rows of entry seg(d) inside the quantum -> rows owner(me) R + row of d's
// destination buffer, in runs of up to K pages of one DRAM bank (a packet each, <= PAYLOAD bytes); this link's runs
// are the chunks c with c % L == link. The last packet of a (quantum, destination) carries the arrival increment on
// d's home core: the pages of every run of this link (fused), so the receiver counts pages, whatever quanta a sender
// stopped between.
#include "engine_common.hpp"

FORCE_INLINE uint8_t root_bits(volatile tt_l1_ptr PACKET_HEADER_TYPE* h) {
    tt_l1_ptr routing_l1_info_t* rt = reinterpret_cast<tt_l1_ptr routing_l1_info_t*>(ROUTING_TABLE_BASE);
    const uint8_t ay = h->route_buffer[rt->my_mesh_coord_y];
    const uint8_t a = ay != 0 ? ay : h->route_buffer[rt->mesh_y_size + rt->my_mesh_coord_x];
    return a & Routing2DCodec::ACTION_ETH_MASK;
}

void kernel_main() {
    // [table, me, ctl, cur, slot addr x NSLOT, peer chip, mesh id, link, hx, hy, ci, chip id x N, conn..]
    size_t a = 0;
    const uint32_t table = get_arg_val<uint32_t>(a++);
    const uint32_t me = get_arg_val<uint32_t>(a++);
    const uint32_t ctl = get_arg_val<uint32_t>(a++);
    const uint32_t rdy = get_arg_val<uint32_t>(a++);  // (GE.1's cursor word: GZ.1's device ready word)
    const uint32_t slots = a;
    a += NSLOT;
    const uint16_t peer = static_cast<uint16_t>(get_arg_val<uint32_t>(a++));
    const uint16_t mesh_id = static_cast<uint16_t>(get_arg_val<uint32_t>(a++));
    const uint32_t link = get_arg_val<uint32_t>(a++);
    const uint32_t hx = get_arg_val<uint32_t>(a++);
    const uint32_t hy = get_arg_val<uint32_t>(a++);
    const uint32_t ci = get_arg_val<uint32_t>(a++);  // (this core's progress page: 1 + port index)
    const uint32_t chips = a;
    a += N;
    auto conn = WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(a);
#if !(defined(ROUTING_MODE) && ((ROUTING_MODE & ROUTING_MODE_2D) != 0))
#error "the gather engine needs a 2D fabric (agent rule 4)"
#endif
    volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr[2 * B];
    uint32_t hdst[2 * B];
    for (uint32_t i = 0; i < 2 * B; ++i) {
        hdr[i] = PacketHeaderPool::allocate_header();
        hdst[i] = 0xFFFFFFFFu;
    }
    auto chip = [&](uint32_t d) { return static_cast<uint16_t>(get_arg_val<uint32_t>(chips + d)); };
    // the destinations whose route starts in this port's direction (once a launch)
    (void)fabric_set_unicast_route(hdr[0], peer, mesh_id);
    const uint8_t dir = root_bits(hdr[0]);
    uint64_t mine = 0;
    for (uint32_t d = 0; d < N; ++d) {
        if (d == me) {
            continue;
        }
        (void)fabric_set_unicast_route(hdr[0], chip(d), mesh_id);
        if (root_bits(hdr[0]) == dir) {
            mine |= (uint64_t)1 << d;
        }
    }
    auto route = [&](uint32_t i, uint32_t d) {
        if (hdst[i] != d) {
            (void)fabric_set_unicast_route(hdr[i], chip(d), mesh_id);
            hdst[i] = d;
        }
    };
    // F_MCAST: this port's branch of the whole-mesh multicast (engine_common.hpp): the Y ring split N ny / S sy rows,
    // the X ring E ex / W wx columns; N and S carry the E / W teeth (every column of their rows), E and W this row only
    constexpr uint32_t MC = 0xFFFFFFFEu;
    tt_l1_ptr routing_l1_info_t* rt = reinterpret_cast<tt_l1_ptr routing_l1_info_t*>(ROUTING_TABLE_BASE);
    const uint32_t ysz = rt->mesh_y_size, xsz = rt->mesh_x_size;
    const uint16_t me_dev = static_cast<uint16_t>(rt->my_mesh_coord_y * xsz + rt->my_mesh_coord_x);
    const uint16_t ny = ysz / 2, sy = ysz - 1 - ysz / 2, ex = xsz / 2, wx = xsz - 1 - xsz / 2;
    uint16_t bn = 0, bs = 0, be = 0, bw = 0;
    if (dir == Routing2DCodec::ACTION_NORTH && ny) {
        bn = ny, be = ex, bw = wx;
    } else if (dir == Routing2DCodec::ACTION_SOUTH && sy) {
        bs = sy, be = ex, bw = wx;
    } else if (dir == Routing2DCodec::ACTION_EAST) {
        be = ex;
    } else if (dir == Routing2DCodec::ACTION_WEST) {
        bw = wx;
    }
    const bool branch = (bn | bs | be | bw) != 0;
    auto route_mc = [&](uint32_t i, uint32_t) {
        if (hdst[i] != MC) {
            (void)fabric_set_mcast_route(hdr[i], me_dev, mesh_id, be, bw, bn, bs);
            hdst[i] = MC;
        }
    };
    const uint32_t base_l1 = (get_write_ptr(0) + 63) & ~63u;
    const uint32_t desc = base_l1;
    const uint32_t buf = base_l1 + TW * 4;
    const uint32_t scratch = buf + 2 * B * PAYLOAD;
    uint32_t nb_out = 0, nb_page = 0, nb = 1;
    conn.open();
    walk(table, ctl, rdy, ci, desc, scratch, [&](volatile tt_l1_ptr uint32_t* w, uint32_t qa, uint32_t qb) {
        const uint32_t axis = w[W_AXIS], page = w[W_PAGE], K = w[W_K];
        const auto O = TensorAccessor(t_args, w[W_OUT], page);
        if (nb_out != w[W_OUT] || nb_page != page) {
            nb = banks_of(O, page);
            nb_out = w[W_OUT];
            nb_page = page;
        }
        const uint32_t base = owner(axis, me) * w[W_R];
        const uint32_t slot = w[W_SLOT] < NSLOT ? w[W_SLOT] : 0;
        const uint64_t arrival = get_noc_addr(hx, hy, get_arg_val<uint32_t>(slots + slot));
        // entry k's rows of the quantum to destination d (unicast) or to this port's multicast branch (d = N)
        auto send = [&](uint32_t d, uint32_t k, auto&& set_route) {
            const uint32_t lo = w[W_LO + k] > qa ? w[W_LO + k] : qa;
            const uint32_t hi = w[W_HI + k] < qb ? w[W_HI + k] : qb;
            const uint32_t total = n_chunks(lo, hi, nb, K);
            if (total <= link) {  // (no run of this link: no packet; the receiver counts pages)
                return;
            }
            const auto S = TensorAccessor(t_args, w[W_SRC + k], page);
            const uint32_t mine_n = (total - 1 - link) / L + 1;  // this link's chunks: link, link + L, ...
            // two halves of B slots: the next half's DRAM reads run while this half's packets go out
            auto fill = [&](uint32_t half, uint32_t j0) {
                const uint32_t m = mine_n - j0 < B ? mine_n - j0 : B;
                uint32_t first, cnt;
                for (uint32_t i = 0; i < m; ++i) {
                    chunk_at(link + (j0 + i) * L, lo, hi, nb, K, first, cnt);
                    noc_async_read(S.get_noc_addr(first), buf + (half * B + i) * PAYLOAD, cnt * page);
                }
            };
            uint32_t half = 0, pages = 0;
            fill(0, 0);
            for (uint32_t j0 = 0; j0 < mine_n; j0 += B) {
                const uint32_t m = mine_n - j0 < B ? mine_n - j0 : B;
                noc_async_read_barrier();
                noc_async_writes_flushed();  // (the other half's packets have left L1: its slots and headers are free)
                for (uint32_t i = 0; i < m; ++i) {
                    uint32_t first, cnt;
                    chunk_at(link + (j0 + i) * L, lo, hi, nb, K, first, cnt);
                    const uint64_t dst = tt::tt_fabric::linear::addrgen_detail::get_noc_address(O, base + first);
                    const uint32_t bytes = cnt * page;
                    pages += cnt;
                    set_route(half * B + i, d);
                    volatile tt_l1_ptr PACKET_HEADER_TYPE* h = hdr[half * B + i];
                    if (j0 + i + 1 == mine_n) {
                        h->to_noc_fused_unicast_write_atomic_inc(
                            NocUnicastAtomicIncFusedCommandHeader{dst, arrival, pages, true}, bytes);
                    } else {
                        h->to_noc_unicast_write(NocUnicastCommandHeader{dst}, bytes);
                    }
                    conn.wait_for_empty_write_slot();
                    conn.send_current_slot_non_blocking(
                        buf + (half * B + i) * PAYLOAD, bytes, reinterpret_cast<uint32_t>(h));
                }
                if (j0 + B < mine_n) {
                    fill(half ^ 1, j0 + B);
                }
                half ^= 1;
            }
            noc_async_writes_flushed();
        };
        if ((w[W_FLAGS] & F_MCAST) != 0 && axis == 0) {
            const uint32_t k = seg_of(w, me);  // (every chip a destination of this same entry)
            if (branch && k != 0xFu) {
                send(N, k, route_mc);
            }
            return;
        }
        for (uint32_t d = 0; d < N; ++d) {
            if (d == me || !((mine >> d) & 1u) || !in_group(axis, d, me)) {
                continue;
            }
            const uint32_t k = seg_of(w, d);
            if (k == 0xFu) {
                continue;
            }
            send(d, k, route);
        }
    });
    conn.close();
}
