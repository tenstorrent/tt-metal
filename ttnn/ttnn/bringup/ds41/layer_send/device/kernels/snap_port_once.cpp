// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// SNAP_ONCE (deepseek_v41_flash_d_p SN.1, PACKED_SNAPSHOT_SEND=once): a port core, one a fabric direction and link of
// this chip (its own connection). Every block this chip owns (its code is this chip's index), of every segment of the
// call, goes ONCE into this port's branch of a 2D fabric multicast anchored here (the gather engine's F_MCAST shape:
// N / S = the Y trunk with E / W teeth, E / W = this row's half; torus: the half-rings, line: up to the edge), straight
// into the same slab rows of every chip the branch covers; the four branches of a link cover every other chip once.
// A block's rows are cut in groups of K (one packet each when the slab holds them contiguously, else a packet a row);
// this link sends the groups g with g % L == link. Each packet carries the arrival increment of its rows (fused, after
// its write) on the receivers' home core. Reads of the next groups run while the current groups' packets go out.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "hostdev/fabric_edm_packet_header.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
using namespace tt::tt_fabric;

constexpr uint32_t CODE_ZERO = 0xFFFFFFFFu;
constexpr uint32_t CODE_LOCAL = 0xFFFFFFFEu;
inline uint32_t snap_code(uint32_t cp, uint32_t b) {
    const uint32_t c = (cp >> (8 * b)) & 0xFFu;
    return c == 0xFFu ? CODE_ZERO : c == 0xFEu ? CODE_LOCAL : c;
}

constexpr uint32_t PAGE = get_compile_time_arg_val(0);
constexpr uint32_t K = get_compile_time_arg_val(1);  // rows a group (a divisor of 32)
constexpr uint32_t M = get_compile_time_arg_val(2);  // segment slots of the program
constexpr uint32_t B = get_compile_time_arg_val(3);  // groups a half batch
constexpr uint32_t NB = 4;
constexpr uint32_t BR = 32;
constexpr uint32_t G_BLOCK = BR / K;  // groups a block
constexpr auto g_args = TensorAccessorArgs<4>();
constexpr auto s_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();

// the root action (direction bits) of a route the header holds, read at this chip's own map entry
FORCE_INLINE uint8_t root_bits(volatile tt_l1_ptr PACKET_HEADER_TYPE* h) {
    tt_l1_ptr routing_l1_info_t* rt = reinterpret_cast<tt_l1_ptr routing_l1_info_t*>(ROUTING_TABLE_BASE);
    const uint8_t ay = h->route_buffer[rt->my_mesh_coord_y];
    const uint8_t a = ay != 0 ? ay : h->route_buffer[rt->mesh_y_size + rt->my_mesh_coord_x];
    return a & Routing2DCodec::ACTION_ETH_MASK;
}

void kernel_main() {
    // common [ns, (ring, slab, page0, rows, codes) x M]; per core [me, peer chip, mesh id, link, links, wrap x,
    // wrap y, hx, hy, sem, conn..]
    const uint32_t ns0 = get_common_arg_val<uint32_t>(0);
    const uint32_t ns = ns0 < M ? ns0 : M;
    constexpr uint32_t V = 1;
    size_t a = 0;
    const uint32_t me = get_arg_val<uint32_t>(a++);
    const uint16_t peer = static_cast<uint16_t>(get_arg_val<uint32_t>(a++));
    const uint16_t mesh_id = static_cast<uint16_t>(get_arg_val<uint32_t>(a++));
    const uint32_t link = get_arg_val<uint32_t>(a++);
    const uint32_t L = get_arg_val<uint32_t>(a++);
    const uint32_t wrap_x = get_arg_val<uint32_t>(a++);
    const uint32_t wrap_y = get_arg_val<uint32_t>(a++);
    const uint32_t hx = get_arg_val<uint32_t>(a++);
    const uint32_t hy = get_arg_val<uint32_t>(a++);
    const uint32_t sem = get_arg_val<uint32_t>(a++);
    auto conn = WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(a);
#if !(defined(ROUTING_MODE) && ((ROUTING_MODE & ROUTING_MODE_2D) != 0))
#error "the snapshot send needs a 2D fabric (agent rule 4)"
#endif
    // this call's units (segment, block, group) for this link, in an L1 list (after the two data halves)
    const uint32_t base = (get_write_ptr(0) + 63) & ~63u;
    const uint32_t buf = base;
    volatile tt_l1_ptr uint32_t* units = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + 2 * B * K * PAGE);
    uint32_t nu = 0;
    for (uint32_t s = 0; s < ns; ++s) {
        const uint32_t cp = get_common_arg_val<uint32_t>(V + 5 * s + 4);
        for (uint32_t b = 0; b < NB; ++b) {
            if (snap_code(cp, b) != me) {
                continue;
            }
            for (uint32_t g = link; g < G_BLOCK; g += L) {
                units[nu++] = (s << 16) | (b << 8) | g;
            }
        }
    }
    if (nu == 0) {  // (nothing owned here on this link: the connection is never opened)
        return;
    }
    // this port's multicast branch (the direction from the route tables, not from the mesh coordinates: DS41-224)
    tt_l1_ptr routing_l1_info_t* rt = reinterpret_cast<tt_l1_ptr routing_l1_info_t*>(ROUTING_TABLE_BASE);
    const uint32_t ysz = rt->mesh_y_size, xsz = rt->mesh_x_size;
    const uint32_t my = rt->my_mesh_coord_y, mx = rt->my_mesh_coord_x;
    const uint16_t me_dev = static_cast<uint16_t>(my * xsz + mx);
    volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr[2 * B];
    for (uint32_t i = 0; i < 2 * B; ++i) {
        hdr[i] = PacketHeaderPool::allocate_header();
    }
    (void)fabric_set_unicast_route(hdr[0], peer, mesh_id);
    const uint8_t dir = root_bits(hdr[0]);
    // extents: a torus axis splits its ring (n / 2 one way, the rest the other: every chip once); a line axis runs to
    // its edges, the side named by the route tables (a unicast to the next chip along the axis)
    uint32_t n_hops = 0, s_hops = 0, e_hops = 0, w_hops = 0;
    if (ysz > 1) {
        if (wrap_y) {
            n_hops = ysz / 2;
            s_hops = ysz - 1 - ysz / 2;
        } else {
            const uint32_t ny = my + 1 < ysz ? my + 1 : my - 1;
            (void)fabric_set_unicast_route(hdr[1], static_cast<uint16_t>(ny * xsz + mx), mesh_id);
            const bool north_up = (root_bits(hdr[1]) == Routing2DCodec::ACTION_NORTH) == (ny > my);
            n_hops = north_up ? ysz - 1 - my : my;
            s_hops = north_up ? my : ysz - 1 - my;
        }
    }
    if (xsz > 1) {
        if (wrap_x) {
            e_hops = xsz / 2;
            w_hops = xsz - 1 - xsz / 2;
        } else {
            const uint32_t nx = mx + 1 < xsz ? mx + 1 : mx - 1;
            (void)fabric_set_unicast_route(hdr[1], static_cast<uint16_t>(my * xsz + nx), mesh_id);
            const bool east_up = (root_bits(hdr[1]) == Routing2DCodec::ACTION_EAST) == (nx > mx);
            e_hops = east_up ? xsz - 1 - mx : mx;
            w_hops = east_up ? mx : xsz - 1 - mx;
        }
    }
    uint16_t bn = 0, bs = 0, be = 0, bw = 0;
    if (dir == Routing2DCodec::ACTION_NORTH && n_hops) {
        bn = n_hops, be = e_hops, bw = w_hops;
    } else if (dir == Routing2DCodec::ACTION_SOUTH && s_hops) {
        bs = s_hops, be = e_hops, bw = w_hops;
    } else if (dir == Routing2DCodec::ACTION_EAST) {
        be = e_hops;
    } else if (dir == Routing2DCodec::ACTION_WEST) {
        bw = w_hops;
    }
    if ((bn | bs | be | bw) == 0) {  // (this direction's branch covers no chip: a line's edge)
        return;
    }
    for (uint32_t i = 0; i < 2 * B; ++i) {
        (void)fabric_set_mcast_route(hdr[i], me_dev, mesh_id, be, bw, bn, bs);
    }
    // unit u's source rows (the owner's ring) and its first slab page
    auto ring_page = [&](uint32_t u, uint32_t& s, uint32_t& g0) {
        s = u >> 16;
        const uint32_t b = (u >> 8) & 0xFFu, g = u & 0xFFu;
        const uint32_t rrp = get_common_arg_val<uint32_t>(V + 5 * s + 3);
        g0 = ((rrp >> (8 * b)) & 0xFFu) + g * K;
    };
    auto slab_page = [&](uint32_t u) {
        const uint32_t s = u >> 16, b = (u >> 8) & 0xFFu, g = u & 0xFFu;
        return get_common_arg_val<uint32_t>(V + 5 * s + 2) + b * BR + g * K;
    };
    auto fill = [&](uint32_t half, uint32_t j0) {
        const uint32_t m = nu - j0 < B ? nu - j0 : B;
        for (uint32_t i = 0; i < m; ++i) {
            uint32_t s = 0, r0 = 0;
            ring_page(units[j0 + i], s, r0);
            const auto G = TensorAccessor(g_args, get_common_arg_val<uint32_t>(V + 5 * s), PAGE);
            const uint32_t dst = buf + (half * B + i) * K * PAGE;
            for (uint32_t r = 0; r < K; ++r) {
                noc_async_read(G.get_noc_addr(r0 + r), dst + r * PAGE, PAGE);
            }
        }
    };
    const uint64_t arrival = get_noc_addr(hx, hy, sem);
    conn.open();
    uint32_t half = 0;
    fill(0, 0);
    for (uint32_t j0 = 0; j0 < nu; j0 += B) {
        const uint32_t m = nu - j0 < B ? nu - j0 : B;
        noc_async_read_barrier();
        noc_async_writes_flushed();  // (the other half's packets have left L1: its slots and headers are free)
        for (uint32_t i = 0; i < m; ++i) {
            const uint32_t u = units[j0 + i];
            const auto S = TensorAccessor(s_args, get_common_arg_val<uint32_t>(V + 5 * (u >> 16) + 1), PAGE);
            const uint32_t p0 = slab_page(u);
            const uint32_t src = buf + (half * B + i) * K * PAGE;
            volatile tt_l1_ptr PACKET_HEADER_TYPE* h = hdr[half * B + i];
            const uint64_t dst = S.get_noc_addr(p0);
            if (K == 1 || S.get_noc_addr(p0 + K - 1) == dst + (K - 1) * PAGE) {
                h->to_noc_fused_unicast_write_atomic_inc(
                    NocUnicastAtomicIncFusedCommandHeader{dst, arrival, K, true}, K * PAGE);
                conn.wait_for_empty_write_slot();
                conn.send_current_slot_non_blocking(src, K * PAGE, reinterpret_cast<uint32_t>(h));
            } else {  // (the slab's rows of this group span pages of several runs: a packet a row, one header)
                for (uint32_t r = 0; r < K; ++r) {
                    noc_async_writes_flushed();
                    h->to_noc_fused_unicast_write_atomic_inc(
                        NocUnicastAtomicIncFusedCommandHeader{S.get_noc_addr(p0 + r), arrival, 1, true}, PAGE);
                    conn.wait_for_empty_write_slot();
                    conn.send_current_slot_non_blocking(src + r * PAGE, PAGE, reinterpret_cast<uint32_t>(h));
                }
            }
        }
        if (j0 + B < nu) {
            fill(half ^ 1, j0 + B);
        }
        half ^= 1;
    }
    noc_async_writes_flushed();
    conn.close();
}
