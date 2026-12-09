// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// matmul_reduce_scatter writer (BRISC, NoC1). Role by the MRS_ROLE define:
//   0 matmul core: lane core 0 first posts the handoff CB's base address into every worker's slot-base mailbox
//     (a program semaphore, 0 at launch); then per piece: wait for the finished slot, +1 on the consuming worker's
//     ready[lane][parity] counter, wait until that worker has read it (`done`), pop the slot.
//   1 port (direction, link): owns one fabric connection to the downstream chip. Ready fence (one header-only inc to
//     the peer's opposite port, wait for ours), then every packet of every item into its landing slot in the
//     downstream chip's scratch, a fused write + arrival increment on every E-th packet of an item and on its last.
//   2 final (lane, link): writes the summed own-block tiles to the output pages.
// Raw fabric / NoC: kernel_lib/ccl wraps linear/api.h unicast writes but has no 2D / 1D route switch through
// one connection and no fused write + increment to a per-stream counter (blackhole-ccl-kernels.md §12, unmeasured);
// no helper covers a remote-L1 handoff or per-tile output-page writes.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "mrs_common.hpp"

#if MRS_ROLE == 1
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
#include "cpp/ttnn/operations/ccl/kernel_common/worker_routing_utils.hpp"
#endif

#if MRS_ROLE == 0
// [mm_reader_split] The matmul core's W operand path lives here (BRISC, NoC1), next to the handoff publishing, so the
// W DRAM read + multicast overlap the A path on NCRISC / NoC0 (the ttnn 2D-mcast matmul's in0 / in1 split).
// Publishing never blocks the W loader: every wait (CB space for the next W block, the next finished piece, a
// worker's `done`) spins on progress(), which advances the publish state machine without blocking. One ordering
// rule keeps the multicast lines live: before the first W block of piece j, `ready` has gone out for every piece
// <= j - 2 (that piece only needs W(j-2), already delivered, and the handoff slot of piece j-4, popped by then).
#include "api/dataflow/noc.h"
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp"
using namespace dataflow_kernel_lib;

void kernel_main() {
    constexpr uint32_t cb_out = get_compile_time_arg_val(1);
    constexpr uint32_t P = get_compile_time_arg_val(2);
    constexpr uint32_t sem_done = get_compile_time_arg_val(3);
    constexpr uint32_t lane = get_compile_time_arg_val(4);
    constexpr uint32_t sem_ready[4] = {
        get_compile_time_arg_val(5),
        get_compile_time_arg_val(6),
        get_compile_time_arg_val(7),
        get_compile_time_arg_val(8)};
    constexpr uint32_t sem_base = get_compile_time_arg_val(9 + lane);
    constexpr uint32_t w_send = get_compile_time_arg_val(11);
    constexpr uint32_t cb_w = get_compile_time_arg_val(12);
    constexpr uint32_t nt = get_compile_time_arg_val(13);
    constexpr uint32_t kb = get_compile_time_arg_val(14);
    constexpr uint32_t nkb = get_compile_time_arg_val(15);
    constexpr uint32_t Nt = get_compile_time_arg_val(16);
    constexpr bool w_res = get_compile_time_arg_val(17) != 0;
    constexpr uint32_t tw = get_compile_time_arg_val(18);
    constexpr auto w_args = TensorAccessorArgs<19>();
    constexpr auto mc_w =
        McastArgs<get_named_compile_time_arg_val("w_ct_offset"), get_named_compile_time_arg_val("w_rt_offset")>();

    uint32_t cx[3], cy[3];
    for (uint32_t i = 0; i < 3; ++i) {
        cx[i] = get_arg_val<uint32_t>(2 * i);
        cy[i] = get_arg_val<uint32_t>(2 * i + 1);
    }
    const uint32_t nbase = get_arg_val<uint32_t>(6);
    const uint32_t w_addr = get_arg_val<uint32_t>(7 + 2 * nbase);
    const uint32_t gj = get_arg_val<uint32_t>(8 + 2 * nbase);
    if (nbase > 0) {
        const uint32_t base = get_read_ptr(cb_out);
        for (uint32_t i = 0; i < nbase; ++i) {
            const uint32_t x = get_arg_val<uint32_t>(7 + 2 * i), y = get_arg_val<uint32_t>(8 + 2 * i);
            noc_inline_dw_write(get_noc_addr(x, y, get_semaphore(sem_base)), base);
        }
        noc_async_write_barrier();
    }
    const uint32_t npieces = get_common_arg_val<uint32_t>(0);
    volatile tt_l1_ptr uint32_t* done = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_done));
    const auto W = TensorAccessor(w_args, w_addr, tw);
    Noc noc;
    uint32_t cnt[3] = {0, 0, 0};
    uint32_t nready = 0, npop = 0;  // pieces whose `ready` went out / whose slot was popped
    // one non-blocking step of the publish state machine. One piece outstanding at a time: `done` is one counter fed
    // by up to three workers, so it only identifies the piece when a single `ready` is unanswered.
    auto progress = [&]() {
        if (nready == npop && nready < npieces && cb_pages_available_at_front(cb_out, P)) {
            const uint32_t grp = get_common_arg_val<uint32_t>(2 + 2 * nready) >> 30;
            const uint32_t par = cnt[grp] & 1;
            cnt[grp]++;
            noc_semaphore_inc(get_noc_addr(cx[grp], cy[grp], get_semaphore(sem_ready[2 * lane + par])), 1);
            nready++;
        }
        if (npop < nready && *done >= npop + 1) {
            cb_pop_front(cb_out, P);
            npop++;
        }
    };
    MaybeDeviceZoneScope("mm-wr-handoff");
    for (uint32_t k = 0; k < npieces; ++k) {
        while (nready + 2 <= k) {
            progress();
        }
        const mrs::Piece p =
            mrs::piece_from(get_common_arg_val<uint32_t>(1 + 2 * k), get_common_arg_val<uint32_t>(2 + 2 * k));
        const uint32_t wv = mrs::clamp_extent(p.w, gj * nt, nt);
        const uint32_t col0 = p.c0 + gj * nt;
        const bool load_w = !w_res || k == 0;
        for (uint32_t b = 0; b < nkb; ++b) {
            while (!cb_pages_reservable_at_back(cb_w, kb * nt)) {
                progress();
            }
            cb_reserve_back(cb_w, kb * nt);
            const uint32_t w_dst = get_write_ptr(cb_w);
            if (load_w) {
                if constexpr (w_send) {
                    for (uint32_t kk = 0; kk < kb; ++kk) {
                        const uint32_t page = (b * kb + kk) * Nt + col0;
                        for (uint32_t c = 0; c < wv; ++c) {
                            noc_async_read(W.get_noc_addr(page + c), w_dst + (kk * nt + c) * tw, tw);
                        }
                    }
                    noc_async_read_barrier();
                    auto pipe = mc_w.sender(noc);
                    pipe.send(w_dst, w_dst, kb * nt * tw);
                } else {
                    auto pipe = mc_w.receiver(noc);
                    pipe.receive();
                }
            }
            cb_push_back(cb_w, kb * nt);
            progress();
        }
    }
    while (npop < npieces) {
        progress();
    }
    noc_async_atomic_barrier();
}

#elif MRS_ROLE == 1
using namespace tt::tt_fabric;

void kernel_main() {
    constexpr uint32_t cb_send = get_compile_time_arg_val(3);
    constexpr uint32_t PK = get_compile_time_arg_val(4);
    constexpr uint32_t E = get_compile_time_arg_val(6);
    constexpr uint32_t NB = get_compile_time_arg_val(7);
    constexpr auto s_args = TensorAccessorArgs<16>();
    constexpr uint32_t TB = mrs::TB;

    size_t a = 0;
    const uint32_t active = get_arg_val<uint32_t>(a++);
    if (!active) {
        return;
    }
    const uint32_t s_addr = get_arg_val<uint32_t>(a++);
    const uint32_t ready_sem = get_arg_val<uint32_t>(a++);
    const uint32_t peer_x = get_arg_val<uint32_t>(a++);
    const uint32_t peer_y = get_arg_val<uint32_t>(a++);
    const uint32_t dst_mesh = get_arg_val<uint32_t>(a++);
    const uint32_t route = get_arg_val<uint32_t>(a++);
    uint32_t dx[3], dy[3], dsem[3], dbase[3];
    for (uint32_t i = 0; i < 3; ++i) {
        dx[i] = get_arg_val<uint32_t>(a++);
        dy[i] = get_arg_val<uint32_t>(a++);
        dsem[i] = get_arg_val<uint32_t>(a++);
        dbase[i] = get_arg_val<uint32_t>(a++);
    }
    const uint32_t n_items = get_arg_val<uint32_t>(a++);
    const size_t items_idx = a;
    a += n_items;
    auto conn = WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(a);
    const auto S = TensorAccessor(s_args, s_addr, TB);

    volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr = PacketHeaderPool::allocate_header();
    volatile tt_l1_ptr PACKET_HEADER_TYPE* sig = PacketHeaderPool::allocate_header();
    const ccl_routing_utils::line_unicast_route_info_t rinfo{
        .dst_mesh_id = static_cast<uint16_t>(dst_mesh), .dst_chip_id = static_cast<uint16_t>(route)};
    ccl_routing_utils::fabric_set_line_unicast_route(hdr, rinfo);
    ccl_routing_utils::fabric_set_line_unicast_route(sig, rinfo);

    {
        MaybeDeviceZoneScope("port-ready");
        conn.open();
        sig->to_noc_unicast_atomic_inc(
            NocUnicastAtomicIncCommandHeader{get_noc_addr(peer_x, peer_y, ready_sem), 1, true});
        conn.wait_for_empty_write_slot();
        conn.send_payload_flush_blocking_from_address((uint32_t)sig, sizeof(PACKET_HEADER_TYPE));
        volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready_sem);
        noc_semaphore_wait_min(ready, 1);
        noc_semaphore_inc(get_noc_addr(ready_sem), 0u - 1u);
        noc_async_atomic_barrier();
    }

    uint32_t ctr[3] = {0, 0, 0};
    MaybeDeviceZoneScope("port-send");
    for (uint32_t it = 0; it < n_items; ++it) {
        const uint32_t word = get_arg_val<uint32_t>(items_idx + it);
        const uint32_t ds = word & 3;
        const uint32_t n = word >> 4;
        const uint32_t npk = (n + PK - 1) / PK;
        const uint64_t ctr_noc = get_noc_addr(dx[ds], dy[ds], dsem[ds]);
        for (uint32_t j = 0; j < npk; ++j) {
            const uint32_t t = (n - j * PK) < PK ? (n - j * PK) : PK;
            {
                cb_wait_front(cb_send, PK);
            }
            const uint32_t src = get_read_ptr(cb_send);
            const uint64_t dst = S.get_noc_addr(mrs::slot_page(dbase[ds] + ctr[ds], PK, NB));
            ctr[ds]++;
            const bool inc = ((j + 1) % E) == 0 || j + 1 == npk;
            if (inc) {
                hdr->to_noc_fused_unicast_write_atomic_inc(
                    NocUnicastAtomicIncFusedCommandHeader{dst, ctr_noc, 1, true}, t * TB);
            } else {
                hdr->to_noc_unicast_write(NocUnicastCommandHeader{dst}, t * TB);
            }
            conn.wait_for_empty_write_slot();
            conn.send_payload_without_header_non_blocking_from_address(src, t * TB);
            conn.send_payload_flush_non_blocking_from_address((uint32_t)hdr, sizeof(PACKET_HEADER_TYPE));
            noc_async_writes_flushed();
            cb_pop_front(cb_send, PK);
        }
    }
    conn.close();
}

#else  // final
void kernel_main() {
    constexpr uint32_t cb_send = get_compile_time_arg_val(3);
    constexpr uint32_t PK = get_compile_time_arg_val(4);
    constexpr uint32_t L = get_compile_time_arg_val(5);
    constexpr auto o_args = TensorAccessorArgs<16>();
    constexpr uint32_t TB = mrs::TB;

    const uint32_t n_items = get_arg_val<uint32_t>(0);
    if (n_items == 0) {
        return;
    }
    const uint32_t o_addr = get_arg_val<uint32_t>(1);
    const uint32_t roff = get_arg_val<uint32_t>(2);
    const uint32_t coff = get_arg_val<uint32_t>(3);
    const uint32_t out_cols = get_arg_val<uint32_t>(4);
    const uint32_t link = get_arg_val<uint32_t>(5);
    const auto O = TensorAccessor(o_args, o_addr, TB);
    mrs::LaneGeo lanes[mrs::MAX_LANES];
    mrs::parse_lanes(lanes);
    MaybeDeviceZoneScope("final-write");

    for (uint32_t it = 0; it < n_items; ++it) {
        const uint32_t w0 = get_arg_val<uint32_t>(6 + 2 * it);
        const uint32_t n = get_arg_val<uint32_t>(7 + 2 * it);
        const mrs::LaneGeo& g = lanes[w0 & 1];
        const mrs::Piece p = g.piece((w0 >> 1) & 0x7FF);
        uint32_t pos = 0, rp = 0;
        mrs::walk_share(
            g,
            p,
            link,
            L,
            [&](uint32_t, uint32_t) {},
            [&](uint32_t gi, uint32_t gj, uint32_t a, uint32_t wv) {
                const uint32_t row = p.r0 + gi * g.mt + a - roff;
                const uint32_t col0 = p.c0 + gj * g.nt - coff;
                for (uint32_t b = 0; b < wv; ++b) {
                    const uint32_t in_pkt = pos % PK;
                    if (in_pkt == 0) {
                        cb_wait_front(cb_send, PK);
                        rp = get_read_ptr(cb_send);
                    }
                    noc_async_write(rp + in_pkt * TB, O.get_noc_addr(row * out_cols + col0 + b), TB);
                    ++pos;
                    if (pos % PK == 0 || pos == n) {
                        noc_async_writes_flushed();  // the tiles have left L1; the barrier is once per item
                        cb_pop_front(cb_send, PK);
                    }
                }
            },
            [&](uint32_t, uint32_t) {});
        noc_async_write_barrier();
    }
}
#endif
