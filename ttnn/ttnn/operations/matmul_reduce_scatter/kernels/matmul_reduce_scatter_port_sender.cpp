// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — port sender (BRISC, NoC1), the fabric half of send_piece (TRANSPORT).
//
// fence (once per call): one header-only atomic increment of the `ready` global semaphore of the neighbour's
//   opposite port (the port that sends into this chip), then — if this port sends anything — wait for the same word
//   from the neighbour and consume it. A neighbour running this call has finished its previous one, so its landing
//   slots and counters are free.
// send: mirrors the port reader's walk and batches: every page of cb_port_stage is one fabric packet written into the
//   same logical matmul core's landing slot on the neighbour (slot = the item's arrival ordinal there; the landing
//   CBs are scratch-backed, so the address is the same on every chip); a core's last packet carries the fused
//   increment of that core's arrival semaphore for this direction; an empty core gets an atomic-only packet.
//   Batches span cores (Refinement 3): up to `batch` packets are sent (one header each) before one flush and one
//   pop of all of them; the reader pushes one page per packet, so the sender waits page by page and never holds
//   more than `batch` pages (host: PORT_READ_DEPTH + STAGE_BATCH <= D_STAGE, so the reader can always reserve).
//   Grouped arrival signal (Refinement 3): a fused write + increment with flush makes the receiving router drain every
//   write of its channel before the increment; on every packet it halves the link rate. The served cores form fixed
//   groups of `flush_group` consecutive walk positions; only a group's leader (its last position) gets an increment
//   over the fabric -- fused and flushed on its last packet, or header-only and flushed when its extent is empty --
//   so it lands after every write of the group. The other members' packets are plain writes and they get no packet
//   at all: the leader's writer forwards one local increment to each of them when it lands the arrival (host twin:
//   _arrival_groups). flush_group = 1 is every core its own leader (the flushed fused packet per core).
//
// Raw-API note (op_design API mapping): WorkerToFabricEdmSender + packet headers, as fabric_ring_exchange's port and
// the matmul_reduce_scatter_prefill port sender.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "hostdev/fabric_edm_packet_header.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
#include "ttnn/ttnn/operations/matmul_reduce_scatter/kernels/matmul_reduce_scatter_common.hpp"

using namespace tt::tt_fabric;

namespace sender_rt {
enum : uint32_t {
    N_CORES,
    N_UNITS,
    LAND_BASE,   // landing slot 0 of this direction on the neighbour's matmul cores
    ARR_SEM,     // arrival global semaphore of this direction (matmul cores)
    READY_ADDR,  // ready global semaphore (port cores)
    SEND_READY,  // 1: tell the neighbour's opposite port this chip started the call
    READY_X,     // that port's virtual coords
    READY_Y,
    DST_CHIP_ID,
    DST_MESH_ID,
    COUNT
};
}

// One hop: 2D fabrics route by destination fabric node, 1D fabrics by hop count (ROUTING_MODE from the build).
inline void route_one_hop(volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr, uint16_t chip_id, uint16_t mesh_id) {
#if (defined(ROUTING_MODE) && ((ROUTING_MODE & ROUTING_MODE_2D) != 0)) || defined(EMULE_FABRIC_2D)
    (void)fabric_set_unicast_route(hdr, chip_id, mesh_id);
#else
    (void)chip_id;
    (void)mesh_id;
    (void)fabric_set_unicast_route<false>(
        reinterpret_cast<volatile tt_l1_ptr LowLatencyPacketHeader*>(hdr), static_cast<uint16_t>(1));
#endif
}

void kernel_main() {
    constexpr uint32_t C = get_compile_time_arg_val(0);
    constexpr uint32_t P_land = get_compile_time_arg_val(1);
    constexpr uint32_t D_land = get_compile_time_arg_val(2);
    constexpr uint32_t pkt_tiles = get_compile_time_arg_val(3);
    constexpr uint32_t D_stage = get_compile_time_arg_val(4);
    constexpr uint32_t lines_m = get_compile_time_arg_val(5);
    constexpr uint32_t lines_n = get_compile_time_arg_val(6);
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(7);
    constexpr uint32_t batch = get_compile_time_arg_val(8);        // packets per flush/pop; one header per packet
    constexpr uint32_t flush_group = get_compile_time_arg_val(9);  // completed cores per flushed increment
    constexpr bool PACK = get_compile_time_arg_val(10) != 0;         // packed packets (the port reader's pack walk)
    constexpr uint32_t pkt_bytes = pkt_tiles * tile_bytes;
    constexpr uint32_t cb_stage = mrs::cb::PORT_STAGE;
    static_assert(batch >= 1 && batch + 1 <= 8, "packet header pool: <= 8 headers here (batch + the increment's)");
    static_assert(flush_group >= 1, "flush group");
    constexpr uint32_t pieces_idx = 0;  // common args: the piece table only

    const uint32_t n_cores = get_arg_val<uint32_t>(sender_rt::N_CORES);
    const uint32_t n_units = get_arg_val<uint32_t>(sender_rt::N_UNITS);
    const uint32_t land_base = get_arg_val<uint32_t>(sender_rt::LAND_BASE);
    const uint32_t arr_sem = get_arg_val<uint32_t>(sender_rt::ARR_SEM);
    const uint32_t ready_addr = get_arg_val<uint32_t>(sender_rt::READY_ADDR);
    const bool send_ready = get_arg_val<uint32_t>(sender_rt::SEND_READY) != 0;
    const uint32_t ready_x = get_arg_val<uint32_t>(sender_rt::READY_X);
    const uint32_t ready_y = get_arg_val<uint32_t>(sender_rt::READY_Y);
    const uint16_t dst_chip = static_cast<uint16_t>(get_arg_val<uint32_t>(sender_rt::DST_CHIP_ID));
    const uint16_t dst_mesh = static_cast<uint16_t>(get_arg_val<uint32_t>(sender_rt::DST_MESH_ID));
    const uint32_t cores_idx = sender_rt::COUNT;
    const uint32_t units_idx = cores_idx + n_cores;
    size_t fabric_idx = units_idx + 2 * n_units;

    auto conn = WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(fabric_idx);
    volatile tt_l1_ptr PACKET_HEADER_TYPE* hdrs[batch];
    for (uint32_t h = 0; h < batch; ++h) {
        hdrs[h] = PacketHeaderPool::allocate_header();
        route_one_hop(hdrs[h], dst_chip, dst_mesh);
    }
    volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr_inc = PacketHeaderPool::allocate_header();  // header-only increments
    route_one_hop(hdr_inc, dst_chip, dst_mesh);
    conn.open();

    // ---- fence ----
    {
        MaybeDeviceZoneScope("ps_fence");  // connection open is before; ready to the neighbour + wait for its ready
        if (send_ready) {
            hdrs[0]->to_noc_unicast_atomic_inc(
                NocUnicastAtomicIncCommandHeader{get_noc_addr(ready_x, ready_y, ready_addr), 1, true});
            conn.wait_for_empty_write_slot();
            conn.send_payload_flush_blocking_from_address(
                reinterpret_cast<uint32_t>(hdrs[0]), sizeof(PACKET_HEADER_TYPE));
        }
        if (n_units > 0) {
            volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready_addr);
            noc_semaphore_wait_min(ready, 1);
            noc_semaphore_inc(get_noc_addr(ready_addr), 0u - 1u);
            noc_async_atomic_barrier();
        }
    }

    // ---- send ----
    const uint32_t stage_base = get_read_ptr(cb_stage);  // page 0 at launch
    uint32_t pos = 0, held = 0;                          // pages sent / sent but not popped
    auto release = [&]() {
        if (held > 0) {
            noc_async_writes_flushed();  // payloads and headers have left L1
            cb_pop_front(cb_stage, held);
            held = 0;
        }
    };
    // header-only flushed increment of one core's arrival semaphore: lands after every earlier write of the channel
    auto send_inc = [&](uint64_t ctr) {
        hdr_inc->to_noc_unicast_atomic_inc(NocUnicastAtomicIncCommandHeader{ctr, 1, true});
        conn.wait_for_empty_write_slot();
        conn.send_payload_flush_blocking_from_address(reinterpret_cast<uint32_t>(hdr_inc), sizeof(PACKET_HEADER_TYPE));
    };
    if constexpr (PACK) {
        // Pack walk (mrs::pack; the port reader stages the same pages): one packet per page, a scatter write to each
        // chunk's core (a plain write when it has one chunk). A group leader's flushed increment follows the packet
        // carrying its last tile (an empty leader's follows the packet closed before it).
        for (uint32_t u = 0; u < n_units; ++u) {
            const uint32_t w1 = get_arg_val<uint32_t>(units_idx + 2 * u + 1);
            const uint32_t ch = w1 & 0xFF, rot_m = (w1 >> 8) & 0xF, rot_n = (w1 >> 12) & 0xF;
            const uint32_t ord_down = w1 >> 16;
            const uint32_t slot = land_base + (ord_down % D_land) * P_land * tile_bytes;
            MaybeDeviceZoneScope("ps_unit");
            uint64_t addrs[mrs::pack::MAX_CHUNKS];
            uint16_t sizes[mrs::pack::MAX_CHUNKS];
            uint64_t pend[mrs::pack::MAX_CHUNKS];
            uint32_t fill = 0, nch = 0, npend = 0;
            auto close_pkt = [&]() {
                if (nch == 0) {
                    return;
                }
                if (held == batch) {
                    release();
                }
                {
                    MaybeDeviceZoneScope("ps_stage_wait");
                    cb_wait_front(cb_stage, held + 1);
                }
                volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr = hdrs[held];
                if (nch == 1) {
                    hdr->to_noc_unicast_write(NocUnicastCommandHeader{addrs[0]}, fill * tile_bytes);
                } else {
                    hdr->to_noc_unicast_scatter_write(
                        NocUnicastScatterCommandHeader(addrs, sizes, static_cast<uint8_t>(nch)), fill * tile_bytes);
                }
                {
                    MaybeDeviceZoneScope("ps_slot_wait");
                    conn.wait_for_empty_write_slot();
                }
                conn.send_current_slot_non_blocking(
                    stage_base + (pos % D_stage) * pkt_bytes, fill * tile_bytes, reinterpret_cast<uint32_t>(hdr));
                ++pos;
                ++held;
                for (uint32_t i = 0; i < npend; ++i) {
                    send_inc(pend[i]);
                }
                fill = nch = npend = 0;
            };
            for (uint32_t j = 0; j < n_cores; ++j) {
                const uint32_t cw = get_arg_val<uint32_t>(cores_idx + j);
                const uint32_t x = cw & 0xFF, y = (cw >> 8) & 0xFF;
                const uint32_t m_idx = (cw >> 16) & 0x1F, n_idx = (cw >> 21) & 0x1F, half = (cw >> 26) & 0x1;
                const uint32_t dims = get_common_arg_val<uint32_t>(pieces_idx + (half * C + ch) * 2);
                const uint32_t tiles = mrs::line_extent(dims & 0xFFFF, lines_m, m_idx, rot_m) *
                                       mrs::line_extent(dims >> 16, lines_n, n_idx, rot_n);
                const uint64_t ctr = get_noc_addr(x, y, arr_sem);
                const bool leader = (j % flush_group) == flush_group - 1 || j + 1 == n_cores;
                if (tiles == 0) {
                    if (leader) {
                        close_pkt();
                        send_inc(ctr);
                    }
                    continue;
                }
                for (uint32_t t0 = 0; t0 < tiles;) {
                    if (nch == mrs::pack::MAX_CHUNKS) {
                        close_pkt();
                    }
                    const uint32_t take = tiles - t0 < pkt_tiles - fill ? tiles - t0 : pkt_tiles - fill;
                    addrs[nch] = get_noc_addr(x, y, slot + t0 * tile_bytes);
                    sizes[nch] = static_cast<uint16_t>(take * tile_bytes);
                    ++nch;
                    fill += take;
                    t0 += take;
                    if (t0 == tiles && leader) {
                        pend[npend++] = ctr;
                    }
                    if (fill == pkt_tiles) {
                        close_pkt();
                    }
                }
            }
            close_pkt();
        }
    }
    for (uint32_t u = 0; u < (PACK ? 0 : n_units); ++u) {
        const uint32_t w1 = get_arg_val<uint32_t>(units_idx + 2 * u + 1);
        const uint32_t ch = w1 & 0xFF, rot_m = (w1 >> 8) & 0xF, rot_n = (w1 >> 12) & 0xF;  // | ordinal << 16
        const uint32_t ord_down = w1 >> 16;  // this item's arrival ordinal on the neighbour (direction d)
        const uint32_t slot = land_base + (ord_down % D_land) * P_land * tile_bytes;
        MaybeDeviceZoneScope("ps_unit");  // one unit: stage waits + fabric sends of every served core
        for (uint32_t j = 0; j < n_cores; ++j) {
            const uint32_t cw = get_arg_val<uint32_t>(cores_idx + j);
            const uint32_t x = cw & 0xFF, y = (cw >> 8) & 0xFF;
            const uint32_t m_idx = (cw >> 16) & 0x1F, n_idx = (cw >> 21) & 0x1F, half = (cw >> 26) & 0x1;
            const uint32_t dims = get_common_arg_val<uint32_t>(pieces_idx + (half * C + ch) * 2);
            const uint32_t tiles = mrs::line_extent(dims & 0xFFFF, lines_m, m_idx, rot_m) *
                                   mrs::line_extent(dims >> 16, lines_n, n_idx, rot_n);
            const uint32_t npk = (tiles + pkt_tiles - 1) / pkt_tiles;
            const uint64_t ctr = get_noc_addr(x, y, arr_sem);
            const bool leader = (j % flush_group) == flush_group - 1 || j + 1 == n_cores;
            if (npk == 0) {  // empty extent: a leader still signals its group (flushed: the members' writes first)
                if (leader) {
                    hdr_inc->to_noc_unicast_atomic_inc(NocUnicastAtomicIncCommandHeader{ctr, 1, true});
                    conn.wait_for_empty_write_slot();
                    conn.send_payload_flush_blocking_from_address(
                        reinterpret_cast<uint32_t>(hdr_inc), sizeof(PACKET_HEADER_TYPE));
                }
                continue;
            }
            for (uint32_t p = 0; p < npk; ++p) {
                if (held == batch) {
                    release();
                }
                cb_wait_front(cb_stage, held + 1);
                const uint32_t t0 = p * pkt_tiles;
                const uint32_t bytes = (tiles - t0 < pkt_tiles ? tiles - t0 : pkt_tiles) * tile_bytes;
                const uint64_t dst = get_noc_addr(x, y, slot + t0 * tile_bytes);
                volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr = hdrs[held];
                if (leader && p + 1 == npk) {
                    hdr->to_noc_fused_unicast_write_atomic_inc(
                        NocUnicastAtomicIncFusedCommandHeader{dst, ctr, 1, true}, bytes);
                } else {
                    hdr->to_noc_unicast_write(NocUnicastCommandHeader{dst}, bytes);
                }
                conn.wait_for_empty_write_slot();
                conn.send_current_slot_non_blocking(
                    stage_base + (pos % D_stage) * pkt_bytes, bytes, reinterpret_cast<uint32_t>(hdr));
                ++pos;
                ++held;
            }
        }
    }
    {
        MaybeDeviceZoneScope("ps_close");
        release();
        noc_async_writes_flushed();
        conn.close();
    }
}
