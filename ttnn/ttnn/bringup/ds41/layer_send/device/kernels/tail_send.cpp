// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// DECODER_SKIP=replay128's tail send (layer_send kind TAIL; DS.4: moved verbatim from tt/tail_send.py's kernel string).
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "hostdev/fabric_edm_packet_header.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
using namespace tt::tt_fabric;

constexpr uint32_t PAGE = get_compile_time_arg_val(0);    // bytes a page (a tile)
constexpr uint32_t SEG = get_compile_time_arg_val(1);     // bytes a packet (whole 64 B lines)
constexpr uint32_t NSEG = get_compile_time_arg_val(2);    // packets a page
constexpr uint32_t FABRIC = get_compile_time_arg_val(3);  // 1: this core's pieces go over the fabric
constexpr auto i_args = TensorAccessorArgs<4>();
constexpr auto o_args = TensorAccessorArgs<i_args.next_compile_time_args_offset()>();

inline void route_to(volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr, uint16_t chip_id, uint16_t mesh_id) {
#if (defined(ROUTING_MODE) && ((ROUTING_MODE & ROUTING_MODE_2D) != 0))
    (void)fabric_set_unicast_route(hdr, chip_id, mesh_id);
#else
#error "the tail send needs a 2D fabric (agent rule 4)"
#endif
}

void kernel_main() {
    size_t a = 0;
    const uint32_t src = get_arg_val<uint32_t>(a++);
    const uint32_t dst = get_arg_val<uint32_t>(a++);
    const uint32_t sem = get_arg_val<uint32_t>(a++);  // the arrival counter (same address on every chip)
    const uint32_t px = get_arg_val<uint32_t>(a++);   // its core (NoC coordinates, the same on every chip)
    const uint32_t py = get_arg_val<uint32_t>(a++);
    const uint32_t expect = get_arg_val<uint32_t>(a++);  // pieces arriving on this chip (core (0, 0) only)
    const uint32_t nsend = get_arg_val<uint32_t>(a++);
    const size_t sends = a;  // nsend x (first source page, first destination page, pages, mesh id, chip id)
    a += 5 * nsend;
    const auto I = TensorAccessor(i_args, src, PAGE);
    const auto O = TensorAccessor(o_args, dst, PAGE);
    cb_reserve_back(0, 1);
    const uint32_t buf = (get_write_ptr(0) + 63) & ~63u;  // 64 B aligned, as the DRAM pages
    if constexpr (FABRIC) {
        auto conn = WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(a);
        volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr = PacketHeaderPool::allocate_header();
        conn.open();
        const uint64_t arrival = get_noc_addr(px, py, sem);
        for (uint32_t j = 0; j < nsend; ++j) {
            const uint32_t s0 = get_arg_val<uint32_t>(sends + 5 * j);
            const uint32_t d0 = get_arg_val<uint32_t>(sends + 5 * j + 1);
            const uint32_t np = get_arg_val<uint32_t>(sends + 5 * j + 2);
            const uint16_t mesh_id = static_cast<uint16_t>(get_arg_val<uint32_t>(sends + 5 * j + 3));
            const uint16_t chip_id = static_cast<uint16_t>(get_arg_val<uint32_t>(sends + 5 * j + 4));
            route_to(hdr, chip_id, mesh_id);
            const uint32_t total = np * NSEG;
            uint32_t k = 0;
            for (uint32_t p = 0; p < np; ++p) {
                for (uint32_t s = 0; s < NSEG; ++s) {
                    const uint32_t off = s * SEG;
                    const uint32_t bytes = (PAGE - off) < SEG ? (PAGE - off) : SEG;
                    noc_async_read(I.get_noc_addr(s0 + p, off), buf, bytes);
                    noc_async_read_barrier();
                    const uint64_t to = O.get_noc_addr(d0 + p, off);  // the receiver's buffer (same address)
                    if (++k == total) {
                        hdr->to_noc_fused_unicast_write_atomic_inc(
                            NocUnicastAtomicIncFusedCommandHeader{to, arrival, 1, true}, bytes);
                    } else {
                        hdr->to_noc_unicast_write(NocUnicastCommandHeader{to}, bytes);
                    }
                    conn.wait_for_empty_write_slot();
                    conn.send_current_slot_non_blocking(buf, bytes, reinterpret_cast<uint32_t>(hdr));
                    noc_async_writes_flushed();  // the payload and the header left L1 before they are rewritten
                }
            }
        }
        conn.close();
    } else {
        for (uint32_t j = 0; j < nsend; ++j) {  // local pieces: NoC copies on this chip
            const uint32_t s0 = get_arg_val<uint32_t>(sends + 5 * j);
            const uint32_t d0 = get_arg_val<uint32_t>(sends + 5 * j + 1);
            const uint32_t np = get_arg_val<uint32_t>(sends + 5 * j + 2);
            for (uint32_t p = 0; p < np; ++p) {
                noc_async_read(I.get_noc_addr(s0 + p, 0), buf, PAGE);
                noc_async_read_barrier();
                noc_async_write(buf, O.get_noc_addr(d0 + p, 0), PAGE);
                noc_async_write_barrier();
            }
        }
    }
    if (expect) {
        volatile tt_l1_ptr uint32_t* arrived = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem);
        noc_semaphore_wait_min(arrived, expect);
        noc_semaphore_inc(get_noc_addr(sem), 0u - expect);
        noc_async_atomic_barrier();
    }
}
