// SPDX-License-Identifier: Apache-2.0
// Post-attention hub F (NCRISC): the chip-to-chip half of both all-reduces.
// At start (after the hub RISC freed cb_a) it increments the peer F's global "ready" semaphore: the peer may
// then write into this chip's cb_a. For each round it waits until all NW workers have staged their partial rows
// in cb_x (sem_fg), waits for the peer's ready (once), and writes the staged rows into the peer's cb_a with fused
// write + increment of the peer's sem_rd. Both chips run identical programs, so CB and semaphore addresses match.
//
// Compile-time args: cb_x, cb_a, AR_BYTES, MAX_PAYLOAD, sem_fg, sem_rd, sem_go, NW, NROUNDS
// Runtime args: peer_mesh_id, peer_chip_id, ready_sem_addr (global), then fabric connection args
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"

constexpr uint32_t cb_x = get_compile_time_arg_val(0);
constexpr uint32_t cb_a = get_compile_time_arg_val(1);
constexpr uint32_t AR_BYTES = get_compile_time_arg_val(2);
constexpr uint32_t MAX_PAYLOAD = get_compile_time_arg_val(3);
constexpr uint32_t sem_fg_id = get_compile_time_arg_val(4);
constexpr uint32_t sem_rd_id = get_compile_time_arg_val(5);
constexpr uint32_t sem_go_id = get_compile_time_arg_val(6);
constexpr uint32_t NW = get_compile_time_arg_val(7);
constexpr uint32_t NROUNDS = get_compile_time_arg_val(8);
constexpr uint32_t cb_prof = get_compile_time_arg_val(9);
constexpr uint32_t sem_sf_id = get_compile_time_arg_val(10);
#ifdef P4_PROF
#define STAMP(i) prof[i] = get_timestamp_32b()
#else
#define STAMP(i)
#endif

void kernel_main() {
    size_t a = 0;
    const uint32_t peer_mesh = get_arg_val<uint32_t>(a++);
    const uint32_t peer_chip = get_arg_val<uint32_t>(a++);
    const uint32_t ready_addr = get_arg_val<uint32_t>(a++);
    const uint32_t mx0 = get_arg_val<uint32_t>(a++);
    const uint32_t my0 = get_arg_val<uint32_t>(a++);
    const uint32_t mx1 = get_arg_val<uint32_t>(a++);
    const uint32_t my1 = get_arg_val<uint32_t>(a++);
    const uint32_t n_rect = get_arg_val<uint32_t>(a++);
    auto conn = tt::tt_fabric::WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(a);
    conn.open();
    PacketHeaderPool::reset();
    volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr = PacketHeaderPool::allocate_header();
    tt::tt_fabric::fabric_set_unicast_route(hdr, (uint16_t)peer_chip);  // 1D low-latency header: route by device id
#ifdef P4_2LINK
    // second connection (link 1): odd packets of each all-reduce go there, with their own header
    auto conn1 = tt::tt_fabric::WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(a);
    conn1.open();
    volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr1 = PacketHeaderPool::allocate_header();
    tt::tt_fabric::fabric_set_unicast_route(hdr1, (uint16_t)peer_chip);
#endif

    const uint32_t me_x = my_x[0];
    const uint32_t me_y = my_y[0];
    const uint32_t x_base = get_write_ptr(cb_x);
    const uint32_t a_base = get_write_ptr(cb_a);
    const uint64_t peer_rd = safe_get_noc_addr(me_x, me_y, get_semaphore(sem_rd_id), 0);

#ifdef P4_PROF
    volatile tt_l1_ptr uint32_t* prof = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_prof));
#endif
    volatile tt_l1_ptr uint32_t* go = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_go_id));
    noc_semaphore_wait(go, 1);
    STAMP(8);
    hdr->to_noc_unicast_atomic_inc(
        tt::tt_fabric::NocUnicastAtomicIncCommandHeader{safe_get_noc_addr(me_x, me_y, ready_addr, 0), 1, true});
    conn.wait_for_empty_write_slot();
    conn.send_payload_flush_blocking_from_address((uint32_t)hdr, sizeof(PACKET_HEADER_TYPE));

    volatile tt_l1_ptr uint32_t* fg = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_fg_id));
    volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready_addr);
    for (uint32_t r = 0; r < NROUNDS; ++r) {
        noc_semaphore_wait_min(fg, (r + 1) * NW);
        STAMP(9 + 3 * r);
        if (r == 0) {
            noc_semaphore_wait_min(ready, 1);
            STAMP(10);
            // consume one ready (atomic: the peer's next program may already be adding the next one)
            noc_semaphore_inc(get_noc_addr(ready_addr), (uint32_t)-1);
            noc_async_atomic_barrier();
            STAMP(13);
        }
        const uint32_t src = x_base;  // staging reused by round 2 (workers wait for sem_sf)
        const uint32_t dst = a_base + r * AR_BYTES;
        uint32_t pkt = 0;
        for (uint32_t off = 0; off < AR_BYTES; off += MAX_PAYLOAD, ++pkt) {
            const uint32_t sz = (AR_BYTES - off) < MAX_PAYLOAD ? (AR_BYTES - off) : MAX_PAYLOAD;
#ifdef P4_2LINK
            if (pkt & 1) {
                hdr1->to_noc_fused_unicast_write_atomic_inc(
                    tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{
                        safe_get_noc_addr(me_x, me_y, dst + off, 0), peer_rd, 1, true},
                    sz);
                conn1.wait_for_empty_write_slot();
                conn1.send_payload_without_header_non_blocking_from_address(src + off, sz);
                conn1.send_payload_flush_blocking_from_address((uint32_t)hdr1, sizeof(PACKET_HEADER_TYPE));
                continue;
            }
#endif
            hdr->to_noc_fused_unicast_write_atomic_inc(
                tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{
                    safe_get_noc_addr(me_x, me_y, dst + off, 0), peer_rd, 1, true},
                sz);
            conn.wait_for_empty_write_slot();
            conn.send_payload_without_header_non_blocking_from_address(src + off, sz);
            conn.send_payload_flush_blocking_from_address((uint32_t)hdr, sizeof(PACKET_HEADER_TYPE));
        }
        STAMP(11 + 3 * r);
        if (r == 0 && NROUNDS > 1) {
            const uint32_t sf = get_semaphore(sem_sf_id);
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sf) = 1;
            const uint64_t mc = noc_index == 0 ? get_noc_multicast_addr(mx0, my0, mx1, my1, sf)
                                               : get_noc_multicast_addr(mx1, my1, mx0, my0, sf);
            noc_semaphore_set_multicast(sf, mc, n_rect);
            noc_async_write_barrier();
        }
    }
    conn.close();
#ifdef P4_2LINK
    conn1.close();
#endif
    noc_async_full_barrier();
#ifdef P4_PROF
    prof[63] = 0xabcd1234u;
#endif
}
