// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Fused TP all-reduce + residual add + RMSNorm of the batched DFlash lanes (dflash/batched.py _TPAllReduceResNorm),
// fabric sender: one RISC per (link, direction) on the link's sender core (BRISC: forward, NCRISC: backward).
//
// Every resnorm core (x, y) of this device packs its BF8 partial (the NB tiles of row tile y, column tiles x NB ..
// x NB + NB - 1; cb_snd, same L1 address on every core of the CB) and increments program semaphore SEM_READY on its
// link's sender core (core i = y GX + x goes to link i % links). Once all N_CORES cores of this link are ready, this
// RISC copies each core's partial (NOC reads, TP tiles per packet, two staging buffers) into fabric packets addressed to
// the same core on the destination devices, into receive slot `slot` of the receive buffer (runtime arg dst_base =
// buffer address + slot NB 1088):
//   forward (IS_FWD): a multicast over HOPS = 2 chips (ring position d -> d + 1, d + 2), slot d % 2;
//   backward:         one chip (d -> d - 1), slot 2.
// So each receiver gets its 3 peers' partials in 3 distinct slots (sources d - 1, d - 2 in slots (d - 1) % 2, (d - 2) % 2,
// source d + 1 in slot 2). A core's packets all travel on this RISC's route (in order); only its last packet carries
// the fused atomic increment of the receive semaphore (global semaphore, same core): one increment per (source device,
// receiver core), 3 per receiver core per boundary.
//
// compile-time args: [NB, TP (tiles per packet), HOPS, SEM_READY, N_CORES, cb_snd, cb_stg (2 TP tiles), IS_FWD]
// runtime args: [dst_base, recv_sem_addr, (ARRN_MIRROR: dst_base_mirror), noc (x << 8 | y) of this link's N_CORES cores
//                (2 per word), <fabric connection manager args: forward-only or backward-only>]
// defines (DFLASH_ARRN_HOPS / DFLASH_ARRN_DIAG; both absent by default):
//   ARRN_MIRROR 1 / 2: the link's q-th core (q odd / every q) is mirrored: 3 - HOPS hops into dst_base_mirror (forward
//     1 hop into slot 2, backward 2 hops into slot d % 2), so both directions of the link carry the same load;
//   ARRN_NO_AR: send nothing (diagnostic: the resnorm alone).

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"

void kernel_main() {
    constexpr uint32_t NB = get_compile_time_arg_val(0);
    constexpr uint32_t TP = get_compile_time_arg_val(1);
    constexpr uint32_t HOPS = get_compile_time_arg_val(2);
    constexpr uint32_t SEM_READY = get_compile_time_arg_val(3);
    constexpr uint32_t N_CORES = get_compile_time_arg_val(4);
    constexpr uint32_t cb_snd = get_compile_time_arg_val(5);
    constexpr uint32_t cb_stg = get_compile_time_arg_val(6);
    constexpr uint32_t IS_FWD = get_compile_time_arg_val(7);
    constexpr uint32_t tile8 = 1088;
    constexpr uint32_t CH = (NB + TP - 1) / TP;  // packets per core
    constexpr uint32_t total = N_CORES * CH;
    static_assert(N_CORES > 0 && TP > 0 && HOPS > 0, "arrn sender: empty plan");

#ifdef ARRN_NO_AR
    return;
#endif
    const uint32_t dst_base = get_arg_val<uint32_t>(0);
    const uint32_t sem_addr = get_arg_val<uint32_t>(1);
#ifdef ARRN_MIRROR
    const uint32_t dst_base_m = get_arg_val<uint32_t>(2);
    constexpr uint32_t noc_arg = 3;
    auto mirrored = [](uint32_t q) -> bool { return ARRN_MIRROR == 2 || (ARRN_MIRROR == 1 && (q & 1)); };
#else
    constexpr uint32_t noc_arg = 2;
#endif
    size_t arg_idx = noc_arg + (N_CORES + 1) / 2;
    auto fabric = FabricConnectionManager::build_from_args<
        FabricConnectionManager::BuildFromArgsMode::BUILD_AND_OPEN_CONNECTION_START_ONLY>(arg_idx);

    PacketHeaderPool::reset();
    volatile PACKET_HEADER_TYPE* hdr[2] = {PacketHeaderPool::allocate_header(), PacketHeaderPool::allocate_header()};
    const uint32_t src_base = get_read_ptr(cb_snd);  // (fresh CB: the resnorm cores' cb_snd address)
    const uint32_t stg = get_write_ptr(cb_stg);      // two staging buffers of TP tiles

    auto core_xy = [](uint32_t q) -> uint32_t {
        return (get_arg_val<uint32_t>(noc_arg + q / 2) >> (16 * (q % 2))) & 0xFFFF;
    };
    // packet n: core n / CH, tiles t0 .. t0 + nt - 1 of its partial
    auto read = [&](uint32_t n, uint32_t buf) {
        const uint32_t q = n / CH, c = n % CH, t0 = c * TP, nt = (t0 + TP <= NB) ? TP : NB - t0;
        const uint32_t w = core_xy(q);
        noc_async_read(get_noc_addr((w >> 8) & 0xFF, w & 0xFF, src_base + t0 * tile8), buf, nt * tile8);
    };

    fabric.open_finish();
    // every resnorm core of this link has packed its partial
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_READY)), N_CORES);

    read(0, stg);
    noc_async_read_barrier();
    for (uint32_t n = 0; n < total; ++n) {
        const uint32_t b = n & 1;
        if (n + 1 < total) {
            noc_async_writes_flushed();  // (send n - 1, out of the other staging buffer and header, has left L1)
            read(n + 1, stg + (b ^ 1) * TP * tile8);
        }
        const uint32_t q = n / CH, c = n % CH, t0 = c * TP, nt = (t0 + TP <= NB) ? TP : NB - t0;
        const uint32_t w = core_xy(q), x = (w >> 8) & 0xFF, y = w & 0xFF;
#ifdef ARRN_MIRROR
        const bool mir = mirrored(q);
        const uint64_t dst = safe_get_noc_addr(x, y, (mir ? dst_base_m : dst_base) + t0 * tile8, 0);
        const uint8_t hops = static_cast<uint8_t>(mir ? 3 - HOPS : HOPS);
#else
        const uint64_t dst = safe_get_noc_addr(x, y, dst_base + t0 * tile8, 0);
        constexpr uint8_t hops = static_cast<uint8_t>(HOPS);
#endif
        volatile PACKET_HEADER_TYPE* h = hdr[b];
        h->to_chip_multicast(tt::tt_fabric::MulticastRoutingCommandHeader{1, hops});
        if (c + 1 == CH) {  // the core's last packet: + its receive-semaphore increment
            h->to_noc_fused_unicast_write_atomic_inc(
                tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{dst, safe_get_noc_addr(x, y, sem_addr, 0), 1, true},
                nt * tile8);
        } else {
            h->to_noc_unicast_write(tt::tt_fabric::NocUnicastCommandHeader{dst}, nt * tile8);
        }
        auto send = [&](tt::tt_fabric::WorkerToFabricEdmSender& conn) {
            conn.wait_for_empty_write_slot();
            conn.send_payload_without_header_non_blocking_from_address(stg + b * TP * tile8, nt * tile8);
            conn.send_payload_flush_non_blocking_from_address((uint32_t)h, sizeof(PACKET_HEADER_TYPE));
        };
        if constexpr (IS_FWD) {
            send(fabric.get_forward_connection());
        } else {
            send(fabric.get_backward_connection());
        }
        noc_async_read_barrier();  // (packet n + 1's tiles in the other staging buffer)
    }
    fabric.close();
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
