// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
// full_packets premise bench: one port core per link streams n_units x n_cores x 32 KB from its own L1 over the fabric
// into the neighbour's matmul cores' landing slots. SCHEME 0 = tiles (12288/12288/8192 per core, the op's),
// 1 = bytes (P/P/rest per core), 2 = full (stream cut at P, scatter 2 chunks at core boundaries).
// One flushed header-only atomic inc at the end of the stream to the peer port's counter. Headers ring NH, flushed
// every NH packets (the op's policy). Raw fabric API, as the op's port sender.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "hostdev/fabric_edm_packet_header.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"

using namespace tt::tt_fabric;

void kernel_main() {
    constexpr uint32_t SCHEME = get_compile_time_arg_val(0);
    constexpr uint32_t PIECE = get_compile_time_arg_val(1);
    constexpr uint32_t P = get_compile_time_arg_val(2);  // packet bytes (tiles: 12288; bytes/full: max payload)
    constexpr uint32_t NH = get_compile_time_arg_val(3);
    size_t a = 0;
    const uint32_t n_cores = get_arg_val<uint32_t>(a++);
    const uint32_t n_units = get_arg_val<uint32_t>(a++);
    const uint32_t src = get_arg_val<uint32_t>(a++);
    const uint32_t land = get_arg_val<uint32_t>(a++);
    const uint32_t ctr_addr = get_arg_val<uint32_t>(a++);
    const uint32_t peer_xy = get_arg_val<uint32_t>(a++);
    const uint16_t dst_mesh = static_cast<uint16_t>(get_arg_val<uint32_t>(a++));
    const uint16_t dst_chip = static_cast<uint16_t>(get_arg_val<uint32_t>(a++));
    const uint32_t cores_idx = a;
    a += n_cores;
    auto conn = WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(a);
    volatile tt_l1_ptr PACKET_HEADER_TYPE* hdrs[NH + 1];
    for (uint32_t h = 0; h <= NH; ++h) {
        hdrs[h] = PacketHeaderPool::allocate_header();
        (void)fabric_set_unicast_route(hdrs[h], dst_chip, dst_mesh);
    }
    conn.open();
    auto core_noc = [&](uint32_t j, uint32_t addr) -> uint64_t {
        const uint32_t cw = get_arg_val<uint32_t>(cores_idx + j);
        return get_noc_addr(cw & 0xFFFF, cw >> 16, addr);
    };
    uint32_t held = 0, h = 0;
    auto send = [&](volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr, uint32_t from, uint32_t bytes) {
        conn.wait_for_empty_write_slot();
        conn.send_current_slot_non_blocking(from, bytes, reinterpret_cast<uint32_t>(hdr));
        if (++held == NH) {
            noc_async_writes_flushed();
            held = 0;
        }
    };
    for (uint32_t u = 0; u < n_units; ++u) {
        const uint32_t slot = land + u * PIECE;
        if constexpr (SCHEME == 2) {
            const uint32_t total = n_cores * PIECE;
            for (uint32_t s = 0; s < total; s += P) {
                const uint32_t j = s / PIECE, off = s % PIECE;
                const uint32_t bytes = total - s < P ? total - s : P;
                volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr = hdrs[h];
                h = (h + 1 == NH) ? 0 : h + 1;
                if (off + bytes > PIECE) {
                    const uint16_t c0 = static_cast<uint16_t>(PIECE - off);
                    hdr->to_noc_unicast_scatter_write(
                        NocUnicastScatterCommandHeader({core_noc(j, slot + off), core_noc(j + 1, slot)}, {c0}), bytes);
                } else {
                    hdr->to_noc_unicast_write(NocUnicastCommandHeader{core_noc(j, slot + off)}, bytes);
                }
                send(hdr, src + off, bytes);  // the source holds the piece twice: any window is contiguous
            }
        } else {
            for (uint32_t j = 0; j < n_cores; ++j) {
                for (uint32_t off = 0; off < PIECE; off += P) {
                    const uint32_t bytes = PIECE - off < P ? PIECE - off : P;
                    volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr = hdrs[h];
                    h = (h + 1 == NH) ? 0 : h + 1;
                    hdr->to_noc_unicast_write(NocUnicastCommandHeader{core_noc(j, slot + off)}, bytes);
                    send(hdr, src + off, bytes);
                }
            }
        }
    }
    noc_async_writes_flushed();
    volatile tt_l1_ptr PACKET_HEADER_TYPE* hi = hdrs[NH];
    hi->to_noc_unicast_atomic_inc(
        NocUnicastAtomicIncCommandHeader{get_noc_addr(peer_xy & 0xFFFF, peer_xy >> 16, ctr_addr), 1, true});
    conn.wait_for_empty_write_slot();
    conn.send_payload_flush_blocking_from_address(reinterpret_cast<uint32_t>(hi), sizeof(PACKET_HEADER_TYPE));
    noc_async_writes_flushed();
    conn.close();
}
