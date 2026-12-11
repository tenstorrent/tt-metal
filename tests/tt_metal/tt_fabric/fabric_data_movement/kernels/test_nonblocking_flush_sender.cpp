// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"

constexpr uint32_t VC_ID = get_compile_time_arg_val(0);
constexpr uint32_t TEST_MODE = get_compile_time_arg_val(1);  // 0=ordering, 1=vc2_dram_hog, 2=vc0_measure

constexpr uint32_t MODE_ORDERING_STRESS = 0;
constexpr uint32_t MODE_VC2_DRAM_HOG = 1;
constexpr uint32_t MODE_VC0_MEASURE = 2;

using SenderT =
    std::conditional_t<VC_ID == 2, tt::tt_fabric::WorkerToFabricEdmSenderVC2, tt::tt_fabric::WorkerToFabricEdmSender>;

FORCE_INLINE uint32_t make_stamp(uint32_t round, uint32_t page) { return (round << 16) | (page + 1u); }

void kernel_main() {
    size_t arg_idx = 0;
    const uint32_t dst_chip_id = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t dst_mesh_id = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t src_l1_addr = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t page_bytes = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t pages_per_round = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t num_rounds = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t use_flush = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t use_fused = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t dst_data_noc_x = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t dst_data_noc_y = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t dst_data_base_addr = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t dst_sem_noc_x = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t dst_sem_noc_y = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t dst_sem_addr = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t sync_l1_addr = get_arg_val<uint32_t>(arg_idx++);  // [0]=hog_ready, [1]=done, [2..3]=cycles64

    auto sender = SenderT::build_from_args<ProgrammableCoreType::TENSIX>(arg_idx);
    sender.open();

    PacketHeaderPool::reset();
    auto* pkt_hdr = PacketHeaderPool::allocate_header();
    tt::tt_fabric::fabric_set_unicast_route(
        pkt_hdr, static_cast<uint16_t>(dst_chip_id), static_cast<uint16_t>(dst_mesh_id));

    const uint64_t sem_noc_addr = get_noc_addr(dst_sem_noc_x, dst_sem_noc_y, dst_sem_addr);
    auto* sync_words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sync_l1_addr);
    auto* src_words = reinterpret_cast<tt_l1_ptr uint32_t*>(src_l1_addr);

    if constexpr (TEST_MODE == MODE_ORDERING_STRESS) {
        const uint32_t last_word_idx = (page_bytes / sizeof(uint32_t)) - 1;
        for (uint32_t r = 1; r <= num_rounds; ++r) {
            const uint32_t round_base = dst_data_base_addr + (r - 1) * pages_per_round * page_bytes;
            for (uint32_t p = 0; p < pages_per_round; ++p) {
                const uint32_t stamp = make_stamp(r, p);
                // Stamp distinct L1 source buffers (one per page in flight) so earlier NIU reads never race.
                const uint32_t l1_page_addr = src_l1_addr + (p & 3u) * page_bytes;
                auto* l1_page = reinterpret_cast<tt_l1_ptr uint32_t*>(l1_page_addr);
                l1_page[0] = stamp;
                l1_page[last_word_idx] = stamp;
                const uint64_t dram_noc_addr =
                    get_noc_addr(dst_data_noc_x, dst_data_noc_y, round_base + p * page_bytes);
                const bool is_last = (p + 1 == pages_per_round);
                if (is_last && use_fused != 0) {
                    pkt_hdr->to_noc_fused_unicast_write_atomic_inc(
                        tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{
                            dram_noc_addr, sem_noc_addr, 1u, use_flush != 0},
                        page_bytes);
                } else {
                    pkt_hdr->to_noc_unicast_write(tt::tt_fabric::NocUnicastCommandHeader{dram_noc_addr}, page_bytes);
                }
                sender.wait_for_empty_write_slot();
                sender.send_payload_without_header_non_blocking_from_address(l1_page_addr, page_bytes);
                sender.send_payload_flush_blocking_from_address(
                    reinterpret_cast<uint32_t>(pkt_hdr), sizeof(PACKET_HEADER_TYPE));
            }
            if (use_fused == 0) {
                pkt_hdr->to_noc_unicast_atomic_inc(
                    tt::tt_fabric::NocUnicastAtomicIncCommandHeader{sem_noc_addr, 1u, use_flush != 0});
                sender.wait_for_empty_write_slot();
                sender.send_payload_flush_blocking_from_address(
                    reinterpret_cast<uint32_t>(pkt_hdr), sizeof(PACKET_HEADER_TYPE));
            }
        }
    } else if constexpr (TEST_MODE == MODE_VC2_DRAM_HOG) {
        src_words[0] = 0xCAFEBABEu;
        const uint32_t vc0_sync_noc_x = get_arg_val<uint32_t>(arg_idx++);
        const uint32_t vc0_sync_noc_y = get_arg_val<uint32_t>(arg_idx++);
        const uint64_t sync_noc_addr = get_noc_addr(vc0_sync_noc_x, vc0_sync_noc_y, sync_l1_addr);
        // Signal ready to local VC0 measurer once VC2 connection is open.
        noc_semaphore_inc(sync_noc_addr, 1u);
        noc_async_atomic_barrier();

        uint32_t slot = 0;
        while (sync_words[1] == 0) {
            invalidate_l1_cache();
            const uint64_t dram_noc_addr =
                get_noc_addr(dst_data_noc_x, dst_data_noc_y, dst_data_base_addr + (slot & 63u) * page_bytes);
            pkt_hdr->to_noc_fused_unicast_write_atomic_inc(
                tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{
                    dram_noc_addr, sem_noc_addr, 1u, use_flush != 0},
                page_bytes);
            sender.wait_for_empty_write_slot();
            sender.send_payload_without_header_non_blocking_from_address(src_l1_addr, page_bytes);
            sender.send_payload_flush_blocking_from_address(
                reinterpret_cast<uint32_t>(pkt_hdr), sizeof(PACKET_HEADER_TYPE));
            ++slot;
        }
        sync_words[4] = slot;  // record total VC2 packets sent while VC0 ran
    } else if constexpr (TEST_MODE == MODE_VC0_MEASURE) {
        src_words[0] = 0x12345678u;
        // Wait for optional VC2 hog (pages_per_round == 1 means wait for sync_words[0] != 0).
        if (pages_per_round != 0) {
            while (sync_words[0] == 0) {
                invalidate_l1_cache();
            }
        }
        const uint32_t flush_every =
            use_fused;  // 0 = plain writes + 1 final flushed atomic; K>0 (pow2) = flush every K pkts
        const uint32_t flush_mask = flush_every - 1u;
        // Pre-build plain and fused headers outside the timed loop and inject non-blockingly (matching test_tt_fabric
        // benchmark_mode) so VC0 saturates the router instead of being worker-injection bound.
        auto* plain_hdr = pkt_hdr;
        auto* fused_hdr = PacketHeaderPool::allocate_header();
        tt::tt_fabric::fabric_set_unicast_route(
            fused_hdr, static_cast<uint16_t>(dst_chip_id), static_cast<uint16_t>(dst_mesh_id));
        const uint64_t dst_l1_noc = get_noc_addr(dst_data_noc_x, dst_data_noc_y, dst_data_base_addr);
        plain_hdr->to_noc_unicast_write(tt::tt_fabric::NocUnicastCommandHeader{dst_l1_noc}, page_bytes);
        fused_hdr->to_noc_fused_unicast_write_atomic_inc(
            tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{dst_l1_noc, sem_noc_addr, 1u, use_flush != 0},
            page_bytes);
        const uint32_t plain_hdr_addr = reinterpret_cast<uint32_t>(plain_hdr);
        const uint32_t fused_hdr_addr = reinterpret_cast<uint32_t>(fused_hdr);

        const uint64_t start_ts = get_timestamp();
        for (uint32_t i = 0; i < num_rounds; ++i) {
            const uint32_t hdr_addr =
                (flush_every != 0 && (((i + 1u) & flush_mask) == 0)) ? fused_hdr_addr : plain_hdr_addr;
            sender.wait_for_empty_write_slot();
            sender.send_payload_without_header_non_blocking_from_address(src_l1_addr, page_bytes);
            sender.send_payload_flush_non_blocking_from_address(hdr_addr, sizeof(PACKET_HEADER_TYPE));
        }
        // Final flushed atomic guarantees all num_rounds packets have landed on [0,1] before stopping timer.
        if (flush_every == 0) {
            auto* final_hdr = PacketHeaderPool::allocate_header();
            tt::tt_fabric::fabric_set_unicast_route(
                final_hdr, static_cast<uint16_t>(dst_chip_id), static_cast<uint16_t>(dst_mesh_id));
            final_hdr->to_noc_unicast_atomic_inc(
                tt::tt_fabric::NocUnicastAtomicIncCommandHeader{sem_noc_addr, 1u, true});
            sender.wait_for_empty_write_slot();
            sender.send_payload_flush_blocking_from_address(
                reinterpret_cast<uint32_t>(final_hdr), sizeof(PACKET_HEADER_TYPE));
        } else {
            noc_async_writes_flushed();
        }
        const uint64_t elapsed = get_timestamp() - start_ts;
        sync_words[2] = static_cast<uint32_t>(elapsed & 0xFFFFFFFFu);
        sync_words[3] = static_cast<uint32_t>(elapsed >> 32);
        // Signal VC2 hog (on another local core) to stop cleanly.
        if (pages_per_round != 0) {
            const uint32_t hog_noc_x = get_arg_val<uint32_t>(arg_idx++);
            const uint32_t hog_noc_y = get_arg_val<uint32_t>(arg_idx++);
            noc_semaphore_inc(get_noc_addr(hog_noc_x, hog_noc_y, sync_l1_addr + 4u), 1u);
            noc_async_atomic_barrier();
        }
    }

    sender.close();
}
