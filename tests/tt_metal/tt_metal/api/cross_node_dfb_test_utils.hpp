// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "impl/buffers/buffer_impl.hpp"
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <utility>
#include <vector>

#include <tt-logger/tt-logger.hpp>
#include <tt-metalium/memory/buffer/buffer.hpp>

#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include <tt-metalium/vocabulary/hal_types.hpp>
#include <tt_stl/assert.hpp>
#include "impl/context/metal_context.hpp"
#include "impl/dataflow_buffer/cross_node_dfb.hpp"
#include "impl/program/program_impl.hpp"
#include "tt_metal/impl/dispatch/slow_dispatch.hpp"
#include "distributed/mesh_device_impl.hpp"

namespace tt::tt_metal::cross_node_dfb_test {

// Must match compile-time arg [5] in cross_node_dfb_sender.cpp.
enum class SenderDataPattern : uint32_t {
    MulticastCounter = 0,     // entry i: all bytes = (counter_base + i) & 0xFF
    StridedPerReceiver = 1,   // entry i, receiver r: all bytes = r & 0xFF
    PerReceiverConstant = 2,  // receiver r: all bytes = r & 0xFF (reused each entry)
};

inline uint32_t align_staging_size_bytes(uint32_t size_bytes) {
    const uint32_t alignment = MetalContext::instance().hal().get_alignment(HalMemType::L1);
    return (size_bytes + alignment - 1) & ~(alignment - 1);
}

// Allocate a HEIGHT_SHARDED L1 buffer matching CreateCrossNodeDFB's data-ring layout.
// Must use the same device passed to CreateCrossNodeDFB so L1 allocation is
// consistent with the runtime-allocated config buffer.
inline std::shared_ptr<Buffer> make_cross_node_data_buffer(
    distributed::MeshDevice& device,
    const CoreRangeSet& all_cores,
    uint32_t entry_size,
    uint32_t num_entries,
    BufferType buffer_type = BufferType::L1) {
    const uint32_t ring_size = entry_size * num_entries;
    const uint32_t num_cores = all_cores.num_cores();
    return BufferImpl::create(
        &device.impl(),
        ring_size * num_cores,
        ring_size,
        buffer_type,
        BufferShardingArgs(
            ShardSpecBuffer(all_cores, {1, 1}, ShardOrientation::ROW_MAJOR, {1, 1}, {num_cores, 1}),
            TensorMemoryLayout::HEIGHT_SHARDED));
}

inline uint32_t data_pattern_for_write_primitive(uint32_t write_primitive) {
    // 1 (write_strided) and 6 (write_strided_and_push_back) scatter strided staging.
    if (write_primitive == 1 || write_primitive == 6) {
        return static_cast<uint32_t>(SenderDataPattern::StridedPerReceiver);
    }
    if (write_primitive == 2 || write_primitive == 3) {
        return static_cast<uint32_t>(SenderDataPattern::PerReceiverConstant);
    }
    // 0 (per-entry broadcast), 4 (decoupled broadcast batch) and 5 (entry-major
    // per-receiver credit) use counter staging.
    return static_cast<uint32_t>(SenderDataPattern::MulticastCounter);
}

inline uint32_t sender_staging_size_bytes(
    uint32_t data_pattern,
    uint32_t entry_size,
    uint32_t num_entries,
    uint32_t num_receivers,
    uint32_t entry_size_resized = 0,
    uint32_t num_entries_after = 0) {
    uint32_t size = 0;
    switch (data_pattern) {
        case static_cast<uint32_t>(SenderDataPattern::MulticastCounter):
            size = num_entries * entry_size;
            if (num_entries_after > 0) {
                size += num_entries_after * entry_size_resized;
            }
            break;
        case static_cast<uint32_t>(SenderDataPattern::StridedPerReceiver):
            size = num_entries * num_receivers * entry_size;
            break;
        case static_cast<uint32_t>(SenderDataPattern::PerReceiverConstant): size = num_receivers * entry_size; break;
        default: break;
    }
    return size;
}

inline std::vector<uint8_t> build_sender_staging_bytes(
    uint32_t data_pattern,
    uint32_t entry_size,
    uint32_t num_entries,
    uint32_t num_receivers,
    uint32_t counter_base = 0,
    uint32_t entry_size_resized = 0,
    uint32_t num_entries_after = 0) {
    const uint32_t size = sender_staging_size_bytes(
        data_pattern, entry_size, num_entries, num_receivers, entry_size_resized, num_entries_after);
    std::vector<uint8_t> staging(size, 0);

    switch (data_pattern) {
        case static_cast<uint32_t>(SenderDataPattern::MulticastCounter):
            for (uint32_t i = 0; i < num_entries; ++i) {
                const uint8_t byte = static_cast<uint8_t>((counter_base + i) & 0xFF);
                std::fill(staging.begin() + i * entry_size, staging.begin() + (i + 1) * entry_size, byte);
            }
            if (num_entries_after > 0) {
                const uint32_t base_offset = num_entries * entry_size;
                for (uint32_t i = 0; i < num_entries_after; ++i) {
                    const uint8_t byte = static_cast<uint8_t>((counter_base + num_entries + i) & 0xFF);
                    std::fill(
                        staging.begin() + base_offset + i * entry_size_resized,
                        staging.begin() + base_offset + (i + 1) * entry_size_resized,
                        byte);
                }
            }
            break;
        case static_cast<uint32_t>(SenderDataPattern::StridedPerReceiver):
            for (uint32_t i = 0; i < num_entries; ++i) {
                for (uint32_t r = 0; r < num_receivers; ++r) {
                    const uint8_t byte = static_cast<uint8_t>(r & 0xFF);
                    const uint32_t offset = i * num_receivers * entry_size + r * entry_size;
                    std::fill(staging.begin() + offset, staging.begin() + offset + entry_size, byte);
                }
            }
            break;
        case static_cast<uint32_t>(SenderDataPattern::PerReceiverConstant):
            for (uint32_t r = 0; r < num_receivers; ++r) {
                const uint8_t byte = static_cast<uint8_t>(r & 0xFF);
                std::fill(staging.begin() + r * entry_size, staging.begin() + (r + 1) * entry_size, byte);
            }
            break;
        default: break;
    }
    return staging;
}

inline std::vector<uint8_t> expected_receiver_ring_bytes(
    uint32_t data_pattern,
    uint32_t entry_size,
    uint32_t num_entries,
    uint32_t receiver_idx,
    uint32_t num_receivers,
    uint32_t counter_base = 0,
    uint32_t entry_size_resized = 0,
    uint32_t num_entries_after = 0) {
    if (data_pattern == static_cast<uint32_t>(SenderDataPattern::PerReceiverConstant)) {
        std::vector<uint8_t> ring(num_entries * entry_size);
        const uint8_t byte = static_cast<uint8_t>(receiver_idx & 0xFF);
        for (uint32_t i = 0; i < num_entries; ++i) {
            std::fill(ring.begin() + i * entry_size, ring.begin() + (i + 1) * entry_size, byte);
        }
        return ring;
    }

    if (data_pattern == static_cast<uint32_t>(SenderDataPattern::StridedPerReceiver)) {
        const auto full = build_sender_staging_bytes(
            data_pattern, entry_size, num_entries, num_receivers, counter_base, entry_size_resized, num_entries_after);
        std::vector<uint8_t> ring(num_entries * entry_size);
        for (uint32_t i = 0; i < num_entries; ++i) {
            const uint32_t src_offset = i * num_receivers * entry_size + receiver_idx * entry_size;
            std::copy(full.begin() + src_offset, full.begin() + src_offset + entry_size, ring.begin() + i * entry_size);
        }
        return ring;
    }

    return build_sender_staging_bytes(
        data_pattern, entry_size, num_entries, num_receivers, counter_base, entry_size_resized, num_entries_after);
}

}  // namespace tt::tt_metal::cross_node_dfb_test
