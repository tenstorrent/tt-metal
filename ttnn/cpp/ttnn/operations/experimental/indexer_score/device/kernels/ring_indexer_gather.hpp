// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
#include "ttnn/operations/transformer/sdpa/device/kernels/dataflow/metadata_scalar_read.hpp"
#include "indexer_score_runtime_args.hpp"

namespace indexer_gather {

namespace rt = indexer_common::gather;
constexpr uint32_t page_bytes = get_named_compile_time_arg_val("page_bytes");
constexpr uint32_t packet_pages = get_named_compile_time_arg_val("packet_pages");
constexpr uint32_t packet_bytes = packet_pages * page_bytes;
constexpr uint32_t shard_pages = get_named_compile_time_arg_val("shard_pages");
constexpr uint32_t hops = get_named_compile_time_arg_val("hops");
constexpr uint32_t banks = get_named_compile_time_arg_val("banks");
constexpr uint32_t batch = get_named_compile_time_arg_val("batch");
constexpr uint32_t links = get_named_compile_time_arg_val("links");
constexpr uint32_t rings = get_named_compile_time_arg_val("rings");
constexpr uint32_t packets_per_band = get_named_compile_time_arg_val("band_pages") / packet_pages;
constexpr auto scratch_args = TensorAccessorArgs<0>();
constexpr auto prefix_args = TensorAccessorArgs<scratch_args.next_compile_time_args_offset()>();

// Both RISCs walk the same packets. A packet is a contiguous run on one DRAM bank.
// A band stays on one ring so a single pair of port signals gates the entire score band.
struct Port {
    Noc noc;
    CircularBuffer cb{get_named_compile_time_arg_val("cb_data")};
    const uint32_t metadata = CircularBuffer(get_named_compile_time_arg_val("cb_meta")).get_write_ptr();
    const uint32_t id = get_arg_val<uint32_t>(0);
    const uint32_t arrived = get_common_arg_val<uint32_t>(rt::Arrived);
    const uint32_t valid_pages = prefix_pages();
    uint32_t cursor = 0;

    uint32_t prefix_pages() {
        if constexpr (get_named_compile_time_arg_val("prefix_metadata")) {
            constexpr uint32_t slab_rows = get_named_compile_time_arg_val("slab_rows");
            constexpr uint32_t slab_pages = get_named_compile_time_arg_val("slab_pages");
            const uint32_t start = trace_metadata::read_metadata_scalar_u32(
                noc, prefix_args, get_common_arg_val<uint32_t>(rt::Prefix), metadata);
            // Include this chunk and every complete or partial slab before it.
            return std::min(shard_pages, ((start + slab_rows - 1) / slab_rows + 1) * slab_pages);
        }
        return get_common_arg_val<uint32_t>(rt::ValidPages);
    }

    uint32_t scratch_base(uint32_t hop) const { return get_arg_val<uint32_t>(1 + hop) * shard_pages; }
    void wait_for(uint32_t hop) const {
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(arrived), hop);
    }

    // The last hop sends just half the banks in each direction. Even a partial band or
    // a port with no data participates in the arrival protocol. Only wait in the reader
    // if it will actually forward data, since the sender can reset an idle port early.
    template <bool Reader, class Transfer>
    FORCE_INLINE bool transfer(uint32_t hop, const Transfer& issue) {
        constexpr uint32_t row_pages = banks * packet_pages;
        static_assert(packets_per_band % banks == 0 && banks % (2 * links) == 0);
        const uint32_t end = valid_pages / row_pages * banks + std::min(banks, valid_pages % row_pages);
        const uint32_t ring = id / (2 * links);
        const uint32_t stride = hop + 1 == hops ? 2 * links : links;
        uint32_t packet = ring * packets_per_band + id % stride;
        if (packet >= end) {
            return false;
        }
        if constexpr (Reader) {
            if (hop > 0) {
                wait_for(hop);
            }
        }
        while (packet < end) {
            // Batches stop at a CB wrap or a shard boundary. The two RISCs must agree on both.
            const uint32_t capacity = std::min(batch, banks - cursor);
            if constexpr (Reader) {
                cb.reserve_back(capacity * packet_pages);
            }
            const uint32_t base = Reader ? cb.get_write_ptr() : cb.get_read_ptr();
            uint32_t count = 0;
            do {
                const uint32_t page = (packet / banks) * row_pages + packet % banks;
                const uint32_t pages = std::min(packet_pages, (valid_pages - page + banks - 1) / banks);
                packet += stride;
                if (packet % packets_per_band < stride) {
                    packet += (rings - 1) * packets_per_band;
                }
                if constexpr (!Reader) {
                    cb.wait_front((count + 1) * packet_pages);
                }
                issue(base + count * packet_bytes, page, pages, count, packet >= end);
                ++count;
            } while (count < capacity && packet < end);
            if constexpr (Reader) {
                noc.async_read_barrier();
                cb.push_back(count * packet_pages);
            } else {
                noc.async_writes_flushed();
                cb.pop_front(count * packet_pages);
            }
            cursor = (cursor + count) % banks;
        }
        return true;
    }
};

}  // namespace indexer_gather
