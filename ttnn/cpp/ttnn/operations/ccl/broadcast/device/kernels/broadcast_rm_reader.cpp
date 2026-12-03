// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"
#include <cstdint>
#include <utility>

using address_t = uint32_t;

///////////////////////////////////////////////////
// COMPILE TIME ARGS
///////////////////////////////////////////////////

constexpr uint32_t page_size = get_arg(args::page_size);
constexpr uint32_t num_rows_per_packet = get_arg(args::num_rows_per_packet);
constexpr uint32_t num_packets_per_page = get_arg(args::num_packets_per_page);
constexpr uint32_t max_packet_size = get_arg(args::max_packet_size);
constexpr uint32_t is_sender = get_arg(args::is_sender);

/*
 * CCL Send will present various operating modes. Although there is only a single send kernel, it may (compile time)
 * dispatch implementations depending on those invocation parameters.
 */
void kernel_main() {
    ///////////////////////////////////////////////////
    // ARGS
    ///////////////////////////////////////////////////
    if (is_sender) {
        // Load the input tensor spec
        uint32_t row_id_start = get_arg(args::row_id_start);
        uint32_t row_id_end = get_arg(args::row_id_end);

        // Interleaved and sharded tensors both go through the TensorAccessor.
        auto tensor0_addrgen = TensorAccessor(tensor::src);

        Noc noc;
        DataflowBuffer dfb0(dfb::in0);

        uint32_t row_id = row_id_start;
        while (row_id < row_id_end) {
            dfb0.reserve_back(num_rows_per_packet);
            uint32_t l1_write_addr = dfb0.get_write_ptr();
            for (uint32_t i = 0; i < num_rows_per_packet && row_id < row_id_end; ++i) {
                uint32_t bytes_remaining = page_size;
                uint32_t offset = 0;
                for (uint32_t pkt = 0; pkt < num_packets_per_page && bytes_remaining > 0; ++pkt) {
                    uint32_t packet_size = std::min(max_packet_size, bytes_remaining);
                    noc.async_read(
                        tensor0_addrgen,
                        CoreLocalMem<uint8_t>(l1_write_addr + offset),
                        packet_size,
                        {.page_id = row_id, .offset_bytes = offset},
                        {});
                    offset += packet_size;
                    bytes_remaining -= packet_size;
                }
                l1_write_addr += page_size;
                row_id++;
            }
            noc.async_read_barrier();
            dfb0.push_back(num_rows_per_packet);
        }
    }
}
