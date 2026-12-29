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

constexpr uint32_t packet_size_in_pages = get_arg(args::packet_size_in_pages);
constexpr uint32_t tensor0_page_size = get_arg(args::tensor0_page_size);
constexpr bool is_sender = get_arg(args::is_sender);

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
        uint32_t tile_id_start = get_arg(args::tile_id_start);
        uint32_t tile_id_end = get_arg(args::tile_id_end);

        // Interleaved and sharded tensors both go through the TensorAccessor.
        auto tensor0_addrgen = TensorAccessor(tensor::src);

        Noc noc;
        DataflowBuffer dfb0(dfb::in0);

        uint32_t tile_id = tile_id_start;
        while (tile_id < tile_id_end) {
            dfb0.reserve_back(packet_size_in_pages);
            const uint32_t l1_write_addr_base = dfb0.get_write_ptr();
            uint32_t l1_write_addr = l1_write_addr_base;

            uint32_t num_pages_to_read = std::min(tile_id_end - tile_id, packet_size_in_pages);
            for (uint32_t j = 0; j < num_pages_to_read; j++) {
                noc.async_read(
                    tensor0_addrgen, CoreLocalMem<uint8_t>(l1_write_addr), tensor0_page_size, {.page_id = tile_id}, {});
                l1_write_addr += tensor0_page_size;
                tile_id++;
            }

            noc.async_read_barrier();
            dfb0.push_back(packet_size_in_pages);
        }
    }
}
