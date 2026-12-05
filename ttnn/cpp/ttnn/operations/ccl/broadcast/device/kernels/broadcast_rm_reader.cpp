// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include <cstdint>
#include <utility>

using address_t = uint32_t;

///////////////////////////////////////////////////
// COMPILE TIME ARGS
///////////////////////////////////////////////////

constexpr uint32_t cb0_id = get_compile_time_arg_val(0);
constexpr uint32_t page_size = get_compile_time_arg_val(1);
constexpr uint32_t num_rows_per_packet = get_compile_time_arg_val(3);
constexpr uint32_t num_packets_per_page = get_compile_time_arg_val(4);
constexpr uint32_t max_packet_size = get_compile_time_arg_val(5);
constexpr uint32_t is_sender = get_compile_time_arg_val(6);

/*
 * CCL Send will present various operating modes. Although there is only a single send kernel, it may (compile time)
 * dispatch implementations depending on those invocation parameters.
 */
void kernel_main() {
    ///////////////////////////////////////////////////
    // ARGS
    ///////////////////////////////////////////////////
    if (is_sender) {
        size_t arg_idx = 0;
        // Load the input tensor spec
        address_t tensor_address0 = get_arg_val<address_t>(arg_idx++);
        uint32_t row_id_start = get_arg_val<uint32_t>(arg_idx++);
        uint32_t row_id_end = get_arg_val<uint32_t>(arg_idx++);

        // Interleaved and sharded tensors both go through the TensorAccessor.
        constexpr auto tensor0_args = TensorAccessorArgs<7>();
        auto tensor0_addrgen = TensorAccessor(tensor0_args, tensor_address0);

        Noc noc;
        CircularBuffer cb0(cb0_id);

        uint32_t row_id = row_id_start;
        while (row_id < row_id_end) {
            cb0.reserve_back(num_rows_per_packet);
            uint32_t l1_write_addr = cb0.get_write_ptr();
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
            cb0.push_back(num_rows_per_packet);
        }
    }
}
