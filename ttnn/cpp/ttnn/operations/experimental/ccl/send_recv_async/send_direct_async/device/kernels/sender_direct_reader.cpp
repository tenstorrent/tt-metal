// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// send_async's sender_reader, plus a bank-grouped order for interleaved tensors: with bank_stride = the number of
// banks, CB entry i holds pages first, first + bank_stride, ... (first = the i-th page of a bank_stride-wide group),
// which sit back to back in one bank, so the writer sends the whole entry as one fabric packet.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/tensor_accessor.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb0_id = get_compile_time_arg_val(0);
constexpr uint32_t input_page_size = get_compile_time_arg_val(1);
constexpr uint32_t socket_page_size = get_compile_time_arg_val(2);
constexpr uint32_t num_pages_per_packet = get_compile_time_arg_val(3);
constexpr uint32_t num_whole_packets_per_page = get_compile_time_arg_val(4);
constexpr uint32_t partial_packet_size = get_compile_time_arg_val(5);
constexpr uint32_t whole_packet_size = get_compile_time_arg_val(6);
constexpr uint32_t bank_stride = get_compile_time_arg_val(7);  // 0: sequential pages
constexpr uint32_t input_args_cta_idx = 8;
constexpr uint32_t READ_BATCH = 4;  // = the factory's kReadBatch
constexpr uint32_t input_args_crta_idx = 0;

void kernel_main() {
    uint32_t input_base_addr = get_arg_val<uint32_t>(0);
    uint32_t num_pages = get_arg_val<uint32_t>(1);
    uint32_t page_start_offset = get_arg_val<uint32_t>(2);
    uint32_t num_whole_packets = get_arg_val<uint32_t>(3);
    uint32_t num_pages_remainder = get_arg_val<uint32_t>(4);

    auto input_addr_gen_args = TensorAccessorArgs<input_args_cta_idx, input_args_crta_idx>();
    auto input_addr_gen = TensorAccessor(input_addr_gen_args, input_base_addr);

    Noc noc_obj;
    CircularBuffer cb0(cb0_id);

    if constexpr (num_pages_per_packet > 0) {
        uint32_t page_index = page_start_offset;
        // READ_BATCH packets per read barrier (the CB holds two batches): one barrier per packet left the sender
        // latency-bound at ~2.8 GB/s per core on DRAM tensors
        for (uint32_t i0 = 0; i0 < num_whole_packets; i0 += READ_BATCH) {
            const uint32_t nb = num_whole_packets - i0 < READ_BATCH ? num_whole_packets - i0 : READ_BATCH;
            cb0.reserve_back(nb);
            const uint32_t batch_addr = cb0.get_write_ptr();
            for (uint32_t b = 0; b < nb; ++b) {
                const uint32_t i = i0 + b;
                uint32_t step = 1;
                if constexpr (bank_stride > 0) {
                    page_index = page_start_offset + (i / bank_stride) * (bank_stride * num_pages_per_packet) +
                                 (i % bank_stride);
                    step = bank_stride;
                }
                auto l1_write_addr = batch_addr + b * whole_packet_size;
                for (uint32_t j = 0; j < num_pages_per_packet; ++j) {
                    noc_obj.async_read(
                        input_addr_gen,
                        CoreLocalMem<uint8_t>(l1_write_addr),
                        input_page_size,
                        {.page_id = page_index},
                        {});
                    page_index += step;
                    l1_write_addr += socket_page_size;
                }
            }
            noc_obj.async_read_barrier();
            cb0.push_back(nb);
        }

        if (num_pages_remainder > 0) {  // never with bank_stride (the host only groups whole chunks)
            cb0.reserve_back(1);
            auto l1_write_addr = cb0.get_write_ptr();
            for (uint32_t j = 0; j < num_pages_remainder; ++j) {
                noc_obj.async_read(
                    input_addr_gen, CoreLocalMem<uint8_t>(l1_write_addr), input_page_size, {.page_id = page_index}, {});
                page_index++;
                l1_write_addr += socket_page_size;
            }
            noc_obj.async_read_barrier();
            cb0.push_back(1);
        }
    } else {
        uint32_t page_index = page_start_offset;
        for (uint32_t i = 0; i < num_pages; ++i) {
            auto noc_read_addr = input_addr_gen.get_noc_addr(page_index);
            for (uint32_t j = 0; j < num_whole_packets_per_page; ++j) {
                cb0.reserve_back(1);
                auto l1_write_addr = cb0.get_write_ptr();
                noc_async_read<whole_packet_size>(noc_read_addr, l1_write_addr, whole_packet_size);
                noc_read_addr += whole_packet_size;
                noc_obj.async_read_barrier();
                cb0.push_back(1);
            }
            if constexpr (partial_packet_size > 0) {
                cb0.reserve_back(1);
                auto l1_write_addr = cb0.get_write_ptr();
                noc_async_read<partial_packet_size>(noc_read_addr, l1_write_addr, partial_packet_size);
                noc_obj.async_read_barrier();
                cb0.push_back(1);
            }
            page_index++;
        }
    }
}
