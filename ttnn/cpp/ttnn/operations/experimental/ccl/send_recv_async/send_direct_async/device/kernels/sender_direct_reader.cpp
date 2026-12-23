// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
#include "api/tensor/tensor_accessor.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    constexpr uint32_t input_page_size = get_arg(args::input_page_size);
    constexpr uint32_t socket_page_size = get_arg(args::socket_page_size);
    constexpr uint32_t num_pages_per_packet = get_arg(args::num_pages_per_packet);
    constexpr uint32_t num_whole_packets_per_page = get_arg(args::num_whole_packets_per_page);
    constexpr uint32_t partial_packet_size = get_arg(args::partial_packet_size);
    constexpr uint32_t whole_packet_size = get_arg(args::whole_packet_size);
    constexpr uint32_t num_banks = get_arg(args::num_banks);
    constexpr bool enable_bank_packing = get_arg(args::enable_bank_packing);

    // This core's share of the tensor
    const uint32_t num_pages = get_arg(args::num_pages);
    const uint32_t page_start_offset = get_arg(args::page_start_offset);
    const uint32_t num_whole_packets = get_arg(args::num_whole_packets);
    const uint32_t num_pages_remainder = get_arg(args::num_pages_remainder);

    const auto input = TensorAccessor(tensor::input);

    Noc noc;
    DataflowBuffer data(dfb::data);

    uint32_t page_index = page_start_offset;
    if constexpr (enable_bank_packing) {
        // Pages whose indices differ by num_banks share a bank at consecutive slots, so they are
        // contiguous and one read can gather them. Each entry holds a super-block of
        // (num_banks * num_pages_per_packet) pages with bank b at region [b * bank_region_bytes]; one
        // read per bank is issued before a single barrier so they overlap across DRAM banks.
        constexpr uint32_t super_block_pages = num_banks * num_pages_per_packet;
        constexpr uint32_t bank_region_bytes = num_pages_per_packet * input_page_size;
        const uint32_t end_page = page_start_offset + num_pages;
        for (uint32_t sb_base = page_start_offset; sb_base < end_page; sb_base += super_block_pages) {
            data.reserve_back(1);
            for (uint32_t b = 0; b < num_banks; ++b) {
                const uint32_t head = sb_base + b;
                if (head >= end_page) {
                    break;  // remaining banks in this super-block have no pages
                }
                uint32_t count = 0;
                for (uint32_t pp = head; count < num_pages_per_packet && pp < end_page; pp += num_banks) {
                    ++count;
                }
                noc.async_read<NocOptions::DEFAULT, bank_region_bytes>(
                    input, data, count * input_page_size, {.page_id = head}, {.offset_bytes = b * bank_region_bytes});
            }
            noc.async_read_barrier();
            data.push_back(1);
        }
    }
    // TODO #24995: Instead of page by page transfers, we can transfer bank by bank
    // Small pages. We pack multiple pages into a single packet.
    else if constexpr (num_pages_per_packet > 0) {
        for (uint32_t i = 0; i < num_whole_packets; ++i) {
            data.reserve_back(1);
            for (uint32_t j = 0; j < num_pages_per_packet; ++j) {
                noc.async_read(
                    input, data, input_page_size, {.page_id = page_index}, {.offset_bytes = j * socket_page_size});
                page_index++;
            }
            noc.async_read_barrier();
            data.push_back(1);
        }

        if (num_pages_remainder > 0) {
            data.reserve_back(1);
            for (uint32_t j = 0; j < num_pages_remainder; ++j) {
                noc.async_read(
                    input, data, input_page_size, {.page_id = page_index}, {.offset_bytes = j * socket_page_size});
                page_index++;
            }
            noc.async_read_barrier();
            data.push_back(1);
        }

    }
    // Large pages. We pack page chunks into a single packet.
    else {
        // TODO #24995: Could read whole page into scratch, then copy locally
        for (uint32_t i = 0; i < num_pages; ++i) {
            uint32_t page_offset = 0;
            for (uint32_t j = 0; j < num_whole_packets_per_page; ++j) {
                data.reserve_back(1);
                noc.async_read<NocOptions::DEFAULT, whole_packet_size>(
                    input, data, whole_packet_size, {.page_id = page_index, .offset_bytes = page_offset}, {});
                page_offset += whole_packet_size;
                noc.async_read_barrier();
                data.push_back(1);
            }
            if constexpr (partial_packet_size > 0) {
                data.reserve_back(1);
                noc.async_read<NocOptions::DEFAULT, partial_packet_size>(
                    input, data, partial_packet_size, {.page_id = page_index, .offset_bytes = page_offset}, {});
                noc.async_read_barrier();
                data.push_back(1);
            }
            page_index++;
        }
    }
}
