// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Shared by the all-to-all port kernels (port_staging_reader, port_fabric_sender): their named compile-time args
// (moe_tail_named_args, tail_named_args.hpp; the kernel's tensor accessor is its positional compile-time args from
// offset 0), the CB / semaphore ids they share with the workers, and the walk over a destination block's runs.

#pragma once

#include <cstdint>
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_tail/device/kernels/all_to_all/config.hpp"
#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/common/kernels/tile_bytes.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_tail/device/kernels/tail_named_args.hpp"

// a run: up to pages_per_run pages of one DRAM bank (the fabric's max payload / a tile)
constexpr uint32_t pages_per_run = get_named_compile_time_arg_val(moe_tail_named_args::kPagesPerRun);
constexpr uint32_t num_dram_banks = get_named_compile_time_arg_val(moe_tail_named_args::kNumDramBanks);
// Each link interleaves one subset of banks. Complete passes have a constant packet count.
constexpr uint32_t packets_per_destination =
    get_named_compile_time_arg_val(moe_tail_named_args::kPacketsPerDestination);
constexpr uint32_t packet_slots = get_named_compile_time_arg_val(moe_tail_named_args::kPacketSlots);
constexpr uint32_t num_links = get_named_compile_time_arg_val(moe_tail_named_args::kTailLinks);
constexpr uint32_t header_pages = 1;
constexpr uint32_t packet_pages = pages_per_run + header_pages;
constexpr bool skip_padding = get_named_compile_time_arg_val(moe_tail_named_args::kSkipPadding) != 0;
// the output's and the staging CB's pages: bfloat16 tiles
constexpr uint32_t page_bytes = get_named_compile_time_arg_val(moe_tail_named_args::kPageBytes);
static_assert(page_bytes == moe_block_tiles::kBf16TileBytes, "the all-to-all moves bfloat16 tiles");
// Visit each bank assigned to this link. Each packet contains up to pages_per_run
// tiles from a single bank, addressed by its first tile and count.
template <typename Callback>
FORCE_INLINE void for_each_run(uint32_t block_tiles, uint32_t link, uint32_t destination_index, Callback&& callback) {
    if constexpr (packets_per_destination > 0) {
        // Visit every bank on this link before starting its next packet. Rotate the initial
        // bank so adjacent destinations do not issue in lockstep at the receiver.
        constexpr uint32_t banks = num_dram_banks / num_links;
        for (uint32_t packet = 0; packet < packets_per_destination; ++packet) {
            const uint32_t bank = link + num_links * ((packet + destination_index) % banks);
            callback(bank + (packet / banks) * pages_per_run * num_dram_banks, pages_per_run);
        }
        return;
    }
    const uint32_t banks_used = block_tiles < num_dram_banks ? block_tiles : num_dram_banks;
    const uint32_t my_offsets = banks_used > link ? (banks_used - link + num_links - 1) / num_links : 0;
    for (uint32_t i = 0; i < my_offsets; ++i) {
        const uint32_t index = (i + destination_index) % my_offsets;
        const uint32_t bank_offset = link + index * num_links;
        for (uint32_t run_first_page = bank_offset; run_first_page < block_tiles;
             run_first_page += pages_per_run * num_dram_banks) {
            const uint32_t pages_left = (block_tiles - run_first_page + num_dram_banks - 1) / num_dram_banks;
            callback(run_first_page, pages_left < pages_per_run ? pages_left : pages_per_run);
        }
    }
}
