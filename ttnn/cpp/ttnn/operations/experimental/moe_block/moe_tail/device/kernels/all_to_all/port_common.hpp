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
constexpr uint32_t num_links = get_named_compile_time_arg_val(moe_tail_named_args::kTailLinks);
constexpr uint32_t header_pages = moe_tail_all_to_all::kHeaderPages;
constexpr uint32_t packet_pages = pages_per_run + header_pages;
constexpr bool skip_padding = get_named_compile_time_arg_val(moe_tail_named_args::kSkipPadding) != 0;
// the output's and the staging CB's pages: bfloat16 tiles
constexpr uint32_t page_bytes = get_named_compile_time_arg_val(moe_tail_named_args::kPageBytes);
static_assert(page_bytes == moe_block_tiles::kBf16TileBytes, "the all-to-all moves bfloat16 tiles");

// The two ports walk the same packets. Each run contains consecutive pages
// of one DRAM bank, then the link advances to its next assigned bank.
struct BankRuns {
    const uint32_t block_tiles;
    const uint32_t link;
    uint32_t bank = link;
    uint32_t base = 0;

    FORCE_INLINE bool next(uint32_t& first_page, uint32_t& pages) {
        first_page = base + bank;
        if (bank >= num_dram_banks || first_page >= block_tiles) {
            return false;
        }
        const uint32_t left = (block_tiles - first_page + num_dram_banks - 1) / num_dram_banks;
        pages = left < pages_per_run ? left : pages_per_run;
        bank += num_links;
        if (bank >= num_dram_banks) {
            bank = link;
            base += pages_per_run * num_dram_banks;
        }
        return true;
    }
};
