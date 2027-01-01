// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// The down weight blocks a down core reads, in order: where each comes from and where in the in1 ring it lands. Shared
// by the core's two data-movement kernels, one of which reads them in a call: the BRISC on NoC 1 (down_core_writer.cpp)
// or, with long expert loads, the NCRISC on NoC 0 (down_weight_reader.cpp). Each RISC reads on its own NoC only.
#pragma once
#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "expert_schedule.hpp"
#include "flat_options.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/common/kernels/moe_block_args.hpp"

struct DownWeightBlocks {
    static constexpr uint32_t cb = get_named_compile_time_arg_val("down_weight_cb");
    static constexpr uint32_t block_tiles = flat_options::down_block_tiles;
    static constexpr uint32_t block_bytes = block_tiles * get_named_compile_time_arg_val("weight_tile_bytes");
    static constexpr uint32_t blocks_per_expert = flat_options::down_blocks_per_expert;
    static constexpr uint32_t banks = flat_options::down_weight_banks;
    static constexpr bool reads_per_load = flat_options::down_weights_per_load;
    // Up to about ten row tiles a load the chip waits on DRAM, which two NoCs drain faster; past that on its math (30 us
    // a load against 3.2 us a row tile for Mistral 5 Flash, 44 against 4.5 for K3), and the reads would only slow the h
    // chains on NoC 1: they go to NoC 0.
    static constexpr uint32_t long_expert_row_tiles = 10;

    // The layout (defined at FlatRoutedExpertPlan::down_bank_pattern): block k is in bank pos_bank[j], j = k % banks
    // (entry j's bank in bits 4 j ..), (k / banks) x pos_count[j] + pos_rank[j] blocks past the core's region base there
    // - pos_count[j]: the pattern's entries naming that bank, pos_rank[j]: those before j
    uint32_t pos_bank[banks], pos_count[banks], pos_rank[banks];
    uint32_t run_address = 0, ring_base = 0, total = 0;
    bool on_noc1 = false;

    // args: the down weights' address, the core's bank pattern, the byte offset of its region base in its banks
    void init(uint32_t args, const ExpertSchedule& schedule) {
        const uint32_t pattern = moe_block_args::arg(args + 1);
        run_address = moe_block_args::arg(args) + moe_block_args::arg(args + 2);
        for (uint32_t j = 0; j < banks; ++j) {
            pos_bank[j] = (pattern >> (4 * j)) & 0xF;
            pos_count[j] = 0;
            pos_rank[j] = 0;
            for (uint32_t i = 0; i < banks; ++i) {
                const uint32_t b = (pattern >> (4 * i)) & 0xF;
                pos_count[j] += b == pos_bank[j];
                pos_rank[j] += (b == pos_bank[j] && i < j);
            }
        }
        ring_base = get_write_ptr(cb);  // (nothing pushed yet)
        total = (reads_per_load ? schedule.loads : schedule.entries) * blocks_per_expert;
        on_noc1 = schedule.total_sub_blocks * flat_options::row_tiles_per_sub_block <
                  long_expert_row_tiles * schedule.loads;
    }
    // With down_weights_per_load (a pinned schedule) a load's blocks are read once, into the load's ring region, and the
    // compute frees them after the load's last use; otherwise each entry's blocks are read in turn (a pinned expert's
    // chunks each read its blocks again), into the next ring slots.
    uint64_t source(const ExpertSchedule& schedule, uint32_t block) const {
        const uint32_t expert = reads_per_load ? schedule.load_expert[block / blocks_per_expert]
                                               : schedule.expert[block / blocks_per_expert];
        const uint32_t k = expert * blocks_per_expert + block % blocks_per_expert, j = k % banks;
        return get_noc_addr_from_bank_id<true>(
            pos_bank[j], run_address + ((k / banks) * pos_count[j] + pos_rank[j]) * block_bytes, noc_index);
    }
    uint32_t destination(const ExpertSchedule& schedule, uint32_t block, uint32_t in_batch) const {
        if constexpr (reads_per_load) {
            const uint32_t region = schedule.load_region[block / blocks_per_expert];
            return ring_base + (region * blocks_per_expert + block % blocks_per_expert) * block_bytes;
        } else {
            return get_write_ptr(cb) + in_batch * block_bytes;
        }
    }
};
