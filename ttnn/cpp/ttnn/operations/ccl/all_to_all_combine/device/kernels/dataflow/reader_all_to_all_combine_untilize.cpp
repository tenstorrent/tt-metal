// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <stdint.h>
#include <algorithm>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/tensor/noc_traits.h"
#include "ttnn/operations/ccl/all_to_all_combine/device/kernels/dataflow/combine_untilize_units.hpp"

namespace detail {

// Slot value in the expert lookup table for experts that do not live on this device.
constexpr uint8_t NOT_LOCAL = 0xFF;

// Reads pages [first, last) of a DRAM-interleaved tensor into L1 with one read per bank: page q lives in bank
// q % NumBanks right after page q - NumBanks, so the pages first + r, first + r + NumBanks, ... are one contiguous
// range. Page q lands at l1_addr + page_l1_offset(q - first).
template <uint32_t NumBanks, uint32_t AlignedPageSizeBytes, uint32_t MaxPagesPerBank>
struct BankedPages {
    static constexpr uint32_t page_l1_offset(const uint32_t rel_page) {
        return ((rel_page % NumBanks) * MaxPagesPerBank + rel_page / NumBanks) * AlignedPageSizeBytes;
    }

    template <typename AddrGen>
    static void read(const AddrGen& addrgen, const uint32_t l1_addr, const uint32_t first, const uint32_t last) {
        for (uint32_t r = 0; r < NumBanks && first + r < last; ++r) {
            const uint32_t num_pages = (last - 1 - (first + r)) / NumBanks + 1;
            noc_async_read(
                addrgen.get_noc_addr(first + r), l1_addr + page_l1_offset(r), num_pages * AlignedPageSizeBytes);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
    }
};

// lut[expert] = the expert's slot among this device's experts (ascending expert order, the order of the input
// tensor's expert dim), or NOT_LOCAL.
template <uint32_t DeviceIdx, uint32_t NumExperts, uint32_t NumLocalExperts, typename Pages>
void build_local_expert_table(const uint32_t mapping_l1_addr, uint8_t* lut) {
    uint32_t num_local = 0;
    for (uint32_t expert = 0; expert < NumExperts; ++expert) {
        auto mapping_ptr = reinterpret_cast<const tt_l1_ptr uint16_t*>(mapping_l1_addr + Pages::page_l1_offset(expert));
        const bool is_local = mapping_ptr[DeviceIdx] == 1u && num_local < NumLocalExperts;
        lut[expert] = is_local ? num_local++ : NOT_LOCAL;
    }
}

// Marks the blocks of tokens [first_token, last_token) that hold a row all_to_all_combine will read, i.e. a (token,
// local expert) pair some k of the token selected, in this planner's hit map segment. The metadata of these tokens is
// at metadata_l1_addr, read from first_token on; the planner's token slice starts at planner_first_token.
template <typename Map, uint32_t TileHeight, uint32_t K, uint32_t NumExperts, typename Pages>
void mark_hit_blocks(
    const uint32_t metadata_l1_addr,
    const uint32_t planner_first_token,
    const uint32_t first_token,
    const uint32_t last_token,
    const uint8_t* lut,
    volatile tt_l1_ptr uint8_t* segment) {
    for (uint32_t token = first_token; token < last_token; ++token) {
        auto metadata_ptr =
            reinterpret_cast<const tt_l1_ptr uint16_t*>(metadata_l1_addr + Pages::page_l1_offset(token - first_token));
        const uint32_t local_token_block = (token - planner_first_token) / TileHeight;
        for (uint32_t k = 0; k < K; ++k) {
            const uint16_t expert = metadata_ptr[k];
            const uint8_t slot = expert < NumExperts ? lut[expert] : NOT_LOCAL;
            if (slot != NOT_LOCAL) {
                segment[Map::segment_offset(local_token_block, slot)] = 1;
            }
        }
    }
}
}  // namespace detail

// Untilizes only the blocks of the expert output that all_to_all_combine reads. The first num_planners cores each
// find the hit blocks of a slice of the tokens and multicast their part of the hit map to all cores; every core then
// reads the tiles of its units for the compute kernel.
void kernel_main() {
    constexpr uint32_t mapping_cb_id = get_compile_time_arg_val(0);
    constexpr uint32_t expert_lut_cb_id = get_compile_time_arg_val(1);
    constexpr uint32_t metadata_cb_id = get_compile_time_arg_val(2);
    constexpr uint32_t hit_map_cb_id = get_compile_time_arg_val(3);
    constexpr uint32_t unit_count_cb_id = get_compile_time_arg_val(4);
    constexpr uint32_t in_cb_id = get_compile_time_arg_val(5);
    constexpr uint32_t num_local_experts = get_compile_time_arg_val(6);
    constexpr uint32_t tokens = get_compile_time_arg_val(7);
    constexpr uint32_t num_experts = get_compile_time_arg_val(8);
    constexpr uint32_t linearized_mesh_coord = get_compile_time_arg_val(9);
    constexpr uint32_t selected_experts_k = get_compile_time_arg_val(10);
    constexpr uint32_t num_dram_banks = get_compile_time_arg_val(11);
    constexpr uint32_t aligned_mapping_page_size_bytes = get_compile_time_arg_val(12);
    constexpr uint32_t aligned_metadata_page_size_bytes = get_compile_time_arg_val(13);
    constexpr uint32_t num_planners = get_compile_time_arg_val(14);
    constexpr uint32_t segment_bytes = get_compile_time_arg_val(15);
    constexpr uint32_t tile_height = get_compile_time_arg_val(16);
    constexpr uint32_t tiles_per_row = get_compile_time_arg_val(17);
    constexpr uint32_t num_chunks = get_compile_time_arg_val(18);
    constexpr uint32_t block_ct_dim = get_compile_time_arg_val(19);
    constexpr uint32_t tile_size_bytes = get_compile_time_arg_val(20);
    constexpr uint32_t num_cores = get_compile_time_arg_val(21);
    constexpr uint32_t plan_ready_semaphore_id = get_compile_time_arg_val(22);
    constexpr uint32_t metadata_pages_per_read = get_compile_time_arg_val(23);
    constexpr auto input_args = TensorAccessorArgs<24>();
    constexpr auto mapping_args = TensorAccessorArgs<input_args.next_compile_time_args_offset()>();
    constexpr auto metadata_args = TensorAccessorArgs<mapping_args.next_compile_time_args_offset()>();

    // Each expert's rows of the expert output are padded to whole tiles.
    constexpr uint32_t token_blocks = (tokens + tile_height - 1) / tile_height;
    using Map = detail::HitMap<num_local_experts, token_blocks, num_planners, segment_bytes>;
    constexpr uint32_t tokens_per_planner = Map::blocks_per_planner * tile_height;
    using MappingPages = detail::BankedPages<
        num_dram_banks,
        aligned_mapping_page_size_bytes,
        (num_experts + num_dram_banks - 1) / num_dram_banks>;
    using MetadataPages = detail::BankedPages<
        num_dram_banks,
        aligned_metadata_page_size_bytes,
        (metadata_pages_per_read + num_dram_banks - 1) / num_dram_banks>;
    constexpr uint32_t chunk_tiles = tiles_per_row / num_chunks;
    constexpr uint32_t sub_blocks_per_chunk = chunk_tiles / block_ct_dim;
    static_assert(num_local_experts < detail::NOT_LOCAL, "expert slots must fit the uint8 lookup table");

    const auto input_tensor_addr = get_arg_val<uint32_t>(0);
    const auto mapping_tensor_addr = get_arg_val<uint32_t>(1);
    const auto metadata_tensor_addr = get_arg_val<uint32_t>(2);
    const auto core_idx = get_arg_val<uint32_t>(3);
    const auto mcast_start_x = get_arg_val<uint32_t>(4);
    const auto mcast_start_y = get_arg_val<uint32_t>(5);
    const auto mcast_end_x = get_arg_val<uint32_t>(6);
    const auto mcast_end_y = get_arg_val<uint32_t>(7);
    const auto num_mcast_dests = get_arg_val<uint32_t>(8);
    const bool is_planner = core_idx < num_planners;

    const auto input_addrgen = TensorAccessor(input_args, input_tensor_addr);

    Noc noc;
    CircularBuffer hit_map_cb(hit_map_cb_id);
    CircularBuffer unit_count_cb(unit_count_cb_id);
    CircularBuffer in_cb(in_cb_id);
    Semaphore<> plan_ready(plan_ready_semaphore_id);

    hit_map_cb.reserve_back(1);
    const uint32_t hit_map_l1_addr = hit_map_cb.get_write_ptr();
    auto hit_map = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(hit_map_l1_addr);

    if (is_planner) {
        const auto mapping_addrgen = TensorAccessor(mapping_args, mapping_tensor_addr);
        const auto metadata_addrgen = TensorAccessor(metadata_args, metadata_tensor_addr);
        CircularBuffer mapping_cb(mapping_cb_id);
        CircularBuffer expert_lut_cb(expert_lut_cb_id);
        CircularBuffer metadata_cb(metadata_cb_id);
        // mapping, lookup table and metadata are planner scratch space: reserved once, never pushed.
        mapping_cb.reserve_back(1);
        expert_lut_cb.reserve_back(1);
        metadata_cb.reserve_back(1);
        auto expert_lut = reinterpret_cast<tt_l1_ptr uint8_t*>(expert_lut_cb.get_write_ptr());

        // Only the last planner's slice can end in a partial token block.
        const uint32_t first_token = core_idx * tokens_per_planner;
        const uint32_t last_token = std::min(first_token + tokens_per_planner, tokens);
        MappingPages::read(mapping_addrgen, mapping_cb.get_write_ptr(), 0, num_experts);
        detail::build_local_expert_table<linearized_mesh_coord, num_experts, num_local_experts, MappingPages>(
            mapping_cb.get_write_ptr(), expert_lut);

        const uint32_t segment_l1_addr = hit_map_l1_addr + core_idx * segment_bytes;
        auto segment = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(segment_l1_addr);
        for (uint32_t i = 0; i < segment_bytes; ++i) {
            segment[i] = 0;
        }
        // The metadata scratch holds metadata_pages_per_read pages: read the slice in batches of that many tokens.
        for (uint32_t batch_first = first_token; batch_first < last_token; batch_first += metadata_pages_per_read) {
            const uint32_t batch_last = std::min(batch_first + metadata_pages_per_read, last_token);
            MetadataPages::read(metadata_addrgen, metadata_cb.get_write_ptr(), batch_first, batch_last);
            detail::mark_hit_blocks<Map, tile_height, selected_experts_k, num_experts, MetadataPages>(
                metadata_cb.get_write_ptr(), first_token, batch_first, batch_last, expert_lut, segment);
        }

        if (num_mcast_dests > 0) {
            noc_async_write_multicast(
                segment_l1_addr,
                get_noc_multicast_addr(mcast_start_x, mcast_start_y, mcast_end_x, mcast_end_y, segment_l1_addr),
                segment_bytes,
                num_mcast_dests);
            // The segment must land on every core before the increment that tells them it is there.
            noc_async_write_barrier();
            const uint32_t plan_ready_l1_addr = get_semaphore(plan_ready_semaphore_id);
            noc_semaphore_inc_multicast(
                get_noc_multicast_addr(mcast_start_x, mcast_start_y, mcast_end_x, mcast_end_y, plan_ready_l1_addr),
                1,
                num_mcast_dests);
            noc_async_atomic_barrier();
        }
    }
    // Every planner but this core increments the semaphore once its segment has landed here.
    plan_ready.wait(num_planners - (is_planner ? 1 : 0));
    invalidate_l1_cache();
    hit_map_cb.push_back(1);

    uint32_t num_units = 0;
    detail::for_each_owned_unit<Map, num_chunks, num_cores>(
        hit_map, core_idx, [&](uint32_t, uint32_t, uint32_t) { ++num_units; });
    unit_count_cb.reserve_back(1);
    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(unit_count_cb.get_write_ptr())[0] = num_units;
    unit_count_cb.push_back(1);

    detail::for_each_owned_unit<Map, num_chunks, num_cores>(
        hit_map, core_idx, [&](const uint32_t slot, const uint32_t token_block, const uint32_t chunk) {
            const uint32_t tile_row = slot * Map::token_blocks + token_block;
            const uint32_t first_tile = tile_row * tiles_per_row + chunk * chunk_tiles;
            for (uint32_t sub_block = 0; sub_block < sub_blocks_per_chunk; ++sub_block) {
                in_cb.reserve_back(block_ct_dim);
                for (uint32_t t = 0; t < block_ct_dim; ++t) {
                    noc.async_read(
                        input_addrgen,
                        in_cb,
                        tile_size_bytes,
                        {.page_id = first_tile + sub_block * block_ct_dim + t, .offset_bytes = 0},
                        {.offset_bytes = t * tile_size_bytes});
                }
                noc.async_read_barrier();
                in_cb.push_back(block_ct_dim);
            }
        });
}
