// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "ckernel.h"
#include "experimental/kernel_args.h"
#include <cstdint>

using address_t = uint32_t;

///////////////////////////////////////////////////
// COMPILE TIME ARGS
///////////////////////////////////////////////////
constexpr uint32_t input_page_size = get_arg(args::input_page_size);
// This chip's index on the axis, set at kernel start.
uint32_t current_device_id = 0;
constexpr uint32_t num_devices = get_arg(args::num_devices);
constexpr uint32_t split_dim_size = get_arg(args::split_dim_size);
constexpr uint32_t inner_dims_size = get_arg(args::inner_dims_size);
constexpr uint32_t last_dim_size = get_arg(args::last_dim_size);
constexpr uint32_t has_reader_tail = get_arg(args::has_reader_tail);
constexpr uint32_t has_writer_tail = get_arg(args::has_writer_tail);
constexpr uint32_t concat_num_tiles = get_arg(args::concat_num_tiles);
constexpr uint32_t dst_inner_dims_size = get_arg(args::dst_inner_dims_size);
constexpr uint32_t max_pages_per_packet = get_arg(args::max_pages_per_packet);

template <typename AddrGenType>
void read_data(
    const Noc& noc_obj,
    uint32_t device_id,
    uint32_t tile_id,
    uint32_t& l1_write_addr,
    AddrGenType input_addrgen,
    uint32_t c,
    bool last,
    uint32_t payload_size) {
    CoreLocalMem<uint8_t> dst(l1_write_addr);

    // half tile output case: add padding to the last tile
    bool pad_last_half_tile = has_reader_tail && last;
    if (pad_last_half_tile) {
        noc_obj.async_read(
            input_addrgen,
            dst,
            input_page_size / 2,
            {.page_id = tile_id, .offset_bytes = (device_id % 2) * input_page_size / 2},
            {});
        noc_obj.async_write_zeros(dst, input_page_size / 2, {.offset_bytes = input_page_size / 2});
        l1_write_addr += input_page_size;
        return;
    }

    // half tile output case: all odd devices write with half tile offset
    bool read_with_half_offset = has_reader_tail && device_id % 2 == 1;
    if (read_with_half_offset) {
        noc_obj.async_read(
            input_addrgen, dst, input_page_size / 2, {.page_id = tile_id, .offset_bytes = input_page_size / 2}, {});
        noc_obj.async_read(
            input_addrgen,
            dst,
            input_page_size / 2,
            {.page_id = tile_id + inner_dims_size},
            {.offset_bytes = input_page_size / 2});
        l1_write_addr += input_page_size;
        return;
    }

    // half tile input case: odd devices need to read with half tile offset starting from the second tile in block
    bool read_with_half_offset_for_writer = has_writer_tail && current_device_id % 2 == 1 && c > 0;
    if (read_with_half_offset_for_writer) {
        noc_obj.async_read(
            input_addrgen,
            dst,
            input_page_size / 2,
            {.page_id = tile_id - last_dim_size, .offset_bytes = input_page_size / 2},
            {});
        noc_obj.async_read(
            input_addrgen, dst, input_page_size / 2, {.page_id = tile_id}, {.offset_bytes = input_page_size / 2});
        l1_write_addr += input_page_size;
        return;
    }

    noc_obj.async_read(input_addrgen, dst, payload_size, {.page_id = tile_id}, {});
    l1_write_addr += payload_size;
}

void kernel_main() {
    ///////////////////////////////////////////////////
    // ARGS
    ///////////////////////////////////////////////////
    current_device_id = get_arg(args::device_index);
    const uint32_t local_num_devices = get_arg(args::num_targets);
    // Per target: device offset, then the block range's start, end and stride.
    const auto targets = get_arg(args::targets);
    uint32_t target_idx = 0;
    const auto input_addrgen = TensorAccessor(tensor::input);
    constexpr uint32_t split_num_half_tiles = split_dim_size * 2 / num_devices;
    constexpr uint32_t split_num_tiles = (split_num_half_tiles + 1) / 2;
    const bool has_pre_half_tile = has_writer_tail && current_device_id % 2 == 1;
    const bool has_post_half_tile = has_writer_tail && current_device_id % 2 == 0;

    Noc noc_obj;
#ifdef TILIZE_INPUT
    constexpr uint32_t row_bytes = get_arg(args::row_bytes);
    constexpr uint32_t tiles_per_row = get_arg(args::tiles_per_row);
    DataflowBuffer dfb_rows(dfb::rows);
#else
    DataflowBuffer dfb_packet(dfb::packet);

    // Packets are read in pairs: the reader reserves two entries (one packet each), issues both packets' reads and
    // waits once, so one DRAM round trip covers two packets. Pairs run on across destination ranges, so every pair
    // starts on an even entry and, with the host's even DFB depth, never crosses the DFB's end. Only the last packet
    // this core reads can be alone.
    constexpr uint32_t kPacketsPerPair = 2;
    constexpr uint32_t packet_bytes = max_pages_per_packet * input_page_size;  // one entry
    uint32_t packets_in_pair = 0;
    address_t pair_write_addr = 0;
#endif

    for (uint32_t did = 0; did < local_num_devices; ++did) {
        const int32_t device_offset = static_cast<int32_t>(targets[target_idx++]);
        const uint32_t device_id = (current_device_id + device_offset + num_devices) % num_devices;
        const uint32_t device_read_offset = (split_num_half_tiles * device_id) / 2;
        auto calculate_tile = [&](int b) {
            const uint32_t o = b / (split_num_tiles * inner_dims_size);
            const uint32_t s = (b / inner_dims_size) % split_num_tiles;
            const uint32_t c = (b / dst_inner_dims_size) % concat_num_tiles;
            const uint32_t i = b % inner_dims_size;
            const uint32_t tile_id =
                o * inner_dims_size * split_dim_size + device_read_offset * inner_dims_size + s * inner_dims_size + i;
            uint32_t payload_size = ((has_pre_half_tile && c == 0) || (has_post_half_tile && c == concat_num_tiles - 1))
                                        ? input_page_size / 2
                                        : input_page_size;
            return std::tuple{s, i, c, tile_id, payload_size};
        };

        uint32_t block_idx = targets[target_idx++];
        const uint32_t block_end_id = targets[target_idx++];
        const uint32_t block_stride = targets[target_idx++];
#ifdef TILIZE_INPUT
        // Row-major input: fetch each tile row (32 input rows) for the tilize kernel, which fills the packet buffer.
        // The host keeps every range on whole tile rows with stride 1.
        constexpr uint32_t tile_height = 32;
        for (; block_idx < block_end_id; block_idx += tiles_per_row) {
            const auto [split_idx, inner_idx, concat_idx, tile_id, payload_size] = calculate_tile(block_idx);
            const uint32_t first_row = tile_id / tiles_per_row * tile_height;
            dfb_rows.reserve_back(tiles_per_row);
            for (uint32_t row = 0; row < tile_height; ++row) {
                noc_obj.async_read(
                    input_addrgen,
                    dfb_rows,
                    row_bytes,
                    {.page_id = first_row + row},
                    {.offset_bytes = row * row_bytes});
            }
            noc_obj.async_read_barrier();
            dfb_rows.push_back(tiles_per_row);
        }
#else
        while (block_idx < block_end_id) {
            if (packets_in_pair == 0) {
                dfb_packet.reserve_back(kPacketsPerPair);
                pair_write_addr = dfb_packet.get_write_ptr();
            }
            address_t l1_write_addr = pair_write_addr + packets_in_pair * packet_bytes;
            uint32_t current_package_payload = 0;
            uint32_t current_tile = 0;
            while (current_tile < max_pages_per_packet) {
                if (block_idx >= block_end_id) {
                    break;
                }

                auto [split_idx, inner_idx, concat_idx, tile_id, payload_size] = calculate_tile(block_idx);
                if (current_package_payload + payload_size > max_pages_per_packet * input_page_size) {
                    break;
                }
                read_data(
                    noc_obj,
                    device_id,
                    tile_id,
                    l1_write_addr,
                    input_addrgen,
                    concat_idx,
                    split_idx == split_num_tiles - 1,
                    payload_size);
                current_package_payload += payload_size;
                current_tile++;
                block_idx += block_stride;
            }
            if (++packets_in_pair == kPacketsPerPair) {
                noc_obj.async_read_barrier();
                if constexpr (has_reader_tail) {
                    noc_obj.write_zeros_l1_barrier();
                }
                dfb_packet.push_back(kPacketsPerPair);
                packets_in_pair = 0;
            }
        }
#endif
    }
#ifndef TILIZE_INPUT
    if (packets_in_pair > 0) {
        noc_obj.async_read_barrier();
        if constexpr (has_reader_tail) {
            noc_obj.write_zeros_l1_barrier();
        }
        dfb_packet.push_back(packets_in_pair);
    }
#endif
}
