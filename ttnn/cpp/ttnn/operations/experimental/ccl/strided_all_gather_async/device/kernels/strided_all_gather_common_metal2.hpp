// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// read_chunk and write_chunk of the Metal 2.0 strided all-gather kernels. The fused
// strided_all_gather_minimal_matmul_async still uses strided_all_gather_common.hpp.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/linear/addrgen_api.h"
#include "tt_metal/fabric/hw/inc/linear/api.h"
#include <algorithm>
#include <cstdint>
#include "strided_all_gather_chunk_math.hpp"

// Tiles of a chunk (over all matmul cores) that go to all-gather worker `worker_id`.
FORCE_INLINE uint32_t worker_tiles_in_chunk(uint32_t tiles_in_chunk, uint32_t worker_id, uint32_t num_workers) {
    return (tiles_in_chunk / num_workers) + ((worker_id < (tiles_in_chunk % num_workers)) ? 1 : 0);
}

// Reads this worker's tiles of a chunk, from the output tensor (a received slice) or the input tensor (the local one).
// batch_start_page is the batch's first page in the tensor it reads. Must cut the chunk into the same packets as
// write_chunk, the consumer of dfb_output.
template <typename Dfb, typename InputAccessor, typename OutputAccessor>
FORCE_INLINE void read_chunk(
    const Noc& noc_obj,
    uint32_t& chunk_start_tile,
    uint32_t batch_start_page,
    Dfb& dfb_output,
    uint32_t tiles_in_chunk,
    uint32_t chunk_width,
    uint32_t subchunk_height,
    uint32_t subchunk_height_stride,
    uint32_t max_tiles_per_packet,
    uint32_t ag_worker_core_id,
    uint32_t ag_worker_cores,
    const InputAccessor& input_accessor,
    const OutputAccessor& output_accessor,
    uint32_t page_size,
    uint32_t input_tensor_Wt,
    uint32_t input_tensor_Ht,
    uint32_t output_tensor_Wt,
    uint32_t actual_sender_chip_id,
    bool read_output) {
    // Chunk values (chunk spans all mm cores)
    // convert chunk start from linear index into row and col coord, still in input tensor space
    uint32_t chunk_start_row = chunk_start_tile / input_tensor_Wt;
    uint32_t chunk_start_col_base = chunk_start_tile % input_tensor_Wt;
    uint32_t chunk_start_col =
        read_output ? (chunk_start_col_base + actual_sender_chip_id * input_tensor_Wt) : chunk_start_col_base;
    uint32_t chunk_end_col = chunk_start_col + chunk_width - 1;

    uint32_t worker_tiles = worker_tiles_in_chunk(tiles_in_chunk, ag_worker_core_id, ag_worker_cores);

    uint32_t subchunk_start_row = chunk_start_row;
    uint32_t subchunk_end_row = chunk_start_row + subchunk_height - 1;
    uint32_t worker_chunk_row = chunk_start_row + (ag_worker_core_id / chunk_width);
    uint32_t worker_chunk_col = chunk_start_col + (ag_worker_core_id % chunk_width);
    if (worker_chunk_row > subchunk_end_row) {
        advance_subchunk(worker_chunk_row, subchunk_start_row, subchunk_end_row, subchunk_height_stride);
    }

    while (worker_tiles > 0) {
        uint32_t tiles_to_read_in_packet = std::min(worker_tiles, max_tiles_per_packet);
        worker_tiles -= tiles_to_read_in_packet;

        dfb_output.reserve_back(max_tiles_per_packet);
        uint32_t l1_write_addr = dfb_output.get_write_ptr();
        for (uint32_t j = 0; j < tiles_to_read_in_packet; ++j) {
            int32_t tile_id = get_chunk_tile(
                worker_chunk_row,
                worker_chunk_col,
                ag_worker_cores,
                subchunk_start_row,
                subchunk_end_row,
                subchunk_height_stride,
                chunk_start_col,
                chunk_end_col,
                chunk_width,
                read_output ? output_tensor_Wt : input_tensor_Wt,
                input_tensor_Ht);
            if (tile_id >= 0) {
                const CoreLocalMem<uint8_t> dst(l1_write_addr);
                const uint32_t page_id = batch_start_page + tile_id;
                if (read_output) {
                    noc_obj.async_read(output_accessor, dst, page_size, {.page_id = page_id}, {});
                } else {
                    noc_obj.async_read(input_accessor, dst, page_size, {.page_id = page_id}, {});
                }
                l1_write_addr += page_size;
            }
        }

        noc_obj.async_read_barrier();
        dfb_output.push_back(max_tiles_per_packet);
    }

    advance_chunk_start_tile(chunk_start_tile, chunk_width, subchunk_height, input_tensor_Wt);
}

// Sends this worker's tiles of a chunk to the neighbour's output tensor when send_remote, and writes them to this
// device's when write_local; batch_start_page is the batch's first page in it. Then signals the neighbour's reader that
// the chunk landed.
template <typename Dfb, typename OutputAccessor, typename FabricSenderType>
FORCE_INLINE void write_chunk(
    const Noc& noc_obj,
    uint32_t& chunk_start_tile,
    uint32_t batch_start_page,
    Dfb& dfb_output,
    uint32_t tiles_in_chunk,
    uint32_t chunk_width,
    uint32_t subchunk_height,
    uint32_t subchunk_height_stride,
    uint32_t max_tiles_per_packet,
    uint32_t ag_worker_core_id,
    uint32_t ag_worker_cores,
    const OutputAccessor& output_accessor,
    uint32_t page_size,
    uint32_t input_tensor_Wt,
    uint32_t input_tensor_Ht,
    uint32_t output_tensor_Wt,
    uint32_t actual_sender_chip_id,
    FabricSenderType& mux_connection,
    volatile PACKET_HEADER_TYPE* pkt_scatter_hdr,
    volatile PACKET_HEADER_TYPE* pkt_unicast_hdr,
    volatile PACKET_HEADER_TYPE* pkt_hdr_sem_inc,
    uint64_t out_ready_sem_noc_addr_in_pkt,
    bool send_remote,
    bool write_local) {
    using namespace tt::tt_fabric::linear::experimental;

    // Chunk values (chunk spans all mm cores)
    // convert chunk start from linear index into row and col coord, still in input tensor space
    uint32_t chunk_start_row = chunk_start_tile / input_tensor_Wt;
    uint32_t chunk_start_col_base = chunk_start_tile % input_tensor_Wt;
    uint32_t chunk_start_col = chunk_start_col_base + actual_sender_chip_id * input_tensor_Wt;
    uint32_t chunk_end_col = chunk_start_col + chunk_width - 1;

    uint32_t worker_tiles = worker_tiles_in_chunk(tiles_in_chunk, ag_worker_core_id, ag_worker_cores);

    uint32_t subchunk_start_row = chunk_start_row;
    uint32_t subchunk_end_row = chunk_start_row + subchunk_height - 1;
    uint32_t worker_chunk_row = chunk_start_row + (ag_worker_core_id / chunk_width);
    uint32_t worker_chunk_col = chunk_start_col + (ag_worker_core_id % chunk_width);
    if (worker_chunk_row > subchunk_end_row) {
        advance_subchunk(worker_chunk_row, subchunk_start_row, subchunk_end_row, subchunk_height_stride);
    }

    while (worker_tiles > 0) {
        uint32_t tiles_to_write_in_packet = std::min(worker_tiles, max_tiles_per_packet);
        worker_tiles -= tiles_to_write_in_packet;

        dfb_output.wait_front(max_tiles_per_packet);
        uint32_t l1_read_addr = dfb_output.get_read_ptr();

        // Collect the packet's valid dest tiles
        uint32_t tile_ids[NOC_SCATTER_WRITE_MAX_CHUNKS];
        uint32_t valid_tiles = 0;
        for (uint32_t j = 0; j < tiles_to_write_in_packet; ++j) {
            int32_t tile_id = get_chunk_tile(
                worker_chunk_row,
                worker_chunk_col,
                ag_worker_cores,
                subchunk_start_row,
                subchunk_end_row,
                subchunk_height_stride,
                chunk_start_col,
                chunk_end_col,
                chunk_width,
                output_tensor_Wt,
                input_tensor_Ht);
            if (tile_id >= 0) {
                tile_ids[valid_tiles++] = batch_start_page + tile_id;
            }
        }

        if (send_remote && valid_tiles > 0) {
            uint64_t noc_addrs[NOC_SCATTER_WRITE_MAX_CHUNKS] = {0, 0, 0, 0};
            for (uint32_t k = 0; k < valid_tiles; ++k) {
                noc_addrs[k] = tt::tt_fabric::linear::addrgen_detail::get_noc_address(output_accessor, tile_ids[k], 0);
            }
            if (valid_tiles > 1) {
                uint16_t chunk_sizes[NOC_SCATTER_WRITE_MAX_CHUNKS - 1] = {
                    static_cast<uint16_t>(page_size),
                    static_cast<uint16_t>(page_size),
                    static_cast<uint16_t>(page_size)};
                fabric_unicast_noc_scatter_write_with_state<
                    UnicastScatterWriteUpdateMask::DstAddrs | UnicastScatterWriteUpdateMask::ChunkSizes |
                    UnicastScatterWriteUpdateMask::PayloadSize>(
                    &mux_connection,
                    pkt_scatter_hdr,
                    l1_read_addr,
                    NocUnicastScatterCommandHeader(noc_addrs, chunk_sizes, valid_tiles),
                    page_size * valid_tiles);
            } else {
                fabric_unicast_noc_unicast_write_with_state<UnicastWriteUpdateMask::DstAddr>(
                    &mux_connection, pkt_unicast_hdr, l1_read_addr, NocUnicastCommandHeader{noc_addrs[0]});
            }
        }
        if (write_local && valid_tiles > 0) {
            uint32_t local_l1_read_addr = l1_read_addr;
            for (uint32_t k = 0; k < valid_tiles; ++k) {
                noc_obj.async_write(
                    CoreLocalMem<uint8_t>(local_l1_read_addr),
                    output_accessor,
                    page_size,
                    {},
                    {.page_id = tile_ids[k]});
                local_l1_read_addr += page_size;
            }
            noc_obj.async_write_barrier();
        }
        noc_obj.async_writes_flushed();
        dfb_output.pop_front(max_tiles_per_packet);
    }

    // Write the semaphore packet
    if (send_remote) {
        fabric_unicast_noc_unicast_atomic_inc_with_state<UnicastAtomicIncUpdateMask::DstAddr>(
            &mux_connection,
            pkt_hdr_sem_inc,
            tt::tt_fabric::NocUnicastAtomicIncCommandHeader{out_ready_sem_noc_addr_in_pkt, 0, 0});
    }

    advance_chunk_start_tile(chunk_start_tile, chunk_width, subchunk_height, input_tensor_Wt);
}
