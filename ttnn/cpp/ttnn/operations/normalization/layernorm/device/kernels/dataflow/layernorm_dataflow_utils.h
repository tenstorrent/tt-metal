// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

/**
 * @file layernorm_dataflow_utils.h
 * @brief Utility functions for the layernorm dataflow kernels.
 */

#pragma once

#include "api/dataflow/dataflow_api.h"
#include "api/tile_constants.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"
#include "api/dataflow/endpoints.h"
#include "api/core_local_mem.h"
#include "ttnn/operations/kernel_helper_functions/local_l1_copy.hpp"

#include "ttnn/operations/normalization/kernel_util/generic/blocked_range.h"

namespace norm::layernorm::device::kernels::dataflow {

using NumNocAddrs = uint32_t;

struct RemoteNocCoord {
    uint32_t x;
    uint32_t y;
};

template <NumNocAddrs N>
using RemoteNocCoords = RemoteNocCoord[N];

using L1Ptr = volatile tt_l1_ptr uint32_t*;
using ConstL1Ptr = const volatile tt_l1_ptr uint32_t*;

/**
 * @brief Compute NOC coordinates for a two-stage reduce.
 *        Populates `remote_coords_first_stage` and
 *        `remote_coords_second_stage` with the NOC coordinates
 *        of the remote cores in its all-to-all or multicast
 *        network.
 * @tparam row_major Whether the cores should be indexed in
 *         row-major order
 * @tparam num_remote_workers_first_stage The number of remote
 *         workers in the first stage
 * @tparam num_remote_workers_second_stage The number of remote
 *         workers in the second stage
 * @param remote_coords_first_stage The array to populate with
 *        the NOC coordinates of the remote workers in the first stage
 * @param remote_coords_second_stage The array to populate with
 *        the NOC coordinates of the remote workers in the second stage
 * @param p_remote_noc_x Pointer to L1 memory pointing to an
 *        array of X coordinates of device worker cores
 * @param p_remote_noc_y Pointer to L1 memory pointing to an
 *        array of Y coordinates of device worker cores
 * @param start_core_x X coordinate of the starting core
 * @param start_core_y Y coordinate of the starting core
 * @param num_cores_x Total number of cores in the X dimension
 * @param num_cores_y Total number of cores in the Y dimension
 */
template <bool row_major, NumNocAddrs num_remote_workers_first_stage, NumNocAddrs num_remote_workers_second_stage>
inline void compute_two_stage_noc_addrs(
    RemoteNocCoords<num_remote_workers_first_stage>& remote_coords_first_stage,
    RemoteNocCoords<num_remote_workers_second_stage>& remote_coords_second_stage,
    ConstL1Ptr p_remote_noc_x,
    ConstL1Ptr p_remote_noc_y,
    uint32_t start_core_x,
    uint32_t start_core_y,
    uint32_t num_cores_x,
    uint32_t num_cores_y) {
    uint32_t x = start_core_x;
    uint32_t y = start_core_y;
    for (uint32_t i = 0; i < num_remote_workers_first_stage; ++i) {
        remote_coords_first_stage[i] = {p_remote_noc_x[x], p_remote_noc_y[y]};
        if constexpr (row_major) {
            ++x;
            if (x == num_cores_x) {
                x = 0;
            }
        } else {
            ++y;
            if (y == num_cores_y) {
                y = 0;
            }
        }
    }
    if constexpr (row_major) {
        x = start_core_x;
        y = 0;
    } else {
        x = 0;
        y = start_core_y;
    }
    for (uint32_t i = 0; i < num_remote_workers_second_stage; ++i) {
        remote_coords_second_stage[i] = {p_remote_noc_x[x], p_remote_noc_y[y]};
        if constexpr (row_major) {
            ++y;
        } else {
            ++x;
        }
    }
}

/**
 * @brief Compute NOC coordinates of a core's communication network
 *        for a single-stage reduce
 * @tparam row_major Whether the cores should be indexed in
 *         row-major order
 * @tparam num_remote_workers The number of remote workers
 * @param remote_coords The array to populate with
 *        the NOC coordinates of the remote workers
 * @param p_remote_noc_x Pointer to L1 memory pointing to an
 *        array of X coordinates of device worker cores
 * @param p_remote_noc_y Pointer to L1 memory pointing to an
 *        array of Y coordinates of device worker cores
 * @param start_core_x X coordinate of the starting core
 * @param start_core_y Y coordinate of the starting core
 * @param num_cores_x Total number of cores in the X dimension
 * @param num_cores_y Total number of cores in the Y dimension
 */
template <bool row_major, NumNocAddrs num_remote_workers>
inline void compute_single_stage_noc_addrs(
    RemoteNocCoords<num_remote_workers>& remote_coords,
    ConstL1Ptr p_remote_noc_x,
    ConstL1Ptr p_remote_noc_y,
    uint32_t start_core_x,
    uint32_t start_core_y,
    uint32_t num_cores_x,
    uint32_t num_cores_y) {
    // Non-rectangular shard grids fill a prefix of their bounding box in shard order.
    // Rotate over the active workers, not the whole box, to avoid reading idle cores.
    uint32_t worker = row_major ? start_core_y * num_cores_x + start_core_x : start_core_x * num_cores_y + start_core_y;
    for (uint32_t i = 0; i < num_remote_workers; ++i) {
        const uint32_t x = row_major ? worker % num_cores_x : worker / num_cores_y;
        const uint32_t y = row_major ? worker / num_cores_x : worker % num_cores_y;
        remote_coords[i] = {p_remote_noc_x[x], p_remote_noc_y[y]};
        if (++worker == num_remote_workers) {
            worker = 0;
        }
    }
}

/**
 * @brief The block of the first remote coordinate compute_single_stage_noc_addrs or the first stage of
 *        compute_two_stage_noc_addrs produces. Both start the walk at this core's own block, so remote
 *        coordinate k belongs to block (first + k) % N, N the number of first-stage remote workers (for
 *        the two-stage reduce, the length of the row or column the first stage walks).
 */
template <bool row_major, bool use_two_stage_reduce>
inline uint32_t first_remote_block(
    uint32_t start_core_x, uint32_t start_core_y, uint32_t num_cores_x, uint32_t num_cores_y) {
    if constexpr (use_two_stage_reduce) {
        return row_major ? start_core_x : start_core_y;
    }
    return row_major ? start_core_y * num_cores_x + start_core_x : start_core_x * num_cores_y + start_core_y;
}

/**
 * @brief Read a block of tiles from remote memory
 * to L1 for an input buffer. Reserves space for a full
 * block of tiles for synchronization purposes, but
 * only reads tiles that contain data
 *
 * @tparam T Type of the TensorAccessor object
 * @tparam Block The block type
 * @tparam DFB The DataflowBuffer type (deduced from `dfb`)
 * @param noc The Noc object to use for data transfer
 * @param dfb The DataflowBuffer to read into
 * @param addr TensorAccessor object for accessing tensor data
 * @param tile_bytes The size of a tile in bytes
 * @param offset Global offset for page ID
 * @param block Block object that defines the number of tiles to read
 */
template <typename T, typename Block, typename DFB>
inline void read_block_to_dfb(
    Noc& noc, DFB& dfb, const T& addr, const uint32_t tile_bytes, const uint32_t offset, const Block& block) {
    // Need to reserve/push on intervals that nicely
    // divide the buffer size. The buffer and block size has been
    // configured to ensure this in the program setup
    dfb.reserve_back(static_cast<uint16_t>(block.full_block_size()));
    uint32_t idx = 0;
    for (auto r : block.local()) {
        noc.async_read(addr, dfb, tile_bytes, {.page_id = offset + r}, {.offset_bytes = idx * tile_bytes});
        idx++;
    }
    noc.async_read_barrier();
    dfb.push_back(static_cast<uint16_t>(block.full_block_size()));
}

/**
 * @brief Read a block of a row-major gamma/beta tensor into tile layout.
 *
 * A row-major affine tensor holds one 32-datum page per tile column. Each page lands in row 0 of its
 * tile: the first 16 datums stay in face 0 and the last 16 are copied into face 1. Only row 0 is
 * written, which is all the row-broadcast consumers read.
 *
 * @param tile_bytes The size of a tile in bytes in the affine tensor's data format
 * @param offset Global offset for page ID
 */
template <typename T, typename Block, typename DFB>
inline void read_row_major_affine_block_to_dfb(
    Noc& noc, DFB& dfb, const T& addr, const uint32_t tile_bytes, const uint32_t offset, const Block& block) {
    const uint32_t datum_bytes = tile_bytes / tt::constants::TILE_HW;
    const uint32_t row_bytes = tt::constants::TILE_WIDTH * datum_bytes;
    const uint32_t face_bytes = tt::constants::FACE_HW * datum_bytes;
    const uint32_t half_row_bytes = tt::constants::FACE_WIDTH * datum_bytes;

    dfb.reserve_back(static_cast<uint16_t>(block.full_block_size()));
    uint32_t num_tiles = 0;
    for (auto r : block.local()) {
        noc.async_read(addr, dfb, row_bytes, {.page_id = offset + r}, {.offset_bytes = num_tiles * tile_bytes});
        num_tiles++;
    }
    noc.async_read_barrier();
    const uint32_t base = dfb.get_write_ptr();
#ifdef ARCH_QUASAR
    for (uint32_t i = 0; i < num_tiles; i++) {
        const uint32_t tile_base = base + (i * tile_bytes);
        local_l1_copy(tile_base + face_bytes, tile_base + half_row_bytes, half_row_bytes);
    }
#else
    const UnicastEndpoint local_ep;
    for (uint32_t i = 0; i < num_tiles; i++) {
        noc.async_read(
            local_ep,
            dfb,
            half_row_bytes,
            {.noc_x = my_x[noc.get_noc_id()],
             .noc_y = my_y[noc.get_noc_id()],
             .addr = base + (i * tile_bytes) + half_row_bytes},
            {.offset_bytes = (i * tile_bytes) + face_bytes});
    }
    noc.async_read_barrier();
#endif
    dfb.push_back(static_cast<uint16_t>(block.full_block_size()));
}

/**
 * @brief Read one column block of row-major input data from DRAM into dfb_in_rm.
 *
 * Reads `num_valid_rows` rows, each of width `block.size() * tile_stride_bytes` bytes, starting
 * at column `block.start() * tile_stride_bytes` within each row. Rows are written into L1
 * contiguously with `rm_row_stride_bytes` stride (= full block width including padding tiles).
 * A full block slot (`block.full_block_size()`) is reserved/pushed for synchronization.
 */
template <typename T, typename Block, uint32_t TILE_W, uint32_t TILE_H, typename DFB>
inline void read_row_major_block_to_dfb(
    Noc& noc,
    DFB& dfb_in_rm,
    const T& src_a,
    const uint32_t curr_tile_row,
    const uint32_t num_valid_rows,
    const uint32_t tile_stride_bytes,
    const uint32_t rm_row_stride_bytes,
    const Block& block) {
    const uint32_t col_byte_offset = block.start() * tile_stride_bytes;
    const uint32_t row_read_bytes = block.size() * tile_stride_bytes;
    dfb_in_rm.reserve_back(block.full_block_size());

    uint32_t l1_offset = 0;
    for (uint32_t row = 0; row < num_valid_rows; ++row) {
        noc.async_read(
            src_a,
            dfb_in_rm,
            row_read_bytes,
            {.page_id = (curr_tile_row * TILE_H) + row, .offset_bytes = col_byte_offset},
            {.offset_bytes = l1_offset});
        l1_offset += rm_row_stride_bytes;
    }
    noc.async_read_barrier();
    dfb_in_rm.push_back(block.full_block_size());
}

/**
 * @brief Write one column block of row-major output data from a buffer to DRAM.
 */
template <typename T, typename Block, uint32_t TILE_W, uint32_t TILE_H, typename DFB>
inline void write_row_major_block_from_dfb(
    Noc& noc,
    DFB& dfb_out_rm,
    const T& dst_a,
    const uint32_t abs_row_base,
    const uint32_t num_valid_rows,
    const uint32_t tile_width_bytes,
    const uint32_t block_row_stride_bytes,
    const Block& block) {
    // Compute produces block_size tiles (full_block_size) in dfb_out_rm; the last block
    // may have fewer valid tiles (block.size() <= blk), but blk slots are reserved.
    dfb_out_rm.wait_front(static_cast<uint16_t>(block.full_block_size()));

    // Column byte offset in the output row where this block starts.
    const uint32_t col_byte_offset = block.start() * tile_width_bytes;
    // Number of valid bytes to write per row (only block.size() valid tiles).
    const uint32_t valid_bytes = block.size() * tile_width_bytes;

    for (uint32_t r = 0; r < num_valid_rows; r++) {
        noc.async_write(
            dfb_out_rm,
            dst_a,
            valid_bytes,
            {.offset_bytes = r * block_row_stride_bytes},
            {.page_id = abs_row_base + r, .offset_bytes = col_byte_offset});
    }
    noc.async_write_barrier();
    dfb_out_rm.pop_front(static_cast<uint16_t>(block.full_block_size()));
}

/**
 * @brief Push all column blocks of one tile-row of row-major input data into dfb_in_rm.
 *
 * Iterates over all blocks (via `generic::blocks(Wt, block_size)`) and reads each block from DRAM
 * into dfb_in_rm. Only `num_valid_rows` rows are read per block; padding rows are zero-filled
 * by the tilize step in the compute kernel. Handles the case where H is not tile-aligned.
 */
template <typename T, uint32_t TILE_W, uint32_t TILE_H, typename DFB>
inline void push_row_major_blocks_to_dfb(
    Noc& noc,
    DFB& dfb_in_rm,
    const T& src_a,
    const uint32_t Wt,
    const uint32_t block_size,
    const uint32_t curr_tile_row,
    const uint32_t elem_size_bytes,
    const uint32_t rm_row_stride_bytes,
    const uint32_t H_logical) {
    const uint32_t abs_row_start = curr_tile_row * TILE_H;
    const uint32_t tile_stride_bytes = TILE_W * elem_size_bytes;

    // Number of valid rows in this tile-row. When H is tile-aligned this equals
    // TILE_H for every tile-row and the zero-fill branch is never taken.
    uint32_t num_valid_rows = TILE_H;
    if (abs_row_start >= H_logical) {
        num_valid_rows = 0;
    } else if (H_logical - abs_row_start < TILE_H) {
        num_valid_rows = H_logical - abs_row_start;
    }

    for (auto block : norm::kernel_util::generic::blocks(Wt, block_size)) {
        const uint32_t col_byte_offset = block.start() * tile_stride_bytes;
        const uint32_t row_read_bytes = block.size() * tile_stride_bytes;

        dfb_in_rm.reserve_back(static_cast<uint16_t>(block.full_block_size()));

        uint32_t l1_offset = 0;
        for (uint32_t row = 0; row < num_valid_rows; ++row) {
            noc.async_read(
                src_a,
                dfb_in_rm,
                row_read_bytes,
                {.page_id = (curr_tile_row * TILE_H) + row, .offset_bytes = col_byte_offset},
                {.offset_bytes = l1_offset});
            l1_offset += rm_row_stride_bytes;
        }
        noc.async_read_barrier();

        dfb_in_rm.push_back(static_cast<uint16_t>(block.full_block_size()));
    }
}

}  // namespace norm::layernorm::device::kernels::dataflow
