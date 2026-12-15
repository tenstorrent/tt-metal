// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <algorithm>
#include <tuple>
#include <utility>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

// in0's K is read from TWO source buffers via the in3 path: either the AG local pre-gather slice
// (READ_FROM_LOCAL_INPUT) or a plain fused concatenation of two operands (IN0_VIRTUAL_CONCAT).
// IN0_HAS_SECOND_SOURCE gates the shared read plumbing; the two cases differ only in how the
// local K-range / widths are derived (see dm_in0_sender.cpp).
#if defined(READ_FROM_LOCAL_INPUT) || defined(IN0_VIRTUAL_CONCAT)
#define IN0_HAS_SECOND_SOURCE 1
#endif

inline void fill_zeros_async(const Noc& noc, const DataflowBuffer& dfb, uint32_t bytes, uint32_t offset_bytes = 0) {
    noc.async_write_zeros(dfb, bytes, {.offset_bytes = offset_bytes});
}

struct TensorShape2D {
    uint32_t logical_d0;
    uint32_t logical_d1;
    uint32_t padded_d0;
    uint32_t padded_d1;
    // Constructor to initialize with 2D shape
    TensorShape2D(uint32_t _d0, uint32_t _d1, uint32_t _padded_d0, uint32_t _padded_d1) :
        logical_d0(_d0), logical_d1(_d1), padded_d0(_padded_d0), padded_d1(_padded_d1) {
        ASSERT(_d0 > 0);
        ASSERT(_d1 > 0);
        ASSERT(_d0 <= _padded_d0);
        ASSERT(_d1 <= _padded_d1);
    }
};

/**
 * Read a block of in0 from a potentially padded tensor.
 * Since this is for matmul, no need to read when M >= logical_M
 * Otherwise, if K >= logical_K, fill with zeros.
 */
template <
    uint32_t M_block_tiles,
    uint32_t K_block_tiles,
    typename TensorAccessorType
#ifdef IN0_HAS_SECOND_SOURCE
    ,
    typename LocalTensorAccessorType
#endif
    >
void read_in0_block_sync(
    const TensorAccessorType& tensor_accessor,
    const TensorShape2D& shape,
    const DataflowBuffer& dfb_in0,
    uint32_t tile_size_bytes,
#ifdef IN0_HAS_SECOND_SOURCE
    const LocalTensorAccessorType& in3_accessor,
    uint32_t local_k_start,
    uint32_t local_k_end,
    uint32_t input_tensor_Wt,
    // Row width (in tiles) of the MAIN (tensor_accessor) buffer. AG path: full logical K (in0 is the
    // full gathered tensor). Two-input K-split: the main tensor's own (narrow) width so its tile_id
    // indexes the narrow buffer correctly.
    uint32_t main_Wt,
#endif
    uint32_t d0_start,
    uint32_t d0_end,
    uint32_t d1_start,
    uint32_t d1_end) {
    ASSERT(d0_end > d0_start);
    ASSERT(d1_end > d1_start);

    Noc noc;
    const uint32_t dfb_base_write_ptr = dfb_in0.get_write_ptr();
    uint32_t write_ptr = dfb_base_write_ptr;
#ifdef IN0_CONCAT_HEADS_H
    constexpr uint32_t H_ch = IN0_CONCAT_HEADS_H;
    constexpr uint32_t Ht_ch = IN0_CONCAT_HEADS_HT;
    constexpr uint32_t hdt_ch = IN0_CONCAT_HEADS_HDT;
    constexpr uint32_t b_stride = H_ch * Ht_ch * hdt_ch;
    constexpr uint32_t h_stride = Ht_ch * hdt_ch;
    for (uint32_t i = d0_start; i < d0_end; i++) {
        if (i >= shape.logical_d0) {
            break;
        }
        const uint32_t b = i / Ht_ch;
        const uint32_t ht = i - b * Ht_ch;
        const uint32_t i_base = b * b_stride + ht * hdt_ch;
        uint32_t h = d1_start / hdt_ch;
        uint32_t hc = d1_start - h * hdt_ch;
        for (uint32_t j = d1_start; j < d1_end; j++) {
            if (j < shape.logical_d1) {
                const uint32_t tile_id = i_base + h * h_stride + hc;
                noc.async_read(
                    tensor_accessor, CoreLocalMem<uint32_t>(write_ptr), tile_size_bytes, {.page_id = tile_id}, {});
                if (++hc == hdt_ch) {
                    hc = 0;
                    ++h;
                }
            } else {
                fill_zeros_async(noc, dfb_in0, tile_size_bytes, write_ptr - dfb_base_write_ptr);
            }
            write_ptr += tile_size_bytes;
        }
        write_ptr += (K_block_tiles - (d1_end - d1_start)) * tile_size_bytes;
    }
#else
    for (uint32_t i = d0_start; i < d0_end; i++) {
        if (i >= shape.logical_d0) {
            break;
        }
        for (uint32_t j = d1_start; j < d1_end; j++) {
            if (j < shape.logical_d1) {
#ifdef IN0_HAS_SECOND_SOURCE
                if (local_k_start <= j && j <= local_k_end) {
                    // read from self_tensor_accessor
                    uint32_t tile_id = i * input_tensor_Wt + (j - local_k_start);
                    noc.async_read(
                        in3_accessor, CoreLocalMem<uint32_t>(write_ptr), tile_size_bytes, {.page_id = tile_id}, {});
                } else {
                    // Non-local K-tile: read from the main buffer. main_Wt generalizes the row
                    // stride so the main tensor can be either the full gathered K (AG) or a narrow
                    // K-split half (two-input). j is the logical K index; main covers a prefix so no
                    // offset is needed (local range is the suffix for the two-input case).
                    uint32_t tile_id = i * main_Wt + j;
                    noc.async_read(
                        tensor_accessor, CoreLocalMem<uint32_t>(write_ptr), tile_size_bytes, {.page_id = tile_id}, {});
                }
#else
                {
                    uint32_t tile_id = i * shape.logical_d1 + j;
                    noc.async_read(
                        tensor_accessor, CoreLocalMem<uint32_t>(write_ptr), tile_size_bytes, {.page_id = tile_id}, {});
                }
#endif
            } else {
                fill_zeros_async(noc, dfb_in0, tile_size_bytes, write_ptr - dfb_base_write_ptr);
            }
            write_ptr += tile_size_bytes;
        }
        // finish up incrementing write_ptr if (d1_end - d1_start) < K_block_tiles
        write_ptr += (K_block_tiles - (d1_end - d1_start)) * tile_size_bytes;
    }
#endif
    noc.async_read_barrier();
    noc.write_zeros_l1_barrier();
}

/**
 * Read a block of in1 from a potentially padded tensor.
 * Since this is for matmul, no need to read when N >= logical_N
 * Otherwise, if K >= logical_K, fill with zeros.
 */
template <uint32_t K_block_tiles, uint32_t N_block_tiles, typename TensorAccessorType>
void read_in1_block_sync(
    const TensorAccessorType& tensor_accessor,
    const TensorShape2D& shape,
    const DataflowBuffer& dfb_in1,
    uint32_t tile_size_bytes,
    uint32_t d0_start,
    uint32_t d0_end,
    uint32_t d1_start,
    uint32_t d1_end) {
    ASSERT(d0_end > d0_start);
    ASSERT(d1_end > d1_start);
    Noc noc;
    const uint32_t dfb_base_write_ptr = dfb_in1.get_write_ptr();
    uint32_t write_ptr = dfb_base_write_ptr;
    for (uint32_t i = d0_start; i < d0_end; i++) {
        for (uint32_t j = d1_start; j < d1_end; j++) {
            if (j >= shape.logical_d1) {
                write_ptr += tile_size_bytes;
                continue;
            }
            if (i < shape.logical_d0) {
                uint32_t tile_id = i * shape.logical_d1 + j;
                noc.async_read(
                    tensor_accessor, CoreLocalMem<uint32_t>(write_ptr), tile_size_bytes, {.page_id = tile_id}, {});
            } else {
                fill_zeros_async(noc, dfb_in1, tile_size_bytes, write_ptr - dfb_base_write_ptr);
            }
            write_ptr += tile_size_bytes;
        }
        // finish up incrementing write_ptr if (d1_end - d1_start) < K_block_tiles
        write_ptr += (N_block_tiles - (d1_end - d1_start)) * tile_size_bytes;
    }
    noc.async_read_barrier();
    noc.write_zeros_l1_barrier();
}

/**
 * Write a block of output to a potentially padded tensor.
 * Skip writing when M >= logical_M or N >= logical_N
 */
template <uint32_t M_block_tiles, uint32_t N_block_tiles, typename TensorAccessorType>
void write_block_sync(
    const TensorAccessorType& tensor_accessor,
    const TensorShape2D& shape,
    uint32_t read_ptr,
    uint32_t tile_size_bytes,
    uint32_t d0_start,
    uint32_t d0_end,
    uint32_t d1_start,
    uint32_t d1_end) {
    ASSERT(d0_end > d0_start);
    ASSERT(d1_end > d1_start);

    Noc noc;
    for (uint32_t i = d0_start; i < d0_end; i++) {
        if (i >= shape.logical_d0) {
            break;
        }
        for (uint32_t j = d1_start; j < d1_end; j++) {
            if (j >= shape.logical_d1) {
                read_ptr += tile_size_bytes;
                continue;
            }
            uint32_t tile_id = i * shape.logical_d1 + j;
            noc.async_write(
                CoreLocalMem<uint32_t>(read_ptr), tensor_accessor, tile_size_bytes, {}, {.page_id = tile_id});
            read_ptr += tile_size_bytes;
        }
        // finish up incrementing read_ptr if (d1_end - d1_start) < N_block_tiles
        read_ptr += (N_block_tiles - (d1_end - d1_start)) * tile_size_bytes;
    }
    noc.async_writes_flushed();
}

/**
 * Read ternary inputs (ternary_a and ternary_b) and write data to the DFB
 *
 * For ternary_a: read M_block_tiles * N_block_tiles tiles (full block), pushed one row at a time.
 * For ternary_b:
 *   - broadcast_ternary_b=1: read 1 row of tiles (N_block_tiles), compute broadcasts across M rows.
 *   - broadcast_ternary_b=0: read M rows of tiles, pushed one row at a time (matches ternary_a pattern).
 * Performance optimization: Unlike read_in0_block_sync and read_in1_block_sync, pushes ternary_a
 * tiles one row at a time. This allows the compute kernel to begin processing addcmul operations
 * as soon as the first row is ready, rather than waiting for the entire block. This overlapping
 * of data movement and compute improves overall throughput.
 */
template <uint32_t M_block_tiles, uint32_t N_block_tiles, typename TensorAccessorType>
void read_ternary_blocks_sync(
    const TensorAccessorType& ternary_a_accessor,
    const TensorAccessorType& ternary_b_accessor,
    const TensorShape2D& shape,
    DataflowBuffer& dfb_ternary_a,
    DataflowBuffer& dfb_ternary_b,
    uint32_t a_tile_size_bytes,
    uint32_t b_tile_size_bytes,
    uint32_t broadcast_ternary_b,
    uint32_t d0_start,
    uint32_t d0_end,
    uint32_t d1_start,
    uint32_t d1_end) {
    ASSERT(d0_end > d0_start);
    ASSERT(d1_end > d1_start);

    Noc noc;

    if (broadcast_ternary_b) {
        // Broadcast: read single row, push all at once
        dfb_ternary_b.reserve_back(N_block_tiles);
        uint32_t ternary_b_write_ptr = dfb_ternary_b.get_write_ptr();
        for (uint32_t n_tile_id = d1_start; n_tile_id < d1_end; n_tile_id++) {
            if (n_tile_id >= shape.logical_d1) {
                break;
            }
            noc.async_read(
                ternary_b_accessor,
                CoreLocalMem<uint32_t>(ternary_b_write_ptr),
                b_tile_size_bytes,
                {.page_id = n_tile_id},
                {});
            ternary_b_write_ptr += b_tile_size_bytes;
        }
        noc.async_read_barrier();
        dfb_ternary_b.push_back(N_block_tiles);
    } else {
        // No broadcast: read row-by-row (matches ternary_a pattern)
        uint32_t b_m_id = 0;
        uint32_t b_i = d0_start;
        for (; b_i < d0_end; b_i++, b_m_id++) {
            dfb_ternary_b.reserve_back(N_block_tiles);
            uint32_t ternary_b_write_ptr = dfb_ternary_b.get_write_ptr();
            for (uint32_t j = d1_start; j < d1_end; j++) {
                if (j >= shape.logical_d1) {
                    break;
                }
                if (b_i < shape.logical_d0) {
                    uint32_t tile_id = b_i * shape.logical_d1 + j;
                    noc.async_read(
                        ternary_b_accessor,
                        CoreLocalMem<uint32_t>(ternary_b_write_ptr),
                        b_tile_size_bytes,
                        {.page_id = tile_id},
                        {});
                }
                ternary_b_write_ptr += b_tile_size_bytes;
            }
            noc.async_read_barrier();
            dfb_ternary_b.push_back(N_block_tiles);
        }
        for (; b_m_id < M_block_tiles; b_m_id++) {
            dfb_ternary_b.reserve_back(N_block_tiles);
            dfb_ternary_b.push_back(N_block_tiles);
        }
    }

    uint32_t m_id = 0;
    uint32_t i = d0_start;
    for (; i < d0_end; i++, m_id++) {
        dfb_ternary_a.reserve_back(N_block_tiles);

        uint32_t ternary_a_write_ptr = dfb_ternary_a.get_write_ptr();
        for (uint32_t j = d1_start; j < d1_end; j++) {
            if (j >= shape.logical_d1) {
                // Do not move tile data into the DFB if tile is outside ternary/output tensor.
                // This can happen when ternary/output tensor shape is not a multiple of block sizes:
                // For instance, if tensor shape is (M_tiles=7, N_tiles=3), but block sizes are (M_block_tiles=4,
                // N_block_tiles=4)
                break;
            }
            if (i < shape.logical_d0) {
                uint32_t tile_id = i * shape.logical_d1 + j;
                noc.async_read(
                    ternary_a_accessor,
                    CoreLocalMem<uint32_t>(ternary_a_write_ptr),
                    a_tile_size_bytes,
                    {.page_id = tile_id},
                    {});
            }
            ternary_a_write_ptr += a_tile_size_bytes;
        }
        noc.async_read_barrier();

        dfb_ternary_a.push_back(N_block_tiles);
    }
    for (; m_id < M_block_tiles; m_id++) {
        dfb_ternary_a.reserve_back(N_block_tiles);
        dfb_ternary_a.push_back(N_block_tiles);
    }
}

template <uint32_t M_block_tiles, uint32_t N_block_tiles, typename TensorAccessorA>
void read_residual_block_sync(
    const TensorAccessorA& residual_accessor,
    const TensorShape2D& shape,
    DataflowBuffer& dfb_residual,
    uint32_t tile_size_bytes,
    uint32_t d0_start,
    uint32_t d0_end,
    uint32_t d1_start,
    uint32_t d1_end) {
    Noc noc;
#ifdef RES_ROWS_PER_BATCH
    constexpr uint32_t RPB = RES_ROWS_PER_BATCH;
#else
    constexpr uint32_t RPB = 1u;
#endif
    for (uint32_t m_id = 0; m_id < M_block_tiles; m_id += RPB) {
        const uint32_t rcnt = (m_id + RPB <= M_block_tiles) ? RPB : (M_block_tiles - m_id);
        const uint32_t batch_tiles = rcnt * N_block_tiles;
        dfb_residual.reserve_back(batch_tiles);
        uint32_t write_ptr = dfb_residual.get_write_ptr();
        bool issued_any = false;
        for (uint32_t r = 0; r < rcnt; ++r) {
            const uint32_t i = d0_start + m_id + r;
            if (i < d0_end && i < shape.logical_d0) {
                uint32_t row_ptr = write_ptr;
                for (uint32_t j = d1_start; j < d1_end; j++) {
                    if (j >= shape.logical_d1) {
                        break;
                    }
                    uint32_t tile_id = i * shape.logical_d1 + j;
                    noc.async_read(
                        residual_accessor, CoreLocalMem<uint32_t>(row_ptr), tile_size_bytes, {.page_id = tile_id}, {});
                    row_ptr += tile_size_bytes;
                    issued_any = true;
                }
            }
            write_ptr += N_block_tiles * tile_size_bytes;
        }
        if (issued_any) {
            noc.async_read_barrier();
        }
        dfb_residual.push_back(batch_tiles);
    }
}

/**
 * This write method is more granular, waiting on a row of output tiles
 * in the output DFB before writing those out, rather than waiting on the entire block.
 */
template <uint32_t M_block_tiles, uint32_t N_block_tiles, typename TensorAccessorType>
void write_block_sync_granular(
    const TensorAccessorType& tensor_accessor,
    const TensorShape2D& shape,
    DataflowBuffer& dfb_out,
    uint32_t tile_size_bytes,
    uint32_t d0_start,
    uint32_t d0_end,
    uint32_t d1_start,
    uint32_t d1_end) {
    Noc noc;
    for (uint32_t m_id = 0; m_id < M_block_tiles; m_id++) {
        dfb_out.wait_front(N_block_tiles);
        uint32_t m_tile = d0_start + m_id;
        if (m_tile < d0_end && m_tile < shape.logical_d0) {
            uint32_t out_read_ptr = dfb_out.get_read_ptr();
            for (uint32_t n_tile_id = d1_start; n_tile_id < d1_end; n_tile_id++) {
                if (n_tile_id >= shape.logical_d1) {
                    break;
                }
                uint32_t tile_id = m_tile * shape.logical_d1 + n_tile_id;
                noc.async_write(
                    CoreLocalMem<uint32_t>(out_read_ptr), tensor_accessor, tile_size_bytes, {}, {.page_id = tile_id});
                out_read_ptr += tile_size_bytes;
            }
        }
        // Drain this row's outstanding write-source reads out of the dfb_out L1 slot BEFORE pop_front
        // releases it back to the compute producer. Otherwise the producer can repack the freed slot while
        // the async writes are still in flight (WAR on the output DFB source) -> corrupt output.
        noc.async_writes_flushed();
        dfb_out.pop_front(N_block_tiles);
    }
}

/**
 * Helper: dispatch to correct tuple element using fold expression.
 * Each branch calls noc.async_write with the concrete TensorAccessor type.
 */
template <typename Tuple, size_t... Is>
FORCE_INLINE void write_tile_to_chunk(
    Noc noc,
    const Tuple& accessors,
    uint32_t chunk_idx,
    uint32_t tile_id,
    uint32_t read_ptr,
    uint32_t tile_size_bytes,
    std::index_sequence<Is...>) {
    // Fold expression: expands to if/else chain at compile time
    // Each branch calls noc.async_write with the concrete type (TensorAccessor<DSpec> dispatch preserved)
    ((chunk_idx == Is
          ? (noc.async_write(
                 CoreLocalMem<uint32_t>(read_ptr), std::get<Is>(accessors), tile_size_bytes, {}, {.page_id = tile_id}),
             void())
          : void()),
     ...);
}

/**
 * Write a block of output to a potentially padded tensor.
 * Skip writing when M >= logical_M or N >= logical_N
 *
 * Note: Unlike write_block_sync, this function takes a tuple of accessors, rather than a single accessor.
 */
template <
    uint32_t M_block_tiles,
    uint32_t N_block_tiles,
    uint32_t N_chunks,
    uint32_t N_tiles_per_chunk,
    typename... Accessors>
void write_block_sync_split(
    const std::tuple<Accessors...>& accessors,
    const TensorShape2D& chunk_shape,
    uint32_t read_ptr,
    uint32_t tile_size_bytes,
    uint32_t d0_start,
    uint32_t d0_end,
    uint32_t d1_start,
    uint32_t d1_end) {
    ASSERT(d0_end > d0_start);
    ASSERT(d1_end > d1_start);

    Noc noc;
    const uint32_t chunk_idx_start = d1_start / N_tiles_per_chunk;
    const uint32_t tile_idx_in_chunk_start = d1_start % N_tiles_per_chunk;

    for (uint32_t i = d0_start; i < d0_end; i++) {
        // Assumes that all chunks have same number of tiles on the M-axis
        if (i >= chunk_shape.logical_d0) {
            break;
        }

        uint32_t chunk_idx = chunk_idx_start;
        uint32_t tile_idx_in_chunk = tile_idx_in_chunk_start;

        for (uint32_t j = d1_start; j < d1_end; j++, tile_idx_in_chunk++) {
            // If we've reached the end of the current chunk, move to the next one
            if (tile_idx_in_chunk >= chunk_shape.logical_d1) {
                tile_idx_in_chunk = 0;
                chunk_idx++;  // Move to next chunk; if chunk is past last one then next branch will skip padding
            }

            // Skip padding
            if (chunk_idx >= N_chunks) {
                read_ptr += tile_size_bytes;
                continue;
            }

#ifdef OUT_SPLIT_HEADS_H
            constexpr uint32_t out_H = OUT_SPLIT_HEADS_H;
            constexpr uint32_t out_Ht = OUT_SPLIT_HEADS_HT;
            constexpr uint32_t out_hdt = OUT_SPLIT_HEADS_HDT;
            const uint32_t out_b = i / out_Ht;
            const uint32_t out_ht = i - out_b * out_Ht;
            const uint32_t out_h = tile_idx_in_chunk / out_hdt;
            const uint32_t out_hc = tile_idx_in_chunk - out_h * out_hdt;
            uint32_t tile_id_in_chunk = ((out_b * out_H + out_h) * out_Ht + out_ht) * out_hdt + out_hc;
#else
            uint32_t tile_id_in_chunk = i * chunk_shape.logical_d1 + tile_idx_in_chunk;
#endif

            // Compile-time dispatch preserving concrete types
            write_tile_to_chunk(
                noc,
                accessors,
                chunk_idx,
                tile_id_in_chunk,
                read_ptr,
                tile_size_bytes,
                std::index_sequence_for<Accessors...>{});
            read_ptr += tile_size_bytes;
        }
        // finish up incrementing read_ptr if (d1_end - d1_start) < N_block_tiles
        read_ptr += (N_block_tiles - (d1_end - d1_start)) * tile_size_bytes;
    }
    noc.async_writes_flushed();
}

/**
 * Variadic write method for split operation with N output tensors.
 * Takes the tuple directly, preserving concrete TensorAccessor<DSpec> types for noc_async_write_tile.
 */
template <
    uint32_t M_block_tiles,
    uint32_t N_block_tiles,
    uint32_t N_chunks,
    uint32_t N_tiles_per_chunk,
    typename... Accessors>
void write_block_sync_granular_split(
    const std::tuple<Accessors...>& accessors,
    const TensorShape2D& chunk_shape,
    DataflowBuffer& dfb_out,
    uint32_t tile_size_bytes,
    uint32_t d0_start,
    uint32_t d0_end,
    uint32_t d1_start,
    uint32_t d1_end) {
    Noc noc;
    const uint32_t chunk_idx_start = d1_start / N_tiles_per_chunk;
    const uint32_t tile_idx_in_chunk_start = d1_start % N_tiles_per_chunk;

    for (uint32_t m_id = 0; m_id < M_block_tiles; m_id++) {
        dfb_out.wait_front(N_block_tiles);
        uint32_t m_tile = d0_start + m_id;
        if (m_tile < d0_end && m_tile < chunk_shape.logical_d0) {
            uint32_t out_read_ptr = dfb_out.get_read_ptr();

            uint32_t chunk_idx = chunk_idx_start;
            uint32_t tile_idx_in_chunk = tile_idx_in_chunk_start;

            for (uint32_t n_tile_id = d1_start; n_tile_id < d1_end; n_tile_id++, tile_idx_in_chunk++) {
                // If we've reached the end of the current chunk, move to the next one
                if (tile_idx_in_chunk >= chunk_shape.logical_d1) {
                    tile_idx_in_chunk = 0;
                    chunk_idx++;  // Move to next chunk; if chunk is past last one then next branch will skip padding
                }

                if (chunk_idx >= N_chunks) {
                    break;
                }

#ifdef OUT_SPLIT_HEADS_H
                constexpr uint32_t out_H = OUT_SPLIT_HEADS_H;
                constexpr uint32_t out_Ht = OUT_SPLIT_HEADS_HT;
                constexpr uint32_t out_hdt = OUT_SPLIT_HEADS_HDT;
                const uint32_t out_b = m_tile / out_Ht;
                const uint32_t out_ht = m_tile - out_b * out_Ht;
                const uint32_t out_h = tile_idx_in_chunk / out_hdt;
                const uint32_t out_hc = tile_idx_in_chunk - out_h * out_hdt;
                uint32_t tile_id = ((out_b * out_H + out_h) * out_Ht + out_ht) * out_hdt + out_hc;
#else
                uint32_t tile_id = m_tile * chunk_shape.logical_d1 + tile_idx_in_chunk;
#endif
                // Compile-time dispatch preserving concrete types
                write_tile_to_chunk(
                    noc,
                    accessors,
                    chunk_idx,
                    tile_id,
                    out_read_ptr,
                    tile_size_bytes,
                    std::index_sequence_for<Accessors...>{});

                out_read_ptr += tile_size_bytes;
            }
        }
        // Flush this row's write-source reads out of the dfb_out slot before releasing it (same WAR on the
        // output DFB as write_block_sync_granular above).
        noc.async_writes_flushed();
        dfb_out.pop_front(N_block_tiles);
    }
}
