// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// [sdpa_decode_lse] K from V (SDPA_LSE_K_FROM_V = bitmask of the head-dim tiles read from the K cache).
//
// Gemma 4's global layers tie K and V to one projection (attention_k_eq_v): K = rope(k_norm(x)), V = v_norm(x), and
// both norms divide x by the same RMS, so K = V * w_k (w_k the k_norm weight) on every head dim proportional RoPE
// leaves unrotated. The caller folds w_k into Q on those dims (Q' = Q * s, s = 1 on the rotated dims): Q' . [K on
// the rotated tiles, V elsewhere] = Q . K. This reads every V tile and only the masked K tiles from DRAM, and fills
// the K chunk's other tiles from the V tiles in L1, so the compute kernel sees the same K^T chunk layout as read_k
// writes. Paged, non-multicast K, K and V caches of one shape and dtype only (the op refuses anything else).
#pragma once

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/endpoints.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "ttnn/cpp/ttnn/operations/transformer/sdpa_decode/device/kernels/dataflow/dataflow_common.hpp"

template <
    uint32_t cb_k_in,
    uint32_t cb_v_in,
    uint32_t DHt,
    uint32_t num_kv_heads,
    uint32_t block_size_t,
    uint32_t tile_bytes,
    uint32_t barrier_threshold,
    bool is_page_table_sharded,
    uint32_t capacity_t,
    uint32_t k_tile_mask,
    typename KReaderType,
    typename VReaderType>
void read_k_from_v(
    uint32_t Sk_chunk_t_dynamic,
    uint32_t cur_head,
    uint32_t k_chunk_start_row_num,
    const KReaderType& k_reader,
    const VReaderType& v_reader,
    volatile tt_l1_ptr uint16_t* page_table_ptr_u16,
    volatile tt_l1_ptr uint32_t* page_table_ptr_u32,
    uint32_t& barrier_count) {
    static_assert(DHt <= 32 && k_tile_mask != 0 && (k_tile_mask >> DHt) == 0, "k_tile_mask names K tiles of the head");
    Noc noc;
    CircularBuffer cb_k(cb_k_in);
    CircularBuffer cb_v(cb_v_in);
    const uint32_t chunk_tiles = Sk_chunk_t_dynamic * DHt;
    cb_k.reserve_back(chunk_tiles);
    cb_v.reserve_back(chunk_tiles);
    const uint32_t k_base = cb_k.get_write_ptr();
    const uint32_t v_base = cb_v.get_write_ptr();
    barrier_count = 0;

    // 1. DRAM: every V tile (row-major, as read_v writes it) and the masked K tiles (K^T: column d at
    //    d * Sk_chunk_t_dynamic, as read_k writes it). K and V share one page layout, so one tile id serves both.
    for (uint32_t row = 0; row < Sk_chunk_t_dynamic; ++row) {
        const uint32_t virtual_row = k_chunk_start_row_num + row;
        const uint32_t tile_id =
            (is_page_table_sharded)
                ? virtual_seq_tile_id_to_physical_tile_id<uint16_t, num_kv_heads, block_size_t, DHt, capacity_t>(
                      virtual_row, cur_head, page_table_ptr_u16)
                : virtual_seq_tile_id_to_physical_tile_id<uint32_t, num_kv_heads, block_size_t, DHt, capacity_t>(
                      virtual_row, cur_head, page_table_ptr_u32);
        for (uint32_t col = 0; col < DHt; ++col) {
            noc.async_read(
                v_reader,
                CoreLocalMem<uint32_t>(v_base + (row * DHt + col) * tile_bytes),
                tile_bytes,
                {.page_id = tile_id + col},
                {});
            if (++barrier_count == barrier_threshold) {
                noc.async_read_barrier();
                barrier_count = 0;
            }
            if ((k_tile_mask >> col) & 1u) {
                noc.async_read(
                    k_reader,
                    CoreLocalMem<uint32_t>(k_base + (col * Sk_chunk_t_dynamic + row) * tile_bytes),
                    tile_bytes,
                    {.page_id = tile_id + col},
                    {});
                if (++barrier_count == barrier_threshold) {
                    noc.async_read_barrier();
                    barrier_count = 0;
                }
            }
        }
    }
    noc.async_read_barrier();

    // 2. L1: the unmasked K tiles from this core's V tiles.
    const uint8_t noc_id = noc.get_noc_id();
    const uint32_t my_noc_x = my_x[noc_id];
    const uint32_t my_noc_y = my_y[noc_id];
    UnicastEndpoint self;
    barrier_count = 0;
    for (uint32_t row = 0; row < Sk_chunk_t_dynamic; ++row) {
        for (uint32_t col = 0; col < DHt; ++col) {
            if ((k_tile_mask >> col) & 1u) {
                continue;
            }
            noc.async_read(
                self,
                CoreLocalMem<uint32_t>(k_base + (col * Sk_chunk_t_dynamic + row) * tile_bytes),
                tile_bytes,
                {.noc_x = my_noc_x, .noc_y = my_noc_y, .addr = v_base + (row * DHt + col) * tile_bytes},
                {});
            if (++barrier_count == barrier_threshold) {
                noc.async_read_barrier();
                barrier_count = 0;
            }
        }
    }
    noc.async_read_barrier();
    cb_k.push_back(chunk_tiles);
    cb_v.push_back(chunk_tiles);
}
