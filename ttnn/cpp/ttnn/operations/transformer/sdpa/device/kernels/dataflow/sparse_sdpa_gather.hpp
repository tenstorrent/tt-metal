// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// Shared helpers for the dual-NoC K gather. The reader and writer each gather one half of every K chunk on
// their own (factory-assigned) NoC into the same shared cb_k_rm L1. Include after dataflow_api.h and
// experimental_device_api.hpp (the reader/writer already do).
#pragma once

#include <stdint.h>
#include <type_traits>
#include "api/tile_constants.h"
#include "ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels/sparse_sdpa_common.hpp"

#include "block_cyclic_remap.hpp"  // tt::block_cyclic::logical_to_physical_page (invP remap, rows)

namespace sparse_sdpa {

// Per-NoC trid-ring depths for each gather half. Raw tiled rows favor a shallow ring; packed scaled rows
// benefit from more outstanding reads because each transfer is smaller and has reconstruction work to overlap.
constexpr uint32_t K_TRID_RING = 4;
constexpr uint32_t SCALED_K_TRID_RING = 8;

// Offset, in tile elements, of column zero for a logical row in the four-face tile layout.
FORCE_INLINE uint32_t tile_col0_offset(uint32_t row) {
    const uint32_t face_row = row % tt::constants::FACE_HEIGHT;
    const uint32_t face_row_group = row / tt::constants::FACE_HEIGHT;
    constexpr uint32_t face_columns = tt::constants::TILE_WIDTH / tt::constants::FACE_WIDTH;
    return face_row_group * face_columns * tt::constants::FACE_HW + face_row * tt::constants::FACE_WIDTH;
}

// Scale broadcast tiles: FP32 for the two-pass dequant; FP16 bits (scale * 2^FUSED_DEQUANT_EXP_OFFSET, see
// sparse_sdpa_common.hpp) when compute fuses tilize x scale (the FUSED_DEQUANT compile-time arg).
template <bool FusedDequant>
using scale_elem_t = std::conditional_t<FusedDequant, uint16_t, uint32_t>;

// Copy the per-block scales of packed rows [row_begin, row_end) into column 0 of the scale broadcast tiles.
template <uint32_t ScaleBlocks, bool FusedDequant>
FORCE_INLINE void scatter_packed_scales(
    uint32_t packed_l1,
    uint32_t scale_tiles_l1,
    uint32_t row_begin,
    uint32_t row_end,
    uint32_t packed_row_bytes,
    uint32_t latent_row_bytes) {
    volatile tt_l1_ptr uint32_t* packed = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(packed_l1);
    volatile tt_l1_ptr scale_elem_t<FusedDequant>* scale_tiles =
        reinterpret_cast<volatile tt_l1_ptr scale_elem_t<FusedDequant>*>(scale_tiles_l1);
    const uint32_t packed_row_words = packed_row_bytes / sizeof(uint32_t);
    const uint32_t latent_row_words = latent_row_bytes / sizeof(uint32_t);
    for (uint32_t row = row_begin; row < row_end; ++row) {
        const uint32_t tile_row_offset = tile_col0_offset(row);
        volatile tt_l1_ptr uint32_t* row_scales = packed + row * packed_row_words + latent_row_words;
        for (uint32_t block = 0; block < ScaleBlocks; ++block) {
            const uint32_t element = block * tt::constants::TILE_HW + tile_row_offset;
            if constexpr (FusedDequant) {
                scale_tiles[element] = fused_dequant_fp16_scale(row_scales[block]);
            } else {
                scale_tiles[element] = row_scales[block];
            }
        }
    }
}

// Zero column 0 of the scale broadcast tiles for rows [row_begin, row_end) (the padded slab suffix).
template <uint32_t ScaleBlocks, bool FusedDequant>
FORCE_INLINE void clear_scale_rows(uint32_t scale_tiles_l1, uint32_t row_begin, uint32_t row_end) {
    volatile tt_l1_ptr scale_elem_t<FusedDequant>* scale_tiles =
        reinterpret_cast<volatile tt_l1_ptr scale_elem_t<FusedDequant>*>(scale_tiles_l1);
    for (uint32_t row = row_begin; row < row_end; ++row) {
        const uint32_t tile_row_offset = tile_col0_offset(row);
        for (uint32_t block = 0; block < ScaleBlocks; ++block) {
            scale_tiles[block * tt::constants::TILE_HW + tile_row_offset] = 0;
        }
    }
}

template <
    bool BlockCyclic,
    uint32_t ChunkLocal,
    uint32_t Sp,
    uint32_t ShardStrideGap,
    uint32_t SlabStrideGap,
    uint32_t RingDepth,
    typename Accessor>
FORCE_INLINE void trid_ring_gather(
    Noc& noc,
    const Accessor& kv,
    uint32_t dst_l1,
    volatile tt_l1_ptr uint32_t* idx_ptr,
    uint32_t base,
    uint32_t lo,
    uint32_t hi,
    uint32_t k_row_bytes,
    uint32_t page_offset) {
    constexpr uint32_t D = RingDepth;
    const UnicastEndpoint local_l1;
    const uint32_t cnt = hi - lo;
    for (uint32_t i = 0; i < cnt; ++i) {
        const uint32_t p = lo + i;
        const uint32_t trid = (i % D) + 1;
        if (i >= D) {
            experimental::async_read_barrier_with_trid(noc, trid);  // free this trid slot before reuse
        }
        experimental::set_read_trid(noc, trid);
        const uint32_t page =
            tt::block_cyclic::logical_to_physical_page<BlockCyclic, ChunkLocal, Sp, ShardStrideGap, SlabStrideGap>(
                idx_ptr[base + p]);
        noc.async_read(kv, local_l1, k_row_bytes, {.page_id = page_offset + page}, {.addr = dst_l1 + p * k_row_bytes});
    }
    const uint32_t to_drain = (cnt < D) ? cnt : D;
    for (uint32_t d = 0; d < to_drain; ++d) {
        experimental::async_read_barrier_with_trid(noc, ((cnt - to_drain + d) % D) + 1);
    }
    experimental::set_read_trid(noc, 0);  // restore untagged
}

// Paged TILE latent cache (SparsePagedKV): gather a chunk's pools straight into the recipe K CB's K^T layout (tile
// (d, kt) at d * k_tiles + kt). Pool g covers chunk rows [pool g, pool (g + 1)): `pool` consecutive ids starting at a
// pool-aligned id, i.e. `pool` rows of one 16-row face in the source block and in the destination tile, so each
// (tile, face column) is one read of pool * 32 contiguous bytes. Tiles d = d_first, d_first + d_step, ... (the reader
// and the writer split them by parity). Pools whose first id is a sentinel or past the user's blocks are skipped (the
// reader zeroes them). Pages: cache tile (block, d) = page block * d_tiles + d; page_offset = slot_block0 * d_tiles.
template <uint32_t pool, uint32_t d_tiles, uint32_t k_tiles, uint32_t blocks_per_seq, typename Accessor>
FORCE_INLINE void paged_pool_gather(
    Noc& noc,
    const Accessor& cache,
    uint32_t dst_l1,
    volatile tt_l1_ptr uint32_t* idx_ptr,
    uint32_t base,
    uint32_t n_pools,
    uint32_t page_offset,
    uint32_t d_first,
    uint32_t d_step) {
    constexpr uint32_t tile_bytes = tt::constants::TILE_HW * sizeof(uint16_t);
    constexpr uint32_t face_bytes = tt::constants::FACE_HW * sizeof(uint16_t);
    constexpr uint32_t run_bytes = pool * tt::constants::FACE_WIDTH * sizeof(uint16_t);
    static_assert(tt::constants::FACE_HEIGHT % pool == 0, "a pool stays inside one tile face");
    for (uint32_t g = 0; g < n_pools; ++g) {
        const uint32_t r = g * pool;  // chunk-local key row
        const uint32_t id0 = idx_ptr[base + r];
        const uint32_t block = id0 / tt::constants::TILE_HEIGHT;
        if (id0 == 0xFFFFFFFFu || block >= blocks_per_seq) {
            continue;
        }
        const uint32_t src_off = tile_col0_offset(id0 % tt::constants::TILE_HEIGHT) * sizeof(uint16_t);
        const uint32_t dst_off = tile_col0_offset(r % tt::constants::TILE_HEIGHT) * sizeof(uint16_t);
        const uint32_t kt = r / tt::constants::TILE_HEIGHT;
        for (uint32_t d = d_first; d < d_tiles; d += d_step) {
            const uint32_t dst_tile = dst_l1 + (d * k_tiles + kt) * tile_bytes;
            for (uint32_t fc = 0; fc < 2; ++fc) {
                noc.async_read(
                    cache,
                    CoreLocalMem<uint32_t>(dst_tile + dst_off + fc * face_bytes),
                    run_bytes,
                    {.page_id = page_offset + block * d_tiles + d, .offset_bytes = src_off + fc * face_bytes},
                    {});
            }
        }
    }
}

// Zero key rows [valid, k_tiles * 32) of a gathered paged chunk in the K^T layout, and every pool below `valid` that
// the gather skipped (a sentinel or an id past the user's blocks): masked keys must be finite (zeros).
template <uint32_t pool, uint32_t d_tiles, uint32_t k_tiles, uint32_t blocks_per_seq>
FORCE_INLINE void paged_zero_rows(
    uint32_t dst_l1, volatile tt_l1_ptr uint32_t* idx_ptr, uint32_t base, uint32_t valid) {
    constexpr uint32_t tile_words = tt::constants::TILE_HW / 2;
    constexpr uint32_t face_words = tt::constants::FACE_HW / 2;
    constexpr uint32_t row_words = tt::constants::FACE_WIDTH / 2;
    volatile tt_l1_ptr uint32_t* z = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_l1);
    const auto zero_rows = [&](uint32_t r0, uint32_t r1) {  // key rows [r0, r1) inside one tile row
        const uint32_t kt = r0 / tt::constants::TILE_HEIGHT;
        for (uint32_t d = 0; d < d_tiles; ++d) {
            volatile tt_l1_ptr uint32_t* tile = z + (d * k_tiles + kt) * tile_words;
            for (uint32_t r = r0; r < r1; ++r) {
                const uint32_t off = tile_col0_offset(r % tt::constants::TILE_HEIGHT) / 2;
                for (uint32_t fc = 0; fc < 2; ++fc) {
                    for (uint32_t w = 0; w < row_words; ++w) {
                        tile[off + fc * face_words + w] = 0;
                    }
                }
            }
        }
    };
    for (uint32_t r = valid; r < k_tiles * tt::constants::TILE_HEIGHT;) {
        const uint32_t tile_end = (r / tt::constants::TILE_HEIGHT + 1) * tt::constants::TILE_HEIGHT;
        zero_rows(r, tile_end);
        r = tile_end;
    }
    for (uint32_t r = 0; r < valid; r += pool) {
        const uint32_t id0 = idx_ptr[base + r];
        if (id0 == 0xFFFFFFFFu || id0 / tt::constants::TILE_HEIGHT >= blocks_per_seq) {
            zero_rows(r, r + pool < valid ? r + pool : valid);
        }
    }
    // Complete the stores before the push.
    (void)z[d_tiles * k_tiles * tile_words - 1];
}

}  // namespace sparse_sdpa
