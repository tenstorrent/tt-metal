// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"

namespace {

// Zero invalid K-padding lanes [k_tail, 32) in a 32x32 FP32 tile (4 row-major 16x16 faces)
// so non-zero padding in raw weights cannot inflate Ozaki column scales or matmul sums.
FORCE_INLINE void zero_fp32_tile_k_padding(uint32_t tile_l1_addr, uint32_t k_tail) {
    auto* tile = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile_l1_addr);
#if TRANSPOSE_B
    if (k_tail < 16u) {
        for (uint32_t row = 0; row < 16u; ++row) {
            const uint32_t row_off = row * 16u;
            for (uint32_t col = k_tail; col < 16u; ++col) {
                tile[row_off + col] = 0u;
                tile[512u + row_off + col] = 0u;
            }
        }
        for (uint32_t idx = 256u; idx < 512u; ++idx) {
            tile[idx] = 0u;
            tile[512u + idx] = 0u;
        }
    } else {
        const uint32_t col_start = k_tail - 16u;
        for (uint32_t row = 0; row < 16u; ++row) {
            const uint32_t row_off = row * 16u;
            for (uint32_t col = col_start; col < 16u; ++col) {
                tile[256u + row_off + col] = 0u;
                tile[768u + row_off + col] = 0u;
            }
        }
    }
#else
    if (k_tail < 16u) {
        const uint32_t face_start = k_tail * 16u;
        for (uint32_t idx = face_start; idx < 256u; ++idx) {
            tile[idx] = 0u;
            tile[256u + idx] = 0u;
        }
        for (uint32_t idx = 512u; idx < 1024u; ++idx) {
            tile[idx] = 0u;
        }
    } else {
        const uint32_t face_start = (k_tail - 16u) * 16u;
        for (uint32_t idx = face_start; idx < 256u; ++idx) {
            tile[512u + idx] = 0u;
            tile[768u + idx] = 0u;
        }
    }
#endif
}

}  // namespace

void kernel_main() {
    const uint32_t weight_addr = get_arg_val<uint32_t>(0);
    const uint32_t tile_start = get_arg_val<uint32_t>(1);
    const uint32_t num_tiles = get_arg_val<uint32_t>(2);

    constexpr uint32_t k_tiles = get_compile_time_arg_val(0);
    constexpr uint32_t n_tiles = get_compile_time_arg_val(1);
    constexpr uint32_t k_tail = get_compile_time_arg_val(2);

    constexpr auto weight_accessor_args = TensorAccessorArgs<3>();
    const auto weight_accessor = TensorAccessor(weight_accessor_args, weight_addr);

    constexpr uint32_t cb_weight_in = 0;
    constexpr uint32_t kCbPages = 32u;
    constexpr uint32_t kStreamChunk = 16u;
    const uint32_t tile_bytes = get_local_cb_interface(cb_weight_in).fifo_page_size;

    Noc noc;
    DataflowBuffer weight_in_cb(cb_weight_in);

    const uint32_t tiles_per_batch = k_tiles * n_tiles;
#if !TRANSPOSE_B
    if constexpr (k_tail == 0u) {
        (void)tiles_per_batch;
        (void)k_tiles;
        (void)n_tiles;
    }
#endif

    uint32_t wr_slot = 0;
    uint32_t tile_off = 0;
    while (tile_off < num_tiles) {
        const uint32_t remaining = num_tiles - tile_off;
        const uint32_t contiguous_to_end = kCbPages - wr_slot;
        uint32_t chunk = (remaining < kStreamChunk) ? remaining : kStreamChunk;
        if (contiguous_to_end < chunk) {
            chunk = contiguous_to_end;
        }

        weight_in_cb.reserve_back(chunk);
        for (uint32_t i = 0; i < chunk; ++i) {
            const uint32_t flat_t = tile_start + tile_off + i;
#if TRANSPOSE_B
            const uint32_t batch = flat_t / tiles_per_batch;
            const uint32_t rem = flat_t - batch * tiles_per_batch;
            const uint32_t k_tile = rem / n_tiles;
            const uint32_t col = rem - k_tile * n_tiles;
            const uint32_t page_id = (batch * n_tiles + col) * k_tiles + k_tile;
#else
            const uint32_t page_id = flat_t;
#endif
            noc.async_read(
                weight_accessor,
                weight_in_cb,
                tile_bytes,
                {.page_id = page_id},
                {.offset_bytes = i * tile_bytes});
        }
        noc.async_read_barrier();
        if constexpr (k_tail != 0u) {
            const uint32_t base_write_addr = weight_in_cb.get_write_ptr();
            for (uint32_t i = 0; i < chunk; ++i) {
                const uint32_t flat_t = tile_start + tile_off + i;
                const uint32_t rem = flat_t % tiles_per_batch;
                const uint32_t k_tile = rem / n_tiles;
                if (k_tile + 1u == k_tiles) {
                    zero_fp32_tile_k_padding(base_write_addr + i * tile_bytes, k_tail);
                }
            }
        }
        weight_in_cb.push_back(chunk);

        wr_slot = (wr_slot + chunk) & (kCbPages - 1u);
        tile_off += chunk;
    }
}
