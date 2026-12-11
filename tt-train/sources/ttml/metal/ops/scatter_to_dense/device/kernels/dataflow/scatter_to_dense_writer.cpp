// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Writes a dense [N, 1, S, local_V] TILE bf16 tensor that is zero except at each row's ids in this device's window.
// A work unit is one 32-row block (tile row) times one chunk of up to `chunk_tiles` output tiles: the chunk buffer in
// L1 stays zero between units, the unit's ids that land in it are patched in, its tiles written, and the patched
// positions cleared again once the writes complete.

#include <cstdint>
#include <cstring>

#include "api/dataflow/dataflow_api.h"
#include "tt-train/sources/ttml/metal/common/dataflow_utils.hpp"

namespace {

// a + b in bf16, rounded to nearest even (only reached when two ids of a row hit the same column).
inline uint16_t add_bf16(uint16_t a, uint16_t b) {
    const float s = bfloat16_to_float(a) + bfloat16_to_float(b);
    uint32_t bits;
    std::memcpy(&bits, &s, sizeof(bits));
    bits += 0x7FFFU + ((bits >> 16) & 1U);
    return static_cast<uint16_t>(bits >> 16);
}

}  // namespace

void kernel_main() {
    using namespace tt::constants;

    uint32_t arg = 0U;
    const uint32_t out_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t ids_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t values_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t start_unit = get_arg_val<uint32_t>(arg++);
    const uint32_t num_units = get_arg_val<uint32_t>(arg++);
    const uint32_t first_v = get_arg_val<uint32_t>(arg++);
    const uint32_t last_v = get_arg_val<uint32_t>(arg++);

    constexpr uint32_t Wt = get_compile_time_arg_val(0);
    constexpr uint32_t chunk_tiles = get_compile_time_arg_val(1);
    constexpr uint32_t n_chunks = get_compile_time_arg_val(2);
    constexpr uint32_t k = get_compile_time_arg_val(3);
    constexpr uint32_t ids_page_bytes = get_compile_time_arg_val(4);
    constexpr auto out_args = TensorAccessorArgs<5>();
    constexpr auto ids_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();

    constexpr uint32_t cb_ids = tt::CBIndex::c_0;
    constexpr uint32_t cb_chunk = tt::CBIndex::c_2;
    constexpr uint32_t cb_patched = tt::CBIndex::c_3;

    constexpr uint32_t block_ids = TILE_HEIGHT * k;  // ids of one 32-row block
    constexpr uint32_t block_bytes = block_ids * sizeof(uint32_t);
    constexpr uint32_t blocks_per_page = ids_page_bytes / block_bytes;

    const uint32_t tile_bytes = get_tile_size(cb_chunk);
    const auto out_gen = TensorAccessor(out_args, out_addr, tile_bytes);
    const auto ids_gen = TensorAccessor(ids_args, ids_addr, ids_page_bytes);
#ifdef HAS_VALUES
    constexpr auto values_args = TensorAccessorArgs<ids_args.next_compile_time_args_offset()>();
    const auto values_gen = TensorAccessor(values_args, values_addr, tile_bytes);
#else
    (void)values_addr;
#endif

    const uint32_t ids_l1 = get_write_ptr(cb_ids);
    const uint32_t chunk_l1 = get_write_ptr(cb_chunk);
    auto* ids = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ids_l1);
    auto* chunk = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(chunk_l1);
    auto* patched = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_patched));
#ifdef HAS_VALUES
    constexpr uint32_t cb_values = tt::CBIndex::c_1;
    const uint32_t values_l1 = get_write_ptr(cb_values);
    auto* values = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(values_l1);
#endif

    auto* chunk_words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(chunk_l1);
    for (uint32_t i = 0; i < chunk_tiles * tile_bytes / sizeof(uint32_t); ++i) {
        chunk_words[i] = 0U;
    }

    uint32_t loaded_block = 0xFFFFFFFFU;
    for (uint32_t u = start_unit; u < start_unit + num_units; ++u) {
        const uint32_t block = u / n_chunks;
        const uint32_t ch = u % n_chunks;
        if (block != loaded_block) {
            noc_async_read(
                ids_gen.get_noc_addr(block / blocks_per_page, (block % blocks_per_page) * block_bytes),
                ids_l1,
                block_bytes);
#ifdef HAS_VALUES
            noc_async_read(values_gen.get_noc_addr(block), values_l1, tile_bytes);
#endif
            noc_async_read_barrier();
            loaded_block = block;
        }
        const uint32_t first_tile = ch * chunk_tiles;
        const uint32_t ntiles = (Wt - first_tile) < chunk_tiles ? (Wt - first_tile) : chunk_tiles;
        const uint32_t col0 = first_v + first_tile * TILE_WIDTH;  // global id of the chunk's first column
        const uint32_t col1 = col0 + ntiles * TILE_WIDTH;
        uint32_t num_patched = 0U;
        for (uint32_t e = 0; e < block_ids; ++e) {
            const uint32_t id = ids[e];
            if (id < col0 || id >= col1 || id >= last_v) {
                continue;
            }
            const uint32_t c = id - col0;
            const uint32_t h = e / k;
            const uint32_t idx = (c / TILE_WIDTH) * (TILE_HEIGHT * TILE_WIDTH) + get_tilized_idx(h, c % TILE_WIDTH);
#ifdef HAS_VALUES
            const uint16_t v = values[get_tilized_idx(h, e % k)];
#else
            const uint16_t v = 0x3F80U;  // 1.0
#endif
            const uint16_t old = chunk[idx];
            chunk[idx] = old == 0U ? v : add_bf16(old, v);
            patched[num_patched++] = idx;
        }
        const uint32_t out_tile = block * Wt + first_tile;
        for (uint32_t t = 0; t < ntiles; ++t) {
            noc_async_write(chunk_l1 + t * tile_bytes, out_gen.get_noc_addr(out_tile + t), tile_bytes);
        }
        noc_async_write_barrier();
        for (uint32_t i = 0; i < num_patched; ++i) {
            chunk[patched[i]] = 0U;
        }
    }
}
