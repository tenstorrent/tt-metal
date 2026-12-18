// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
#include "api/tensor/tensor_accessor.h"

namespace {

template <uint32_t AccessorOffset>
inline uint32_t read_u32_metadata(Noc& noc, const CircularBuffer& scratch, uint32_t address) {
    constexpr auto args = TensorAccessorArgs<AccessorOffset>();
    const auto metadata = TensorAccessor(args, address);
    noc.async_read(metadata, scratch, sizeof(uint32_t), {.page_id = 0}, {.offset_bytes = 0});
    noc.async_read_barrier();
    invalidate_l1_cache();
    return CoreLocalMem<volatile uint32_t>(scratch.get_write_ptr())[0];
}

// Copy rows [row_lo, row_hi) of one 32x32 bfloat8_b tile from `src` into `dst`.
// In TT's bfloat8_b tile layout each 16x16 face row has its own independent 1-byte exponent
// (64 bytes total: faces 0, 1, 2, 3) and 16-byte mantissa row (1024 bytes total: 256 bytes/face),
// so row-level splicing is bit-exact with zero requantization.
inline void splice_bfp8_tile_rows(
    volatile uint8_t* dst, const volatile uint8_t* src, uint32_t row_lo, uint32_t row_hi) {
    // Band 0 (rows 0..15): faces 0 & 1; band 1 (rows 16..31): faces 2 & 3.
    for (uint32_t band = 0; band < 2; ++band) {
        const uint32_t band_start = band * 16;
        const uint32_t lo = row_lo > band_start ? (row_lo - band_start < 16 ? row_lo - band_start : 16) : 0;
        const uint32_t hi = row_hi > band_start ? (row_hi - band_start < 16 ? row_hi - band_start : 16) : 0;
        if (lo >= hi) {
            continue;
        }
        const uint32_t n = hi - lo;
        const uint32_t exp_base = band * 32;
        for (uint32_t i = 0; i < n; ++i) {
            dst[exp_base + lo + i] = src[exp_base + lo + i];
            dst[exp_base + 16 + lo + i] = src[exp_base + 16 + lo + i];
        }
        const uint32_t man_base = 64 + band * 512 + lo * 16;
        const uint32_t bytes = n * 16;
        for (uint32_t i = 0; i < bytes; ++i) {
            dst[man_base + i] = src[man_base + i];
            dst[man_base + 256 + i] = src[man_base + 256 + i];
        }
    }
}

template <bool HasMeta>
void run_ring_writer() {
    constexpr uint32_t cb_src_id = get_compile_time_arg_val(0);
    constexpr uint32_t cb_dst_id = get_compile_time_arg_val(1);
    // [2] is has_meta (consumed as HasMeta).
    constexpr uint32_t cb_meta_id = get_compile_time_arg_val(3);
    constexpr uint32_t sp_factor = get_compile_time_arg_val(4);
    constexpr uint32_t num_slots = get_compile_time_arg_val(5);
    constexpr auto src_args = TensorAccessorArgs<6>();
    constexpr auto dst_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();

    const uint32_t layer_idx = get_common_arg_val<uint32_t>(0);
    const uint32_t num_layers = get_common_arg_val<uint32_t>(1);
    const uint32_t Wt = get_common_arg_val<uint32_t>(2);
    const uint32_t cache_Ht = get_common_arg_val<uint32_t>(3);
    // [4]=slot_idx, [5]=kv_actual_global, [6]=valid_global (values if !HasMeta, DRAM addrs if HasMeta).
    const uint32_t input_Ht = get_common_arg_val<uint32_t>(7);
    const uint32_t src_addr = get_common_arg_val<uint32_t>(8);
    const uint32_t dst_addr = get_common_arg_val<uint32_t>(9);

    const uint32_t col_start = get_arg_val<uint32_t>(0);
    const uint32_t col_count = get_arg_val<uint32_t>(1);

    Noc noc;

    uint32_t slot_idx;
    uint32_t chunk_start;
    uint32_t chunk_end;
    if constexpr (HasMeta) {
        constexpr uint32_t kMetaOffset = dst_args.next_compile_time_args_offset();
        CircularBuffer cb_meta(cb_meta_id);
        cb_meta.reserve_back(1);
        slot_idx = read_u32_metadata<kMetaOffset>(noc, cb_meta, get_common_arg_val<uint32_t>(4));
        chunk_start = read_u32_metadata<kMetaOffset>(noc, cb_meta, get_common_arg_val<uint32_t>(5));
        chunk_end = read_u32_metadata<kMetaOffset>(noc, cb_meta, get_common_arg_val<uint32_t>(6));
        cb_meta.push_back(1);
    } else {
        slot_idx = get_common_arg_val<uint32_t>(4);
        chunk_start = get_common_arg_val<uint32_t>(5);
        chunk_end = get_common_arg_val<uint32_t>(6);
    }

    constexpr uint32_t kTileH = 32;
    if (chunk_end <= chunk_start || col_count == 0 || slot_idx >= num_slots || chunk_start % kTileH != 0 ||
        chunk_end - chunk_start > input_Ht * kTileH) {
        return;
    }
    const uint32_t ring_size = cache_Ht * kTileH;

    const uint32_t tail_start =
        (chunk_end > ring_size && chunk_end - ring_size > chunk_start) ? (chunk_end - ring_size) : chunk_start;

    const uint32_t first_src_tile = (tail_start - chunk_start) / kTileH;
    const uint32_t last_src_tile = (chunk_end - 1 - chunk_start) / kTileH;

    const uint32_t batch_idx = slot_idx * num_layers + layer_idx;
    const uint32_t dst_base_tile = batch_idx * cache_Ht * Wt;

    const auto src_accessor = TensorAccessor(src_args, src_addr);
    const auto dst_accessor = TensorAccessor(dst_args, dst_addr);

    CircularBuffer cb_src(cb_src_id);
    CircularBuffer cb_dst(cb_dst_id);
    const uint32_t page_bytes = get_local_cb_interface(cb_src_id).fifo_page_size;

    cb_src.reserve_back(1);
    cb_dst.reserve_back(1);
    const uint32_t src_l1 = cb_src.get_write_ptr();
    const uint32_t dst_l1 = cb_dst.get_write_ptr();

    for (uint32_t src_tile = first_src_tile; src_tile <= last_src_tile; ++src_tile) {
        const uint32_t tile_global_start = chunk_start + src_tile * kTileH;
        const uint32_t keep_lo = tile_global_start < tail_start ? (tail_start - tile_global_start) : 0;
        const uint32_t keep_hi = tile_global_start + kTileH > chunk_end ? (chunk_end - tile_global_start) : kTileH;
        const uint32_t dst_tile_row = (tile_global_start % ring_size) / kTileH;
        const bool needs_splice = (keep_lo > 0 || keep_hi < kTileH) && (chunk_end > ring_size);

        // Invert rotate_chunk_tokens after gathering the SP shards in chip order. Only the
        // shard containing chunk_start wraps within its own block on a mid-chunk resume.
        uint32_t gathered_tile = src_tile;
        if constexpr (sp_factor > 1) {
            const uint32_t local = input_Ht / sp_factor;
            const uint32_t start = (chunk_start / kTileH) % input_Ht;
            const uint32_t pos = (start + src_tile) % input_Ht;
            gathered_tile = pos;
            if (pos / local == start / local) {
                gathered_tile = (start / local) * local + (pos + local - start) % local;
            }
        }
        for (uint32_t c = 0; c < col_count; ++c) {
            const uint32_t col = col_start + c;
            const uint32_t src_page = gathered_tile * Wt + col;
            const uint32_t dst_page = dst_base_tile + dst_tile_row * Wt + col;

            noc.async_read(src_accessor, cb_src, page_bytes, {.page_id = src_page}, {.offset_bytes = 0});
            if (needs_splice) {
                noc.async_read(dst_accessor, cb_dst, page_bytes, {.page_id = dst_page}, {.offset_bytes = 0});
            }
            noc.async_read_barrier();

            if (needs_splice) {
                invalidate_l1_cache();
                auto* dst_ptr = reinterpret_cast<volatile uint8_t*>(dst_l1);
                const auto* src_ptr = reinterpret_cast<const volatile uint8_t*>(src_l1);
                splice_bfp8_tile_rows(dst_ptr, src_ptr, keep_lo, keep_hi);
                noc.async_write(cb_dst, dst_accessor, page_bytes, {.offset_bytes = 0}, {.page_id = dst_page});
            } else {
                noc.async_write(cb_src, dst_accessor, page_bytes, {.offset_bytes = 0}, {.page_id = dst_page});
            }
            noc.async_write_barrier();
        }
    }

    cb_src.push_back(1);
    cb_dst.push_back(1);
}

}  // namespace

void kernel_main() {
    constexpr bool has_meta = get_compile_time_arg_val(2) != 0;
    run_ring_writer<has_meta>();
}
