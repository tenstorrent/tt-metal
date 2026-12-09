// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// clang-format off
// P2 "F1" W1: decode row writer for the raw fp8_e4m3 KV pool (b5-model p2/P2_F1_CPU_SPEC.md s3, v3 s3; replaces
// kv_row_writer.cpp / kv_row_writer_ks.cpp when the pool is e4m3, the bf16 pool keeps those two files untouched).
// Same core / CB / semaphore protocol as kv_row_writer_ks.cpp: one core per live lane gathers the lane's row of the 16
// pack tiles (value tiles 0..7 read from the projection here, the key's tiles 8..15 handed over by the key cores), but
// every element goes through kv_quant.h (THE quantizer: RNE, flush below 2^-6, saturate to 0x7E, NaN -> 0x7F) and the
// row written to page ``row_index[lane]`` is
//   plain   (KQ_KS = 0)  [V 256 | K 256]                                 512 bytes
//   K-split (KQ_KS = 1)  [V 256 | ones 32 (0x38) | K 256 | pad 32 (0)]   576 bytes
//                        (544 e4m3 bytes are not 64 B aligned: sparse_sdpa refuses them)
// Compile-time defines: KQ_KS (0 / 1, required); KQ_NAN_FLAG (1: a NaN input is also recorded in the per-lane flag
// page, below).
// Compile-time args: TensorAccessorArgs value (the projection), row_index (uint32 ROW_MAJOR [1, 1, 1, >= lane + 1]),
// cache (FP8 ROW_MAJOR [.., 512 | 576]), [nan_flag (uint32 ROW_MAJOR [1, 1, 32, 16]: one 64-byte page per lane) when
// KQ_NAN_FLAG].
// Runtime args: 0 value, 1 row_index, 2 cache addresses, 3 first tile of the value in the projection, 4 lane (tile row;
// also the row_index element), [5 nan_flag address].
// N1 insertion guard (P3, p2/P2_F1_CPU_SPEC_v3.md s1.2): a NaN input becomes the byte 0x7F, which the device reads as
// +512.0.  When the row held any, the kernel writes the count (word 0; words 1..15 zero) into page ``lane`` of the flag
// tensor; it never clears it (CONTRACT in ttnn/kv_pool.py: non-zero in word 0 = a NaN reached this lane's writer since the
// last reset, the value is the count of the LAST flagged layer and means nothing else; the reset is global, all 32 lanes;
// the adapter reads active lanes of owner devices only; the shipping build is KQ_NAN_FLAG=0).
// clang-format on

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/semaphore.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "main_tail_cbs.h"
#include "kv_quant.h"

#ifndef KQ_KS
#error "kv_row_writer_q.cpp: define KQ_KS (0 = plain 512 B row, 1 = K-split 576 B row)"
#endif
#ifndef KQ_NAN_FLAG
#define KQ_NAN_FLAG 0
#endif

using namespace main_tail;

static_assert(
    kv_quant::TILE_BYTES == tile_bytes && kv_quant::HALF_ROW_BYTES == half_row_bytes,
    "kv_quant.h tile geometry != tile_rows.h");
static_assert(
    kv_quant::FACE_BYTES == 512 && kv_quant::PACK_TILES == pack_tiles && kv_quant::HEAD_TILES == head_tiles,
    "kv_quant.h pack geometry");
constexpr bool same_chunk_offsets() {
    for (uint32_t row = 0; row < 32; ++row) {
        for (uint32_t half = 0; half < 2; ++half) {
            if (kv_quant::chunk_offset(row, half) != chunk_offset(row, half)) {
                return false;
            }
        }
    }
    return true;
}
static_assert(same_chunk_offsets(), "kv_quant::chunk_offset != tile_rows::chunk_offset");
static_assert(
    kv_quant::row_bytes<KQ_KS != 0>() == (KQ_KS ? 576 : 512) && kv_quant::row_bytes<KQ_KS != 0>() < 1024,
    "row bytes / flag scratch offset");

void kernel_main() {
    constexpr bool KS = KQ_KS != 0;
    constexpr uint32_t row_bytes = kv_quant::row_bytes<KS>();
    constexpr uint32_t flag_page_bytes = 64,
                       flag_scratch = 1024;  // the flag page is staged in the cb_rm scratch after the row

    const uint32_t value_addr = get_arg_val<uint32_t>(0);
    const uint32_t row_index_addr = get_arg_val<uint32_t>(1);
    const uint32_t cache_addr = get_arg_val<uint32_t>(2);
    const uint32_t value_first_tile = get_arg_val<uint32_t>(3);
    const uint32_t lane = get_arg_val<uint32_t>(4);
    constexpr auto value_args = TensorAccessorArgs<0>();
    constexpr auto row_index_args = TensorAccessorArgs<value_args.next_compile_time_args_offset()>();
    constexpr auto cache_args = TensorAccessorArgs<row_index_args.next_compile_time_args_offset()>();
    const auto value = TensorAccessor(value_args, value_addr);
    const auto row_index = TensorAccessor(row_index_args, row_index_addr);
    const auto cache = TensorAccessor(cache_args, cache_addr);
    const Noc noc;
    Semaphore<> key_rotated_handoff(key_rotated_semaphore_id), key_normalized_handoff(key_normalized_semaphore_id);

    CircularBuffer(cb_pack).reserve_back(pack_tiles);
    CircularBuffer(cb_rm).reserve_back(pack_tiles);
    CircularBuffer(cb_pos_r).reserve_back(1);
    // all three are scratch: reserved once and never pushed (the key cores write pack tiles 8..15 into cb_pack at the
    // same address on this core)
    const uint32_t pack_l1 = CircularBuffer(cb_pack).get_write_ptr();
    const uint32_t row_l1 = CircularBuffer(cb_rm).get_write_ptr();
    const uint32_t index_l1 = CircularBuffer(cb_pos_r).get_write_ptr();
    noc.async_read(row_index, CoreLocalMem<uint32_t>(index_l1), row_index.get_aligned_page_size(), {.page_id = 0}, {});
    for (uint32_t c = 0; c < head_tiles; ++c) {
        noc.async_read(
            value,
            CoreLocalMem<uint32_t>(pack_l1),
            value.get_aligned_page_size(),
            {.page_id = value_first_tile + c},
            {.offset_bytes = c * tile_bytes});
    }
    noc.async_read_barrier();
    invalidate_l1_cache();
    key_rotated_handoff.wait_min(1);
    key_normalized_handoff.wait_min(1);
    invalidate_l1_cache();

    uint32_t nan = 0;
    const CoreLocalMem<const volatile uint32_t> pack(pack_l1);
    const CoreLocalMem<volatile uint32_t> row(row_l1);
    kv_quant::write_row<KS>(lane, pack, row, nan);

    const CoreLocalMem<const volatile uint32_t> index(index_l1);
    noc.async_write(row, cache, row_bytes, {}, {.page_id = index[lane], .offset_bytes = 0});
#if KQ_NAN_FLAG
    if (nan != 0) {
        constexpr auto flag_args = TensorAccessorArgs<cache_args.next_compile_time_args_offset()>();
        const auto nan_flag = TensorAccessor(flag_args, get_arg_val<uint32_t>(5));
        const CoreLocalMem<volatile uint32_t> flag(row_l1 + flag_scratch);
        flag[0] = nan;
        for (uint32_t k = 1; k < flag_page_bytes / 4; ++k) {
            flag[k] = 0;
        }
        noc.async_write(flag, nan_flag, flag_page_bytes, {}, {.page_id = lane, .offset_bytes = 0});
    }
#endif
    noc.async_write_barrier();
    key_rotated_handoff.set(0);
    key_normalized_handoff.set(0);
}
