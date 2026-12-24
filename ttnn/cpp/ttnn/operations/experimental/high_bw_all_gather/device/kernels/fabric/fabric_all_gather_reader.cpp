// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Reader of a fabric link worker or a local copy core (terms: fabric_all_gather_chunk_walk.hpp). Reads its outgoing
// shards into the chunk CB, one fabric chunk per chunk slot, a CB batch at a time: outgoing shard 0 is this chip's own
// shard, read from the input; forwarded shard k is read from this chip's output once the shards-arrived counter reaches
// k. A fabric chunk is one lane run of the interleaved output; in an interleaved input it is one read too, in any other
// input (the ND-sharded KV cache) its pages are not physically consecutive and each is its own read.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#include "fabric_all_gather_common.hpp"

void kernel_main() {
    constexpr uint32_t chunk_cb_id = get_compile_time_arg_val(0);
    constexpr uint32_t metadata_cb_id = get_compile_time_arg_val(1);
    constexpr uint32_t page_bytes = get_compile_time_arg_val(2);
    constexpr uint32_t pages_per_fabric_chunk = get_compile_time_arg_val(3);
    constexpr uint32_t num_dram_banks = get_compile_time_arg_val(4);
    constexpr uint32_t chunks_per_cb_batch = get_compile_time_arg_val(5);  // the chunk CB holds 2 CB batches
    constexpr bool kCacheSlotFromMetadata = get_compile_time_arg_val(6) != 0;
    constexpr bool kValidPrefixFromMetadata = get_compile_time_arg_val(7) != 0;
    constexpr bool kInputInterleaved = get_compile_time_arg_val(8) != 0;
    constexpr auto input_args = TensorAccessorArgs<9>();
    constexpr auto output_args = TensorAccessorArgs<input_args.next_compile_time_args_offset()>();
    constexpr auto cache_slot_args = TensorAccessorArgs<output_args.next_compile_time_args_offset()>();
    constexpr auto valid_prefix_args = TensorAccessorArgs<cache_slot_args.next_compile_time_args_offset()>();
    constexpr uint32_t fabric_chunk_bytes = pages_per_fabric_chunk * page_bytes;

    Noc noc;
    CircularBuffer chunk_cb(chunk_cb_id);

    // Common args: [0] input [1] output [2] shards-arrived counter [3] cache slot tensor [4] layers per user [5] layer
    // [6] cache slot first page (host) [7] pages per cache slot, then the chip shard geometry (common.hpp).
    constexpr uint32_t kGeometryCommonArgs = 8;
    const uint32_t landing_l1 = CircularBuffer(metadata_cb_id).get_write_ptr();
    const ChipShardGeometry base_geometry =
        read_chip_shard_geometry<kValidPrefixFromMetadata, kGeometryCommonArgs>(noc, landing_l1, valid_prefix_args);
    const uint32_t cache_slot_first_page =
        read_cache_slot_first_page<kCacheSlotFromMetadata>(noc, landing_l1, cache_slot_args);
    const auto input = TensorAccessor(input_args, get_common_arg_val<uint32_t>(0), page_bytes);
    const auto output = TensorAccessor(output_args, get_common_arg_val<uint32_t>(1), page_bytes);
    // a global semaphore (an L1 address; the Device 2.0 Semaphore is built from a program semaphore id only)
    auto* shards_arrived = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_common_arg_val<uint32_t>(2));

    // Per-core args: [0] first owned chunk [1] owned chunk stride [2] number of outgoing shards, then the outgoing
    // shards. A local copy core has one (its own shard).
    const uint32_t first_owned_chunk = get_arg_val<uint32_t>(0);
    const uint32_t owned_chunk_stride = get_arg_val<uint32_t>(1);
    const uint32_t num_outgoing_shards = get_arg_val<uint32_t>(2);
    constexpr uint32_t kOutgoingShardsArg = 3;

    // A CB batch is pushed when it is full, when it reaches the end of the CB (so it stays contiguous in L1) and at the
    // end of every outgoing shard (so nothing is held while waiting for the next forwarded shard).
    ChunkCbCursor<chunks_per_cb_batch> cb_cursor;
    uint32_t chunks_in_batch = 0, batch_capacity = 0, write_ptr = 0;
    auto push_batch = [&]() {
        noc.async_read_barrier();
        chunk_cb.push_back(pages_per_fabric_chunk * chunks_in_batch);
        cb_cursor.advance(chunks_in_batch);
        chunks_in_batch = 0;
    };
    auto next_chunk_slot = [&]() {  // L1 address of the next chunk slot, reserving a CB batch when one starts
        if (chunks_in_batch == 0) {
            batch_capacity = cb_cursor.capacity();
            chunk_cb.reserve_back(pages_per_fabric_chunk * batch_capacity);
            write_ptr = chunk_cb.get_write_ptr();
        }
        return write_ptr + chunks_in_batch * fabric_chunk_bytes;
    };
    auto chunk_slot_filled = [&]() {
        if (++chunks_in_batch == batch_capacity) {
            push_batch();
        }
    };

    for (uint32_t outgoing_index = 0; outgoing_index < num_outgoing_shards; ++outgoing_index) {
        const uint32_t outgoing_shard = get_arg_val<uint32_t>(kOutgoingShardsArg + outgoing_index);
        const auto geometry = geometry_for_rank(base_geometry, outgoing_shard_rank(outgoing_shard));
        if (count_fabric_chunks(
                geometry,
                num_dram_banks,
                contiguous_chunk_pages(geometry, num_dram_banks, pages_per_fabric_chunk),
                first_owned_chunk,
                owned_chunk_stride,
                outgoing_shard_chunk_half(outgoing_shard)) == 0) {
            continue;  // none of our chunks: don't wait (the sender may already have reset the counter)
        }
        const bool read_from_output = outgoing_index > 0;
        if (outgoing_index > 0) {
            noc_semaphore_wait_min(shards_arrived, outgoing_index);  // upstream's outgoing shard k - 1 is in our output
        }
        for_each_fabric_chunk(
            geometry,
            num_dram_banks,
            contiguous_chunk_pages(geometry, num_dram_banks, pages_per_fabric_chunk),
            first_owned_chunk,
            owned_chunk_stride,
            outgoing_shard_chunk_half(outgoing_shard),
            [&](uint32_t outer_slice, uint32_t page_in_slice, uint32_t num_pages) {
                const uint32_t chunk_slot = next_chunk_slot();
                if (read_from_output) {
                    noc.async_read(
                        output,
                        CoreLocalMem<uint32_t>(chunk_slot),
                        num_pages * page_bytes,
                        {.page_id = output_page_index(
                             geometry, outgoing_shard_rank(outgoing_shard), outer_slice, page_in_slice)},
                        {});
                } else if constexpr (kInputInterleaved) {
                    noc.async_read(
                        input,
                        CoreLocalMem<uint32_t>(chunk_slot),
                        num_pages * page_bytes,
                        {.page_id = input_page_index(geometry, cache_slot_first_page, outer_slice, page_in_slice)},
                        {});
                } else {
                    for (uint32_t i = 0; i < num_pages; ++i) {
                        noc.async_read(
                            input,
                            CoreLocalMem<uint32_t>(chunk_slot + i * page_bytes),
                            page_bytes,
                            {.page_id = input_page_index(
                                 geometry, cache_slot_first_page, outer_slice, page_in_slice + i * num_dram_banks)},
                            {});
                    }
                }
                chunk_slot_filled();
            });
        if (chunks_in_batch > 0) {
            push_batch();
        }
    }
}
