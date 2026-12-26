// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/endpoints.h"
#include "api/scratchpad.h"
#include "api/tile_constants.h"
#include "api/tensor/noc_traits.h"
#include "api/tensor/local_tensor_accessor.h"
#include "experimental/kernel_args.h"
#include "internal/local_mem/address_access.h"

// Quasar update_cache row patch, one user per core: copy each head's new row from the tiled input shard into
// the cache tile row in DRAM. A tile row is two face rows (faces 0/1 for rows 0-15, 2/3 for rows 16-31) of
// 16 elements, so each tile takes two NoC writes; there is no cache read, untilize or tilize.
void kernel_main() {
    Noc noc;

    uint32_t cache_id = get_arg(args::cache_start_id);
    const uint32_t cache_tile_offset_B = get_arg(args::cache_tile_offset_B);
    const uint32_t my_batch_idx = get_arg(args::my_batch_idx);

    constexpr auto Wt = get_arg(args::Wt);
    constexpr auto Wbytes = get_arg(args::Wbytes);
    constexpr auto tile_bytes = get_arg(args::tile_bytes);
    constexpr auto num_heads = get_arg(args::num_heads);
    constexpr auto St = get_arg(args::St);
    constexpr uint32_t head_offset_t = Wt * St;
    using tt::constants::TILE_HEIGHT;
    constexpr uint32_t face_row_bytes = tile_bytes / 64;
    constexpr uint32_t face_bytes = 16 * face_row_bytes;

    const auto cache = TensorAccessor(tensor::cache);
    const LocalTensorAccessor<uint32_t> input(tensor::input);

    // Threads split the (head, tile) pairs; each fetches its own copy of the index and page-table row.
    const uint32_t thread_id = get_my_thread_id();
    const uint32_t num_threads = get_num_threads();

    uint32_t row = cache_tile_offset_B / Wbytes;
#ifdef USE_INDEX_TENSOR
    constexpr auto index_stick_size_B = get_arg(args::index_stick_size_B);
    constexpr auto cache_position_modulo = get_arg(args::cache_position_modulo);
    constexpr auto page_table_stick_size = get_arg(args::page_table_stick_size);
    constexpr auto index_slice_B = get_arg(args::index_slice_B);
    Scratchpad<volatile uint32_t> scratch(scratch::index);
    const uint32_t scratch_offset = thread_id * index_slice_B;
    // Index and page-table row land in the scratchpad under one barrier; the page-table row does not depend
    // on the index.
    noc.async_read(
        TensorAccessor(tensor::index), scratch, index_stick_size_B, {.page_id = 0}, {.offset_bytes = scratch_offset});
#ifdef IS_PAGED_CACHE
    noc.async_read(
        TensorAccessor(tensor::page_table),
        scratch,
        page_table_stick_size,
        {.page_id = my_batch_idx},
        {.offset_bytes = scratch_offset + index_stick_size_B});
#endif
    noc.async_read_barrier();
    // On Quasar DM the CPU caches are not coherent with NoC writes to L1: read through the uncached alias.
    const uint32_t scratch_addr =
        local_mem::detail::AddressAccess::address(scratch.local_mem()) + MEM_L1_UNCACHED_BASE + scratch_offset;
    const uint32_t raw_update_idx = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch_addr)[my_batch_idx];
    if (raw_update_idx == (uint32_t)-1) {
        // update_idx = -1: skip this user.
        return;
    }
    const uint32_t update_idx = cache_position_modulo > 0 ? raw_update_idx % cache_position_modulo : raw_update_idx;
#ifdef IS_PAGED_CACHE
    constexpr auto block_size = get_arg(args::block_size);
    constexpr auto block_size_t = get_arg(args::block_size_t);
#ifdef PAGE_TABLE_ENTRY_UINT16
    // Sharded page tables hold UINT16 entries, DRAM ones UINT32.
    using page_table_entry_t = uint16_t;
#else
    using page_table_entry_t = uint32_t;
#endif
    const uint32_t physical_block_id = reinterpret_cast<volatile tt_l1_ptr page_table_entry_t*>(
        scratch_addr + index_stick_size_B)[update_idx / block_size];
    cache_id = physical_block_id * num_heads * block_size_t * Wt + (update_idx % block_size) / TILE_HEIGHT * Wt;
#else
    constexpr auto cache_batch_num_tiles = get_arg(args::cache_batch_num_tiles);
    cache_id = my_batch_idx * cache_batch_num_tiles + update_idx / TILE_HEIGHT * Wt;
#endif
    row = update_idx % TILE_HEIGHT;
#endif

    const uint32_t dst_offset = (row / 16) * 2 * face_bytes + (row % 16) * face_row_bytes;
    for (uint32_t i = thread_id; i < num_heads * Wt; i += num_threads) {
        const uint32_t head = i / Wt;
        const uint32_t t = i % Wt;
        const uint32_t src_offset = t * tile_bytes + (head / 16) * 2 * face_bytes + (head % 16) * face_row_bytes;
        const uint64_t tile_noc_addr = cache.get_noc_addr(cache_id + head * head_offset_t + t, dst_offset);
        for (uint32_t f = 0; f < 2; ++f) {
            noc.async_write(
                input,
                PrecomposedUnicastEndpoint{},
                face_row_bytes,
                {.offset_bytes = src_offset + f * face_bytes},
                {.noc_addr = tile_noc_addr + f * face_bytes});
        }
    }
    noc.async_write_barrier();
}
