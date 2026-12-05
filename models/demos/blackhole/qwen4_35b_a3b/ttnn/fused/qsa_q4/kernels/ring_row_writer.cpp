// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// B2-QSA (new file; replaces the stock "users on dim 1 + one-hot multiply + add" ring update): one core per live lane
// copies the lane's raw index key (row `lane` of the 4 tiles of the projection's raw-key window) into slot s =
// slot[lane] of the lane's raw-key ring tiles (ring [1, U, 32, 128] TILE, user u = tiles 4u .. 4u+3, slot rows 0..3).
// Only row s of each of the 4 tiles is written (2 x 32-byte chunks per tile); the other slots stay. Compile-time args:
// TensorAccessorArgs projection, slot (uint32 ROW_MAJOR [1, 1, 1, 32]), ring. Runtime args: 0 projection, 1 slot, 2
// ring addresses, 3 first tile of the raw-key window in the projection, 4 lane (projection tile row = slot element), 5
// user (ring tile group).

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "../../qsa_block/kernels/tile_rows.h"

void kernel_main() {
    const uint32_t projection_addr = get_arg_val<uint32_t>(0);
    const uint32_t slot_addr = get_arg_val<uint32_t>(1);
    const uint32_t ring_addr = get_arg_val<uint32_t>(2);
    const uint32_t first_tile = get_arg_val<uint32_t>(3);
    const uint32_t lane = get_arg_val<uint32_t>(4);
    const uint32_t user = get_arg_val<uint32_t>(5);
    constexpr uint32_t key_tiles = 4, cb_scratch = 0;
    constexpr auto projection_args = TensorAccessorArgs<0>();
    constexpr auto slot_args = TensorAccessorArgs<projection_args.next_compile_time_args_offset()>();
    constexpr auto ring_args = TensorAccessorArgs<slot_args.next_compile_time_args_offset()>();
    const auto projection = TensorAccessor(projection_args, projection_addr);
    const auto slot_vector = TensorAccessor(slot_args, slot_addr);
    const auto ring = TensorAccessor(ring_args, ring_addr);
    const Noc noc;
    using tile_rows::chunk_offset;
    using tile_rows::half_row_bytes;
    using tile_rows::tile_bytes;

    CircularBuffer(cb_scratch).reserve_back(key_tiles + 1);  // 4 tiles + one page for the slot vector (never pushed)
    const uint32_t tiles_l1 = CircularBuffer(cb_scratch).get_write_ptr();
    const uint32_t slot_l1 = tiles_l1 + key_tiles * tile_bytes;
    noc.async_read(
        slot_vector, CoreLocalMem<uint32_t>(slot_l1), slot_vector.get_aligned_page_size(), {.page_id = 0}, {});
    for (uint32_t c = 0; c < key_tiles; ++c) {
        noc.async_read(
            projection,
            CoreLocalMem<uint32_t>(tiles_l1),
            projection.get_aligned_page_size(),
            {.page_id = first_tile + c},
            {.offset_bytes = c * tile_bytes});
    }
    noc.async_read_barrier();
    invalidate_l1_cache();
    const CoreLocalMem<const volatile uint32_t> slots(slot_l1);
    const uint32_t slot = slots[lane];
    for (uint32_t c = 0; c < key_tiles; ++c) {
        for (uint32_t half = 0; half < 2; ++half) {
            const CoreLocalMem<volatile uint32_t> chunk(tiles_l1 + c * tile_bytes + chunk_offset(lane, half));
            noc.async_write(
                chunk,
                ring,
                half_row_bytes,
                {},
                {.page_id = user * key_tiles + c, .offset_bytes = chunk_offset(slot, half)});
        }
    }
    noc.async_write_barrier();
}
