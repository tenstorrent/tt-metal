// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/debug/device_print.h"
#include "api/debug/ring_buffer.h"

#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr uint32_t cb_id = tt::CBIndex::c_0;

    uint32_t tile_size_bytes = get_tile_size(cb_id);
    uint32_t src_addr = get_arg_val<uint32_t>(0);
    uint32_t is_tilized = get_arg_val<uint32_t>(2);
    uint32_t num_tiles = get_arg_val<uint32_t>(3);

    // Move the read and write pointers one page into the ring.
    cb_reserve_back(cb_id, 1);
    cb_push_back(cb_id, 1);
    cb_wait_front(cb_id, 1);
    cb_pop_front(cb_id, 1);

    for (uint32_t i = 0; i < num_tiles; i++) {
        cb_reserve_back(cb_id, 1);
        noc_async_read(get_dram_noc_addr(i, tile_size_bytes, src_addr), get_write_ptr(cb_id), tile_size_bytes);
        noc_async_read_barrier();
        cb_push_back(cb_id, 1);
    }

    cb_wait_front(cb_id, num_tiles);
    for (uint32_t i = 0; i < num_tiles; i++) {
        DEVICE_PRINT(
            "Read tile {}:\n{}",
            i,
            TSLICE(cb_id, i, SliceRange::hw0_32_8(), TSLICE_INPUT_CB, TSLICE_RD_PTR, true, is_tilized));
    }

    // A read pointer moved outside the ring is printed from where it points, here the next CB.
    constexpr uint32_t other_cb_id = tt::CBIndex::c_1;
    cb_reserve_back(other_cb_id, 1);
    noc_async_read(get_dram_noc_addr(0, tile_size_bytes, src_addr), get_write_ptr(other_cb_id), tile_size_bytes);
    noc_async_read_barrier();
    cb_push_back(other_cb_id, 1);
    LocalCBInterface& cb = get_local_cb_interface(cb_id);
    const uint32_t rd_ptr = cb.fifo_rd_ptr;
    cb.fifo_rd_ptr = get_local_cb_interface(other_cb_id).fifo_rd_ptr;
    DEVICE_PRINT(
        "Moved read pointer:\n{}",
        TSLICE(cb_id, 0, SliceRange::hw0_32_8(), TSLICE_INPUT_CB, TSLICE_RD_PTR, true, is_tilized));
    cb.fifo_rd_ptr = rd_ptr;
    for (uint32_t i = 0; i < num_tiles; i++) {
        cb_pop_front(cb_id, 1);
    }
}
