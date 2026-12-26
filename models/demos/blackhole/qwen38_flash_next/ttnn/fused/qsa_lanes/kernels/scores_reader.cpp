// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// qsa_lanes block scores, reader (NCRISC).  Work item (u, t): lane u's local tile row t = global tile row g = t *
// devices
// + device of its compressed keys (every device holds all keys and scores every devices-th tile row for the index
// queries of all devices, so no score crosses the fabric).  Core c of n takes the items t * lanes + u = c, c + n, ...
// An item is live when one of the lane's rows has a complete block in it: only live items' four key tiles go to the
// compute. Compile-time args: 0 cores, 1 lanes, 2 rows, 3 tile rows per lane and device, 4 devices, 5 tile rows of one
// lane's key
//   region, then TensorAccessorArgs queries, keys, positions.
// Runtime args: 0 queries, 1 keys, 2 positions addresses, 3 device, 4 core index; with OWN_QUERIES 5-6 the first
// landing core's NoC (x, y), 7 its started count.
#include "scores.h"

void kernel_main() {
    constexpr auto queries_args = TensorAccessorArgs<6>();
    constexpr auto keys_args = TensorAccessorArgs<queries_args.next_compile_time_args_offset()>();
    constexpr auto positions_args = TensorAccessorArgs<keys_args.next_compile_time_args_offset()>();
    const auto queries = TensorAccessor(queries_args, get_arg_val<uint32_t>(0));
    const auto keys = TensorAccessor(keys_args, get_arg_val<uint32_t>(1));
    const auto positions = TensorAccessor(positions_args, get_arg_val<uint32_t>(2));
    const uint32_t device = get_arg_val<uint32_t>(3), core = get_arg_val<uint32_t>(4);

    cb_reserve_back(CB_COUNT, 1);
    const uint32_t scalars = get_write_ptr(CB_COUNT);
    noc_async_read(positions.get_noc_addr(0), scalars, 128);
#if defined(OWN_QUERIES)
    noc_semaphore_inc(
        get_noc_addr(get_arg_val<uint32_t>(5), get_arg_val<uint32_t>(6), get_arg_val<uint32_t>(7)),
        1);  // this core runs the program
#else
    cb_reserve_back(CB_Q, devices * KEY_TILES);
    // Every core reads these tiles: only the faces that hold rows, each core from another tile on, and few at a time,
    // or the replies block each other in the NoC.  Rows 16-31 of the product are not written.
    constexpr uint32_t bytes = lanes * rows <= 16 ? TILE_BYTES / 2 : TILE_BYTES, batch = 8;
    for (uint32_t n = 0; n < devices * KEY_TILES; ++n) {
        const uint32_t i = (core + n) % (devices * KEY_TILES);
        noc_async_read(queries.get_noc_addr(i), get_write_ptr(CB_Q) + i * TILE_BYTES, bytes);
        if (n % batch == batch - 1) {
            noc_async_read_barrier();
        }
    }
#endif
    noc_async_read_barrier();
    invalidate_l1_cache();
    volatile tt_l1_ptr uint32_t* words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scalars);
    uint32_t position[lanes];
    for (uint32_t u = 0; u < lanes; ++u) {
        position[u] = words[u];
    }
    uint32_t live = 0;
    for (uint32_t item = core; item < lanes * tile_rows; item += cores) {
        live += item_live(position[item % lanes], (item / lanes) * devices + device);
    }
    words[0] = live;
    invalidate_l1_cache();
    cb_push_back(CB_COUNT, 1);
#if !defined(OWN_QUERIES)
    cb_push_back(CB_Q, devices * KEY_TILES);
#endif
    for (uint32_t item = core; item < lanes * tile_rows; item += cores) {
        const uint32_t u = item % lanes, g = (item / lanes) * devices + device;
        if (!item_live(position[u], g)) {
            continue;
        }
        cb_reserve_back(CB_K, KEY_TILES);
        for (uint32_t c = 0; c < KEY_TILES; ++c) {
            noc_async_read(
                keys.get_noc_addr((u * lane_tile_rows + g) * KEY_TILES + c),
                get_write_ptr(CB_K) + c * TILE_BYTES,
                TILE_BYTES);
        }
        noc_async_read_barrier();
        cb_push_back(CB_K, KEY_TILES);
    }
#if defined(OWN_QUERIES)
    noc_async_atomic_barrier();
#endif
}
