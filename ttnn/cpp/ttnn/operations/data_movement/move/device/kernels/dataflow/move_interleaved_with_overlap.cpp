// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/scratchpad.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    uint32_t start_id = get_arg(args::start_id);
    uint32_t num_tiles = get_arg(args::num_pages);
    uint32_t controller_noc_x = get_arg(args::controller_noc_x);
    uint32_t controller_noc_y = get_arg(args::controller_noc_y);
    uint32_t control_value = get_arg(args::control_value);
    bool is_controller = get_arg(args::is_controller) == 1;
    uint32_t range_0_start_noc_x = get_arg(args::range_0_start_noc_x);
    uint32_t range_0_start_noc_y = get_arg(args::range_0_start_noc_y);
    uint32_t range_0_end_noc_x = get_arg(args::range_0_end_noc_x);
    uint32_t range_0_end_noc_y = get_arg(args::range_0_end_noc_y);
    uint32_t range_0_size = get_arg(args::range_0_size);
    uint32_t range_1_start_noc_x = get_arg(args::range_1_start_noc_x);
    uint32_t range_1_start_noc_y = get_arg(args::range_1_start_noc_y);
    uint32_t range_1_end_noc_x = get_arg(args::range_1_end_noc_x);
    uint32_t range_1_end_noc_y = get_arg(args::range_1_end_noc_y);
    uint32_t range_1_size = get_arg(args::range_1_size);
    uint32_t range_2_start_noc_x = get_arg(args::range_2_start_noc_x);
    uint32_t range_2_start_noc_y = get_arg(args::range_2_start_noc_y);
    uint32_t range_2_end_noc_x = get_arg(args::range_2_end_noc_x);
    uint32_t range_2_end_noc_y = get_arg(args::range_2_end_noc_y);
    uint32_t range_2_size = get_arg(args::range_2_size);
    uint32_t num_multicast_regions = get_arg(args::num_multicast_regions);

    constexpr uint32_t tile_bytes = get_arg(args::page_size);

    Noc noc;
    Scratchpad<uint8_t> scratch(scratch::scratch);

    // if controller core then this local address will be incremented by remote cores,
    // otherwise controller core will set this to signal that write to dst can be done once controller core sees
    // control_value locally
    Semaphore sem(sem::sem);

    // ublocks size defined in tiles
    constexpr uint32_t ublock_size_tiles = 1;

    const auto src_addrgen = TensorAccessor(tensor::src);
    const auto dst_addrgen = TensorAccessor(tensor::dst);

    // read a ublock of tiles from src to scratch
    uint32_t cb_write_offset = 0;
    for (uint32_t i = start_id; i < start_id + num_tiles; i += ublock_size_tiles) {
        noc.async_read(
            src_addrgen, scratch, tile_bytes, {.page_id = i, .offset_bytes = 0}, {.offset_bytes = cb_write_offset});
        noc.async_read_barrier();
        cb_write_offset += tile_bytes;
    }

    if (is_controller) {
        sem.wait(control_value);

        // signal to cores that write to dst can begin. A single-row/single-column shard grid or a lone
        // controller core can leave fewer than 3 regions non-empty, so only multicast the real ones.
        if (num_multicast_regions > 0) {
            sem.set_multicast<NocOptions::DEFAULT>(
                noc, range_0_start_noc_x, range_0_start_noc_y, range_0_end_noc_x, range_0_end_noc_y, range_0_size);
        }
        if (num_multicast_regions > 1) {
            sem.set_multicast<NocOptions::DEFAULT>(
                noc, range_1_start_noc_x, range_1_start_noc_y, range_1_end_noc_x, range_1_end_noc_y, range_1_size);
        }
        if (num_multicast_regions > 2) {
            sem.set_multicast<NocOptions::DEFAULT>(
                noc, range_2_start_noc_x, range_2_start_noc_y, range_2_end_noc_x, range_2_end_noc_y, range_2_size);
        }
    } else {
        // increment controller core semaphore
        sem.up(noc, controller_noc_x, controller_noc_y, 1);
        // wait for controller to signal write
        sem.wait(control_value);
    }

    uint32_t cb_read_offset = 0;
    for (uint32_t i = start_id; i < start_id + num_tiles; i += ublock_size_tiles) {
        noc.async_write(
            scratch, dst_addrgen, tile_bytes, {.offset_bytes = cb_read_offset}, {.page_id = i, .offset_bytes = 0});
        noc.async_write_barrier();
        cb_read_offset += tile_bytes;
    }
    noc.async_atomic_barrier();
}
