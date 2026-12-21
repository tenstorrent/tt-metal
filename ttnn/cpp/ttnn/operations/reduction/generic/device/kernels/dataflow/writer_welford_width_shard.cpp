// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/core_local_mem.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/endpoints.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    constexpr auto shards = get_arg(args::shards);
    const auto shard = get_arg(args::shard);
    const auto x = get_arg(args::root_x);
    const auto y = get_arg(args::root_y);
    DataflowBuffer partial(dfb::partial), gathered(dfb::gathered), out(dfb::out);
    Noc noc;
    Semaphore<> ready(sem::ready);
    partial.wait_front(1);
    // One work unit binds this DFB across all cores at a common L1 address. Each launch starts
    // with an empty gather and publishes it exactly once; reserve_back waits for space, it does
    // not allocate or move it. Peers can fill their disjoint slots before the root reserves.
    // The next launch on this ordered sub-device cannot GO until the previous workers finish.
    if (shard == 0) {
        gathered.reserve_back(shards);
    }
    // The compact mean offset and M2 occupy only face 0. Keep a full tile per slot for unpack.
    const auto tile_bytes = partial.get_tile_size();
    const auto face_bytes = tile_bytes / partial.get_tile_num_faces();
    noc.async_write(
        CoreLocalMem<uint32_t>(partial.get_read_ptr()),
        UnicastEndpoint{},
        face_bytes,
        {},
        {.noc_x = x, .noc_y = y, .addr = gathered.get_write_ptr() + shard * tile_bytes});
    noc.async_write_barrier();
    partial.pop_front(1);
    if (shard != 0) {
        ready.up(noc, x, y, 1 /*value*/);
        noc.async_atomic_barrier();
        return;
    }
    ready.wait(shards - 1);
    ready.set(0 /*value*/);
    gathered.push_back(shards);
    out.wait_front(1);
    noc.async_write(out, TensorAccessor(tensor::dst), out.get_tile_size(), {}, {.page_id = get_arg(args::output_page)});
    noc.async_write_barrier();
    out.pop_front(1);
}
