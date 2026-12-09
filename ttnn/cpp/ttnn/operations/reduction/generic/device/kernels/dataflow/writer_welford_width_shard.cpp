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
    partial.wait_front(2);
    // Identical per-core DFB placement; each peer owns one disjoint pair on the root.
    if (shard == 0) {
        gathered.reserve_back(2 * shards);
    }
    const auto bytes = 2 * partial.get_tile_size();
    noc.async_write(
        CoreLocalMem<uint32_t>(partial.get_read_ptr()),
        UnicastEndpoint{},
        bytes,
        {},
        {.noc_x = x, .noc_y = y, .addr = gathered.get_write_ptr() + shard * bytes});
    noc.async_write_barrier();
    partial.pop_front(2);
    if (shard != 0) {
        ready.up(noc, x, y, 1);
        noc.async_atomic_barrier();
        return;
    }
    ready.wait(shards - 1);
    ready.set(0);
    gathered.push_back(2 * shards);
    out.wait_front(1);
    noc.async_write(out, TensorAccessor(tensor::dst), out.get_tile_size(), {}, {.page_id = get_arg(args::output_page)});
    noc.async_write_barrier();
    out.pop_front(1);
}
