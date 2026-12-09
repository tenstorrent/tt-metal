// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// gen_move — memory_config change into an L1-sharded output, pull form (NCRISC only).
//
// Every core that holds output shards reads each of its output pages straight from the input
// into the page's place in its own shard: no staging ring, no write traffic, the destination
// cores' ingress is spent once (pushing from many cores into few shard cores was measured
// ~2x slower than stock). Output page p <- input page p.
//
//   STASH = 0: source and destination storage cannot overlap; read the source directly.
//   STASH = 1: they may overlap (L1-interleaved source): every L1 bank core first stashes its
//              own source region (gen_move_stash.hpp) and the pulls read the stashes once every
//              core has stashed. Cores without output shards only stash.

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "gen_move_stash.hpp"
#include "gen_move_zone.hpp"

void kernel_main() {
    constexpr uint32_t stash = get_compile_time_arg_val(0);
    constexpr uint32_t page_bytes = get_compile_time_arg_val(1);
    constexpr uint32_t sem_arrive = get_compile_time_arg_val(2);
    constexpr uint32_t sem_release = get_compile_time_arg_val(3);
    constexpr uint32_t cb_stash = get_compile_time_arg_val(4);
    constexpr uint32_t stash_bytes = get_compile_time_arg_val(5);
    constexpr uint32_t barrier_pages = get_compile_time_arg_val(6);  // reads per read barrier; 0 = one at the end
    constexpr auto src_args = TensorAccessorArgs<7>();
    constexpr auto dst_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();

    const uint32_t src_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t dst_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t has_shards = get_arg_val<uint32_t>(0);
    const uint32_t coord_x = get_arg_val<uint32_t>(1);
    const uint32_t coord_y = get_arg_val<uint32_t>(2);

    uint32_t read_base = src_addr;
    if constexpr (stash) {
        read_base = get_write_ptr(cb_stash);
        gen_move::stash_and_sync<sem_arrive, sem_release>(
            src_addr, read_base, stash_bytes, coord_x, coord_y, /*rt_base=*/3, /*wait=*/has_shards != 0);
    }
    if (!has_shards) {
        return;
    }
    const auto src = TensorAccessor(src_args, read_base, page_bytes);
    const auto dst = TensorAccessor(dst_args, dst_addr, page_bytes);
    G6_ZONE("G6_MOVE_PULL");
    const uint32_t num_shards = dst.dspec().num_shards();
    [[maybe_unused]] uint32_t inflight = 0;
    for (uint32_t s = 0; s < num_shards; ++s) {
        if (!dst.is_local_shard(s)) {
            continue;
        }
        for (const auto& page : dst.shard_pages(s)) {
            noc_async_read(src.get_noc_addr(page.page_id()), (uint32_t)page.noc_addr(), page_bytes);
            if constexpr (barrier_pages != 0) {
                if (++inflight == barrier_pages) {
                    noc_async_read_barrier();
                    inflight = 0;
                }
            }
        }
    }
    noc_async_read_barrier();
}
