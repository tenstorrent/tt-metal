// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ring_indexer_gather.hpp"

void kernel_main() {
    using namespace indexer_gather;
    constexpr auto local_args = TensorAccessorArgs<prefix_args.next_compile_time_args_offset()>();
    constexpr auto slot_args = TensorAccessorArgs<local_args.next_compile_time_args_offset()>();
    constexpr uint32_t slots = get_named_compile_time_arg_val("cache_slots");
    Port port;
    const auto scratch = TensorAccessor(scratch_args, get_common_arg_val<uint32_t>(rt::Scratch), page_bytes);
    const auto local = TensorAccessor(local_args, get_common_arg_val<uint32_t>(rt::Local), page_bytes);
    uint32_t offset = get_common_arg_val<uint32_t>(rt::LocalOffset);
    if constexpr (slots != 0) {
        const auto user = trace_metadata::read_metadata_scalar_u32(
            port.noc, slot_args, get_common_arg_val<uint32_t>(rt::Slot), port.metadata);
        offset = trace_metadata::bounded_cache_batch_idx(
                     user, get_common_arg_val<uint32_t>(rt::Layers), get_common_arg_val<uint32_t>(rt::Layer), slots) *
                 shard_pages;
    }
    // Scorers read local K directly. Subsequent hops forward only from the interleaved scratch.
    for (uint32_t hop = 0; hop < hops; ++hop) {
        const auto base = hop == 0 ? offset : port.scratch_base(hop);
        port.transfer<true>(hop, [&](uint32_t dst, uint32_t page, uint32_t pages, uint32_t, bool) {
            if (hop != 0) {
                port.noc.async_read(
                    scratch, CoreLocalMem<uint32_t>(dst), pages * page_bytes, {.page_id = base + page}, {});
            } else if constexpr (local_args.is_dram && !local_args.is_sharded) {
                port.noc.async_read(
                    local, CoreLocalMem<uint32_t>(dst), pages * page_bytes, {.page_id = base + page}, {});
            } else {
                // L1 and sharded K do not share the scratch tensor's DRAM bank stride.
                for (uint32_t i = 0; i < pages; ++i) {
                    port.noc.async_read(
                        local,
                        CoreLocalMem<uint32_t>(dst + i * page_bytes),
                        page_bytes,
                        {.page_id = base + page + i * banks},
                        {});
                }
            }
        });
    }
}
