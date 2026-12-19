// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// Expand a small cache for a physical-address bandwidth measurement.
// One worker owns the same tile in every page of its local TP shard.
#include "../kernels/stream.hpp"

void kernel_main() {
    constexpr auto a = TensorAccessorArgs<0>();
    constexpr auto b = TensorAccessorArgs<a.next_compile_time_args_offset()>();
    const auto input = TensorAccessor(a, get_arg_val<uint32_t>(0));
    const auto output = TensorAccessor(b, get_arg_val<uint32_t>(1));
    unsigned worker = get_arg_val<uint32_t>(2);
    unsigned count = get_arg_val<uint32_t>(3);
    unsigned total = get_arg_val<uint32_t>(4);
    unsigned repeat = get_arg_val<uint32_t>(5);
    DataflowBuffer block(0);
    block.reserve_back(1);
    unsigned slot = block.get_write_ptr();
#ifdef INK_PAIRED_ATTN
    constexpr unsigned terms = 2;
#else
    constexpr unsigned terms = 1;
#endif
    for (unsigned term = 0; term < terms; ++term) {
#ifdef INK_COMPACT_SPREAD
        if (term && worker >= 32) {
            continue;
        }
        auto tile_of = [&](unsigned index) { return 96 * index + 64 * term + worker; };
#else
        auto tile_of = [&](unsigned index) { return 64 * (index * terms + term) + worker; };
#endif
        for (unsigned i = 0; i < count; ++i) {
            unsigned tile = tile_of(i);
            noc_async_read(input.get_noc_addr(tile), slot, 2048);
            noc_async_read_barrier();
            noc_async_write(slot, output.get_noc_addr(tile), 2048);
            noc_async_write_barrier();
        }
        if (count < total) {
            noc_async_read(input.get_noc_addr(tile_of(repeat)), slot, 2048);
            noc_async_read_barrier();
            for (unsigned i = count; i < total; ++i) {
                noc_async_write(slot, output.get_noc_addr(tile_of(i)), 2048);
                if (i % 32 == 31) {
                    noc_async_write_barrier();
                }
            }
            noc_async_write_barrier();
        }
    }
    block.push_back(1);
}
