// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// One helper streams keys for two distinct fixed-split owners.
#include "sdpa_dm.hpp"
#include "key_route.hpp"

namespace {
void issue(unsigned ticket) {
    DataflowBuffer request(1);
    request.reserve_back(1);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(request.get_write_ptr()) = ticket;
    request.push_back(1);
}
}  // namespace

void kernel_main() {
    using namespace ink::attn;
    if (!get_arg_val<uint32_t>(0)) {
        return;
    }
    const unsigned first = get_arg_val<uint32_t>(1);
    const unsigned batch = get_arg_val<uint32_t>(2);
    constexpr auto a = TensorAccessorArgs<0>();
    constexpr auto b = TensorAccessorArgs<a.next_compile_time_args_offset()>();
    constexpr auto c = TensorAccessorArgs<b.next_compile_time_args_offset()>();
    const auto positions = TensorAccessor(a, get_arg_val<uint32_t>(3));
    const auto pages = TensorAccessor(b, get_arg_val<uint32_t>(4));
    const auto kv = TensorAccessor(c, get_arg_val<uint32_t>(5));

    // Independent metadata avoids taking a dependency on the lifetime of
    // the owners' CB20. Position and page IDs are stable for this launch.
    const unsigned meta = DataflowBuffer(4).get_write_ptr();
    stage_positions(positions, meta, batch);
    noc_async_read_barrier();
    auto position = [&](unsigned owner, unsigned side) {
        unsigned user = (owner % 32) / physical_splits(batch);
        unsigned pos = user < batch ? reinterpret_cast<volatile tt_l1_ptr uint32_t*>(meta)[user] : UINT32_MAX;
        if (pos != UINT32_MAX) {
            const unsigned bytes = (pos / 1024 + 1) * 32;
            noc_async_read(pages.get_noc_addr(user), meta + 64 + side * 32768, bytes);
        }
        return pos;
    };
    const Schedule plans[] = {
        Schedule(position(first, 0), first, batch, true), Schedule(position(first + 16, 1), first + 16, batch, true)};
    noc_async_read_barrier();

    DataflowBuffer slots(0);
    for (unsigned i = 0; i < plans[0].count || i < plans[1].count; ++i) {
        for (unsigned side = 0; side < 2; ++side) {
            if (i >= plans[side].count) {
                continue;
            }
            if (!i) {
                // Credit 1 is posted after the owners' K/V publication
                // barrier. Later pages have no writer in this program.
                noc_semaphore_wait_min(
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(key_route::signal + side)), 1);
            }
            unsigned owner = first + 16 * side;
            auto ids = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(meta + 64 + side * 32768);
            unsigned page = ids[plans[side].page(i)];
            unsigned high = kv_tile(page, owner / 32, 0, 0);
            unsigned low = kv_tile(page, owner / 32, 0, 1);
            slots.reserve_back(32);
            const unsigned base = slots.get_write_ptr();
            for (unsigned idx = 0; idx < 16; ++idx) {
                unsigned j = (idx + owner) % 16;
                unsigned dst = base + (j % 4 * 4 + j / 4) * 2048;
                noc_async_read(kv.get_noc_addr(high + j), dst, 2048);
                noc_async_read(kv.get_noc_addr(low + j / 2, (j % 2) * 1024), dst + 32768, 1024);
            }
            noc_async_read_barrier();
            slots.push_back(32);
            issue(base | side);
        }
    }
    issue(0);
}
