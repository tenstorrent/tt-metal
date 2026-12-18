// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include "../stripe/dm.hpp"
#include "shape.hpp"
#ifdef INK_WIDE_SHARE_W
#include "../wide/share.hpp"
#endif
namespace ink::distributed {
struct Input {
    unsigned base;
    void read(unsigned b, unsigned r, unsigned addr, unsigned start, unsigned length) const {
        constexpr auto a = TensorAccessorArgs<0>();
        auto src =
            TensorAccessor(TensorAccessorArgs<a.next_compile_time_args_offset()>(), get_arg_val<uint32_t>(11 + b));
        noc_async_read(src.get_noc_addr(r + base, start), addr, length);
    }
};
}  // namespace ink::distributed
void kernel_main() {
    const ink::distributed::Job p;
    constexpr auto a = TensorAccessorArgs<0>();
    auto qkv = TensorAccessor(a, get_arg_val<uint32_t>(9));
    auto ctrl = TensorAccessor(a, get_arg_val<uint32_t>(10));
    auto params = TensorAccessor(TensorAccessorArgs<a.next_compile_time_args_offset()>(), get_arg_val<uint32_t>(18));
    DataflowBuffer done(19);
    unsigned pending = 0;
    for (unsigned slot = p.first(); p.own(slot); ++slot) {
        for (unsigned half = 0; half < 2; ++half) {
            if (pending == 2) {
                done.wait_front(1);
                done.pop_front(1);
            } else {
                ++pending;
            }
            ink::stripe::fetch<true>(
                p.local,
                p.blocks,
                p.controlled,
                p.branch(slot),
                ink::distributed::Input{p.row(slot) + 16 * half},
                params,
                16);
            if (p.controlled) {
                ink::control::reader(p.local, p.branch(slot), ctrl);
            }
        }
    }
    // The final two PACK completions retire all CB6 accesses before
    // these input banks become CB1 stationary projection weights.
    if (pending) {
        done.wait_front(2);
        done.pop_front(2);
    }
    if (!p.mlp) {
#ifdef INK_ROW_OWNER
        for (unsigned i = 0; i < 2; ++i) {
            unsigned col = p.column(p.begin()) + i;
            ink::stream<1, 72, 8>(qkv, col < 70 ? col * 72 : 0);
        }
#elif defined(INK_WIDE_SHARE_W)
        ink::wide::share_weights(qkv, p.group, p.local, 19);
#else
        for (unsigned col = p.local; col < 72; col += 24) {
            ink::stream<1, 72, 8>(qkv, col < 70 ? col * 72 : 0);
        }
#endif
    }
}
