// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include "../stripe/dm.hpp"
#include "shape.hpp"
#ifdef INK_WIDE_PIPE
namespace ink::wide {
struct Input {
    unsigned base;
    void read(unsigned b, unsigned r, unsigned addr, unsigned start, unsigned length) const {
        constexpr auto a = TensorAccessorArgs<0>();
        auto src =
            TensorAccessor(TensorAccessorArgs<a.next_compile_time_args_offset()>(), get_arg_val<uint32_t>(10 + b));
        noc_async_read(src.get_noc_addr(r + base, start), addr, length);
    }
};
}  // namespace ink::wide
#endif
void kernel_main() {
    const ink::wide::Job p;
    constexpr auto a = TensorAccessorArgs<0>();
    auto qkv = TensorAccessor(a, get_arg_val<uint32_t>(8));
    auto ctrl = TensorAccessor(a, get_arg_val<uint32_t>(9));
    if (p.first >= p.tasks()) {
        return;
    }
#ifdef INK_WIDE_PIPE
    auto params = TensorAccessor(TensorAccessorArgs<a.next_compile_time_args_offset()>(), get_arg_val<uint32_t>(17));
    // CB6 pop is issued by UNPACK. PACK can still be reading the
    // residuals. Recycle a bank only after result publication.
    DataflowBuffer done(19);
    unsigned sent = 0;
    const auto fetch = [&](unsigned task, unsigned half) {
        if (sent++ >= 2) {
            done.wait_front(1);
            done.pop_front(1);
        }
        ink::stripe::fetch<true>(
            p.local, p.blocks, p.controlled, p.branch(task), ink::wide::Input{p.row(task) + 16 * half}, params, 16);
    };
    fetch(p.first, 0);
#endif
    if (!p.mlp) {
        for (unsigned col = p.local; col < 72; col += 24) {
            ink::stream<1, 72, 8>(qkv, col < 70 ? col * 72 : 0);
        }
    }
#ifdef INK_WIDE_PIPE
    for (unsigned task = p.first; task < p.tasks(); task += p.stride) {
        for (unsigned half = 0; half < 2; ++half) {
            if (task != p.first || half) {
                fetch(task, half);
            }
            if (p.controlled) {
                ink::control::reader(p.local, p.branch(task), ctrl);
            }
        }
    }
    done.wait_front(2);
    done.pop_front(2);
#else
    if (p.controlled) {
        for (unsigned task = p.first; task < p.tasks(); task += p.stride) {
            for (unsigned half = 0; half < 2; ++half) {
                ink::control::reader(p.local, p.branch(task), ctrl);
            }
        }
    }
#endif
}
