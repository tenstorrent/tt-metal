// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include "../kernels/fabric_worker.h"
#include "../controller/dm.hpp"
#include "../attention/sdpa_dm.hpp"
#include "../moe/reader.hpp"
#include "args.hpp"
#ifdef INK_STRIPE_ROWS
#include "../stripe/partition.hpp"
#endif

void kernel_main() {
    using namespace ink;
    using namespace ink::decoder;
    const Plan p;
    constexpr auto a = TensorAccessorArgs<0>();
    constexpr auto b = TensorAccessorArgs<a.next_compile_time_args_offset()>();
    constexpr auto c = TensorAccessorArgs<b.next_compile_time_args_offset()>();
    constexpr auto d = TensorAccessorArgs<c.next_compile_time_args_offset()>();
    constexpr auto e = TensorAccessorArgs<d.next_compile_time_args_offset()>();
    constexpr auto f = TensorAccessorArgs<e.next_compile_time_args_offset()>();
    constexpr auto g = TensorAccessorArgs<f.next_compile_time_args_offset()>();
    const auto ctrl = TensorAccessor(a, get_arg_val<uint32_t>(args));
    const auto qkv = TensorAccessor(a, get_arg_val<uint32_t>(args + 1));
    const auto coeff = TensorAccessor(b, get_arg_val<uint32_t>(args + 2));
    const auto raw = TensorAccessor(c, get_arg_val<uint32_t>(args + 3));
    const auto pos = TensorAccessor(d, get_arg_val<uint32_t>(args + 4));
    const auto pages = TensorAccessor(e, get_arg_val<uint32_t>(args + 5));
    const auto kv = TensorAccessor(f, get_arg_val<uint32_t>(args + 6));
    const auto profiles = TensorAccessor(a, get_arg_val<uint32_t>(args + 7));
    const auto o = TensorAccessor(a, get_arg_val<uint32_t>(args + 8));
    if (p.control) {
#ifdef INK_CTRL_STAGE
#ifndef INK_RESIDENT
#error "A full controller read requires the 48-tile controller bank"
#endif
        // Read the latency-sensitive down block ahead of the longer
        // concurrent QKV streams. At B1 the six short reads can leave
        // the last block waiting behind QKV on the same banks.
        unsigned local = p.worker % 24;
        unsigned base = (p.worker / 24) * 576;
        if (local < 8) {
            stream<15, 36, 36>(ctrl, base + local * 36);
        }
        stream<15, 12, 12>(ctrl, base + 288 + local * 12);
#else
        control::reader(p.worker % 24, p.worker / 24, ctrl);
#endif
    }
    if (p.worker < 70) {
#ifdef INK_RESIDENT
        // CB48 is idle until the first expert down projection.
        stream<48, 72, 24>(qkv, p.worker * 72);
#else
        stream<1, 72, 8>(qkv, p.worker * 72);
#endif
        attn::Grid grid{p.worker, peers, 0, 2};
        attn::prologue_read(grid, p.rows, p.full, coeff, raw, pos, pages, p.chunk);
        attn::sdpa_read(grid, p.rows, p.full, pos, pages, kv, profiles, p.chunk);
    }
    stream<1, 24, 8>(o, p.worker * 24);
    fabric_reader(link, 0);
#ifdef INK_STRIPE_ROWS
    if (p.control && (p.worker < 24 || Partition(p, true).split)) {
        control::reader(p.worker % 24, 3, ctrl);
#else
    if (p.control && p.worker < 24) {
        control::reader(p.worker, 3, ctrl);
#endif
    }
    DataflowBuffer ready(35);
    ready.wait_front(1);
    ready.pop_front(1);
#ifdef INK_PROFILE
    moe::reader<true>(
#else
    moe::reader(
#endif
        p.worker,
        TensorAccessor(a, get_arg_val<uint32_t>(args + 9)),
        TensorAccessor(g, get_arg_val<uint32_t>(args + 10)),
        TensorAccessor(a, get_arg_val<uint32_t>(args + 11)),
#ifdef INK_MOE_OUTER
        TensorAccessor(a, get_arg_val<uint32_t>(args + 12)),
        TensorAccessor(g, get_arg_val<uint32_t>(args + 13)));
#else
        TensorAccessor(a, get_arg_val<uint32_t>(args + 12)));
#endif
    fabric_reader(link, 1);
}
