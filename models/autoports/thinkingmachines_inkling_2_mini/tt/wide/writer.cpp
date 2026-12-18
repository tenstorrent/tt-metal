// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include "../stripe/dm.hpp"
#include "shape.hpp"
namespace ink::wide {
struct Rows {
    unsigned base;
    void read(unsigned b, unsigned r, unsigned addr, unsigned start, unsigned length) const {
        auto src = TensorAccessor(TensorAccessorArgs<0>(), get_arg_val<uint32_t>(8 + b));
        noc_async_read(src.get_noc_addr(r + base, start), addr, length);
    }
};
inline void barrier(control::Group group, unsigned local) {
    auto xy = group.coord(0);
    Semaphore<>(3).up(Noc(), xy & 255, xy >> 8, 1);
    if (local == 0) {
        group.await(3, 24);
        group.notify(24, 4);
    }
    group.await(4, 1);
}
}  // namespace ink::wide
void kernel_main() {
    using namespace ink;
    const wide::Job p;
    constexpr auto a = TensorAccessorArgs<0>();
    constexpr auto b = TensorAccessorArgs<a.next_compile_time_args_offset()>();
    auto params = TensorAccessor(a, get_arg_val<uint32_t>(15));
    auto dst = TensorAccessor(b, get_arg_val<uint32_t>(16));
    const control::Group group{17};
    DataflowBuffer raw(0), result(7), out(17);
    for (unsigned task = p.first; task < p.tasks(); task += p.stride) {
        stripe::stamp(14);
        if (!p.mlp) {
            raw.reserve_back(wide::inputs);
        }
        for (unsigned half = 0; half < 2; ++half) {
            unsigned row = p.row(task) + half * 16;
            wide::barrier(group, p.local);
            stripe::writer<true>(p.local, p.blocks, p.controlled, p.branch(task), group, wide::Rows{row}, params, 16);
            result.wait_front(3);
            stripe::stamp(12);
#ifdef INK_WIDE_PIPE
            DataflowBuffer done(19);
            done.reserve_back(1);
            done.push_back(1);
#endif
            if (p.mlp) {
                for (unsigned j = 0; j < 16; ++j) {
#ifdef INK_MOE_LOW_X
                    auto bottom = TensorAccessor(b, get_arg_val<uint32_t>(41));
                    auto address = result.get_read_ptr() + j * 384;
                    noc_async_write(address, dst.get_noc_addr(row + j, p.local * 192), 192);
                    noc_async_write(address + 192, bottom.get_noc_addr(row + j, p.local * 192), 192);
#else
                    noc_async_write(result.get_read_ptr() + j * 192, dst.get_noc_addr(row + j, p.local * 192), 192);
#endif
                }
            } else {
                // Each sender supplies three half-tiles. Rotate peers to avoid synchronized incast.
                for (unsigned peer = 0; peer < 24; ++peer) {
                    auto owner = (peer + p.local) % 24;
                    if (!(p.owns(task, owner) || p.owns(task, owner + 24) || p.owns(task, owner + 48))) {
                        continue;
                    }
                    for (unsigned j = 0; j < 3; ++j) {
                        group.send(
                            result,
                            j * 2048,
                            owner,
                            raw.get_write_ptr() + (p.local * 3 + j) * 2048 + half * 1024,
                            1024);
#ifdef INK_LOW_QKV
                        group.send(
                            result,
                            j * 2048 + 1024,
                            owner,
                            raw.get_write_ptr() + (72 + p.local * 3 + j) * 2048 + half * 1024,
                            1024);
#endif
                    }
                }
            }
            noc_async_write_barrier();
            result.pop_front(3);
            stripe::stamp(13);
        }
        if (p.mlp) {
            continue;
        }
        wide::barrier(group, p.local);
        raw.push_back(wide::inputs);
        for (unsigned col = p.local; col < 72; col += 24) {
            if (!p.owns(task, col)) {
                continue;
            }
            out.wait_front(1);
            noc_async_write(out.get_read_ptr(), dst.get_noc_addr(task / p.groups * 70 + col), 4096);
            noc_async_write_barrier();
            out.pop_front(1);
        }
    }
#ifdef INK_STRIPE_COUNTERS
    // Keep the final second half and the boundaries of its enclosing task.
    stripe::stamp(15);
    constexpr auto c = TensorAccessorArgs<b.next_compile_time_args_offset()>();
#ifdef INK_MOE_LOW_X
    const unsigned arg = p.mlp ? 42 : 41;
#else
    constexpr unsigned arg = 41;
#endif
    const auto counters = TensorAccessor(c, get_arg_val<uint32_t>(arg));
    noc_async_write(DataflowBuffer(39).get_write_ptr(), counters.get_noc_addr(24 * p.first + p.local), 64);
    noc_async_write_barrier();
#endif
}
