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
inline void distribute(unsigned start, unsigned target) {
    auto count = get_arg_val<uint32_t>(41);
    for (unsigned i = 0; i < count; ++i) {
        auto rect = get_arg_val<uint32_t>(42 + i);
        unsigned l = rect & 255, t = (rect >> 8) & 255, r = (rect >> 16) & 255, b = rect >> 24;
        unsigned total = (r - l + 1) * (b - t + 1);
        bool here = my_x[0] >= l && my_x[0] <= r && my_y[0] >= t && my_y[0] <= b;
        constexpr bool rev = noc_index != 0;
        for (unsigned j = 0; j < 16; ++j) {
            unsigned src = start + j * 192, dst = target + j * 4608;
            if (total == 1) {
                noc_async_write(src, get_noc_addr(l, t, dst), 192);
            } else {
                auto remote = get_noc_multicast_addr(rev ? r : l, rev ? b : t, rev ? l : r, rev ? t : b, dst);
                if (here) {
                    noc_async_write_multicast_loopback_src(src, remote, 192, total);
                } else {
                    noc_async_write_multicast(src, remote, 192, total);
                }
            }
        }
    }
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
    DataflowBuffer raw(2), result(7), out(17);
    for (unsigned task = p.first; task < p.tasks(); task += p.stride) {
        if (!p.mlp) {
            raw.reserve_back(72);
        }
        for (unsigned half = 0; half < 2; ++half) {
            unsigned row = p.row(task) + half * 16;
            wide::barrier(group, p.local);
            stripe::writer<true>(p.local, p.blocks, p.controlled, p.branch(task), group, wide::Rows{row}, params, 16);
            result.wait_front(3);
            if (p.mlp) {
                for (unsigned j = 0; j < 16; ++j) {
                    noc_async_write(result.get_read_ptr() + j * 192, dst.get_noc_addr(row + j, p.local * 192), 192);
                }
            } else {
                wide::distribute(result.get_read_ptr(), raw.get_write_ptr() + half * 16 * 4608 + p.local * 192);
            }
            noc_async_write_barrier();
            result.pop_front(3);
        }
        if (p.mlp) {
            continue;
        }
        wide::barrier(group, p.local);
        raw.push_back(72);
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
}
