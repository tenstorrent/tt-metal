// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#ifdef COMPILE_FOR_TRISC
#include "../kernels/gemm.hpp"
#else
#include "../controller/dm.hpp"
#endif

constexpr unsigned wave = 8;
#ifdef COMPILE_FOR_NCRISC
namespace ink::wide {
inline void wait(control::Group group, unsigned local) {
    const Noc noc;
    auto xy = group.coord(0);
    Semaphore<>(0).up(noc, xy & 255, xy >> 8, 1);
    if (!local) {
        group.await(0, 24);
        group.notify(24, 1);
    }
    group.await(1, 1);
}
inline void multicast(unsigned src, unsigned dst, unsigned count) {
    unsigned rects = get_arg_val<uint32_t>(28);
    for (unsigned i = 0; i < rects; ++i) {
        auto rect = get_arg_val<uint32_t>(29 + i);
        unsigned l = rect & 255, t = (rect >> 8) & 255, r = (rect >> 16) & 255, b = rect >> 24;
        unsigned total = (r - l + 1) * (b - t + 1);
        bool here = my_x[0] >= l && my_x[0] <= r && my_y[0] >= t && my_y[0] <= b;
        constexpr bool rev = noc_index != 0;
        for (unsigned j = 0; j < count; ++j) {
            unsigned start = src + j * 2048, end = dst + j * 24 * 2048;
            if (total == 1) {
                noc_async_write(start, get_noc_addr(l, t, end), 2048);
            } else {
                auto remote = get_noc_multicast_addr(rev ? r : l, rev ? b : t, rev ? l : r, rev ? t : b, end);
                if (here) {
                    noc_async_write_multicast_loopback_src(start, remote, 2048, total);
                } else {
                    noc_async_write_multicast(start, remote, 2048, total);
                }
            }
        }
    }
    noc_async_write_barrier();
}
}  // namespace ink::wide
#endif

void kernel_main() {
    const auto blocks = get_arg_val<uint32_t>(0);
#ifdef COMPILE_FOR_TRISC
    compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, 16);
    DataflowBuffer x(0), w(1), out(16);
    matmul_block_init(0, 1);
    w.wait_front(24);
    for (unsigned start = 0; start < blocks; start += wave) {
        x.wait_front(wave * 24);
        out.reserve_back(wave);
        unsigned rows = blocks - start < wave ? blocks - start : wave;
        for (unsigned base = 0; base < rows; base += 4) {
            unsigned n = rows - base < 4 ? rows - base : 4;
            tile_regs_acquire();
            for (unsigned k = 0; k < 24; ++k) {
                for (unsigned j = 0; j < n; ++j) {
                    matmul_block(0, 1, (base + j) * 24 + k, k, j, 0, 1, 1, 1);
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            for (unsigned j = 0; j < n; ++j) {
                pack_tile(j, 16);
            }
            tile_regs_release();
        }
        x.pop_front(wave * 24);
        out.push_back(wave);
    }
    w.pop_front(24);
#else
    constexpr auto a = TensorAccessorArgs<0>();
    auto worker = get_arg_val<uint32_t>(1);
    auto tensor = TensorAccessor(a, get_arg_val<uint32_t>(2));
#ifdef COMPILE_FOR_NCRISC
    auto w = TensorAccessor(a, get_arg_val<uint32_t>(3));
    const ink::control::Group group{4};
    const auto local = worker % 24;
    DataflowBuffer x(0), temp(2);
    ink::stream<1, 24, 8>(w, worker * 24);
    for (unsigned start = 0; start < blocks; start += wave) {
        unsigned n = blocks - start < wave ? blocks - start : wave;
        for (unsigned j = 0; j < n; ++j) {
            noc_async_read(tensor.get_noc_addr((start + j) * 24 + local), temp.get_write_ptr() + j * 2048, 2048);
        }
        x.reserve_back(wave * 24);
        noc_async_read_barrier();
        ink::wide::wait(group, local);
        ink::wide::multicast(temp.get_write_ptr(), x.get_write_ptr() + local * 2048, n);
        ink::wide::wait(group, local);
        x.push_back(wave * 24);
    }
#else
    DataflowBuffer out(16);
    for (unsigned start = 0; start < blocks; start += wave) {
        out.wait_front(wave);
        for (unsigned j = 0; j < wave && j + start < blocks; ++j) {
            noc_async_write(out.get_read_ptr() + j * 4096, tensor.get_noc_addr((start + j) * 72 + worker), 4096);
        }
        noc_async_write_barrier();
        out.pop_front(wave);
    }
#endif
#endif
}
