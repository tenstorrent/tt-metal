// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#ifdef COMPILE_FOR_TRISC
#include "../kernels/gemm.hpp"
#include "../wide/planes.hpp"
#else
#include "../kernels/stream.hpp"
#include "api/semaphore.h"
#endif

// Each independent producer writes two 32-channel stripes. Reductions
// on the destination workers may begin after four 32-token blocks.
void kernel_main() {
    constexpr uint32_t wave = 4, ktiles = 24;
    const auto blocks = get_arg_val<uint32_t>(0);
#ifdef COMPILE_FOR_TRISC
    compute_kernel_hw_startup<SrcOrder::Reverse>(22, 23, 24);
    DataflowBuffer x(22), w(23), pair(24), out(25);
#ifdef INK_WO_BLOCK
    matmul_block_init<true>(22, 23, 0, 1, wave, ktiles);
#else
    matmul_block_init(22, 23);
#endif
    w.wait_front(2 * ktiles);
    for (unsigned start = 0; start < blocks; start += wave) {
        x.wait_front(wave * 2 * ktiles);
        for (unsigned slot = 0; slot < 2; ++slot) {
            out.reserve_back(wave);
            pair.reserve_back(2 * wave);
            for (unsigned plane = 0; plane < 2; ++plane) {
                tile_regs_acquire();
#ifdef INK_WO_BLOCK
                matmul_block_k<true>(22, 23, plane * wave * ktiles, slot * ktiles, 0, 0, 1, wave, ktiles, ktiles, 1);
#else
                for (unsigned k = 0; k < ktiles; ++k) {
                    for (unsigned j = 0; j < wave; ++j) {
                        matmul_block(22, 23, (2 * k + plane) * wave + j, slot * ktiles + k, j, 0, 1, 1, 1);
                    }
                }
#endif
                tile_regs_commit();
                tile_regs_wait();
                for (unsigned j = 0; j < wave; ++j) {
                    pack_tile(j, 24);
                }
                tile_regs_release();
            }
            ink::wide::combine(pair, out, wave);
            out.push_back(wave);
        }
        x.pop_front(wave * 2 * ktiles);
    }
    w.pop_front(2 * ktiles);
#elif defined(COMPILE_FOR_NCRISC)
    constexpr auto a = TensorAccessorArgs<0>();
    const unsigned worker = get_arg_val<uint32_t>(1);
    auto weights = TensorAccessor(a, get_arg_val<uint32_t>(2));
    ink::stream<23, 48, 8>(weights, worker * 48);
    const Noc noc;
    DataflowBuffer x(22);
    for (unsigned start = 0; start < blocks; start += wave) {
        x.reserve_back(wave * 2 * ktiles);
#ifdef INK_WO_SHARE
        // Each of three groups of twelve assembles an entire wave.
        // The circular buffer holds two waves. Wait for every reserve
        // before writing to the corresponding bank on another core.
        constexpr unsigned members = 12, pieces = wave * 2 * ktiles / members;
        static_assert(pieces == 16);
        const unsigned local = worker % members;
        const unsigned first = local * pieces;
        const unsigned expected = (start / wave + 1) * (members - 1);
        auto visit = [&](auto action) {
            for (unsigned j = 1; j < members; ++j) {
                unsigned pos = (local + j) % members;
                auto xy = get_arg_val<uint32_t>(5 + pos);
                action(xy & 255, xy >> 8);
            }
        };
        visit([&](unsigned px, unsigned py) { Semaphore<>(3).up(noc, px, py, 1); });
        auto src = TensorAccessor(a, get_arg_val<uint32_t>(3 + first / (wave * ktiles)));
        for (unsigned j = 0; j < pieces; ++j) {
            const unsigned page = start * ktiles + first % (wave * ktiles) + j;
            noc.async_read(src, x, 2048, {.page_id = page}, {.offset_bytes = (first + j) * 2048});
        }
        noc.async_read_barrier();
        Semaphore<>(3).wait_min(expected);
        const unsigned addr = x.get_write_ptr() + first * 2048;
        visit([&](unsigned px, unsigned py) {
            noc_async_write(addr, get_noc_addr(px, py, addr), 16384);
            noc_async_write(addr + 16384, get_noc_addr(px, py, addr + 16384), 16384);
        });
        noc.async_write_barrier();
        visit([&](unsigned px, unsigned py) { Semaphore<>(4).up(noc, px, py, 1); });
        Semaphore<>(4).wait_min(expected);
        noc.async_atomic_barrier();
#else
        for (unsigned g = 0; g < ktiles; g += 4) {
            for (unsigned u = 0; u < 4; ++u) {
                const unsigned k = g + (u + worker) % 4;
                for (unsigned plane = 0; plane < 2; ++plane) {
                    auto src = TensorAccessor(a, get_arg_val<uint32_t>(3 + plane));
                    for (unsigned j = 0; j < wave; ++j) {
                        const unsigned page = (start + j) * ktiles + k;
#ifdef INK_WO_BLOCK
                        const unsigned dest = (plane * wave + j) * ktiles + k;
#else
                        const unsigned dest = (2 * k + plane) * wave + j;
#endif
                        noc.async_read(src, x, 2048, {.page_id = page}, {.offset_bytes = dest * 2048});
                    }
                }
            }
            noc.async_read_barrier();
        }
#endif
        x.push_back(wave * 2 * ktiles);
    }
#else
    DataflowBuffer addr(0), out(25);
    const Noc noc;
    const unsigned base = addr.get_write_ptr();
    for (unsigned start = 0; start < blocks; start += wave) {
        for (unsigned slot = 0; slot < 2; ++slot) {
            out.wait_front(wave);
            const unsigned xy = get_arg_val<uint32_t>(1 + slot);
            noc_async_write(out.get_read_ptr(), get_noc_addr(xy & 255, xy >> 8, base + start * 4096), wave * 4096);
            noc.async_write_barrier();
            Semaphore<>(2).up(noc, xy & 255, xy >> 8, wave);
            out.pop_front(wave);
        }
    }
    noc.async_atomic_barrier();
#endif
}
