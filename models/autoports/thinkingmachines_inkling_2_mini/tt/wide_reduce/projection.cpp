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
    matmul_block_init(22, 23);
    w.wait_front(2 * ktiles);
    for (unsigned start = 0; start < blocks; start += wave) {
        x.wait_front(wave * 2 * ktiles);
        for (unsigned slot = 0; slot < 2; ++slot) {
            out.reserve_back(wave);
            pair.reserve_back(2 * wave);
            for (unsigned plane = 0; plane < 2; ++plane) {
                tile_regs_acquire();
                for (unsigned k = 0; k < ktiles; ++k) {
                    for (unsigned j = 0; j < wave; ++j) {
                        matmul_block(22, 23, (2 * k + plane) * wave + j, slot * ktiles + k, j, 0, 1, 1, 1);
                    }
                }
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
        for (unsigned g = 0; g < ktiles; g += 4) {
            for (unsigned u = 0; u < 4; ++u) {
                const unsigned k = g + (u + worker) % 4;
                for (unsigned plane = 0; plane < 2; ++plane) {
                    auto src = TensorAccessor(a, get_arg_val<uint32_t>(3 + plane));
                    for (unsigned j = 0; j < wave; ++j) {
                        const unsigned page = (start + j) * ktiles + k;
                        noc.async_read(
                            src, x, 2048, {.page_id = page}, {.offset_bytes = ((2 * k + plane) * wave + j) * 2048});
                    }
                }
            }
            noc.async_read_barrier();
        }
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
