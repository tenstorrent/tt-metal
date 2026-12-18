// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#ifdef COMPILE_FOR_TRISC
#include "local.hpp"
#else
#include "../kernels/stream.hpp"
#endif

constexpr unsigned rows = INK_WO_ROWS, depth = 24, block = 8;
constexpr bool local = INK_WO_LOCAL, quad = INK_WO_QUAD, single = INK_WO_SINGLE;

void kernel_main() {
#ifdef COMPILE_FOR_TRISC
    compute_kernel_hw_startup<SrcOrder::Reverse>(0, single ? 1 : 2, 16);
    if constexpr (single) {
        DataflowBuffer x(0), w(1), y(16);
        matmul_block_init(0, 1);
        tile_regs_acquire();
        for (unsigned k = 0; k < depth; k += block) {
            x.wait_front((k + block) * rows);
            w.wait_front(block);
            for (unsigned j = 0; j < block; ++j) {
                for (unsigned r = 0; r < rows; ++r) {
                    matmul_block(0, 1, (k + j) * rows + r, j, r, 0, 1, 1, 1);
                }
            }
            w.pop_front(block);
        }
        tile_regs_commit();
        x.pop_front(depth * rows);
        y.reserve_back(rows);
        tile_regs_wait();
        for (unsigned r = 0; r < rows; ++r) {
            pack_tile(r, 16);
        }
        tile_regs_release();
        y.push_back(rows);
    } else {
        ink::control::local_projection<0, 1, 2, 16, depth, block, rows, local, quad>();
    }
#else
    constexpr auto args = TensorAccessorArgs<0>();
    const auto worker = get_arg_val<uint32_t>(0);
    const auto source = TensorAccessor(args, get_arg_val<uint32_t>(1));
#ifdef COMPILE_FOR_NCRISC
    if constexpr (single || local) {
        ink::stream<1, depth, block>(source, worker * depth);
    } else {
        ink::stream<2, depth * 8, 8>(source, worker * depth * 8);
    }
#else
    constexpr auto out_args = TensorAccessorArgs<args.next_compile_time_args_offset()>();
    const auto out = TensorAccessor(out_args, get_arg_val<uint32_t>(2));
    ink::stream<0, depth * rows, block * rows>(source, 0);
    DataflowBuffer y(16);
    const Noc noc;
    y.wait_front(rows);
    for (unsigned r = 0; r < rows; ++r) {
        noc.async_write(y, out, 4096, {.offset_bytes = r * 4096}, {.page_id = worker * rows + r});
    }
    noc.async_write_barrier();
    y.pop_front(rows);
#endif
#endif
}
