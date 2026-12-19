// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#ifdef COMPILE_FOR_TRISC
#include "local.hpp"
#ifdef INK_MASK_FOLD
#include "fold.hpp"
#endif
#else
#include "../kernels/stream.hpp"
#endif

constexpr unsigned rows = INK_MASK_ROWS, depth = INK_MASK_DEPTH;
#ifdef INK_HALF_WO
// Use the same operand ID as decode for the standard half-input call.
constexpr unsigned operand = 3;
#else
constexpr unsigned operand = 0;
#endif
constexpr unsigned columns = depth == 2 ? 6 : 1;
constexpr unsigned block = depth == 24 ? 8 : 6;
constexpr unsigned inputs = rows * depth, weights = columns * depth, outputs = rows * columns;
constexpr bool local = INK_MASK_LOCAL, quad = INK_MASK_QUAD, single = INK_MASK_SINGLE;

void kernel_main() {
#ifdef COMPILE_FOR_TRISC
    compute_kernel_hw_startup<SrcOrder::Reverse>(operand, single ? 1 : 2, 16);
    if constexpr (columns == 6) {
#ifdef INK_CTRL_UP_INPUT
        DataflowBuffer x(0), w(1), split(2), y(16);
        x.wait_front(2);
        split.reserve_back(36);
        [[maybe_unused]] const auto src = x.get_tile_address(0);
#ifdef TRISC_PACK
        ink::control::mask_up_input(src, split.get_write_ptr() << 4, get_arg_val<uint32_t>(0));
#endif
        split.push_back(36);
        split.wait_front(36);
        x.pop_front(2);
        w.wait_front(12);
        reconfig_data_format<SrcOrder::Reverse>(2, 1);
#ifdef INK_CTRL_UP_BLOCK
        matmul_block_init<true>(2, 1, 0, 1, 1, 8);
#else
        matmul_block_init(2, 1);
#endif
        for (unsigned half = 0; half < 2; ++half) {
            tile_regs_acquire();
            ink::control::input_up_half<2, 1>(half);
            tile_regs_commit();
            y.reserve_back(3);
            tile_regs_wait();
            for (unsigned j = 0; j < 3; ++j) {
                pack_tile(j, 16);
            }
            tile_regs_release();
            y.push_back(3);
        }
        w.pop_front(12);
        split.pop_front(36);
#else
        ink::control::local_up<0, 1, 2, 16, local, single>();
#endif
    } else if constexpr (single) {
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
#ifdef INK_MASK_FOLD
        ink::control::folded_projection<operand, 1, 2, 16, depth>(INK_MASK_FOLD);
#elif defined(INK_MASK_DECODER)
        ink::control::local_projection<operand, 1, 2, 16, depth, block, rows, local, quad, 3, 24>();
#else
        ink::control::local_projection<0, 1, 2, 16, depth, block, rows, local, quad>();
#endif
    }
#else
    constexpr auto args = TensorAccessorArgs<0>();
    const auto worker = get_arg_val<uint32_t>(0);
    const auto source = TensorAccessor(args, get_arg_val<uint32_t>(1));
#ifdef COMPILE_FOR_NCRISC
    if constexpr (single || local) {
        ink::stream<1, weights, block>(source, worker * weights);
    } else {
        ink::stream<2, weights * 8, 8>(source, worker * weights * 8);
    }
#else
    constexpr auto out_args = TensorAccessorArgs<args.next_compile_time_args_offset()>();
    const auto out = TensorAccessor(out_args, get_arg_val<uint32_t>(2));
    ink::stream<operand, inputs, depth == 2 ? 2 : block * rows>(source, depth == 24 ? 0 : worker * inputs);
    DataflowBuffer y(16);
    const Noc noc;
    y.wait_front(outputs);
    for (unsigned r = 0; r < outputs; ++r) {
        noc.async_write(y, out, 4096, {.offset_bytes = r * 4096}, {.page_id = worker * outputs + r});
    }
    noc.async_write_barrier();
    y.pop_front(outputs);
#endif
#endif
}
