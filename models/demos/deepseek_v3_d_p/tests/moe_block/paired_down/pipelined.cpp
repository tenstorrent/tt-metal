// SPDX-License-Identifier: Apache-2.0
// Multiply local, neighboring and opposite slices as they arrive. Reorder their
// partials before reduction to reproduce the rounding in the production head.
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/cb_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_binary.h"

void kernel_main() {
    constexpr uint32_t h = get_named_compile_time_arg_val("h");
    constexpr uint32_t w = get_named_compile_time_arg_val("w");
    constexpr uint32_t scratch = get_named_compile_time_arg_val("scratch");
    constexpr uint32_t held = get_named_compile_time_arg_val("held");
    constexpr uint32_t packed = get_named_compile_time_arg_val("packed");
    constexpr uint32_t relay = get_named_compile_time_arg_val("relay");
    constexpr uint32_t out = get_named_compile_time_arg_val("out");
    constexpr uint32_t cols = get_named_compile_time_arg_val("columns");
    constexpr uint32_t width = get_named_compile_time_arg_val("width");
    constexpr bool forward = get_named_compile_time_arg_val("forward");
    constexpr uint32_t k = 16, stride = 8, ranks = 4;
    static_assert(cols % width == 0 && width <= 4);
    const uint32_t order = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup<SrcOrder::Reverse>(h, w, scratch);

    cb_reserve_back(scratch, 2 * cols);
    cb_reserve_back(held, 2 * cols);
    matmul_block_init<true>(h, w, false, width, 1, 1);
    for (uint32_t src = 0; src < ranks; src++) {
        cb_wait_front(h, k * (src + 1));
        const uint32_t r = (order >> (2 * src)) & 3;
        const uint32_t dst = r < 2 ? scratch : held;
        for (uint32_t step = 0; step < k; step += stride) {
            cb_wait_front(w, (src * k + step + stride) * cols);
            pack_reconfig_l1_acc(step != 0);
            for (uint32_t c = 0; c < cols; c += width) {
                tile_regs_acquire();
                matmul_block_k<true, 1>(
                    h, w, src * k + step, (src * k + step) * cols + c, 0, false, width, 1, 1, stride, cols);
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t i = 0; i < width; i++) {
                    pack_tile<true>(i, dst, (r % 2) * cols + c + i);
                }
                tile_regs_release();
            }
        }
    }
    pack_reconfig_l1_acc(0);
    cb_push_back(scratch, 2 * cols);
    cb_push_back(held, 2 * cols);
    cb_wait_front(scratch, 2 * cols);
    cb_reserve_back(packed, 2 * cols);
    reconfig_data_format_srca(w, scratch);
    copy_init(scratch);
    pack_reconfig_data_format(packed);
    for (uint32_t c = 0; c < 2 * cols; c += width) {
        tile_regs_acquire();
        for (uint32_t i = 0; i < width; i++) {
            copy_tile(scratch, c + i, i);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < width; i++) {
            pack_tile<true>(i, packed, c + i);
        }
        tile_regs_release();
    }
    cb_push_back(packed, 2 * cols);
    cb_wait_front(packed, 2 * cols);
    cb_wait_front(held, 2 * cols);
    reconfig_data_format(held, packed);
    add_init(held, packed);
    cb_reserve_back(relay, cols);
    for (uint32_t c = 0; c < cols; c += width) {
        tile_regs_acquire();
        for (uint32_t i = 0; i < width; i++) {
            add_tiles(held, packed, c + i, c + i, i);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < width; i++) {
            pack_tile<true>(i, relay, c + i);
        }
        tile_regs_release();
    }
    cb_push_back(relay, cols);
    cb_wait_front(relay, cols);
    cb_reserve_back(out, cols);
    constexpr uint32_t first = forward ? relay : packed, second = forward ? packed : relay;
    for (uint32_t c = 0; c < cols; c += width) {
        tile_regs_acquire();
        add_init(held, first);
        for (uint32_t i = 0; i < width; i++) {
            add_tiles(held, first, cols + c + i, (forward ? 0 : cols) + c + i, i);
        }
        add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(second);
        for (uint32_t i = 0; i < width; i++) {
            add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(second, (forward ? cols : 0) + c + i, i);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < width; i++) {
            pack_tile<true>(i, out, c + i);
        }
        tile_regs_release();
    }
    cb_push_back(out, cols);
    cb_pop_front(h, k * ranks);
    cb_pop_front(w, k * ranks * cols);
    cb_pop_front(scratch, 2 * cols);
    cb_pop_front(held, 2 * cols);
    cb_pop_front(packed, 2 * cols);
    cb_pop_front(relay, cols);
}
