// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// moe_router top-k, compute: per unit (half row tile; from the reader and the writer in turn: cb_selected,
// cb_selected_odd) the top_k selected scores s_j (one fp32 tile each, column 0) ->
// weights w_j = s_j * route_scale / sum_j s_j (fp32 SFPU adds in top-k order). Softmax routing: s_j = exp(l_j - m)
// of the selected logits first, m the largest of them.

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/binary_max_min.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/dataflow/circular_buffer.h"

namespace {

constexpr uint32_t cb_selected = get_named_compile_time_arg_val("cb_selected");
constexpr uint32_t cb_selected_odd = get_named_compile_time_arg_val("cb_selected_odd");
constexpr uint32_t cb_exp = get_named_compile_time_arg_val("cb_exp");
constexpr uint32_t cb_scale = get_named_compile_time_arg_val("cb_scale");
constexpr uint32_t cb_weights = get_named_compile_time_arg_val("cb_weights");
constexpr uint32_t top_k = get_named_compile_time_arg_val("top_k");
constexpr uint32_t num_units = get_named_compile_time_arg_val("num_units");
constexpr uint32_t num_cores = get_named_compile_time_arg_val("num_cores");
constexpr uint32_t grid_y = get_named_compile_time_arg_val("grid_y");
constexpr uint32_t route_scale_bits = get_named_compile_time_arg_val("route_scale_bits");
constexpr bool softmax = get_named_compile_time_arg_val("softmax") != 0;

FORCE_INLINE void copy_to(uint32_t cb, uint32_t tile, uint32_t slot) {
    copy_init(cb);
    copy_tile(cb, tile, slot);
}

FORCE_INLINE void pack_to(uint32_t slot, uint32_t cb) {
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(slot, cb);
    tile_regs_release();
}

}  // namespace

void kernel_main() {
    compute_kernel_hw_startup(cb_selected, cb_weights);

    const uint32_t me = get_absolute_logical_x() * grid_y + get_absolute_logical_y();
    constexpr uint32_t BASE = num_units / num_cores, REM = num_units % num_cores;
    const uint32_t count = BASE + (me < REM ? 1 : 0);

    CircularBuffer cbexp(cb_exp), cbscale(cb_scale), cbw(cb_weights);
    for (uint32_t u = 0; u < count; ++u) {
        const uint32_t cb_sel = u % 2 == 0 ? cb_selected : cb_selected_odd;
        const uint32_t cb_terms = softmax ? cb_exp : cb_sel;
        CircularBuffer cbsel(cb_sel);
        cbsel.wait_front(top_k);
        if constexpr (softmax) {
            cbscale.reserve_back(1);
            tile_regs_acquire();
            copy_to(cb_sel, 0, 0);
            for (uint32_t j = 1; j < top_k; ++j) {
                copy_to(cb_sel, j, 1);
                binary_max_tile_init();
                binary_max_tile(0, 1, 0);
            }
            pack_to(0, cb_scale);
            cbscale.push_back(1);
            cbscale.wait_front(1);
            cbexp.reserve_back(top_k);
            for (uint32_t j = 0; j < top_k; ++j) {
                tile_regs_acquire();
                copy_to(cb_scale, 0, 0);
                copy_to(cb_sel, j, 1);
                sub_binary_tile_init();
                sub_binary_tile(1, 0, 1);
                exp_tile_init<false>();
                exp_tile<false>(1);
                pack_to(1, cb_exp);
            }
            cbexp.push_back(top_k);
            cbscale.pop_front(1);
            cbexp.wait_front(top_k);
        }

        // route_scale / sum_j s_j
        cbscale.reserve_back(1);
        tile_regs_acquire();
        copy_to(cb_terms, 0, 0);
        for (uint32_t j = 1; j < top_k; ++j) {
            copy_to(cb_terms, j, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
        }
        recip_tile_init();
        recip_tile(0);
        binop_with_scalar_tile_init();
        mul_unary_tile(0, route_scale_bits);
        pack_to(0, cb_scale);
        cbscale.push_back(1);
        cbscale.wait_front(1);

        cbw.reserve_back(top_k);
        for (uint32_t j = 0; j < top_k; ++j) {
            tile_regs_acquire();
            copy_to(cb_terms, j, 0);
            copy_to(cb_scale, 0, 1);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);
            pack_to(0, cb_weights);
        }
        cbw.push_back(top_k);
        cbscale.pop_front(1);
        if constexpr (softmax) {
            cbexp.pop_front(top_k);
        }
        cbsel.pop_front(top_k);
    }
}
