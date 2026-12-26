// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// GR write, compute: residual + block output x coefficient (column broadcast) in one DEST pass, packed bf16.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/bcast.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/circular_buffer.h"
void kernel_main() {
    const uint32_t count = get_arg_val<uint32_t>(0);
    constexpr uint32_t block = get_named_compile_time_arg_val("block");
    static_assert(block <= 4, "one DEST window");
    constexpr uint32_t cb_residual = 0, cb_rows = 1, cb_coef = 2, cb_out = 16;
    CircularBuffer residual(cb_residual), rows(cb_rows), coef(cb_coef), out(cb_out);
    compute_kernel_hw_startup(cb_rows, cb_coef, cb_out);
    for (uint32_t u = 0; u < count; ++u) {
        residual.wait_front(block);
        rows.wait_front(block);
        coef.wait_front(1);
        tile_regs_acquire();
        reconfig_data_format_srca(cb_residual, cb_rows);
        mul_bcast_cols_init(cb_rows, cb_coef);
        for (uint32_t i = 0; i < block; ++i) {
            mul_tiles_bcast_cols(cb_rows, cb_coef, i, 0, i);
        }
        reconfig_data_format_srca(cb_rows, cb_residual);
        add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCB>(cb_residual);
        for (uint32_t i = 0; i < block; ++i) {
            add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCB>(cb_residual, i, i);
        }
        tile_regs_commit();
        tile_regs_wait();
        out.reserve_back(block);
        for (uint32_t i = 0; i < block; ++i) {
            pack_tile(i, cb_out);
        }
        tile_regs_release();
        out.push_back(block);
        residual.pop_front(block);
        rows.pop_front(block);
        coef.pop_front(1);
    }
}
