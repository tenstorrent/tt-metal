// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Writing core, compute: per unit the devices' parts added in the 32-bit DEST (bf16 once), then per branch residual +
// sum x coefficient.
#include "api/compute/bcast.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/circular_buffer.h"
#include "scatter_layout.h"
constexpr uint32_t W = 4;  // DEST window

// f(first tile, tiles) over a unit's tiles, a DEST window at a time, packed to `cb`
template <typename F>
FORCE_INLINE void windows(uint32_t cb, uint32_t tiles, F&& f) {
    CircularBuffer out(cb);
    out.reserve_back(UNIT_TILES);
    for (uint32_t k = 0; k < tiles; k += W) {
        const uint32_t n = tiles - k < W ? tiles - k : W;
        tile_regs_acquire();
        f(k, n);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < n; ++i) {
            pack_tile<true>(i, cb, k + i);
        }
        tile_regs_release();
    }
    out.push_back(UNIT_TILES);
}

void kernel_main() {
    static_assert(DEVICES % 2 == 0);
    CircularBuffer parts(cb_parts), sum(cb_sum), residual(cb_residual), coef(cb_coef);
    compute_kernel_hw_startup(cb_parts, cb_parts, cb_sum);
    for (uint32_t unit = get_arg_val<uint32_t>(0); unit < UNITS; unit += WRITERS) {
        const uint32_t tiles = unit_tiles(unit), column = unit_page(unit) % SLICE;
        parts.wait_front(DEVICES * UNIT_TILES);
        reconfig_data_format(cb_parts, cb_parts);
        add_init(cb_parts, cb_parts, true);
        windows(cb_sum, tiles, [&](uint32_t k, uint32_t n) {
            for (uint32_t d = 0; d < DEVICES; d += 2) {
                for (uint32_t i = 0; i < n; ++i) {
                    add_tiles(cb_parts, cb_parts, d * UNIT_TILES + k + i, (d + 1) * UNIT_TILES + k + i, i);
                }
            }
        });
        parts.pop_front(DEVICES * UNIT_TILES);
        sum.wait_front(UNIT_TILES);
        residual.wait_front(BRANCHES * UNIT_TILES);
        coef.wait_front(BRANCHES * COEF_ROWS);
        reconfig_data_format(cb_sum, cb_coef);
        for (uint32_t b = 0; b < BRANCHES; ++b) {
            windows(cb_out, tiles, [&](uint32_t k, uint32_t n) {
                mul_bcast_cols_init(cb_sum, cb_coef);
                for (uint32_t i = 0; i < n; ++i) {
                    mul_tiles_bcast_cols(cb_sum, cb_coef, k + i, b * COEF_ROWS + (column + (k + i) * BANKS) / SLICE, i);
                }
                add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCB>(cb_residual);
                for (uint32_t i = 0; i < n; ++i) {
                    add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCB>(
                        cb_residual, b * UNIT_TILES + k + i, i);
                }
            });
        }
        sum.pop_front(UNIT_TILES);
        residual.pop_front(BRANCHES * UNIT_TILES);
        coef.pop_front(BRANCHES * COEF_ROWS);
    }
}
