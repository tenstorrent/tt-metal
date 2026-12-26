// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Writing core, reader: per unit this device's own part into cb_parts beside the peers', which it waits for, and the
// branches' residual tiles and coefficients.
#include "scatter_common.h"
void kernel_main() {
    const uint32_t partial_addr = get_arg_val<uint32_t>(0), residual_addr = get_arg_val<uint32_t>(1),
                   coef_addr = get_arg_val<uint32_t>(2), rank = get_arg_val<uint32_t>(3),
                   first = get_arg_val<uint32_t>(4);
    constexpr uint32_t LANDED = 5;  // the peers' landing counts
    constexpr uint32_t bytes = get_named_compile_time_arg_val("tile_bytes"), BF16_BYTES = 2048;
    constexpr auto partial_args = TensorAccessorArgs<0>();
    constexpr auto residual_args = TensorAccessorArgs<partial_args.next_compile_time_args_offset()>();
    constexpr auto coef_args = TensorAccessorArgs<residual_args.next_compile_time_args_offset()>();
    const auto partial = TensorAccessor(partial_args, partial_addr);
    const auto residual = TensorAccessor(residual_args, residual_addr);
    const auto coef = TensorAccessor(coef_args, coef_addr);
    const auto landed = [](uint32_t s) {
        return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(LANDED + s));
    };
    uint32_t count = 0;
    for (uint32_t unit = first; unit < UNITS; unit += WRITERS, ++count) {
        const uint32_t page = unit_page(unit), tiles = unit_tiles(unit), row = page / SLICE,
                       last = (page + (tiles - 1) * BANKS) / SLICE;
        // the hubs' reads of the partial come first at the DRAM: this core's wait for the packets that need them
        for (uint32_t s = 0; s < DEVICES - 1; ++s) {
            noc_semaphore_wait_min(landed(s), count + 1);
        }
        cb_reserve_back(cb_residual, BRANCHES * UNIT_TILES);
        cb_reserve_back(cb_coef, BRANCHES * COEF_ROWS);
        cb_reserve_back(cb_parts, DEVICES * UNIT_TILES);
        read_unit(partial, rank, unit, get_write_ptr(cb_parts), bytes);
        for (uint32_t b = 0; b < BRANCHES; ++b) {
            for_runs<residual_args.is_dram>(tiles, [&](uint32_t k, uint32_t n) {
                noc_async_read(
                    residual.get_noc_addr(b * PAGES + page + k * BANKS),
                    get_write_ptr(cb_residual) + (b * UNIT_TILES + k) * BF16_BYTES,
                    n * BF16_BYTES);
            });
            for (uint32_t t = row; t <= last; ++t) {
                noc_async_read(
                    coef.get_noc_addr(b * TILE_ROWS + t),
                    get_write_ptr(cb_coef) + (b * COEF_ROWS + t - row) * BF16_BYTES,
                    BF16_BYTES);
            }
        }
        noc_async_read_barrier();
        cb_push_back(cb_residual, BRANCHES * UNIT_TILES);
        cb_push_back(cb_coef, BRANCHES * COEF_ROWS);
        cb_push_back(cb_parts, DEVICES * UNIT_TILES);
    }
    for (uint32_t s = 0; s < DEVICES - 1; ++s) {
        noc_semaphore_set(landed(s), 0);
    }
}
