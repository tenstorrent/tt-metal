// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Writing core, writer: the units' residual tiles, a write per branch.
#include "scatter_common.h"
void kernel_main() {
    const uint32_t out_addr = get_arg_val<uint32_t>(0), first = get_arg_val<uint32_t>(1);
    constexpr auto out_args = TensorAccessorArgs<0>();
    constexpr uint32_t BF16_BYTES = 2048;
    const auto out = TensorAccessor(out_args, out_addr);
    for (uint32_t unit = first; unit < UNITS; unit += WRITERS) {
        for (uint32_t b = 0; b < BRANCHES; ++b) {
            cb_wait_front(cb_out, UNIT_TILES);
            for_runs<out_args.is_dram>(unit_tiles(unit), [&](uint32_t k, uint32_t n) {
                noc_async_write(
                    get_read_ptr(cb_out) + k * BF16_BYTES,
                    out.get_noc_addr(b * PAGES + unit_page(unit) + k * BANKS),
                    n * BF16_BYTES);
            });
            noc_async_writes_flushed();
            cb_pop_front(cb_out, UNIT_TILES);
        }
    }
    noc_async_write_barrier();
}
