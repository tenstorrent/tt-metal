// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// ttnn.bringup.ds41.unpack_fp8_rows (fp8_rows.py), writer (NoC 0): each band's 4 bfloat8_b tiles to pages
// out_page0 + 4 b + t of the [.., M, 128] TILE output. common: out address. per core (value slots): out_page0, nbands
// (the band split as the reader's). Option targets (define UNPACK_TARGETS, GP.2): each target's out address, first
// page and band count in common slots after these.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "unpack_fp8_rows_args.hpp"

using namespace unpack_fp8_rows;

void kernel_main() {
    constexpr uint32_t cb_out = get_compile_time_arg_val(writer_ct::CB_OUT);
    constexpr uint32_t GX = get_compile_time_arg_val(writer_ct::GX);
    constexpr uint32_t NCORES = get_compile_time_arg_val(writer_ct::NCORES);
    constexpr auto o_args = TensorAccessorArgs<writer_ct::COUNT>();
    const uint32_t tile_bytes = get_tile_size(cb_out);
#ifndef UNPACK_TARGETS
    const auto out = TensorAccessor(o_args, get_common_arg_val<uint32_t>(writer_common::OUT_ADDR), tile_bytes);
#endif
#ifdef UNPACK_COMMON_VALUES  // (option common_values: common args 1, 2)
    const uint32_t out_page0 = get_common_arg_val<uint32_t>(writer_common::OUT_PAGE0);
    const uint32_t nbands = get_common_arg_val<uint32_t>(writer_common::NBANDS);
#else
    const uint32_t out_page0 = get_arg_val<uint32_t>(writer_rt::OUT_PAGE0);
    const uint32_t nbands = get_arg_val<uint32_t>(writer_rt::NBANDS);
#endif
    const uint32_t c = static_cast<uint32_t>(get_absolute_logical_y()) * GX + get_absolute_logical_x();
    const uint32_t per = nbands / NCORES, extra = nbands % NCORES;
    const uint32_t count = per + (c < extra ? 1u : 0u);
    const uint32_t first = c * per + (c < extra ? c : extra);
#ifdef UNPACK_TARGETS
    // Option targets (GP.2): band b of the concatenated targets; target t's values at COUNT + 3 t.
    (void)out_page0;
    auto target_arg = [](uint32_t t, uint32_t field) {
        return get_common_arg_val<uint32_t>(writer_common::COUNT + target_common::COUNT * t + field);
    };
    uint32_t tg = 0, t_first = 0;
    uint32_t t_bands = target_arg(0, target_common::NBANDS);
#endif
    for (uint32_t b = first; b < first + count; ++b) {
#ifdef UNPACK_TARGETS
        while (b >= t_first + t_bands) {
            t_first += t_bands;
            t_bands = target_arg(++tg, target_common::NBANDS);
        }
        const auto out = TensorAccessor(o_args, target_arg(tg, target_common::ADDR), tile_bytes);
        const uint32_t page0 = target_arg(tg, target_common::PAGE0) + 4 * (b - t_first);
#else
        const uint32_t page0 = out_page0 + 4 * b;
#endif
        cb_wait_front(cb_out, 4);
        uint32_t l1 = get_read_ptr(cb_out);
        for (uint32_t t = 0; t < 4; ++t, l1 += tile_bytes) {
            noc_async_write(l1, out.get_noc_addr(page0 + t), tile_bytes);
        }
        noc_async_write_barrier();
        cb_pop_front(cb_out, 4);
    }
}
