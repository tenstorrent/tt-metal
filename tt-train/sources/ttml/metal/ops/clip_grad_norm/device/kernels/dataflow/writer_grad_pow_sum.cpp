// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "tt-train/sources/ttml/metal/common/dataflow_utils.hpp"

constexpr uint32_t cb_partial = tt::CBIndex::c_3;
constexpr uint32_t cb_gather = tt::CBIndex::c_4;
constexpr uint32_t cb_out = tt::CBIndex::c_5;

constexpr uint32_t origin_x = get_compile_time_arg_val(0);
constexpr uint32_t origin_y = get_compile_time_arg_val(1);
constexpr uint32_t gather_sem_id = get_compile_time_arg_val(2);
constexpr auto out_args = TensorAccessorArgs<3>();

// Every core hands its partial sum (element 0 of cb_partial) to core 0, which gathers them into a cb_gather tile for
// compute to add up, then writes the device's sum to the output.
void kernel_main() {
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t core_index = get_arg_val<uint32_t>(1);
    const uint32_t num_cores = get_arg_val<uint32_t>(2);

    cb_wait_front(cb_partial, onetile);
    const uint32_t partial = *reinterpret_cast<volatile tt_l1_ptr uint32_t *>(get_read_ptr(cb_partial));
    cb_pop_front(cb_partial, onetile);

    if (core_index != 0U) {
        send_partial_to_origin(partial, core_index, origin_x, origin_y, cb_gather, gather_sem_id);
        return;
    }
    gather_partials_at_origin(partial, num_cores, cb_gather, gather_sem_id);

    const uint32_t tile_bytes = get_tile_size(cb_out);
    write_tiles_by_row(
        cb_out, TensorAccessor(out_args, out_addr, tile_bytes), /* start */ 0, onetile, tile_bytes, onetile);
}
