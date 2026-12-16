// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"

/**
 * Reader kernel for register-based argmax over a non-HW dim (NC-style).
 *
 * For each output tile this kernel produces on its assigned core, it pushes
 * N = num_reduce_tiles value tiles into dfb::in0. Indices are not staged through
 * a DFB — the compute kernel materializes them as uint32 scalars inside DST via
 * fill_tile_int<UInt32>.
 */

namespace {

inline uint32_t compute_read_tile_id(
    uint32_t output_tile_id, uint32_t reduce_tile_size, uint32_t inner_tile_size, bool dim_is_zero) {
    if (dim_is_zero) {
        return output_tile_id;
    }
    return ((output_tile_id / inner_tile_size) * reduce_tile_size) + (output_tile_id % inner_tile_size);
}

}  // namespace

void kernel_main() {
    // Runtime args
    const uint32_t num_output_tiles = get_arg(args::num_output_tiles);
    const uint32_t start_id = get_arg(args::start_id);
    const uint32_t num_reduce_tiles = get_arg(args::num_reduce_tiles);
    const uint32_t reduce_tile_size = get_arg(args::reduce_tile_size);
    const uint32_t inner_tile_size = get_arg(args::inner_tile_size);
    const uint32_t dim_is_zero = get_arg(args::dim_is_zero);
    const bool dim_is_zero_b = dim_is_zero != 0;

    constexpr uint32_t onetile = 1;

    const auto s0 = TensorAccessor(tensor::input);

    const Noc noc;
    DataflowBuffer dfb(dfb::in0);
    const uint32_t tile_bytes = dfb.get_tile_size();

    for (uint32_t out_i = 0; out_i < num_output_tiles; ++out_i) {
        const uint32_t output_tile_id = start_id + out_i;
        uint32_t read_tile_id = compute_read_tile_id(output_tile_id, reduce_tile_size, inner_tile_size, dim_is_zero_b);

        for (uint32_t k = 0; k < num_reduce_tiles; ++k) {
            dfb.reserve_back(onetile);
            noc.async_read(s0, dfb, tile_bytes, {.page_id = read_tile_id}, {.offset_bytes = 0});
            noc.async_read_barrier();
            dfb.push_back(onetile);

            read_tile_id += inner_tile_size;
        }
    }
}
