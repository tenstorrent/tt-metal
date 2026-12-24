// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    const auto tile_offset = get_arg(args::tile_offset);

    const auto s = TensorAccessor(tensor::output);

    constexpr uint32_t onetile = 1;

    Noc noc;
    DataflowBuffer dfb_output(dfb::output);
    const auto output_tile_bytes = dfb_output.get_tile_size();

    dfb_output.wait_front(onetile);
    noc.async_write(dfb_output, s, output_tile_bytes, {.offset_bytes = 0}, {.page_id = tile_offset});
    noc.async_write_barrier();
    dfb_output.pop_front(onetile);

}  // void kernel_main()
