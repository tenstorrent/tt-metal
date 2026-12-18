// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <tuple>
#include <type_traits>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    const auto input_index = get_arg(args::input_index);
    const auto num_tiles = get_arg(args::num_tiles);

    constexpr uint32_t onetile = 1;

    // output: the gradient this core scales in place, member input_index of the sequence (laid out as in the reader).
    using inputs_t = std::remove_cv_t<decltype(tensor::inputs)>;
    using input_0_t = std::tuple_element_t<0, inputs_t>;
    constexpr uint32_t num_inputs = std::tuple_size_v<inputs_t>;
    static_assert(
        std::tuple_element_t<num_inputs - 1, inputs_t>::addr_crta_offset ==
        input_0_t::addr_crta_offset + (num_inputs - 1) * sizeof(uint32_t));
    const auto output_addr = get_common_arg_val<uint32_t>(input_0_t::addr_crta_offset / sizeof(uint32_t) + input_index);
    const auto s = TensorAccessor(input_0_t::args, output_addr);
    // An accessor built from an address carries no binding, so note the sequence's writes for op-to-op R/W inference.
    std::apply(
        [](auto... member) { (tt_buf_rw::note<decltype(member)::addr_crta_offset, tt_buf_rw::kWrite>(), ...); },
        tensor::inputs);

    Noc noc;
    DataflowBuffer dfb_output(dfb::output);
    const auto output_tile_bytes = dfb_output.get_tile_size();

    // output
    for (uint32_t tile_idx = 0; tile_idx < num_tiles; ++tile_idx) {
        dfb_output.wait_front(onetile);
        noc.async_write(dfb_output, s, output_tile_bytes, {.offset_bytes = 0}, {.page_id = tile_idx});
        noc.async_write_barrier();
        dfb_output.pop_front(onetile);
    }

}  // void kernel_main()
