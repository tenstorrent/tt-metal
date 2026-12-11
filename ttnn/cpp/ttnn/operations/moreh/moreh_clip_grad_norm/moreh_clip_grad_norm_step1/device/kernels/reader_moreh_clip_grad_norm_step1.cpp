// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <tuple>
#include <type_traits>

#include "ttnn/kernel/dataflow/moreh_common.hpp"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    const auto input_index = get_arg(args::input_index);
    const auto num_tiles = get_arg(args::num_tiles);
    const auto decimal = get_arg(args::decimal);
    const auto origin_h = get_arg(args::origin_h);
    const auto origin_w = get_arg(args::origin_w);

    // This core's gradient is member input_index of the sequence. The host binds the members in sequence order with
    // one address word each and gives them inputs.at(0)'s accessor layout, so member 0's layout serves every member.
    using inputs_t = std::remove_cv_t<decltype(tensor::inputs)>;
    using input_0_t = std::tuple_element_t<0, inputs_t>;
    constexpr uint32_t num_inputs = std::tuple_size_v<inputs_t>;
    static_assert(
        std::tuple_element_t<num_inputs - 1, inputs_t>::addr_crta_offset ==
        input_0_t::addr_crta_offset + (num_inputs - 1) * sizeof(uint32_t));
    const auto input_addr = get_common_arg_val<uint32_t>(input_0_t::addr_crta_offset / sizeof(uint32_t) + input_index);
    const auto s = TensorAccessor(input_0_t::args, input_addr);
    // An accessor built from an address carries no binding, so note the sequence's reads for op-to-op R/W inference.
    std::apply(
        [](auto... member) { (tt_buf_rw::note<decltype(member)::addr_crta_offset, tt_buf_rw::kRead>(), ...); },
        tensor::inputs);

    union {
        float f;
        uint32_t u;
    } scaler;
    scaler.f = 1.0f;
    DataflowBuffer dfb_decimal(dfb::decimal);
    DataflowBuffer dfb_one(dfb::one);
    DataflowBuffer dfb_mask_h_w(dfb::mask_h_w);
    fill_cb_with_value(dfb_decimal, decimal);
    fill_cb_with_value(dfb_one, scaler.u);
    generate_mask_h_w_if_needed(dfb_mask_h_w, origin_h, origin_w);

    constexpr uint32_t onetile = 1;

    Noc noc;
    DataflowBuffer dfb_input(dfb::input);
    const auto input_tile_bytes = dfb_input.get_tile_size();

    for (uint32_t tile_idx = 0; tile_idx < num_tiles; ++tile_idx) {
        dfb_input.reserve_back(onetile);
        noc.async_read(s, dfb_input, input_tile_bytes, {.page_id = tile_idx}, {.offset_bytes = 0});
        noc.async_read_barrier();
        dfb_input.push_back(onetile);
    }

}  // void kernel_main()
