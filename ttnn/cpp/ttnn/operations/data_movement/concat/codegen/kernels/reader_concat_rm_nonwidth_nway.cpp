// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// N-way non-width reader: every output stick comes whole from one input, so a cursor walks per-input blocks.
#include <tuple>
#include <type_traits>
#include <utility>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "experimental/kernel_args.h"

using InputTokens = std::remove_cv_t<decltype(tensor::inputs)>;
constexpr uint32_t NUM_INPUTS = std::tuple_size_v<InputTokens>;
template <uint32_t Index>
using InputToken = std::tuple_element_t<Index, InputTokens>;

template <size_t... Index>
constexpr bool same_bank_type(std::index_sequence<Index...>) {
    return ((InputToken<Index>::args_t::is_dram == InputToken<0>::args_t::is_dram) && ...);
}

// Every input has the same width, so with a common bank type they share one accessor and page size.
constexpr bool UNIFORM_PLACEMENT = same_bank_type(std::make_index_sequence<NUM_INPUTS>{});

// The uniform path picks an input's base address at run time, so the binding address words must be consecutive.
constexpr uint32_t FIRST_ADDRESS_WORD = InputToken<0>::addr_crta_offset / sizeof(uint32_t);
template <size_t... Index>
constexpr bool consecutive_address_words(std::index_sequence<Index...>) {
    return ((InputToken<Index>::addr_crta_offset / sizeof(uint32_t) == FIRST_ADDRESS_WORD + Index) && ...);
}
static_assert(!UNIFORM_PLACEMENT || consecutive_address_words(std::make_index_sequence<NUM_INPUTS>{}));

// Mixed DRAM/L1 inputs carry distinct accessor types, so the one to read through is picked by walking the inputs.
template <uint32_t Index, typename Dfb>
FORCE_INLINE void read_stick(Noc& noc, Dfb& cb, uint32_t input, uint32_t stick_id, uint32_t l1_offset) {
    if constexpr (UNIFORM_PLACEMENT) {
        constexpr auto args = InputToken<0>::args;
        constexpr uint32_t page_bytes = InputToken<0>::args_t::AlignedPageSize;
        const auto source = TensorAccessor(args, get_common_arg_val<uint32_t>(FIRST_ADDRESS_WORD + input));
        noc.async_read(source, cb, page_bytes, {.page_id = stick_id}, {.offset_bytes = l1_offset});
    } else if constexpr (Index < NUM_INPUTS) {
        if (input == Index) {
            // Compile-time so the accessor's page arithmetic and the read size fold to constants.
            constexpr uint32_t page_bytes = InputToken<Index>::args_t::AlignedPageSize;
            const auto source = TensorAccessor(std::get<Index>(tensor::inputs));
            noc.async_read(source, cb, page_bytes, {.page_id = stick_id}, {.offset_bytes = l1_offset});
        } else {
            read_stick<Index + 1>(noc, cb, input, stick_id, l1_offset);
        }
    }
}

void kernel_main() {
    constexpr uint32_t BATCH = get_arg(args::batch);
    constexpr uint32_t CB_PAGE_SIZE = get_arg(args::out_page_size);
    uint32_t num_sticks = get_arg(args::num_sticks);
    uint32_t current_input = get_arg(args::start_tensor);
    uint32_t current_input_stick = get_arg(args::start_tensor_id);

    const auto block_sizes = get_arg(args::sticks_per_block);
    const auto first_stick_ids = get_arg(args::page_ids);
    uint32_t sticks_per_block[NUM_INPUTS];
    uint32_t stick_ids[NUM_INPUTS];
    for (uint32_t input = 0; input < NUM_INPUTS; ++input) {
        sticks_per_block[input] = block_sizes[input];
        stick_ids[input] = first_stick_ids[input];
    }

    Noc noc;
    DataflowBuffer input_cb(dfb::out);

    uint32_t sticks_left = num_sticks;
    while (sticks_left > 0) {
        const uint32_t batch = (sticks_left < BATCH) ? sticks_left : BATCH;
        input_cb.reserve_back(batch);
        uint32_t l1_offset = 0;

        for (uint32_t stick = 0; stick < batch; ++stick) {
            read_stick<0>(noc, input_cb, current_input, stick_ids[current_input]++, l1_offset);
            l1_offset += CB_PAGE_SIZE;

            current_input_stick++;
            if (current_input_stick == sticks_per_block[current_input]) {
                current_input_stick = 0;
                current_input++;
                if (current_input == NUM_INPUTS) {
                    current_input = 0;
                }
            }
        }
        noc.async_read_barrier();
        input_cb.push_back(batch);
        sticks_left -= batch;
    }
}
