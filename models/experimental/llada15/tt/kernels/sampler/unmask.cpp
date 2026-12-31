// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Writes the most confident prediction among the open, still masked positions, and counts the step.
//
// All tensors are [1, 1, 1, positions] FP32 tiles. The values compared are never negative, so their bits order as
// integers. Of equal confidences the first position wins; with no candidate nothing is written.
//
// Compile-time args: 0 positions, 1 bits of the mask token id, 2.. accessors of the tensors in the order of the common
// runtime args: 0 token, 1 probability, 2 opens_at, 3 tokens (updated), 4 step_index (updated).

#include "api/dataflow/dataflow_api.h"
#include "stats.hpp"

using namespace sampler;

namespace {
constexpr uint32_t POSITIONS = get_compile_time_arg_val(0);
constexpr uint32_t MASK = get_compile_time_arg_val(1);
constexpr uint32_t PAGES = (POSITIONS + 31) / 32;
constexpr uint32_t LINE_BYTES = 64;  // half of a tile's line 0
constexpr uint32_t RIGHT_FACE = 1024;

// Position i is at word i of the copy in L1.
template <typename Accessor>
volatile tt_l1_ptr uint32_t* read_line(const Accessor& tensor, uint32_t pages, uint32_t& l1) {
    const uint32_t start = l1;
    for (uint32_t p = 0; p < pages; ++p) {
        noc_async_read(tensor.get_noc_addr(p), l1, LINE_BYTES);
        noc_async_read(tensor.get_noc_addr(p, RIGHT_FACE), l1 + LINE_BYTES, LINE_BYTES);
        l1 += 2 * LINE_BYTES;
    }
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(start);
}
}  // namespace

void kernel_main() {
    constexpr auto token_args = TensorAccessorArgs<2>();
    constexpr auto probability_args = TensorAccessorArgs<token_args.next_compile_time_args_offset()>();
    constexpr auto opens_args = TensorAccessorArgs<probability_args.next_compile_time_args_offset()>();
    constexpr auto tokens_args = TensorAccessorArgs<opens_args.next_compile_time_args_offset()>();
    constexpr auto step_args = TensorAccessorArgs<tokens_args.next_compile_time_args_offset()>();
    const auto token_t = TensorAccessor(token_args, get_common_arg_val<uint32_t>(0));
    const auto probability_t = TensorAccessor(probability_args, get_common_arg_val<uint32_t>(1));
    const auto tokens_t = TensorAccessor(tokens_args, get_common_arg_val<uint32_t>(3));
    const auto opens_t = TensorAccessor(opens_args, get_common_arg_val<uint32_t>(2));
    const auto step_t = TensorAccessor(step_args, get_common_arg_val<uint32_t>(4));

    uint32_t l1 = get_write_ptr(CB_SCRATCH);
    auto* token = read_line(token_t, PAGES, l1);
    auto* probability = read_line(probability_t, PAGES, l1);
    auto* tokens = read_line(tokens_t, PAGES, l1);
    auto* opens_at = read_line(opens_t, PAGES, l1);
    auto* step = read_line(step_t, 1, l1);
    noc_async_read_barrier();

    const uint32_t now = step[0];
    uint32_t best = 0, chosen = POSITIONS;
    for (uint32_t i = 0; i < POSITIONS; ++i) {
        if (tokens[i] == MASK && opens_at[i] <= now) {
            const uint32_t p = probability[i];
            if (chosen == POSITIONS || p > best) {
                best = p;
                chosen = i;
            }
        }
    }

    if (chosen < POSITIONS) {
        const uint32_t line = chosen / 16;
        tokens[chosen] = token[chosen];
        noc_async_write(
            reinterpret_cast<uint32_t>(tokens + line * 16),
            tokens_t.get_noc_addr(line / 2, line % 2 ? RIGHT_FACE : 0),
            LINE_BYTES);
    }
    step[0] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(float, now) + 1.0f);
    noc_async_write(reinterpret_cast<uint32_t>(step), step_t.get_noc_addr(0), LINE_BYTES);
    noc_async_write_barrier();
}
