// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <array>
#include <cstddef>

#include "api/dataflow/dataflow_api.h"

// The mask for the masked read: true for values of i that are even, and have a next channel (i + 1 < N).
// The masked read looks up CH_{i + 1}_VAL, but only CH_0_VAL through CH_{N - 1}_VAL are passed. At i = N - 1 it would
// need CH_{N}_VAL, which doesn't exist, so the mask leaves that index out. A read that looked up an index the mask
// leaves out would break the build, so a successful build shows the mask is respected.
template <size_t N>
constexpr std::array<bool, N> even_indices_with_a_next_channel() {
    std::array<bool, N> present{};
    for (size_t i = 0; i < N; i++) {
        present[i] = i % 2 == 0 && i + 1 < N;
    }
    return present;
}

// Writes this layout to WRITE_ADDRESS:
//   [0]                    NUM_CH
//   [1, 1 + NUM_CH)        CH_{i}_VAL for every i, read with named_ct_arg_array
//   [1 + NUM_CH, 1 + 2 * NUM_CH)
//                          for each i, CH_{i + 1}_VAL if the mask above takes i, otherwise 0xFFFFFFFF (the fill
//                          value for an index that is not read); read with named_ct_arg_array_if, index_offset 1
//   [1 + 2 * NUM_CH, 1 + 3 * NUM_CH)
//                          {i}_TAIL for every i: an empty prefix
//   [1 + 3 * NUM_CH, 1 + 4 * NUM_CH)
//                          HEAD_{i} for every i: an empty suffix
//   [1 + 4 * NUM_CH, 1 + 5 * NUM_CH)
//                          {i} for every i: an empty prefix and suffix
void kernel_main() {
    constexpr uint32_t num_channels = get_named_compile_time_arg_val("NUM_CH");
    static constexpr auto values = named_ct_arg_array<uint32_t, num_channels>("CH_", "_VAL");
    // The array and a single lookup must agree.
    static_assert(num_channels < 2 || values[1] == get_named_ct_arg_indexed("CH_", 1, "_VAL"));
    static constexpr auto masked = named_ct_arg_array_if<uint32_t, num_channels>(
        "CH_", "_VAL", even_indices_with_a_next_channel<num_channels>(), 0xFFFFFFFF, /*index_offset=*/1);
    static constexpr auto no_prefix = named_ct_arg_array<uint32_t, num_channels>("", "_TAIL");
    static constexpr auto no_suffix = named_ct_arg_array<uint32_t, num_channels>("HEAD_", "");
    static constexpr auto index_only = named_ct_arg_array<uint32_t, num_channels>("", "");

    // Write the number of channels and the values to a buffer.
    volatile uint32_t tt_l1_ptr* l1_ptr = (volatile uint32_t tt_l1_ptr*)WRITE_ADDRESS;
    l1_ptr[0] = num_channels;
    for (uint32_t i = 0; i < num_channels; i++) {
        l1_ptr[1 + i] = values[i];
        l1_ptr[1 + num_channels + i] = masked[i];
        l1_ptr[1 + 2 * num_channels + i] = no_prefix[i];
        l1_ptr[1 + 3 * num_channels + i] = no_suffix[i];
        l1_ptr[1 + 4 * num_channels + i] = index_only[i];
    }
}
