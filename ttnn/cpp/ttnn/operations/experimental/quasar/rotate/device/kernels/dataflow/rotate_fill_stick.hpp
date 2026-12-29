// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include "api/scratchpad.h"

// Write the fill stick (fill_value_bits repeated over input_channels elements) into the reader's private
// scratchpad. The stick is then NoC-copied into the output for every out-of-range sample.
//
// It is a scratchpad rather than a DFB because the reader is its only user: on Quasar a data-movement
// kernel cannot bind a DFB as both producer and consumer. Quasar DM cores reach L1 through a write-back
// cache that the NoC does not see, so the stores happen under scoped_lock, whose release writes them back
// before any NoC read of the stick.
template <uint32_t element_size>
inline void write_fill_stick(const Scratchpad<uint32_t>& fill, uint32_t fill_value_bits, uint32_t input_channels) {
    static_assert(element_size == 2 || element_size == 4, "rotate supports 16- and 32-bit elements");
    const uint32_t num_words = (input_channels * element_size + sizeof(uint32_t) - 1) / sizeof(uint32_t);
    // A 16-bit fill value is packed twice per word; the odd-channel tail half-word is padding nobody reads.
    const uint32_t word =
        element_size == 2 ? (((fill_value_bits & 0xFFFFu) << 16) | (fill_value_bits & 0xFFFFu)) : fill_value_bits;
    const auto lock = fill.scoped_lock(0, num_words);
    for (uint32_t i = 0; i < num_words; i++) {
        fill[i] = word;
    }
}
