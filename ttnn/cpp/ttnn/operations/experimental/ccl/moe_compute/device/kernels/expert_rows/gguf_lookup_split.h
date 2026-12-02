// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Codebook formats: each page's index words in `parts` equal parts, looked up by the reader (the first `reader`), the
// compute kernel's math and unpack threads (the next `math` and `unpack`) and its pack thread (the rest)
// (gguf_pipeline::CodebookLookups, gguf_reader::lookup_pages). IQ2_XXS, IQ2_XS and IQ2_S in eighths, the other
// codebook formats in quarters (IQ1_M without an unpack share); every other format has no lookups.
#pragma once

#include <stdint.h>

#include "experimental/gguf_page.h"

namespace expert_rows {

struct GgufLookupSplit {
    uint32_t parts, reader, math, unpack;
};

template <uint32_t fmt>
constexpr GgufLookupSplit gguf_lookup_split() {
    using experimental::gguf::Format;
    constexpr auto F = static_cast<Format>(fmt);
    if constexpr (!experimental::gguf::is_codebook<F>()) {
        return {1, 1, 0, 0};
    } else if constexpr (F == Format::IQ1_M) {
        return {4, 1, 2, 0};  // no unpack share: the kernels then fit the kernel config buffer
    } else if constexpr (F == Format::IQ2_XXS || F == Format::IQ2_XS || F == Format::IQ2_S) {
        return {8, 2, 2, 2};
    } else {
        return {4, 1, 1, 1};
    }
}

}  // namespace expert_rows
