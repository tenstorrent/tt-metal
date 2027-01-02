// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "engram_lookup_nanobind.hpp"
#include "engram_lookup.hpp"
#include <nanobind/stl/vector.h>
#include "ttnn-nanobind/bind_function.hpp"

namespace ttnn::operations::experimental::deepseek_prefill::detail {
void bind_engram_lookup(nb::module_& mod) {
    ttnn::bind_function<"upload_engram_table", "ttnn.experimental.deepseek_prefill.">(
        mod,
        "Copy each chip's packed INT32 pages into the table at page_offset, returning the table.",
        &upload_engram_table,
        nb::arg("source").noconvert(),
        nb::arg("table").noconvert(),
        nb::arg("page_offset"));
    ttnn::bind_function<"engram_lookup", "ttnn.experimental.deepseek_prefill.">(
        mod,
        "Gather both Engram layers for 160 local tokens on an 8x4 Galaxy into the supplied BFP8 outputs "
        "with standard non-transposed 32x32 tiles. "
        "Each chip supplies 160 local UINT32 tokens and a [1,16] UINT32 preceding record. Words 0-2 are "
        "the preceding IDs in chronological order (UINT32_MAX for absent IDs). Word 3 is the local valid count "
        "in [0,160]. An invalid count produces an empty local result (all zeros). "
        "Pass 24 bucket sizes and four multipliers per layer in layer-major order. Warm up before trace capture. "
        "The cached program shares scratch buffers and completion counters. Serialize calls and replays on one queue.",
        &engram_lookup,
        nb::arg("tokens").noconvert(),
        nb::arg("preceding").noconvert(),
        nb::arg("token_map").noconvert(),
        nb::arg("table0").noconvert(),
        nb::arg("table1").noconvert(),
        nb::arg("output0").noconvert(),
        nb::arg("output1").noconvert(),
        nb::arg("vocab_size"),
        nb::arg("pad_id"),
        nb::arg("primes"),
        nb::arg("multipliers"));
}
}  // namespace ttnn::operations::experimental::deepseek_prefill::detail
