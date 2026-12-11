// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The GGUF formats (experimental::GgufTraits), from the decoder's page layouts.

#include <array>
#include <cstdint>
#include <tt-metalium/experimental/gguf.hpp>
#include <tt-metalium/memory/tensor/tensor_types.hpp>
#include <tt_stl/assert.hpp>

#include "tt_metal/tt-llk/tt_llk_blackhole/common/inc/experimental/ckernel_gguf_page.h"

namespace tt::tt_metal::experimental {

namespace {

constexpr int kFirstGguf = static_cast<int>(DataType::GGUF_Q8_0);

struct GgufFormat {
    GgufTraits traits;
    DataType expanded_from = DataType::INVALID;  // the GGUF format an expanded layout is made from
};

// A format: the decoder's format number, the GGUF block size and bytes (expanded layouts: page bytes per block_elems
// rows of a column, and the format they are made from); the rest is the decoder's page_layout.
constexpr GgufFormat make_format(
    uint32_t id, uint32_t block_elems, uint32_t block_bytes, DataType expanded_from = DataType::INVALID) {
    const ckernel::gguf::PageLayout l = ckernel::gguf::page_layout(static_cast<ckernel::gguf::Format>(id));
    return {
        {id,
         block_elems,
         block_bytes,
         l.group_tiles,
         l.page_tiles,
         l.code_bytes,
         l.scale_rows,
         l.fp16_rows,
         l.code_offset},
        expanded_from};
}

// In DataType order.
// clang-format off
constexpr std::array<GgufFormat, 33> kGgufFormats{{
    make_format(1, 32, 34),     // Q8_0
    make_format(2, 32, 18),     // Q4_0
    make_format(3, 32, 18),     // IQ4_NL
    make_format(4, 32, 17),     // MXFP4
    make_format(5, 64, 36),     // NVFP4
    make_format(6, 256, 210),   // Q6_K
    make_format(7, 256, 144),   // Q4_K
    make_format(8, 256, 176),   // Q5_K
    make_format(9, 256, 110),   // Q3_K
    make_format(10, 256, 84),   // Q2_K
    make_format(11, 256, 136),  // IQ4_XS
    make_format(12, 256, 66),   // TQ2_0
    make_format(13, 64, 18),    // Q2_0
    make_format(14, 128, 18),   // Q1_0
    make_format(15, 256, 66),   // IQ2_XXS
    make_format(16, 256, 50),   // IQ1_S
    make_format(17, 256, 82),   // IQ2_S
    make_format(18, 256, 110),  // IQ3_S
    make_format(19, 256, 98),   // IQ3_XXS
    make_format(20, 256, 74),   // IQ2_XS
    make_format(21, 256, 56),   // IQ1_M
    make_format(22, 32, 20),    // Q4_1
    make_format(23, 32, 22),    // Q5_0
    make_format(24, 32, 24),    // Q5_1
    make_format(25, 256, 54),   // TQ1_0
    // Expanded layouts: the decoder's page of the source format, per K tile its level codes and the code bytes the
    // decoder reads (gguf_host_packing.cpp); TQ1_0's is TQ2_0's.
    make_format(15, 256, 98, DataType::GGUF_IQ2_XXS),
    make_format(16, 256, 82, DataType::GGUF_IQ1_S),
    make_format(17, 256, 114, DataType::GGUF_IQ2_S),
    make_format(18, 256, 162, DataType::GGUF_IQ3_S),
    make_format(19, 256, 162, DataType::GGUF_IQ3_XXS),
    make_format(20, 256, 106, DataType::GGUF_IQ2_XS),
    make_format(21, 256, 88, DataType::GGUF_IQ1_M),
    make_format(12, 256, 66, DataType::GGUF_TQ1_0),
}};
// clang-format on
static_assert(kFirstGguf + static_cast<int>(kGgufFormats.size()) == static_cast<int>(DataType::INVALID));

const GgufFormat& gguf_format(DataType dtype) {
    TT_FATAL(is_gguf(dtype), "{} is not a GGUF dtype", dtype);
    return kGgufFormats[static_cast<int>(dtype) - kFirstGguf];
}

}  // namespace

const GgufTraits& gguf_traits(DataType dtype) { return gguf_format(dtype).traits; }

uint32_t gguf_records_per_page(DataType dtype, uint64_t k) {
    if (dtype != DataType::GGUF_Q4_0 && dtype != DataType::GGUF_Q4_1) {
        return 1;
    }
    const uint64_t groups = k / gguf_traits(dtype).page_height();
    if (groups % 4 == 0) {
        return 4;
    }
    return groups % 2 == 0 ? 2 : 1;
}

uint32_t GgufTraits::l1_page_bytes() const {
    return ckernel::gguf::page_layout(static_cast<ckernel::gguf::Format>(format_id)).rows * 64;
}

bool is_gguf_expanded(DataType dtype) {
    return is_gguf(dtype) && gguf_format(dtype).expanded_from != DataType::INVALID;
}

DataType gguf_source_dtype(DataType dtype) {
    const DataType source = gguf_format(dtype).expanded_from;
    return source == DataType::INVALID ? dtype : source;
}

}  // namespace tt::tt_metal::experimental
