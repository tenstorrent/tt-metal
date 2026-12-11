// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The GGUF formats (experimental::GgufTraits), from the decoder's page layouts.

#include <array>
#include <cstdint>
#include <string_view>
#include <tt-metalium/experimental/gguf.hpp>
#include <tt-metalium/memory/tensor/tensor_types.hpp>
#include <tt_stl/assert.hpp>

#include <enchantum/enchantum.hpp>

#include "tt_metal/tt-llk/tt_llk_blackhole/common/inc/experimental/ckernel_gguf_page.h"

namespace tt::tt_metal::experimental {

namespace {

constexpr int kFirstGguf = static_cast<int>(DataType::GGUF_Q8_0);

struct GgufFormat {
    std::string_view name;
    GgufTraits traits;
    DataType expanded_from = DataType::INVALID;  // the GGUF format an expanded layout is made from
};

// A format: its name, the decoder's format number, the GGUF block size and bytes (expanded layouts: page bytes per
// block_elems rows of a column, and the format they are made from); the rest is the decoder's page_layout.
constexpr GgufFormat make_format(
    std::string_view name,
    uint32_t id,
    uint32_t block_elems,
    uint32_t block_bytes,
    DataType expanded_from = DataType::INVALID) {
    const ckernel::gguf::PageLayout l = ckernel::gguf::page_layout(static_cast<ckernel::gguf::Format>(id));
    return {
        name,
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
    make_format("DataType::GGUF_Q8_0", 1, 32, 34),
    make_format("DataType::GGUF_Q4_0", 2, 32, 18),
    make_format("DataType::GGUF_IQ4_NL", 3, 32, 18),
    make_format("DataType::GGUF_MXFP4", 4, 32, 17),
    make_format("DataType::GGUF_NVFP4", 5, 64, 36),
    make_format("DataType::GGUF_Q6_K", 6, 256, 210),
    make_format("DataType::GGUF_Q4_K", 7, 256, 144),
    make_format("DataType::GGUF_Q5_K", 8, 256, 176),
    make_format("DataType::GGUF_Q3_K", 9, 256, 110),
    make_format("DataType::GGUF_Q2_K", 10, 256, 84),
    make_format("DataType::GGUF_IQ4_XS", 11, 256, 136),
    make_format("DataType::GGUF_TQ2_0", 12, 256, 66),
    make_format("DataType::GGUF_Q2_0", 13, 64, 18),
    make_format("DataType::GGUF_Q1_0", 14, 128, 18),
    make_format("DataType::GGUF_IQ2_XXS", 15, 256, 66),
    make_format("DataType::GGUF_IQ1_S", 16, 256, 50),
    make_format("DataType::GGUF_IQ2_S", 17, 256, 82),
    make_format("DataType::GGUF_IQ3_S", 18, 256, 110),
    make_format("DataType::GGUF_IQ3_XXS", 19, 256, 98),
    make_format("DataType::GGUF_IQ2_XS", 20, 256, 74),
    make_format("DataType::GGUF_IQ1_M", 21, 256, 56),
    make_format("DataType::GGUF_Q4_1", 22, 32, 20),
    make_format("DataType::GGUF_Q5_0", 23, 32, 22),
    make_format("DataType::GGUF_Q5_1", 24, 32, 24),
    make_format("DataType::GGUF_TQ1_0", 25, 256, 54),
    // Expanded layouts: the decoder's page of the source format, per K tile its level codes and the code bytes the
    // decoder reads (gguf_host_packing.cpp); TQ1_0's is TQ2_0's.
    make_format("DataType::GGUF_IQ2_XXS_EXPANDED", 15, 256, 98, DataType::GGUF_IQ2_XXS),
    make_format("DataType::GGUF_IQ1_S_EXPANDED", 16, 256, 82, DataType::GGUF_IQ1_S),
    make_format("DataType::GGUF_IQ2_S_EXPANDED", 17, 256, 114, DataType::GGUF_IQ2_S),
    make_format("DataType::GGUF_IQ3_S_EXPANDED", 18, 256, 162, DataType::GGUF_IQ3_S),
    make_format("DataType::GGUF_IQ3_XXS_EXPANDED", 19, 256, 162, DataType::GGUF_IQ3_XXS),
    make_format("DataType::GGUF_IQ2_XS_EXPANDED", 20, 256, 106, DataType::GGUF_IQ2_XS),
    make_format("DataType::GGUF_IQ1_M_EXPANDED", 21, 256, 88, DataType::GGUF_IQ1_M),
    make_format("DataType::GGUF_TQ1_0_EXPANDED", 12, 256, 66, DataType::GGUF_TQ1_0),
}};
// clang-format on
static_assert(kFirstGguf + static_cast<int>(kGgufFormats.size()) == static_cast<int>(DataType::INVALID));

// Each row is in its DataType's place: a missing or swapped row fails the build.
constexpr bool rows_in_order() {
    for (int i = 0; i < static_cast<int>(kGgufFormats.size()); i++) {
        const std::string_view name = kGgufFormats[i].name;
        const std::string_view value = enchantum::to_string(static_cast<DataType>(kFirstGguf + i));
        if (!name.starts_with("DataType::") || name.substr(10) != value) {
            return false;
        }
    }
    return true;
}
static_assert(rows_in_order());

const GgufFormat& gguf_format(DataType dtype) {
    TT_FATAL(is_gguf(dtype), "{} is not a GGUF dtype", dtype);
    return kGgufFormats[static_cast<int>(dtype) - kFirstGguf];
}

}  // namespace

std::string_view gguf_name(DataType dtype) { return gguf_format(dtype).name; }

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
