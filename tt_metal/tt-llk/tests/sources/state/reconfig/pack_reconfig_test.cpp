
// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Configuring a format directly (run_idx 0) must leave the same packer state as
// reconfiguring to it from another format (run_idx 1). FormatConfig carries the
// prev formats in the unpack_A slots and the next formats in the pack slots.
// Runtime formats use the default format sets; compile-time formats use sets
// that hold only the next formats.

#include <algorithm>
#include <cstdint>
#include <cstdio>

#include "ckernel.h"
#include "llk_defs.h"
#include "params.h"

// Globals
std::uint32_t unp_cfg_context          = 0;
std::uint32_t pack_sync_tile_dst_ptr   = 0;
std::uint32_t math_sync_tile_dst_index = 0;

#ifdef LLK_TRISC_UNPACK

void run_kernel(RUNTIME_PARAMETERS params)
{
}

#endif

#ifdef LLK_TRISC_MATH

void run_kernel(RUNTIME_PARAMETERS params)
{
}

#endif

#ifdef LLK_TRISC_PACK

#include "llk_pack.h"
#include "llk_pack_common.h"
#include "params.h"

using namespace ckernel;

constexpr std::uint32_t format_bit(const DataFormat format)
{
    return 1u << (to_underlying(format) & DATA_FORMAT_ENCODING_MASK);
}

constexpr DataFormat FORMATS[] = {DataFormat::Float16_b, DataFormat::UInt8, DataFormat::Invalid};
static_assert(data_format_set(FORMATS) == (format_bit(DataFormat::Float16_b) | format_bit(DataFormat::UInt8)));
static_assert(may_contain_format(data_format_set(FORMATS), DataFormat::UInt8));
static_assert(!may_contain_format(data_format_set(FORMATS), DataFormat::Int8));
static_assert(!may_contain_format(data_format_set(FORMATS), IS_BFP_FORMAT));
static_assert(may_contain_format(ANY_DATA_FORMAT, IS_BFP_FORMAT));

void run_kernel(RUNTIME_PARAMETERS params)
{
#ifdef RUNTIME_FORMATS
    const FormatConfig& formats         = params.formats;
    constexpr std::uint32_t src_formats = ANY_DATA_FORMAT;
    constexpr std::uint32_t dst_formats = ANY_DATA_FORMAT;
#else
    // The tightest sets a kernel can have: each branch the next formats need must stay.
    constexpr std::uint32_t src_formats = format_bit(static_cast<DataFormat>(formats.pack_src));
    constexpr std::uint32_t dst_formats = format_bit(static_cast<DataFormat>(formats.pack_dst));
#endif
    const std::uint32_t prev_src = static_cast<std::uint32_t>(formats.unpack_A_src);
    const std::uint32_t prev_dst = static_cast<std::uint32_t>(formats.unpack_A_dst);
    const std::uint32_t next_src = static_cast<std::uint32_t>(formats.pack_src);
    const std::uint32_t next_dst = static_cast<std::uint32_t>(formats.pack_dst);

    // Distinct prev/next tile sizes; both paths need to hit NEXT_SIZE.
    constexpr std::uint32_t PREV_SIZE = 16 * 16 * 2;
    constexpr std::uint32_t NEXT_SIZE = 16 * 16 * 4;

    if (params.CONFIGURE_TEST_RUN_IDX == 0)
    {
        _llk_pack_hw_configure_<is_fp32_dest_acc_en, ckernel::PackMode::Default>(next_src, next_dst, NEXT_SIZE);
    }
    else
    {
        _llk_pack_hw_configure_<is_fp32_dest_acc_en, ckernel::PackMode::Default>(prev_src, prev_dst, PREV_SIZE);
        _llk_pack_reconfig_data_format_<is_fp32_dest_acc_en, src_formats, dst_formats>(next_src, next_dst, NEXT_SIZE);
    }

    ckernel::packer::are_packers_configured_correctly(next_src, next_dst);
}

#endif
