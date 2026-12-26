// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Checks which (L1 format, unpack dst format) pairs is_unpacker_format_conversion_supported_fp32_acc
// and is_unpacker_format_conversion_supported_dest accept for SrcA/SrcB. configure_unpack_AB writes the two formats straight into InDataFormat and
// OutDataFormat, so the check must reject pairs that hang the next MOVA2D/MOVB2D or corrupt SrcA.

#include <cstdint>

#include "ckernel.h"
#include "llk_defs.h"

std::uint32_t unp_cfg_context          = 0;
std::uint32_t pack_sync_tile_dst_ptr   = 0;
std::uint32_t math_sync_tile_dst_index = 0;

#ifdef LLK_TRISC_UNPACK

#include "llk_unpack_common.h"
#include "params.h"

namespace
{
struct ConversionCase
{
    DataFormat src;
    DataFormat dst;
    bool supported;
};

constexpr ConversionCase conversion_cases[] = {
    // Hang on SrcA and SrcB.
    {DataFormat::Lf8, DataFormat::Float16, false},
    {DataFormat::Fp8_e4m3, DataFormat::Float16, false},
    {DataFormat::Bfp8, DataFormat::Float16, false},
    {DataFormat::Bfp8_b, DataFormat::Float16_b, false},
    {DataFormat::Int8, DataFormat::Float16_b, false},
    {DataFormat::Int8, DataFormat::Tf32, false},
    // Wrong data in SrcA.
    {DataFormat::Bfp4, DataFormat::Float16, false},
    {DataFormat::Bfp2, DataFormat::Float16, false},
    {DataFormat::Bfp4_b, DataFormat::Float16_b, false},
    {DataFormat::Bfp2_b, DataFormat::Float16_b, false},
    // Work like the identity config.
    {DataFormat::Tf32, DataFormat::Tf32, true},
    {DataFormat::Tf32, DataFormat::Float16_b, true},
    {DataFormat::Tf32, DataFormat::Float16, true},
    {DataFormat::Float16_b, DataFormat::Tf32, true},
    {DataFormat::Bfp8_b, DataFormat::Tf32, true},
    {DataFormat::Bfp4_b, DataFormat::Tf32, true},
    {DataFormat::Bfp2_b, DataFormat::Tf32, true},
    {DataFormat::Bfp4_b, DataFormat::Bfp8_b, true},
    {DataFormat::Bfp2_b, DataFormat::Bfp8_b, true},
    // Identity.
    {DataFormat::Lf8, DataFormat::Lf8, true},
    {DataFormat::Fp8_e4m3, DataFormat::Fp8_e4m3, true},
    {DataFormat::Float16, DataFormat::Float16, true},
    {DataFormat::Bfp8, DataFormat::Bfp8, true},
    {DataFormat::Bfp4, DataFormat::Bfp4, true},
    {DataFormat::Bfp2, DataFormat::Bfp2, true},
    {DataFormat::Bfp8_b, DataFormat::Bfp8_b, true},
    {DataFormat::Bfp4_b, DataFormat::Bfp4_b, true},
    {DataFormat::Bfp2_b, DataFormat::Bfp2_b, true},
    {DataFormat::Int8, DataFormat::Int8, true},
};
} // namespace

void run_kernel(RUNTIME_PARAMETERS)
{
    for (const ConversionCase& c : conversion_cases)
    {
        LLK_ASSERT(
            is_unpacker_format_conversion_supported_fp32_acc(c.src, c.dst, /*is_fp32_dest_acc_en=*/true) == c.supported,
            "is_unpacker_format_conversion_supported_fp32_acc gives the wrong answer");
        LLK_ASSERT(
            is_unpacker_format_conversion_supported_dest(c.src, c.dst, /*unpack_to_dest=*/false) == c.supported,
            "is_unpacker_format_conversion_supported_dest gives the wrong answer");
    }
}

#endif

#ifdef LLK_TRISC_MATH

#include "params.h"

void run_kernel(RUNTIME_PARAMETERS)
{
}

#endif

#ifdef LLK_TRISC_PACK

#include "params.h"

void run_kernel(RUNTIME_PARAMETERS)
{
}

#endif
