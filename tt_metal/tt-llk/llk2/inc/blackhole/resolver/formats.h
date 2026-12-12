// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Blackhole's format rules: what an unpacker writes to a Src register, and what the packer reads Dest as.

#include "tensor/tensor.h"

namespace llk
{

// L1 format -> the register format the unpacker writes to SrcA/SrcB. Invalid: Dest only (straight), never Src.
constexpr DataFormat src_register_format(const DataFormat l1, const bool dest_fp32)
{
    switch (l1)
    {
        case DataFormat::Float32:
        case DataFormat::Tf32:
            // Src is 19 bits: Tf32 with a 32-bit Dest, else BF16 (Dest holds 16 bits), as tt-metal infers.
            return dest_fp32 ? DataFormat::Tf32 : DataFormat::Float16_b;
        case DataFormat::Int32:
        case DataFormat::UInt32:
            return DataFormat::Invalid;
        default:
            return datum_bits(l1) == 0 ? DataFormat::Invalid : l1;
    }
}

// What a 16- or 32-bit Dest holds for a float result of this L1 format's family.
constexpr DataFormat dest_float_format(const DataFormat l1, const bool dest_fp32)
{
    return dest_fp32 ? DataFormat::Float32 : (has_8bit_exponent(l1) ? DataFormat::Float16_b : DataFormat::Float16);
}

// Dest -> the packer's In_data_format, as 1.0's build infers it (tt-metal get_single_pack_src_format, with
// bfp8_pack_precise off), so 2.0 packs what 1.0 packs:
// - 32-bit Dest: a block-float output reads Dest as Bfp8(_b) (the late stage then narrows a Bfp4/2), Float16 as
//   Float16_b, any other output as itself.
// - 16-bit Dest: a block-float output as Bfp8(_b) of its own exponent family, Float32 as the Dest format, any
//   other output as itself.
// The spec's rule reads Dest as Float16_b for a block-float output with a 16-bit Dest; 1.0 uses Bfp8_b there.
constexpr DataFormat pack_in_format(const DataFormat dest, const DataFormat out, const bool dest_fp32)
{
    if (is_bfp(out))
    {
        return has_8bit_exponent(out) ? DataFormat::Bfp8_b : DataFormat::Bfp8;
    }
    if (dest_fp32)
    {
        return out == DataFormat::Float16 ? DataFormat::Float16_b : out;
    }
    return out == DataFormat::Float32 ? dest : out;
}

// A conversion the packer can do: integers stay integers of the same kind, floats stay floats.
constexpr bool packer_converts(const DataFormat dest, const DataFormat out)
{
    if (datum_bits(out) == 0 || datum_bits(dest) == 0)
    {
        return false;
    }
    if (is_integer_format(dest) || is_integer_format(out))
    {
        return dest == out;
    }
    return true;
}

// The Dest formats a Dest mode can hold.
constexpr bool fits_dest_mode(const DataFormat dest, const bool dest_fp32)
{
    return is_32bit_format(dest) ? dest_fp32 : datum_bits(dest) == 16 || datum_bits(dest) == 8;
}

} // namespace llk
