// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Gap: what the unpacker, packer and ALU format fields take (4-bit codes) and the byte width the address
// counters step by for a register format, as ckernel computes them.

#include <cstdint>

#include "tensor/tensor.h"

namespace llk::platform
{

// The 4-bit format code the hardware fields take.
constexpr std::uint32_t format_code(const DataFormat f)
{
    return static_cast<std::uint32_t>(f) & 0xf;
}

// Bytes per datum the address counters step by (ckernel's datum_size_in_bytes).
constexpr std::uint32_t datum_step_bytes(const DataFormat f)
{
    const std::uint32_t low = static_cast<std::uint32_t>(f) & 0x3;
    return low == 0 ? 4 : (low == 1 ? 2 : 1);
}

// A block-float format with a 5-bit exponent (BFP-A).
constexpr bool is_bfp_a(const DataFormat f)
{
    return f == DataFormat::Bfp8 || f == DataFormat::Bfp4 || f == DataFormat::Bfp2;
}

} // namespace llk::platform
