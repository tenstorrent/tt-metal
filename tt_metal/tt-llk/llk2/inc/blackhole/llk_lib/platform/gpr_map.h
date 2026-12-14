// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel_gpr_map.h"

// Which Tensix GPR each thread uses for what. The numbers are ckernel's (ckernel_gpr_map.h), so code on this HAL and
// code on the older LLKs agree on who owns a GPR.
namespace llk::platform::gpr_map
{

namespace unpack
{
inline constexpr std::uint32_t scratch0             = ckernel::p_gpr_unpack::TMP0;        ///< scratch
inline constexpr std::uint32_t scratch1             = ckernel::p_gpr_unpack::TMP1;        ///< scratch
inline constexpr std::uint32_t unpacker0_tile_words = ckernel::p_gpr_unpack::TILE_SIZE_A; ///< unpacker 0's L1 address step per tile
inline constexpr std::uint32_t unpacker1_tile_words = ckernel::p_gpr_unpack::TILE_SIZE_B; ///< unpacker 1's L1 address step per tile
// The running L1 base address (16-byte units) of each unpacker's streamed operand, one per config context. A replay
// body steps these and writes them to the THCON base address field; it never reads that field back (RDCFG), which
// ttsim does not model (GAPS.md, G1). Slots 14, 15, 17 and 40 are the ones ckernel_gpr_map.h leaves free.
inline constexpr std::uint32_t unpacker0_base_cntx0 = 14; ///< unpacker 0's base address, config context 0
inline constexpr std::uint32_t unpacker0_base_cntx1 = 15; ///< unpacker 0's base address, config context 1
inline constexpr std::uint32_t unpacker1_base_cntx0 = 17; ///< unpacker 1's base address, config context 0
inline constexpr std::uint32_t unpacker1_base_cntx1 = 40; ///< unpacker 1's base address, config context 1
} // namespace unpack

namespace pack
{
inline constexpr std::uint32_t scratch0       = ckernel::p_gpr_pack::TMP0;        ///< scratch
inline constexpr std::uint32_t output_address = ckernel::p_gpr_pack::OUTPUT_ADDR; ///< the L1 address the packer writes to
inline constexpr std::uint32_t zero           = ckernel::p_gpr::ZERO;             ///< always 0 (ckernel's convention)
} // namespace pack

} // namespace llk::platform::gpr_map
