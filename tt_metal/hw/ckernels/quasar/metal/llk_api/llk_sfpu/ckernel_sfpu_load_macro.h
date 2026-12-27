// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

namespace ckernel {
namespace sfpu {

// Load Macro slot byte, high to low: bit 7 VB is VD (else VC is VD; on a store slot it has no effect while bit 6
// is set), bit 6 STG (the staging register), bits 5:3 issue delay, bits 2:0 template (4 + i, 3 = the implicit
// SFPSTORE back to the load address).
// Sequence word layout: [MAD | SIMPLE] low half, [STORE | ROUND] high half.
constexpr std::uint32_t LOADMACRO_SLOT_VB_IS_VD = 0x80;
constexpr std::uint32_t LOADMACRO_SLOT_STG = 0x40;
constexpr std::uint32_t LOADMACRO_SLOT_SFPSTORE_TEMPLATE = 3;

constexpr std::uint32_t loadmacro_slot(
    const std::uint32_t flags, const std::uint32_t issue_delay, const std::uint32_t template_id) {
    return flags | (issue_delay << 3) | template_id;
}

}  // namespace sfpu
}  // namespace ckernel
