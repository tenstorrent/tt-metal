// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <filesystem>
#include <string>
#include <string_view>

namespace tt::jit_build {

// Relative to the tt-metal root; installed alongside the other JIT inputs.
inline constexpr std::string_view PCH_UMBRELLA = "tt_metal/hw/inc/internal/pch.h";
// For Blackhole compute (TRISC) kernels: PCH_UMBRELLA plus ckernel.h and the HAL.
inline constexpr std::string_view COMPUTE_PCH_UMBRELLA = "tt_metal/hw/inc/internal/pch_compute.h";
// Appended to the header ensure_pch returns: the hashes of the headers its PCH read through `includes`.
inline constexpr std::string_view PCH_DEPHASH_SUFFIX = ".gch.dephash";

// Throw if the umbrella or compiler version cannot be read; otherwise return the cached header
// path or empty if PCH setup fails.
// The STL-only umbrella uses the compiler's default include paths.
// Match the consuming compile's flags and optimization level for GCC PCH compatibility.
//
// With `includes`, the PCH is rebuilt when a header it read changes (see PCH_DEPHASH_SUFFIX).
std::string ensure_pch(
    const std::string& gpp,
    const std::string& opt_level,
    const std::string& cflags,
    const std::filesystem::path& umbrella,
    const std::filesystem::path& pch_root,
    const std::string& includes = {},
    const std::string& defines = {});

}  // namespace tt::jit_build
