// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace tt::jit_build {

// Relative to the tt-metal root; installed alongside the other JIT inputs.
inline constexpr std::string_view PCH_UMBRELLA = "tt_metal/hw/inc/internal/pch.h";

// Throw if the umbrella or compiler version cannot be read; otherwise return the cached header
// path or empty if PCH setup fails.
// The STL-only umbrella uses the compiler's default include paths.
// Match the consuming compile's flags and optimization level for GCC PCH compatibility.
std::string ensure_pch(
    const std::string& gpp,
    const std::string& opt_level,
    const std::string& cflags,
    const std::filesystem::path& umbrella,
    const std::filesystem::path& pch_root);

// Umbrella for compute (TRISC) kernels: PCH_UMBRELLA's standard headers plus ckernel.h and the architecture's HAL.
inline constexpr std::string_view COMPUTE_PCH_UMBRELLA = "tt_metal/hw/inc/internal/pch_compute.h";

// A PCH of an umbrella that includes project headers.
struct ProjectPch {
    // Pass to -include; empty when no PCH could be built.
    std::string header;
    // Hash file of every header the PCH read: a compile that uses the PCH depends on them, but its depfile omits them.
    std::string dephash;
    // Macros the PCH's headers tested while undefined, sorted.
    std::vector<std::string> tested_macros;
};

// Build or reuse a PCH of an umbrella that includes project headers, with the consuming target's base include paths
// and defines (not those of one kernel), and keyed on them as well as on ensure_pch's inputs. GCC checks a PCH's
// flags when it loads it, not the headers it was built from, so the PCH is reused only while every header it read is
// unchanged, and rebuilt otherwise. Returns an empty header if the PCH cannot be built.
ProjectPch ensure_project_pch(
    const std::string& gpp,
    const std::string& opt_level,
    const std::string& cflags,
    const std::string& includes,
    const std::vector<std::string>& defines,
    const std::filesystem::path& umbrella,
    const std::filesystem::path& pch_root);

// Whether a compile that defines any of `macros` in its own sources must not use `pch`: the PCH's headers were
// parsed with one of them undefined, and they would not be parsed again.
bool conflicts_with(const ProjectPch& pch, const std::vector<std::string>& macros);

}  // namespace tt::jit_build
