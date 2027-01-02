// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <string>
#include <string_view>

namespace tt::tt_metal {

class JitBuildSettings;

// Log current kernel compile-time arguments
void log_kernel_defines_and_args(
    const std::string& out_dir, const std::string& full_kernel_name, const std::string& defines_and_args_str);
// Dump all kernel compile-time arguments to a file
void dump_kernel_defines_and_args(const std::string& out_kernel_root_path);

// Generated in each kernel's directory for tt-triage: the compile-time args and the names of the runtime args.
inline constexpr std::string_view KERNEL_ARGS_FILE = "kernel_args.yaml";
// Full contents of KERNEL_ARGS_FILE.
std::string kernel_args_yaml(const JitBuildSettings& settings);

}  // namespace tt::tt_metal
