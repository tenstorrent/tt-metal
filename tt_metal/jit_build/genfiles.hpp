// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <map>
#include <string>

namespace tt::tt_metal {
struct KernelSource;
class JitBuildEnv;
class JitBuildOptions;
class JitBuildSettings;

void jit_build_genfiles_kernel_include(
    const JitBuildEnv& env, const JitBuildSettings& settings, const KernelSource& kernel_src);
void jit_build_genfiles_triscs_src(
    const JitBuildEnv& env, const JitBuildSettings& settings, const KernelSource& kernel_src);

void jit_build_genfiles_descriptors(const JitBuildEnv& env, const JitBuildOptions& options);

////////////////////////////////////////////////////////////
// Blaze-only experimental named args
// Removal is tracked by issue #50953
// The body of each struct that named_args_generated.h declares, by struct name.
std::map<std::string, std::string> format_named_arg_structs(const JitBuildSettings& settings);
////////////////////////////////////////////////////////////

}  // namespace tt::tt_metal
