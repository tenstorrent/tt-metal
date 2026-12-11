// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// LLK 2.0 detection and trace hooks in the kernel compile path (see tt-metalium/experimental/llk2_switch.hpp).

#include <cstdint>
#include <string>

namespace tt::tt_metal {
class Kernel;
class JitBuildOptions;
}  // namespace tt::tt_metal

namespace tt::tt_metal::llk2_hooks {

// Called by ProgramImpl::compile (prep_kernel) for every kernel it prepares, after the kernel hash is known.
// Returns at once unless the kernel is a compute kernel and TT_LLK2=1 or TT_LLK2_TRACE_DIR is set. Never changes the
// kernel, its build options or the build.
// - TT_LLK2=1: prints LLK2_SWITCH_ACTIVE once per process, and LLK2_SWITCH_MISS once per distinct 1.0 compute kernel.
// - TT_LLK2_TRACE_DIR: appends the kernel's build inputs to <dir>/kernels-<pid>.jsonl.
void on_kernel_prepared(
    const Kernel& kernel,
    const JitBuildOptions& build_options,
    const std::string& hash_dir,  // "<stem>/<hash>/"
    std::uint64_t runtime_id,
    std::uint64_t program_id,
    int device_id,
    std::uint64_t build_key,
    const std::string& root_dir);

}  // namespace tt::tt_metal::llk2_hooks
