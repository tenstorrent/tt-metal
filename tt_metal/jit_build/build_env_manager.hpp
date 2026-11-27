// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <stdint.h>
#include <mutex>
#include <map>
#include <memory>
#include <unordered_map>
#include <utility>
#include <vector>

#include "build.hpp"
#include "jit_device_config.hpp"
#include <tt-umd/types/cluster_descriptor_types.hpp>

namespace tt::tt_metal {

using BuildIndexAndTypeCount = std::pair<int, int>;            // Build index and processor type count
using ProcClassMapping = std::vector<BuildIndexAndTypeCount>;  // Processor class to BuildIndexAndTypeCount
using ProgCoreMapping =
    std::vector<ProcClassMapping>;  // Programmable core and processor class to BuildIndexAndTypeCount

// A struct to hold device-specific build environment
struct DeviceBuildEnv {
    uint64_t build_key() const { return build_env.get_build_key(); }
    JitBuildEnv build_env;
    std::vector<JitBuildState> firmware_build_states;
    std::vector<JitBuildState> kernel_build_states;
    bool firmware_precompiled = false;
};

// A struct to hold device-specific build environment info (lightweight version of DeviceBuildEnv)
struct BuildEnvInfo {
    ChipId device_id;
    uint64_t build_key;
    std::string firmware_root_path;
};

// Generates and holds build environments, build keys, and build states. Each MetalContext owns one, built from that
// context's HAL; standalone tools (offline compile, precompile_fw) construct their own.
class BuildEnvManager {
public:
    explicit BuildEnvManager(const Hal& hal);
    // Kernel builds queued by a dry run read this manager's build environments: the ones that have not started are
    // dropped and the running ones are waited for.
    ~BuildEnvManager();
    BuildEnvManager(const BuildEnvManager&) = delete;
    BuildEnvManager& operator=(const BuildEnvManager&) = delete;
    BuildEnvManager(BuildEnvManager&&) = delete;
    BuildEnvManager& operator=(BuildEnvManager&&) = delete;

    // Add a new build environment for the corresponding device id and device configuration. Also generates the build
    // key and build states.
    void add_build_env(ChipId device_id, const JitDeviceConfig& dev_config, const llrt::RunTimeOptions& rtoptions);

    // Getter functions for build envs/keys/states
    const DeviceBuildEnv& get_device_build_env(ChipId device_id);
    // A copy of the device's build environment and kernel build states for kernel builds queued by a dry run
    // (experimental/dry_run.hpp). It holds the option values a build reads and no pointer into this manager or its
    // context, and each queued build shares its ownership: the build may run after the device has closed, the
    // environment has changed or the context is gone. One copy serves the builds queued until the device's
    // environment is made anew.
    std::shared_ptr<const DeviceBuildEnv> frozen_build_env(ChipId device_id);

    // Helper functions to extract build states from the build env.
    const JitBuildState& get_firmware_build_state(
        ChipId device_id, uint32_t programmable_core, uint32_t processor_class, int processor_id);
    const JitBuildState& get_kernel_build_state(
        ChipId device_id, uint32_t programmable_core, uint32_t processor_class, int processor_id);
    JitBuildStateSubset get_kernel_build_states(ChipId device_id, uint32_t programmable_core, uint32_t processor_class);

    void build_firmware(ChipId device_id, bool ignore_precompiled = false);

    // Get the path to a firmware binary for loading/linking. Uses pre-compiled path if available.
    std::string get_firmware_binary_path(
        ChipId device_id, uint32_t programmable_core, uint32_t processor_class, int processor_id);

    // Get the path to a kernel binary for loading/linking from the provided binary root.
    std::string get_kernel_binary_path(
        ChipId device_id,
        uint32_t programmable_core,
        uint32_t processor_class,
        int processor_id,
        const std::string& binary_root,
        const std::string& kernel_full_name);

    // Helper function to get the unique build id and number of states for a given programmable_core and
    // processor_class.
    BuildIndexAndTypeCount get_build_index_and_state_count(
        uint32_t programmable_core, uint32_t processor_class, bool is_fw);

    // Method to get the build environment info for all devices
    std::vector<BuildEnvInfo> get_all_build_envs_info();

private:
    std::unordered_map<ChipId, DeviceBuildEnv> device_id_to_build_env_;
    // For frozen_build_env: what each device's environment was made from, and its current frozen copy.
    std::unordered_map<ChipId, JitDeviceConfig> device_configs_;
    std::unordered_map<ChipId, std::shared_ptr<const DeviceBuildEnv>> frozen_build_envs_;

    // A device-agnostic mapping from programmable_core_type and processor_class to unique index + processor_type_count.
    // TODO: processor_type_count can be looked up in the hal, do we need this in here?
    ProgCoreMapping kernel_build_state_indices_;
    ProgCoreMapping firmware_build_state_indices_;
    std::mutex lock;

    BuildIndexAndTypeCount get_kernel_build_index_and_state_count(
        uint32_t programmable_core, uint32_t processor_class) const;
    BuildIndexAndTypeCount get_firmware_build_index_and_state_count(
        uint32_t programmable_core, uint32_t processor_class) const;
};

}  // namespace tt::tt_metal
