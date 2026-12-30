// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>

#include <tt-umd/types/arch.hpp>
#include <tt-umd/utils/semver.hpp>

namespace tt::tt_metal {

struct FirmwareVersions {
    std::optional<tt::umd::SemVer> eth_fw;
    std::optional<tt::umd::FirmwareBundleVersion> firmware_bundle;
};

struct FirmwareCapabilityRequest {
    bool enable_2_erisc_mode = false;
    bool dram_programmable_cores = false;
    bool eth_ptp_trace = false;
};

struct FirmwareCapabilityResult {
    bool enable_2_erisc_mode = false;
    bool dram_programmable_cores = false;
    bool eth_ptp_trace = false;
};

/**
 * Check if the firmware versions are compatible with the requested capabilities.
 *
 * @param arch Platform architecture (from cluster/rtoptions, not HAL).
 * @param fw_versions Available firmware versions (e.g. from cluster driver).
 * @param requested Requested feature flags and integer parameters.
 * @param resolved_out Output: supported capabilities which may be less than what was requested
 * @return true if resolved equals requested; false if any reduction was applied.
 */
bool check_firmware_capabilities(
    tt::ARCH arch,
    const FirmwareVersions& fw_versions,
    const FirmwareCapabilityRequest& requested,
    FirmwareCapabilityResult& resolved_out);

/**
 * Warn about firmware versions with known issues that tt-metal does not work around, such as Blackhole bundles
 * older than 19.15.0 that can leave the Tensix clock gaters off.
 *
 * @param arch Platform architecture (from cluster/rtoptions, not HAL).
 * @param fw_versions Available firmware versions (e.g. from cluster driver).
 */
void warn_about_known_firmware_issues(tt::ARCH arch, const FirmwareVersions& fw_versions);

}  // namespace tt::tt_metal
