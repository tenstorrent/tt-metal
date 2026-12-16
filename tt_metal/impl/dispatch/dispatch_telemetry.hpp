// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include <tt-metalium/vocabulary/core_coord.hpp>

#include <hostdevcommon/dispatch_telemetry_types.hpp>

namespace tt::umd {
class TTDevice;
}

namespace tt::tt_metal {

/**
 * @brief Read the SMC dispatch telemetry control block.
 *
 * @param tt_device Non-owning UMD device context.
 * @return Control block on success, or std::nullopt if discovery or validation fails.
 */
std::optional<dispatch_telemetry_types::SMCDispatchTelemetryControl> read_smc_dispatch_telemetry_control(
    tt::umd::TTDevice& tt_device);

/**
 * @brief Write the SMC dispatch telemetry control block.
 *
 * @param tt_device Non-owning UMD device context.
 * @param control Control block to write.
 * @return True if the write completed, false if the SMC buffer is unavailable.
 */
bool write_smc_dispatch_telemetry_control(
    tt::umd::TTDevice& tt_device, const dispatch_telemetry_types::SMCDispatchTelemetryControl& control);

/**
 * @brief Invalidate the SMC dispatch telemetry control block signature.
 *
 * @param tt_device Non-owning UMD device context.
 * @return True if the invalidation completed, false if the SMC buffer is unavailable.
 */
bool invalidate_smc_dispatch_telemetry_control(tt::umd::TTDevice& tt_device);

/**
 * @brief Read the DispatchCoreTelemetry block from a dispatch core's L1.
 *
 * @param tt_device Non-owning UMD device context.
 * @param virtual_core Virtual coord of the dispatch core to sample.
 * @return Telemetry data on success, or std::nullopt if the buffer fails signature/version
 *         validation (a warning is logged in that case).
 */
std::optional<dispatch_telemetry_types::DispatchCoreTelemetry> read_dispatch_core_telemetry(
    tt::umd::TTDevice& tt_device, CoreCoord virtual_core);

/**
 * @brief Read the PrefetchCoreTelemetry block from a prefetch core's L1.
 *
 * @param tt_device Non-owning UMD device context.
 * @param virtual_core Virtual coord of the prefetch core to sample.
 * @return Telemetry data on success, or std::nullopt if the buffer fails signature/version
 *         validation (a warning is logged in that case).
 */
std::optional<dispatch_telemetry_types::PrefetchCoreTelemetry> read_prefetch_core_telemetry(
    tt::umd::TTDevice& tt_device, CoreCoord virtual_core);

struct DispatchTelemetryCqInfo {
    uint8_t cq_id = 0;
    bool prefetch_waiting_on_upstream = false;
    bool dispatch_waiting_on_upstream = false;
    uint32_t program_count_since_last_read = 0;
    uint32_t prefetch_blocked_count_since_last_read = 0;
    uint32_t dispatch_blocked_count_since_last_read = 0;
    uint32_t prefetch_command_count_since_last_read = 0;

    /**
     * @brief   Utilization describes the percentage of time the cq is actively executing any work.
     *          Requires worker dispatch.
     * @note    utilization = work_runtime / uptime
     * @return  Normalized utilization since the last read, or std::nullopt if worker dispatch is
     *          disabled. 1.0 = 100%, 0.0 = 0%.
     */
    std::optional<float> utilization_since_last_read = std::nullopt;
};

struct DispatchTelemetryDeviceInfo {
    /**
     * @brief   Device core efficiency describes the percentage of time the worker cores are actively
     *          executing work. Requires worker dispatch.
     * @note    core_efficiency = avg_worker_core_runtime / uptime, where the average is over the
     *          compute-with-storage tensix count published in the SMC dispatch telemetry control
     *          block (dispatch tensix tiles are excluded).
     * @return  Normalized core efficiency since the last read, or std::nullopt if worker dispatch is
     *          disabled. 1.0 = 100%, 0.0 = 0%.
     */
    std::optional<float> device_core_efficiency_since_last_read = std::nullopt;

    std::vector<DispatchTelemetryCqInfo> info_cqs;
};

class DispatchTelemetry {
public:
    DispatchTelemetry(tt::umd::TTDevice& device);
    ~DispatchTelemetry();

    /**
     * @brief   Get the version of the dispatch telemetry API. This may mismatch with the version
     *          present on the device. If so, read_info will return an empty optional and an error
     *          will be logged.
     *
     * @return  The version of the dispatch telemetry API.
     */
    uint32_t version() const;

    /**
     * @brief   Read device-wide dispatch telemetry derived from all command queues.
     *
     * @return  Device-wide telemetry info. If there is an issue reading telemetry from the device,
     *          a warning is logged and an empty optional is returned.
     */
    std::optional<DispatchTelemetryDeviceInfo> read_info();

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace tt::tt_metal
