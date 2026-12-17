// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// Per-device setup on first sight (port of automatmul._new_device / _clockcal.install): the checks (a supported device,
// every die with die 0's worker map and DRAM bank table), the device's clock model (CAL, DESIGN §2.50: its own contour
// from AMM_DIE_CONTOUR, the mesh's cache record keyed by the dies' 64-bit ASIC ids and checked against the firmware
// bundle and the TDP cap, or the measured record for the mesh's lowest TDP cap; and its pin), and the argument-table
// store reserved while L1 is normally still empty. Each MeshDevice has its own model: opening another device or a
// submesh changes no other device's plans.

#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "device/model/clock.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::experimental::automatmul {

// USE (DESIGN §2.40): std::invalid_argument unless the device is a Blackhole die with 8 DRAM banks and an 11 x 10 or
// 12 x 10 worker grid (what the model and kernels support); new_device() checks it on first sight
void check_supported(tt::tt_metal::distributed::MeshDevice* device);
// -> (key, True if a measured contour is in use); idempotent per device. On first sight it also reads AMM_AICLK_MHZ (a
// pinned clock for the device, CLK) and logs once (log_info) which clock source the device's plans use and the TDP cap.
std::pair<std::optional<std::string>, bool> new_device(tt::tt_metal::distributed::MeshDevice* device, uint32_t store_kb = 16);
// CLK (DESIGN §2.47): pin the clock the planner prices this device at (MHz, F_MIN..F_MAX: 800..1350; std::invalid_argument
// otherwise), or nullopt to clear the pin (AMM_AICLK_MHZ applies again if set, else the contour). Precedence: this pin,
// then AMM_AICLK_MHZ, then the contour chain (AMM_DIE_CONTOUR, the cache, the record for the TDP cap). CAL: this
// device's model only (every die of the mesh). A change re-plans (the pin is in the plan-cache key). It does not set the
// device's clock.
void set_clock(tt::tt_metal::distributed::MeshDevice* device, std::optional<double> mhz);
// the device's pin (MHz) and its source ("amm.set_clock" | "AMM_AICLK_MHZ"), nullopt if none
std::optional<std::pair<double, std::string>> clock_pin(tt::tt_metal::distributed::MeshDevice* device);
// AMM_AICLK_MHZ / set_clock's value -> GHz; std::invalid_argument outside [F_MIN, F_MAX] or not a number
double pin_ghz(double mhz, const std::string& what);
// the dies' ASIC unique ids (logical device id order), nullopt if the cluster descriptor cannot be read
std::optional<std::vector<uint64_t>> chip_ids(tt::tt_metal::distributed::MeshDevice* device);
std::optional<std::string> firmware_version(tt::tt_metal::distributed::MeshDevice* device);
// a Blackhole Galaxy cluster (cluster type BLACKHOLE_GALAXY; USE: not a Wormhole GALAXY)
bool galaxy();
// CAL task 2: every die's chip TDP limit in W (hwmon power1_max; nullopt where it cannot be read), and the lowest of them
std::vector<std::optional<double>> tdp_limits_w(tt::tt_metal::distributed::MeshDevice* device);
std::optional<double> tdp_limit_w(tt::tt_metal::distributed::MeshDevice* device);
// the contour of a mesh without a cache record, by its lowest TDP cap: the measured record with the largest cap at or
// below it (75 W Galaxy record; nullopt = the 125 W QB2 default), else the lowest record (DESIGN §2.50)
std::optional<ttnn::experimental::prim::automatmul::clk::Contour> default_contour(std::optional<double> tdp);
// CAL task 4: std::invalid_argument unless every die of the mesh has die 0's grid, translated worker map and DRAM bank
// table (new_device checks it on first sight)
void check_dies(tt::tt_metal::distributed::MeshDevice* device);

// CAL (DESIGN §2.50): the device's clock model slot (shared with its weight layouts) and its current model; plans of
// the device are priced under it (clk::ModelScope)
std::shared_ptr<ttnn::experimental::prim::automatmul::clk::ModelSlot> model_slot(
    tt::tt_metal::distributed::MeshDevice* device);
ttnn::experimental::prim::automatmul::clk::ModelPtr model_of(tt::tt_metal::distributed::MeshDevice* device);
struct ClockInfo {
    std::optional<double> pin_mhz;
    std::string source;   // "amm.set_clock" | "AMM_AICLK_MHZ" | "contour"
    std::string contour;  // where the contour came from (the log line's text)
    bool measured = false;  // a measured contour (cache record, AMM_DIE_CONTOUR, Galaxy record), not the default
    std::optional<double> tdp_w;              // the lowest chip TDP cap over the mesh's dies
    std::vector<std::optional<double>> tdps_w;  // every die's
    std::optional<std::string> key;           // the mesh's cache key (chip ids)
    uint64_t contour_id = 0;
};
ClockInfo clock_info(tt::tt_metal::distributed::MeshDevice* device);
// calibrate(): install a measured contour for the device (src: the log line's text); a new contour id
void install_contour(tt::tt_metal::distributed::MeshDevice* device, const std::optional<std::string>& key,
                     const ttnn::experimental::prim::automatmul::clk::Contour& c, const std::string& src);
// the device's contour re-read from its sources (AMM_DIE_CONTOUR, the cache, the record): after a cache file changed
void reload_contour(tt::tt_metal::distributed::MeshDevice* device);

}  // namespace ttnn::experimental::automatmul
