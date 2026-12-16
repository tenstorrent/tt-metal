// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// Per-device setup on first sight (port of automatmul._new_device / _clockcal.install): the die's clock contour
// (AMM_DIE_CONTOUR, the per-die cache keyed by the dies' 64-bit ASIC ids from the cluster descriptor and checked against
// the firmware bundle, or the default) merged pointwise-minimum with every device seen before, and the argument-table
// store reserved while L1 is normally still empty. A newly installed contour drops every cached call plan.

#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "device/model/clock.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::experimental::automatmul {

// USE (DESIGN §2.40): std::invalid_argument unless the device is a Blackhole die with 8 DRAM banks and an 11 x 10 or
// 12 x 10 worker grid (what the model and kernels support); new_device() checks it on first sight
void check_supported(tt::tt_metal::distributed::MeshDevice* device);
// -> (key, True if a measured contour is in use); idempotent per device
std::pair<std::optional<std::string>, bool> new_device(tt::tt_metal::distributed::MeshDevice* device, uint32_t store_kb = 16);
// the dies' ASIC unique ids (logical device id order), nullopt if the cluster descriptor cannot be read
std::optional<std::vector<uint64_t>> chip_ids(tt::tt_metal::distributed::MeshDevice* device);
std::optional<std::string> firmware_version(tt::tt_metal::distributed::MeshDevice* device);
// GLX: the first die's chip TDP limit in W (hwmon power1_max), and the measured Galaxy default contour for a cap
// a Blackhole Galaxy cluster (cluster type BLACKHOLE_GALAXY; USE: not a Wormhole GALAXY)
bool galaxy();
std::optional<double> tdp_limit_w(tt::tt_metal::distributed::MeshDevice* device);
std::optional<ttnn::experimental::prim::automatmul::clk::Contour> default_contour(std::optional<double> tdp);

}  // namespace ttnn::experimental::automatmul
