// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// CAL (DESIGN §2.54): amm.calibrate(device): the device's TDP contour measured with automatmul's own L1-resident
// compute probe (telemetry-free), written to the mesh's cache record and installed for this device (calibrate.cpp).

#pragma once

#include <string>
#include <utility>
#include <vector>

#include "ttnn/tensor/tensor.hpp"

namespace ttnn::experimental::automatmul {

struct CalibrateOptions {
    // (dtype "bf16" | "bf8" | "bf4", fidelity "LoFi" | "HiFi2" | "HiFi4", "|d16" for the bf16-Dst probe); empty: all 12
    std::vector<std::pair<std::string, std::string>> precisions;
    std::vector<int> cores;   // probe points (16 32 55 66 77 88 99 110 120; those that fit the grid); empty: all
    bool write = true;        // write the mesh's cache record (needs the chip ids)
    bool merge = true;        // keep the cached points of precisions not measured now (same mesh, firmware and cap)
    bool install = true;      // install the measured contour for this device (its plans re-derive)
    double warm_s = 2.0;      // seconds of full-grid load before the first point (a cold die reads fast, §1.8)
    bool verbose = false;     // log every point
    std::string kernel_dir;   // automatmul's kernels (clk_feed / clk_drain / clk_mm2d)
};
// the default precision list (_clockcal.PRECISIONS)
const std::vector<std::pair<std::string, std::string>>& calibrate_precisions();
// -> the cache record (JSON text; "path" when written)
std::string calibrate(tt::tt_metal::distributed::MeshDevice* device, const CalibrateOptions& opt);

}  // namespace ttnn::experimental::automatmul
