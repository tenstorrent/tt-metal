// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// CAL (DESIGN §2.57): amm.calibrate(device): the device's TDP contour measured with automatmul's own L1-resident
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
    // CAL-1 (DESIGN §2.57 item 5): a role probe instead of the contour probe (nothing written or installed; the record's
    // points are the role's): "" the contour probe; "dram_tile:<bytes>" / "dram_strip:<bytes>": that many DRAM bytes
    // per K block (tile pages, banks rotating / one bank's contiguous pages); "noc_near:<bytes>" / "noc_far:<bytes>":
    // L1-to-L1 reads from the core one row up (the data 1 hop) / down (~11 hops); "duty:<cycles>": each K block pushed
    // no earlier than that many cycles after the previous one (the FPU starved); "sfpu_last" / "sfpu_all": the silu
    // epilogue on the last / every K block; "in0:<fp32|bf8|bf4>": the activation CB in that format (bf16: the probe);
    // "blk:<2|4|8|16>" (CAL2): the K block that wide, nb = 64 / ibw (the same K and tile pairs per pass; the probe: 8).
    // "wzero:<1|2|3>" (CAL2-6): that many of every 4 weight tile columns all zero (the padded columns of a subblock).
    // "mc_row:<bytes>" / "mc_col:<bytes>" (CAL2-6): the first core of each row / column multicasts that many bytes per K
    // block (NoC0) to the rest of its row / column (the 2D plans' two multicast orientations).
    std::string role;
};
// the default precision list (_clockcal.PRECISIONS)
const std::vector<std::pair<std::string, std::string>>& calibrate_precisions();
// -> the cache record (JSON text; "path" when written)
std::string calibrate(tt::tt_metal::distributed::MeshDevice* device, const CalibrateOptions& opt);

}  // namespace ttnn::experimental::automatmul
