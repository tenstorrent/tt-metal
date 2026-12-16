// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <fstream>

namespace tt::tt_metal {
class Device;
}  // namespace tt::tt_metal

namespace internal {

// Dumps host-side CQ data into files.
void dump_cqs(
    std::ofstream& cq_file, std::ofstream& iq_file, tt::tt_metal::Device& device, bool dump_raw_data = false);

}  // end namespace internal
