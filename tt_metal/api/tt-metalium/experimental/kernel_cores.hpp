// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <tt-metalium/vocabulary/core_coord.hpp>

namespace tt::tt_metal {
class Program;
}  // namespace tt::tt_metal

// Experimental and subject to change: this header carries no API-stability guarantee.
namespace tt::tt_metal::experimental {

/// The logical Tensix cores on which `program` runs at least one kernel. Dispatch places a program on the sub-device
/// that holds these cores, so a caller can check where a program will run before enqueueing it. Cores that hold only
/// buffers or semaphores are not included.
CoreRangeSet GetKernelCores(const Program& program);

}  // namespace tt::tt_metal::experimental
