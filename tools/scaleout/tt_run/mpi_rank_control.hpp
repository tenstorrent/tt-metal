// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

namespace tt::tt_metal::distributed::multihost::rank_control {

enum class CheckpointState : int {
    REACHED = 0,
    ENTERED = 1,
    COMPLETED = 2,
};

/// A stable milestone identifier assigned by the workload.
enum class ApplicationCheckpointId : std::uint32_t {};

}  // namespace tt::tt_metal::distributed::multihost::rank_control
