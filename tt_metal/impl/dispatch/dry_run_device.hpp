// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <tt-metalium/experimental/dry_run.hpp>
#include <internal/dry_run.hpp>

namespace tt::tt_metal {
class IDevice;
}  // namespace tt::tt_metal

namespace tt::tt_metal::internal::dry_run {

// internal::dry_run::active (internal/dry_run.hpp) for code that holds a device pointer: a dry run is on and the
// device is a mock.
bool active(const IDevice* device);
bool active(const distributed::MeshDevice* mesh_device);

}  // namespace tt::tt_metal::internal::dry_run
