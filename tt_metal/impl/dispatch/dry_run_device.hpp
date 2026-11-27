// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <tt-metalium/experimental/dry_run.hpp>

namespace tt::tt_metal {
class IDevice;
class MetalContext;
}  // namespace tt::tt_metal

namespace tt::tt_metal::experimental::dry_run {

// Whether work for a device is not sent to it: a dry run is on, or the device's context has no chip access
// (ChipAccess::None, impl/context/chip_access.hpp), which holds until that context is initialized again.
bool active(const MetalContext& context);
bool active(const IDevice* device);
bool active(const distributed::MeshDevice* mesh_device);

}  // namespace tt::tt_metal::experimental::dry_run
