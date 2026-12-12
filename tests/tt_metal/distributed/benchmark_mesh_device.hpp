// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <memory>
#include <optional>

#include <tt-metalium/mesh/mesh_device.hpp>

namespace tt::tt_metal::distributed::test {

// Shared by every whole-mesh benchmark: a second root mesh in one process fails to open.
inline MeshDevice& benchmark_mesh_device() {
    static std::shared_ptr<MeshDevice> device = MeshDevice::create(MeshDeviceConfig(std::nullopt));
    return *device;
}

}  // namespace tt::tt_metal::distributed::test
