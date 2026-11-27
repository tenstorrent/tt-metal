// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <tt-metalium/experimental/dry_run.hpp>
#include <internal/dry_run.hpp>

namespace tt::tt_metal {
class IDevice;
class MetalContext;
}  // namespace tt::tt_metal

namespace tt::tt_metal::internal::dry_run {

// internal::dry_run::active (internal/dry_run.hpp) for code that holds a context or a device pointer.
bool active(const MetalContext& context);
bool active(const IDevice* device);
bool active(const distributed::MeshDevice* mesh_device);

// No dry run, on any thread, for the lifetime of the object: a device opened or closed inside a dry run is opened
// or closed for real. A begin() or end() made meanwhile takes effect when the last such object is gone.
class Suspended {
public:
    Suspended();
    ~Suspended();
    Suspended(const Suspended&) = delete;
    Suspended& operator=(const Suspended&) = delete;
};

}  // namespace tt::tt_metal::internal::dry_run
