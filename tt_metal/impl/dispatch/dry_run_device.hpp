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

// Implementation-side forms of internal::dry_run::active (internal/dry_run.hpp), for code that holds a context or a
// device pointer. Whether work for a device is not sent to it: a dry run is on, or the device's context has no chip
// access (ChipAccess::None, impl/context/chip_access.hpp), which holds until that context is initialized again.
bool active(const MetalContext& context);
bool active(const IDevice* device);
bool active(const distributed::MeshDevice* mesh_device);

// No dry run, on any thread, for the lifetime of the object. Opening and closing a device must reach it also when a
// test does so inside its body: the device's own programs are built and launched for real. A begin() or end() made
// meanwhile counts as usual and takes effect when the last such object is gone.
class Suspended {
public:
    Suspended();
    ~Suspended();
    Suspended(const Suspended&) = delete;
    Suspended& operator=(const Suspended&) = delete;
};

}  // namespace tt::tt_metal::internal::dry_run
