// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <chrono>
#include <cstdint>

#include <tt-umd/types/cluster_descriptor_types.hpp>

namespace tt::tt_metal {
class MetalContext;
namespace distributed {
class MeshDevice;
}  // namespace distributed
}  // namespace tt::tt_metal

// Internal, unstable API - read the stability/usage conditions in tt_metal/api/internal/README.md
namespace tt::tt_metal::internal {

// Guards one host wait loop against device errors. Once the context has a device error (see
// MetalContext::report_device_error), throws std::runtime_error with its message at the next check. On Blackhole
// silicon, unless TT_METAL_DISABLE_L1_ECC_HALT=1, also reads the watched chips' halt records
// (l1_ecc_halt_slot_t::record) once the wait has been stalled for about 10 s, and every 10 s after that, and reports a
// halted Tensix BRISC as a device error.
class DeviceErrorWatch {
public:
    // Watches one chip.
    DeviceErrorWatch(MetalContext& ctx, ChipId device_id);
    // Watches the mesh's chips. A null mesh_device disables the watch.
    explicit DeviceErrorWatch(const distributed::MeshDevice* mesh_device);

    // Call on every iteration of the wait that has not finished yet. Reads the device only once the wait has been
    // stalled for a while (see above). Throws on a device error.
    void poll();
    // Throws on a device error, reading the halt records now. Call before a loop's own timeout throws.
    void check_now();

private:
    MetalContext* ctx_ = nullptr;                           // null for a null mesh_device
    bool scan_ = false;                                     // whether to read the halt records
    const distributed::MeshDevice* mesh_device_ = nullptr;  // set by the mesh constructor
    ChipId device_id_ = 0;                                  // the watched chip otherwise
    uint32_t polls_ = 0;
    std::chrono::steady_clock::time_point next_check_;
};

}  // namespace tt::tt_metal::internal
