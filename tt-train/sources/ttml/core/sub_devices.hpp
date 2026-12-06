// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <thread>
#include <tt-metalium/mesh/sub_device_types.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <ttnn/common/queue_id.hpp>
#include <vector>

namespace tt::tt_metal {
class IDevice;
}  // namespace tt::tt_metal

namespace tt::tt_metal::distributed {
class MeshDevice;
}  // namespace tt::tt_metal::distributed

namespace ttml::core {

// A split of ttml's device into Metal sub-devices, each a set of Tensix cores.
//
// While a split is loaded, ttml's device work runs on one sub-device: the innermost SubDeviceScope's, or sub-device 0
// when no scope is open. Code that launches an op passes it that placement (sub_core_grids() and the getters below),
// and any program with a kernel elsewhere is refused before it is enqueued. The split also keeps the device's work in
// order: a program on one sub-device starts only after the work already enqueued on the others has finished. Capturing
// into a trace or command list is refused, since nothing would order the replay. The split serves the thread that
// loaded it.
class SubDeviceSplit {
public:
    // Creates and loads a sub-device manager with one sub-device per core set. Finishes the device's work and clears
    // its program cache first, since programs cached before the split may run on any core.
    SubDeviceSplit(tt::tt_metal::distributed::MeshDevice& device, std::vector<tt::tt_metal::CoreRangeSet> cores);
    SubDeviceSplit(const SubDeviceSplit&) = delete;
    SubDeviceSplit& operator=(const SubDeviceSplit&) = delete;
    SubDeviceSplit(SubDeviceSplit&&) = delete;
    SubDeviceSplit& operator=(SubDeviceSplit&&) = delete;
    ~SubDeviceSplit() = default;

    // Finishes the device's work, removes the manager and clears the program cache again. Unless forced (close_device),
    // it needs the loading thread and no open scope; forced, it drops this thread's open scopes.
    void unload(bool force);

    [[nodiscard]] tt::tt_metal::distributed::MeshDevice& device() const;
    [[nodiscard]] std::size_t size() const;
    [[nodiscard]] const tt::tt_metal::CoreRangeSet& cores(tt::tt_metal::SubDeviceId sub_device) const;
    // The command queue the split orders work on: the thread's queue when the split was loaded.
    [[nodiscard]] ttnn::QueueId command_queue() const;
    // Throws unless called from the thread that loaded the split.
    void check_thread() const;

    // Before anything enqueued from now on, the device waits for the programs enqueued on the other sub-devices since
    // their last wait. Programs on `next` need no wait: one sub-device runs its programs in order.
    void order_before(tt::tt_metal::SubDeviceId next);
    // A program on `sub_device` passed the placement check and is about to be enqueued.
    void note_program(tt::tt_metal::SubDeviceId sub_device);

private:
    tt::tt_metal::distributed::MeshDevice* m_device = nullptr;
    std::vector<tt::tt_metal::CoreRangeSet> m_cores;
    tt::tt_metal::SubDeviceManagerId m_manager{0};
    ttnn::QueueId m_command_queue{0};
    std::thread::id m_thread;
    // Per sub-device: programs were enqueued on it since the device last waited for it.
    std::vector<bool> m_pending;
};

// Runs ttml's device work on `sub_device` until the scope ends. Needs a split loaded by this thread. Scopes nest and
// end in reverse order.
class SubDeviceScope {
public:
    explicit SubDeviceScope(tt::tt_metal::SubDeviceId sub_device);
    SubDeviceScope(const SubDeviceScope&) = delete;
    SubDeviceScope& operator=(const SubDeviceScope&) = delete;
    SubDeviceScope(SubDeviceScope&&) = delete;
    SubDeviceScope& operator=(SubDeviceScope&&) = delete;
    ~SubDeviceScope();

private:
    tt::tt_metal::SubDeviceId m_sub_device;
    uint64_t m_generation;
};

// The placement of ttml's device work on this thread. Without a split both are nullopt, so ops use their default
// cores. Pass sub_core_grids to ops that take cores and sub_device_id to ops that take a sub-device (collectives).
// With a split loaded, these and compute_grid throw on any thread but the one that loaded it.
[[nodiscard]] std::optional<tt::tt_metal::SubDeviceId> sub_device_id();
[[nodiscard]] std::optional<tt::tt_metal::CoreRangeSet> sub_core_grids();

// The size of the rectangle at the origin that ttml's device work on this thread may use on `device`, for ops that take
// one (matmul's core_grid): the active sub-device's cores on the split's device, else the device's compute grid.
[[nodiscard]] tt::tt_metal::CoreCoord compute_grid(const tt::tt_metal::IDevice& device);

// The size of `cores`, which must be one rectangle with a corner at the origin.
[[nodiscard]] tt::tt_metal::CoreCoord origin_grid(const tt::tt_metal::CoreRangeSet& cores);

// Two core sets for a split: every Tensix column of `device` but the last `columns`, then the last `columns`.
[[nodiscard]] std::vector<tt::tt_metal::CoreRangeSet> split_last_columns(
    const tt::tt_metal::distributed::MeshDevice& device, uint32_t columns);

}  // namespace ttml::core
