// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>
#include <tt-metalium/mesh/sub_device_types.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <ttnn/common/queue_id.hpp>
#include <utility>
#include <vector>

#include "core/device_footprint.hpp"

namespace tt::tt_metal {
class Program;
}  // namespace tt::tt_metal

namespace tt::tt_metal::distributed {
class MeshDevice;
}  // namespace tt::tt_metal::distributed

namespace ttml::core {

class SubDeviceScope;

namespace detail {
class LaunchGuard;
}  // namespace detail

// Splits ttml's device into Metal sub-devices, each a set of Tensix cores.
//
// While a split is loaded, the thread that loaded it issues each op to one sub-device: the one named by its innermost
// SubDeviceScope, or sub-device 0 if no scope is open. Callers pass ops their placement from sub_core_grids(),
// sub_device_id() and compute_grid().
//
// The point of a split is overlap: work on one sub-device runs while work on another does. The split checks each TTNN
// program from that thread just before it is enqueued:
//  - All of the program's kernels must be on the current sub-device. Otherwise the program is refused, and the error
//    names the op. A program without Tensix kernels can't be placed, so it is refused too.
//  - Its results must be those it would have if the thread's programs ran one after another. Metal runs programs on
//    different sub-devices concurrently, so the split makes the command queue wait for another sub-device's work only
//    when the program conflicts with it: when one of them writes memory the other reads or writes, or both use the
//    fabric. What a program touches is its footprint; see DeviceFootprint.
//
// The split knows the footprints of programs from a few TTNN ops it has checked: their tensors, the buffers allocated
// while they launch, the L1 of their own sub-device, and the fabric for collectives. A program of any other op may
// touch anything, so it waits for all the other sub-devices' work, and their later work waits for it.
//
// Those waits are the only thing keeping sub-devices in order. With more than one sub-device, the split therefore
// refuses programs it can't keep in order: those on a command queue other than the one it was loaded on, those captured
// into a trace or command list, and those issued while the stall group leaves out a sub-device.
//
// Work from other threads, on other devices (submeshes of this one included), or enqueued outside TTNN ops (socket
// services, command-list replays) is neither checked nor ordered, and can race this thread's work.
// tt-train/docs/SUB_DEVICES.md shows how to use a split.
class SubDeviceSplit {
public:
    // Waits for the device to finish its work, then loads one sub-device per core set. With more than one, the sets
    // must hold every Tensix core between them. Only one split can be loaded at a time, and the device must have its
    // default sub-device manager loaded.
    SubDeviceSplit(tt::tt_metal::distributed::MeshDevice& device, std::vector<tt::tt_metal::CoreRangeSet> cores);
    // Unloads the split unless unload() already ran. Logs errors instead of throwing them.
    ~SubDeviceSplit();
    SubDeviceSplit(const SubDeviceSplit&) = delete;
    SubDeviceSplit& operator=(const SubDeviceSplit&) = delete;
    SubDeviceSplit(SubDeviceSplit&&) = delete;
    SubDeviceSplit& operator=(SubDeviceSplit&&) = delete;

    // Waits for the device to finish its work, then forgets that work's footprints, so later work doesn't wait for it.
    // Otherwise a footprint is only forgotten when the queue waits for its sub-device. Only the loading thread can call
    // it, and only while the split is loaded.
    void synchronize();

    // Waits for the device to finish its work, then gives it back its whole grid. Does nothing if called again. If it
    // fails, the split still counts as unloaded, though Metal's sub-devices may stay loaded.
    void unload();

    [[nodiscard]] tt::tt_metal::distributed::MeshDevice& device() const;
    [[nodiscard]] const tt::tt_metal::CoreRangeSet& cores(tt::tt_metal::SubDeviceId sub_device) const;
    [[nodiscard]] std::size_t open_scopes() const;
    // The device's Tensix grid, which interleaved L1 buffers span.
    [[nodiscard]] const tt::tt_metal::CoreRangeSet& grid() const;
    // How many times the split has made the queue wait for other sub-devices' work. Work between waits can overlap.
    [[nodiscard]] std::size_t waits() const;

    // True on the thread that loaded the split, the only thread whose work it checks and orders, until it is unloaded.
    [[nodiscard]] bool serves_calling_thread() const;

    // The sub-device the calling thread's work runs on. Throws on other threads, and once the split is unloaded.
    [[nodiscard]] tt::tt_metal::SubDeviceId active_sub_device() const;

private:
    friend class SubDeviceScope;
    friend class detail::LaunchGuard;

    // Called by the split's graph processor just before `program`, launched by the op `operation`, is enqueued or
    // recorded on the split device. `footprint` is what the program touches outside its own sub-device's L1, or
    // DeviceFootprint::everything() if that isn't known. Throws if the program breaks one of the rules above, and
    // otherwise makes the queue wait for the other sub-devices it conflicts with. `dispatched` is false when the
    // program won't reach the device, as in a graph capture that blocks dispatch. Its placement is still checked, but
    // there is nothing to keep in order.
    void admit(
        const tt::tt_metal::Program& program, std::string_view operation, DeviceFootprint footprint, bool dispatched);

    void check_thread() const;

    tt::tt_metal::distributed::MeshDevice* m_device = nullptr;
    std::vector<tt::tt_metal::CoreRangeSet> m_cores;
    tt::tt_metal::CoreRangeSet m_grid;
    // 0, 1, ...: every sub-device of the split.
    std::vector<tt::tt_metal::SubDeviceId> m_sub_devices;
    tt::tt_metal::SubDeviceManagerId m_manager{0};
    ttnn::QueueId m_queue{0};
    // m_pending[s] is the footprint of the work issued on sub-device s since the queue last waited for s. Freed memory
    // stays in it: the allocator may hand it out while that work still uses it.
    std::vector<DeviceFootprint> m_pending;
    std::size_t m_waits = 0;
    // The open scopes and their sub-devices, innermost last. Only the loading thread can open them, so they are the
    // split's, not a thread's.
    std::vector<std::pair<const SubDeviceScope*, tt::tt_metal::SubDeviceId>> m_scopes;
    // Read by serves_calling_thread, which any thread may call, while the loading thread or another unloads.
    std::atomic<bool> m_loaded = false;
};

// Runs the calling thread's work on `sub_device` until the scope closes. Only the thread that loaded the split can open
// one. Scopes nest, and the innermost one wins.
//
// A scope only affects work issued while it is open. For example, ops called inside a scope run their backward pass on
// whichever sub-device is current when backward() is called. The split can't be unloaded while scopes are open. If the
// device is closed anyway, the scopes still open stop having any effect.
class SubDeviceScope {
public:
    explicit SubDeviceScope(tt::tt_metal::SubDeviceId sub_device);
    ~SubDeviceScope();
    SubDeviceScope(const SubDeviceScope&) = delete;
    SubDeviceScope& operator=(const SubDeviceScope&) = delete;
    SubDeviceScope(SubDeviceScope&&) = delete;
    SubDeviceScope& operator=(SubDeviceScope&&) = delete;

private:
    friend class SubDeviceSplit;

    tt::tt_metal::SubDeviceManagerId m_split{0};
    tt::tt_metal::SubDeviceId m_sub_device{0};
};

// Where the calling thread's work runs on `device`. Pass sub_core_grids to ops that take cores, and sub_device_id
// to ops that take a sub-device, such as collectives. Both return nullopt if `device` isn't split, so ops keep their
// default cores. On a split device, they throw on any thread except the one that loaded the split.
[[nodiscard]] std::optional<tt::tt_metal::SubDeviceId> sub_device_id(
    const tt::tt_metal::distributed::MeshDevice& device);
[[nodiscard]] std::optional<tt::tt_metal::CoreRangeSet> sub_core_grids(
    const tt::tt_metal::distributed::MeshDevice& device);

// The grid size for ops that take one, such as matmul's core_grid. On a split device it is the size of the current
// sub-device, which must then be a rectangle starting at core (0, 0). Otherwise it is the device's compute grid.
[[nodiscard]] tt::tt_metal::CoreCoord compute_grid(const tt::tt_metal::distributed::MeshDevice& device);

// Core sets for splitting `device` in two: all Tensix columns but the last `columns`, then the last `columns`.
[[nodiscard]] std::vector<tt::tt_metal::CoreRangeSet> split_last_columns(
    const tt::tt_metal::distributed::MeshDevice& device, uint32_t columns);

}  // namespace ttml::core
