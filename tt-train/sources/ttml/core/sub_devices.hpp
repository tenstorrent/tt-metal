// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <atomic>
#include <cstddef>
#include <deque>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <tt-metalium/execution/mesh_event.hpp>
#include <tt-metalium/mesh/sub_device_types.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <ttnn/common/queue_id.hpp>
#include <utility>
#include <vector>

#include "core/device_footprint.hpp"

namespace tt::tt_metal {
class IDevice;
class Program;
}  // namespace tt::tt_metal

namespace tt::tt_metal::distributed {
class MeshDevice;
}  // namespace tt::tt_metal::distributed

namespace ttml::autograd {
class AutoContext;
}  // namespace ttml::autograd

namespace ttml::core {

class SubDeviceScope;

namespace detail {
class LaunchGuard;
}  // namespace detail

// The command queues a split's sub-devices run on.
enum class SubDeviceQueues {
    // All on the queue of the thread that loads the split. A queue dispatches in order and a sub-device runs one
    // program at a time, so a program for a busy sub-device holds back every command behind it: work on different
    // sub-devices overlaps when it is issued interleaved, such as adjacent ops.
    Shared,
    // Sub-device i on command queue i. A busy sub-device holds back only its own queue, so a stretch of work on one
    // overlaps a stretch on another. Needs a device with a command queue for each sub-device.
    OnePerSubDevice,
};

// Splits ttml's device into Metal sub-devices, each a set of Tensix cores, so that work on one can overlap work on
// another. AutoContext owns the split: load_sub_devices makes it, and unload_sub_devices or close_device ends it.
//
// The thread that loads the split issues each op to one sub-device: the one its innermost SubDeviceScope names, or
// sub-device 0. Ops learn where to run from current_cores(), current_sub_device() and current_grid_size(). With a
// queue per sub-device, a scope also selects its sub-device's queue for the thread.
//
// Just before each TTNN program from that thread is enqueued, the split checks it:
//  - Its kernels must run on the current sub-device's Tensix cores. Otherwise it is refused.
//  - A program on another device that shares the split's chips, such as a submesh, is refused: Metal hands the chips'
//    command queues between the two only when they quiesce, which it refuses while sub-devices are loaded.
//  - Metal doesn't order work on different sub-devices, so the split makes the program wait for another sub-device's
//    work when the two conflict: one writes memory the other reads or writes, or both use the fabric. See
//    DeviceFootprint. On a shared queue, the queue waits until that sub-device's work so far is done. With a queue per
//    sub-device, an event recorded on the other queue marks where the work the program needs ends, and the program's
//    queue waits for it.
//
// The split knows what the programs of a few TTNN ops touch. Any other op waits for all work on the other sub-devices,
// and their later work waits for it. With a queue per sub-device, host transfers through TTNN are ordered the same
// way, since a transfer on one queue doesn't wait for another queue's work: a transfer counts as work of the
// sub-device whose queue it runs on.
//
// With more than one sub-device, the split refuses work that would escape its waits:
//  - programs on a command queue other than their sub-device's: the loading thread's queue when the queue is shared;
//  - captures into a trace or command list, since a replay runs its programs without the split seeing them;
//  - programs issued while the stall group leaves out a sub-device, since a host transfer waits for its own queue's
//    work only through the stall group.
//
// Work from other threads or outside TTNN (such as command-list replays) isn't checked or ordered, and neither, with a
// queue per sub-device, are host transfers made through other functions than to_device, cpu, copy_to_device and
// copy_to_host.
// tt-train/docs/SUB_DEVICES.md shows how to use a split.
class SubDeviceSplit {
public:
    // Unloads the split if it is still loaded. Logs errors instead of throwing.
    ~SubDeviceSplit();
    SubDeviceSplit(const SubDeviceSplit&) = delete;
    SubDeviceSplit& operator=(const SubDeviceSplit&) = delete;
    SubDeviceSplit(SubDeviceSplit&&) = delete;
    SubDeviceSplit& operator=(SubDeviceSplit&&) = delete;

    // Waits for the device to finish and forgets what its work touched, so later work doesn't wait for it. Only the
    // loading thread can call it.
    void synchronize();

    [[nodiscard]] tt::tt_metal::distributed::MeshDevice& device() const;
    [[nodiscard]] const tt::tt_metal::CoreRangeSet& cores(tt::tt_metal::SubDeviceId sub_device) const;
    [[nodiscard]] std::size_t open_scopes() const;
    // The device's Tensix grid, which interleaved L1 buffers span.
    [[nodiscard]] const tt::tt_metal::CoreRangeSet& grid() const;
    [[nodiscard]] SubDeviceQueues queues() const;
    // The command queue the work on `sub_device` runs on.
    [[nodiscard]] ttnn::QueueId queue(tt::tt_metal::SubDeviceId sub_device) const;
    // How many times the split has made work wait for other sub-devices.
    [[nodiscard]] std::size_t waits() const;

    // Whether the calling thread loaded the split, and the split is still loaded.
    [[nodiscard]] bool serves_calling_thread() const;

    // The sub-device the loading thread's work runs on. Throws on other threads, and if Metal has another sub-device
    // manager loaded over the split's.
    [[nodiscard]] tt::tt_metal::SubDeviceId current_sub_device() const;

private:
    // Only AutoContext loads and unloads splits, so a split can't outlive its device or end behind AutoContext's back.
    friend class autograd::AutoContext;
    friend class SubDeviceScope;
    friend class detail::LaunchGuard;

    // Waits for the device to finish, then loads one sub-device per core set. With more than one, the sets must cover
    // every Tensix core. Only one split can be loaded at a time, only over the default sub-device manager, and only
    // while the device holds no traces or command lists: loading clears the program cache, which frees the kernels a
    // trace replays, and Metal counts command lists with traces. With a queue per sub-device, the loading thread must
    // be on queue 0, sub-device 0's.
    SubDeviceSplit(
        tt::tt_metal::distributed::MeshDevice& device,
        std::vector<tt::tt_metal::CoreRangeSet> cores,
        SubDeviceQueues queues);

    // Waits for the device to finish, then gives it back its whole grid. Does nothing once the split is unloaded.
    // Throws only if the split stays loaded, as when Metal refuses to change sub-device managers.
    void unload();
    // Throws if scopes are still open, unless the split failed: no work can run on a failed split anyway.
    void check_unloadable() const;

    // Called just before `program`, launched by `operation`, is enqueued. `footprint` is what it touches beyond its
    // own sub-device's L1. Throws if the program breaks a rule above. Otherwise makes the queue wait for the
    // sub-devices it conflicts with. `dispatched` is false when the program won't reach the device (e.g. in a graph
    // capture without dispatch), so only its placement is checked.
    void admit(
        const tt::tt_metal::Program& program, std::string_view operation, DeviceFootprint footprint, bool dispatched);
    // Called just before a program of `operation` is enqueued on `device`, another device than the split's. Throws if
    // the two share chips.
    void admit_elsewhere(const tt::tt_metal::IDevice& device, std::string_view operation) const;
    // Called when `operation`, a host transfer, starts, where the split orders transfers. `queue` is the queue it
    // names, if any: otherwise it runs on the thread's. Returns the sub-device whose queue that is. Throws if the
    // transfer would escape the split's waits.
    [[nodiscard]] tt::tt_metal::SubDeviceId check_transfer(
        std::string_view operation, std::optional<ttnn::QueueId> queue);
    // Called just before a host transfer on `sub_device`'s queue is enqueued: makes it wait for the work it conflicts
    // with.
    void order_transfer(tt::tt_metal::SubDeviceId sub_device, const DeviceFootprint& footprint);
    // Whether the split orders host transfers: with a queue per sub-device and more than one sub-device.
    [[nodiscard]] bool orders_transfers() const {
        return m_queue_mode == SubDeviceQueues::OnePerSubDevice && m_cores.size() > 1U;
    }

    // Throws unless the work on `sub_device` may be issued to `queue`.
    void check_queue(std::string_view operation, ttnn::QueueId queue, tt::tt_metal::SubDeviceId sub_device) const;
    // Throws if the stall group leaves out one of the split's sub-devices.
    void check_stall_group() const;
    // Makes work on `current` that touches `footprint` wait for the conflicting work on the other sub-devices, and
    // counts it as `current`'s.
    void order(tt::tt_metal::SubDeviceId current, const DeviceFootprint& footprint);
    // Makes the work on `consumer` wait for `producer`'s work up to the end of the segment `segment` numbers.
    void wait_for(tt::tt_metal::SubDeviceId consumer, tt::tt_metal::SubDeviceId producer, std::size_t segment);
    // With a queue per sub-device, ends `sub_device`'s open segment, if it has work, with an event on its queue.
    void end_segment(tt::tt_metal::SubDeviceId sub_device);
    // The sub-device the innermost scope names, or sub-device 0, without current_sub_device's checks.
    [[nodiscard]] tt::tt_metal::SubDeviceId innermost_sub_device() const;

    // Throws unless the split is loaded, the calling thread loaded it, and Metal still has its sub-devices loaded.
    void check_thread() const;
    // Why the split refuses work, if it failed.
    [[nodiscard]] std::optional<std::string> failure() const;
    // Throws if the split failed.
    void check_not_failed() const;
    // Closes `scope`. If a scope opened after it is still open, fails the split and returns why.
    [[nodiscard]] std::optional<std::string> close_scope(const SubDeviceScope& scope);
    // Called when a thread that didn't load the split closes a scope of the split `manager` names. That thread can't
    // touch the split's scopes, so the scope stays open, and the split fails. `selected_queue` says whether the scope
    // selected a queue on the loading thread. Returns why, or nothing if that split is no longer loaded.
    [[nodiscard]] static std::optional<std::string> fail_scope_closed_elsewhere(
        tt::tt_metal::SubDeviceManagerId manager, bool selected_queue);
    // Takes the split out of the registry that ttml's hooks read, if it is there. Needs g_load_mutex held.
    void unpublish();

    tt::tt_metal::distributed::MeshDevice* m_device = nullptr;
    std::vector<tt::tt_metal::CoreRangeSet> m_cores;
    tt::tt_metal::CoreRangeSet m_grid;
    std::vector<tt::tt_metal::SubDeviceId> m_sub_devices;
    // The chips of the split's device, sorted.
    std::vector<int> m_chips;
    tt::tt_metal::SubDeviceManagerId m_manager{0};
    SubDeviceQueues m_queue_mode = SubDeviceQueues::Shared;
    // Each sub-device's command queue.
    std::vector<ttnn::QueueId> m_queues;

    // A stretch of one sub-device's work, in its queue's order, and what it touched. Freed memory stays in, since the
    // allocator may hand it out while that work still uses it.
    struct Segment {
        DeviceFootprint footprint;
        // With a queue per sub-device, an event recorded on the sub-device's queue after the segment's work. Without
        // one, the segment is open: work issued on the sub-device joins it.
        std::optional<tt::tt_metal::distributed::MeshEvent> end;
    };
    // The work on one sub-device that some other sub-device's work isn't yet ordered after.
    struct Stream {
        std::deque<Segment> segments;
        // The number of the first segment. Segments are numbered from the load on.
        std::size_t first = 0;
        [[nodiscard]] std::size_t end() const {
            return first + segments.size();
        }
    };
    std::vector<Stream> m_streams;
    // m_ordered_after[consumer][producer]: how many of the producer's segments the consumer's later work is ordered
    // after.
    std::vector<std::vector<std::size_t>> m_ordered_after;
    std::size_t m_waits = 0;
    // Open scopes and their sub-devices, innermost last. Only the loading thread opens them.
    std::vector<std::pair<const SubDeviceScope*, tt::tt_metal::SubDeviceId>> m_scopes;
    // Why the split refuses work: a scope closed while one opened after it was still open.
    std::optional<std::string> m_failure;
    // Whether another thread closed one of the split's scopes, which fails the split too. Atomic, since that thread
    // sets it while the loading thread may read it.
    std::atomic<bool> m_scope_closed_elsewhere = false;
    // How many scopes closed on other threads left their queue selected on the loading thread. Unloading on the
    // loading thread deselects them.
    std::atomic<std::size_t> m_queues_left_selected = 0;
    // Whether the split is loaded: from a successful load until unload takes Metal off its sub-devices. Atomic, since
    // any thread may call serves_calling_thread while another unloads.
    std::atomic<bool> m_loaded = false;
};

// Runs the loading thread's work on `sub_device` until the scope closes. Scopes nest, the innermost wins, and they
// close innermost first, on the loading thread. Closing one while a scope opened after it is still open, or on another
// thread, fails the split: it then refuses work and new scopes until it is unloaded.
//
// A scope affects only work issued while it is open: backward() runs on whichever sub-device is current when it is
// called. The split can't be unloaded while scopes are open, unless it failed. Closing the device ends it anyway, and
// open scopes then do nothing.
class SubDeviceScope {
public:
    explicit SubDeviceScope(tt::tt_metal::SubDeviceId sub_device);
    // Closes the scope if close() hasn't. Logs errors instead of throwing.
    ~SubDeviceScope();
    // Closes the scope. Throws if it wasn't the innermost one or this thread didn't load the split, after failing the
    // split. Does nothing the second time.
    void close();
    SubDeviceScope(const SubDeviceScope&) = delete;
    SubDeviceScope& operator=(const SubDeviceScope&) = delete;
    SubDeviceScope(SubDeviceScope&&) = delete;
    SubDeviceScope& operator=(SubDeviceScope&&) = delete;

private:
    friend class SubDeviceSplit;

    tt::tt_metal::SubDeviceManagerId m_split{0};
    tt::tt_metal::SubDeviceId m_sub_device{0};
    // The thread that opened the scope, and whether the scope selected a queue for it.
    std::thread::id m_thread;
    bool m_selected_queue = false;
    bool m_open = true;
};

// Where the calling thread's work runs on `device`, as its innermost scope says. On a split device, only the loading
// thread may call these. Call them where an op is launched, not in its program factory: the program cache doesn't know
// the scope.
//
// Pass current_cores as sub_core_grids to ops that take cores, and current_sub_device as subdevice_id to collectives.
// Both are nullopt if `device` isn't split.
[[nodiscard]] std::optional<tt::tt_metal::SubDeviceId> current_sub_device(
    const tt::tt_metal::distributed::MeshDevice& device);
[[nodiscard]] std::optional<tt::tt_metal::CoreRangeSet> current_cores(
    const tt::tt_metal::distributed::MeshDevice& device);

// The grid size for ops that take one, such as matmul's core_grid: the current sub-device's, which must be a rectangle
// starting at core (0, 0), or the device's compute grid if it isn't split.
[[nodiscard]] tt::tt_metal::CoreCoord current_grid_size(const tt::tt_metal::distributed::MeshDevice& device);

}  // namespace ttml::core
