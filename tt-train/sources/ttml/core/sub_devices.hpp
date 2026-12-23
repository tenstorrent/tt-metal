// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <atomic>
#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <tt-metalium/mesh/sub_device_types.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <ttnn/common/queue_id.hpp>
#include <utility>
#include <vector>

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

// How a split orders work on different sub-devices. Metal runs programs on different sub-devices at the same time and
// doesn't order them.
enum class SubDeviceOrdering {
    // At every switch of sub-device, the queue waits for the work issued before the switch. The results are those of
    // running every op in order, and nothing overlaps.
    InOrder,
    // The split adds no waits, and the caller orders work with wait_for_sub_device. Ops on different sub-devices need a
    // wait between them when one writes memory the other reads or writes; when one frees memory the other is given,
    // including temporaries an op frees as it returns; when one uses an L1 tensor on the other's cores (interleaved L1
    // spans every core); and when both use the fabric, as collectives do, since its routers take one program at a
    // time. Work left unordered may overlap, and a missing wait corrupts data or hangs the device without an error.
    Explicit,
};

// Which command queues a split's work runs on.
enum class SubDeviceQueues {
    // Every sub-device's work runs on the queue the split was loaded on. A program launches only once the work before
    // it on its sub-device is done, and while it waits, it holds back every command behind it on the queue, whichever
    // sub-device that is for. Host transfers wait for every sub-device.
    Shared,
    // Sub-device i's work runs on command queue i, which its scopes select, so a program waiting to launch holds back
    // only its own sub-device's work. wait_for still holds back all later work. Host transfers wait only for the work
    // on their own queue. Needs explicit ordering, a command queue for each sub-device, and the loading thread on
    // queue 0.
    OnePerSubDevice,
};

// Splits ttml's device into Metal sub-devices, each a set of Tensix cores, so that work on one can overlap work on
// another. AutoContext owns the split: load_sub_devices makes it, and unload_sub_devices or close_device ends it.
//
// The thread that loads the split issues each op to one sub-device: the one its innermost SubDeviceScope names, or
// sub-device 0. Ops learn where to run from current_cores(), current_sub_device() and current_grid_size(). With a
// queue per sub-device, the scope also selects the sub-device's command queue for all of the thread's TTNN work.
//
// Just before each TTNN program from that thread is enqueued, the split checks it:
//  - Its kernels must run on the current sub-device's Tensix cores. Otherwise it is refused.
//  - A program on another device that shares the split's chips, such as a submesh, is refused: Metal hands the chips'
//    command queues between the two only when they quiesce, which it refuses while sub-devices are loaded.
// Then the split orders it as its SubDeviceOrdering says.
//
// With more than one sub-device, the split refuses work that would escape its order:
//  - programs and waits on a command queue other than the current sub-device's: the one the split was loaded on, or
//    with a queue per sub-device, that sub-device's own. The split's waits hold back only its own queues;
//  - programs and waits while any of the split's queues captures a trace, or the thread records a command list, since
//    a replay runs without the split seeing it;
//  - programs issued while the stall group leaves out a sub-device, since host transfers wait for a sub-device's work
//    only through the stall group. The split sees only programs, so it can't catch a transfer issued in between.
//
// Work from other threads or outside TTNN ops (such as command-list replays) isn't checked or ordered.
// tt-train/docs/SUB_DEVICES.md shows how to use a split.
class SubDeviceSplit {
public:
    // Unloads the split if it is still loaded. Logs errors instead of throwing.
    ~SubDeviceSplit();
    SubDeviceSplit(const SubDeviceSplit&) = delete;
    SubDeviceSplit& operator=(const SubDeviceSplit&) = delete;
    SubDeviceSplit(SubDeviceSplit&&) = delete;
    SubDeviceSplit& operator=(SubDeviceSplit&&) = delete;

    // Waits for the device to finish. Only the loading thread can call it.
    void synchronize();

    // Makes all later work, on every sub-device and host transfers included, wait until the work issued so far on
    // `sub_device` is done; the host doesn't wait. With a queue per sub-device, that work is everything on the
    // sub-device's queue, and the other queues wait for it. In order, every switch of sub-device already waits, so this
    // does nothing. Only the loading thread can call it, and with more than one sub-device, not on another command
    // queue or during a capture.
    void wait_for(tt::tt_metal::SubDeviceId sub_device);

    [[nodiscard]] tt::tt_metal::distributed::MeshDevice& device() const;
    [[nodiscard]] const tt::tt_metal::CoreRangeSet& cores(tt::tt_metal::SubDeviceId sub_device) const;
    // How many times later work has waited for a sub-device's work: at switches in order, and at each wait_for in
    // explicit order.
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
    // trace replays, and Metal counts command lists with traces.
    SubDeviceSplit(
        tt::tt_metal::distributed::MeshDevice& device,
        std::vector<tt::tt_metal::CoreRangeSet> cores,
        SubDeviceOrdering ordering,
        SubDeviceQueues queues);

    // Waits for the device to finish, then gives it back its whole grid. Does nothing once the split is unloaded.
    // Throws only if the split stays loaded, as when Metal refuses to change sub-device managers. On the loading
    // thread, first deselects the queues its scopes still have selected, even if Metal then refuses.
    void unload();
    // Throws if scopes are still open, unless the split failed: no work can run on a failed split anyway.
    void check_unloadable() const;

    // Called just before `program`, launched by `operation`, is enqueued. Throws if the program breaks a rule above.
    // Otherwise orders it. `dispatched` is false when the program won't reach the device (e.g. in a graph capture
    // without dispatch), so only its placement is checked.
    void admit(const tt::tt_metal::Program& program, std::string_view operation, bool dispatched);
    // Called just before a program of `operation` is enqueued on `device`, another device than the split's. Throws if
    // the two share chips.
    void admit_elsewhere(const tt::tt_metal::IDevice& device, std::string_view operation) const;

    // Throws unless the split is loaded, the calling thread loaded it, and Metal still has its sub-devices loaded.
    void check_thread() const;
    // Throws if `what` would put a command on a queue other than the current sub-device's, or into a trace or command
    // list, which the split's waits can't reach.
    void check_orderable(std::string_view what) const;
    // Makes all later work wait for the work issued so far on `sub_device`.
    void wait(tt::tt_metal::SubDeviceId sub_device);
    // The sub-device of the innermost open scope, or sub-device 0.
    [[nodiscard]] tt::tt_metal::SubDeviceId innermost_sub_device() const;
    // Why the split refuses work, if it failed.
    [[nodiscard]] std::optional<std::string> failure() const;
    // Throws if the split failed.
    void check_not_failed() const;
    // Closes `scope`. If a scope opened after it is still open, fails the split and returns why. Otherwise deselects
    // the scope's queue, unless the split had already failed.
    [[nodiscard]] std::optional<std::string> close_scope(const SubDeviceScope& scope);
    // Called when a thread that didn't load the split closes a scope of the split `manager` names. That thread can't
    // touch the split's scopes, so the scope stays open, and the split fails. Returns why, or nothing if that split is
    // no longer loaded.
    [[nodiscard]] static std::optional<std::string> fail_scope_closed_elsewhere(
        tt::tt_metal::SubDeviceManagerId manager);
    // Takes the split out of the registry that ttml's hooks read, if it is there. Needs g_load_mutex held.
    void unpublish();

    tt::tt_metal::distributed::MeshDevice* m_device = nullptr;
    std::vector<tt::tt_metal::CoreRangeSet> m_cores;
    std::vector<tt::tt_metal::SubDeviceId> m_sub_devices;
    SubDeviceOrdering m_ordering = SubDeviceOrdering::InOrder;
    SubDeviceQueues m_queue_mode = SubDeviceQueues::Shared;
    // The command queue of each sub-device.
    std::vector<ttnn::QueueId> m_queues;
    // The chips of the split's device, sorted.
    std::vector<int> m_chips;
    tt::tt_metal::SubDeviceManagerId m_manager{0};
    // In order: the sub-device the queue last issued work to, unless it has waited for that work since. Every switch
    // waits, so no other sub-device can have work the queue hasn't waited for.
    std::optional<tt::tt_metal::SubDeviceId> m_unwaited;
    std::size_t m_waits = 0;
    // Open scopes and their sub-devices, innermost last. Only the loading thread opens them.
    std::vector<std::pair<const SubDeviceScope*, tt::tt_metal::SubDeviceId>> m_scopes;
    // Why the split refuses work: a scope closed while one opened after it was still open.
    std::optional<std::string> m_failure;
    // Whether another thread closed one of the split's scopes, which fails the split too. Atomic, since that thread
    // sets it while the loading thread may read it.
    std::atomic<bool> m_scope_closed_elsewhere = false;
    // How many queues the split's scopes have selected on the loading thread and the split hasn't deselected. Scopes
    // select them on opening. The split deselects one when a scope closes innermost before the split fails, and the
    // rest when unload runs on the loading thread. Only the loading thread touches it.
    std::size_t m_selected_queues = 0;
    // Whether the split is loaded: from a successful load until unload takes Metal off its sub-devices. Atomic, since
    // any thread may call serves_calling_thread while another unloads.
    std::atomic<bool> m_loaded = false;
};

// Runs the loading thread's work on `sub_device` until the scope closes, and with a queue per sub-device, selects the
// sub-device's command queue for it. Scopes nest, the innermost wins, and they close innermost first, on the loading
// thread. Closing one while a scope opened after it is still open, or on another thread, fails the split: it then
// refuses work and new scopes until it is unloaded, and leaves the thread's queue as it is until an unload on the
// loading thread.
//
// A scope affects only work issued while it is open: backward() runs on whichever sub-device is current when it is
// called. The split can't be unloaded while scopes are open, unless it failed. Closing the device ends it anyway, and
// open scopes then do nothing. Unloading on the loading thread deselects every queue its scopes still have selected;
// unloading on another thread can't, and they stay selected on the loading thread.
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

// Makes all later work on `device` wait until the work issued so far on `sub_device` is done; see
// SubDeviceSplit::wait_for. Does nothing if `device` isn't split. On a split device, only the loading thread may call
// it.
void wait_for_sub_device(const tt::tt_metal::distributed::MeshDevice& device, tt::tt_metal::SubDeviceId sub_device);

}  // namespace ttml::core
