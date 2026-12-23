// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "sub_devices.hpp"

#include <fmt/format.h>

#include <algorithm>
#include <any>
#include <array>
#include <atomic>
#include <cstdint>
#include <exception>
#include <internal/graph_function_abort.hpp>
#include <iterator>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <tt-logger/tt-logger.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/execution/mesh_command_queue.hpp>
#include <tt-metalium/experimental/kernel_cores.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/mesh/sub_device.hpp>
#include <tt-metalium/observability/capture_hooks.hpp>
#include <tt_stl/assert.hpp>
#include <ttnn/core.hpp>
#include <ttnn/device_operation.hpp>
#include <ttnn/device_operation_detail.hpp>
#include <utility>
#include <vector>

namespace ttml::core {

namespace {

using tt::tt_metal::CoreCoord;
using tt::tt_metal::CoreRange;
using tt::tt_metal::CoreRangeSet;
using tt::tt_metal::SubDeviceId;
using tt::tt_metal::SubDeviceManagerId;

// The manager id of the split this thread last loaded. Metal never reuses manager ids, while a new thread often gets
// the std::thread::id of one that has exited.
thread_local std::optional<SubDeviceManagerId> t_loaded_split;

// Loads and unloads hold it, so two can't both find no split loaded.
std::mutex g_load_mutex;

// The loaded split, its device and its manager id. TTNN's hooks read them on every function without the lock. Other
// threads than the loading one read only the device and the id.
std::atomic<SubDeviceSplit*> g_split{nullptr};
std::atomic<const tt::tt_metal::distributed::MeshDevice*> g_split_device{nullptr};
std::atomic<uint64_t> g_split_manager{0};

SubDeviceSplit* split_serving_this_thread() {
    if (!t_loaded_split.has_value() || g_split_device.load() == nullptr || **t_loaded_split != g_split_manager.load()) {
        return nullptr;
    }
    return g_split.load();
}

bool launch_guard_installed();

// Like split_serving_this_thread, but throws if the split's graph processor is gone.
SubDeviceSplit* checked_split_serving_this_thread() {
    auto* split = split_serving_this_thread();
    TT_FATAL(
        split == nullptr || launch_guard_installed(),
        "The sub-device split's graph processor is gone from this thread, so the split can't check or order its "
        "work. GraphTracker::clear or an unmatched pop_processor removes it.");
    return split;
}

// The split of `device`, or null. Throws on threads that didn't load it.
SubDeviceSplit* split_of(const tt::tt_metal::distributed::MeshDevice& device) {
    if (g_split_device.load() != &device) {
        return nullptr;
    }
    auto* split = checked_split_serving_this_thread();
    TT_FATAL(split != nullptr, "Only the thread that loaded the sub-device split can use it.");
    return split;
}

// A TTNN function running on this thread. Every function gets a frame, so each end pops the right one, but names are
// kept only while a split serves this thread.
struct Frame {
    // For error messages.
    std::string name;
};

// The TTNN functions running on this thread, innermost last. When a program launches, the innermost is its device
// operation. A function that throws without ending leaves a stale frame. That costs memory but not order, since a
// launch reads only the innermost frame.
thread_local std::vector<Frame> t_frames;

}  // namespace

namespace detail {

// Sees each program TTNN launches just before it is enqueued, and the TTNN function launching it. Passes the split the
// programs for its device from the thread that loaded it.
class LaunchGuard final : public tt::tt_metal::IGraphProcessor {
public:
    bool is_capture_processor() const override {
        return false;
    }

    void track_function_start(
        std::string_view function_name, std::span<tt::tt_metal::TrackedArgument> /*arguments*/) override {
        Frame& frame = t_frames.emplace_back();
        if (split_serving_this_thread() != nullptr) {
            frame.name = function_name;
        }
    }

    void track_function_end() override {
        if (!t_frames.empty()) {
            t_frames.pop_back();
        }
    }

    void track_function_end(const std::any& output) override {
        const auto* abort = std::any_cast<tt::tt_metal::internal::GraphFunctionAbort>(&output);
        if (abort != nullptr && abort->unwind_all) {
            t_frames.clear();
        } else {
            track_function_end();
        }
    }

    void track_program(tt::tt_metal::Program* program, const tt::tt_metal::IDevice* device) override {
        auto* split = split_serving_this_thread();
        if (split == nullptr || device == nullptr) {
            return;
        }
        const Frame* frame = t_frames.empty() ? nullptr : &t_frames.back();
        const std::string_view operation = frame == nullptr || frame->name.empty()
                                               ? std::string_view("A TTNN operation")
                                               : std::string_view(frame->name);
        const bool dispatched = !ttnn::device_operation::detail::graph_capture_blocks_dispatch();
        if (device != static_cast<const tt::tt_metal::IDevice*>(&split->device())) {
            if (dispatched) {
                split->admit_elsewhere(*device, operation);
            }
            return;
        }
        split->admit(*program, operation, dispatched);
    }
};

}  // namespace detail

namespace {

// The guard stays on a thread once installed. Without a split it costs an empty frame per TTNN function. Removing it
// at unload isn't possible or safe: unload may run on another thread, which can't reach this thread's processors, and
// outside captures, Metal's ScopedTrackedFunction ends a function on each processor by its position in the list, so
// removing one mid-function would end it on the wrong processor.
const std::shared_ptr<tt::tt_metal::IGraphProcessor>& launch_guard() {
    static const std::shared_ptr<tt::tt_metal::IGraphProcessor> guard = std::make_shared<detail::LaunchGuard>();
    return guard;
}

bool launch_guard_installed() {
    const auto& processors = tt::tt_metal::GraphTracker::instance().get_processors();
    return std::find(processors.begin(), processors.end(), launch_guard()) != processors.end();
}

// Puts the guard at the bottom of this thread's processors, where code that pushes a processor and pops it again can't
// remove it, even if it pushed before the split loaded. Moving the processors above it is safe while no TTNN function
// runs on this thread, as when a split loads: none can then end on a processor by its old position.
void install_launch_guard() {
    auto& tracker = tt::tt_metal::GraphTracker::instance();
    if (launch_guard_installed()) {
        return;
    }
    const std::vector<std::shared_ptr<tt::tt_metal::IGraphProcessor>> above = tracker.get_processors();
    while (!tracker.get_processors().empty()) {
        tracker.pop_processor();
    }
    tracker.push_processor(launch_guard());
    for (const auto& processor : above) {
        tracker.push_processor(processor);
    }
}

constexpr std::string_view kScopeClosedElsewhere =
    "a scope was closed on a thread other than the one that loaded the split, which can't close it there, so it stays "
    "open. Scopes close on the loading thread.";

// The size of `cores`, which must be a rectangle starting at core (0, 0).
CoreCoord origin_grid(const CoreRangeSet& cores) {
    const CoreRange box = cores.bounding_box();
    TT_FATAL(
        box.start_coord == CoreCoord(0, 0) && cores.num_cores() == box.size(),
        "Ops that take a grid size run on a rectangle starting at core (0, 0), and the current sub-device ({}) isn't "
        "one. Run such ops on a sub-device that is, or use ops that take current_cores(device) as sub_core_grids.",
        cores.str());
    return {box.end_coord.x + 1, box.end_coord.y + 1};
}

}  // namespace

SubDeviceSplit::SubDeviceSplit(
    tt::tt_metal::distributed::MeshDevice& device,
    std::vector<CoreRangeSet> cores,
    SubDeviceOrdering ordering,
    SubDeviceQueues queues) :
    m_device(&device), m_cores(std::move(cores)), m_ordering(ordering), m_queue_mode(queues) {
    const std::lock_guard lock(g_load_mutex);
    TT_FATAL(g_split.load() == nullptr, "A sub-device split is already loaded.");
    TT_FATAL(
        device.get_active_sub_device_manager_id() == device.get_default_sub_device_manager_id(),
        "The device has sub-device manager {} loaded. Clear it before loading a split.",
        *device.get_active_sub_device_manager_id());
    // Some ops read the loaded sub-devices without putting them in their program cache keys, so loading clears the
    // cache. That frees the kernels a trace replays. Command lists keep theirs, but Metal counts their buffers with the
    // traces' and doesn't count traces alone.
    TT_FATAL(
        device.get_trace_buffers_size() == 0U,
        "The device holds traces or command lists. Release them before loading a split: loading clears the program "
        "cache, which frees the kernels a trace replays, and Metal counts command lists with traces.");
    TT_FATAL(!m_cores.empty(), "A split needs at least one sub-device.");
    for (std::size_t i = 0; i < m_cores.size(); ++i) {
        TT_FATAL(!m_cores[i].empty(), "Sub-device {} of the split has no cores.", i);
    }
    const ttnn::QueueId loading_queue = ttnn::get_current_command_queue_id_for_thread();
    TT_FATAL(
        *loading_queue < device.num_hw_cqs(),
        "This thread uses command queue {}, which the device doesn't have.",
        *loading_queue);
    if (queues == SubDeviceQueues::OnePerSubDevice) {
        TT_FATAL(
            ordering == SubDeviceOrdering::Explicit,
            "A queue per sub-device needs explicit ordering. In order, work on different sub-devices doesn't overlap, "
            "so a queue each would only add waits.");
        TT_FATAL(
            m_cores.size() <= device.num_hw_cqs(),
            "A queue per sub-device needs a command queue for each of the split's {} sub-devices, but the device has "
            "{}.",
            m_cores.size(),
            device.num_hw_cqs());
        TT_FATAL(
            *loading_queue == 0,
            "With a queue per sub-device, work outside scopes runs on sub-device 0 and its queue, queue 0, but this "
            "thread uses queue {}. Load the split from queue 0.",
            *loading_queue);
        for (std::size_t i = 0; i < m_cores.size(); ++i) {
            m_queues.emplace_back(static_cast<uint8_t>(i));
        }
    } else {
        m_queues.assign(m_cores.size(), loading_queue);
    }
    std::vector<tt::tt_metal::SubDevice> sub_devices;
    sub_devices.reserve(m_cores.size());
    for (const auto& tensix_cores : m_cores) {
        sub_devices.emplace_back(std::array{tensix_cores});
    }
    if (m_cores.size() > 1U) {
        const CoreCoord size = device.compute_with_storage_grid_size();
        const CoreRangeSet grid(CoreRange({0, 0}, {size.x - 1, size.y - 1}));
        CoreRangeSet covered;
        for (const auto& tensix_cores : m_cores) {
            covered = covered.merge(tensix_cores);
        }
        TT_FATAL(
            covered.contains(grid),
            "The sub-devices of a split must cover every Tensix core, but cores {} are in none of them. Programs on "
            "different sub-devices could share circular buffers or semaphores there.",
            grid.subtract(covered).str());
    }
    for (std::size_t i = 0; i < m_cores.size(); ++i) {
        m_sub_devices.emplace_back(static_cast<uint8_t>(i));
    }
    m_chips = device.get_device_ids();
    std::sort(m_chips.begin(), m_chips.end());
    // Install the guard first, since nothing may throw once the split is loaded. It does nothing until then.
    install_launch_guard();

    tt::tt_metal::distributed::Synchronize(device, std::nullopt);
    m_manager = device.create_sub_device_manager(sub_devices, /* local_l1_size */ 0);
    try {
        device.load_sub_device_manager(m_manager);
        // Programs cached before the load may be built for other cores.
        device.clear_program_cache();
    } catch (...) {
        if (device.get_active_sub_device_manager_id() == m_manager) {
            device.clear_loaded_sub_device_manager();
        }
        device.remove_sub_device_manager(m_manager);
        throw;
    }
    t_loaded_split = m_manager;
    g_split.store(this);
    g_split_manager.store(*m_manager);
    g_split_device.store(&device);
    m_loaded = true;
}

SubDeviceSplit::~SubDeviceSplit() {
    try {
        unload();
    } catch (const std::exception& error) {
        log_error(tt::LogAlways, "Unloading ttml's sub-device split failed: {}", error.what());
    } catch (...) {
        log_error(tt::LogAlways, "Unloading ttml's sub-device split failed.");
    }
    // The hooks must not find the split once it is gone, even if Metal keeps its sub-devices.
    const std::lock_guard lock(g_load_mutex);
    unpublish();
}

void SubDeviceSplit::unload() {
    const std::lock_guard lock(g_load_mutex);
    if (!m_loaded) {
        return;
    }
    // Deselect the queues the split's scopes still have selected. Only the loading thread's selection can be changed
    // from that thread, so a split unloaded on another thread leaves them selected there.
    if (serves_calling_thread()) {
        for (auto left = std::exchange(m_selected_queues, 0); left > 0; --left) {
            (void)ttnn::core::pop_current_command_queue_id_for_thread();
        }
    }
    // Another manager loaded over the split's isn't the split's to clear.
    if (m_device->get_active_sub_device_manager_id() == m_manager) {
        // Synchronize waits only for the stall group unless told which sub-devices to wait for.
        tt::tt_metal::distributed::Synchronize(*m_device, std::nullopt, m_sub_devices);
        m_device->clear_loaded_sub_device_manager();
    }
    // Metal no longer has the split's sub-devices loaded, so from here on the split is unloaded, whatever fails.
    m_loaded = false;
    unpublish();
    try {
        m_device->remove_sub_device_manager(m_manager);
        // Programs cached under the split may be built for one sub-device's cores.
        m_device->clear_program_cache();
    } catch (const std::exception& error) {
        log_error(tt::LogAlways, "Cleaning up after ttml's sub-device split failed: {}", error.what());
    }
}

void SubDeviceSplit::unpublish() {
    // Another split may have loaded on the same device since this one unloaded.
    if (g_split.load() != this) {
        return;
    }
    g_split_device.store(nullptr);
    g_split.store(nullptr);
}

void SubDeviceSplit::check_unloadable() const {
    TT_FATAL(
        m_scopes.empty() || failure().has_value(),
        "Close the sub-device scopes that are still open before unloading the split.");
}

void SubDeviceSplit::synchronize() {
    check_thread();
    tt::tt_metal::distributed::Synchronize(*m_device, std::nullopt, m_sub_devices);
    m_unwaited.reset();
}

void SubDeviceSplit::wait_for(SubDeviceId sub_device) {
    check_thread();
    check_not_failed();
    (void)cores(sub_device);  // Throws if there is no such sub-device.
    // Metal orders a single sub-device's work itself.
    if (m_cores.size() == 1U) {
        return;
    }
    // Refused in both orderings, so code that runs both ways fails the same way.
    check_orderable(fmt::format("A wait for sub-device {}", *sub_device));
    // In order, every switch already waits.
    if (m_ordering == SubDeviceOrdering::Explicit) {
        wait(sub_device);
    }
}

void SubDeviceSplit::wait(SubDeviceId sub_device) {
    // An event on the sub-device holds every later command on its queue until the sub-device's work so far is done.
    // With a queue per sub-device, the other queues wait for the event too. The host doesn't wait.
    const ttnn::QueueId queue = m_queues[*sub_device];
    const auto event =
        m_device->mesh_command_queue(*queue).enqueue_record_event(std::array<SubDeviceId, 1>{sub_device});
    if (m_queue_mode == SubDeviceQueues::OnePerSubDevice) {
        for (const ttnn::QueueId other : m_queues) {
            if (other != queue) {
                m_device->mesh_command_queue(*other).enqueue_wait_for_event(event);
            }
        }
    }
    if (m_unwaited == sub_device) {
        m_unwaited.reset();
    }
    ++m_waits;
}

tt::tt_metal::distributed::MeshDevice& SubDeviceSplit::device() const {
    return *m_device;
}

const CoreRangeSet& SubDeviceSplit::cores(SubDeviceId sub_device) const {
    TT_FATAL(
        *sub_device < m_cores.size(),
        "The split has no sub-device {}. Its sub-devices are numbered 0 to {}.",
        *sub_device,
        m_cores.size() - 1);
    return m_cores[*sub_device];
}

std::size_t SubDeviceSplit::waits() const {
    return m_waits;
}

bool SubDeviceSplit::serves_calling_thread() const {
    return m_loaded && t_loaded_split == m_manager;
}

void SubDeviceSplit::check_thread() const {
    TT_FATAL(m_loaded, "The sub-device split is unloaded.");
    TT_FATAL(serves_calling_thread(), "Only the thread that loaded the sub-device split can use it.");
    const auto active = m_device->get_active_sub_device_manager_id();
    if (active != m_manager) {
        TT_THROW(
            "{} The split can't tell where work runs, so unload it.",
            active == m_device->get_default_sub_device_manager_id()
                ? std::string("Something other than ttml unloaded the split's sub-devices.")
                : fmt::format("The device has sub-device manager {} loaded over the split's.", *active));
    }
}

std::optional<std::string> SubDeviceSplit::failure() const {
    if (m_failure.has_value()) {
        return m_failure;
    }
    if (m_scope_closed_elsewhere.load()) {
        return std::string(kScopeClosedElsewhere);
    }
    return std::nullopt;
}

void SubDeviceSplit::check_not_failed() const {
    const auto failure = this->failure();
    TT_FATAL(!failure.has_value(), "The sub-device split failed, so unload it: {}", failure.value_or(""));
}

std::optional<std::string> SubDeviceSplit::close_scope(const SubDeviceScope& scope) {
    const auto open =
        std::find_if(m_scopes.rbegin(), m_scopes.rend(), [&scope](const auto& entry) { return entry.first == &scope; });
    if (open == m_scopes.rend()) {
        return std::nullopt;
    }
    if (open == m_scopes.rbegin()) {
        m_scopes.pop_back();
        // A failed split leaves the thread's queue as it is until it unloads.
        if (m_queue_mode == SubDeviceQueues::OnePerSubDevice && !failure().has_value()) {
            --m_selected_queues;
            (void)ttnn::core::pop_current_command_queue_id_for_thread();
        }
        return std::nullopt;
    }
    std::string failure = fmt::format(
        "a scope for sub-device {} closed while a scope for sub-device {}, opened after it, was still open. Scopes "
        "close innermost first.",
        *open->second,
        *m_scopes.back().second);
    m_scopes.erase(std::next(open).base());
    if (!m_failure.has_value()) {
        m_failure = failure;
    }
    return failure;
}

std::optional<std::string> SubDeviceSplit::fail_scope_closed_elsewhere(SubDeviceManagerId manager) {
    // Holding the lock keeps the split from being destroyed meanwhile: its destructor unpublishes it under the lock.
    const std::lock_guard lock(g_load_mutex);
    auto* split = g_split.load();
    if (split == nullptr || split->m_manager != manager) {
        return std::nullopt;
    }
    // Only the loading thread may read m_failure, so this thread names its own reason.
    split->m_scope_closed_elsewhere.store(true);
    return std::string(kScopeClosedElsewhere);
}

SubDeviceId SubDeviceSplit::current_sub_device() const {
    check_thread();
    return innermost_sub_device();
}

SubDeviceId SubDeviceSplit::innermost_sub_device() const {
    return m_scopes.empty() ? SubDeviceId{0} : m_scopes.back().second;
}

void SubDeviceSplit::check_orderable(std::string_view what) const {
    const ttnn::QueueId queue = ttnn::get_current_command_queue_id_for_thread();
    const SubDeviceId current = innermost_sub_device();
    const ttnn::QueueId expected = m_queues[*current];
    if (queue != expected) {
        if (m_queue_mode == SubDeviceQueues::Shared) {
            TT_THROW(
                "{} runs on command queue {}, but the sub-device split orders only queue {}, where it was loaded.",
                what,
                *queue,
                *expected);
        }
        TT_THROW(
            "{} runs on command queue {}, but sub-device {} runs on queue {}. Its scope selects that queue, so don't "
            "select another one while it is current.",
            what,
            *queue,
            *current,
            *expected);
    }
    const auto captures = [this](ttnn::QueueId split_queue) {
        return m_device->mesh_command_queue(*split_queue).trace_id().has_value();
    };
    const bool capturing = ttnn::device_operation::detail::is_recording_command_list() ||
                           std::any_of(m_queues.begin(), m_queues.end(), captures);
    TT_FATAL(
        !capturing,
        "{} is being captured into a trace or command list. The sub-device split can't order replays, so captures "
        "need a split with one sub-device, or none.",
        what);
}

void SubDeviceSplit::admit(const tt::tt_metal::Program& program, std::string_view operation, bool dispatched) {
    check_not_failed();
    const SubDeviceId current = current_sub_device();
    const CoreRangeSet& allowed = m_cores[*current];
    const CoreRangeSet kernel_cores = tt::tt_metal::experimental::GetKernelCores(program);
    // If all its kernels are on the current sub-device, Metal either runs the program there or refuses it.
    TT_FATAL(
        !kernel_cores.empty(),
        "{} has no kernels on Tensix cores, so the sub-device split can't tell where it would run.",
        operation);
    TT_FATAL(
        allowed.contains(kernel_cores),
        "{} would run kernels on cores {}, outside sub-device {} ({}). Pass it current_cores(device) from ttml::core "
        "(ttml.core in Python) as sub_core_grids, or current_grid_size(device) if it takes a grid size.",
        operation,
        kernel_cores.subtract(allowed).str(),
        *current,
        allowed.str());
    // Metal orders a single sub-device's programs itself, and a program that won't reach the device needs no order.
    if (m_cores.size() == 1U || !dispatched) {
        return;
    }
    check_orderable(operation);
    const auto& stall_group = m_device->get_sub_device_stall_group();
    TT_FATAL(
        std::all_of(
            m_sub_devices.begin(),
            m_sub_devices.end(),
            [&](SubDeviceId id) { return std::find(stall_group.begin(), stall_group.end(), id) != stall_group.end(); }),
        "The device's stall group leaves out some of the split's sub-devices, so host transfers wouldn't wait for "
        "work on them. Restore the default with reset_sub_device_stall_group.");
    // A program refused above changes nothing, though earlier programs of its workload may have added waits. If Metal
    // refuses it after this point (e.g. for a circular buffer on another sub-device), it still counts as issued. That
    // costs an extra wait, never order.
    if (m_ordering == SubDeviceOrdering::InOrder) {
        if (m_unwaited.has_value() && *m_unwaited != current) {
            wait(*m_unwaited);
        }
        m_unwaited = current;
    }
}

void SubDeviceSplit::admit_elsewhere(const tt::tt_metal::IDevice& device, std::string_view operation) const {
    const auto* mesh = dynamic_cast<const tt::tt_metal::distributed::MeshDevice*>(&device);
    const std::vector<int> chips = mesh != nullptr ? mesh->get_device_ids() : std::vector<int>{device.id()};
    const bool shared = std::any_of(chips.begin(), chips.end(), [this](int chip) {
        return std::binary_search(m_chips.begin(), m_chips.end(), chip);
    });
    TT_FATAL(
        !shared,
        "{} runs on another device that shares chips with the sub-device split's, such as a submesh of it. Metal "
        "can't hand the chips' command queues between the two while sub-devices are loaded, so the split refuses it.",
        operation);
}

SubDeviceScope::SubDeviceScope(SubDeviceId sub_device) : m_sub_device(sub_device) {
    auto* split = checked_split_serving_this_thread();
    TT_FATAL(
        split != nullptr || g_split_device.load() == nullptr,
        "Only the thread that loaded the sub-device split can use it.");
    TT_FATAL(split != nullptr, "A sub-device scope needs a loaded split. Load one with load_sub_devices.");
    split->check_thread();
    split->check_not_failed();
    (void)split->cores(sub_device);  // Throws if there is no such sub-device.
    m_split = split->m_manager;
    split->m_scopes.emplace_back(this, sub_device);
    if (split->m_queue_mode == SubDeviceQueues::OnePerSubDevice) {
        ttnn::core::push_current_command_queue_id_for_thread(split->m_queues[*sub_device]);
        ++split->m_selected_queues;
    }
}

SubDeviceScope::~SubDeviceScope() {
    try {
        close();
    } catch (const std::exception& error) {
        log_error(tt::LogAlways, "{}", error.what());
    }
}

void SubDeviceScope::close() {
    if (!std::exchange(m_open, false)) {
        return;
    }
    auto* split = split_serving_this_thread();
    std::optional<std::string> failure;
    if (split != nullptr && split->m_manager == m_split) {
        failure = split->close_scope(*this);
    } else {
        // Another thread is closing the scope, which fails its split, or the scope outlived its split (the device
        // closed while it was open), which leaves nothing to close.
        failure = SubDeviceSplit::fail_scope_closed_elsewhere(m_split);
    }
    if (failure.has_value()) {
        TT_THROW("The sub-device split failed, so unload it: {}", *failure);
    }
}

std::optional<SubDeviceId> current_sub_device(const tt::tt_metal::distributed::MeshDevice& device) {
    const auto* split = split_of(device);
    if (split == nullptr) {
        return std::nullopt;
    }
    return split->current_sub_device();
}

std::optional<CoreRangeSet> current_cores(const tt::tt_metal::distributed::MeshDevice& device) {
    const auto* split = split_of(device);
    if (split == nullptr) {
        return std::nullopt;
    }
    return split->cores(split->current_sub_device());
}

CoreCoord current_grid_size(const tt::tt_metal::distributed::MeshDevice& device) {
    const auto* split = split_of(device);
    if (split == nullptr) {
        return device.compute_with_storage_grid_size();
    }
    return origin_grid(split->cores(split->current_sub_device()));
}

void wait_for_sub_device(const tt::tt_metal::distributed::MeshDevice& device, SubDeviceId sub_device) {
    if (auto* split = split_of(device)) {
        split->wait_for(sub_device);
    }
}

}  // namespace ttml::core
