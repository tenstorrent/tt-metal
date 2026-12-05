// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "sub_devices.hpp"

#include <fmt/format.h>

#include <algorithm>
#include <array>
#include <memory>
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

#include "autograd/auto_context.hpp"

namespace ttml::core {

namespace {

using tt::tt_metal::CoreCoord;
using tt::tt_metal::CoreRange;
using tt::tt_metal::CoreRangeSet;
using tt::tt_metal::HalProgrammableCoreType;
using tt::tt_metal::SubDeviceId;

// This thread's open scopes, innermost last.
thread_local std::vector<SubDeviceId> t_scopes;
// Bumped when a forced unload drops this thread's scopes, so the scope objects still alive end quietly.
thread_local uint64_t t_scope_generation = 0;
// The functions GraphTracker reports open on this thread, innermost last, for refusal messages.
thread_local std::vector<std::string> t_functions;

SubDeviceSplit* loaded_split() {
    return autograd::ctx().get_sub_device_split();
}

SubDeviceId active_sub_device() {
    return t_scopes.empty() ? SubDeviceId{0} : t_scopes.back();
}

// The innermost open device operation. Device operations are tracked by their type's bare name; other tracked
// functions have qualified names.
std::string current_operation() {
    for (auto it = t_functions.rbegin(); it != t_functions.rend(); ++it) {
        if (it->find_first_of(":.") == std::string::npos) {
            return *it;
        }
    }
    return "A device operation";
}

// Refuses, before it is enqueued, a program that runs a kernel off the cores of this thread's sub-device, and orders
// it after the work enqueued on the other sub-devices. It sees the programs of TTNN device operations launched on the
// threads it is pushed on.
class SubDeviceChecker final : public tt::tt_metal::IGraphProcessor {
public:
    bool is_capture_processor() const override {
        return false;
    }

    void track_function_start(
        std::string_view function_name, std::span<tt::tt_metal::TrackedArgument> /*input_parameters*/) override {
        // An end skipped by an exception leaves its name behind; drop old names rather than grow without bound.
        if (t_functions.size() >= 256U) {
            t_functions.erase(t_functions.begin(), t_functions.begin() + 128);
        }
        t_functions.emplace_back(function_name);
    }

    void track_function_end() override {
        if (!t_functions.empty()) {
            t_functions.pop_back();
        }
    }

    void track_function_end(const std::any& /*output_tensors*/) override {
        track_function_end();
    }

    void track_program(tt::tt_metal::Program* program, const tt::tt_metal::IDevice* device) override {
        auto* split = loaded_split();
        if (split == nullptr || device != static_cast<const tt::tt_metal::IDevice*>(&split->device())) {
            return;
        }
        split->check_thread();
        const SubDeviceId sub_device = active_sub_device();
        const auto queue = ttnn::get_current_command_queue_id_for_thread();
        if (queue != split->command_queue()) {
            TT_THROW(
                "{} runs on command queue {}, but ttml orders sub-device work on command queue {} only.",
                current_operation(),
                *queue,
                *split->command_queue());
        }
        // A trace or command list replays without passing here, so nothing would order the replay against the other
        // sub-devices.
        if (split->size() > 1U && (ttnn::device_operation::detail::is_recording_command_list() ||
                                   split->device().mesh_command_queue(*queue).trace_id().has_value())) {
            TT_THROW(
                "{} is being captured into a trace or command list, but ttml can't order its replay against the other "
                "sub-devices. Capture it without a sub-device split loaded.",
                current_operation());
        }
        const CoreRangeSet& allowed = split->cores(sub_device);
        const CoreRangeSet tensix =
            tt::tt_metal::experimental::GetKernelCores(*program, HalProgrammableCoreType::TENSIX);
        if (!allowed.contains(tensix)) {
            TT_THROW(
                "{} would run kernels on cores {}, outside sub-device {} ({}) where this thread's ttml work runs. Pass "
                "the op ttml's placement: core::sub_core_grids(), or ttml.core.sub_core_grids() from Python.",
                current_operation(),
                tensix.subtract(allowed).str(),
                *sub_device,
                allowed.str());
        }
        for (const auto core_type :
             {HalProgrammableCoreType::ACTIVE_ETH,
              HalProgrammableCoreType::IDLE_ETH,
              HalProgrammableCoreType::DRAM,
              HalProgrammableCoreType::DISPATCH}) {
            const CoreRangeSet cores = tt::tt_metal::experimental::GetKernelCores(*program, core_type);
            if (!cores.empty()) {
                TT_THROW(
                    "{} would run kernels on non-Tensix cores {}; ttml sub-devices hold Tensix cores only.",
                    current_operation(),
                    cores.str());
            }
        }
        // A graph capture that blocks dispatch enqueues nothing, so there is nothing to order.
        if (ttnn::device_operation::detail::graph_capture_blocks_dispatch()) {
            return;
        }
        // Right before the program, so a failure refuses it instead of leaving it unordered.
        split->order_before(sub_device);
        split->note_program(sub_device);
    }
};

// One checker for the process, pushed once on every thread that loads a split. It stays there and does nothing
// without a split. It is never popped: GraphTracker pops the top processor, which may not be this one.
void push_checker_on_this_thread() {
    static const std::shared_ptr<tt::tt_metal::IGraphProcessor> checker = std::make_shared<SubDeviceChecker>();
    auto& tracker = tt::tt_metal::GraphTracker::instance();
    const auto& processors = tracker.get_processors();
    if (std::find(processors.begin(), processors.end(), checker) == processors.end()) {
        tracker.push_processor(checker);
    }
}

}  // namespace

SubDeviceSplit::SubDeviceSplit(tt::tt_metal::distributed::MeshDevice& device, std::vector<CoreRangeSet> cores) :
    m_device(&device),
    m_cores(std::move(cores)),
    m_command_queue(ttnn::get_current_command_queue_id_for_thread()),
    m_thread(std::this_thread::get_id()),
    m_pending(m_cores.size(), false) {
    TT_FATAL(!m_cores.empty(), "A sub-device split needs at least one sub-device.");
    tt::tt_metal::distributed::Synchronize(device, std::nullopt);
    device.clear_program_cache();
    std::vector<tt::tt_metal::SubDevice> sub_devices;
    sub_devices.reserve(m_cores.size());
    for (const auto& tensix_cores : m_cores) {
        sub_devices.emplace_back(std::array{tensix_cores});
    }
    m_manager = device.create_sub_device_manager(sub_devices, /* local_l1_size */ 0);
    try {
        device.load_sub_device_manager(m_manager);
    } catch (...) {
        device.remove_sub_device_manager(m_manager);
        throw;
    }
    push_checker_on_this_thread();
}

void SubDeviceSplit::unload(bool force) {
    if (!force) {
        check_thread();
    }
    if (!t_scopes.empty()) {
        TT_FATAL(force, "Close this thread's sub-device scopes before unloading the split.");
        log_warning(tt::LogAlways, "Unloading the sub-device split with {} scope(s) still open.", t_scopes.size());
        t_scopes.clear();
        ++t_scope_generation;
    }
    tt::tt_metal::distributed::Synchronize(*m_device, std::nullopt);
    m_device->clear_loaded_sub_device_manager();
    m_device->remove_sub_device_manager(m_manager);
    m_device->clear_program_cache();
}

tt::tt_metal::distributed::MeshDevice& SubDeviceSplit::device() const {
    return *m_device;
}

std::size_t SubDeviceSplit::size() const {
    return m_cores.size();
}

const CoreRangeSet& SubDeviceSplit::cores(SubDeviceId sub_device) const {
    TT_FATAL(*sub_device < m_cores.size(), "Sub-device {} is not in the split of {}.", *sub_device, m_cores.size());
    return m_cores[*sub_device];
}

ttnn::QueueId SubDeviceSplit::command_queue() const {
    return m_command_queue;
}

void SubDeviceSplit::check_thread() const {
    TT_FATAL(
        std::this_thread::get_id() == m_thread,
        "ttml's sub-device split orders the work of the thread that loaded it only; use it from that thread.");
}

void SubDeviceSplit::note_program(SubDeviceId sub_device) {
    m_pending.at(*sub_device) = true;
}

void SubDeviceSplit::order_before(SubDeviceId next) {
    std::vector<SubDeviceId> others;
    for (std::size_t i = 0; i < m_pending.size(); ++i) {
        if (m_pending[i] && i != *next) {
            others.emplace_back(static_cast<uint8_t>(i));
        }
    }
    if (others.empty()) {
        return;
    }
    // On one command queue, an event recorded after these sub-devices' programs holds every later command until they
    // finish. The host does not wait.
    m_device->mesh_command_queue(*m_command_queue).enqueue_record_event(others);
    for (const auto id : others) {
        m_pending[*id] = false;
    }
}

SubDeviceScope::SubDeviceScope(SubDeviceId sub_device) : m_sub_device(sub_device), m_generation(t_scope_generation) {
    auto* split = loaded_split();
    TT_FATAL(split != nullptr, "A sub-device scope needs a loaded split; load one with load_sub_devices.");
    split->check_thread();
    TT_FATAL(*sub_device < split->size(), "Sub-device {} is not in the split of {}.", *sub_device, split->size());
    t_scopes.push_back(sub_device);
}

SubDeviceScope::~SubDeviceScope() {
    if (m_generation != t_scope_generation) {
        return;
    }
    if (t_scopes.empty() || t_scopes.back() != m_sub_device) {
        log_error(tt::LogAlways, "Sub-device scopes ended out of order; ttml's placement on this thread is wrong.");
    }
    if (!t_scopes.empty()) {
        t_scopes.pop_back();
    }
}

std::optional<SubDeviceId> sub_device_id() {
    auto* split = loaded_split();
    if (split == nullptr) {
        return std::nullopt;
    }
    split->check_thread();
    return active_sub_device();
}

std::optional<CoreRangeSet> sub_core_grids() {
    auto* split = loaded_split();
    if (split == nullptr) {
        return std::nullopt;
    }
    split->check_thread();
    return split->cores(active_sub_device());
}

CoreCoord compute_grid(const tt::tt_metal::IDevice& device) {
    auto* split = loaded_split();
    if (split == nullptr || &device != static_cast<const tt::tt_metal::IDevice*>(&split->device())) {
        return device.compute_with_storage_grid_size();
    }
    split->check_thread();
    return origin_grid(split->cores(active_sub_device()));
}

CoreCoord origin_grid(const CoreRangeSet& cores) {
    const auto& ranges = cores.ranges();
    TT_FATAL(
        ranges.size() == 1U && ranges.front().start_coord == CoreCoord(0, 0),
        "This op runs on a rectangle of cores with a corner at the origin; {} is not one.",
        cores.str());
    return {ranges.front().end_coord.x + 1, ranges.front().end_coord.y + 1};
}

std::vector<CoreRangeSet> split_last_columns(const tt::tt_metal::distributed::MeshDevice& device, uint32_t columns) {
    const CoreCoord grid = device.compute_with_storage_grid_size();
    TT_FATAL(
        columns > 0U && columns < grid.x,
        "Can't split the last {} of the device's {} Tensix columns into a sub-device.",
        columns,
        grid.x);
    const auto first = static_cast<std::size_t>(grid.x - columns);
    return {
        CoreRangeSet(CoreRange({0, 0}, {first - 1, grid.y - 1})),
        CoreRangeSet(CoreRange({first, 0}, {grid.x - 1, grid.y - 1}))};
}

}  // namespace ttml::core
