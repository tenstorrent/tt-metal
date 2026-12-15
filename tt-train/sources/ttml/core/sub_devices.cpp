// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "sub_devices.hpp"

#include <algorithm>
#include <any>
#include <array>
#include <atomic>
#include <exception>
#include <internal/graph_function_abort.hpp>
#include <iterator>
#include <memory>
#include <reflect>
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
#include <ttnn/operations/ccl/all_gather/device/all_gather_device_operation.hpp>
#include <ttnn/operations/eltwise/binary_ng/device/binary_ng_device_operation.hpp>
#include <ttnn/operations/matmul/device/matmul_device_operation.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <type_traits>
#include <utility>

namespace ttml::core {

namespace {

using tt::tt_metal::CoreCoord;
using tt::tt_metal::CoreRange;
using tt::tt_metal::CoreRangeSet;
using tt::tt_metal::SubDeviceId;
using tt::tt_metal::SubDeviceManagerId;

// The split this thread loaded most recently, by its manager id. Metal never reuses manager ids. Thread ids wouldn't
// do: a new thread often gets the std::thread::id of one that has exited.
thread_local std::optional<SubDeviceManagerId> t_loaded_split;

// The loaded split, and its device and manager id. Any thread may read the device and the id, but only the thread that
// loaded the split uses the split itself, so other threads never race its loading or unloading.
std::atomic<SubDeviceSplit*> g_split{nullptr};
std::atomic<const tt::tt_metal::distributed::MeshDevice*> g_split_device{nullptr};
std::atomic<uint64_t> g_split_manager{0};

// The split that serves this thread, if one does.
SubDeviceSplit* split_serving_this_thread() {
    if (!t_loaded_split.has_value() || g_split_device.load() == nullptr || **t_loaded_split != g_split_manager.load()) {
        return nullptr;
    }
    return g_split.load();
}

bool launch_guard_installed();

// The split serving this thread, checked to still see this thread's work. Null if no split serves it.
SubDeviceSplit* checked_split_serving_this_thread() {
    auto* split = split_serving_this_thread();
    TT_FATAL(
        split == nullptr || launch_guard_installed(),
        "The sub-device split's graph processor is gone from this thread, so the split can no longer check or order "
        "its work. GraphTracker::clear or an unmatched pop_processor removes it.");
    return split;
}

// The split of `device`, if it is split. Throws on threads other than the one that loaded it.
const SubDeviceSplit* split_of(const tt::tt_metal::distributed::MeshDevice& device) {
    if (g_split_device.load() != &device) {
        return nullptr;
    }
    const auto* split = checked_split_serving_this_thread();
    TT_FATAL(split != nullptr, "Only the thread that loaded the sub-device split can use it.");
    return split;
}

// A TTNN function running on this thread. The guard keeps a frame for every function, so that each end pops the right
// one, but fills one in only while a split serves this thread.
struct Frame {
    // For error messages.
    std::string name;
    bool device_operation = false;
    // For a device operation whose programs' footprints the split knows: what it touches through its tensors, the
    // fabric if it uses it, and the buffers allocated while it launches.
    std::optional<DeviceFootprint> footprint;
};

// The TTNN functions running on this thread, innermost last. When a program is launched, the innermost one is the
// device operation launching it. A TTNN function that throws without ending leaves a stale frame behind. That costs
// memory, not order: each launch reads only the innermost frame, which is always its own device operation's.
thread_local std::vector<Frame> t_frames;

// The device operations whose programs' footprints the split knows, each with how many of its leading tensors it only
// reads, and whether it uses the fabric. ttml has read these ops and checked that their programs touch nothing but the
// op's tensors, the buffers allocated while it launches and the L1 of their own sub-device, plus the fabric for
// collectives. TTNN lists an op's tensors in the order of its tensor_args, inputs before outputs, leaving out absent
// ones, so every tensor after the leading reads may be written.
struct KnownOp {
    std::size_t reads = 0;
    bool fabric = false;
};

using BinaryNgOperation = ttnn::operations::binary_ng::BinaryNgDeviceOperation;
using MatmulOperation = ttnn::prim::MatmulDeviceOperation;
using AllGatherOperation = ttnn::operations::ccl::AllGatherDeviceOperation;

// The attributes of the device operation launching, if it is a `DeviceOperation`. TTNN tracks a device operation
// under its type's name, which tells it from another operation with the same attributes type.
template <typename DeviceOperation>
const typename DeviceOperation::operation_attributes_t* attributes_of(
    std::string_view operation, const std::any& attributes) {
    using Attributes = typename DeviceOperation::operation_attributes_t;
    const auto* found = std::any_cast<std::reference_wrapper<const Attributes>>(&attributes);
    return found == nullptr || operation != ttsl::get_type_name<DeviceOperation>() ? nullptr : &found->get();
}

std::optional<KnownOp> known_op(std::string_view operation, const std::any& attributes) {
    if (const auto* op = attributes_of<BinaryNgOperation>(operation, attributes)) {
        // [a, b, output]: b is absent when the op takes a scalar instead, except for where, which takes both.
        using BinaryOpType = decltype(op->binary_op_type);
        const bool has_b = !op->scalar.has_value() || op->binary_op_type == BinaryOpType::WHERE_TST ||
                           op->binary_op_type == BinaryOpType::WHERE_TTS;
        return KnownOp{.reads = has_b ? 2U : 1U};
    }
    if (const auto* op = attributes_of<MatmulOperation>(operation, attributes)) {
        // [a, b, bias, output]. The bias counts as written, since it can't be told from an output. A global circular
        // buffer or prefetcher pipes feed b from buffers that aren't among the tensors.
        if (op->global_cb.has_value() || !op->prefetcher_pipes.empty()) {
            return std::nullopt;
        }
        return KnownOp{.reads = 2U};
    }
    if (attributes_of<AllGatherOperation>(operation, attributes) != nullptr) {
        // [input, output]. Its global semaphores are in the L1 of its own sub-device. It writes to another device only
        // after that device's gather has started, so after that device's queue has passed the same waits as this one.
        return KnownOp{.reads = 1U, .fabric = true};
    }
    return std::nullopt;
}

// known_op counts tensors by their place in these structs. If TTNN adds, removes or retypes a field, the build stops
// here, and known_op needs reading again. remove_cvref lets a `const Tensor&` field match Tensor. A test checks the
// order of the fields.
template <typename TensorArgs, typename... Fields, std::size_t... I>
consteval bool has_fields(std::index_sequence<I...>) {
    return reflect::size<TensorArgs>() == sizeof...(Fields) &&
           (std::is_same_v<std::remove_cvref_t<reflect::member_type<I, TensorArgs>>, Fields> && ...);
}
template <typename TensorArgs, typename... Fields>
constexpr bool has_fields_v = has_fields<TensorArgs, Fields...>(std::index_sequence_for<Fields...>{});

static_assert(has_fields_v<
              BinaryNgOperation::tensor_args_t,
              ttnn::Tensor,
              std::optional<ttnn::Tensor>,
              std::optional<ttnn::Tensor>>);
static_assert(has_fields_v<
              MatmulOperation::tensor_args_t,
              std::vector<ttnn::Tensor>,
              std::vector<std::optional<const ttnn::Tensor>>,
              std::vector<std::optional<ttnn::Tensor>>>);
static_assert(has_fields_v<AllGatherOperation::tensor_args_t, ttnn::Tensor, std::optional<ttnn::Tensor>>);

using Tensors = std::vector<std::reference_wrapper<const ttnn::Tensor>>;

// The tensors of a device operation, from the arguments TTNN tracks when it launches one: its attributes, then its
// tensors. Null for any other function.
const Tensors* device_operation_tensors(std::span<tt::tt_metal::TrackedArgument> arguments) {
    if (arguments.size() != 2U) {
        return nullptr;
    }
    const auto* tensors = std::any_cast<std::reference_wrapper<Tensors>>(&arguments[1].value);
    return tensors == nullptr ? nullptr : &tensors->get();
}

// What a device operation the split knows touches through its tensors. A tensor on another device may lie on the
// split's chips, as one on a submesh does, without a buffer the split can read, as one on another host's submesh has
// none here, so the operation is taken to touch everything. Ops take their tensors on one device, so that happens only
// when one is misused.
DeviceFootprint tensors_footprint(const Tensors& all, const KnownOp& op, const SubDeviceSplit& split) {
    DeviceFootprint footprint;
    for (std::size_t i = 0; i < all.size(); ++i) {
        const ttnn::Tensor& tensor = all[i].get();
        const auto* device = tensor.device();
        if (device == nullptr) {  // On the host, or not allocated yet.
            continue;
        }
        DeviceResources& touched = i < op.reads ? footprint.reads : footprint.writes;
        if (device != &split.device()) {
            touched.add(DeviceResources::everything());
        } else {
            touched.add_buffer(*tensor.buffer(), split.grid());
        }
    }
    if (op.fabric) {
        footprint.writes.add_fabric();
    }
    return footprint;
}

}  // namespace

namespace detail {

// Sees each program TTNN launches on the threads it is installed on, just before the program is enqueued or recorded,
// and what the device operation launching it touches. Passes the loaded split the programs it is responsible for:
// those for its device, from the thread that loaded it.
class LaunchGuard final : public tt::tt_metal::IGraphProcessor {
public:
    bool is_capture_processor() const override {
        return false;
    }

    void track_function_start(
        std::string_view function_name, std::span<tt::tt_metal::TrackedArgument> arguments) override {
        Frame& frame = t_frames.emplace_back();
        const auto* split = split_serving_this_thread();
        if (split == nullptr) {
            return;
        }
        frame.name = function_name;
        const Tensors* tensors = device_operation_tensors(arguments);
        frame.device_operation = tensors != nullptr;
        if (const auto op = tensors == nullptr ? std::nullopt : known_op(function_name, arguments[0].value)) {
            // TTNN calls this while it starts tracking the function, which must not throw, or the processors before
            // this one would see a start without an end. A footprint the split can't work out is unknown, so the op's
            // programs wait for everything.
            try {
                frame.footprint = tensors_footprint(*tensors, *op, *split);
            } catch (const std::exception& error) {
                log_debug(
                    tt::LogAlways, "The sub-device split can't tell what {} touches: {}", function_name, error.what());
            }
        }
    }

    // A buffer allocated while a device operation launches, as its outputs are, belongs to that operation: the
    // innermost device operation running.
    void track_allocate(const tt::tt_metal::Buffer* buffer) override {
        const auto operation =
            std::find_if(t_frames.rbegin(), t_frames.rend(), [](const Frame& frame) { return frame.device_operation; });
        if (buffer == nullptr || operation == t_frames.rend() || !operation->footprint.has_value()) {
            return;
        }
        if (const auto* split = split_serving_this_thread()) {
            operation->footprint->writes.add_buffer(*buffer, split->grid());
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
        // The guard outlives splits, so this thread may have loaded an earlier split rather than this one.
        if (split == nullptr || device != static_cast<const tt::tt_metal::IDevice*>(&split->device())) {
            return;
        }
        const Frame* frame = t_frames.empty() ? nullptr : &t_frames.back();
        split->admit(
            *program,
            frame == nullptr || frame->name.empty() ? std::string_view("A TTNN operation")
                                                    : std::string_view(frame->name),
            frame != nullptr && frame->footprint.has_value() ? *frame->footprint : DeviceFootprint::everything(),
            /* dispatched */ !ttnn::device_operation::detail::graph_capture_blocks_dispatch());
    }
};

}  // namespace detail

namespace {

// Installs the guard on the calling thread if it isn't there yet. The guard stays for good. Without a split, it only
// keeps an empty frame per running TTNN function, a small cost on each op. Removing it wouldn't be safe: when no
// capture is active, Metal's ScopedTrackedFunction ends a function on each processor by its position in the list, so
// removing one mid-function would end the function on the wrong processor.
const std::shared_ptr<tt::tt_metal::IGraphProcessor>& launch_guard() {
    static const std::shared_ptr<tt::tt_metal::IGraphProcessor> guard = std::make_shared<detail::LaunchGuard>();
    return guard;
}

bool launch_guard_installed() {
    const auto& processors = tt::tt_metal::GraphTracker::instance().get_processors();
    return std::find(processors.begin(), processors.end(), launch_guard()) != processors.end();
}

void install_launch_guard() {
    if (!launch_guard_installed()) {
        tt::tt_metal::GraphTracker::instance().push_processor(launch_guard());
    }
}

// The size of `cores`, which must be a rectangle starting at core (0, 0).
CoreCoord origin_grid(const CoreRangeSet& cores) {
    const CoreRange box = cores.bounding_box();
    TT_FATAL(
        box.start_coord == CoreCoord(0, 0) && cores.num_cores() == box.size(),
        "compute_grid needs the current sub-device to be a rectangle starting at core (0, 0), but its cores are {}. "
        "Pass sub_core_grids to ops that take it instead.",
        cores.str());
    return {box.end_coord.x + 1, box.end_coord.y + 1};
}

}  // namespace

SubDeviceSplit::SubDeviceSplit(tt::tt_metal::distributed::MeshDevice& device, std::vector<CoreRangeSet> cores) :
    m_device(&device), m_cores(std::move(cores)), m_queue(ttnn::get_current_command_queue_id_for_thread()) {
    TT_FATAL(g_split.load() == nullptr, "A sub-device split is already loaded. Only one can be loaded at a time.");
    TT_FATAL(
        device.get_active_sub_device_manager_id() == device.get_default_sub_device_manager_id(),
        "The device has sub-device manager {} loaded. A split brings its own and gives the device back its whole grid "
        "when unloaded, so clear that manager first.",
        *device.get_active_sub_device_manager_id());
    TT_FATAL(!m_cores.empty(), "A split needs at least one sub-device.");
    for (std::size_t i = 0; i < m_cores.size(); ++i) {
        TT_FATAL(!m_cores[i].empty(), "Sub-device {} of the split has no cores.", i);
    }
    TT_FATAL(
        *m_queue < device.num_hw_cqs(), "This thread uses command queue {}, which the device doesn't have.", *m_queue);
    std::vector<tt::tt_metal::SubDevice> sub_devices;
    sub_devices.reserve(m_cores.size());
    for (const auto& tensix_cores : m_cores) {
        sub_devices.emplace_back(std::array{tensix_cores});
    }
    const CoreCoord grid = device.compute_with_storage_grid_size();
    m_grid = CoreRangeSet(CoreRange({0, 0}, {grid.x - 1, grid.y - 1}));
    if (m_cores.size() > 1U) {
        CoreRangeSet covered;
        for (const auto& tensix_cores : m_cores) {
            covered = covered.merge(tensix_cores);
        }
        TT_FATAL(
            covered.contains(m_grid),
            "The sub-devices of a split must hold every Tensix core, but cores {} are in none of them. Programs can "
            "keep circular buffers and semaphores on such cores, where the split can't tell which programs share them.",
            m_grid.subtract(covered).str());
    }
    m_pending.assign(m_cores.size(), DeviceFootprint());
    for (std::size_t i = 0; i < m_cores.size(); ++i) {
        m_sub_devices.emplace_back(static_cast<uint8_t>(i));
    }
    // The guard does nothing until the split is loaded, so it can be installed first. Nothing may throw after the load.
    install_launch_guard();

    // TTNN's program cache keys leave out the loaded sub-devices, yet some collectives read them to run on the first
    // sub-device's cores. Without a clear, those would reuse programs built for the whole grid.
    tt::tt_metal::distributed::Synchronize(device, std::nullopt);
    device.clear_program_cache();
    m_manager = device.create_sub_device_manager(sub_devices, /* local_l1_size */ 0);
    try {
        device.load_sub_device_manager(m_manager);
    } catch (...) {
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
}

void SubDeviceSplit::unload() {
    if (!m_loaded.exchange(false)) {
        return;
    }
    const tt::tt_metal::distributed::MeshDevice* split_device = m_device;
    g_split_device.compare_exchange_strong(split_device, nullptr);
    SubDeviceSplit* split = this;
    g_split.compare_exchange_strong(split, nullptr);
    // Synchronize waits only for the stall group unless told which sub-devices to wait for.
    tt::tt_metal::distributed::Synchronize(*m_device, std::nullopt, m_sub_devices);
    m_device->clear_loaded_sub_device_manager();
    m_device->remove_sub_device_manager(m_manager);
    // As when loading: programs cached during the split may be built for one sub-device's cores.
    m_device->clear_program_cache();
}

void SubDeviceSplit::synchronize() {
    check_thread();
    tt::tt_metal::distributed::Synchronize(*m_device, std::nullopt, m_sub_devices);
    for (auto& pending : m_pending) {
        pending = DeviceFootprint();
    }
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

std::size_t SubDeviceSplit::open_scopes() const {
    return m_scopes.size();
}

const CoreRangeSet& SubDeviceSplit::grid() const {
    return m_grid;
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
}

SubDeviceId SubDeviceSplit::active_sub_device() const {
    check_thread();
    return m_scopes.empty() ? SubDeviceId{0} : m_scopes.back().second;
}

void SubDeviceSplit::admit(
    const tt::tt_metal::Program& program, std::string_view operation, DeviceFootprint footprint, bool dispatched) {
    const SubDeviceId active = active_sub_device();
    const CoreRangeSet& allowed = m_cores[*active];
    const CoreRangeSet kernel_cores = tt::tt_metal::experimental::GetKernelCores(program);
    // Metal picks a program's sub-device from its kernels, circular buffers and semaphores. If all its kernels are on
    // the current sub-device, Metal either runs it there or refuses it. A program without Tensix kernels can't be
    // placed, so it is refused.
    TT_FATAL(
        !kernel_cores.empty(),
        "{} has no kernels on Tensix cores, so the sub-device split can't tell which sub-device it would run on.",
        operation);
    TT_FATAL(
        allowed.contains(kernel_cores),
        "{} would run kernels on cores {}, outside sub-device {} ({}), where this thread's work runs. Pass the op its "
        "placement from ttml::core (ttml.core in Python): sub_core_grids(device), or compute_grid(device) for ops "
        "that take a grid size.",
        operation,
        kernel_cores.subtract(allowed).str(),
        *active,
        allowed.str());
    // With a single sub-device, Metal keeps the queue's programs in order itself. A program that won't reach the device
    // has nothing to keep in order.
    if (m_cores.size() == 1U || !dispatched) {
        return;
    }
    const ttnn::QueueId queue = ttnn::get_current_command_queue_id_for_thread();
    TT_FATAL(
        queue == m_queue,
        "{} runs on command queue {}, but the sub-device split keeps work in order only on command queue {}, where it "
        "was loaded. Run ops on that queue, or load the split on this one.",
        operation,
        *queue,
        *m_queue);
    TT_FATAL(
        !ttnn::device_operation::detail::is_recording_command_list() &&
            !ttnn::core::current_mesh_command_queue(*m_device, queue).trace_id().has_value(),
        "{} is being captured into a trace or command list. The sub-device split can't keep replays in order, so "
        "captures need a split with a single sub-device, or none.",
        operation);
    const auto& stall_group = m_device->get_sub_device_stall_group();
    TT_FATAL(
        std::all_of(
            m_sub_devices.begin(),
            m_sub_devices.end(),
            [&](SubDeviceId id) { return std::find(stall_group.begin(), stall_group.end(), id) != stall_group.end(); }),
        "The device's stall group leaves out some of the split's sub-devices, so host transfers wouldn't wait for "
        "work on them. Restore the default with reset_sub_device_stall_group.");
    // A program refused above changes nothing. In a workload of several programs, those admitted before it may have
    // added waits. Metal may still refuse the program once admitted, for example for a circular buffer on another
    // sub-device's cores. Its footprint then stays pending, which costs waits that weren't needed, never order.

    // Every program writes the L1 of its own sub-device: circular buffers, semaphores and kernel configs.
    footprint.writes.add_l1(allowed);
    std::vector<SubDeviceId> conflicting;
    for (std::size_t i = 0; i < m_pending.size(); ++i) {
        if (i != *active && footprint.conflicts_with(m_pending[i])) {
            conflicting.emplace_back(static_cast<uint8_t>(i));
        }
    }
    if (!conflicting.empty()) {
        // Recording an event on these sub-devices makes the queue hold every later command until all the work issued
        // on them so far is done. The host doesn't wait.
        (void)ttnn::core::current_mesh_command_queue(*m_device, queue).enqueue_record_event(conflicting);
        for (const auto id : conflicting) {
            m_pending[*id] = DeviceFootprint();
        }
        ++m_waits;
    }
    m_pending[*active].add(footprint);
}

SubDeviceScope::SubDeviceScope(SubDeviceId sub_device) : m_sub_device(sub_device) {
    auto* split = checked_split_serving_this_thread();
    TT_FATAL(
        split != nullptr || g_split_device.load() == nullptr,
        "Only the thread that loaded the sub-device split can use it.");
    TT_FATAL(split != nullptr, "A sub-device scope needs a loaded split. Load one with load_sub_devices.");
    (void)split->cores(sub_device);  // Throws if there is no such sub-device.
    m_split = split->m_manager;
    split->m_scopes.emplace_back(this, sub_device);
}

SubDeviceScope::~SubDeviceScope() {
    auto* split = split_serving_this_thread();
    if (split == nullptr || split->m_manager != m_split) {
        // Either the scope outlived its split, which happens when the device closes while it is open, or another thread
        // closes it. That thread can't touch the split, so the scope stays open, and the split can't be unloaded.
        if (g_split_device.load() != nullptr && g_split_manager.load() == *m_split) {
            log_error(tt::LogAlways, "A sub-device scope was closed on a thread other than the one that opened it.");
        }
        return;
    }
    // Scopes usually close innermost first, but Python's can close in any order.
    auto& scopes = split->m_scopes;
    const auto open =
        std::find_if(scopes.rbegin(), scopes.rend(), [this](const auto& scope) { return scope.first == this; });
    if (open != scopes.rend()) {
        scopes.erase(std::next(open).base());
    }
}

std::optional<SubDeviceId> sub_device_id(const tt::tt_metal::distributed::MeshDevice& device) {
    const auto* split = split_of(device);
    if (split == nullptr) {
        return std::nullopt;
    }
    return split->active_sub_device();
}

std::optional<CoreRangeSet> sub_core_grids(const tt::tt_metal::distributed::MeshDevice& device) {
    const auto* split = split_of(device);
    if (split == nullptr) {
        return std::nullopt;
    }
    return split->cores(split->active_sub_device());
}

CoreCoord compute_grid(const tt::tt_metal::distributed::MeshDevice& device) {
    const auto* split = split_of(device);
    if (split == nullptr) {
        return device.compute_with_storage_grid_size();
    }
    return origin_grid(split->cores(split->active_sub_device()));
}

std::vector<CoreRangeSet> split_last_columns(const tt::tt_metal::distributed::MeshDevice& device, uint32_t columns) {
    const CoreCoord grid = device.compute_with_storage_grid_size();
    TT_FATAL(
        columns > 0U && columns < grid.x,
        "Can't split off the last {} columns of a grid {} columns wide.",
        columns,
        grid.x);
    const auto first = static_cast<std::size_t>(grid.x - columns);
    return {
        CoreRangeSet(CoreRange({0, 0}, {first - 1, grid.y - 1})),
        CoreRangeSet(CoreRange({first, 0}, {grid.x - 1, grid.y - 1}))};
}

}  // namespace ttml::core
