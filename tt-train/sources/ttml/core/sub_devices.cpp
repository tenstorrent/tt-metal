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
const SubDeviceSplit* split_of(const tt::tt_metal::distributed::MeshDevice& device) {
    if (g_split_device.load() != &device) {
        return nullptr;
    }
    const auto* split = checked_split_serving_this_thread();
    TT_FATAL(split != nullptr, "Only the thread that loaded the sub-device split can use it.");
    return split;
}

// A TTNN function running on this thread. Every function gets a frame, so each end pops the right one, but frames are
// filled in only while a split serves this thread.
struct Frame {
    // For error messages.
    std::string name;
    bool device_operation = false;
    // For a host transfer on the split's device: the sub-device whose queue it runs on.
    std::optional<SubDeviceId> transfer;
    // Where the split orders host transfers: the sub-device whose queue writes the buffers the function allocates from
    // the host. Tensor::to_device writes what it allocates, and so does Metal for a program's binaries once the split
    // admits the program.
    std::optional<SubDeviceId> writes_allocations_on;
    // Set for ops known_op recognizes: their tensors, the fabric if they use it, and the buffers allocated while they
    // launch.
    std::optional<DeviceFootprint> footprint;
};

// The TTNN functions running on this thread, innermost last. When a program launches, the innermost is its device
// operation. A function that throws without ending leaves a stale frame. That costs memory but not order, since a
// launch reads only the innermost frame.
thread_local std::vector<Frame> t_frames;

// An op whose programs touch only its tensors, the buffers allocated while it launches, the L1 of its own sub-device
// and, for collectives, the fabric. TTNN lists an op's tensors in tensor_args order, inputs first and absent ones left
// out, so the first `reads` are only read and the rest may be written.
struct KnownOp {
    std::size_t reads = 0;
    bool fabric = false;
};

using BinaryNgOperation = ttnn::operations::binary_ng::BinaryNgDeviceOperation;
using MatmulOperation = ttnn::prim::MatmulDeviceOperation;
using AllGatherOperation = ttnn::operations::ccl::AllGatherDeviceOperation;

// The attributes of the launching operation if it is a `DeviceOperation`. The name tells it apart from operations
// that share its attributes type.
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
        // buffer or prefetcher pipes feed b from buffers outside the tensors.
        if (op->global_cb.has_value() || !op->prefetcher_pipes.empty()) {
            return std::nullopt;
        }
        return KnownOp{.reads = 2U};
    }
    if (attributes_of<AllGatherOperation>(operation, attributes) != nullptr) {
        // [input, output]. Its global semaphores are in its own sub-device's L1. It writes to another device only once
        // that device's gather has started, so after that device's queue has passed the same waits.
        return KnownOp{.reads = 1U, .fabric = true};
    }
    return std::nullopt;
}

// known_op counts tensors by their place in these structs, so the build stops here if TTNN changes their fields.
// remove_cvref lets a `const Tensor&` field match Tensor.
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

// A device operation's tensors: TTNN tracks its attributes, then its tensors. Null for any other function.
const Tensors* device_operation_tensors(std::span<tt::tt_metal::TrackedArgument> arguments) {
    if (arguments.size() != 2U) {
        return nullptr;
    }
    const auto* tensors = std::any_cast<std::reference_wrapper<Tensors>>(&arguments[1].value);
    return tensors == nullptr ? nullptr : &tensors->get();
}

// What a known op touches through its tensors. A tensor on another device counts as everything: it may share the
// split's chips (a submesh does) and have no buffer here to read. That happens only when an op is misused.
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

// A host transfer through TTNN, which all go through the functions host_transfer knows: what it touches on the device,
// and the queue it names, if any. Without one, it runs on the thread's queue.
struct HostTransfer {
    DeviceFootprint footprint;
    std::optional<ttnn::QueueId> queue;
    // Tensor::to_device writes the buffers it allocates, which aren't known until it allocates them.
    bool writes_allocations = false;
};

const ttnn::Tensor* tensor_argument(const tt::tt_metal::TrackedArgument& argument) {
    if (const auto* tensor = std::any_cast<std::reference_wrapper<const ttnn::Tensor>>(&argument.value)) {
        return &tensor->get();
    }
    if (const auto* tensor = std::any_cast<std::reference_wrapper<ttnn::Tensor>>(&argument.value)) {
        return &tensor->get();
    }
    return nullptr;
}

// Reads a queue argument, a command queue or an optional queue id, into `queue`. False if it is neither.
bool read_queue(const tt::tt_metal::TrackedArgument& argument, std::optional<ttnn::QueueId>& queue) {
    using tt::tt_metal::distributed::MeshCommandQueue;
    if (const auto* cq = std::any_cast<std::reference_wrapper<MeshCommandQueue>>(&argument.value)) {
        queue = ttnn::QueueId(static_cast<uint8_t>(cq->get().id()));
        return true;
    }
    if (const auto* id = std::any_cast<std::reference_wrapper<std::optional<ttnn::QueueId>>>(&argument.value)) {
        queue = id->get();
        return true;
    }
    if (const auto* id = std::any_cast<std::reference_wrapper<const std::optional<ttnn::QueueId>>>(&argument.value)) {
        queue = id->get();
        return true;
    }
    return false;
}

// The transfer `function` makes, or nothing if it isn't one of TTNN's host transfers or moves another device's
// tensor. Arguments of a shape it doesn't expect, as when TTNN changes a function, make it touch everything.
std::optional<HostTransfer> host_transfer(
    std::string_view function, std::span<tt::tt_metal::TrackedArgument> arguments, const SubDeviceSplit& split) {
    // Where the transferred tensor and the queue are among the arguments, and whether the device side is written.
    struct Access {
        std::size_t tensor = 0;
        std::optional<std::size_t> queue;
        bool writes = false;
    };
    Access access;
    if (function == "Tensor::to_device") {
        // (host tensor, device, memory config, cq_id).
        using Device = tt::tt_metal::distributed::MeshDevice*;
        const auto* device =
            arguments.size() > 1U ? std::any_cast<std::reference_wrapper<Device>>(&arguments[1].value) : nullptr;
        if (device != nullptr && device->get() != &split.device()) {
            return std::nullopt;
        }
        HostTransfer transfer{.writes_allocations = true};
        if (arguments.size() != 4U || !read_queue(arguments[3], transfer.queue)) {
            transfer.footprint = DeviceFootprint::everything();
        }
        return transfer;
    }
    if (function == "Tensor::cpu") {
        // (device tensor, blocking, cq_id).
        access = Access{.tensor = 0, .queue = 2};
    } else if (function == "tt::tt_metal::copy_to_device") {
        // (host tensor, device tensor, cq_id) or (queue, source, device tensor, region).
        access = arguments.size() == 3U ? Access{.tensor = 1, .queue = 2, .writes = true}
                                        : Access{.tensor = 2, .queue = 0, .writes = true};
    } else if (function == "tt::tt_metal::copy_to_host") {
        // (device tensor, host tensor, blocking, cq_id) or (queue, device tensor, destination, region, blocking).
        access = arguments.size() == 4U ? Access{.tensor = 0, .queue = 3} : Access{.tensor = 1, .queue = 0};
    } else {
        return std::nullopt;
    }
    HostTransfer transfer;
    const ttnn::Tensor* tensor = access.tensor < arguments.size() ? tensor_argument(arguments[access.tensor]) : nullptr;
    const bool queue_known = !access.queue.has_value() ||
                             (*access.queue < arguments.size() && read_queue(arguments[*access.queue], transfer.queue));
    if (tensor != nullptr && tensor->device() != nullptr && tensor->device() != &split.device()) {
        return std::nullopt;
    }
    if (tensor == nullptr || !queue_known || tensor->device() == nullptr) {
        transfer.footprint = DeviceFootprint::everything();
        return transfer;
    }
    DeviceResources& touched = access.writes ? transfer.footprint.writes : transfer.footprint.reads;
    touched.add_buffer(*tensor->buffer(), split.grid());
    return transfer;
}

}  // namespace

namespace detail {

// Sees each program TTNN launches just before it is enqueued, and what its device operation touches. Passes the split
// the programs for its device from the thread that loaded it.
class LaunchGuard final : public tt::tt_metal::IGraphProcessor {
public:
    bool is_capture_processor() const override {
        return false;
    }

    void track_function_start(
        std::string_view function_name, std::span<tt::tt_metal::TrackedArgument> arguments) override {
        auto* split = split_serving_this_thread();
        std::optional<HostTransfer> transfer;
        std::optional<SubDeviceId> transfer_on;
        if (split != nullptr && split->orders_transfers() &&
            !ttnn::device_operation::detail::graph_capture_blocks_dispatch()) {
            transfer = host_transfer(function_name, arguments, *split);
            if (transfer.has_value()) {
                // The guard is the first processor, so a refusal here leaves no processor with a start and no end.
                transfer_on = split->check_transfer(function_name, transfer->queue);
                // A write to buffers it allocates is ordered once they are.
                split->order_transfer(*transfer_on, transfer->footprint);
            }
        }
        Frame& frame = t_frames.emplace_back();
        if (split == nullptr) {
            return;
        }
        frame.name = function_name;
        if (transfer.has_value()) {
            frame.transfer = transfer_on;
            if (transfer->writes_allocations) {
                frame.writes_allocations_on = transfer_on;
            }
            return;
        }
        const Tensors* tensors = device_operation_tensors(arguments);
        frame.device_operation = tensors != nullptr;
        if (const auto op = tensors == nullptr ? std::nullopt : known_op(function_name, arguments[0].value)) {
            // This must not throw, or the processors before this one would see a start without an end. Without a
            // footprint, the op's programs wait for everything.
            try {
                frame.footprint = tensors_footprint(*tensors, *op, *split);
            } catch (const std::exception& error) {
                log_debug(
                    tt::LogAlways, "The sub-device split can't tell what {} touches: {}", function_name, error.what());
            }
        }
    }

    // A buffer allocated while a device operation launches, such as its output, belongs to the innermost one. One
    // allocated by Tensor::to_device, or by Metal for a program's binaries once the split admitted the program, is
    // written from the host just after: with a queue per sub-device, that write must wait for the other queues' work
    // that still uses the memory.
    void track_allocate(const tt::tt_metal::Buffer* buffer) override {
        const auto owner = std::find_if(t_frames.rbegin(), t_frames.rend(), [](const Frame& frame) {
            return frame.device_operation || frame.transfer.has_value();
        });
        auto* split = split_serving_this_thread();
        if (buffer == nullptr || owner == t_frames.rend() || split == nullptr) {
            return;
        }
        if (owner->writes_allocations_on.has_value()) {
            DeviceFootprint written;
            written.writes.add_buffer(*buffer, split->grid());
            // The allocator must not see an exception, so a failure to order the write fails the split instead.
            try {
                split->order_transfer(*owner->writes_allocations_on, written);
            } catch (const std::exception& error) {
                split->m_failure = fmt::format("ordering {}'s write failed: {}", owner->name, error.what());
            }
        } else if (owner->footprint.has_value()) {
            owner->footprint->writes.add_buffer(*buffer, split->grid());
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
        split->admit(
            *program,
            operation,
            frame != nullptr && frame->footprint.has_value() ? *frame->footprint : DeviceFootprint::everything(),
            dispatched);
        if (!t_frames.empty() && dispatched && split->orders_transfers()) {
            t_frames.back().writes_allocations_on = split->current_sub_device();
        }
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

// The most segments a sub-device's work keeps. See SubDeviceSplit::order.
constexpr std::size_t kMaxSegments = 64;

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
    tt::tt_metal::distributed::MeshDevice& device, std::vector<CoreRangeSet> cores, SubDeviceQueues queues) :
    m_device(&device), m_cores(std::move(cores)), m_queue_mode(queues) {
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
            m_cores.size() <= device.num_hw_cqs(),
            "A split with a queue per sub-device needs a command queue for each of its {} sub-devices, but the device "
            "has {}. Open it with num_command_queues={}.",
            m_cores.size(),
            device.num_hw_cqs(),
            m_cores.size());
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
    const CoreCoord grid = device.compute_with_storage_grid_size();
    m_grid = CoreRangeSet(CoreRange({0, 0}, {grid.x - 1, grid.y - 1}));
    if (m_cores.size() > 1U) {
        CoreRangeSet covered;
        for (const auto& tensix_cores : m_cores) {
            covered = covered.merge(tensix_cores);
        }
        TT_FATAL(
            covered.contains(m_grid),
            "The sub-devices of a split must cover every Tensix core, but cores {} are in none of them. The split "
            "can't order programs that keep circular buffers or semaphores there.",
            m_grid.subtract(covered).str());
    }
    m_streams.assign(m_cores.size(), Stream());
    m_ordered_after.assign(m_cores.size(), std::vector<std::size_t>(m_cores.size(), 0U));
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
    // Scopes closed on other threads couldn't deselect their queues on this one.
    if (serves_calling_thread()) {
        for (auto left = m_queues_left_selected.exchange(0); left > 0; --left) {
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
    // Every queue, each for every sub-device.
    tt::tt_metal::distributed::Synchronize(*m_device, std::nullopt, m_sub_devices);
    for (auto& stream : m_streams) {
        stream.first = stream.end();
        stream.segments.clear();
    }
    for (auto& consumer : m_ordered_after) {
        for (std::size_t producer = 0; producer < consumer.size(); ++producer) {
            consumer[producer] = m_streams[producer].first;
        }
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

SubDeviceQueues SubDeviceSplit::queues() const {
    return m_queue_mode;
}

ttnn::QueueId SubDeviceSplit::queue(SubDeviceId sub_device) const {
    (void)cores(sub_device);  // Throws if there is no such sub-device.
    return m_queues[*sub_device];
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

std::optional<std::string> SubDeviceSplit::fail_scope_closed_elsewhere(
    SubDeviceManagerId manager, bool selected_queue) {
    // Holding the lock keeps the split from being destroyed meanwhile: its destructor unpublishes it under the lock.
    const std::lock_guard lock(g_load_mutex);
    auto* split = g_split.load();
    if (split == nullptr || split->m_manager != manager) {
        return std::nullopt;
    }
    // Only the loading thread may read m_failure, so this thread names its own reason.
    split->m_scope_closed_elsewhere.store(true);
    if (selected_queue) {
        ++split->m_queues_left_selected;
    }
    return std::string(kScopeClosedElsewhere);
}

SubDeviceId SubDeviceSplit::current_sub_device() const {
    check_thread();
    return innermost_sub_device();
}

SubDeviceId SubDeviceSplit::innermost_sub_device() const {
    return m_scopes.empty() ? SubDeviceId{0} : m_scopes.back().second;
}

void SubDeviceSplit::admit(
    const tt::tt_metal::Program& program, std::string_view operation, DeviceFootprint footprint, bool dispatched) {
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
    const ttnn::QueueId queue = ttnn::get_current_command_queue_id_for_thread();
    check_queue(operation, queue, current);
    TT_FATAL(
        !ttnn::device_operation::detail::is_recording_command_list() &&
            !ttnn::core::current_mesh_command_queue(*m_device, queue).trace_id().has_value(),
        "{} is being captured into a trace or command list. The sub-device split can't order replays, so captures "
        "need a split with one sub-device, or none.",
        operation);
    check_stall_group();
    // A program refused above changes nothing, though earlier programs of its workload may have added waits. If Metal
    // refuses it after this point (e.g. for a circular buffer on another sub-device), its footprint stays with its
    // sub-device's work. That costs extra waits, never order.

    // Every program writes the L1 of its own sub-device: circular buffers, semaphores and kernel configs.
    footprint.writes.add_l1(allowed);
    order(current, footprint);
}

void SubDeviceSplit::check_queue(std::string_view operation, ttnn::QueueId queue, SubDeviceId sub_device) const {
    const ttnn::QueueId expected = m_queues[*sub_device];
    if (queue == expected) {
        return;
    }
    if (m_queue_mode == SubDeviceQueues::Shared) {
        TT_THROW(
            "{} runs on command queue {}, but the sub-device split orders only queue {}, where it was loaded.",
            operation,
            *queue,
            *expected);
    }
    TT_THROW(
        "{} runs on command queue {}, but sub-device {} runs on queue {}. A scope selects its sub-device's queue, so "
        "don't select another one inside it.",
        operation,
        *queue,
        *sub_device,
        *expected);
}

void SubDeviceSplit::check_stall_group() const {
    const auto& stall_group = m_device->get_sub_device_stall_group();
    TT_FATAL(
        std::all_of(
            m_sub_devices.begin(),
            m_sub_devices.end(),
            [&](SubDeviceId id) { return std::find(stall_group.begin(), stall_group.end(), id) != stall_group.end(); }),
        "The device's stall group leaves out some of the split's sub-devices, so host transfers wouldn't wait for "
        "work on them. Restore the default with reset_sub_device_stall_group.");
}

SubDeviceId SubDeviceSplit::check_transfer(std::string_view operation, std::optional<ttnn::QueueId> queue) {
    check_thread();
    check_not_failed();
    check_stall_group();
    const ttnn::QueueId used = queue.value_or(ttnn::get_current_command_queue_id_for_thread());
    const auto served = std::find(m_queues.begin(), m_queues.end(), used);
    TT_FATAL(
        served != m_queues.end(),
        "{} runs on command queue {}, which none of the sub-device split's sub-devices runs on, so the split can't "
        "order it.",
        operation,
        *used);
    return SubDeviceId{static_cast<uint8_t>(served - m_queues.begin())};
}

void SubDeviceSplit::order_transfer(SubDeviceId sub_device, const DeviceFootprint& footprint) {
    if (footprint.reads.empty() && footprint.writes.empty()) {
        return;
    }
    order(sub_device, footprint);
    // A transfer on another sub-device's queue than the current one ends its own segment, so work that needs it later
    // waits only for it.
    if (sub_device != innermost_sub_device()) {
        end_segment(sub_device);
    }
}

void SubDeviceSplit::order(SubDeviceId current, const DeviceFootprint& footprint) {
    // For each other sub-device, the last of its segments this work conflicts with: waiting for it covers the
    // earlier ones, since a queue runs its work in order.
    std::vector<std::pair<SubDeviceId, std::size_t>> needed;
    for (std::size_t producer = 0; producer < m_streams.size(); ++producer) {
        if (producer == *current) {
            continue;
        }
        const Stream& stream = m_streams[producer];
        std::optional<std::size_t> last;
        for (std::size_t segment = std::max(stream.first, m_ordered_after[*current][producer]); segment < stream.end();
             ++segment) {
            if (footprint.conflicts_with(stream.segments[segment - stream.first].footprint)) {
                last = segment;
            }
        }
        if (last.has_value()) {
            needed.emplace_back(static_cast<uint8_t>(producer), *last);
        }
    }
    if (!needed.empty() && m_queue_mode == SubDeviceQueues::Shared) {
        // An event on these sub-devices holds every later command on the queue until their work so far is done, so
        // the work of every sub-device after it is ordered after theirs. The host doesn't wait.
        std::vector<SubDeviceId> producers;
        for (const auto& [producer, segment] : needed) {
            producers.push_back(producer);
        }
        (void)m_device->mesh_command_queue(*m_queues[*current]).enqueue_record_event(producers);
        for (const auto producer : producers) {
            Stream& stream = m_streams[*producer];
            stream.first = stream.end();
            stream.segments.clear();
            for (auto& consumer : m_ordered_after) {
                consumer[*producer] = stream.first;
            }
        }
        ++m_waits;
    } else {
        for (const auto& [producer, segment] : needed) {
            wait_for(current, producer, segment);
        }
    }
    Stream& own = m_streams[*current];
    if (own.segments.empty() || own.segments.back().end.has_value()) {
        own.segments.emplace_back();
        // Work no other sub-device has waited for yet piles up. Merging the two oldest segments bounds it: work that
        // conflicts with either then waits for both, which costs overlap, never order.
        if (own.segments.size() > kMaxSegments) {
            own.segments[1].footprint.add(own.segments[0].footprint);
            own.segments.pop_front();
            ++own.first;
        }
    }
    own.segments.back().footprint.add(footprint);
}

void SubDeviceSplit::wait_for(SubDeviceId consumer, SubDeviceId producer, std::size_t segment) {
    Stream& stream = m_streams[*producer];
    Segment& waited = stream.segments[segment - stream.first];
    if (!waited.end.has_value()) {
        // The segment ends here: the producer's later work starts a new one.
        waited.end = m_device->mesh_command_queue(*m_queues[*producer]).enqueue_record_event(std::array{producer});
    }
    m_device->mesh_command_queue(*m_queues[*consumer]).enqueue_wait_for_event(*waited.end);
    m_ordered_after[*consumer][*producer] = segment + 1;
    ++m_waits;
    // Segments every other sub-device's work is ordered after are no longer needed.
    std::size_t needed_from = stream.end();
    for (std::size_t other = 0; other < m_ordered_after.size(); ++other) {
        if (other != *producer) {
            needed_from = std::min(needed_from, m_ordered_after[other][*producer]);
        }
    }
    while (stream.first < needed_from) {
        stream.segments.pop_front();
        ++stream.first;
    }
}

void SubDeviceSplit::end_segment(SubDeviceId sub_device) {
    if (m_queue_mode != SubDeviceQueues::OnePerSubDevice || m_cores.size() == 1U) {
        return;
    }
    Stream& stream = m_streams[*sub_device];
    if (!stream.segments.empty() && !stream.segments.back().end.has_value()) {
        stream.segments.back().end =
            m_device->mesh_command_queue(*m_queues[*sub_device]).enqueue_record_event(std::array{sub_device});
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

SubDeviceScope::SubDeviceScope(SubDeviceId sub_device) :
    m_sub_device(sub_device), m_thread(std::this_thread::get_id()) {
    auto* split = checked_split_serving_this_thread();
    TT_FATAL(
        split != nullptr || g_split_device.load() == nullptr,
        "Only the thread that loaded the sub-device split can use it.");
    TT_FATAL(split != nullptr, "A sub-device scope needs a loaded split. Load one with load_sub_devices.");
    split->check_thread();
    split->check_not_failed();
    (void)split->cores(sub_device);  // Throws if there is no such sub-device.
    const SubDeviceId previous = split->current_sub_device();
    if (previous != sub_device) {
        split->end_segment(previous);
    }
    m_split = split->m_manager;
    if (split->m_queue_mode == SubDeviceQueues::OnePerSubDevice) {
        ttnn::core::push_current_command_queue_id_for_thread(split->m_queues[*sub_device]);
        m_selected_queue = true;
    }
    split->m_scopes.emplace_back(this, sub_device);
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
    // The queue is selected for the opening thread only, so only that thread can deselect it.
    const bool on_opening_thread = std::this_thread::get_id() == m_thread;
    if (m_selected_queue && on_opening_thread) {
        (void)ttnn::core::pop_current_command_queue_id_for_thread();
    }
    auto* split = split_serving_this_thread();
    std::optional<std::string> failure;
    if (split != nullptr && split->m_manager == m_split) {
        const SubDeviceId previous = split->innermost_sub_device();
        failure = split->close_scope(*this);
        if (!failure.has_value() && split->innermost_sub_device() != previous) {
            split->end_segment(previous);
        }
    } else {
        // Another thread is closing the scope, which fails its split, or the scope outlived its split (the device
        // closed while it was open), which leaves nothing to close.
        failure = SubDeviceSplit::fail_scope_closed_elsewhere(m_split, m_selected_queue && !on_opening_thread);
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

}  // namespace ttml::core
