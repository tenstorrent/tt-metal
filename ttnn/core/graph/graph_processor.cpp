// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <tt_stl/reflection.hpp>
#include "ttnn/graph/graph_processor.hpp"
#include "ttnn/graph/graph_consts.hpp"
#include "ttnn/types.hpp"
#include "ttnn/core.hpp"
#include "ttnn/common/guard.hpp"
#include "ttnn/tensor/tensor_utils.hpp"
#include "ttnn/cluster.hpp"
#include "ttnn/reports.hpp"
#include <tt_metal/impl/version.hpp>
#include <boost/algorithm/string/replace.hpp>
#include <cstdlib>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <fstream>
#include <optional>
#include <ranges>
#include <sstream>
#include <system_error>
#include <unistd.h>
#include <enchantum/enchantum.hpp>
#include <memory>
#include <string>
#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/workload/legacy/circular_buffer.hpp>
#include <tt-metalium/vocabulary/hal_types.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include <tt-metalium/mesh/multihost/distributed_context.hpp>
#include <tt-metalium/experimental/op_profiler_support.hpp>
#include <tt-metalium/experimental/per_core_allocation/buffer.hpp>
#include <tt-metalium/execution/mesh_command_queue.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include <internal/graph_function_abort.hpp>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

using namespace tt::tt_metal;

namespace {

inline bool from_bool_param(const std::string& value) {
    return (
        (value.length() == 4) && ('t' == value[0] || 'T' == value[0]) && ('r' == value[1] || 'R' == value[1]) &&
        ('u' == value[2] || 'U' == value[2]) && ('e' == value[3] || 'E' == value[3]));
}

bool is_graph_processor(const std::shared_ptr<IGraphProcessor>& processor) {
    return dynamic_cast<ttnn::graph::GraphProcessor*>(processor.get()) != nullptr;
}

std::string tensorMemoryLayoutToString(TensorMemoryLayout layout) {
    switch (layout) {
        case TensorMemoryLayout::INTERLEAVED: return "INTERLEAVED";
        case TensorMemoryLayout::HEIGHT_SHARDED: return "HEIGHT_SHARDED";
        case TensorMemoryLayout::WIDTH_SHARDED: return "WIDTH_SHARDED";
        case TensorMemoryLayout::BLOCK_SHARDED: return "BLOCK_SHARDED";
        default: return "UNKNOWN";  // Handle unexpected values
    }
}

nlohmann::json to_json(const ttnn::graph::GraphProcessor::Vertex& data) {
    nlohmann::json j;
    j[ttnn::graph::kCounter] = data.counter;
    j[ttnn::graph::kNodeType] = data.node_type;

    static const std::unordered_set<std::string> integer_params = {
        ttnn::graph::kSize,
        ttnn::graph::kAddress,
        ttnn::graph::kTensorId,
        ttnn::graph::kDeviceId,
        ttnn::graph::kPhysicalDeviceId,
        ttnn::graph::kBufferType,
        ttnn::graph::kPageSize,
        ttnn::graph::kNumCores,
        ttnn::graph::kMaxSizePerBank,
        ttnn::graph::kSubDeviceManagerId,
        ttnn::graph::kSubDeviceId,
        ttnn::graph::kRuntimeId,
        ttnn::graph::kGlobalCallCount,
        ttnn::graph::kCommandQueueId,
        ttnn::graph::kProgramFactoryIndex,
    };
    static const std::unordered_set<std::string> boolean_params = {
        ttnn::graph::kProgramCacheHit,
    };
    nlohmann::json params_json;
    for (const auto& [key, value] : data.params) {
        if (integer_params.contains(key)) {
            params_json[key] = std::stoll(value);
        } else if (boolean_params.contains(key)) {
            params_json[key] = from_bool_param(value);
        } else {
            params_json[key] = value;
        }
    }
    j[ttnn::graph::kParams] = std::move(params_json);

    j[ttnn::graph::kArguments] = data.arguments;
    j[ttnn::graph::kConnections] = data.connections;
    j[ttnn::graph::kInputTensors] = data.input_tensors;
    j[ttnn::graph::kStackingLevel] = data.stacking_level;

    // Include duration_ns for function_end and capture_end nodes
    if ((data.node_type == ttnn::graph::kNodeFunctionEnd || data.node_type == ttnn::graph::kNodeCaptureEnd) &&
        data.duration_ns > 0) {
        j[ttnn::graph::kDurationNs] = data.duration_ns;
    }

    return j;
}

nlohmann::json to_json(const std::vector<ttnn::graph::GraphProcessor::Vertex>& data) {
    nlohmann::json j = nlohmann::json::array();
    for (const auto& item : data) {
        j.push_back(to_json(item));
    }
    return j;
}

uint64_t current_time_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::system_clock::now().time_since_epoch())
        .count();
}

// Get cluster descriptor YAML content
// Note: Only called during report generation (offline), not on hot path
std::string get_cluster_descriptor_content() {
    std::string descriptor_path = ttnn::cluster::serialize_cluster_descriptor();
    if (descriptor_path.empty()) {
        return "";
    }
    std::ifstream file(descriptor_path);
    if (!file.is_open()) {
        return "";
    }
    std::stringstream buffer;
    buffer << file.rdbuf();
    return buffer.str();
}

// Get mesh coordinate mapping from generated/fabric/ directory for the current rank.
// Matches control_plane naming: physical_chip_mesh_coordinate_mapping_<rank+1>_of_<world_size>.yaml
// Note: Only called during report generation (offline), not on hot path
std::string get_mesh_coordinate_mapping_content() {
    const char* tt_metal_home = std::getenv("TT_METAL_HOME");
    if (tt_metal_home == nullptr) {
        log_warning(tt::LogAlways, "TT_METAL_HOME not set, mesh coordinate mapping will be missing from report");
        return "";
    }

    std::filesystem::path fabric_dir = std::filesystem::path(tt_metal_home) / "generated" / "fabric";
    if (!std::filesystem::exists(fabric_dir)) {
        return "";
    }

    const auto& world_ctx = tt::tt_metal::distributed::multihost::DistributedContext::get_current_world();
    const int rank = *world_ctx->rank();
    const int world_size = *world_ctx->size();

    std::filesystem::path mapping_file =
        fabric_dir / ("physical_chip_mesh_coordinate_mapping_" + std::to_string(rank + 1) + "_of_" +
                      std::to_string(world_size) + ".yaml");
    if (world_size == 1 && !std::filesystem::exists(mapping_file)) {
        mapping_file = fabric_dir / "physical_chip_mesh_coordinate_mapping.yaml";
    }
    if (!std::filesystem::exists(mapping_file)) {
        return "";
    }

    std::ifstream file(mapping_file);
    if (!file.is_open()) {
        return "";
    }
    std::stringstream buffer;
    buffer << file.rdbuf();
    return buffer.str();
}

std::vector<tt::tt_metal::distributed::MeshDevice*> raw_pointers(
    const std::vector<std::shared_ptr<tt::tt_metal::distributed::MeshDevice>>& devices) {
    std::vector<tt::tt_metal::distributed::MeshDevice*> pointers;
    pointers.reserve(devices.size());
    for (const auto& device : devices) {
        pointers.push_back(device.get());
    }
    return pointers;
}

// Whether the capture can read this device's allocator. A closed device has none (Device::close resets it), and a mesh
// with no chips on this host reports itself initialized but throws when its allocator is read. This needs the device
// object itself to still exist.
bool has_readable_allocator(const tt::tt_metal::IDevice& device) {
    if (!device.is_initialized()) {
        return false;
    }
    const auto* mesh_device = dynamic_cast<const tt::tt_metal::distributed::MeshDevice*>(&device);
    return mesh_device == nullptr || !mesh_device->is_remote_only();
}

}  // namespace

namespace ttnn::graph {

std::atomic<bool> GraphProcessor::capture_detailed_buffer_tracing_{false};
thread_local std::optional<GraphProcessor::PendingProgramFactory> GraphProcessor::pending_program_factory_;

void GraphProcessor::enable_detailed_buffer_tracing() { capture_detailed_buffer_tracing_ = true; }

void GraphProcessor::disable_detailed_buffer_tracing() { capture_detailed_buffer_tracing_ = false; }

bool GraphProcessor::is_detailed_buffer_tracing_enabled() { return capture_detailed_buffer_tracing_; }

bool GraphProcessor::has_active_instance() {
    const auto& processors = tt::tt_metal::GraphTracker::instance().get_processors();
    return std::any_of(processors.begin(), processors.end(), is_graph_processor);
}

void GraphProcessor::set_pending_program_factory(std::string type, std::size_t index, bool cache_hit) {
    if (!has_active_instance()) {
        return;
    }
    pending_program_factory_ = PendingProgramFactory{std::move(type), index, cache_hit};
}

GraphProcessor::GraphProcessor(RunMode mode) : run_mode(mode) { GraphProcessor::begin_capture(mode); }

void GraphProcessor::track_device(const tt::tt_metal::IDevice* device) {
    if (device == nullptr) {
        return;
    }
    auto device_id = device->id();
    if (captured_device_info.contains(device_id)) {
        return;  // Already captured
    }
    // A program can be freed during the capture after its device closed (by Python's garbage collector, say), and its
    // circular-buffer deallocation reaches here with that device. Such a device isn't recorded, so nodes can name a
    // device_id with no entry in the report's devices. A device whose object was already destroyed can't be detected.
    if (!has_readable_allocator(*device)) {
        return;
    }

    // Capture device info now - the device may not be available when report is generated
    const auto& allocator = device->allocator();
    auto compute_grid = device->compute_with_storage_grid_size();
    auto logical_grid = device->logical_grid_size();

    size_t num_x_compute_cores = compute_grid.x;
    size_t num_y_compute_cores = compute_grid.y;
    size_t num_compute_cores = num_x_compute_cores * num_y_compute_cores;
    size_t worker_l1_size = allocator->get_worker_l1_size();
    size_t l1_num_banks = allocator->get_num_banks(tt::tt_metal::BufferType::L1);
    size_t l1_bank_size = allocator->get_bank_size(tt::tt_metal::BufferType::L1);

    nlohmann::json info;
    info[kDeviceId] = device_id;
    info[kDeviceNumYCores] = logical_grid.y;
    info[kDeviceNumXCores] = logical_grid.x;
    info[kDeviceNumYComputeCores] = num_y_compute_cores;
    info[kDeviceNumXComputeCores] = num_x_compute_cores;
    info[kDeviceWorkerL1Size] = worker_l1_size;
    info[kDeviceL1NumBanks] = l1_num_banks;
    info[kDeviceL1BankSize] = l1_bank_size;
    info[kDeviceAddressAtFirstL1Bank] = allocator->get_bank_offset(tt::tt_metal::BufferType::L1, 0);
    info[kDeviceAddressAtFirstL1CbBuffer] = allocator->get_base_allocator_addr(tt::tt_metal::HalMemType::L1);
    info[kDeviceNumBanksPerStorageCore] = l1_bank_size > 0 ? worker_l1_size / l1_bank_size : 0;
    info[kDeviceNumComputeCores] = num_compute_cores;
    info[kDeviceNumStorageCores] = 0;
    info[kDeviceTotalL1Memory] = num_compute_cores * worker_l1_size;
    info[kDeviceTotalL1ForTensors] = 0;  // Not computed in original implementation
    info[kDeviceTotalL1ForInterleavedBuffers] = num_compute_cores * l1_bank_size;
    info[kDeviceTotalL1ForShardedBuffers] = num_compute_cores * l1_bank_size;
    info[kDeviceCbLimit] = worker_l1_size - allocator->get_base_allocator_addr(tt::tt_metal::HalMemType::L1);

    // Extra useful info
    info["arch"] = enchantum::to_string(device->arch());
    info["num_dram_channels"] = device->num_dram_channels();
    info["dram_size_per_channel"] = device->dram_size_per_channel();

    captured_device_info[device_id] = std::move(info);

    // Keep a weak handle to a mesh device for reading buffer pages: it can be closed and destroyed before the capture
    // ends.
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
    auto* mesh_device = const_cast<tt::tt_metal::distributed::MeshDevice*>(
        dynamic_cast<const tt::tt_metal::distributed::MeshDevice*>(device));
    if (mesh_device != nullptr) {
        captured_mesh_devices.push_back(mesh_device->weak_from_this());
    }
}

std::vector<std::shared_ptr<tt::tt_metal::distributed::MeshDevice>> GraphProcessor::readable_captured_mesh_devices()
    const {
    // A device can be closed or destroyed before the capture ends, as when the report fixture's capture wraps a test
    // that opens and closes its own device. Reading it then throws, in the middle of a deallocation if that is what is
    // being tracked.
    std::vector<std::shared_ptr<tt::tt_metal::distributed::MeshDevice>> devices;
    for (const auto& weak_device : captured_mesh_devices) {
        auto device = weak_device.lock();
        if (device != nullptr && has_readable_allocator(*device)) {
            devices.push_back(std::move(device));
        }
    }
    return devices;
}

void GraphProcessor::track_allocate(const tt::tt_metal::Buffer* buffer) {
    const std::lock_guard<std::mutex> lock(mutex);

    // Track the device for later device info collection
    track_device(buffer->device());

    node_id buffer_node_id = add_buffer(buffer);

    node_id counter = graph.size();
    int stacking_level = static_cast<int>(current_op_id.size()) - 1;

    uint32_t max_size_per_bank = buffer->aligned_size_per_bank();

    std::unordered_map<std::string, std::string> params = {
        {kSize, std::to_string(buffer->size())},
        {kAddress, std::to_string(buffer->address())},
        {kType, buffer->is_dram() ? "DRAM" : "L1"},
        {kBufferType, std::to_string(static_cast<int>(buffer->buffer_type()))},
        {kLayout, tensorMemoryLayoutToString(buffer->buffer_layout())},
        {kPageSize, std::to_string(buffer->page_size())},
        {kNumCores, std::to_string(buffer->num_cores().value_or(0))},  // use 0 for interleaved
        {kDeviceId, std::to_string(buffer->device()->id())},
        {kMaxSizePerBank, std::to_string(max_size_per_bank)}};
    {
        graph.push_back(Vertex{
            .counter = counter,
            .node_type = kNodeBufferAllocate,
            .params = std::move(params),
            .connections = {buffer_node_id},
            .stacking_level = stacking_level});
        graph[current_op_id.top()].connections.push_back(counter);
    }

    // Capture buffer pages for this address on every allocation.
    // The same address may be re-allocated with a different page configuration
    // (e.g. fold at ps=448 then max_pool2d at ps=128).  Each allocation is
    // recorded with its graph counter so the importer can pick the right version.
    uint64_t addr = buffer->address();
    const auto readable_devices = capture_detailed_buffer_tracing_ ? readable_captured_mesh_devices()
                                                                   : decltype(readable_captured_mesh_devices()){};
    if (!readable_devices.empty()) {
        auto all_pages = ttnn::reports::get_buffer_pages(raw_pointers(readable_devices));
        std::vector<ttnn::reports::BufferPageInfo> pages_for_addr;
        for (const auto& page : all_pages) {
            if (page.address == addr) {
                pages_for_addr.push_back(page);
            }
        }
        if (!pages_for_addr.empty()) {
            buffer_pages_by_address_[addr].emplace_back(counter, std::move(pages_for_addr));
        }
    }
}

void GraphProcessor::track_deallocate(tt::tt_metal::Buffer* buffer) {
    const std::lock_guard<std::mutex> lock(mutex);

    // Track the device for later device info collection
    track_device(buffer->device());

    node_id buffer_node_id = add_buffer(buffer);
    node_id counter = graph.size();
    int stacking_level = static_cast<int>(current_op_id.size()) - 1;
    std::unordered_map<std::string, std::string> params = {
        {kSize, std::to_string(buffer->size())},
        {kAddress, std::to_string(buffer->address())},
        {kType, buffer->is_dram() ? "DRAM" : "L1"},
        {kBufferType, std::to_string(static_cast<int>(buffer->buffer_type()))},
        {kLayout, tensorMemoryLayoutToString(buffer->buffer_layout())},
        {kPageSize, std::to_string(buffer->page_size())},
        {kNumCores, std::to_string(buffer->num_cores().value_or(0))},  // use 0 for interleaved
        {kDeviceId, std::to_string(buffer->device()->id())},
        {kMaxSizePerBank, std::to_string(buffer->aligned_size_per_bank())}};
    {
        graph.push_back(Vertex{
            .counter = counter,
            .node_type = kNodeBufferDeallocate,
            .params = std::move(params),
            .connections = {buffer_node_id},
            .stacking_level = stacking_level});
        graph[current_op_id.top()].connections.push_back(counter);
    }
}

void GraphProcessor::track_allocate_cb(
    const tt::tt_metal::CoreRangeSet& core_range_set,
    uint64_t addr,
    uint64_t size,
    bool is_globally_allocated,
    const tt::tt_metal::IDevice* device) {
    TT_ASSERT(device);
    const std::lock_guard<std::mutex> lock(mutex);

    // Track the device for later device info collection
    track_device(device);

    std::unordered_map<std::string, std::string> params = {
        {kSize, std::to_string(size)},
        {kAddress, std::to_string(addr)},
        {kCoreRangeSet, core_range_set.str()},
        {kGloballyAllocated, std::to_string(is_globally_allocated)},
        {kDeviceId, std::to_string(device->id())}};
    node_id counter = graph.size();
    int stacking_level = static_cast<int>(current_op_id.size()) - 1;
    {
        graph.push_back(Vertex{
            .counter = counter,
            .node_type = kNodeCBAllocate,
            .params = std::move(params),
            .connections = {},
            .stacking_level = stacking_level});
        graph[current_op_id.top()].connections.push_back(counter);
    }
}

void GraphProcessor::track_allocate_dataflow_buffer(
    const tt::tt_metal::CoreRangeSet& core_range_set,
    uint64_t addr,
    uint64_t size,
    bool borrows_memory,
    const tt::tt_metal::IDevice* device) {
    TT_ASSERT(device);
    const std::lock_guard<std::mutex> lock(mutex);

    track_device(device);

    std::unordered_map<std::string, std::string> params = {
        {kSize, std::to_string(size)},
        {kAddress, std::to_string(addr)},
        {kCoreRangeSet, core_range_set.str()},
        {kBorrowsMemory, std::to_string(borrows_memory)},
        {kDeviceId, std::to_string(device->id())}};
    node_id counter = graph.size();
    int stacking_level = static_cast<int>(current_op_id.size()) - 1;
    {
        graph.push_back(Vertex{
            .counter = counter,
            .node_type = kNodeDataflowBufferAllocate,
            .params = std::move(params),
            .connections = {},
            .stacking_level = stacking_level});
        graph[current_op_id.top()].connections.push_back(counter);
    }
}

void GraphProcessor::track_allocate_scratchpad(
    const tt::tt_metal::CoreRangeSet& core_range_set,
    uint64_t addr,
    uint64_t size,
    const tt::tt_metal::IDevice* device) {
    TT_ASSERT(device);
    const std::lock_guard<std::mutex> lock(mutex);

    track_device(device);

    std::unordered_map<std::string, std::string> params = {
        {kSize, std::to_string(size)},
        {kAddress, std::to_string(addr)},
        {kCoreRangeSet, core_range_set.str()},
        {kDeviceId, std::to_string(device->id())}};
    node_id counter = graph.size();
    int stacking_level = static_cast<int>(current_op_id.size()) - 1;
    {
        graph.push_back(Vertex{
            .counter = counter,
            .node_type = kNodeScratchpadAllocate,
            .params = std::move(params),
            .connections = {},
            .stacking_level = stacking_level});
        graph[current_op_id.top()].connections.push_back(counter);
    }
}

void GraphProcessor::track_deallocate_cb(const tt::tt_metal::IDevice* device) {
    TT_ASSERT(device);
    const std::lock_guard<std::mutex> lock(mutex);

    // Track the device for later device info collection
    track_device(device);

    node_id counter = graph.size();
    int stacking_level = static_cast<int>(current_op_id.size()) - 1;
    {
        graph.push_back(Vertex{
            .counter = counter,
            .node_type = kNodeCBDeallocateAll,
            .params = {{kDeviceId, std::to_string(device->id())}},
            .connections = {current_op_id.top()},
            .stacking_level = stacking_level});
        graph[current_op_id.top()].connections.push_back(counter);
    }
}

void GraphProcessor::track_program(tt::tt_metal::Program* program, const tt::tt_metal::IDevice* device) {
    TT_ASSERT(device);

    // All previous CBs are deallocated before a new program run
    track_deallocate_cb(device);

    if (run_mode == RunMode::NORMAL) {
        // we will track real buffer allocations during program run
        return;
    }

    for (const auto& cb : program->circular_buffers()) {
        track_allocate_cb(cb->core_ranges(), 0, cb->size(), cb->globally_allocated(), device);
    }
}

namespace {
nlohmann::json core_range_set_to_json(const tt::tt_metal::CoreRangeSet& core_range_set) {
    nlohmann::json ranges = nlohmann::json::array();
    for (const auto& range : core_range_set.ranges()) {
        ranges.push_back(
            {{"start", {{"x", range.start_coord.x}, {"y", range.start_coord.y}}},
             {"end", {{"x", range.end_coord.x}, {"y", range.end_coord.y}}}});
    }
    return ranges;
}
}  // namespace

bool GraphProcessor::needs_sub_device_manager_snapshot(uint32_t device_id, uint64_t sub_device_manager_id) {
    const std::lock_guard<std::mutex> lock(mutex);
    return !current_op_id.empty() && !captured_sub_device_managers.contains({device_id, sub_device_manager_id});
}

void GraphProcessor::track_sub_device_manager(
    uint32_t device_id, uint64_t sub_device_manager_id, const std::vector<SubDeviceTopology>& sub_devices) {
    const std::lock_guard<std::mutex> lock(mutex);
    if (current_op_id.empty()) {
        return;
    }
    // Re-checked under the lock so the caller's needs_...() probe stays advisory.
    if (!captured_sub_device_managers.emplace(device_id, sub_device_manager_id).second) {
        return;
    }

    nlohmann::json sub_devices_json = nlohmann::json::array();
    for (const auto& sub_device : sub_devices) {
        sub_devices_json.push_back(
            {{kSubDeviceId, sub_device.sub_device_id},
             {kWorkerCoreRanges, core_range_set_to_json(sub_device.worker_core_ranges)}});
    }

    const node_id counter = graph.size();
    graph.push_back(Vertex{
        .counter = counter,
        .node_type = kNodeSubDeviceManager,
        .params =
            {
                {kDeviceId, std::to_string(device_id)},
                {kSubDeviceManagerId, std::to_string(sub_device_manager_id)},
                {kSubDevices, sub_devices_json.dump()},
            },
        .connections = {},
        .stacking_level = static_cast<int>(current_op_id.size()) - 1});
    graph[current_op_id.top()].connections.push_back(counter);
}

bool GraphProcessor::should_warn_unresolved_placement() {
    const std::lock_guard<std::mutex> lock(mutex);
    return !std::exchange(warned_unresolved_placement, true);
}

void GraphProcessor::track_program_execution(const ProgramExecutionPlacement& placement) {
    const std::lock_guard<std::mutex> lock(mutex);
    if (current_op_id.empty()) {
        return;
    }

    std::unordered_map<std::string, std::string> params{
        {kDeviceId, std::to_string(placement.device_id)},
        {kPhysicalDeviceId, std::to_string(placement.physical_device_id)},
        {kSubDeviceManagerId, std::to_string(placement.sub_device_manager_id)},
        {kRuntimeId, std::to_string(placement.runtime_id)},
        {kGlobalCallCount, std::to_string(placement.global_call_count)},
        {kCommandQueueId, std::to_string(placement.command_queue_id)},
    };
    // Omitted rather than defaulted when the placement is unknown, so a consumer cannot mistake a
    // failed resolution for a genuine placement on sub-device 0.
    if (placement.sub_device_id.has_value()) {
        params[kSubDeviceId] = std::to_string(*placement.sub_device_id);
        params[kWorkerCoreRanges] = core_range_set_to_json(placement.worker_core_ranges).dump();
    }

    const node_id counter = graph.size();
    graph.push_back(Vertex{
        .counter = counter,
        .node_type = kNodeProgramExecution,
        .params = std::move(params),
        // Leaf node: the parent op links to it, it links to nothing. Pointing back at the parent
        // would round-trip into the report's `edges` table as an op <-> execution cycle.
        .connections = {},
        .stacking_level = static_cast<int>(current_op_id.size()) - 1});
    graph[current_op_id.top()].connections.push_back(counter);
}

namespace {
// Stands in for the worker cores of a program capture could not place.
const tt::tt_metal::CoreRangeSet kNoWorkerCores{};

// The sub-device a program occupies, or why capture could not tell.
struct ProgramPlacement {
    std::optional<tt::tt_metal::SubDeviceId> sub_device_id;
    // Set only when sub_device_id is empty: a short, stable phrase for the one-shot diagnostic.
    std::string_view unresolved_reason;
};

// True when the program runs kernels on a core type this resolver cannot place.
//
// KernelMeta is the only public view of a program's core types, and it carries no core ranges, so
// non-Tensix work can be detected but not intersected against a sub-device. Called only on the
// failure path, where it turns "we found nothing" into a reason worth printing.
bool has_non_tensix_kernels(const tt::tt_metal::Program& program, tt::tt_metal::distributed::MeshDevice& mesh_device) {
    for (const auto& kernel : tt::tt_metal::experimental::collect_kernel_meta(program, mesh_device)) {
        if (kernel.programmable_core_type != tt::tt_metal::HalProgrammableCoreType::TENSIX) {
            return true;
        }
    }
    return false;
}

// Places a program on a sub-device using only the public Metalium surface.
//
// detail::ProgramImpl::determine_sub_device_ids is the authority for this, but it lives in a
// private header that TTNN cannot include: tt_metal exports only api/, so pulling in
// program_impl.hpp drags llrt/hal.hpp and the rest of Metalium's private include roots with it.
// Rather than widen that boundary for a reporting feature, capture re-derives the answer and is
// explicit about the cases it cannot.
//
// ProgramImpl intersects kernel-group core ranges, which are private; circular buffers are the
// public proxy for the same compute cores. Dispatch has already enforced that every core of the
// program belongs to one sub-device by the time capture runs, so a single Tensix match settles the
// whole program -- including any eth cores it also uses.
//
// Two cases resolve to nothing, and both report it rather than guessing:
//   * A program with no circular buffers on any sub-device's Tensix cores -- an eth-only program,
//     most likely a CCL op.
//   * A program whose circular buffers straddle sub-devices, which contradicts the dispatch
//     invariant and so means the proxy has diverged from kernel groups.
//
// The caller records the execution either way; only the placement is dropped.
ProgramPlacement resolve_program_placement(
    const tt::tt_metal::Program& program,
    const std::vector<tt::tt_metal::CoreRangeSet>& tensix_cores_by_sub_device,
    tt::tt_metal::distributed::MeshDevice& mesh_device) {
    // circular_buffers() returns by value, so it is built once rather than per sub-device.
    const auto circular_buffers = program.circular_buffers();
    std::optional<tt::tt_metal::SubDeviceId> match;
    for (uint32_t index = 0; index < tensix_cores_by_sub_device.size(); ++index) {
        const auto& sub_device_cores = tensix_cores_by_sub_device[index];
        for (const auto& circular_buffer : circular_buffers) {
            if (sub_device_cores.intersection(circular_buffer->core_ranges()).empty()) {
                continue;
            }
            if (match.has_value()) {
                return {std::nullopt, "its circular buffers straddle more than one sub-device"};
            }
            match = tt::tt_metal::SubDeviceId{static_cast<uint8_t>(index)};
            break;
        }
    }
    if (match.has_value()) {
        return {match, {}};
    }
    return {
        std::nullopt,
        has_non_tensix_kernels(program, mesh_device) ? "it runs only on non-Tensix cores"
                                                     : "it allocates no circular buffers to match against"};
}
}  // namespace

void track_mesh_workload_execution(
    tt::tt_metal::distributed::MeshWorkload& workload,
    tt::tt_metal::distributed::MeshDevice* mesh_device,
    uint64_t runtime_id) {
    auto& tracker = tt::tt_metal::GraphTracker::instance();
    if (!tracker.is_enabled()) {
        return;
    }

    // Resolve the capture stack first so the per-program work below is skipped when the only
    // processors on this thread are background ones (e.g. ShmTrackingProcessor).
    std::vector<GraphProcessor*> processors;
    for (const auto& processor : tracker.get_processors()) {
        if (auto* graph_processor = dynamic_cast<GraphProcessor*>(processor.get())) {
            processors.push_back(graph_processor);
        }
    }
    if (processors.empty()) {
        return;
    }

    const auto manager_id = *mesh_device->get_active_sub_device_manager_id();
    // The thread's selected queue id is recorded directly; no queue lookup is needed (and a NO_DISPATCH capture must
    // work even if the selected id does not exist on this device).
    const auto command_queue_id = ttnn::core::get_current_command_queue_id_for_thread().get();
    const auto mesh_device_id = static_cast<uint32_t>(mesh_device->id());
    const bool default_manager =
        mesh_device->get_active_sub_device_manager_id() == mesh_device->get_default_sub_device_manager_id();

    // Each worker_cores() call builds a CoreRangeSet, so gather them once and share them between
    // the manager snapshot and the per-program placement below.
    const auto num_sub_devices = mesh_device->num_sub_devices();
    std::vector<tt::tt_metal::CoreRangeSet> tensix_cores_by_sub_device;
    tensix_cores_by_sub_device.reserve(num_sub_devices);
    for (uint32_t index = 0; index < num_sub_devices; ++index) {
        tensix_cores_by_sub_device.push_back(mesh_device->worker_cores(
            tt::tt_metal::HalProgrammableCoreType::TENSIX, tt::tt_metal::SubDeviceId{static_cast<uint8_t>(index)}));
    }

    // Snapshot the active manager's whole partition the first time a capture sees it. Deriving
    // topology from executions alone would omit any sub-device that never ran an operation, and
    // the partition is only readable while the manager is loaded.
    std::vector<GraphProcessor*> awaiting_snapshot;
    for (auto* processor : processors) {
        if (processor->needs_sub_device_manager_snapshot(mesh_device_id, manager_id)) {
            awaiting_snapshot.push_back(processor);
        }
    }
    if (!awaiting_snapshot.empty()) {
        std::vector<SubDeviceTopology> sub_devices;
        sub_devices.reserve(num_sub_devices);
        for (uint32_t index = 0; index < num_sub_devices; ++index) {
            sub_devices.push_back(SubDeviceTopology{
                .sub_device_id = static_cast<uint8_t>(index), .worker_core_ranges = tensix_cores_by_sub_device[index]});
        }
        for (auto* processor : awaiting_snapshot) {
            processor->track_sub_device_manager(mesh_device_id, manager_id, sub_devices);
        }
    }

    for (const auto& [coordinate_range, program] : workload.get_programs()) {
        // The default manager makes the whole grid one sub-device, so the answer is 0 with no
        // program inspection at all. This is both the common case and the one ProgramImpl itself
        // short-circuits, which keeps the proxy in resolve_program_placement off the path that
        // almost every capture takes.
        ProgramPlacement placement = default_manager
                                         ? ProgramPlacement{tt::tt_metal::SubDeviceId{0}, {}}
                                         : resolve_program_placement(program, tensix_cores_by_sub_device, *mesh_device);

        if (!placement.sub_device_id.has_value()) {
            // Once per capture: on a whole-model capture an unplaceable op recurs every iteration,
            // and the second line onwards says nothing the first did not.
            for (auto* processor : processors) {
                if (processor->should_warn_unresolved_placement()) {
                    log_warning(
                        tt::LogAlways,
                        "Graph capture recorded a program execution without a sub-device placement because {}. "
                        "Further occurrences in this capture are not logged.",
                        placement.unresolved_reason);
                    break;
                }
            }
        }

        std::optional<uint8_t> sub_device_id_value;
        if (placement.sub_device_id.has_value()) {
            // optional<SubDeviceId> -> SubDeviceId -> its underlying uint8_t.
            sub_device_id_value = *placement.sub_device_id.value();
        }
        const auto& worker_core_ranges =
            sub_device_id_value.has_value() ? tensix_cores_by_sub_device[*sub_device_id_value] : kNoWorkerCores;

        for (const auto* physical_device : mesh_device->get_view().get_devices(coordinate_range)) {
            const ProgramExecutionPlacement execution{
                .device_id = mesh_device_id,
                .physical_device_id = static_cast<uint32_t>(physical_device->id()),
                .sub_device_manager_id = manager_id,
                .sub_device_id = sub_device_id_value,
                .worker_core_ranges = worker_core_ranges,
                .runtime_id = runtime_id,
                .global_call_count = tt::tt_metal::detail::EncodePerDeviceProgramID(
                    static_cast<uint32_t>(runtime_id), physical_device->id(), false),
                .command_queue_id = command_queue_id,
            };
            for (auto* processor : processors) {
                processor->track_program_execution(execution);
            }
        }
    }
}

template <typename T>
using ProcessFunc = void (GraphProcessor::*)(const T&);

template <typename T, ProcessFunc<T> Process>
static void process(GraphProcessor& self, const std::any& any_val) {
    (self.*Process)(std::any_cast<std::reference_wrapper<T>>(any_val).get());
}

template <typename T, ProcessFunc<T> Process>
consteval std::pair<const std::type_info&, void (*)(GraphProcessor&, const std::any&)> make_process() {
    return {typeid(std::reference_wrapper<T>), &process<T, Process>};
}

void GraphProcessor::track_function_start(
    std::string_view function_name, std::span<tt::tt_metal::TrackedArgument> input_parameters) {
    static constexpr std::array begin_function_any_map = {
        make_process<std::vector<Tensor>, &GraphProcessor::begin_function_process>(),
        make_process<std::vector<std::optional<Tensor>>, &GraphProcessor::begin_function_process>(),
        make_process<std::vector<std::optional<const Tensor>>, &GraphProcessor::begin_function_process>(),
        make_process<std::vector<std::reference_wrapper<const Tensor>>, &GraphProcessor::begin_function_process>(),
        make_process<Tensor, &GraphProcessor::begin_function_process>(),
        make_process<const Tensor, &GraphProcessor::begin_function_process>(),
        make_process<std::optional<Tensor>, &GraphProcessor::begin_function_process>(),
        make_process<const std::optional<Tensor>, &GraphProcessor::begin_function_process>(),
        make_process<std::optional<const Tensor>, &GraphProcessor::begin_function_process>(),
    };

    // Record start time BEFORE acquiring lock to minimize overhead in timing measurement
    auto start_time = std::chrono::steady_clock::now();

    const std::lock_guard<std::mutex> lock(mutex);
    log_debug(tt::LogAlways, "Begin op: {}", function_name);

    // Push start time onto stack for duration calculation
    function_start_times.push(start_time);

    // Clear the input tensor list for this new operation
    current_input_tensors.clear();

    std::unordered_map<std::string, std::string> params = {
        {kInputs, std::to_string(input_parameters.size())},
        {kName, std::string(function_name)},
    };

    std::vector<std::string> serialized_arguments;
    serialized_arguments.reserve(input_parameters.size());
    for (const auto& arg : input_parameters) {
        auto str = arg.to_string_fn(arg.value);
        boost::algorithm::replace_all(str, "__1::", "");
        serialized_arguments.push_back(std::move(str));
    }

    node_id counter = graph.size();
    // Track stacking level: current stack depth (before pushing this operation)
    int stacking_level = static_cast<int>(current_op_id.size());

    {
        graph.push_back(Vertex{
            .counter = counter,
            .node_type = kNodeFunctionStart,
            .params = std::move(params),
            .arguments = serialized_arguments,
            .connections = {/*current_op_id.top()*/},
            .input_tensors = {},
            .stacking_level = stacking_level,
            .duration_ns = 0});
        if (last_finished_op_id != -1) {
            graph[last_finished_op_id].connections.push_back(counter);
            last_finished_op_id = -1;
        }
        graph[current_op_id.top()].connections.push_back(counter);
        current_op_id.push(counter);
    }

    for (const auto& tracked_arg : input_parameters) {
        const auto* const it =
            std::ranges::find(begin_function_any_map, tracked_arg.value.type(), [](const auto& pair) -> const auto& {
                return pair.first;
            });

        if (it != begin_function_any_map.end()) {
            it->second(*this, tracked_arg.value);
        } else {
            log_debug(tt::LogAlways, "input any type name ignored: {}", tracked_arg.value.type().name());
        }
    }

    // Populate the input_tensors field of the function_start vertex
    graph[counter].input_tensors = current_input_tensors;
}

node_id GraphProcessor::track_function_end_impl() {
    // Calculate duration - get end time first for accuracy
    uint64_t duration_ns = 0;
    if (!function_start_times.empty()) {
        auto end_time = std::chrono::steady_clock::now();
        auto start_time = function_start_times.top();
        function_start_times.pop();
        duration_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(end_time - start_time).count();
    }

    auto name = graph[current_op_id.top()].params[kName];
    log_debug(tt::LogAlways, "End op: {} (duration: {} ns)", name, duration_ns);

    node_id function_start_id = current_op_id.top();
    int stacking_level = graph[function_start_id].stacking_level;

    node_id counter = graph.size();
    {
        graph.push_back(Vertex{
            .counter = counter,
            .node_type = kNodeFunctionEnd,
            .params = {{kName, name}},
            .connections = {},
            .stacking_level = stacking_level,
            .duration_ns = duration_ns});
        graph[current_op_id.top()].connections.push_back(counter);
    }
    last_finished_op_id = counter;

    if (pending_program_factory_) {
        auto& params = graph[function_start_id].params;
        params[kProgramFactoryType] = pending_program_factory_->type;
        params[kProgramFactoryIndex] = std::to_string(pending_program_factory_->index);
        params[kProgramCacheHit] = pending_program_factory_->cache_hit ? "true" : "false";
        const auto& processors = tt::tt_metal::GraphTracker::instance().get_processors();
        // Reset after the last GraphProcessor copies.
        const auto it = std::find_if(processors.rbegin(), processors.rend(), is_graph_processor);
        if (it == processors.rend() || it->get() == this) {
            pending_program_factory_.reset();
        }
    }

    // Snapshot live buffer state after each top-level operation completes.
    // Only collected when detailed buffer tracing is enabled (report/visualization path)
    // to avoid the overhead of iterating all allocated buffers on every operation.
    if (stacking_level == 1 && capture_detailed_buffer_tracing_) {
        const auto readable_devices = readable_captured_mesh_devices();
        if (!readable_devices.empty()) {
            per_op_buffers_[function_start_id] = ttnn::reports::get_buffers(raw_pointers(readable_devices));
        }
    }

    return counter;
}

void GraphProcessor::track_function_end() {
    const std::lock_guard<std::mutex> lock(mutex);
    if (!has_open_function()) {
        // An end with no matching start, e.g. a capture that began inside an already-open scope.
        // Honouring it would pop the capture_start sentinel and leave every later end reading off
        // an empty stack.
        log_debug(tt::LogAlways, "Ignoring function_end with no open function_start");
        return;
    }
    this->track_function_end_impl();
    current_op_id.pop();
}

void GraphProcessor::abort_open_function_impl(std::string_view reason) {
    // The scope is closed like any other so the trace stays balanced and later operations keep
    // their real nesting; the marker is what tells the two apart downstream. There is no output
    // to record: the operation never produced one.
    const node_id end_id = this->track_function_end_impl();
    graph[end_id].params[kAborted] = "true";
    if (!reason.empty()) {
        graph[end_id].params[kAbortReason] = std::string(reason);
    }
    current_op_id.pop();
}

void GraphProcessor::track_function_end(const std::any& output_tensors) {
    if (const auto* abort = std::any_cast<internal::GraphFunctionAbort>(&output_tensors)) {
        const std::lock_guard<std::mutex> lock(mutex);
        if (abort->unwind_all) {
            // Innermost first, so the scopes are closed in the order they would have been on the
            // way out of the operation that abandoned them.
            while (has_open_function()) {
                log_debug(tt::LogAlways, "Unwinding abandoned op: {}", graph[current_op_id.top()].params[kName]);
                this->abort_open_function_impl(abort->reason);
            }
            return;
        }
        if (!has_open_function()) {
            log_debug(tt::LogAlways, "Ignoring function_abort with no open function_start");
            return;
        }
        this->abort_open_function_impl(abort->reason);
        return;
    }

    static constexpr std::array end_function_any_map{
        make_process<std::vector<Tensor>, &GraphProcessor::end_function_process>(),
        make_process<std::vector<std::optional<Tensor>>, &GraphProcessor::end_function_process>(),
        make_process<std::vector<std::optional<const Tensor>>, &GraphProcessor::end_function_process>(),
        make_process<Tensor, &GraphProcessor::end_function_process>(),
    };

    const std::lock_guard<std::mutex> lock(mutex);
    if (!has_open_function()) {
        log_debug(tt::LogAlways, "Ignoring function_end with no open function_start");
        return;
    }
    this->track_function_end_impl();

    const auto* const it = std::ranges::find(
        end_function_any_map, output_tensors.type(), [](const auto& pair) -> const auto& { return pair.first; });

    if (it != end_function_any_map.end()) {
        it->second(*this, output_tensors);
    } else {
        log_debug(tt::LogAlways, "output any type name ignored: {}", output_tensors.type().name());
    }
    current_op_id.pop();
}

node_id GraphProcessor::add_tensor(const Tensor& t) {
    // Set only if the tensor's MeshBuffer owns its allocation.
    const tt::tt_metal::distributed::MeshBuffer* buffer = nullptr;
    // A lockstep allocation has one address on the whole MeshDevice. A per-node one is placed by each device.
    bool lockstep = false;
    // A device Buffer of the tensor local to this host. Its allocation is the one recorded for a per-node tensor.
    const tt::tt_metal::Buffer* local_device_buffer = nullptr;
    nlohmann::json device_tensors_json = nlohmann::json::array();
    if (is_device_tensor(t) && t.is_allocated()) {
        const auto& mesh_buffer = t.mesh_buffer();
        // `t.buffer()` returns a reference buffer allocated on first device in a mesh.
        // It has an ID different from the allocation's, which was captured when the allocation was made.
        // To deduplicate an entry for this buffer, use the allocation's ID.
        if (mesh_buffer.unique_id().has_value()) {
            buffer = &mesh_buffer;
            lockstep = !tt::tt_metal::experimental::per_core_allocation::is_per_core_allocation(
                mesh_buffer.device_local_config().sharding_args);
        }

        // For multi-device tensors, capture per-device addresses and mesh device IDs.
        // In multi-host (SPMD) runs the tensor's coords span the full global mesh, but this
        // process only owns a local subset of the chips. MeshBuffer::get_device_buffer(coord)
        // dereferences a MaybeRemote and throws "Attempted to access remote device..." for a
        // coord owned by another host, so skip non-local coords. Each rank records only its
        // local shards.
        auto* const tensor_mesh_device = mesh_buffer.device();
        for (const auto& coord : t.device_storage().get_coords()) {
            if (tensor_mesh_device != nullptr && !tensor_mesh_device->is_local(coord)) {
                continue;
            }
            auto* device_buffer = mesh_buffer.get_device_buffer(coord);
            if (device_buffer != nullptr) {
                if (local_device_buffer == nullptr) {
                    local_device_buffer = device_buffer;
                }
                device_tensors_json.push_back(
                    {{"device_id", device_buffer->device()->id()},
                     {kMeshDeviceId, lockstep ? buffer->device()->id() : device_buffer->device()->id()},
                     {"address", device_buffer->address()}});
            }
        }
    }

    node_id tensor_counter = graph.size();
    auto shape = t.logical_shape();

    std::unordered_map<std::string, std::string> params = {
        {kShape, fmt::format("{}", shape)},
        {kTensorId, fmt::format("{}", t.tensor_id)},
        {kDtype, fmt::format("{}", t.dtype())},
        {kLayout, fmt::format("{}", t.layout())},
        {kSize, std::to_string(t.logical_volume() * t.element_size())},
    };

    switch (t.storage_type()) {
        case StorageType::HOST: params[kStorageType] = "HOST"; break;
        case StorageType::DEVICE: params[kStorageType] = "DEVICE"; break;
    }

    // A device tensor can lack a backing buffer (deallocated, or a non-owned MeshBuffer), but its spec still
    // declares where it lives. Record that, so a missing buffer type only ever means a host tensor.
    if (t.storage_type() == StorageType::DEVICE) {
        params[kMemoryConfig] = fmt::format("{}", t.memory_config());
        const auto buffer_type =
            buffer != nullptr ? buffer->device_local_config().buffer_type : t.memory_config().buffer_type();
        params[kBufferType] = std::to_string(static_cast<int>(buffer_type));
    }

    // Add buffer-related info (primary device for single-device tensors)
    if (lockstep) {
        params[kDeviceId] = std::to_string(buffer->device()->id());
        params[kAddress] = std::to_string(buffer->address());
    }

    if (!device_tensors_json.empty()) {
        params[kDeviceTensors] = device_tensors_json.dump();
    }

    int stacking_level = static_cast<int>(current_op_id.size()) - 1;
    graph.push_back(Vertex{
        .counter = tensor_counter,
        .node_type = kNodeTensor,
        .params = std::move(params),
        .connections = {},
        .stacking_level = stacking_level});

    if (buffer == nullptr) {
        switch (t.storage_type()) {
            case StorageType::DEVICE:
                log_debug(tt::LogAlways, "Tensor does not have buffer (on device but deallocated)");
                break;
            case StorageType::HOST: log_debug(tt::LogAlways, "Tensor does not have buffer (on host)"); break;
        }
    } else if (lockstep) {
        node_id buffer_node_id = add_buffer(*buffer);
        graph[buffer_node_id].connections.push_back(tensor_counter);
    } else if (local_device_buffer != nullptr) {
        // Each device Buffer of a per-node allocation shares the MeshBuffer's ID, and the allocation events carry the
        // device's own ID. A host without a device Buffer of the tensor recorded no allocation for it.
        node_id buffer_node_id = add_buffer(local_device_buffer);
        graph[buffer_node_id].connections.push_back(tensor_counter);
    }

    return tensor_counter;
}

node_id GraphProcessor::add_buffer(const tt::tt_metal::Buffer* buffer) {
    return add_buffer(
        buffer->unique_id(), buffer->size(), buffer->buffer_type(), buffer->buffer_layout(), buffer->device()->id());
}

node_id GraphProcessor::add_buffer(const tt::tt_metal::distributed::MeshBuffer& mesh_buffer) {
    const auto& config = mesh_buffer.device_local_config();
    return add_buffer(
        mesh_buffer.unique_id().value(),
        mesh_buffer.device_local_size(),
        config.buffer_type,
        config.sharding_args.buffer_layout(),
        mesh_buffer.device()->id());
}

node_id GraphProcessor::add_buffer(
    std::size_t buffer_unique_id,
    uint64_t size,
    tt::tt_metal::BufferType buffer_type,
    tt::tt_metal::TensorMemoryLayout layout,
    int device_id) {
    if (const auto it = buffer_id_to_counter.find(buffer_unique_id); it != buffer_id_to_counter.end()) {
        return it->second;
    }

    const node_id counter = graph.size();
    int stacking_level = static_cast<int>(current_op_id.size()) - 1;
    std::unordered_map<std::string, std::string> params = {
        {kSize, std::to_string(size)},
        {kType,
         buffer_type == tt::tt_metal::BufferType::DRAM || buffer_type == tt::tt_metal::BufferType::TRACE ? "DRAM"
                                                                                                         : "L1"},
        {kBufferType, std::to_string(static_cast<int>(buffer_type))},
        {kLayout, tensorMemoryLayoutToString(layout)},
        {kDeviceId, std::to_string(device_id)}};

    graph.push_back(Vertex{
        .counter = counter,
        .node_type = kNodeBuffer,
        .params = std::move(params),
        .connections = {},
        .stacking_level = stacking_level});
    graph[current_op_id.top()].connections.push_back(counter);
    buffer_id_to_counter.emplace(buffer_unique_id, counter);
    return counter;
}

void GraphProcessor::begin_function_process(const Tensor& tensor) {
    node_id tensor_node_id = add_tensor(tensor);
    graph[tensor_node_id].connections.push_back(current_op_id.top());
    current_input_tensors.push_back(tensor_node_id);
}

void GraphProcessor::begin_function_process(const std::reference_wrapper<const Tensor>& tensor_ref) {
    begin_function_process(tensor_ref.get());
}

template <typename T>
void GraphProcessor::begin_function_process(const std::optional<T>& tensor_opt) {
    if (tensor_opt.has_value()) {
        begin_function_process(*tensor_opt);
    }
}

template <typename T>
void GraphProcessor::begin_function_process(const std::vector<T>& tensor_vec) {
    for (const auto& it : tensor_vec) {
        begin_function_process(it);
    }
}

void GraphProcessor::end_function_process(const Tensor& tensor) {
    node_id tensor_node_id = add_tensor(tensor);
    graph[last_finished_op_id].connections.push_back(tensor_node_id);
}

template <typename T>
void GraphProcessor::end_function_process(const std::optional<T>& tensor_opt) {
    if (tensor_opt.has_value()) {
        end_function_process(*tensor_opt);
    }
}

template <typename T>
void GraphProcessor::end_function_process(const std::vector<T>& tensor_vec) {
    for (const auto& it : tensor_vec) {
        end_function_process(it);
    }
}

void GraphProcessor::begin_capture(RunMode mode) {
    const std::lock_guard<std::mutex> lock(mutex);
    pending_program_factory_.reset();
    graph.clear();
    buffer_id_to_counter.clear();
    captured_device_info.clear();
    captured_sub_device_managers.clear();
    warned_unresolved_placement = false;
    captured_mesh_devices.clear();
    per_op_buffers_.clear();
    buffer_pages_by_address_.clear();

    function_start_times = {};

    // Record capture start time
    capture_start_time = std::chrono::steady_clock::now();
    capture_start_timestamp_ns = current_time_ns();

    graph.push_back(
        Vertex{.counter = 0, .node_type = kNodeCaptureStart, .params = {}, .connections = {}, .stacking_level = 0});

    if (!tt::tt_metal::GraphTracker::instance().get_hook()) {
        hook = std::make_shared<ProcessorHooks>();
        tt::tt_metal::GraphTracker::instance().add_hook(hook);
        hook->set_block(mode == RunMode::NO_DISPATCH);
    }
    current_op_id.push(0);
}
nlohmann::json GraphProcessor::end_capture() {
    const std::lock_guard<std::mutex> lock(mutex);

    // Calculate total capture duration
    auto capture_end_time = std::chrono::steady_clock::now();
    uint64_t total_duration_ns =
        std::chrono::duration_cast<std::chrono::nanoseconds>(capture_end_time - capture_start_time).count();

    node_id counter = graph.size();
    graph.push_back(Vertex{
        .counter = counter,
        .node_type = kNodeCaptureEnd,
        .params = {},
        .connections = {},
        .stacking_level = 0,
        .duration_ns = total_duration_ns});

    if (last_finished_op_id != -1) {
        graph[last_finished_op_id].connections.push_back(counter);
    } else {
        // lets connect capture_start with capture_end
        // it means we didn't capture any functions
        TT_ASSERT(
            !current_op_id.empty(),
            "Graph size cannot be 0. This means that track_function_end was called more than begin.");
        graph[0].connections.push_back(counter);
    }
    clean_hook();
    return to_json(graph);
}

nlohmann::json GraphProcessor::get_report() const {
    nlohmann::json report;

    // Version for forward compatibility
    report[kReportVersion] = kCurrentReportVersion;

    // Graph trace
    report[kReportGraph] = to_json(graph);

    // Device info captured during trace
    nlohmann::json devices = nlohmann::json::array();
    for (const auto& [device_id, device_info] : captured_device_info) {
        devices.push_back(device_info);
    }
    report[kReportDevices] = devices;

    // Metadata
    nlohmann::json metadata;
    metadata[kReportTimestampNs] = capture_start_timestamp_ns;

    // Calculate total duration if capture has ended (capture_end node exists)
    if (!graph.empty() && graph.back().node_type == kNodeCaptureEnd) {
        metadata[kReportTotalDurationNs] = graph.back().duration_ns;
    }

    // Add distributed context metadata
    const auto& world_ctx = tt::tt_metal::distributed::multihost::DistributedContext::get_current_world();
    metadata[kReportRank] = *world_ctx->rank();
    metadata[kReportWorldSize] = *world_ctx->size();
    metadata[kReportGitSha] = std::string(tt::tt_metal::kGitSha);
    metadata[kReportGitShaShort] = std::string(tt::tt_metal::kGitShaShort);
    metadata[kReportGitVersion] = std::string(tt::tt_metal::kVersionFull);
    metadata[kReportBuildType] = std::string(tt::tt_metal::kBuildType);
    metadata[kReportGitDirty] = tt::tt_metal::kGitDirty;
    report[kReportMetadata] = metadata;

    // Cluster descriptor (YAML content) - always try, returns empty if unavailable
    std::string cluster_desc = get_cluster_descriptor_content();
    if (!cluster_desc.empty()) {
        report["cluster_descriptor"] = cluster_desc;
    }

    // Mesh coordinate mapping (from generated/fabric/, current rank only)
    std::string mesh_mapping = get_mesh_coordinate_mapping_content();
    if (!mesh_mapping.empty()) {
        report["mesh_coordinate_mapping"] = mesh_mapping;
    }

    // Buffer pages (when detailed buffer report is enabled)
    const auto readable_devices = capture_detailed_buffer_tracing_ ? readable_captured_mesh_devices()
                                                                   : decltype(readable_captured_mesh_devices()){};
    if (!readable_devices.empty()) {
        auto buffer_pages = ttnn::reports::get_buffer_pages(raw_pointers(readable_devices));
        nlohmann::json buffer_pages_json = nlohmann::json::array();
        for (const auto& page : buffer_pages) {
            buffer_pages_json.push_back(
                {{"device_id", page.device_id},
                 {"address", page.address},
                 {"core_y", page.core_y},
                 {"core_x", page.core_x},
                 {"bank_id", page.bank_id},
                 {"page_index", page.page_index},
                 {"page_address", page.page_address},
                 {"page_size", page.page_size},
                 {"buffer_type", static_cast<int>(page.buffer_type)}});
        }
        report["buffer_pages"] = buffer_pages_json;
    }

    // Per-operation buffer snapshots from get_buffers()
    if (!per_op_buffers_.empty()) {
        nlohmann::json per_op_json = nlohmann::json::object();
        for (const auto& [op_counter, buffers] : per_op_buffers_) {
            nlohmann::json bufs_json = nlohmann::json::array();
            for (const auto& buf : buffers) {
                bufs_json.push_back(
                    {{"device_id", buf.device_id},
                     {"address", buf.address},
                     {"max_size_per_bank", buf.max_size_per_bank},
                     {"buffer_type", static_cast<int>(buf.buffer_type)},
                     {"buffer_layout", static_cast<int>(buf.buffer_layout)}});
            }
            per_op_json[std::to_string(op_counter)] = std::move(bufs_json);
        }
        report["per_operation_buffers"] = std::move(per_op_json);
    }

    // Buffer pages keyed by address, versioned by allocation counter.
    if (!buffer_pages_by_address_.empty()) {
        nlohmann::json bp_json = nlohmann::json::object();
        for (const auto& [addr, snapshots] : buffer_pages_by_address_) {
            nlohmann::json snaps_json = nlohmann::json::array();
            for (const auto& [alloc_counter, pages] : snapshots) {
                nlohmann::json pages_json = nlohmann::json::array();
                for (const auto& page : pages) {
                    pages_json.push_back(
                        {{"device_id", page.device_id},
                         {"address", page.address},
                         {"core_y", page.core_y},
                         {"core_x", page.core_x},
                         {"bank_id", page.bank_id},
                         {"page_index", page.page_index},
                         {"page_address", page.page_address},
                         {"page_size", page.page_size},
                         {"buffer_type", static_cast<int>(page.buffer_type)}});
                }
                snaps_json.push_back({{"alloc_counter", alloc_counter}, {"pages", std::move(pages_json)}});
            }
            bp_json[std::to_string(addr)] = std::move(snaps_json);
        }
        report["buffer_pages_by_address"] = std::move(bp_json);
    }

    return report;
}

void GraphProcessor::clean_hook() {
    if (hook) {
        // If we installed hooks then we must clean
        hook = nullptr;
        tt::tt_metal::GraphTracker::instance().clear_hook();
    }
}

GraphProcessor::~GraphProcessor() { clean_hook(); }

void GraphProcessor::begin_graph_capture(RunMode mode = RunMode::NORMAL) {
    tt::tt_metal::GraphTracker::instance().push_processor(std::make_shared<GraphProcessor>(mode));
}

namespace {

// The capture that end_graph_capture and end_graph_capture_to_file end: the innermost GraphProcessor on this thread's
// tracker stack. It need not be on top. With TT_METAL_SHM_TRACKING_DISABLED=0, the first device opened in a process
// pushes the device's memory tracker (ShmTrackingProcessor), which stays for good, so a device opened after
// begin_graph_capture (as when a capture begins before tt-train or a test opens its device) sits above the capture.
// Throws, changing nothing, when no capture is active: popping the top unchecked would then remove that memory tracker.
std::shared_ptr<GraphProcessor> innermost_graph_capture() {
    const auto& processors = tt::tt_metal::GraphTracker::instance().get_processors();
    for (const auto& processor : std::views::reverse(processors)) {
        if (auto capture = std::dynamic_pointer_cast<GraphProcessor>(processor)) {
            return capture;
        }
    }
    TT_THROW("Cannot end graph capture: no graph capture is active; call begin_graph_capture first");
}

// Takes `capture` off the tracker stack, leaving the processors above it in place and in order.
void remove_graph_capture(const std::shared_ptr<GraphProcessor>& capture) {
    auto& tracker = tt::tt_metal::GraphTracker::instance();
    std::vector<std::shared_ptr<tt::tt_metal::IGraphProcessor>> above;
    while (tracker.get_processors().back() != capture) {
        above.push_back(tracker.get_processors().back());
        tracker.pop_processor();
    }
    tracker.pop_processor();
    for (const auto& processor : std::views::reverse(above)) {
        tracker.push_processor(processor);
    }
}

}  // namespace

nlohmann::json GraphProcessor::end_graph_capture() {
    auto capture = innermost_graph_capture();
    // End the capture even if finalizing it throws; see end_graph_capture_to_file.
    auto remove_capture = ttnn::make_guard([capture]() { remove_graph_capture(capture); });
    return capture->end_capture();
}

nlohmann::json GraphProcessor::end_graph_capture_to_file(const std::filesystem::path& report_path) {
    auto capture = innermost_graph_capture();
    auto& processor = *capture;

    // End the capture even if writing the report throws (unwritable path, full disk): a capture left active keeps
    // recording the caller's later operations and nests the next begin_graph_capture inside itself. (The graph report
    // fixture's other ranks still wait for a rank whose write fails; see tenstorrent/ttnn-visualizer#2205.)
    auto remove_capture = ttnn::make_guard([capture]() { remove_graph_capture(capture); });

    // Finalize the graph, then build the report via the shared get_report() path
    auto graph_json = processor.end_capture();
    nlohmann::json report = processor.get_report();

    // Written beside the report under a name of this process's own and moved into place once complete, so a failed
    // write never leaves a truncated report where an import's graph_capture*.json glob would pick it up. Overwriting a
    // report therefore needs room for both until the rename.
    if (report_path.has_parent_path()) {
        std::filesystem::create_directories(report_path.parent_path());
    }
    auto partial_path = report_path;
    partial_path += ".partial." + std::to_string(::getpid());
    // Declared before the file, so the file is closed first; released once the report is in place.
    auto remove_partial = ttnn::make_guard([&partial_path]() {
        std::error_code ignored;
        std::filesystem::remove(partial_path, ignored);
    });
    {
        std::ofstream file(partial_path);
        if (!file.is_open()) {
            TT_THROW(
                "Failed to open graph report file for writing: {} (via {}): {}",
                report_path.string(),
                partial_path.string(),
                std::strerror(errno));
        }
        file << report.dump(2);
        file.close();
        if (!file) {
            TT_THROW(
                "Failed to write graph report to file: {} (via {}): {}",
                report_path.string(),
                partial_path.string(),
                std::strerror(errno));
        }
    }
    std::error_code rename_error;
    std::filesystem::rename(partial_path, report_path, rename_error);
    if (rename_error) {
        TT_THROW("Failed to move graph report into place at {}: {}", report_path.string(), rename_error.message());
    }
    remove_partial.release();
    log_info(tt::LogAlways, "Graph report written to: {}", report_path.string());
    return graph_json;
}

bool ProcessorHooks::hook_allocate(const tt::tt_metal::Buffer* /*buffer*/) { return block_alloc; }

bool ProcessorHooks::hook_deallocate(tt::tt_metal::Buffer* /*buffer*/) { return block_alloc; }

bool ProcessorHooks::hook_write_to_device(const tt::tt_metal::Buffer* /*buffer*/) { return do_block; }

bool ProcessorHooks::hook_write_to_device(const tt::tt_metal::distributed::MeshBuffer* /*mesh_buffer*/) {
    return do_block;
}

bool ProcessorHooks::hook_read_from_device(tt::tt_metal::Buffer* /*buffer*/) { return do_block; }

bool ProcessorHooks::hook_read_from_device(const tt::tt_metal::distributed::MeshBuffer* /*mesh_buffer*/) {
    return do_block;
}

bool ProcessorHooks::hook_program(tt::tt_metal::Program*) { return do_block; }

void ProcessorHooks::set_block(bool block) {
    do_block = block;
    block_alloc = block;
}
void ProcessorHooks::set_block_alloc(bool block) { block_alloc = block; }
bool ProcessorHooks::get_block() const { return do_block; }

ScopedGraphCapture::ScopedGraphCapture(GraphProcessor::RunMode mode) : is_active(true) {
    GraphProcessor::begin_graph_capture(mode);
}

ScopedGraphCapture::ScopedGraphCapture(GraphProcessor::RunMode mode, std::filesystem::path report_path) :
    is_active(true), auto_report_path(std::move(report_path)) {
    GraphProcessor::begin_graph_capture(mode);
}

ScopedGraphCapture::~ScopedGraphCapture() {
    if (!is_active) {
        return;
    }
    try {
        if (!auto_report_path.empty()) {
            GraphProcessor::end_graph_capture_to_file(auto_report_path);
        } else {
            GraphProcessor::end_graph_capture();
        }
    } catch (const std::exception& e) {
        log_warning(tt::LogAlways, "Exception during graph capture teardown: {}", e.what());
    }
}

nlohmann::json ScopedGraphCapture::end_graph_capture() {
    is_active = false;
    return GraphProcessor::end_graph_capture();
}

nlohmann::json ScopedGraphCapture::end_graph_capture_to_file(const std::filesystem::path& report_path) {
    is_active = false;
    return GraphProcessor::end_graph_capture_to_file(report_path);
}

}  // namespace ttnn::graph
