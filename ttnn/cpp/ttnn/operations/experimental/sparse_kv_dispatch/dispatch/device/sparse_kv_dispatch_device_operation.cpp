// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "sparse_kv_dispatch_device_operation.hpp"

#include "ttnn/device_operation.hpp"
#include "ttnn/operations/core/program_cache_l1.hpp"
#include "ttnn/operations/ccl/common/host/ccl_topology_utils.hpp"
#include "ttnn/operations/experimental/sparse_kv_dispatch/common/sparse_kv_dispatch_common.hpp"
#include "ttnn/operations/experimental/sparse_kv_dispatch/common/kernels/sparse_kv_plan_constants.hpp"
#include "ttnn/operations/experimental/sparse_kv_dispatch/dispatch/device/kernels/dispatch_common.hpp"

namespace ttnn::operations::experimental::sparse_kv_dispatch {

namespace {
namespace CMAKE_UNIQUE_NAMESPACE {

// Whether two buffers share no bytes: both are interleaved or sharded at one address in every bank, so they overlap
// exactly when their per-bank ranges do (an L1 and a DRAM buffer never overlap).
bool disjoint(const tt::tt_metal::Buffer* a, const tt::tt_metal::Buffer* b) {
    return a->buffer_type() != b->buffer_type() || a->address() + a->aligned_size_per_bank() <= b->address() ||
           b->address() + b->aligned_size_per_bank() <= a->address();
}

void check_semaphores(const SparseKvDispatchParams& p, tt::tt_metal::distributed::MeshDevice* mesh_device) {
    TT_FATAL(
        p.fence_semaphore && p.arrived_semaphore && p.barrier_semaphore && p.inbox_semaphore,
        "sparse_kv_dispatch needs its four persistent semaphores");
    for (const auto* s : {&*p.fence_semaphore, &*p.arrived_semaphore, &*p.barrier_semaphore, &*p.inbox_semaphore}) {
        TT_FATAL(s->device() == mesh_device, "sparse_kv_dispatch semaphores must be on the input's mesh device");
        const auto [cores, buffer_type] = s->attribute_values();
        TT_FATAL(cores.contains(p.core_grid), "sparse_kv_dispatch semaphores must cover its core grid {}", p.core_grid);
    }
    const uint32_t f = p.fence_semaphore->address(), ar = p.arrived_semaphore->address(),
                   c = p.barrier_semaphore->address(), i = p.inbox_semaphore->address();
    TT_FATAL(f != ar && f != c && f != i && ar != c && ar != i && c != i, "sparse_kv_dispatch semaphores must differ");
}

// What the tensor specs decide (they are in the program hash): checked on a program cache miss only.
void validate_specs(const SparseKvDispatchInputs& t) {
    // DRAM: the kernels' row and entry transfers rely on DRAM's 64 B alignment. The cache is read through a
    // TensorAccessor and may be sharded (the model's is ND-sharded); everything else is interleaved, as the plan and
    // the buffer helpers make it. The inbox holds only plan slices and may also be in L1.
    TT_FATAL(
        t.input_tensor.memory_config().buffer_type() == BufferType::DRAM,
        "sparse_kv_dispatch input must be in DRAM, got {}",
        t.input_tensor.memory_config());
    auto check_dram_interleaved = [](const Tensor& x, const char* name) {
        TT_FATAL(
            x.memory_config().buffer_type() == BufferType::DRAM &&
                x.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED,
            "sparse_kv_dispatch {} must be DRAM interleaved, got {}",
            name,
            x.memory_config());
    };
    check_dram_interleaved(t.output_tensor, "output");
    check_dram_interleaved(t.table, "table");
    check_dram_interleaved(t.rank_table, "rank_table");
    TT_FATAL(
        (t.inbox.memory_config().buffer_type() == BufferType::DRAM ||
         t.inbox.memory_config().buffer_type() == BufferType::L1) &&
            t.inbox.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED,
        "sparse_kv_dispatch inbox must be DRAM or L1 interleaved, got {}",
        t.inbox.memory_config());
    if (t.batch_index_tensor.has_value()) {
        check_dram_interleaved(*t.batch_index_tensor, "batch_index_tensor");
        TT_FATAL(
            t.batch_index_tensor->layout() == Layout::ROW_MAJOR,
            "sparse_kv_dispatch batch_index_tensor must be ROW_MAJOR (the kernel reads its first word)");
    }
    if (t.replay_buffer.has_value()) {
        check_dram_interleaved(*t.replay_buffer, "replay_buffer");
    }
    TT_FATAL(
        t.output_tensor.dtype() == t.input_tensor.dtype() &&
            t.output_tensor.logical_shape()[3] == t.input_tensor.logical_shape()[3] &&
            t.output_tensor.buffer()->aligned_page_size() == t.input_tensor.buffer()->aligned_page_size(),
        "sparse_kv_dispatch output rows must match the input's: dtype {} vs {}, width {} vs {}",
        t.output_tensor.dtype(),
        t.input_tensor.dtype(),
        t.output_tensor.logical_shape()[3],
        t.input_tensor.logical_shape()[3]);
}

void validate_runtime(const SparseKvDispatchParams& p, const SparseKvDispatchInputs& t) {
    auto* mesh_device = t.input_tensor.device();
    for (const Tensor* x : {&t.input_tensor, &t.output_tensor, &t.table, &t.rank_table, &t.inbox}) {
        TT_FATAL(x->buffer() != nullptr && x->device() == mesh_device, "sparse_kv_dispatch tensors must be on device");
    }
    if (t.replay_buffer.has_value()) {
        TT_FATAL(
            t.replay_buffer->buffer() != nullptr && t.replay_buffer->device() == mesh_device,
            "sparse_kv_dispatch replay_buffer must be allocated on the input's mesh device");
    }
    if (t.workspace) {
        const auto& w = *t.workspace;
        TT_FATAL(
            w.buffer() && w.device() == mesh_device &&
                ttnn::operations::ccl::common::tensor_dim_shard_factor(w, 2) == mesh_device->shape().mesh_size(),
            "workspace must be row-sharded over the input mesh");
        for (const auto* x :
             {&t.input_tensor,
              &t.output_tensor,
              &t.table,
              &t.rank_table,
              &t.inbox,
              t.replay_buffer ? &*t.replay_buffer : nullptr,
              t.batch_index_tensor ? &*t.batch_index_tensor : nullptr}) {
            TT_FATAL(!x || disjoint(w.buffer(), x->buffer()), "workspace must be disjoint from dispatch buffers");
        }
    }
    TT_FATAL(!p.sharded_history || t.history.has_value(), "Sharded reads require history");
    TT_FATAL(t.history.has_value() == t.window_start.has_value(), "Direct history needs a window start");
    if (t.history) {
        TT_FATAL(
            t.workspace && t.batch_index_tensor && p.history_layer < p.history_layers && p.batch_slot_num_layers,
            "Direct history requires workspace, device slot and valid history layer");
        const auto& h = *t.history;
        const auto& w = *t.workspace;
        const auto slots = t.input_tensor.logical_shape()[0] / p.batch_slot_num_layers;
        const uint64_t entries = static_cast<uint64_t>(slots) * p.history_layers;
        const uint32_t chips = mesh_device->shape().mesh_size();
        TT_FATAL(
            (chips == 16 || chips == 32) && entries <= UINT32_MAX / 128 && p.stripe_chunk >= 128 &&
                w.logical_shape()[2] == 2 * p.stripe_chunk && h.buffer() && h.device() == mesh_device &&
                ttnn::operations::ccl::common::tensor_dim_shard_factor(h, 2) == chips &&
                h.logical_shape().rank() == 4 && h.logical_shape()[0] == 1 && h.logical_shape()[1] == 1 &&
                h.logical_shape()[2] == (entries + chips - 1) / chips * 128 &&
                h.logical_shape()[3] == w.logical_shape()[3] && h.layout() == w.layout() && h.dtype() == w.dtype() &&
                h.memory_config() == w.memory_config() && h.buffer()->num_pages() == h.logical_shape()[2] &&
                h.buffer()->aligned_page_size() == w.buffer()->aligned_page_size(),
            "Expected packed 128-row histories and a two-chunk workspace");
        TT_FATAL(
            t.window_start->buffer() && t.window_start->device() == mesh_device &&
                t.window_start->tensor_spec() == t.batch_index_tensor->tensor_spec(),
            "Window start must match the device slot scalar");
        for (const auto* src : {&h, &*t.window_start}) {
            for (const auto* dst : {&t.output_tensor, &t.inbox, t.replay_buffer ? &*t.replay_buffer : nullptr}) {
                TT_FATAL(!dst || disjoint(src->buffer(), dst->buffer()), "History inputs overlap dispatch writes");
            }
        }
        TT_FATAL(
            disjoint(h.buffer(), w.buffer()) && disjoint(h.buffer(), t.input_tensor.buffer()),
            "History must be separate from the workspace and bank A");
    }
    check_semaphores(p, mesh_device);
    if (t.batch_index_tensor.has_value()) {
        TT_FATAL(
            t.batch_index_tensor->buffer() != nullptr && t.batch_index_tensor->device() == mesh_device,
            "sparse_kv_dispatch batch_index_tensor must be allocated on the input's mesh device");
    }
    // the kernels address rows as pages, one a row (the page count is the buffer's: a view shares its spec)
    for (const Tensor* x : {&t.input_tensor, &t.output_tensor}) {
        TT_FATAL(
            x->layout() == Layout::ROW_MAJOR && x->buffer()->num_pages() == x->padded_shape()[0] * x->padded_shape()[2],
            "sparse_kv_dispatch input and output must be ROW_MAJOR with one page a row");
    }
    // (the program hash has the tensor specs, not their mesh topology)
    TT_FATAL(
        ttnn::operations::ccl::common::tensor_dim_shard_factor(t.input_tensor, 2) ==
            t.input_tensor.device()->shape().mesh_size(),
        "sparse_kv_dispatch input must be sharded over its rows across every chip");
    // arriving slices land in the inbox while this chip's senders still read the table: they must not overlap
    TT_FATAL(disjoint(t.table.buffer(), t.inbox.buffer()), "sparse_kv_dispatch table and inbox must not overlap");
    // writers fill the output while senders read the cache and the planners read the table, rank table, inbox, batch
    // index and replay record
    const auto* out = t.output_tensor.buffer();
    TT_FATAL(disjoint(out, t.input_tensor.buffer()), "sparse_kv_dispatch output must not overlap the cache it reads");
    TT_FATAL(
        disjoint(t.inbox.buffer(), t.input_tensor.buffer()),
        "sparse_kv_dispatch inbox must not overlap the cache it reads");
    for (const Tensor* x : {&t.table, &t.rank_table, &t.inbox}) {
        TT_FATAL(
            disjoint(out, x->buffer()), "sparse_kv_dispatch output must not overlap its table, rank table or inbox");
    }
    TT_FATAL(
        !t.batch_index_tensor.has_value() || disjoint(out, t.batch_index_tensor->buffer()),
        "sparse_kv_dispatch output must not overlap its batch_index_tensor");
    TT_FATAL(
        p.replay == 0 || disjoint(out, t.replay_buffer->buffer()),
        "sparse_kv_dispatch output must not overlap its replay_buffer");
    const uint32_t cache_batch = t.input_tensor.padded_shape()[0];
    if (t.batch_index_tensor.has_value()) {
        TT_FATAL(
            p.batch_slot_layer_idx < p.batch_slot_num_layers && cache_batch % p.batch_slot_num_layers == 0,
            "sparse_kv_dispatch batch slot args out of range");
    } else {
        TT_FATAL(
            p.batch_index < cache_batch,
            "sparse_kv_dispatch batch_index {} >= cache batch {}",
            p.batch_index,
            cache_batch);
    }
}

void validate_config(const SparseKvDispatchParams& p, const SparseKvDispatchInputs& t) {
    auto* mesh_device = t.input_tensor.device();
    const uint32_t n = mesh_device->shape().mesh_size();
    validate_stripe_chunk(p.stripe_chunk, p.max_rows);
    TT_FATAL(n <= 32, "sparse_kv_dispatch masks hold at most 32 chips, the mesh has {}", n);
    TT_FATAL(
        p.max_rows % (uint64_t{n} * p.stripe_chunk) == 0,
        "sparse_kv_dispatch max_rows must be whole slabs ({})",
        uint64_t{n} * p.stripe_chunk);
    TT_FATAL(p.max_rows <= kMaxRows, "sparse_kv_dispatch supports at most {} rows", kMaxRows);
    TT_FATAL(p.num_links >= 1 && p.num_links <= 2, "sparse_kv_dispatch supports 1 or 2 links");
    TT_FATAL(p.sp_axis <= 1, "sparse_kv_dispatch sp_axis must be 0 or 1, got {}", p.sp_axis);
    TT_FATAL(p.replay <= 2, "sparse_kv_dispatch replay must be 0 (off), 1 (record) or 2 (replay), got {}", p.replay);
    TT_FATAL(p.replay == 0 || t.replay_buffer.has_value(), "sparse_kv_dispatch replay needs replay_buffer");
    TT_FATAL(
        p.replay != 2 || p.skip_exchange, "sparse_kv_dispatch replay=2 needs skip_exchange (an earlier call's slices)");
    if (p.replay != 0) {
        const auto& rb = *t.replay_buffer;
        TT_FATAL(
            rb.buffer()->buffer_type() == tt::tt_metal::BufferType::DRAM &&
                rb.buffer()->page_size() == kReplayPageBytes &&
                rb.buffer()->size() >=
                    sizeof(OriginEntry) * sparse_kv_dispatch_replay_entries(
                                              p.max_rows, p.stripe_chunk, t.input_tensor.device()->shape().mesh_size()),
            "sparse_kv_dispatch replay_buffer: not a sparse_kv_dispatch_replay_spec tensor");
    }
    TT_FATAL(p.part <= 2, "sparse_kv_dispatch part must be 0 (ALL), 1 (PREFIX) or 2 (REST), got {}", p.part);
    const auto& routes = fabric_routes(mesh_device, p.num_links);
    TT_FATAL(routes.ok(), "sparse_kv_dispatch cannot route: {}", routes.problem);
    const auto& mesh = routes.mesh;
    // the fewest cores: a TX and a worker a port of the most ports a chip has (the factory picks K to fit)
    const uint32_t port_cores = minimum_port_cores(mesh, p.num_links);
    TT_FATAL(
        p.core_grid.num_cores() >= port_cores,
        "sparse_kv_dispatch needs {} cores, core_grid has {}",
        port_cores,
        p.core_grid.num_cores());
    TT_FATAL(mesh.cols >= 2 && mesh.rows >= 2, "sparse_kv_dispatch needs a 2D mesh of at least 2x2");
    // entry fields: hops are 3 bits (an axis of at most 8 chips), generations 4 bits
    TT_FATAL(
        mesh.cols <= 8 && mesh.rows <= 8 && mesh.gmax() <= 15, "sparse_kv_dispatch supports axes of up to 8 chips");
    const auto split = t.input_tensor.padded_shape()[2];
    if (t.workspace) {
        const auto& w = *t.workspace;
        const auto& shape = w.logical_shape();
        TT_FATAL(
            split > 0 && split % p.stripe_chunk == 0 && split < p.max_rows / n &&
                t.input_tensor.logical_shape()[2] == split,
            "workspace split must be a whole slab inside max_rows");
        TT_FATAL(
            shape.rank() == 4 && shape[0] == 1 && shape[1] == 1 && shape[2] == p.max_rows / n - split &&
                shape[3] == t.input_tensor.logical_shape()[3] && w.layout() == Layout::ROW_MAJOR &&
                w.dtype() == t.input_tensor.dtype() && w.buffer()->buffer_type() == BufferType::DRAM &&
                w.buffer()->aligned_page_size() == t.input_tensor.buffer()->aligned_page_size() &&
                w.buffer()->num_pages() == shape[2],
            "workspace must hold exactly the virtual suffix in matching DRAM rows");
    } else {
        TT_FATAL(
            split >= p.max_rows / n,
            "sparse_kv_dispatch input needs at least {} rows per chip and slot",
            p.max_rows / n);
    }

    const auto& out_shape = t.output_tensor.padded_shape();
    TT_FATAL(
        out_shape[0] == 1 && out_shape[1] == 1 && out_shape[2] > 0,
        "sparse_kv_dispatch output must be [1, 1, rows, width] (sparse_kv_dispatch_create_output_buffer), got {}",
        out_shape);
    const uint32_t slot = inbox_slot_bytes(p.max_rows, p.stripe_chunk, n);
    TT_FATAL(
        t.inbox.buffer()->num_pages() == n && t.inbox.buffer()->aligned_page_size() == slot &&
            t.table.buffer()->num_pages() == n && t.table.buffer()->aligned_page_size() == slot,
        "sparse_kv_dispatch table and inbox must be {} pages of {} B (sparse_kv_plan's table)",
        n,
        slot);
    const auto& rank_shape = t.rank_table.padded_shape();
    TT_FATAL(
        t.rank_table.dtype() == DataType::UINT32 && t.rank_table.layout() == Layout::ROW_MAJOR &&
            rank_shape.rank() == 4 && rank_shape[0] == 1 && rank_shape[1] == 1 &&
            rank_shape[2] == 1 + p.max_rows / p.stripe_chunk &&
            rank_shape[3] == rank_table_page_words(p.stripe_chunk) &&
            t.rank_table.buffer()->aligned_page_size() == rank_table_page_words(p.stripe_chunk) * 4,
        "sparse_kv_dispatch rank_table must be sparse_kv_plan's rank table for this cache, got {}",
        rank_shape);
    if (t.batch_index_tensor.has_value()) {
        TT_FATAL(
            t.batch_index_tensor->dtype() == DataType::UINT32 && t.batch_index_tensor->logical_volume() == 1,
            "sparse_kv_dispatch batch_index_tensor must be one UINT32");
    }
    validate_runtime(p, t);
    validate_specs(t);
}

}  // namespace CMAKE_UNIQUE_NAMESPACE
}  // namespace

using namespace CMAKE_UNIQUE_NAMESPACE;

uint64_t sparse_kv_dispatch_l1_budget(const tt::tt_metal::IDevice* device) {
    constexpr uint64_t kStep = 64 * 1024;
    return ttnn::operations::core::usable_program_l1_capacity(device) / kStep * kStep;
}

ttsl::hash::hash_t SparseKvDispatchDeviceOperation::compute_program_hash(
    const SparseKvDispatchParams& p, const SparseKvDispatchInputs& t) {
    const auto batch_spec = t.batch_index_tensor.has_value()
                                ? std::optional<tt::tt_metal::TensorSpec>(t.batch_index_tensor->tensor_spec())
                                : std::nullopt;
    // The chips in mesh order (placement and destinations), as fabric nodes: the same on every rank of a mesh shared
    // by several hosts, where device ids are rank-local.
    std::vector<uint32_t> fabric_nodes;
    for (const auto& coord : ttnn::MeshCoordinateRange(t.input_tensor.device()->shape())) {
        const auto node = t.input_tensor.device()->get_fabric_node_id(coord);
        fabric_nodes.push_back(*node.mesh_id);
        fabric_nodes.push_back(node.chip_id);
    }
    return tt::tt_metal::operation::hash_operation<SparseKvDispatchDeviceOperation>(
        ttsl::hash::hash_objects_with_default_seed(
            p.stripe_chunk,
            p.max_rows,
            p.num_links,
            p.single_program,
            p.core_grid,
            p.fabric_config,
            t.input_tensor.device()->shape(),
            fabric_nodes,
            sparse_kv_dispatch_l1_budget(t.input_tensor.device()),
            t.input_tensor.tensor_spec(),
            t.workspace ? std::optional(t.workspace->tensor_spec()) : std::nullopt,
            t.history ? std::optional(t.history->tensor_spec()) : std::nullopt,
            p.tp_sharded_queries,
            p.sharded_history,
            t.output_tensor.tensor_spec(),
            t.table.tensor_spec(),
            t.inbox.tensor_spec(),
            batch_spec,
            p.part,
            p.skip_exchange,
            p.sp_axis,
            p.replay,
            t.replay_buffer.has_value() ? std::optional<tt::tt_metal::TensorSpec>(t.replay_buffer->tensor_spec())
                                        : std::nullopt,
            t.rank_table.tensor_spec()));
}

void SparseKvDispatchDeviceOperation::validate_on_program_cache_miss(
    const SparseKvDispatchParams& p, const SparseKvDispatchInputs& t) {
    validate_config(p, t);
}

void SparseKvDispatchDeviceOperation::validate_on_program_cache_hit(
    const SparseKvDispatchParams& p, const SparseKvDispatchInputs& t) {
    validate_runtime(p, t);
}

SparseKvDispatchDeviceOperation::spec_return_value_t SparseKvDispatchDeviceOperation::compute_output_specs(
    const SparseKvDispatchParams&, const SparseKvDispatchInputs& t) {
    return t.output_tensor.tensor_spec();
}

SparseKvDispatchDeviceOperation::topology_return_value_t SparseKvDispatchDeviceOperation::compute_output_topologies(
    const SparseKvDispatchParams&, const SparseKvDispatchInputs& t) {
    return {t.output_tensor.tensor_topology()};
}

SparseKvDispatchDeviceOperation::tensor_return_value_t SparseKvDispatchDeviceOperation::create_output_tensors(
    const SparseKvDispatchParams&, const SparseKvDispatchInputs& t) {
    return t.output_tensor;
}

}  // namespace ttnn::operations::experimental::sparse_kv_dispatch

namespace ttnn::prim {

Tensor sparse_kv_dispatch(
    const Tensor& input_tensor,
    const Tensor& output_tensor,
    const Tensor& table,
    const Tensor& rank_table,
    const Tensor& inbox,
    uint32_t stripe_chunk,
    uint32_t max_rows,
    const GlobalSemaphore& fence_semaphore,
    const GlobalSemaphore& arrived_semaphore,
    const GlobalSemaphore& barrier_semaphore,
    const GlobalSemaphore& inbox_semaphore,
    uint32_t num_links,
    uint32_t batch_index,
    const std::optional<Tensor>& batch_index_tensor,
    uint32_t batch_slot_num_layers,
    uint32_t batch_slot_layer_idx,
    const std::optional<CoreRangeSet>& core_grid,
    uint32_t part,
    bool skip_exchange,
    uint32_t sp_axis,
    uint32_t replay,
    const std::optional<Tensor>& replay_buffer,
    uint32_t replay_generation,
    bool single_program,
    const std::optional<Tensor>& workspace,
    const std::optional<Tensor>& history,
    const std::optional<Tensor>& window_start,
    uint32_t history_layers,
    uint32_t history_layer,
    bool tp_sharded_queries,
    bool sharded_history) {
    using namespace ttnn::operations::experimental::sparse_kv_dispatch;
    auto* mesh_device = input_tensor.device();
    TT_FATAL(mesh_device != nullptr, "sparse_kv_dispatch input must be on device");
    const auto grid = core_grid.value_or(mesh_device->worker_cores(
        tt::tt_metal::HalProgrammableCoreType::TENSIX, mesh_device->get_sub_device_ids().at(0)));
    return ttnn::device_operation::launch<SparseKvDispatchDeviceOperation>(
        SparseKvDispatchParams{
            .stripe_chunk = stripe_chunk,
            .max_rows = max_rows,
            .num_links = num_links,
            .core_grid = grid,
            .fabric_config = tt::tt_fabric::GetFabricConfig(),
            .fence_semaphore = fence_semaphore,
            .arrived_semaphore = arrived_semaphore,
            .barrier_semaphore = barrier_semaphore,
            .inbox_semaphore = inbox_semaphore,
            .batch_index = batch_index,
            .batch_slot_num_layers = batch_slot_num_layers,
            .batch_slot_layer_idx = batch_slot_layer_idx,
            .part = part,
            .skip_exchange = skip_exchange,
            .sp_axis = sp_axis,
            .replay = replay,
            .replay_generation = replay_generation,
            .single_program = single_program,
            .history_layers = history_layers,
            .history_layer = history_layer,
            .tp_sharded_queries = tp_sharded_queries,
            .sharded_history = sharded_history},
        SparseKvDispatchInputs{
            .input_tensor = input_tensor,
            .output_tensor = output_tensor,
            .table = table,
            .rank_table = rank_table,
            .inbox = inbox,
            .batch_index_tensor = batch_index_tensor,
            .replay_buffer = replay_buffer,
            .workspace = workspace,
            .history = history,
            .window_start = window_start});
}

}  // namespace ttnn::prim
