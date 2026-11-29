// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "sparse_kv_dispatch_device_operation.hpp"

#include <tt-metalium/utils/math.hpp>

#include "ttnn/device_operation.hpp"
#include "ttnn/operations/ccl/common/host/ccl_topology_utils.hpp"
#include "ttnn/operations/experimental/sparse_kv_push/common/sparse_kv_push_common.hpp"
#include "ttnn/operations/experimental/sparse_kv_push/common/kernels/sparse_push_constants.hpp"
#include "ttnn/operations/experimental/sparse_kv_push/dispatch/device/kernels/kvd_common.hpp"

namespace ttnn::operations::experimental::sparse_kv_push {

KvDispatchMesh kv_dispatch_mesh(tt::tt_metal::distributed::MeshDevice* mesh_device, uint32_t num_links) {
    const auto shape = mesh_device->shape();
    TT_FATAL(shape.dims() == 2, "sparse_kv_dispatch needs a 2D mesh, got {}", shape);
    KvDispatchMesh m{.rows = shape[0], .cols = shape[1]};
    // An axis is a ring when chip (0, 0)'s neighbour the minus way is the axis' last chip.
    const auto dirs = fabric_directions(mesh_device, tt::tt_metal::distributed::MeshCoordinate(0, 0), num_links);
    for (const auto& d : dirs) {
        if (m.cols >= 3 && d.neighbor[0] == 0 && d.neighbor[1] == m.cols - 1) {
            m.wrap_x = true;
        }
        if (m.rows >= 3 && d.neighbor[1] == 0 && d.neighbor[0] == m.rows - 1) {
            m.wrap_y = true;
        }
    }
    return m;
}

namespace {
namespace CMAKE_UNIQUE_NAMESPACE {

void check_semaphores(const SparseKvDispatchParams& p, tt::tt_metal::distributed::MeshDevice* mesh_device) {
    TT_FATAL(
        p.fence_semaphore && p.arrived_semaphore && p.credit_semaphore && p.inbox_semaphore,
        "sparse_kv_dispatch needs its four persistent semaphores");
    for (const auto* s : {&*p.fence_semaphore, &*p.arrived_semaphore, &*p.credit_semaphore, &*p.inbox_semaphore}) {
        TT_FATAL(s->device() == mesh_device, "sparse_kv_dispatch semaphores must be on the input's mesh device");
        const auto [cores, buffer_type] = s->attribute_values();
        TT_FATAL(cores.contains(p.core_grid), "sparse_kv_dispatch semaphores must cover its core grid {}", p.core_grid);
    }
    const uint32_t f = p.fence_semaphore->address(), ar = p.arrived_semaphore->address(),
                   c = p.credit_semaphore->address(), i = p.inbox_semaphore->address();
    TT_FATAL(f != ar && f != c && f != i && ar != c && ar != i && c != i, "sparse_kv_dispatch semaphores must differ");
}

void validate_runtime(const SparseKvDispatchParams& p, const SparseKvDispatchInputs& t) {
    auto* mesh_device = t.input_tensor.device();
    for (const Tensor* x : {&t.input_tensor, &t.output_tensor, &t.table, &t.inbox}) {
        TT_FATAL(x->buffer() != nullptr && x->device() == mesh_device, "sparse_kv_dispatch tensors must be on device");
    }
    check_semaphores(p, mesh_device);
    if (t.batch_index_tensor.has_value()) {
        TT_FATAL(
            t.batch_index_tensor->buffer() != nullptr && t.batch_index_tensor->device() == mesh_device,
            "sparse_kv_dispatch batch_index_tensor must be allocated on the input's mesh device");
    }
    // the kernels address rows as pages: one page a row, row-major
    for (const Tensor* x : {&t.input_tensor, &t.output_tensor}) {
        TT_FATAL(
            x->layout() == Layout::ROW_MAJOR && x->buffer()->num_pages() == x->padded_shape()[0] * x->padded_shape()[2],
            "sparse_kv_dispatch input and output must be ROW_MAJOR with one page a row");
    }
    // arriving slices land in the inbox while this chip's senders still read the table: they must not overlap
    const auto* tb = t.table.buffer();
    const auto* ib = t.inbox.buffer();
    TT_FATAL(
        tb->buffer_type() != ib->buffer_type() ||  // (an L1 inbox and a DRAM table cannot overlap)
            tb->address() + tb->aligned_size_per_bank() <= ib->address() ||
            ib->address() + ib->aligned_size_per_bank() <= tb->address(),
        "sparse_kv_dispatch table and inbox must not overlap");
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
        p.max_rows % (n * p.stripe_chunk) == 0,
        "sparse_kv_dispatch max_rows must be whole slabs ({})",
        n * p.stripe_chunk);
    TT_FATAL(p.max_rows <= kvd::kMaxRows, "sparse_kv_dispatch supports at most {} rows", kvd::kMaxRows);
    TT_FATAL(p.num_links >= 1 && p.num_links <= 2, "sparse_kv_dispatch supports 1 or 2 links");
    TT_FATAL(p.sp_axis <= 1, "sparse_kv_dispatch sp_axis must be 0 or 1, got {}", p.sp_axis);
    TT_FATAL(p.replay <= 2, "sparse_kv_dispatch replay must be 0 (off), 1 (record) or 2 (replay), got {}", p.replay);
    TT_FATAL(p.replay == 0 || t.replay_buffer.has_value(), "sparse_kv_dispatch replay needs replay_buffer");
    TT_FATAL(
        p.replay != 2 || p.skip_exchange, "sparse_kv_dispatch replay=2 needs skip_exchange (an earlier call's slices)");
    if (p.replay != 0) {
        const auto& rb = *t.replay_buffer;
        TT_FATAL(
            rb.buffer()->buffer_type() == tt::tt_metal::BufferType::DRAM && rb.buffer()->page_size() == 4096 &&
                rb.buffer()->size() >=
                    16 * sparse_kv_dispatch_replay_entries(
                             p.max_rows, p.stripe_chunk, t.input_tensor.device()->shape().mesh_size()),
            "sparse_kv_dispatch replay_buffer: not a sparse_kv_dispatch_replay_spec tensor");
    }
    TT_FATAL(p.part <= 2, "sparse_kv_dispatch part must be 0 (ALL), 1 (PREFIX) or 2 (REST), got {}", p.part);
    // the fewest cores: a TX and a worker a port of the most ports a chip has (the factory picks K to fit)
    const uint32_t port_cores = kvd3_min_port_cores(kv_dispatch_mesh(mesh_device, p.num_links), p.num_links);
    TT_FATAL(
        p.core_grid.num_cores() >= port_cores,
        "sparse_kv_dispatch needs {} cores, core_grid has {}",
        port_cores,
        p.core_grid.num_cores());
    const auto routes = fabric_routes(mesh_device, p.num_links);
    TT_FATAL(routes.ok(), "sparse_kv_dispatch cannot route: {}", routes.problem);
    const auto mesh = kv_dispatch_mesh(mesh_device, p.num_links);
    TT_FATAL(mesh.cols >= 2 && mesh.rows >= 2, "sparse_kv_dispatch needs a 2D mesh of at least 2x2");
    // entry fields: hops are 3 bits (an axis of at most 8 chips), generations 4 bits
    TT_FATAL(
        mesh.cols <= 8 && mesh.rows <= 8 && mesh.gmax() <= 15, "sparse_kv_dispatch supports axes of up to 8 chips");
    // every chip's fabric directions must reach distinct neighbours (a 2-chip torus axis has two links to one chip,
    // which the slice exchange's first-hop ports cannot tell apart)
    for (const auto& c : tt::tt_metal::distributed::MeshCoordinateRange(mesh_device->shape())) {
        const auto dirs = fabric_directions(mesh_device, c, p.num_links);
        for (size_t i = 0; i < dirs.size(); ++i) {
            for (size_t j = i + 1; j < dirs.size(); ++j) {
                TT_FATAL(
                    dirs[i].neighbor != dirs[j].neighbor,
                    "sparse_kv_dispatch: chip {} reaches one neighbour two ways",
                    c);
            }
        }
    }
    TT_FATAL(
        t.input_tensor.padded_shape()[2] >= p.max_rows / n,
        "sparse_kv_dispatch input needs at least {} rows per chip and slot",
        p.max_rows / n);

    TT_FATAL(
        ttnn::operations::ccl::common::tensor_dim_shard_factor(t.input_tensor, 2) == n,
        "sparse_kv_dispatch input must be sharded over its rows across every chip");
    const auto& out_shape = t.output_tensor.padded_shape();
    TT_FATAL(
        out_shape[0] == 1 && out_shape[1] == 1,
        "sparse_kv_dispatch output must be [1, 1, rows, width] (sparse_kv_dispatch_output_spec), got {}",
        out_shape);
    TT_FATAL(
        t.output_tensor.buffer()->aligned_page_size() == t.input_tensor.buffer()->aligned_page_size(),
        "sparse_kv_dispatch output and input row pages differ");
    const uint32_t slot = inbox_slot_bytes(p.max_rows, p.stripe_chunk, n);
    TT_FATAL(
        t.inbox.buffer()->num_pages() == n && t.inbox.buffer()->aligned_page_size() == slot &&
            t.table.buffer()->num_pages() == n && t.table.buffer()->aligned_page_size() == slot,
        "sparse_kv_dispatch table and inbox must be {} pages of {} B (sparse_push_plan's table)",
        n,
        slot);
    const auto& rank_shape = t.rank_table.padded_shape();
    TT_FATAL(
        t.rank_table.dtype() == DataType::UINT32 && rank_shape[2] == 1 + p.max_rows / p.stripe_chunk &&
            rank_shape[3] == rank_table_page_words(p.stripe_chunk),
        "sparse_kv_dispatch rank_table must be sparse_push_plan's rank table for this cache, got {}",
        rank_shape);
    if (t.batch_index_tensor.has_value()) {
        TT_FATAL(
            t.batch_index_tensor->dtype() == DataType::UINT32 && t.batch_index_tensor->logical_volume() == 1,
            "sparse_kv_dispatch batch_index_tensor must be one UINT32");
    }
    validate_runtime(p, t);
}

}  // namespace CMAKE_UNIQUE_NAMESPACE
}  // namespace

using namespace CMAKE_UNIQUE_NAMESPACE;

ttsl::hash::hash_t SparseKvDispatchDeviceOperation::compute_program_hash(
    const SparseKvDispatchParams& p, const SparseKvDispatchInputs& t) {
    const auto batch_spec = t.batch_index_tensor.has_value()
                                ? std::optional<tt::tt_metal::TensorSpec>(t.batch_index_tensor->tensor_spec())
                                : std::nullopt;
    return tt::tt_metal::operation::hash_operation<SparseKvDispatchDeviceOperation>(
        ttsl::hash::hash_objects_with_default_seed(
            p.stripe_chunk,
            p.max_rows,
            p.num_links,
            p.rows_per_packet,
            p.single_program,
            p.core_grid,
            p.fabric_config,
            t.input_tensor.device()->shape(),
            t.input_tensor.device()->get_device_ids(),  // (the chips in mesh order: placement and destinations)
            t.input_tensor.tensor_spec(),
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

}  // namespace ttnn::operations::experimental::sparse_kv_push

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
    const GlobalSemaphore& credit_semaphore,
    const GlobalSemaphore& inbox_semaphore,
    uint32_t num_links,
    uint32_t rows_per_packet,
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
    bool single_program) {
    using namespace ttnn::operations::experimental::sparse_kv_push;
    auto* mesh_device = input_tensor.device();
    TT_FATAL(mesh_device != nullptr, "sparse_kv_dispatch input must be on device");
    const auto grid = core_grid.value_or(mesh_device->worker_cores(
        tt::tt_metal::HalProgrammableCoreType::TENSIX, mesh_device->get_sub_device_ids().at(0)));
    return ttnn::device_operation::launch<SparseKvDispatchDeviceOperation>(
        SparseKvDispatchParams{
            .stripe_chunk = stripe_chunk,
            .max_rows = max_rows,
            .num_links = num_links,
            .rows_per_packet = rows_per_packet,
            .core_grid = grid,
            .fabric_config = tt::tt_fabric::GetFabricConfig(),
            .fence_semaphore = fence_semaphore,
            .arrived_semaphore = arrived_semaphore,
            .credit_semaphore = credit_semaphore,
            .inbox_semaphore = inbox_semaphore,
            .batch_index = batch_index,
            .batch_slot_num_layers = batch_slot_num_layers,
            .batch_slot_layer_idx = batch_slot_layer_idx,
            .part = part,
            .skip_exchange = skip_exchange,
            .sp_axis = sp_axis,
            .replay = replay,
            .replay_generation = replay_generation,
            .single_program = single_program},
        SparseKvDispatchInputs{
            .input_tensor = input_tensor,
            .output_tensor = output_tensor,
            .table = table,
            .rank_table = rank_table,
            .inbox = inbox,
            .batch_index_tensor = batch_index_tensor,
            .replay_buffer = replay_buffer});
}

}  // namespace ttnn::prim
