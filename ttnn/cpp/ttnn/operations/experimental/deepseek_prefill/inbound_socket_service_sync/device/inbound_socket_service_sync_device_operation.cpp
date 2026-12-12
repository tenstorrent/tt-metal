// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "inbound_socket_service_sync_device_operation.hpp"

#include <optional>
#include <type_traits>

#include <tt-metalium/vocabulary/mesh_coord.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>

#include "ttnn/operation.hpp"
#include "ttnn/tensor/d2d_stream_service.hpp"
#include "ttnn/tensor/tensor_ops.hpp"

using namespace tt::tt_metal;

namespace ttnn::experimental::prim {

InboundSocketServiceSyncOperation::program_factory_t InboundSocketServiceSyncOperation::select_program_factory(
    const operation_attributes_t&, const tensor_args_t&) {
    return InboundSocketServiceSyncProgramFactory{};
}

void InboundSocketServiceSyncOperation::validate_on_program_cache_miss(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    const auto& backing = tensor_args.backing;
    TT_FATAL(
        backing.storage_type() == StorageType::DEVICE, "inbound_socket_service_sync: backing tensor must be on device");
    TT_FATAL(backing.is_allocated(), "inbound_socket_service_sync: backing tensor must be allocated");
    TT_FATAL(args.page_size > 0 && args.num_pages > 0, "inbound_socket_service_sync: backing tensor has no pages");
    TT_FATAL(
        !args.consumed_addrs.empty() && args.service_core_x.size() == args.consumed_addrs.size() &&
            args.service_core_y.size() == args.consumed_addrs.size(),
        "inbound_socket_service_sync: per-coord service state is missing or inconsistent (was the service built with "
        "worker_cores?)");
    TT_FATAL(
        args.extra_page_sizes.size() == tensor_args.extra_backings.size() &&
            args.extra_num_pages.size() == tensor_args.extra_backings.size(),
        "inbound_socket_service_sync: extra backing counts are inconsistent");
    for (size_t i = 0; i < tensor_args.extra_backings.size(); ++i) {
        TT_FATAL(
            tensor_args.extra_backings[i].is_allocated() && args.extra_page_sizes[i] > 0 &&
                args.extra_num_pages[i] > 0,
            "inbound_socket_service_sync: backing tensor {} must be allocated and have pages",
            i + 1);
        const auto* extra_buffer = tensor_args.extra_backings[i].buffer();
        TT_FATAL(
            extra_buffer->is_dram() && extra_buffer->buffer_layout() == tt::tt_metal::TensorMemoryLayout::INTERLEAVED,
            "inbound_socket_service_sync: backing tensor {} must be DRAM interleaved",
            i + 1);
    }
    if (args.metadata_size_bytes > 0) {
        TT_FATAL(
            args.metadata_size_bytes % 4 == 0,
            "inbound_socket_service_sync: metadata_size_bytes must be a multiple of 4 (uint32-aligned), got {}",
            args.metadata_size_bytes);
    }
    if (args.overhang_size_bytes > 0) {
        TT_FATAL(
            tensor_args.extra_backings.empty(),
            "inbound_socket_service_sync: the overhang split is single-tensor only; carry the tail as its own "
            "tensor instead");
        TT_FATAL(
            args.overhang_size_bytes < args.page_size,
            "inbound_socket_service_sync: overhang_size_bytes ({}) must be smaller than the page size ({}); the "
            "overhang is the TAIL of each page, not the whole page",
            args.overhang_size_bytes,
            args.page_size);
        const uint32_t elem_size = backing.element_size();
        const auto& logical = backing.tensor_spec().logical_shape();
        TT_FATAL(
            args.page_size == logical[-1] * elem_size,
            "inbound_socket_service_sync: the overhang split needs one page per row, but page_size={} while the "
            "last dim is {} x {}B = {}B",
            args.page_size,
            logical[-1],
            elem_size,
            logical[-1] * elem_size);
        TT_FATAL(
            args.overhang_size_bytes % elem_size == 0,
            "inbound_socket_service_sync: overhang_size_bytes ({}) must be a whole number of {}B elements",
            args.overhang_size_bytes,
            elem_size);
        // 64B is the widest alignment in play: Blackhole DRAM and PCIe.
        constexpr uint32_t kSplitAlignmentBytes = 64;
        const uint32_t trunk_size_bytes = args.page_size - args.overhang_size_bytes;
        TT_FATAL(
            trunk_size_bytes % kSplitAlignmentBytes == 0 && args.overhang_size_bytes % kSplitAlignmentBytes == 0,
            "inbound_socket_service_sync: both halves of the overhang split must be {}B-aligned, got trunk={}B "
            "overhang={}B (page_size={}B)",
            kSplitAlignmentBytes,
            trunk_size_bytes,
            args.overhang_size_bytes,
            args.page_size);
    }

    if (tensor_args.tokens_out.has_value() || tensor_args.overhang_out.has_value() ||
        tensor_args.metadata_out.has_value() || !tensor_args.extras_out.empty()) {
        const auto specs = compute_output_specs(args, tensor_args);
        // The factory hands the kernel each destination's address and the service's own chips write it, so a
        // same-shaped tensor on another mesh would be left untouched while this mesh scribbled over whatever
        // happens to sit at that address. The generic checks do not catch it: they cover allocation and
        // relative mesh coordinates, not device identity.
        const auto validate_destination_device = [&backing](const std::optional<Tensor>& destination) {
            TT_FATAL(
                !destination.has_value() || destination->device() == backing.device(),
                "inbound_socket_service_sync: every caller-supplied destination must live on the service's mesh "
                "device");
        };
        validate_destination_device(tensor_args.tokens_out);
        validate_destination_device(tensor_args.overhang_out);
        validate_destination_device(tensor_args.metadata_out);
        if (tensor_args.tokens_out.has_value()) {
            TT_FATAL(
                tensor_args.tokens_out->tensor_spec() == specs.front(),
                "inbound_socket_service_sync: tokens_out spec must match the op's first output spec -- the service "
                "backing per-shard spec, less the overhang tail when the split is on (the kernel copies it "
                "page-for-page)");
        }
        if (tensor_args.overhang_out.has_value()) {
            TT_FATAL(
                args.overhang_size_bytes > 0,
                "inbound_socket_service_sync: overhang_out requires overhang_size_bytes > 0; with the split off "
                "there is no second output for it to receive");
            TT_FATAL(
                tensor_args.overhang_out->tensor_spec() == specs[1],
                "inbound_socket_service_sync: overhang_out spec must match the op's second output spec -- the "
                "service backing per-shard spec with its last dim cut down to the overhang tail");
        }
        if (tensor_args.metadata_out.has_value()) {
            TT_FATAL(
                args.metadata_size_bytes > 0,
                "inbound_socket_service_sync: metadata_out requires metadata_size_bytes > 0; the metadata path is "
                "compiled out of the kernel, so nothing would ever be written to it");
            TT_FATAL(
                tensor_args.metadata_out->tensor_spec() == specs.back(),
                "inbound_socket_service_sync: metadata_out spec must be [1, 1, 1, metadata_size_bytes / 4] uint32 "
                "ROW_MAJOR interleaved DRAM");
        }
        if (!tensor_args.extras_out.empty()) {
            TT_FATAL(
                tensor_args.extras_out.size() == tensor_args.extra_backings.size(),
                "inbound_socket_service_sync: extras_out needs one destination per extra segment, got {} for {}",
                tensor_args.extras_out.size(),
                tensor_args.extra_backings.size());
            const size_t first_extra_output = args.overhang_size_bytes > 0 ? 2 : 1;
            for (size_t s = 0; s < tensor_args.extras_out.size(); ++s) {
                validate_destination_device(tensor_args.extras_out[s]);
                TT_FATAL(
                    tensor_args.extras_out[s].tensor_spec() == specs[first_extra_output + s],
                    "inbound_socket_service_sync: extras_out[{}] spec must match that extra segment's backing spec",
                    s);
            }
        }
    }
}

InboundSocketServiceSyncOperation::spec_return_value_t InboundSocketServiceSyncOperation::compute_output_specs(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    std::vector<tt::tt_metal::TensorSpec> specs;
    const auto& backing_spec = tensor_args.backing.tensor_spec();
    if (args.overhang_size_bytes == 0) {
        specs.push_back(backing_spec);
    } else {
        const uint32_t overhang_elems = args.overhang_size_bytes / tensor_args.backing.element_size();
        auto trunk_shape = backing_spec.logical_shape();
        auto overhang_shape = backing_spec.logical_shape();
        trunk_shape[-1] = trunk_shape[-1] - overhang_elems;
        overhang_shape[-1] = overhang_elems;
        specs.emplace_back(trunk_shape, backing_spec.tensor_layout());
        specs.emplace_back(overhang_shape, backing_spec.tensor_layout());
    }
    for (const auto& extra_backing : tensor_args.extra_backings) {
        specs.push_back(extra_backing.tensor_spec());
    }
    // metadata: [1,1,1, metadata_size_bytes/4] uint32 ROW_MAJOR DRAM, replicated.
    if (args.metadata_size_bytes > 0) {
        const ttnn::Shape meta_shape({1u, 1u, 1u, args.metadata_size_bytes / 4u});
        specs.push_back(tt::tt_metal::TensorSpec(
            meta_shape,
            TensorLayout(
                DataType::UINT32, Layout::ROW_MAJOR, MemoryConfig{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM})));
    }
    return specs;
}

InboundSocketServiceSyncOperation::topology_return_value_t InboundSocketServiceSyncOperation::compute_output_topologies(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    const auto& backing_topology = tensor_args.backing.tensor_topology();
    // Without extra segments, an output the op creates takes the backing's topology. A caller-owned destination keeps
    // its own: callers fill one destination from several services (one row block each, as in prefill_runner.py), so a
    // single call's backing describes only the part that call writes.
    if (tensor_args.extra_backings.empty()) {
        const auto topology_of = [&](const std::optional<Tensor>& destination) {
            return destination.has_value() ? destination->tensor_topology() : backing_topology;
        };
        topology_return_value_t topologies{topology_of(tensor_args.tokens_out)};
        if (args.overhang_size_bytes > 0) {
            topologies.push_back(topology_of(tensor_args.overhang_out));
        }
        if (args.metadata_size_bytes > 0) {
            topologies.push_back(topology_of(tensor_args.metadata_out));
        }
        return topologies;
    }
    // Extra segments can carry a different mapper, so each extra output keeps its own backing's topology.
    topology_return_value_t topologies(args.overhang_size_bytes > 0 ? 2 : 1, backing_topology);
    for (const auto& extra_backing : tensor_args.extra_backings) {
        topologies.push_back(extra_backing.tensor_topology());
    }
    if (args.metadata_size_bytes > 0) {
        topologies.push_back(backing_topology);
    }
    return topologies;
}

InboundSocketServiceSyncOperation::tensor_return_value_t InboundSocketServiceSyncOperation::create_output_tensors(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    auto specs = compute_output_specs(args, tensor_args);
    auto* device = tensor_args.backing.device();
    const size_t first_extra_output = args.overhang_size_bytes > 0 ? 2 : 1;
    std::vector<Tensor> outputs;
    outputs.reserve(specs.size());
    for (size_t i = 0; i < specs.size(); ++i) {
        const bool is_tokens = i == 0;
        const bool is_overhang = args.overhang_size_bytes > 0 && i == 1;
        const bool is_metadata = args.metadata_size_bytes > 0 && i + 1 == specs.size();
        const bool is_extra = i >= first_extra_output && i < first_extra_output + tensor_args.extra_backings.size();
        if (is_extra && !tensor_args.extras_out.empty()) {
            outputs.push_back(tensor_args.extras_out[i - first_extra_output]);
        } else if (is_tokens && tensor_args.tokens_out.has_value()) {
            outputs.push_back(*tensor_args.tokens_out);
        } else if (is_overhang && tensor_args.overhang_out.has_value()) {
            outputs.push_back(*tensor_args.overhang_out);
        } else if (is_metadata && tensor_args.metadata_out.has_value()) {
            outputs.push_back(*tensor_args.metadata_out);
        } else {
            outputs.push_back(create_device_tensor(specs[i], device));
        }
    }
    return outputs;
}

}  // namespace ttnn::experimental::prim

namespace ttnn::prim {

namespace {

// Shared launch body. Snapshots the per-coord service state out of `service`,
// then runs the cached device operation. Templated on the service type so the
// same op drains either an H2DStreamService (host->device path) or a
// D2DStreamServiceReceiver (device->device path): both expose the identical
// receiver-side getters (only the address return width differs, absorbed by the
// static_casts below).
template <typename ServiceT>
std::vector<ttnn::Tensor> inbound_socket_service_sync_impl(
    const ServiceT& service,
    uint32_t metadata_size_bytes,
    uint32_t overhang_size_bytes,
    const std::optional<ttnn::Tensor>& tokens_out,
    const std::optional<ttnn::Tensor>& overhang_out,
    const std::optional<ttnn::Tensor>& metadata_out,
    const std::vector<ttnn::Tensor>& extras_out) {
    using OperationType = ttnn::experimental::prim::InboundSocketServiceSyncOperation;

    const auto& backing = service.get_backing_tensor();
    auto* mesh_device = backing.device();
    const auto& mesh_shape = mesh_device->shape();
    TT_FATAL(mesh_shape.dims() == 2, "inbound_socket_service_sync: expects a 2D mesh, got {} dims", mesh_shape.dims());
    const uint32_t num_rows = mesh_shape[0];
    const uint32_t num_cols = mesh_shape[1];

    OperationType::operation_attributes_t attrs;
    attrs.data_ready_sem_addr = static_cast<uint32_t>(service.get_data_ready_sem_addr());
    attrs.page_size = static_cast<uint32_t>(backing.mesh_buffer().page_size());
    attrs.num_pages = static_cast<uint32_t>(backing.mesh_buffer().num_pages());
    std::vector<ttnn::Tensor> extra_backings;
    if constexpr (std::is_same_v<ServiceT, ttnn::D2DStreamServiceReceiver>) {
        const auto& backings = service.get_backing_tensors();
        extra_backings.assign(backings.begin() + 1, backings.end());
        for (const auto& extra_backing : extra_backings) {
            attrs.extra_page_sizes.push_back(static_cast<uint32_t>(extra_backing.mesh_buffer().page_size()));
            attrs.extra_num_pages.push_back(static_cast<uint32_t>(extra_backing.mesh_buffer().num_pages()));
        }
    }
    // launch() builds the outputs before it validates, and create_output_tensors indexes extras_out.
    TT_FATAL(
        extras_out.empty() || extras_out.size() == extra_backings.size(),
        "inbound_socket_service_sync: extras_out needs one destination per extra segment, got {} for {}",
        extras_out.size(),
        extra_backings.size());
    attrs.scratch_cb_index = 0;
    attrs.metadata_size_bytes = metadata_size_bytes;
    attrs.metadata_l1_addr = metadata_size_bytes > 0 ? static_cast<uint32_t>(service.get_metadata_addr()) : 0;
    attrs.overhang_size_bytes = overhang_size_bytes;
    attrs.worker_cores = service.get_worker_cores();
    attrs.mesh_num_cols = num_cols;

    attrs.consumed_addrs.reserve(num_rows * num_cols);
    attrs.service_core_x.reserve(num_rows * num_cols);
    attrs.service_core_y.reserve(num_rows * num_cols);
    for (uint32_t row = 0; row < num_rows; ++row) {
        for (uint32_t col = 0; col < num_cols; ++col) {
            const ttnn::MeshCoordinate coord(row, col);
            // A service over a row block of the mesh, or over this host's chips of a mesh that hosts share, has no
            // state elsewhere; the drain launches on its backing's coordinates only, so those slots are never read.
            if (!service.has_coord(coord)) {
                attrs.consumed_addrs.push_back(0);
                attrs.service_core_x.push_back(0);
                attrs.service_core_y.push_back(0);
                attrs.participates.push_back(0);
                continue;
            }
            attrs.participates.push_back(1);
            attrs.consumed_addrs.push_back(static_cast<uint32_t>(service.get_consumed_counter_addr(coord)));
            const CoreCoord service_logical = service.get_service_core(coord);
            attrs.service_core_x.push_back(static_cast<uint32_t>(service_logical.x));
            attrs.service_core_y.push_back(static_cast<uint32_t>(service_logical.y));
        }
    }

    return ttnn::device_operation::launch<OperationType>(
        attrs,
        OperationType::tensor_args_t{
            backing, std::move(extra_backings), tokens_out, overhang_out, metadata_out, extras_out});
}

}  // namespace

std::vector<ttnn::Tensor> inbound_socket_service_sync(
    const tt::tt_metal::H2DStreamService& service,
    uint32_t metadata_size_bytes,
    uint32_t overhang_size_bytes,
    const std::optional<ttnn::Tensor>& tokens_out,
    const std::optional<ttnn::Tensor>& overhang_out,
    const std::optional<ttnn::Tensor>& metadata_out) {
    return inbound_socket_service_sync_impl(
        service, metadata_size_bytes, overhang_size_bytes, tokens_out, overhang_out, metadata_out, {});
}

std::vector<ttnn::Tensor> inbound_socket_service_sync(
    const ttnn::D2DStreamServiceReceiver& service,
    uint32_t metadata_size_bytes,
    uint32_t overhang_size_bytes,
    const std::optional<ttnn::Tensor>& tokens_out,
    const std::optional<ttnn::Tensor>& overhang_out,
    const std::optional<ttnn::Tensor>& metadata_out,
    const std::vector<ttnn::Tensor>& extras_out) {
    return inbound_socket_service_sync_impl(
        service, metadata_size_bytes, overhang_size_bytes, tokens_out, overhang_out, metadata_out, extras_out);
}

}  // namespace ttnn::prim
