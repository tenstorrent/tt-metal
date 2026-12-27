// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <functional>
#include <type_traits>
#include <vector>
#include "outbound_socket_service_sync_device_operation.hpp"

#include <internal/disaggregation/layer_ack_decoder.hpp>
#include <tt-metalium/vocabulary/mesh_coord.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>

#include "ttnn/device_operation.hpp"
#include "ttnn/operation.hpp"
#include "ttnn/tensor/d2d_stream_service.hpp"
#include "ttnn/services/d2h_socket_service.hpp"

using namespace tt::tt_metal;

namespace ttnn::experimental::prim {

namespace {

// Each buffer in one tensor slot: the cached program binds every base address to the slot that held it on this call,
// so an aliased call would leave a cache entry that patches two addresses from one slot on later hits. Checked on hits
// too, since a hit's buffers are new.
void check_distinct_buffers(const OutboundSocketServiceSyncInputs& tensor_args) {
    std::vector<const Buffer*> slots;
    for (const auto* t :
         {tensor_args.input ? &*tensor_args.input : nullptr,
          tensor_args.backing ? &*tensor_args.backing : nullptr,
          tensor_args.metadata ? &*tensor_args.metadata : nullptr}) {
        if (t != nullptr) {
            slots.push_back(t->buffer());
        }
    }
    for (const auto& t : tensor_args.extra_inputs) {
        slots.push_back(t.buffer());
    }
    for (const auto& t : tensor_args.extra_backings) {
        slots.push_back(t.buffer());
    }
    std::sort(slots.begin(), slots.end(), std::less<>{});
    TT_FATAL(
        std::adjacent_find(slots.begin(), slots.end()) == slots.end(),
        "outbound_socket_service_sync: a buffer is passed in more than one tensor slot (an input that is also a "
        "backing, the metadata or another segment); pass distinct tensors");
}

}  // namespace

void OutboundSocketServiceSyncOperation::validate_on_program_cache_miss(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    TT_FATAL(
        tensor_args.input.has_value() == tensor_args.backing.has_value() &&
            tensor_args.input.has_value() == !args.metadata_only,
        "outbound_socket_service_sync: pass an input and a backing tensor unless metadata_only");
    TT_FATAL(
        !args.metadata_only || (tensor_args.metadata.has_value() && tensor_args.extra_inputs.empty()),
        "outbound_socket_service_sync: metadata_only takes a metadata tensor and no extra inputs");
    // The tensor that fixes the mesh: the backing, or the metadata record when there is no payload.
    const Tensor& anchor = args.metadata_only ? *tensor_args.metadata : *tensor_args.backing;
    TT_FATAL(
        anchor.storage_type() == StorageType::DEVICE && anchor.is_allocated(),
        "outbound_socket_service_sync: {} tensor must be allocated on device",
        args.metadata_only ? "metadata" : "backing");
    if (!args.metadata_only) {
        const auto& input = *tensor_args.input;
        const auto& backing = *tensor_args.backing;
        TT_FATAL(
            input.storage_type() == StorageType::DEVICE,
            "outbound_socket_service_sync: input tensor must be on device");
        TT_FATAL(input.is_allocated(), "outbound_socket_service_sync: input tensor must be allocated");
        TT_FATAL(
            input.tensor_spec() == backing.tensor_spec(),
            "outbound_socket_service_sync: input tensor spec must match the sender backing per-shard spec (the "
            "kernel copies it page-for-page)");
        // The writer runs on the backing's mesh and reads every input by address, so a tensor on
        // another mesh would read unrelated memory.
        TT_FATAL(
            input.device() == backing.device(),
            "outbound_socket_service_sync: input tensor must be on the sender backing's mesh device");
    }
    TT_FATAL(args.page_size > 0 && args.num_pages > 0, "outbound_socket_service_sync: backing tensor has no pages");
    TT_FATAL(
        args.coords != nullptr && !args.coords->data_ready_addrs.empty() &&
            args.coords->service_cores.size() == args.coords->data_ready_addrs.size(),
        "outbound_socket_service_sync: per-coord sender-service state is missing or inconsistent (was the service "
        "built with sender_worker_cores?)");
    TT_FATAL(
        args.metadata_ring_slots <= 1 || args.coords->termination_addrs.size() == args.coords->data_ready_addrs.size(),
        "outbound_socket_service_sync: the metadata ring needs every coord's control words");
    TT_FATAL(
        tensor_args.extra_inputs.size() == tensor_args.extra_backings.size() &&
            args.extra_page_sizes.size() == tensor_args.extra_inputs.size() &&
            args.extra_num_pages.size() == tensor_args.extra_inputs.size(),
        "outbound_socket_service_sync: extra input / backing counts are inconsistent");
    uint32_t max_page_size = args.page_size;
    for (size_t i = 0; i < tensor_args.extra_inputs.size(); ++i) {
        const auto& extra_input = tensor_args.extra_inputs[i];
        const auto& extra_backing = tensor_args.extra_backings[i];
        TT_FATAL(
            extra_input.storage_type() == StorageType::DEVICE && extra_input.is_allocated(),
            "outbound_socket_service_sync: input tensor {} must be allocated on device",
            i + 1);
        TT_FATAL(
            extra_input.tensor_spec() == extra_backing.tensor_spec(),
            "outbound_socket_service_sync: input tensor {} spec must match the sender backing per-shard spec",
            i + 1);
        TT_FATAL(
            extra_input.device() == anchor.device(),
            "outbound_socket_service_sync: input tensor {} must be on the sender backing's mesh device",
            i + 1);
        const auto* extra_buffer = extra_backing.buffer();
        TT_FATAL(
            extra_buffer != nullptr && extra_buffer->is_dram() &&
                extra_buffer->buffer_layout() == tt::tt_metal::TensorMemoryLayout::INTERLEAVED,
            "outbound_socket_service_sync: backing tensor {} must be DRAM interleaved",
            i + 1);
        TT_FATAL(
            args.extra_page_sizes[i] > 0 && args.extra_num_pages[i] > 0,
            "outbound_socket_service_sync: backing tensor {} has no pages",
            i + 1);
        max_page_size = std::max(max_page_size, args.extra_page_sizes[i]);
    }
    if (args.metadata_only) {
        TT_FATAL(args.metadata_size_bytes > 0, "outbound_socket_service_sync: metadata_only requires metadata");
    }
    if (args.metadata_size_bytes > 0) {
        TT_FATAL(
            args.metadata_size_bytes % 4 == 0,
            "outbound_socket_service_sync: metadata_size_bytes must be a multiple of 4 (uint32-aligned), got {}",
            args.metadata_size_bytes);
        TT_FATAL(
            args.metadata_size_bytes <= max_page_size,
            "outbound_socket_service_sync: metadata_size_bytes ({}) exceeds the largest per-shard page_size ({}); the "
            "metadata blob is staged through the page-sized scratch CB and would overrun it",
            args.metadata_size_bytes,
            max_page_size);
        TT_FATAL(
            tensor_args.metadata.has_value() && tensor_args.metadata->is_allocated(),
            "outbound_socket_service_sync: metadata_size_bytes > 0 requires an allocated metadata tensor");
        TT_FATAL(
            tensor_args.metadata->device() == anchor.device(),
            "outbound_socket_service_sync: metadata tensor must be on the sender backing's mesh device");
        TT_FATAL(
            args.coords->metadata_addrs.size() == args.coords->data_ready_addrs.size(),
            "outbound_socket_service_sync: per-coord metadata addresses are inconsistent");
    }
    check_distinct_buffers(tensor_args);
}

// Cache hit: the hash fixes the attributes, the per-coord table and every tensor spec, which the miss checked. A hit's
// tensors are new, so only that they are allocated on the cached mesh and in distinct buffers is re-checked.
void OutboundSocketServiceSyncOperation::validate_on_program_cache_hit(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    const Tensor& anchor = args.metadata_only ? *tensor_args.metadata : *tensor_args.backing;
    const auto check = [&anchor](const Tensor& t, const char* role) {
        TT_FATAL(
            t.storage_type() == StorageType::DEVICE && t.is_allocated() && t.device() == anchor.device(),
            "outbound_socket_service_sync: {} tensor must be allocated on the sender backing's mesh device",
            role);
    };
    check(anchor, args.metadata_only ? "metadata" : "backing");
    if (!args.metadata_only) {
        check(*tensor_args.input, "input");
    }
    if (args.metadata_size_bytes > 0 && !args.metadata_only) {
        check(*tensor_args.metadata, "metadata");
    }
    for (const auto& t : tensor_args.extra_inputs) {
        check(t, "extra input");
    }
    check_distinct_buffers(tensor_args);
}

// The per-coord table hashes once in the service, so a launch hashes one word for it, not every chip's state. As with
// any custom hash, the cache keys on the 64-bit value alone (no exact comparison of the attributes).
ttsl::hash::hash_t OutboundSocketServiceSyncOperation::compute_program_hash(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    const auto spec_of = [](const std::optional<Tensor>& t) {
        return t.has_value() ? std::optional<TensorSpec>(t->tensor_spec()) : std::nullopt;
    };
    std::vector<TensorSpec> extra_specs;
    extra_specs.reserve(tensor_args.extra_inputs.size() + tensor_args.extra_backings.size());
    for (const auto& t : tensor_args.extra_inputs) {
        extra_specs.push_back(t.tensor_spec());
    }
    for (const auto& t : tensor_args.extra_backings) {
        extra_specs.push_back(t.tensor_spec());
    }
    return tt::tt_metal::operation::hash_operation<OutboundSocketServiceSyncOperation>(
        args.page_size,
        args.num_pages,
        args.extra_page_sizes,
        args.extra_num_pages,
        args.scratch_cb_index,
        args.metadata_size_bytes,
        args.metadata_only,
        args.ack_layer,
        args.worker_cores,
        args.coords != nullptr ? args.coords->hash : 0,
        args.metadata_ring_slots,
        args.metadata_slot_stride,
        args.metadata_data_offset,
        spec_of(tensor_args.input),
        spec_of(tensor_args.backing),
        spec_of(tensor_args.metadata),
        extra_specs);
}

OutboundSocketServiceSyncOperation::spec_return_value_t OutboundSocketServiceSyncOperation::compute_output_specs(
    const operation_attributes_t&, const tensor_args_t& tensor_args) {
    // The op fills the service-owned backing in place; its spec is the output spec.
    // Metadata-only has no backing: the output is the metadata record, also in place.
    return tensor_args.backing.has_value() ? tensor_args.backing->tensor_spec() : tensor_args.metadata->tensor_spec();
}

OutboundSocketServiceSyncOperation::topology_return_value_t OutboundSocketServiceSyncOperation::compute_output_topologies(
    const operation_attributes_t&, const tensor_args_t& tensor_args) {
    // Empty keeps the default. With extra inputs the default would merge their placements into
    // the output, which aliases the backing, so pin it to the backing's own topology.
    if (tensor_args.extra_inputs.empty()) {
        return {};
    }
    return {tensor_args.backing->tensor_topology()};
}

OutboundSocketServiceSyncOperation::tensor_return_value_t OutboundSocketServiceSyncOperation::create_output_tensors(
    const operation_attributes_t&, const tensor_args_t& tensor_args) {
    // In-place: hand back the existing sender backing tensor (no new allocation). The
    // writer kernel writes into its buffer via a BufferBinding.
    return tensor_args.backing.has_value() ? *tensor_args.backing : *tensor_args.metadata;
}

}  // namespace ttnn::experimental::prim

namespace ttnn::prim {

// Shared launch body, templated on the service type (mirrors inbound_socket_service_sync).
// D2DStreamServiceSender and D2HStreamService expose the same sender-side getters, so one
// path drives both. Modes:
//   * input + metadata : copy input into the service backing tensor and forward metadata.
//   * input only       : copy input into the backing tensor (no metadata).
//   * metadata only    : no backing/DRAM payload (D2H global_spec=None); forward the record.
template <typename ServiceT>
ttnn::Tensor outbound_socket_service_sync_impl(
    const ServiceT& service,
    const std::optional<ttnn::Tensor>& input,
    const std::optional<ttnn::Tensor>& metadata,
    const std::vector<ttnn::Tensor>& extra_inputs = {},
    std::optional<uint32_t> ack_layer = std::nullopt) {
    using OperationType = ttnn::experimental::prim::OutboundSocketServiceSyncOperation;
    TT_FATAL(
        input.has_value() || metadata.has_value(),
        "outbound_socket_service_sync: pass an input (backing) tensor, metadata, or both");
    const bool metadata_only = !input.has_value();
    // Tensor mode copies input -> the service backing tensor (page geometry from the
    // backing). Metadata-only has no input or backing: the record supplies the page geometry,
    // and the op gets only the metadata tensor (also its output).
    const ttnn::Tensor& backing = metadata_only ? *metadata : service.get_backing_tensor();
    const ttnn::Tensor& input_t = metadata_only ? *metadata : *input;
    auto* mesh_device = backing.device();
    const auto& mesh_shape = mesh_device->shape();
    TT_FATAL(mesh_shape.dims() == 2, "outbound_socket_service_sync: expects a 2D mesh, got {} dims", mesh_shape.dims());
    const uint32_t num_rows = mesh_shape[0];
    const uint32_t num_cols = mesh_shape[1];
    OperationType::operation_attributes_t attrs;
    attrs.page_size = static_cast<uint32_t>(backing.mesh_buffer().page_size());
    attrs.num_pages = static_cast<uint32_t>(backing.mesh_buffer().num_pages());
    attrs.metadata_size_bytes =
        metadata.has_value() ? static_cast<uint32_t>(metadata->logical_shape()[-1] * sizeof(uint32_t)) : 0;
    std::vector<ttnn::Tensor> extra_backings;
    if constexpr (std::is_same_v<ServiceT, ttnn::D2DStreamServiceSender>) {
        // The persistent sender would otherwise reuse the previous transfer's live count.
        TT_FATAL(
            service.get_packed_chunks() == 1 || attrs.metadata_size_bytes == service.get_metadata_size_bytes(),
            "outbound_socket_service_sync: packed D2D requires the full metadata record ({} B), got {} B",
            service.get_metadata_size_bytes(),
            attrs.metadata_size_bytes);
        const auto& backings = service.get_backing_tensors();
        TT_FATAL(
            extra_inputs.size() + 1 == backings.size(),
            "outbound_socket_service_sync: the sender streams {} tensors but {} inputs were passed",
            backings.size(),
            extra_inputs.size() + 1);
        extra_backings.assign(backings.begin() + 1, backings.end());
        for (const auto& extra_backing : extra_backings) {
            attrs.extra_page_sizes.push_back(static_cast<uint32_t>(extra_backing.mesh_buffer().page_size()));
            attrs.extra_num_pages.push_back(static_cast<uint32_t>(extra_backing.mesh_buffer().num_pages()));
        }
    } else {
        TT_FATAL(extra_inputs.empty(), "outbound_socket_service_sync: extra inputs are D2D-only");
    }
    attrs.scratch_cb_index = 0;
    attrs.metadata_only = metadata_only;
    if (metadata.has_value()) {
        // The service sized its metadata buffer (D2D) or ring slot (D2H) for its configured size,
        // so a larger blob would overrun the neighbouring L1.
        uint32_t service_metadata_size_bytes = 0;
        if constexpr (std::is_same_v<ServiceT, ttnn::D2DStreamServiceSender>) {
            service_metadata_size_bytes = service.get_metadata_size_bytes();
        } else {
            service_metadata_size_bytes = static_cast<uint32_t>(service.metadata_size_bytes());
        }
        TT_FATAL(
            attrs.metadata_size_bytes <= service_metadata_size_bytes,
            "outbound_socket_service_sync: metadata ({} B) exceeds the service's configured metadata_size_bytes ({})",
            attrs.metadata_size_bytes,
            service_metadata_size_bytes);
    }
    attrs.worker_cores = service.get_worker_cores();
    const bool has_metadata = attrs.metadata_size_bytes > 0;
    if constexpr (std::is_same_v<ServiceT, tt::tt_metal::D2HStreamService>) {
        if (has_metadata) {
            attrs.metadata_ring_slots = service.get_metadata_ring_slots();
            attrs.metadata_slot_stride = service.get_metadata_slot_stride();
            attrs.metadata_data_offset = service.get_metadata_data_offset();
        }
        if (ack_layer) {
            TT_FATAL(
                metadata_only && attrs.metadata_ring_slots > 1 &&
                    service.metadata_size_bytes() == sizeof(tt::tt_metal::internal::TaggedAckRecord),
                "outbound_socket_service_sync: ack_layer requires a 20-byte metadata-only D2H ring");
            TT_FATAL(
                attrs.metadata_size_bytes == sizeof(tt::tt_metal::internal::AckIdentity) && attrs.num_pages == 1 &&
                    metadata->dtype() == DataType::UINT32 && metadata->layout() == Layout::ROW_MAJOR,
                "outbound_socket_service_sync: ack_layer requires one row of three uint32 words");
            attrs.ack_layer = ack_layer;
        }
    }
    attrs.coords = service.get_sender_coord_table();
    TT_FATAL(
        attrs.coords->num_cols == num_cols && attrs.coords->data_ready_addrs.size() == num_rows * num_cols,
        "outbound_socket_service_sync: the service's per-coord table does not cover the {}x{} mesh",
        num_rows,
        num_cols);
    return ttnn::device_operation::launch<OperationType>(
        attrs,
        OperationType::tensor_args_t{
            metadata_only ? std::nullopt : std::optional<ttnn::Tensor>(input_t),
            metadata_only ? std::nullopt : std::optional<ttnn::Tensor>(backing),
            metadata,
            extra_inputs,
            std::move(extra_backings)});
}

ttnn::Tensor outbound_socket_service_sync(
    const ttnn::D2DStreamServiceSender& service,
    const ttnn::Tensor& input,
    const std::optional<ttnn::Tensor>& metadata) {
    return outbound_socket_service_sync_impl(service, input, metadata);
}
std::vector<ttnn::Tensor> outbound_socket_service_sync(
    const ttnn::D2DStreamServiceSender& service,
    const std::vector<ttnn::Tensor>& inputs,
    const std::optional<ttnn::Tensor>& metadata) {
    TT_FATAL(!inputs.empty(), "outbound_socket_service_sync: inputs must not be empty");
    outbound_socket_service_sync_impl(
        service, inputs.front(), metadata, std::vector<ttnn::Tensor>(inputs.begin() + 1, inputs.end()));
    return service.get_backing_tensors();
}
ttnn::Tensor outbound_socket_service_sync(
    const tt::tt_metal::D2HStreamService& service,
    const std::optional<ttnn::Tensor>& input,
    const std::optional<ttnn::Tensor>& metadata,
    std::optional<uint32_t> ack_layer) {
    return outbound_socket_service_sync_impl(service, input, metadata, {}, ack_layer);
}

}  // namespace ttnn::prim
