// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "inbound_socket_service_sync_program_factory.hpp"

#include <algorithm>
#include <utility>

#include <tt-metalium/vocabulary/mesh_coord.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>

using namespace tt::tt_metal;

namespace ttnn::experimental::prim {

namespace {

ProgramDescriptor create_descriptor(
    const InboundSocketServiceSyncParams& args,
    const InboundSocketServiceSyncInputs& tensor_args,
    std::vector<Tensor>& outputs,
    const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate) {
    TT_FATAL(
        mesh_dispatch_coordinate.has_value(),
        "inbound_socket_service_sync: the program factory requires a per-device mesh dispatch coordinate");
    const auto& coord = *mesh_dispatch_coordinate;
    const uint32_t idx = coord[0] * args.mesh_num_cols + coord[1];
    TT_FATAL(idx < args.consumed_addrs.size(), "inbound_socket_service_sync: mesh coordinate {} out of range", idx);

    const auto& backing = tensor_args.backing;
    Tensor& tokens_out = outputs[0];
    const bool has_overhang = args.overhang_size_bytes > 0;
    const bool has_metadata = args.metadata_size_bytes > 0;

    // Per-coord service-core targeting (logical -> physical NoC coord).
    auto* mesh_device = backing.device();
    const CoreCoord service_logical(args.service_core_x[idx], args.service_core_y[idx]);
    const CoreCoord service_phys = mesh_device->worker_core_from_logical_core(service_logical);
    const uint32_t consumed_addr = args.consumed_addrs[idx];

    const uint32_t page_size = args.page_size;
    const uint32_t num_pages = args.num_pages;
    const CoreRangeSet worker_crs(args.worker_cores);

    // Enumerate worker cores row-major (y outer, x inner) — must match the
    // service's worker enumeration so per-worker page slices stay stable.
    std::vector<CoreCoord> workers;
    workers.reserve(args.worker_cores.size());
    for (uint32_t y = args.worker_cores.start_coord.y; y <= args.worker_cores.end_coord.y; ++y) {
        for (uint32_t x = args.worker_cores.start_coord.x; x <= args.worker_cores.end_coord.x; ++x) {
            workers.emplace_back(x, y);
        }
    }
    const uint32_t num_workers = static_cast<uint32_t>(workers.size());
    TT_FATAL(num_workers > 0, "inbound_socket_service_sync: worker_cores must contain at least one core");

    auto* backing_buffer = backing.buffer();
    auto* tokens_buffer = tokens_out.buffer();
    Buffer* overhang_buffer = has_overhang ? outputs[1].buffer() : nullptr;
    const size_t num_extra = tensor_args.extra_backings.size();
    const size_t first_extra_output = has_overhang ? 2 : 1;
    Buffer* metadata_buffer = has_metadata ? outputs[first_extra_output + num_extra].buffer() : nullptr;
    uint32_t max_page_size = page_size;
    for (const uint32_t extra_page_size : args.extra_page_sizes) {
        max_page_size = std::max(max_page_size, extra_page_size);
    }

    ProgramDescriptor desc;

    // Single-slot scratch CB, sized to the largest page of any segment, used as
    // per-page staging L1.
    desc.cbs.push_back(CBDescriptor{
        .total_size = max_page_size,
        .core_ranges = worker_crs,
        .format_descriptors = {{CBFormatDescriptor{
            .buffer_index = static_cast<uint8_t>(args.scratch_cb_index),
            .data_format = datatype_to_dataformat_converter(backing.dtype()),
            .page_size = max_page_size,
        }}},
    });

    // CT args (uniform across workers). Base addresses are NOT here — they are
    // runtime BufferBindings.
    KernelDescriptor::CompileTimeArgs ct_args = {
        static_cast<uint32_t>(args.data_ready_sem_addr),
        page_size,
        num_pages,
        args.scratch_cb_index,
        args.metadata_size_bytes,
        static_cast<uint32_t>(args.metadata_l1_addr),
        args.overhang_size_bytes,
    };
    TensorAccessorArgs(*backing_buffer).append_to(ct_args);
    TensorAccessorArgs(*tokens_buffer).append_to(ct_args);
    TensorAccessorArgs(*(has_overhang ? overhang_buffer : tokens_buffer)).append_to(ct_args);
    // Extra segments: count, then one accessor block shared by every extra backing and
    // output. They are all DRAM interleaved, so only the base address and page size differ,
    // and those go in the runtime args.
    ct_args.push_back(static_cast<uint32_t>(num_extra));
    if (num_extra > 0) {
        TensorAccessorArgs(tensor_args.extra_backings[0].mesh_tensor()).append_to(ct_args);
    }
    if (has_metadata) {
        TensorAccessorArgs(*metadata_buffer).append_to(ct_args);
    }

    KernelDescriptor writer;
    writer.kernel_source =
        "ttnn/cpp/ttnn/operations/experimental/deepseek_prefill/inbound_socket_service_sync/device/kernels/"
        "inbound_socket_service_sync_writer.cpp";
    writer.source_type = KernelDescriptor::SourceType::FILE_PATH;
    writer.core_ranges = worker_crs;
    writer.compile_time_args = ct_args;
    writer.config = WriterConfigDescriptor{};

    // Distribute each segment's pages across workers; the leading workers absorb the
    // remainder.
    const auto worker_slice = [num_workers](uint32_t total, uint32_t i) {
        const uint32_t base = total / num_workers;
        const uint32_t remainder = total % num_workers;
        const uint32_t start = (i * base) + std::min(i, remainder);
        return std::pair<uint32_t, uint32_t>{start, start + base + (i < remainder ? 1u : 0u)};
    };
    for (uint32_t i = 0; i < num_workers; ++i) {
        const auto [start_page, end_page] = worker_slice(num_pages, i);

        // Buffer* entries auto-register as BufferBindings (patched on cache
        // hits); the rest are plain uint32 scalars. Order MUST match the
        // kernel's get_arg_val indices.
        std::vector<std::variant<uint32_t, Buffer*>> rt_args = {
            backing_buffer,                         // arg 0: backing base address
            tokens_buffer,                          // arg 1: output base address
            consumed_addr,                          // arg 2: consumed-counter address
            static_cast<uint32_t>(service_phys.x),  // arg 3: service core NoC x
            static_cast<uint32_t>(service_phys.y),  // arg 4: service core NoC y
            start_page,                             // arg 5
            end_page,                               // arg 6
        };
        if (has_overhang) {
            rt_args.emplace_back(overhang_buffer);  // arg 7: overhang output base address
        } else {
            rt_args.emplace_back(uint32_t{0});
        }
        if (has_metadata) {
            rt_args.emplace_back(metadata_buffer);  // arg 8: metadata output base address
        } else {
            rt_args.emplace_back(uint32_t{0});
        }
        // 9 + 6*s: extra segment s [backing base, output base, page size, aligned page size,
        // start_page, end_page].
        for (size_t s = 0; s < num_extra; ++s) {
            const auto [seg_start, seg_end] = worker_slice(args.extra_num_pages[s], i);
            Buffer* seg_backing = tensor_args.extra_backings[s].buffer();
            rt_args.emplace_back(seg_backing);
            rt_args.emplace_back(outputs[first_extra_output + s].buffer());
            rt_args.emplace_back(args.extra_page_sizes[s]);
            rt_args.emplace_back(static_cast<uint32_t>(seg_backing->aligned_page_size()));
            rt_args.emplace_back(seg_start);
            rt_args.emplace_back(seg_end);
        }
        writer.emplace_runtime_args(workers[i], rt_args);
    }

    desc.kernels.push_back(std::move(writer));
    return desc;
}

}  // namespace

tt::tt_metal::WorkloadDescriptor InboundSocketServiceSyncProgramFactory::create_workload_descriptor(
    const InboundSocketServiceSyncParams& args,
    const InboundSocketServiceSyncInputs& tensor_args,
    std::vector<Tensor>& outputs,
    const ttnn::MeshCoordinateRangeSet& tensor_coords) {
    tt::tt_metal::WorkloadDescriptor workload;
    for (const auto& coord : tensor_coords.coords()) {
        const uint32_t idx = coord[0] * args.mesh_num_cols + coord[1];
        if (!args.participates.empty() && (idx >= args.participates.size() || args.participates[idx] == 0)) {
            continue;
        }
        workload.programs.push_back(
            {ttnn::MeshCoordinateRange(coord), create_descriptor(args, tensor_args, outputs, coord)});
    }
    return workload;
}

}  // namespace ttnn::experimental::prim
