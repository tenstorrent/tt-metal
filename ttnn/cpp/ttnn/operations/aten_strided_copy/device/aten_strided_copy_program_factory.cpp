// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_strided_copy_program_factory.hpp"

#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#include <tt-metalium/constants.hpp>
#include <tt-metalium/hal.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/mesh_workload.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <tt-metalium/tile.hpp>

#include "aten_strided_copy_planner.hpp"
#include "kernels/aten_strided_copy_args.hpp"

namespace ttnn::operations::aten_strided_copy {

using namespace tt::tt_metal;

namespace {

constexpr const char* kAscKernelDir = "ttnn/cpp/ttnn/operations/aten_strided_copy/device/kernels/";

Buffer* role_buffer(TensorRole role, const Tensor& src, const Tensor& output) {
    return role == TensorRole::SRC ? src.buffer() : output.buffer();
}

tt::DataFormat cb_format(CbFormat format, DataType dtype) {
    if (format == CbFormat::TRANSPOSE_FORMAT && dtype == DataType::BFLOAT16) {
        return tt::DataFormat::UInt16;  // _transpose_compute_format: bit patterns through unpack / DEST / pack
    }
    return cb_dataformat_for(dtype);
}

}  // namespace

ProgramDescriptor AtenStridedCopyProgramFactory::create_descriptor(
    const AtenStridedCopyParams& params, const AtenStridedCopyInputs& inputs, Tensor& output) {
    TT_FATAL(
        ::aten_strided_copy::cb::LAST < hal::get_num_dataflow_buffers(),
        "aten_strided_copy: circular-buffer id {} exceeds the {} circular buffers of this architecture",
        ::aten_strided_copy::cb::LAST,
        hal::get_num_dataflow_buffers());
    const Tensor& src = inputs.src;
    const auto solved = solve_plan(plan_inputs(params, src));
    const Plan& plan = *solved;
    TT_FATAL(
        plan.tensor_out_tiles == output.buffer()->num_pages(),
        "aten_strided_copy: plan covers {} output tiles, the output has {} pages",
        plan.tensor_out_tiles,
        output.buffer()->num_pages());

    ProgramDescriptor desc;
    const DataType dtype = src.dtype();
    for (const CbPlan& cbp : plan.cbs) {
        CBFormatDescriptor fmt{
            .buffer_index = static_cast<uint8_t>(cbp.index),
            .data_format = cb_format(cbp.format, dtype),
            .page_size = cbp.page_size,
        };
        fmt.tile = cbp.face_tile ? TileDescriptor(tt::constants::FACE_HEIGHT, tt::constants::FACE_WIDTH, false)
                                 : TileDescriptor(src.tensor_spec().tile());
        desc.cbs.push_back(CBDescriptor{
            .total_size = cbp.total_size,
            .core_ranges = plan.kernel_cores,
            .format_descriptors = {fmt},
        });
    }

    uint32_t share_sem_id = 0;
    if (plan.share_semaphore) {
        const auto id =
            desc.find_available_semaphore_id(plan.kernel_cores.ranges().front().start_coord, tt::CoreType::WORKER);
        TT_FATAL(id.has_value(), "aten_strided_copy: no free semaphore id on the share group's cores");
        share_sem_id = *id;
        desc.semaphores.push_back(SemaphoreDescriptor{
            .id = share_sem_id,
            .core_type = tt::CoreType::WORKER,
            .core_ranges = plan.kernel_cores,
            .initial_value = 0,
        });
    }

    std::vector<uint32_t> share_coords;
    for (const CoreCoord& core : plan.share_cores) {
        const CoreCoord noc = src.device()->worker_core_from_logical_core(core);
        share_coords.push_back(
            static_cast<uint32_t>(noc.x) | (static_cast<uint32_t>(noc.y) << ::aten_strided_copy::NOC_Y_SHIFT));
    }

    for (const KernelPlan& kp : plan.kernels) {
        KernelDescriptor kernel;
        kernel.kernel_source = std::string(kAscKernelDir) + kp.source;
        kernel.core_ranges = plan.kernel_cores;
        for (size_t i = 0; i < kp.compile_time_args.size(); ++i) {
            const auto& arg = kp.compile_time_args[i];
            if (kp.share_sem_ct_slot.has_value() && *kp.share_sem_ct_slot == i) {
                kernel.compile_time_args.push_back(share_sem_id);
            } else if (const auto* value = std::get_if<uint32_t>(&arg)) {
                kernel.compile_time_args.push_back(*value);
            } else {
                TensorAccessorArgs(role_buffer(std::get<TensorRole>(arg), src, output))
                    .append_to(kernel.compile_time_args);
            }
        }

        std::vector<std::variant<uint32_t, Buffer*>> common(kp.common_args.begin(), kp.common_args.end());
        for (const auto& [slot, role] : kp.address_slots) {
            TT_FATAL(slot < common.size(), "aten_strided_copy: address slot {} outside the common args", slot);
            common[slot] = role_buffer(role, src, output);
        }
        KernelDescriptor::RTArgList common_list;
        for (const auto& value : common) {
            std::visit([&common_list](auto v) { common_list.push_back(v); }, value);
        }
        if (kp.append_share_coords) {
            for (const uint32_t xy : share_coords) {
                common_list.push_back(xy);
            }
        }
        kernel.emplace_common_runtime_args(common_list);

        for (const auto& [core, args] : kp.core_args) {
            KernelDescriptor::RTArgList list;
            for (const uint32_t value : args) {
                list.push_back(value);
            }
            kernel.emplace_runtime_args(core, list);
        }

        switch (kp.role) {
            case KernelRole::READER: kernel.config = ReaderConfigDescriptor{}; break;
            case KernelRole::WRITER: kernel.config = WriterConfigDescriptor{}; break;
            case KernelRole::COMPUTE: {
                ComputeConfigDescriptor compute{};
                compute.fp32_dest_acc_en = kp.fp32_dest_acc_en;
                if (kp.unpack_to_dest_on_src_tiles) {
                    compute.unpack_to_dest_mode.resize(hal::get_num_dataflow_buffers(), UnpackToDestMode::Default);
                    compute.unpack_to_dest_mode[::aten_strided_copy::cb::SRC_TILES] =
                        UnpackToDestMode::UnpackToDestFp32;
                }
                kernel.config = compute;
                break;
            }
        }
        desc.kernels.push_back(std::move(kernel));
    }
    return desc;
}

AtenStridedCopyMeshWorkloadFactory::cached_mesh_workload_t AtenStridedCopyMeshWorkloadFactory::create_mesh_workload(
    const AtenStridedCopyParams& params,
    const ttnn::MeshCoordinateRangeSet& tensor_coords,
    const AtenStridedCopyInputs& inputs,
    Tensor& output) {
    // The descriptor adapter's layout: one program per range of the output's coordinates, all from one descriptor.
    const ProgramDescriptor desc = AtenStridedCopyProgramFactory::create_descriptor(params, inputs, output);
    const auto plan = solve_plan(plan_inputs(params, inputs.src));
    tt::tt_metal::distributed::MeshWorkload workload;
    std::unordered_map<ttnn::MeshCoordinateRange, shared_variables_t> shared;
    for (const auto& range : tensor_coords.ranges()) {
        Program program{desc};
        shared_variables_t sv;
        for (uint32_t k = 0; k < plan->kernels.size(); ++k) {
            const KernelPlan& kp = plan->kernels[k];
            sv.common.emplace_back(GetCommonRuntimeArgs(program, k));
            auto& cores = sv.per_core.emplace_back();
            for (const auto& [core, args] : kp.core_args) {
                cores.emplace_back(GetRuntimeArgs(program, k, core));
            }
            for (const auto& [slot, role] : kp.address_slots) {
                sv.address_slots.push_back(AddressSlot{.kernel = k, .slot = slot, .src = role == TensorRole::SRC});
            }
        }
        workload.add_program(range, std::move(program));
        shared.emplace(range, std::move(sv));
    }
    return cached_mesh_workload_t{std::move(workload), std::move(shared)};
}

void AtenStridedCopyMeshWorkloadFactory::override_runtime_arguments(
    cached_mesh_workload_t& cached_workload,
    const AtenStridedCopyParams& params,
    const AtenStridedCopyInputs& inputs,
    Tensor& output) {
    // The key (compute_program_hash: the specs, size and the plan's structure_hash) pins the compile-time args, CBs,
    // core sets, every arg count and the share group's coordinates (appended after the plan's common args). It leaves
    // out stride and storage_offset, and with them every runtime-arg value of the view, and the two tensor addresses.
    // A program whose last completed hit had the call's view and addresses holds every value already: nothing is
    // written. Same view, other addresses: only the address slots. Another view: the call's plan values, then the
    // addresses.
    const uint32_t src_addr = inputs.src.buffer()->address();
    const uint32_t dst_addr = output.buffer()->address();
    std::shared_ptr<const Plan> plan;  // solved only when a program last ran another view
    for (auto& entry : cached_workload.shared_variables) {
        shared_variables_t& sv = entry.second;
        const std::optional<AppliedHit>& last = sv.applied;
        const bool same_view = last && last->storage_offset == params.storage_offset && last->stride == params.stride;
        if (same_view && last->src_addr == src_addr && last->dst_addr == dst_addr) {
            continue;
        }
        sv.applied.reset();  // before the first write: a throw part-way through leaves no stale match
        if (!same_view) {
            if (plan == nullptr) {
                plan = solve_plan(plan_inputs(params, inputs.src));
            }
            for (size_t k = 0; k < plan->kernels.size(); ++k) {
                const KernelPlan& kp = plan->kernels[k];
                RuntimeArgsData& common = sv.common[k];
                for (size_t i = 0; i < kp.common_args.size(); ++i) {
                    common[i] = kp.common_args[i];
                }
                for (size_t c = 0; c < kp.core_args.size(); ++c) {
                    RuntimeArgsData& per_core = sv.per_core[k][c];
                    const std::vector<uint32_t>& args = kp.core_args[c].second;
                    for (size_t i = 0; i < args.size(); ++i) {
                        per_core[i] = args[i];
                    }
                }
            }
        }
        for (const AddressSlot& a : sv.address_slots) {
            sv.common[a.kernel].get()[a.slot] = a.src ? src_addr : dst_addr;
        }
        // after the last write: only a completed update is recorded
        sv.applied = AppliedHit{
            .stride = params.stride,
            .storage_offset = params.storage_offset,
            .src_addr = src_addr,
            .dst_addr = dst_addr,
        };
    }
}

}  // namespace ttnn::operations::aten_strided_copy
