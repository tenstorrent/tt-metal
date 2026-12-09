// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_strided_copy_program_factory.hpp"

#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <tt-metalium/constants.hpp>
#include <tt-metalium/hal.hpp>
#include <tt-metalium/host_api.hpp>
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
    const Plan& plan = solve_plan(plan_inputs(params, src));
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

void AtenStridedCopyProgramFactory::override_runtime_arguments(
    Program& program,
    const AtenStridedCopyParams& params,
    const AtenStridedCopyInputs& inputs,
    Tensor& output,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_dispatch_coordinate*/) {
    // The key (compute_program_hash: the specs, size and the plan's structure_hash) pins the compile-time args, CBs,
    // core sets, every arg count and the share group's coordinates (appended after the plan's common args). It
    // leaves out stride and storage_offset, so every runtime-arg value of the call's plan is written here, then the
    // two tensor addresses into the plan's address slots.
    const Plan& plan = solve_plan(plan_inputs(params, inputs.src));
    const uint32_t src_addr = inputs.src.buffer()->address();
    const uint32_t dst_addr = output.buffer()->address();
    for (uint32_t k = 0; k < plan.kernels.size(); ++k) {
        const KernelPlan& kp = plan.kernels[k];
        auto& common = GetCommonRuntimeArgs(program, k);
        for (size_t i = 0; i < kp.common_args.size(); ++i) {
            common[i] = kp.common_args[i];
        }
        for (const auto& [slot, role] : kp.address_slots) {
            common[slot] = role == TensorRole::SRC ? src_addr : dst_addr;
        }
        for (const auto& [core, args] : kp.core_args) {
            auto& per_core = GetRuntimeArgs(program, k, core);
            for (size_t i = 0; i < args.size(); ++i) {
                per_core[i] = args[i];
            }
        }
    }
}

}  // namespace ttnn::operations::aten_strided_copy
