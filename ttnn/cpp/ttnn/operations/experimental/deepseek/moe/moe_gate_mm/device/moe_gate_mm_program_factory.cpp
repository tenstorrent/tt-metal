// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "moe_gate_mm_device_operation.hpp"

#include <tt_stl/assert.hpp>

#include <tt-metalium/data_formats/data_format.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>

#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <numeric>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ttnn::operations::experimental::deepseek::moe::moe_gate_mm {

namespace {

using namespace tt::tt_metal;

// Senders are every 3rd ring position (0, 3, 6, 9); the last ring position is the collector.
constexpr uint32_t kSenderRingStride = 3;

bool is_sender_ring_pos(uint32_t ring_pos) { return ring_pos % kSenderRingStride == 0; }

bool is_collector_ring_pos(uint32_t ring_pos, uint32_t num_cores) { return ring_pos + 1 == num_cores; }

bool is_group_mask_receiver(uint32_t ring_pos, uint32_t num_cores) {
    return !is_sender_ring_pos(ring_pos) && !is_collector_ring_pos(ring_pos, num_cores);
}

const TensorParamName kInputTensor{"input"};
const TensorParamName kWeightTensor{"w"};
const TensorParamName kOutputTensor{"output"};

decltype(ProgramRunArgs::tensor_args) moe_gate_mm_tensor_run_args(const tensor_args_t& tensor_args) {
    return {
        {kInputTensor, tensor_args.input_tensor.mesh_tensor()},
        {kWeightTensor, tensor_args.w_tensor.mesh_tensor()},
        {kOutputTensor, tensor_args.output_tensor.mesh_tensor()},
    };
}

}  // namespace

ttnn::device_operation::ProgramArtifacts MoEGateMMDeviceOperation::ProgramFactory::create_program_artifacts(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args, tensor_return_value_t&) {
    // Get the cores for the program
    const auto dram_bank2core_coords =
        tensor_args.input_tensor.device()->get_optimal_dram_bank_to_logical_worker_assignment(
            tt::tt_metal::NOC::RISCV_0_default);

    const uint32_t num_cores = dram_bank2core_coords.size();
    constexpr uint32_t required_cores = 12;
    TT_FATAL(
        num_cores == required_cores,
        "moe_gate_mm requires exactly {} DRAM-aligned cores (Wormhole); got {}. "
        "This op's ring algorithm is hardcoded for Wormhole's 12 DRAM views and does not support other "
        "architectures.",
        required_cores,
        num_cores);
    auto all_cores = CoreRangeSet(dram_bank2core_coords);

    TT_FATAL(tensor_args.input_tensor.buffer() != nullptr, "moe_gate_mm input tensor buffer is null");
    TT_FATAL(tensor_args.w_tensor.buffer() != nullptr, "moe_gate_mm weight tensor buffer is null");
    TT_FATAL(tensor_args.output_tensor.buffer() != nullptr, "moe_gate_mm output tensor buffer is null");

    // Create optimal ring ordering for NOC1 to minimize traffic conflicts
    // NOC1 routes: decreasing y (top) first, then decreasing x (left)
    // Sort cores by (descending y, descending x) to create a ring that flows naturally
    std::vector<uint32_t> ring_pos2bank_id(num_cores);
    std::iota(ring_pos2bank_id.begin(), ring_pos2bank_id.end(), 0);
    auto* device = tensor_args.input_tensor.device();

    std::sort(
        ring_pos2bank_id.begin(),
        ring_pos2bank_id.end(),
        [device, &dram_bank2core_coords](uint32_t bank_id_a, uint32_t bank_id_b) {
            const auto& pa = device->worker_core_from_logical_core(dram_bank2core_coords[bank_id_a]);
            const auto& pb = device->worker_core_from_logical_core(dram_bank2core_coords[bank_id_b]);
            if (pa.y != pb.y) {
                return pa.y > pb.y;  // Descending y
            }
            return pa.x > pb.x;  // Descending x
        });

    // For every third core, figure out the physical coords of the two cores after it.
    std::unordered_map<uint32_t, std::array<uint32_t, 4>> dram_bank2neighbors;
    for (uint32_t ring_pos = 0; ring_pos < num_cores; ring_pos += kSenderRingStride) {
        auto bank_id = ring_pos2bank_id[ring_pos];
        auto bank_id_next1 = ring_pos2bank_id[ring_pos + 1];
        auto bank_id_next2 = ring_pos2bank_id[ring_pos + 2];

        const auto& core_next1 = device->worker_core_from_logical_core(dram_bank2core_coords[bank_id_next1]);
        const auto& core_next2 = device->worker_core_from_logical_core(dram_bank2core_coords[bank_id_next2]);

        dram_bank2neighbors[bank_id] = {core_next1.x, core_next1.y, core_next2.x, core_next2.y};
    }

    // We also need the reverse mapping for bank_id to N tile_id
    std::unordered_map<uint32_t, uint32_t> bank2tile_id;
    uint32_t tile_id = 0;
    for (uint32_t core_id = 0; core_id < num_cores; core_id++) {
        if (is_sender_ring_pos(core_id)) {
            continue;
        }
        bank2tile_id[ring_pos2bank_id[core_id]] = tile_id++;
    }

    // The collector unicasts the group masks to each receiver: a dispatch core inside the ring rectangle would
    // consume one multicast destination.
    std::vector<uint32_t> mask_receiver_xy;
    for (uint32_t ring_pos = 0; ring_pos < num_cores; ++ring_pos) {
        if (!is_group_mask_receiver(ring_pos, num_cores)) {
            continue;
        }
        const auto& receiver = device->worker_core_from_logical_core(dram_bank2core_coords[ring_pos2bank_id[ring_pos]]);
        mask_receiver_xy.push_back(receiver.x);
        mask_receiver_xy.push_back(receiver.y);
    }
    const uint32_t num_mask_receivers = mask_receiver_xy.size() / 2;
    const uint32_t expected_mask_receivers = num_cores - (num_cores / kSenderRingStride) - 1;
    TT_FATAL(
        num_mask_receivers == expected_mask_receivers,
        "moe_gate_mm group-mask receiver count {} does not match the sender/collector ring rule {}",
        num_mask_receivers,
        expected_mask_receivers);

    const auto collector_logical = dram_bank2core_coords[ring_pos2bank_id[num_cores - 1]];
    const auto& collector_core = device->worker_core_from_logical_core(collector_logical);

    const KernelSpecName kDm0{"dm0"};
    const KernelSpecName kDm1{"dm1"};
    const KernelSpecName kCompute{"compute"};
    const SemaphoreSpecName kPartialSem{"partial"};
    const SemaphoreSpecName kCollectorSem{"collector"};

    ProgramSpec spec{.name = "moe_gate_mm"};
    spec.tensor_parameters = {
        TensorParameter{.unique_id = kInputTensor, .spec = tensor_args.input_tensor.tensor_spec()},
        TensorParameter{.unique_id = kWeightTensor, .spec = tensor_args.w_tensor.tensor_spec()},
        TensorParameter{.unique_id = kOutputTensor, .spec = tensor_args.output_tensor.tensor_spec()},
    };

    // The input shard is the [32, 7168] activation row block: 224 tiles.
    constexpr uint32_t num_in_tiles = 224;
    const std::string kernel_dir = "ttnn/cpp/ttnn/operations/experimental/deepseek/moe/moe_gate_mm/device/kernels/";

    KernelSpec dm0{
        .unique_id = kDm0,
        .source = kernel_dir + "dm0.cpp",
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = kWeightTensor, .accessor_name = "w"}},
        .compile_time_args = {{"num_in_tiles", num_in_tiles}},
        .runtime_arg_schema = {.runtime_arg_names = {"dram_bank_id", "vchannel", "is_send_core"}},
        .hw_config = ttnn::create_reader_datamovement_config(),
    };

    KernelSpec dm1{
        .unique_id = kDm1,
        .source = kernel_dir + "dm1.cpp",
        .semaphore_bindings =
            {
                SemaphoreBinding{.semaphore_spec_name = kPartialSem, .accessor_name = "partial"},
                SemaphoreBinding{.semaphore_spec_name = kCollectorSem, .accessor_name = "collector"},
            },
        .compile_time_args =
            {
                {"collector_physical_x", collector_core.x},
                {"collector_physical_y", collector_core.y},
                {"num_mask_receivers", num_mask_receivers},
            },
        .compile_time_array_args = {{"mask_receiver_xy", mask_receiver_xy}},
        .runtime_arg_schema =
            {.runtime_arg_names =
                 {"vchannel",
                  "is_send_core",
                  "neighbor1_physical_x",
                  "neighbor1_physical_y",
                  "neighbor2_physical_x",
                  "neighbor2_physical_y",
                  "core_id"}},
        .hw_config = ttnn::create_writer_datamovement_config(),
    };

    KernelSpec compute{
        .unique_id = kCompute,
        .source = kernel_dir + "compute.cpp",
        // Legacy compute kernels built at O3; a KernelSpec defaults to O2.
        .compiler_options = {.opt_level = KernelBuildOptLevel::O3},
        .compile_time_args = {{"column_id", operation_attributes.column_id}, {"num_in_tiles", num_in_tiles}},
        .runtime_arg_schema = {.runtime_arg_names = {"is_send_core", "core_id"}},
        .hw_config =
            ComputeHardwareConfig{
                .fpu_math_fidelity = MathFidelity::LoFi,
                .sfpu_precision_mode = Precision::Approximate,
                .enable_32_bit_dest = false,
                .double_buffer_dest = true,
            },
    };

    // Every buffer exists on every core: the kernels write a peer's buffer at their own buffer's address.
    auto add_dfb = [&](const char* name,
                       uint32_t num_entries,
                       KernelSpec& producer,
                       KernelSpec& consumer,
                       std::optional<TensorParamName> borrowed_from = std::nullopt,
                       tt::DataFormat format = tt::DataFormat::Float16_b) {
        const DFBSpecName dfb_name{name};
        spec.dataflow_buffers.push_back(DataflowBufferSpec{
            .unique_id = dfb_name,
            .entry_size = tt::tile_size(format),
            .num_entries = num_entries,
            .data_format_metadata = format,
            .borrowed_from = std::move(borrowed_from),
        });
        producer.dfb_bindings.push_back(
            DFBBinding{.dfb_spec_name = dfb_name, .accessor_name = name, .endpoint_type = DFBEndpointType::PRODUCER});
        consumer.dfb_bindings.push_back(
            DFBBinding{.dfb_spec_name = dfb_name, .accessor_name = name, .endpoint_type = DFBEndpointType::CONSUMER});
    };
    constexpr uint32_t num_w_tiles_per_dfb = 32 * 3;
    add_dfb("r2c_w", num_w_tiles_per_dfb, dm0, compute);
    add_dfb("s2c_in", num_in_tiles, dm0, compute, kInputTensor);
    // Partials (senders), group scores (others), the done flag (collector).
    add_dfb("c2w_rdy", 1, compute, dm1);
    add_dfb("w2c_in2", 1, dm1, compute, std::nullopt, tt::DataFormat::Float32);
    // The adjusted scores, then the final top8 on the collector.
    add_dfb("s2c_out", 1, compute, compute, kOutputTensor);
    add_dfb("w2c_in3", 1, compute, compute);
    add_dfb("w2c_in4", 1, dm1, compute);
    add_dfb("w2c_in5", 1, dm1, compute);
    add_dfb("w2c_in6", 4, dm1, compute);
    // The receivers' top8 partials and the collector's group masks, on their way out.
    add_dfb("c2w_top8", 1, compute, dm1);
    add_dfb("c2w_mask", 1, compute, dm1);

    // partial: the sender's partial (on its two neighbors), then the group masks (on the receivers).
    // collector: the receivers' group-score and top8 arrivals on the collector.
    spec.semaphores.push_back(SemaphoreSpec{.unique_id = kPartialSem, .target_nodes = all_cores});
    spec.semaphores.push_back(SemaphoreSpec{.unique_id = kCollectorSem, .target_nodes = all_cores});

    spec.kernels.push_back(std::move(dm0));
    spec.kernels.push_back(std::move(dm1));
    spec.kernels.push_back(std::move(compute));
    spec.work_units.push_back(
        WorkUnitSpec{.name = "moe_gate_mm", .kernels = {kDm0, kDm1, kCompute}, .target_nodes = all_cores});

    KernelRunArgs dm0_run_args{.kernel = kDm0};
    KernelRunArgs dm1_run_args{.kernel = kDm1};
    KernelRunArgs compute_run_args{.kernel = kCompute};
    std::vector<uint32_t> vchannels;
    vchannels.reserve(dram_bank2core_coords.size());
    uint32_t dram_bank = 0;
    for (auto core : dram_bank2core_coords) {
        uint32_t vchannel = dram_bank & 0x3;

        // Check if there is any core with the same row
        auto it = std::find_if(
            dram_bank2core_coords.begin(), dram_bank2core_coords.begin() + dram_bank, [&](const auto& core_prev) {
                return core_prev.y == core.y;
            });

        // If there is any core with the same row, make sure the VChannel is different
        if (it != dram_bank2core_coords.begin() + dram_bank) {
            size_t j = std::distance(dram_bank2core_coords.begin(), it);
            if (vchannel == vchannels[j]) {
                vchannel = (vchannel + 1) & 0x3;
            }
        }
        vchannels.push_back(vchannel);

        const bool is_sender = dram_bank2neighbors.contains(dram_bank);
        const auto neighbors = is_sender ? dram_bank2neighbors[dram_bank] : std::array<uint32_t, 4>{};
        const uint32_t core_id = is_sender ? 0u : bank2tile_id[dram_bank];
        const uint32_t is_send_core = is_sender ? 1u : 0u;

        AddRuntimeArgsForNode(
            dm0_run_args.runtime_arg_values,
            core,
            {{"dram_bank_id", dram_bank}, {"vchannel", vchannel}, {"is_send_core", is_send_core}});
        AddRuntimeArgsForNode(
            dm1_run_args.runtime_arg_values,
            core,
            {{"vchannel", vchannel},
             {"is_send_core", is_send_core},
             {"neighbor1_physical_x", neighbors[0]},
             {"neighbor1_physical_y", neighbors[1]},
             {"neighbor2_physical_x", neighbors[2]},
             {"neighbor2_physical_y", neighbors[3]},
             {"core_id", core_id}});
        AddRuntimeArgsForNode(
            compute_run_args.runtime_arg_values, core, {{"is_send_core", is_send_core}, {"core_id", core_id}});

        dram_bank++;
    }

    ProgramRunArgs run_args;
    run_args.kernel_run_args = {std::move(dm0_run_args), std::move(dm1_run_args), std::move(compute_run_args)};
    run_args.tensor_args = moe_gate_mm_tensor_run_args(tensor_args);
    return ttnn::device_operation::ProgramArtifacts{.spec = std::move(spec), .run_params = std::move(run_args)};
}

ProgramRunArgs MoEGateMMDeviceOperation::ProgramFactory::override_runtime_arguments(
    const operation_attributes_t&,
    const tensor_args_t& tensor_args,
    tensor_return_value_t&,
    const std::optional<ttnn::MeshCoordinate>&) {
    // The output is a caller tensor that is also the return value: bind every tensor by name.
    ProgramRunArgs run_args;
    run_args.tensor_args = moe_gate_mm_tensor_run_args(tensor_args);
    return run_args;
}

}  // namespace ttnn::operations::experimental::deepseek::moe::moe_gate_mm
