// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "move_device_operation_types.hpp"
#include "move_bank_split_program_factory.hpp"

#include <algorithm>
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/experimental/mesh_device_properties.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/kernel_spec.hpp>
#include <tt-metalium/workload/specification/scratchpad_spec.hpp>
#include <tt-metalium/workload/specification/tensor_parameter.hpp>

namespace ttnn::prim {

using namespace tt::tt_metal;
namespace m2 = tt::tt_metal;

uint32_t move_l1_program_local_base(const Tensor& output) {
    const auto& allocator = output.device()->allocator();
    // CBs, DFBs and scratchpads all start at a DRAM-aligned address (64 B on Blackhole). The L1 base is DRAM-aligned
    // already, so the align only keeps this check in step with the program allocator if that changes.
    return static_cast<uint32_t>(
        tt::align(allocator->get_base_allocator_addr(HalMemType::L1), allocator->get_alignment(BufferType::DRAM)));
}

uint32_t move_l1_cb_limit(const Tensor& input, const Tensor& output) {
    const auto* device = output.device();
    // Covers the output and every other live L1 buffer; the deallocated input has to be added on its own.
    auto cb_limit =
        static_cast<uint32_t>(device->lowest_occupied_compute_l1_address().value_or(device->l1_size_per_core()));
    if (input.buffer()->buffer_type() == BufferType::L1) {
        cb_limit = std::min(cb_limit, static_cast<uint32_t>(input.mesh_buffer().address()));
    }
    return cb_limit;
}

uint32_t move_bank_split_staging_page_size(const Tensor& input, const Tensor& output) {
    const uint32_t l1_alignment =
        tt::tt_metal::experimental::get_device_properties(*output.device()).node_local_mem_alignment();
    return tt::align(
        input.mesh_buffer().page_size(),
        std::max({l1_alignment, input.buffer()->alignment(), output.buffer()->alignment()}));
}

uint32_t move_bank_split_pages_per_batch(const Tensor& input, const Tensor& output) {
    // Larger batches no longer speed up DRAM moves and start to slow down L1 ones.
    constexpr uint32_t max_pages_per_batch = 4;
    constexpr uint32_t max_batch_bytes = 64 * 1024;
    const uint32_t l1_base_addr = move_l1_program_local_base(output);
    const uint32_t cb_limit = move_l1_cb_limit(input, output);
    const uint32_t free_bytes = std::min(cb_limit > l1_base_addr ? cb_limit - l1_base_addr : 0, max_batch_bytes);
    return std::clamp(free_bytes / move_bank_split_staging_page_size(input, output), 1u, max_pages_per_batch);
}

void validate_move_bank_split_staging(const Tensor& input, const Tensor& output, uint32_t pages_per_batch) {
    const uint32_t l1_base_addr = move_l1_program_local_base(output);
    const uint32_t staging_size = pages_per_batch * move_bank_split_staging_page_size(input, output);
    const uint32_t cb_limit = move_l1_cb_limit(input, output);
    TT_FATAL(
        l1_base_addr + staging_size <= cb_limit,
        "ttnn.move: no free L1 below the input and other L1 buffers for a {} B staging scratchpad (L1 base {}, lowest "
        "buffer at {}). The input has already been deallocated.",
        staging_size,
        l1_base_addr,
        cb_limit);
}

ttnn::device_operation::ProgramArtifacts MoveBankSplitProgramFactory::create_program_artifacts(
    const MoveOperationAttributes& operation_attributes,
    const MoveTensorArgs& tensor_args,
    Tensor& tensor_return_value) {
    const Tensor& input = tensor_args.input_tensor;
    const Tensor& output = tensor_return_value;

    const tt::tt_metal::distributed::MeshDevice* device = output.device();
    const CoreCoord compute_with_storage_grid_size = device->compute_with_storage_grid_size();
    const uint32_t num_cores_y = compute_with_storage_grid_size.y;

    // An overlapping destination page only ever covers source pages in its own bank, so a core that owns whole banks
    // needs no synchronization with other cores.
    const uint32_t num_banks = device->allocator()->get_num_banks(output.buffer()->buffer_type());
    const uint32_t num_pages = output.buffer()->num_pages();
    const uint32_t num_grid_cores = compute_with_storage_grid_size.x * compute_with_storage_grid_size.y;
    const uint32_t num_cores = std::max(1u, std::min({num_banks, num_pages, num_grid_cores}));

    const uint32_t page_size = input.mesh_buffer().page_size();
    const uint32_t aligned_page_size = move_bank_split_staging_page_size(input, output);
    const uint32_t pages_per_batch = operation_attributes.bank_split_pages_per_batch;
    validate_move_bank_split_staging(input, output, pages_per_batch);

    const CoreRangeSet all_cores = tt::tt_metal::num_cores_to_corerangeset(num_cores, compute_with_storage_grid_size);

    const m2::KernelSpecName MOVER{"mover"};
    const m2::ScratchpadSpecName STAGING{"staging"};
    const m2::TensorParamName INPUT{"input"};
    const m2::TensorParamName OUTPUT{"output"};

    m2::ProgramSpec spec;
    spec.name = "move_bank_split";

    // The kernel fills and drains this staging area itself, so it is a scratchpad, not a DFB.
    spec.scratchpads.push_back(
        m2::ScratchpadSpec{.unique_id = STAGING, .size_per_node = pages_per_batch * aligned_page_size});

    spec.tensor_parameters.push_back(m2::TensorParameter{.unique_id = INPUT, .spec = input.tensor_spec()});
    spec.tensor_parameters.push_back(m2::TensorParameter{.unique_id = OUTPUT, .spec = output.tensor_spec()});

    m2::KernelSpec mover{
        .unique_id = MOVER,
        .source = "ttnn/cpp/ttnn/operations/data_movement/move/device/kernels/dataflow/move_interleaved_bank_split.cpp",
        .scratchpad_bindings = {m2::ScratchpadBinding{.scratchpad_spec_name = STAGING, .accessor_name = "staging"}},
        .tensor_bindings =
            {
                m2::TensorBinding{.tensor_parameter_name = INPUT, .accessor_name = "src"},
                m2::TensorBinding{.tensor_parameter_name = OUTPUT, .accessor_name = "dst"},
            },
        .hw_config =
            m2::DataMovementHardwareConfig{
                .config_1xx =
                    m2::DataMovementHardwareConfig::DataMovement1XXConfig{
                        .processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0},
            },
    };
    mover.compile_time_args = {
        {"page_size", page_size},
        {"num_banks", num_banks},
        {"backwards", static_cast<uint32_t>(operation_attributes.backwards)},
        {"pages_per_batch", pages_per_batch},
        {"aligned_page_size", aligned_page_size}};
    mover.runtime_arg_schema.runtime_arg_names = {"first_bank", "bank_stride", "num_pages"};
    spec.kernels.push_back(std::move(mover));

    spec.work_units.push_back(m2::WorkUnitSpec{.name = "main", .kernels = {MOVER}, .target_nodes = all_cores});

    m2::KernelRunArgs mover_run_args{.kernel = MOVER};
    for (uint32_t i = 0; i < num_cores; i++) {
        const CoreCoord core = {i / num_cores_y, i % num_cores_y};
        m2::AddRuntimeArgsForNode(
            mover_run_args.runtime_arg_values,
            core,
            {{"first_bank", i}, {"bank_stride", num_cores}, {"num_pages", num_pages}});
    }

    m2::ProgramRunArgs run_args;
    run_args.kernel_run_args.push_back(std::move(mover_run_args));
    run_args.tensor_args.emplace(INPUT, m2::TensorArgument{input.mesh_tensor()});
    run_args.tensor_args.emplace(OUTPUT, m2::TensorArgument{output.mesh_tensor()});

    return ttnn::device_operation::ProgramArtifacts{.spec = std::move(spec), .run_params = std::move(run_args)};
}

}  // namespace ttnn::prim
