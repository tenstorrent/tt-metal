// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "move_device_operation_types.hpp"
#include "move_overlap_program_factory.hpp"

#include <algorithm>
#include <cmath>
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/experimental/mesh_device_properties.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/kernel_spec.hpp>
#include <tt-metalium/workload/specification/scratchpad_spec.hpp>
#include <tt-metalium/workload/specification/semaphore_spec.hpp>
#include <tt-metalium/workload/specification/tensor_parameter.hpp>

namespace ttnn::prim {

using namespace tt::tt_metal;
namespace m2 = tt::tt_metal;

namespace {

std::vector<CoreRange> get_multicast_regions(const CoreRangeSet& all_cores, const CoreCoord& logical_controller) {
    TT_FATAL(
        !all_cores.ranges().empty() and all_cores.ranges().size() <= 2,
        "all_cores should contain 1 or 2 ranges but has {}",
        all_cores.ranges().size());
    const CoreCoord logical_zero = {0, 0};
    TT_ASSERT(logical_controller == logical_zero);

    std::vector<CoreRange> logical_core_ranges;
    logical_core_ranges.reserve(3);
    // Either split can be empty: the controller's range may be a single row, column, or just itself.
    auto split_core_range_containing_controller = [&](const CoreRange& controller_core_range) {
        TT_ASSERT(controller_core_range.start_coord == logical_controller);
        if (controller_core_range.end_coord.x > logical_controller.x) {
            logical_core_ranges.push_back(
                CoreRange(CoreCoord(logical_controller.x + 1, logical_controller.y), controller_core_range.end_coord));
        }
        if (controller_core_range.end_coord.y > logical_controller.y) {
            logical_core_ranges.push_back(CoreRange(
                CoreCoord(logical_controller.x, logical_controller.y + 1),
                CoreCoord(logical_controller.x, controller_core_range.end_coord.y)));
        }
    };

    CoreRange range_0 = *all_cores.ranges().begin();
    if (all_cores.ranges().size() == 1) {
        split_core_range_containing_controller(range_0);
    } else {
        CoreRange range_1 = *all_cores.ranges().rbegin();
        if (range_0.start_coord == logical_controller) {
            split_core_range_containing_controller(range_0);
            logical_core_ranges.push_back(range_1);
        } else if (range_1.start_coord == logical_controller) {
            split_core_range_containing_controller(range_1);
            logical_core_ranges.push_back(range_0);
        } else {
            TT_THROW("Core {} is not included in set of core ranges!", logical_controller.str());
        }
    }

    TT_FATAL(
        logical_core_ranges.size() <= 3,
        "logical_core_ranges.size() ({}) should be at most 3 but isn't",
        logical_core_ranges.size());
    return logical_core_ranges;
}

}  // namespace

ttnn::device_operation::ProgramArtifacts MoveOverlapProgramFactory::create_program_artifacts(
    const MoveOperationAttributes& /*operation_attributes*/,
    const MoveTensorArgs& tensor_args,
    Tensor& tensor_return_value) {
    using namespace tt::constants;

    const Tensor& input = tensor_args.input_tensor;
    const Tensor& output = tensor_return_value;

    const bool tilized = input.layout() == Layout::TILE;
    const uint32_t page_size = input.mesh_buffer().page_size();

    const uint32_t num_pages =
        tilized ? (output.physical_volume() / TILE_HW) : (output.physical_volume() / output.padded_shape()[-1]);
    const tt::tt_metal::distributed::MeshDevice* device = output.device();
    const CoreCoord compute_with_storage_grid_size = device->compute_with_storage_grid_size();
    const uint32_t num_cores_y = compute_with_storage_grid_size.y;
    auto [num_cores, all_cores, core_group_1, core_group_2, num_pages_per_core_group_1, num_pages_per_core_group_2] =
        tt::tt_metal::split_work_to_cores(compute_with_storage_grid_size, num_pages);

    // Each page is read from src into scratch and written from scratch to dst, so its scratch slot must keep the
    // same alignment as the src/dst pages (64 B for DRAM on Blackhole), not just the L1 alignment.
    const uint32_t page_alignment = std::max(
        {tt::tt_metal::experimental::get_device_properties(*device).node_local_mem_alignment(),
         input.buffer()->alignment(),
         output.buffer()->alignment()});

    const auto num_l1_banks = compute_with_storage_grid_size.x * compute_with_storage_grid_size.y;
    const uint32_t size_per_l1_bank = tt::tt_metal::detail::calculate_bank_size_spread(
        output.mesh_buffer().device_local_size(), output.mesh_buffer().page_size(), num_l1_banks, page_alignment);

    // Must round the same way as size_per_l1_bank above, or a 16-mod-32 page_size overruns the scratchpad.
    const uint32_t aligned_page_size = tt::align(page_size, page_alignment);

    const m2::KernelSpecName MOVER{"mover"};
    const m2::ScratchpadSpecName SCRATCH{"scratch"};
    const m2::SemaphoreSpecName SEM{"sem"};
    const m2::TensorParamName INPUT{"input"};
    const m2::TensorParamName OUTPUT{"output"};

    m2::ProgramSpec spec;
    spec.name = "move_overlap";

    // The kernel fills and drains this staging area itself, so it is a scratchpad, not a DFB.
    spec.scratchpads.push_back(m2::ScratchpadSpec{.unique_id = SCRATCH, .size_per_node = size_per_l1_bank});

    // Semaphore used by the controller core to coordinate multicast.
    spec.semaphores.push_back(m2::SemaphoreSpec{.unique_id = SEM, .target_nodes = all_cores});

    spec.tensor_parameters.push_back(m2::TensorParameter{.unique_id = INPUT, .spec = input.tensor_spec()});
    spec.tensor_parameters.push_back(m2::TensorParameter{.unique_id = OUTPUT, .spec = output.tensor_spec()});

    m2::KernelSpec mover{
        .unique_id = MOVER,
        .source = tilized ? "ttnn/cpp/ttnn/operations/data_movement/move/device/kernels/dataflow/"
                            "move_interleaved_with_overlap.cpp"
                          : "ttnn/cpp/ttnn/operations/data_movement/move/device/kernels/dataflow/"
                            "move_stick_layout_interleaved_with_overlap.cpp",
        .semaphore_bindings = {m2::SemaphoreBinding{.semaphore_spec_name = SEM, .accessor_name = "sem"}},
        .scratchpad_bindings = {m2::ScratchpadBinding{.scratchpad_spec_name = SCRATCH, .accessor_name = "scratch"}},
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
    mover.compile_time_args = {{"page_size", page_size}};

    m2::Group<std::string> rta_names = {
        "start_id",
        "num_pages",
        "controller_noc_x",
        "controller_noc_y",
        "control_value",
        "is_controller",
        "range_0_start_noc_x",
        "range_0_start_noc_y",
        "range_0_end_noc_x",
        "range_0_end_noc_y",
        "range_0_size",
        "range_1_start_noc_x",
        "range_1_start_noc_y",
        "range_1_end_noc_x",
        "range_1_end_noc_y",
        "range_1_size",
        "range_2_start_noc_x",
        "range_2_start_noc_y",
        "range_2_end_noc_x",
        "range_2_end_noc_y",
        "range_2_size",
        "num_multicast_regions",
    };
    if (!tilized) {
        rta_names.push_back("aligned_page_size");
    }
    mover.runtime_arg_schema.runtime_arg_names = std::move(rta_names);
    spec.kernels.push_back(std::move(mover));

    spec.work_units.push_back(m2::WorkUnitSpec{.name = "main", .kernels = {MOVER}, .target_nodes = all_cores});

    const CoreCoord logical_controller = CoreCoord{0, 0};
    const CoreCoord noc_controller = device->worker_core_from_logical_core(logical_controller);
    std::vector<CoreRange> logical_multicast_regions = get_multicast_regions(all_cores, logical_controller);

    std::vector<CoreRange> noc_multicast_regions;
    noc_multicast_regions.reserve(logical_multicast_regions.size());
    for (const auto& logical_cr : logical_multicast_regions) {
        const CoreRange noc_cr(
            device->worker_core_from_logical_core(logical_cr.start_coord),
            device->worker_core_from_logical_core(logical_cr.end_coord));
        noc_multicast_regions.push_back(noc_cr);
    }

    // 0-3 regions depending on shard shape; the kernel only multicasts the first num_multicast_regions
    // slots, so unused slots below are just padding.
    const uint32_t num_multicast_regions = static_cast<uint32_t>(noc_multicast_regions.size());
    struct McastRegionArgs {
        uint32_t start_x = 0, start_y = 0, end_x = 0, end_y = 0, size = 0;
    };
    auto region_args = [&](uint32_t index) -> McastRegionArgs {
        if (index >= num_multicast_regions) {
            return {};
        }
        const CoreRange& r = noc_multicast_regions[index];
        return {
            static_cast<uint32_t>(r.start_coord.x),
            static_cast<uint32_t>(r.start_coord.y),
            static_cast<uint32_t>(r.end_coord.x),
            static_cast<uint32_t>(r.end_coord.y),
            static_cast<uint32_t>(logical_multicast_regions[index].size())};
    };
    const McastRegionArgs region_0_args = region_args(0);
    const McastRegionArgs region_1_args = region_args(1);
    const McastRegionArgs region_2_args = region_args(2);

    m2::KernelRunArgs mover_run_args{.kernel = MOVER};
    auto& rtas = mover_run_args.runtime_arg_values;
    for (uint32_t i = 0, pages_handled_per_core = 0; i < num_cores; i++) {
        const CoreCoord core = {i / num_cores_y, i % num_cores_y};
        uint32_t num_pages_per_core = 0;
        if (core_group_1.contains(core)) {
            num_pages_per_core = num_pages_per_core_group_1;
        } else if (core_group_2.contains(core)) {
            num_pages_per_core = num_pages_per_core_group_2;
        } else {
            TT_THROW("Core not in specified core ranges");
        }

        const bool is_controller = (i == 0);
        m2::AddRuntimeArgsForNode(
            rtas,
            core,
            {
                {"start_id", pages_handled_per_core},
                {"num_pages", num_pages_per_core},
                {"controller_noc_x", static_cast<uint32_t>(noc_controller.x)},
                {"controller_noc_y", static_cast<uint32_t>(noc_controller.y)},
                {"control_value", num_cores - 1},
                {"is_controller", static_cast<uint32_t>(is_controller)},
                {"range_0_start_noc_x", region_0_args.start_x},
                {"range_0_start_noc_y", region_0_args.start_y},
                {"range_0_end_noc_x", region_0_args.end_x},
                {"range_0_end_noc_y", region_0_args.end_y},
                {"range_0_size", region_0_args.size},
                {"range_1_start_noc_x", region_1_args.start_x},
                {"range_1_start_noc_y", region_1_args.start_y},
                {"range_1_end_noc_x", region_1_args.end_x},
                {"range_1_end_noc_y", region_1_args.end_y},
                {"range_1_size", region_1_args.size},
                {"range_2_start_noc_x", region_2_args.start_x},
                {"range_2_start_noc_y", region_2_args.start_y},
                {"range_2_end_noc_x", region_2_args.end_x},
                {"range_2_end_noc_y", region_2_args.end_y},
                {"range_2_size", region_2_args.size},
                {"num_multicast_regions", num_multicast_regions},
            });
        if (!tilized) {
            rtas["aligned_page_size"][core] = aligned_page_size;
        }
        pages_handled_per_core += num_pages_per_core;
    }

    m2::ProgramRunArgs run_args;
    run_args.kernel_run_args.push_back(std::move(mover_run_args));
    run_args.tensor_args.emplace(INPUT, m2::TensorArgument{input.mesh_tensor()});
    run_args.tensor_args.emplace(OUTPUT, m2::TensorArgument{output.mesh_tensor()});

    return ttnn::device_operation::ProgramArtifacts{.spec = std::move(spec), .run_params = std::move(run_args)};
}

}  // namespace ttnn::prim
