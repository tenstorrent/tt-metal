// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/experimental/quasar/reshape_view/device/reshape_row_major_program_factory.hpp"

#include <algorithm>

#include <tt-metalium/experimental/mesh_device_properties.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>

#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"

#define MASK_64 0xFFFFFFFFFFFFFFC0
#define MASK_16 0xFFFFFFFFFFFFFFF0

namespace ttnn::prim::qsr {

using namespace tt::tt_metal;

namespace {
// Page-size alignment the kernel needs to write straight from the source DFB; must stay in
// sync with MASK_16/OFFSET_16 and the can_be_clean predicate in rm_reshape_interleaved.cpp.
constexpr uint32_t noc_page_alignment_bytes = 16;

// Depth of the L1 staging ring used when pages are not NoC-aligned. Eight destination
// pages share one write barrier, which is enough to keep the tiny-page case (2 B pages for
// the [N, 1] reshape in #50191) off a per-page barrier without making the ring so deep that
// wide destinations stop fitting in L1.
constexpr uint32_t small_dest_write_slots = 8;

// Kept local (not a shared header): Quasar's factory is an intentional mirror of this
// file; a cross-op helper would only dedupe ~30 lines and add CMake/packaging coupling.
// Non-clean dest staging uses a multi-slot L1 ring. Cap slots by per-core L1 budget so
// wide odd destinations (e.g. bf16 width 100001 from #50191) still fit.
uint32_t choose_num_dest_write_slots(
    const MeshDevice& device,
    bool pages_noc_aligned,
    bool can_use_dual_kernel,
    uint32_t scratch_size0,
    uint32_t dest_slot_size_bytes) {
    if (pages_noc_aligned) {
        return 1u;
    }

    // Budget the staging ring against live L1 occupancy so DFBs never collide with
    // tensors already allocated in L1 (vadv2 regression). DFBs grow upward from the
    // base; L1 tensors are allocated downward from the top. The ceiling is the lowest
    // occupied L1 address — or the full core size when nothing is live.
    const uint32_t l1_base = device.allocator()->get_base_allocator_addr(HalMemType::L1);
    const std::optional<DeviceAddr> lowest_occupied = device.lowest_occupied_compute_l1_address();
    const uint32_t l1_ceiling =
        lowest_occupied.has_value() ? static_cast<uint32_t>(lowest_occupied.value()) : device.l1_size_per_core();
    TT_FATAL(l1_ceiling > l1_base, "L1 ceiling ({}) must exceed base ({})", l1_ceiling, l1_base);
    const uint32_t l1_available = l1_ceiling - l1_base;

    const uint32_t num_kernel_copies = can_use_dual_kernel ? 2u : 1u;
    const uint32_t source_scratch_bytes = scratch_size0 * 2u * num_kernel_copies;
    const uint32_t min_dest_scratch_bytes = dest_slot_size_bytes * num_kernel_copies;
    TT_FATAL(
        l1_available >= source_scratch_bytes + min_dest_scratch_bytes,
        "RM reshape dest staging does not fit in L1: need at least {} B dest + {} B source, have {} B",
        min_dest_scratch_bytes,
        source_scratch_bytes,
        l1_available);

    const uint32_t max_slots = (l1_available - source_scratch_bytes) / (dest_slot_size_bytes * num_kernel_copies);
    return std::max(1u, std::min(small_dest_write_slots, max_slots));
}

struct RMPagePlan {
    uint32_t source_page_size_bytes;
    uint32_t dest_page_size_bytes;
    uint32_t source_read_size_bytes;
    uint32_t dest_slot_size_bytes;
    bool pages_noc_aligned;
    bool can_use_dual_kernel;
};

RMPagePlan plan_rm_pages(const ReshapeViewParams& operation_attributes, const ReshapeViewInputs& tensor_args) {
    const auto& input = tensor_args.input;
    const uint32_t data_size = input.element_size();
    const uint32_t source_page_size_bytes = input.logical_shape()[-1] * data_size;
    const uint32_t dest_page_size_bytes = operation_attributes.logical_output_shape[-1] * data_size;

    const bool pages_noc_aligned = (source_page_size_bytes % noc_page_alignment_bytes == 0) &&
                                   (dest_page_size_bytes % noc_page_alignment_bytes == 0);
    const bool dest_noc_aligned = (dest_page_size_bytes % noc_page_alignment_bytes == 0);
    const bool pages_divisible =
        (source_page_size_bytes % dest_page_size_bytes == 0 || dest_page_size_bytes % source_page_size_bytes == 0);
    // Avoid dual-kernel when dest writes are too small for DRAM (Blackhole SYS-1419 / #50191).
    // Only dest alignment matters: source alignment selects the clean-vs-staging read path
    // but doesn't affect the size of writes hitting DRAM.
    const bool can_use_dual_kernel =
        pages_divisible && (dest_noc_aligned || !operation_attributes.output_mem_config.is_dram());

    return RMPagePlan{
        .source_page_size_bytes = source_page_size_bytes,
        .dest_page_size_bytes = dest_page_size_bytes,
        .source_read_size_bytes = static_cast<uint32_t>(((source_page_size_bytes - 1) & MASK_64) + 128),
        .dest_slot_size_bytes = static_cast<uint32_t>(((dest_page_size_bytes - 1) & MASK_64) + 80),
        .pages_noc_aligned = pages_noc_aligned,
        .can_use_dual_kernel = can_use_dual_kernel,
    };
}

uint32_t num_dest_write_slots_for(const MeshDevice& device, const RMPagePlan& plan) {
    return choose_num_dest_write_slots(
        device,
        plan.pages_noc_aligned,
        plan.can_use_dual_kernel,
        plan.source_read_size_bytes,
        plan.dest_slot_size_bytes);
}
}  // namespace

uint32_t reshape_rm_num_dest_write_slots(
    const ReshapeViewParams& operation_attributes, const ReshapeViewInputs& tensor_args) {
    return num_dest_write_slots_for(*tensor_args.input.device(), plan_rm_pages(operation_attributes, tensor_args));
}

ttnn::device_operation::ProgramArtifacts ReshapeViewRMProgramFactory::create_program_artifacts(
    const ReshapeViewParams& operation_attributes, const ReshapeViewInputs& tensor_args, Tensor& tensor_return_value) {
    const auto& input = tensor_args.input;
    const auto& output = tensor_return_value;
    const auto& input_mt = input.mesh_tensor();
    const auto& output_mt = output.mesh_tensor();
    const auto& sub_core_grid = operation_attributes.sub_core_grid;

    // get datum size
    const uint32_t data_size = input.element_size();
    MeshDevice* device = input.device();
    // Multi device pre-computation
    auto compute_with_storage_grid_size = device->compute_with_storage_grid_size();
    uint32_t num_cores_x = compute_with_storage_grid_size.x;
    uint32_t num_cores_y = compute_with_storage_grid_size.y;
    CoreRange default_cores({0, 0}, {num_cores_x - 1, num_cores_y - 1});
    CoreRangeSet total_cores = sub_core_grid.has_value() ? sub_core_grid.value() : CoreRangeSet(default_cores);
    uint32_t num_cores_total = total_cores.num_cores();

    auto input_log_shape = input.logical_shape();
    auto output_log_shape = output.logical_shape();

    log_debug(tt::LogOp, "reshape_view: row major program factory");
    log_debug(tt::LogOp, "input shape: {}", input_log_shape);
    log_debug(tt::LogOp, "output shape: {}", output_log_shape);
    log_debug(tt::LogOp, "data size: {}", data_size);

    const RMPagePlan page_plan = plan_rm_pages(operation_attributes, tensor_args);
    const uint32_t source_page_size_bytes = page_plan.source_page_size_bytes;
    const uint32_t dest_page_size_bytes = page_plan.dest_page_size_bytes;
    const uint32_t source_read_size_bytes = page_plan.source_read_size_bytes;
    uint32_t read_start_page = 0;
    uint32_t write_start_page = 0;
    Buffer* dst_buffer = output.buffer();
    TT_ASSERT(dst_buffer != nullptr, "Output buffer should be allocated on device!");
    // Find how many input pages each core is responsible for so that we always start at the beginning of a read and
    // write page Since the logical volumes match, we are guaranteed that the very last page is aligned
    uint32_t responsibility = ((input_log_shape[-2] - 1) / num_cores_total) + 1;
    while ((responsibility * source_page_size_bytes) % dest_page_size_bytes != 0) {
        responsibility++;
    }
    const uint32_t scratch_size0 = source_read_size_bytes;
    const uint32_t dest_slot_size_bytes = page_plan.dest_slot_size_bytes;
    const bool pages_noc_aligned = page_plan.pages_noc_aligned;
    const bool can_use_dual_kernel = page_plan.can_use_dual_kernel;

    const uint32_t num_dest_write_slots = num_dest_write_slots_for(*device, page_plan);
    const uint32_t scratch_size1 = dest_slot_size_bytes * num_dest_write_slots;

    const auto props = tt::tt_metal::experimental::get_device_properties(*device);
    const uint32_t write_alignment = output.mesh_buffer().alignment();
    const uint32_t noc_write_align = std::min(write_alignment, props.node_local_mem_alignment());
    const uint32_t dest_write_size_bytes =
        pages_noc_aligned ? dest_page_size_bytes : tt::align(dest_page_size_bytes, noc_write_align);

    // ---- Metal 2.0 spec construction ----
    // Resource names. The RM source is instantiated as two KernelSpecs over the SAME node set (a
    // dual-instance work-split): the reader-config instance uses src0/src1 as private scratch, the
    // writer-config instance uses src2/src3. The two instances touch DISJOINT scratchpads, so each
    // scratchpad serves a single kernel instance.
    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};
    const ScratchpadSpecName SRC0{"src0"};
    const ScratchpadSpecName SRC1{"src1"};
    const ScratchpadSpecName SRC2{"src2"};
    const ScratchpadSpecName SRC3{"src3"};
    const TensorParamName SRC{"src"};
    const TensorParamName DST{"dst"};

    // Named CTAs — identical for both instances. The per-instance difference is the scratchpad
    // binding (src0/src1 vs src2/src3), not a compile-time arg, so a single CTA table serves both.
    const KernelSpec::CompileTimeArgs cta = {
        {"src_aligned_to_64", (source_page_size_bytes % 64 == 0) ? 1u : 0u},
        {"src_aligned_to_16", (source_page_size_bytes % 16 == 0) ? 1u : 0u},
        {"source_page_size_bytes", source_page_size_bytes},
        {"dest_page_size_bytes", dest_page_size_bytes},
        {"num_dest_write_slots", num_dest_write_slots},
        {"dest_slot_size_bytes", dest_slot_size_bytes},
        {"dest_write_size_bytes", dest_write_size_bytes},
    };

    const KernelSpec::RuntimeArgSchema rta_schema = {
        .runtime_arg_names =
            {"source_read_size_bytes",
             "read_start_page",
             "read_end_page",
             "write_start_page",
             "write_start_offset",
             "nop"},
    };

    // Both instances read `tensor::src` and write `tensor::dst`; each uses its own private scratch
    // regions (accessor_names in0/in1, mapped to distinct scratchpad specs per instance).
    auto make_rm_kernel = [&](const KernelSpecName& id,
                              DataMovementHardwareConfig hw,
                              const ScratchpadSpecName& d0,
                              const ScratchpadSpecName& d1) {
        return KernelSpec{
            .unique_id = id,
            .source =
                "ttnn/cpp/ttnn/operations/experimental/quasar/reshape_view/device/device/rm_reshape_interleaved.cpp",
            .scratchpad_bindings =
                {
                    ScratchpadBinding{.scratchpad_spec_name = d0, .accessor_name = "in0"},
                    ScratchpadBinding{.scratchpad_spec_name = d1, .accessor_name = "in1"},
                },
            .tensor_bindings =
                {
                    TensorBinding{.tensor_parameter_name = SRC, .accessor_name = "src"},
                    TensorBinding{.tensor_parameter_name = DST, .accessor_name = "dst"},
                },
            .compile_time_args = cta,
            .runtime_arg_schema = rta_schema,
            .hw_config = std::move(hw),
        };
    };

    // size_per_node is the whole region the former DFB reserved on each node: entry_size * num_entries.
    auto make_scratch = [&](const ScratchpadSpecName& id, uint32_t entry_size, uint32_t num_entries) {
        return ScratchpadSpec{
            .unique_id = id,
            .size_per_node = entry_size * num_entries,
        };
    };

    ProgramSpec spec;
    spec.name = "reshape_view_rm";
    spec.kernels.push_back(make_rm_kernel(READER, create_reader_datamovement_config(), SRC0, SRC1));
    spec.scratchpads.push_back(make_scratch(SRC0, scratch_size0, 2));
    spec.scratchpads.push_back(make_scratch(SRC1, scratch_size1, 1));
    if (can_use_dual_kernel) {
        spec.kernels.push_back(make_rm_kernel(WRITER, create_writer_datamovement_config(), SRC2, SRC3));
        spec.scratchpads.push_back(make_scratch(SRC2, scratch_size0, 2));
        spec.scratchpads.push_back(make_scratch(SRC3, scratch_size1, 1));
    }
    spec.tensor_parameters = {
        TensorParameter{.unique_id = SRC, .spec = input_mt.tensor_spec()},
        TensorParameter{.unique_id = DST, .spec = output_mt.tensor_spec()},
    };
    WorkUnitSpec work_unit{.name = "main", .kernels = {READER}, .target_nodes = total_cores};
    if (can_use_dual_kernel) {
        work_unit.kernels.push_back(WRITER);
    }
    spec.work_units = {work_unit};

    // ---- Per-node runtime args. The run-args table is keyed name-first (name -> node -> value);
    // AddRuntimeArgsForNode builds that from the per-core loop below. ----
    KernelRunArgs reader_kra{.kernel = READER};
    KernelRunArgs writer_kra{.kernel = WRITER};

    uint32_t done = 0;
    for (auto core : corerange_to_cores(total_cores, std::nullopt)) {
        if (done == 1) {
            // Idle core: the kernel short-circuits on nop==1 before building any TensorAccessor, so
            // the framework-delivered src/dst base addresses are never used here — harmless.
            AddRuntimeArgsForNode(
                reader_kra.runtime_arg_values,
                core,
                {{"source_read_size_bytes", source_read_size_bytes},
                 {"read_start_page", 0u},
                 {"read_end_page", 0u},
                 {"write_start_page", 0u},
                 {"write_start_offset", 0u},
                 {"nop", 1u}});
            if (can_use_dual_kernel) {
                AddRuntimeArgsForNode(
                    writer_kra.runtime_arg_values,
                    core,
                    {{"source_read_size_bytes", source_read_size_bytes},
                     {"read_start_page", 0u},
                     {"read_end_page", 0u},
                     {"write_start_page", 0u},
                     {"write_start_offset", 0u},
                     {"nop", 1u}});
            }
        } else {
            const uint32_t start_of_read = read_start_page;
            uint32_t end_of_read = read_start_page + responsibility;
            end_of_read = end_of_read < input_log_shape[-2] ? end_of_read : input_log_shape[-2];
            uint32_t pages_for_this_core = end_of_read - start_of_read;
            uint32_t write_jump = (pages_for_this_core * source_page_size_bytes) / dest_page_size_bytes;

            if (can_use_dual_kernel) {
                // Split work in half - determine split point and second write position
                uint32_t mid_read, second_write_pos;
                if (source_page_size_bytes >= dest_page_size_bytes) {
                    // Split by input pages
                    uint32_t half_pages = pages_for_this_core / 2;
                    mid_read = start_of_read + half_pages;
                    second_write_pos = write_start_page + (half_pages * source_page_size_bytes / dest_page_size_bytes);
                } else {
                    // Split by output pages
                    uint32_t total_bytes_for_core = pages_for_this_core * source_page_size_bytes;
                    uint32_t total_output_pages_for_core = total_bytes_for_core / dest_page_size_bytes;
                    uint32_t half_output_pages = total_output_pages_for_core / 2;
                    mid_read = start_of_read + (half_output_pages * dest_page_size_bytes / source_page_size_bytes);
                    second_write_pos = write_start_page + half_output_pages;
                }

                AddRuntimeArgsForNode(
                    reader_kra.runtime_arg_values,
                    core,
                    {{"source_read_size_bytes", source_read_size_bytes},
                     {"read_start_page", start_of_read},
                     {"read_end_page", mid_read},
                     {"write_start_page", write_start_page},
                     {"write_start_offset", 0u},
                     {"nop", 0u}});
                AddRuntimeArgsForNode(
                    writer_kra.runtime_arg_values,
                    core,
                    {{"source_read_size_bytes", source_read_size_bytes},
                     {"read_start_page", mid_read},
                     {"read_end_page", end_of_read},
                     {"write_start_page", second_write_pos},
                     {"write_start_offset", 0u},
                     {"nop", 0u}});
            } else {
                // Original single kernel approach
                AddRuntimeArgsForNode(
                    reader_kra.runtime_arg_values,
                    core,
                    {{"source_read_size_bytes", source_read_size_bytes},
                     {"read_start_page", start_of_read},
                     {"read_end_page", end_of_read},
                     {"write_start_page", write_start_page},
                     {"write_start_offset", 0u},  // write_start_offset removed (always 0)
                     {"nop", done}});
            }
            write_start_page += write_jump;
            read_start_page = end_of_read;
            done = (end_of_read == input_log_shape[-2]) ? 1 : 0;
        }
    }

    ProgramRunArgs run_args;
    run_args.kernel_run_args.push_back(std::move(reader_kra));
    if (can_use_dual_kernel) {
        run_args.kernel_run_args.push_back(std::move(writer_kra));
    }
    run_args.tensor_args = {
        {SRC, TensorArgument{input_mt}},
        {DST, TensorArgument{output_mt}},
    };

    return ttnn::device_operation::ProgramArtifacts{
        .spec = std::move(spec),
        .run_params = std::move(run_args),
    };
}

}  // namespace ttnn::prim::qsr
