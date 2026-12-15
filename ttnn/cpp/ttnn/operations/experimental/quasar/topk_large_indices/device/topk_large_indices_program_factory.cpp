// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "topk_large_indices_program_factory.hpp"

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/workload/specification/tensor_spec_relaxations.hpp>

#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"

#include <optional>
#include <tuple>
#include <vector>

namespace ttnn::operations::experimental::quasar::topk_large_indices::program {

using namespace tt::tt_metal;

namespace {

struct RuntimeShapeArgs {
    uint32_t num_rows = 0;
    uint32_t search_len = 0;
    uint32_t input_row_bytes = 0;
};

enum class LlkTargetK : uint32_t {
    K512 = 512,
    K1024 = 1024,
    K2048 = 2048,
};

constexpr uint32_t to_uint32(LlkTargetK target_k) { return static_cast<uint32_t>(target_k); }

LlkTargetK snap_to_llk_target_k(uint32_t k) {
    if (k <= to_uint32(LlkTargetK::K512)) {
        return LlkTargetK::K512;
    }
    if (k <= to_uint32(LlkTargetK::K1024)) {
        return LlkTargetK::K1024;
    }
    return LlkTargetK::K2048;
}

RuntimeShapeArgs get_runtime_shape_args(const Tensor& input, std::optional<uint32_t> valid_length) {
    const auto& shape = input.logical_shape();
    const uint32_t n = shape[shape.rank() - 1];
    // Number of columns to actually read and scan per row. Defaults to the full physical width n; a
    // valid_length bounds it to the real prefix so the stale tail is never read or ranked. The row STRIDE
    // (input_row_bytes) stays n so per-row addressing is unchanged — only how much we pull from each row shrinks.
    const uint32_t search_len = valid_length.value_or(n);
    return RuntimeShapeArgs{
        .num_rows = flattened_rows_excluding_last_dim(shape),
        .search_len = search_len,
        .input_row_bytes = n * input.element_size()};
}

uint32_t rows_for_core(
    const CoreCoord& core,
    const CoreRangeSet& core_group_1,
    const CoreRangeSet& core_group_2,
    uint32_t num_rows_per_core_group_1,
    uint32_t num_rows_per_core_group_2) {
    if (core_group_1.contains(core)) {
        return num_rows_per_core_group_1;
    }
    if (core_group_2.contains(core)) {
        return num_rows_per_core_group_2;
    }
    return 0;
}

const KernelSpecName READER{"reader"};
const KernelSpecName COMPUTE{"compute"};
const KernelSpecName WRITER{"writer"};
const TensorParamName INPUT{"input"};
const TensorParamName INDICES{"indices"};
const TensorParamName VALID_LENGTH{"valid_length"};
const TensorParamName VALID_END{"valid_end"};

// Whether the compiled program halves the leftover rows across core pairs. Every input is in the program hash.
bool program_row_split(const operation_attributes_t& attrs, const Tensor& input) {
    const auto& shape = input.logical_shape();
    return row_split_enabled(
        attrs.k,
        flattened_rows_excluding_last_dim(shape),
        shape[-1],
        static_cast<uint32_t>(attrs.resolved_worker_core_grid.num_cores()));
}

// The run args of the cache miss and of every cache hit: the tensors, the search length and row width, and the
// row assignment of every core in the grid, zero-row cores included. One source, so the two cannot drift.
ProgramRunArgs make_run_args(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args, const Tensor& indices) {
    const auto& input = tensor_args.input_tensor;
    const auto* device = input.device();
    const uint32_t llk_k = to_uint32(snap_to_llk_target_k(operation_attributes.k));
    const auto shape_args = get_runtime_shape_args(input, operation_attributes.valid_length);
    const bool row_split_on = program_row_split(operation_attributes, input);
    const auto assignments = derive_core_row_assignments(
        operation_attributes.resolved_worker_core_grid,
        shape_args.num_rows,
        tt::div_up(shape_args.search_len, llk_k),
        row_split_on);

    KernelRunArgs reader_run_args{
        .kernel = READER,
        .common_runtime_arg_values = {
            {"search_length", shape_args.search_len}, {"input_row_bytes", shape_args.input_row_bytes}}};
    KernelRunArgs compute_run_args{
        .kernel = COMPUTE, .common_runtime_arg_values = {{"search_length", shape_args.search_len}}};
    KernelRunArgs writer_run_args{.kernel = WRITER};
    for (const auto& assignment : assignments) {
        const CoreCoord& core = assignment.core;
        AddRuntimeArgsForNode(
            reader_run_args.runtime_arg_values,
            core,
            {{"start_row", assignment.start_row}, {"num_rows", assignment.num_rows}});
        AddRuntimeArgsForNode(compute_run_args.runtime_arg_values, core, {{"num_rows", assignment.num_rows}});
        AddRuntimeArgsForNode(
            writer_run_args.runtime_arg_values,
            core,
            {{"start_row", assignment.start_row}, {"num_rows", assignment.num_rows}});
        if (!row_split_on) {
            continue;
        }
        const uint32_t has_split = assignment.has_split ? 1u : 0u;
        const uint32_t second_half = assignment.second_half ? 1u : 0u;
        const auto partner = assignment.has_split
                                 ? device->worker_core_from_logical_core(assignments[assignment.partner_index].core)
                                 : CoreCoord{0, 0};
        AddRuntimeArgsForNode(
            reader_run_args.runtime_arg_values,
            core,
            {{"split_row", assignment.split_row}, {"has_split", has_split}, {"second_half", second_half}});
        AddRuntimeArgsForNode(
            compute_run_args.runtime_arg_values, core, {{"has_split", has_split}, {"second_half", second_half}});
        AddRuntimeArgsForNode(
            writer_run_args.runtime_arg_values,
            core,
            {{"has_split", has_split},
             {"second_half", second_half},
             {"partner_noc_x", static_cast<uint32_t>(partner.x)},
             {"partner_noc_y", static_cast<uint32_t>(partner.y)},
             {"split_row", assignment.split_row}});
    }

    ProgramRunArgs run_args;
    run_args.kernel_run_args = {std::move(reader_run_args), std::move(compute_run_args), std::move(writer_run_args)};
    run_args.tensor_args = {{INPUT, input.mesh_tensor()}, {INDICES, indices.mesh_tensor()}};
    if (tensor_args.has_valid_length_metadata()) {
        run_args.tensor_args.emplace(VALID_LENGTH, tensor_args.valid_length_tensor->mesh_tensor());
    }
    if (tensor_args.has_valid_end_metadata()) {
        run_args.tensor_args.emplace(VALID_END, tensor_args.valid_end_tensor->mesh_tensor());
    }
    return run_args;
}

}  // namespace

ComputeBodyMode compute_body_mode(uint32_t k, uint32_t input_last_dim) {
    const uint32_t llk_k = to_uint32(snap_to_llk_target_k(k));

    // For an internal K >= 1024, segmented fusion handles every width with
    // one binary; rows of at most 32 chunks naturally execute as one segment.
    // Gate on the snapped LLK K so public k values in [528, 1008] get the same
    // fused body as k=1024 instead of silently falling back to classic.
    if (llk_k >= to_uint32(LlkTargetK::K1024)) {
        return ComputeBodyMode::FusedSegmented;
    }

    const uint32_t physical_chunks = tt::div_up(input_last_dim, llk_k);
    return physical_chunks <= max_fused_chunks ? ComputeBodyMode::FusedEndToEnd : ComputeBodyMode::Classic;
}

bool multi_chunk_rows(uint32_t k, uint32_t input_last_dim) {
    return tt::div_up(input_last_dim, to_uint32(snap_to_llk_target_k(k))) >= 2;
}

bool long_rows(uint32_t k, uint32_t input_last_dim) {
    return tt::div_up(input_last_dim, to_uint32(snap_to_llk_target_k(k))) > max_fused_chunks;
}

bool row_split_enabled(uint32_t k, uint32_t num_rows, uint32_t input_last_dim, uint32_t num_cores) {
    return compute_body_mode(k, input_last_dim) != ComputeBodyMode::Classic && multi_chunk_rows(k, input_last_dim) &&
           row_split_possible(num_rows, num_cores);
}

bool split_whole_rows(uint32_t k, uint32_t num_rows, uint32_t input_last_dim, uint32_t num_cores) {
    // The Classic body has no split form either (see row_split_enabled).
    if (compute_body_mode(k, input_last_dim) == ComputeBodyMode::Classic) {
        return false;
    }
    // Only K' 2048 has a split body for a row past one fused segment. Below that the split needs the whole row
    // to fit a segment, so a longer row could never take it, and compiling reduce_split_row for such a program
    // just spends kernel config buffer on a path it cannot reach.
    if (long_rows(k, input_last_dim) && to_uint32(snap_to_llk_target_k(k)) != to_uint32(LlkTargetK::K2048)) {
        return false;
    }
    return multi_chunk_rows(k, input_last_dim) && (!row_split_possible(num_rows, num_cores) || num_rows >= num_cores);
}

std::vector<CoreRowAssignment> derive_core_row_assignments(
    const CoreRangeSet& core_grid, uint32_t num_rows, uint32_t num_chunks, bool row_split) {
    TT_FATAL(num_rows > 0, "topk_large_indices requires at least one row of work");
    TT_FATAL(num_chunks > 0, "topk_large_indices requires at least one chunk per row");
    const auto all_cores = corerange_to_cores(core_grid, std::nullopt, true);
    const uint64_t num_cores = all_cores.size();

    // Every core takes the same number of whole rows; the rows left over are halved across core pairs when two
    // cores per row are free, so no core works a whole row more than the others.
    const uint32_t whole_rounds = static_cast<uint32_t>(num_rows / num_cores);
    const uint32_t split_rows = static_cast<uint32_t>(num_rows % num_cores);
    // Without the compiled transfer code the caller reads only start_row and num_rows, and the halved layout
    // does not describe a contiguous row range -- producing it anyway would drop rows. The geometry test is
    // row_split_possible's, threaded through rather than re-derived, so the two cannot disagree.
    const bool pair_split =
        row_split && row_split_possible(num_rows, static_cast<uint32_t>(num_cores)) && num_chunks >= 2;

    if (pair_split) {
        const uint64_t num_units = 2ull * split_rows;
        // Every unit below num_units reads assignments[unit ^ 1], so the pair range must fit the grid.
        // row_split_possible() already guarantees this; restated here because the loop below indexes on it.
        TT_FATAL(
            num_units <= num_cores,
            "topk_large_indices halved {} rows over {} cores, needing {} of them",
            split_rows,
            num_cores,
            num_units);
        std::vector<CoreRowAssignment> assignments;
        assignments.reserve(all_cores.size());
        for (uint64_t unit = 0; unit < all_cores.size(); ++unit) {
            CoreRowAssignment assignment{
                .core = all_cores[unit],
                .start_row = static_cast<uint32_t>(unit * whole_rounds),
                .num_rows = whole_rounds};
            if (unit < num_units) {
                // Halves of one row are adjacent, so the partner is the unit with the low bit flipped.
                assignment.num_rows += 1;
                assignment.partner_index = static_cast<uint32_t>(unit ^ 1ull);
                assignment.split_row = static_cast<uint32_t>(uint64_t{whole_rounds} * num_cores + unit / 2);
                assignment.has_split = true;
                assignment.second_half = (unit & 1ull) != 0;
            }
            assignments.push_back(assignment);
        }
        return assignments;
    }

    const auto work_split = tt::tt_metal::split_work_to_cores(core_grid, num_rows, true);
    const auto num_active_cores = std::get<0>(work_split);
    const auto& core_group_1 = std::get<2>(work_split);
    const auto& core_group_2 = std::get<3>(work_split);
    const auto num_rows_per_core_group_1 = std::get<4>(work_split);
    const auto num_rows_per_core_group_2 = std::get<5>(work_split);
    TT_FATAL(num_active_cores > 0, "topk_large_indices requires at least one row of work");

    std::vector<CoreRowAssignment> assignments;
    assignments.reserve(all_cores.size());
    uint32_t start_row = 0;
    for (const auto& core : all_cores) {
        const uint32_t rows =
            rows_for_core(core, core_group_1, core_group_2, num_rows_per_core_group_1, num_rows_per_core_group_2);
        TT_FATAL(
            rows <= num_rows_per_core_group_1,
            "topk_large_indices assigned {} rows to a core, expected at most {}",
            rows,
            num_rows_per_core_group_1);
        assignments.push_back(CoreRowAssignment{.core = core, .start_row = start_row, .num_rows = rows});
        start_row += rows;
    }
    TT_FATAL(start_row == num_rows, "topk_large_indices assigned {} rows, expected {}", start_row, num_rows);
    return assignments;
}

ttnn::device_operation::ProgramArtifacts TopkLargeIndicesProgramFactory::create_program_artifacts(
    const operation_attributes_t& operation_attributes,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& tensor_return_value) {
    const auto& input = tensor_args.input_tensor;
    auto& indices = tensor_return_value;

    const uint32_t k = operation_attributes.k;
    const auto llk_target_k = snap_to_llk_target_k(k);
    const uint32_t llk_k = to_uint32(llk_target_k);
    const uint32_t tiles_per_sequence = (llk_k + tt::constants::TILE_HW - 1) / tt::constants::TILE_HW;

    // The caller-selected structural core grid is fixed in the hash, so cache hits can change shape without ever
    // placing kernels or DFBs on cores owned by another subdevice.
    const auto& all_cores = operation_attributes.resolved_worker_core_grid;

    const uint32_t input_chunk_bytes = llk_k * input.element_size();
    const uint32_t input_tile_bytes = tt::constants::TILE_HW * input.element_size();
    constexpr uint32_t row_slice_elements = tt::constants::FACE_WIDTH;
    const uint32_t source_slices_per_row = llk_k / row_slice_elements;
    const uint32_t output_slices_per_row = k / row_slice_elements;
    const uint32_t indices_slice_bytes = row_slice_elements * indices.element_size();
    const uint32_t indices_row_bytes = k * indices.element_size();
    const uint32_t indices_dfb_row_bytes = llk_k * indices.element_size();
    constexpr uint32_t survivor_tile_bytes = tt::constants::TILE_HW * sizeof(uint32_t);
    const uint32_t survivor_tiles = 2 * tiles_per_sequence;
    const uint32_t survivor_bytes = survivor_tiles * survivor_tile_bytes;

    const bool has_meta = tensor_args.has_valid_length_metadata();
    const bool has_vend = tensor_args.has_valid_end_metadata();
    // A row of one chunk cannot be halved, so its program carries no transfer code (multi_chunk_rows and
    // row_split_possible are both in the program hash).
    const bool row_split_on = program_row_split(operation_attributes, input);

    const uint32_t input_last_dim = input.logical_shape()[-1];
    const uint32_t num_cores = static_cast<uint32_t>(all_cores.num_cores());
    const auto body_mode = compute_body_mode(k, input_last_dim);
    const bool rows_are_multi_chunk = multi_chunk_rows(k, input_last_dim);
    const bool whole_rows_split =
        split_whole_rows(k, flattened_rows_excluding_last_dim(input.logical_shape()), input_last_dim, num_cores);
    const bool rows_are_long = long_rows(k, input_last_dim);
    // The K' 2048 segmented body holds its unfused accumulator in L1 while a later segment is split across the
    // threads: two sequences of raw 32-bit words, packed out of Dst and unpacked back. Whole rows and
    // block-aligned halves both take it, but only past one segment -- a shorter row never touches the DFB.
    const bool has_acc = llk_k == to_uint32(LlkTargetK::K2048) && whole_rows_split && rows_are_long;
    // K' 512 writes the packed row as it is; wider rows reorder it through a scratch row first.
    const bool has_indices_scratch = llk_target_k != LlkTargetK::K512;

    const DFBSpecName INPUT_DFB{"input"};
    const DFBSpecName INDICES_DFB{"indices"};
    const DFBSpecName INDICES_SCRATCH_DFB{"indices_scratch"};
    // Reader-to-compute mailbox for the derived chunk count and tail length. It also receives the metadata read.
    const DFBSpecName META_DFB{"meta"};
    // Row split: a partner's survivor lands in the landing DFB (one survivor, same address on every core).
    const DFBSpecName LANDING_DFB{"landing"};
    const DFBSpecName SEND_DFB{"send"};
    const DFBSpecName ACC_DFB{"acc"};
    const SemaphoreSpecName CREDIT_SEM{"credit"};
    const SemaphoreSpecName DATA_SEM{"data"};

    ProgramSpec spec{.name = "topk_large_indices"};

    constexpr uint32_t dfb_depth = 2;
    spec.dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = INPUT_DFB,
        .entry_size = input_tile_bytes,
        .num_entries = dfb_depth * tiles_per_sequence,
        .data_format_metadata = tt::DataFormat::Float16_b,
    });
    // K' 512 packs half-height (16 x 32) index tiles.
    spec.dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = INDICES_DFB,
        .entry_size = indices_dfb_row_bytes,
        .num_entries = dfb_depth,
        .data_format_metadata = tt::DataFormat::Float32,
        .tile_format_metadata = llk_target_k == LlkTargetK::K512
                                    ? std::optional<Tile>(Tile({tt::constants::FACE_HEIGHT, tt::constants::TILE_WIDTH}))
                                    : std::nullopt,
    });
    if (has_indices_scratch) {
        spec.dataflow_buffers.push_back(DataflowBufferSpec{
            .unique_id = INDICES_SCRATCH_DFB,
            .entry_size = indices_row_bytes,
            .num_entries = 1,
            .data_format_metadata = tt::DataFormat::Float32,
        });
    }
    if (has_meta) {
        constexpr uint32_t meta_entry_bytes = 64;
        spec.dataflow_buffers.push_back(DataflowBufferSpec{
            .unique_id = META_DFB,
            .entry_size = meta_entry_bytes,
            .num_entries = 1,
            .data_format_metadata = tt::DataFormat::UInt32,
        });
    }
    // Raw 32 bit words: the index tiles are integers and must not pass through the float packer.
    const DataflowBufferSpec survivor_dfb{
        .entry_size = survivor_tile_bytes,
        .num_entries = survivor_tiles,
        .data_format_metadata = tt::DataFormat::UInt32};
    if (row_split_on) {
        auto landing_dfb = survivor_dfb;
        landing_dfb.unique_id = LANDING_DFB;
        auto send_dfb = survivor_dfb;
        send_dfb.unique_id = SEND_DFB;
        spec.dataflow_buffers.push_back(std::move(landing_dfb));
        spec.dataflow_buffers.push_back(std::move(send_dfb));
        spec.semaphores.push_back(SemaphoreSpec{.unique_id = CREDIT_SEM, .target_nodes = all_cores});
        spec.semaphores.push_back(SemaphoreSpec{.unique_id = DATA_SEM, .target_nodes = all_cores});
    }
    if (has_acc) {
        // Same shape as a survivor: two sequences of raw 32-bit words.
        auto acc_dfb = survivor_dfb;
        acc_dfb.unique_id = ACC_DFB;
        spec.dataflow_buffers.push_back(std::move(acc_dfb));
    }

    // The row count and width vary across cache hits of one program; every kernel quantity that depends on them
    // is a runtime arg, and the input's page stride follows the bound tensor. The output's page is k indices.
    spec.tensor_parameters.push_back(TensorParameter{
        .unique_id = INPUT,
        .spec = input.tensor_spec(),
        .relaxations = {.dynamic_tensor_shape = true, .relax_logical_rank = true}});
    spec.tensor_parameters.push_back(TensorParameter{
        .unique_id = INDICES,
        .spec = indices.tensor_spec(),
        .relaxations = {.dynamic_tensor_shape = true, .relax_logical_rank = true, .match_page_size = true}});
    if (has_meta) {
        spec.tensor_parameters.push_back(
            TensorParameter{.unique_id = VALID_LENGTH, .spec = tensor_args.valid_length_tensor->tensor_spec()});
    }
    if (has_vend) {
        spec.tensor_parameters.push_back(
            TensorParameter{.unique_id = VALID_END, .spec = tensor_args.valid_end_tensor->tensor_spec()});
    }

    const KernelSpec::CompilerOptions::Defines row_split_define{{"ROW_SPLIT", row_split_on ? "1" : "0"}};

    // The reader streams the input rows from DRAM, the heavy traffic; the writer emits k indices per row and
    // the row-split survivor hand-off, so it takes whichever NoC the reader leaves free.
    const auto reader_noc = operation_attributes.dram_read_noc;
    const auto writer_noc = reader_noc == NOC::NOC_0 ? NOC::NOC_1 : NOC::NOC_0;

    KernelSpec reader{
        .unique_id = READER,
        .source = "ttnn/cpp/ttnn/operations/experimental/quasar/topk_large_indices/device/kernels/reader.cpp",
        .compiler_options = {.defines = row_split_define},
        .dfb_bindings = {ProducerOf(INPUT_DFB, "input")},
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = INPUT, .accessor_name = "input"}},
        .compile_time_args =
            {{"chunk_bytes", input_chunk_bytes},
             {"tile_bytes", input_tile_bytes},
             {"tiles_per_chunk", tiles_per_sequence},
             {"metadata_mode", has_meta ? 1u : 0u},
             {"meta_offset", has_meta ? operation_attributes.valid_length_offset : 0u}},
        .runtime_arg_schema =
            {.runtime_arg_names = {"start_row", "num_rows"},
             .common_runtime_arg_names = {"search_length", "input_row_bytes"}},
        .hw_config = ttnn::create_reader_datamovement_config(),
    };
    std::get<DataMovementHardwareConfig>(reader.hw_config).config_1xx->noc = reader_noc;
    if (has_meta) {
        reader.dfb_bindings.push_back(ProducerOf(META_DFB, "meta"));
        reader.tensor_bindings.push_back(TensorBinding{.tensor_parameter_name = VALID_LENGTH, .accessor_name = "meta"});
    }
    if (has_vend) {
        reader.tensor_bindings.push_back(
            TensorBinding{.tensor_parameter_name = VALID_END, .accessor_name = "valid_end"});
    }

    // The 32-bit DFBs the compute consumes unpack to SrcA/B (the default), which a 32-bit Dest must name explicitly.
    ComputeHardwareConfig::ComputeUnpackModes unpack_modes;
    KernelSpec compute{
        .unique_id = COMPUTE,
        .source = "ttnn/cpp/ttnn/operations/experimental/quasar/topk_large_indices/device/kernels/compute.cpp",
        .compiler_options = {.defines = row_split_define, .opt_level = KernelBuildOptLevel::O3},
        .dfb_bindings = {ConsumerOf(INPUT_DFB, "input"), ProducerOf(INDICES_DFB, "indices")},
        .compile_time_args =
            {{"llk_k", llk_k},
             {"body_mode", static_cast<uint32_t>(body_mode)},
             {"valid_length_from_metadata", has_meta ? 1u : 0u},
             {"multi_chunk_rows", rows_are_multi_chunk ? 1u : 0u},
             {"has_acc", has_acc ? 1u : 0u},
             {"split_whole_rows", whole_rows_split ? 1u : 0u},
             {"long_rows", rows_are_long ? 1u : 0u}},
        .runtime_arg_schema = {.runtime_arg_names = {"num_rows"}, .common_runtime_arg_names = {"search_length"}},
    };
    if (has_meta) {
        compute.dfb_bindings.push_back(ConsumerOf(META_DFB, "meta"));
        unpack_modes.emplace(META_DFB, UnpackMode::UnpackToSrc);
    }
    if (row_split_on) {
        compute.dfb_bindings.push_back(ConsumerOf(LANDING_DFB, "landing"));
        compute.dfb_bindings.push_back(ProducerOf(SEND_DFB, "send"));
        unpack_modes.emplace(LANDING_DFB, UnpackMode::UnpackToSrc);
    }
    if (has_acc) {
        compute.dfb_bindings.push_back(ProducerOf(ACC_DFB, "acc"));
        compute.dfb_bindings.push_back(ConsumerOf(ACC_DFB, "acc"));
        unpack_modes.emplace(ACC_DFB, UnpackMode::UnpackToSrc);
    }
    compute.hw_config = ComputeHardwareConfig{
        .fpu_math_fidelity = MathFidelity::HiFi4,
        .sfpu_precision_mode = Precision::Precise,
        // TopK XL stores fused BF16-value/u16-index words and unfused UINT32 indices in 32-bit DEST lanes.
        .enable_32_bit_dest = true,
        // K=2048 multi-chunk merge uses DEST slots 0..7; FP32 half-sync mode exposes only 4 tiles.
        .double_buffer_dest = false,
        .unpack_modes = std::move(unpack_modes),
    };

    KernelSpec writer{
        .unique_id = WRITER,
        .source = "ttnn/cpp/ttnn/operations/experimental/quasar/topk_large_indices/device/kernels/writer.cpp",
        .compiler_options = {.defines = row_split_define},
        .dfb_bindings = {ConsumerOf(INDICES_DFB, "indices")},
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = INDICES, .accessor_name = "indices"}},
        .compile_time_args =
            {{"indices_row_bytes", indices_row_bytes},
             {"source_slices_per_row", source_slices_per_row},
             {"output_slices_per_row", output_slices_per_row},
             {"indices_slice_bytes", indices_slice_bytes},
             {"survivor_tiles", survivor_tiles},
             {"survivor_bytes", survivor_bytes}},
        .runtime_arg_schema = {.runtime_arg_names = {"start_row", "num_rows"}},
        .hw_config = ttnn::create_writer_datamovement_config(),
    };
    std::get<DataMovementHardwareConfig>(writer.hw_config).config_1xx->noc = writer_noc;
    if (has_indices_scratch) {
        writer.dfb_bindings.push_back(ProducerOf(INDICES_SCRATCH_DFB, "indices_scratch"));
        writer.dfb_bindings.push_back(ConsumerOf(INDICES_SCRATCH_DFB, "indices_scratch"));
    }
    if (row_split_on) {
        writer.dfb_bindings.push_back(ProducerOf(LANDING_DFB, "landing"));
        writer.dfb_bindings.push_back(ConsumerOf(SEND_DFB, "send"));
        writer.semaphore_bindings = {
            SemaphoreBinding{.semaphore_spec_name = CREDIT_SEM, .accessor_name = "credit"},
            SemaphoreBinding{.semaphore_spec_name = DATA_SEM, .accessor_name = "data"}};
        for (const char* name : {"split_row", "has_split", "second_half"}) {
            reader.runtime_arg_schema.runtime_arg_names.push_back(name);
        }
        for (const char* name : {"has_split", "second_half"}) {
            compute.runtime_arg_schema.runtime_arg_names.push_back(name);
        }
        for (const char* name : {"has_split", "second_half", "partner_noc_x", "partner_noc_y", "split_row"}) {
            writer.runtime_arg_schema.runtime_arg_names.push_back(name);
        }
    }

    spec.kernels = {std::move(reader), std::move(compute), std::move(writer)};
    spec.work_units = {
        WorkUnitSpec{.name = "topk_large_indices", .kernels = {READER, COMPUTE, WRITER}, .target_nodes = all_cores}};

    return ttnn::device_operation::ProgramArtifacts{
        .spec = std::move(spec), .run_params = make_run_args(operation_attributes, tensor_args, indices)};
}

ProgramRunArgs TopkLargeIndicesProgramFactory::override_runtime_arguments(
    const operation_attributes_t& operation_attributes,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& tensor_return_value,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_dispatch_coordinate*/) {
    return make_run_args(operation_attributes, tensor_args, tensor_return_value);
}

}  // namespace ttnn::operations::experimental::quasar::topk_large_indices::program
