// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "concat_tiled_unaligned_program_factory.hpp"

#include <string>

#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>

#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"
#include "ttnn/operations/core/work_split/work_split_tilize.hpp"
#include "ttnn/operations/data_movement/common/common.hpp"

using namespace tt::constants;
using namespace tt::tt_metal;

namespace ttnn::prim {

namespace {

struct BandGeometry {
    std::vector<uint32_t> in_wt;       // tiles per band per input
    std::vector<uint32_t> in_w_bytes;  // logical row bytes per input
    uint32_t total_in_wt = 0;
    uint32_t out_wt = 0;
    uint32_t num_bands = 0;
    uint32_t element_size = 0;
};

BandGeometry compute_band_geometry(const std::vector<Tensor>& input_tensors) {
    BandGeometry g;
    g.element_size = input_tensors[0].element_size();
    uint32_t out_w_logical = 0;
    g.in_wt.reserve(input_tensors.size());
    g.in_w_bytes.reserve(input_tensors.size());
    for (const auto& t : input_tensors) {
        const uint32_t wt = t.padded_shape()[-1] / TILE_WIDTH;
        g.in_wt.push_back(wt);
        g.in_w_bytes.push_back(t.logical_shape()[-1] * g.element_size);
        g.total_in_wt += wt;
        out_w_logical += t.logical_shape()[-1];
    }
    g.out_wt = tt::div_up(out_w_logical, TILE_WIDTH);
    const auto& first = input_tensors[0];
    const uint32_t padded_rows = first.physical_volume() / first.padded_shape()[-1];
    g.num_bands = padded_rows / TILE_HEIGHT;
    return g;
}

// Per-core DFB bytes the factory allocates; keep in sync with create_program_artifacts.
uint64_t required_dfb_bytes(uint32_t total_in_wt, uint32_t out_wt, uint32_t tile_bytes) {
    // in double-buffered, rm and asm_band single (whole band each), out double-buffered.
    return static_cast<uint64_t>(3 * total_in_wt + 3 * out_wt) * tile_bytes;
}

// L1 left for the DFBs when the output does not exist yet: its worst-case per-bank footprint is reserved.
uint64_t free_l1_before_output(const Tensor& first, uint32_t out_wt, const tt::tt_metal::MemoryConfig& output_mem_config) {
    using namespace ttnn::operations::data_movement;
    ttnn::Shape out_padded_shape = first.padded_shape();
    out_padded_shape[-1] = out_wt * TILE_WIDTH;
    const uint64_t free_l1 = get_max_l1_space(first);
    const uint64_t pending_output_bytes = get_pending_l1_output_reservation(
        first, out_padded_shape, output_mem_config, first.dtype(), Layout::TILE, /*require_constructible=*/true);
    return free_l1 > pending_output_bytes ? free_l1 - pending_output_bytes : 0;
}

// Static conditions of the factory with the input count ignored, so ttnn::concat can also ask it about a
// list that has to be split into groups.
bool is_tiled_unaligned_candidate(
    const std::vector<Tensor>& input_tensors,
    uint32_t normalized_dim,
    unsigned int groups,
    const tt::tt_metal::MemoryConfig& output_mem_config) {
    if (groups != 1 || input_tensors.size() < 2) {
        return false;
    }
    if (output_mem_config.is_sharded()) {
        return false;
    }
    const auto& first = input_tensors[0];
    // device() below is null for host/unallocated storage; bail so concat_impl validates and raises.
    if (!is_device_tensor(first) || !first.is_allocated()) {
        return false;
    }
    // The writer kernel's row assembly (tt_memmove's CPU fallback + tail stores) isn't
    // cache-coherent on Quasar (see the TODO(ARCH_QUASAR) note in common/kernels/common.hpp),
    // so gate this factory off until that's resolved.
    if (first.device()->arch() == tt::ARCH::QUASAR) {
        return false;
    }
    const uint32_t rank = first.logical_shape().rank();
    if (rank < 2 || normalized_dim != rank - 1) {
        return false;
    }
    const DataType dtype = first.dtype();
    if (dtype != DataType::BFLOAT16 && dtype != DataType::FLOAT32) {
        return false;
    }
    bool any_unaligned = false;
    for (const auto& t : input_tensors) {
        if (t.layout() != Layout::TILE || t.is_sharded() || t.storage_type() != StorageType::DEVICE) {
            return false;
        }
        const auto& tile = t.tensor_spec().tile();
        if (tile.get_height() != TILE_HEIGHT || tile.get_width() != TILE_WIDTH) {
            return false;
        }
        any_unaligned |= (t.logical_shape()[-1] != t.padded_shape()[-1]);
    }
    if (!any_unaligned) {
        // Tile-aligned width concat is already handled natively by ConcatProgramFactory.
        return false;
    }

    return compute_band_geometry(input_tensors).num_bands > 0;
}

// Static conditions only (layout, dtype, dims, alignment); no L1 budget. Shared by the
// eligibility check and the post-selection sanity check in create_program_artifacts, which runs
// after the output buffer is allocated and therefore must not re-evaluate the budget.
bool is_supported_tiled_unaligned_config(
    const std::vector<Tensor>& input_tensors,
    uint32_t normalized_dim,
    unsigned int groups,
    const tt::tt_metal::MemoryConfig& output_mem_config) {
    if (!is_tiled_unaligned_candidate(input_tensors, normalized_dim, groups, output_mem_config)) {
        return false;
    }
    // The DFBs hold a whole band of every input at once, so their size is what bounds
    // how many inputs one program can carry. That bound is measured at runtime against the free L1
    // window in can_use_tiled_unaligned_concat, which rejects a call that does not fit; the count
    // limit here is the point past which ttnn::concat groups the inputs instead, so that a count
    // which does not fit is served by several programs rather than falling back to the composite
    // untilize/transpose/chunk pipeline.
    return input_tensors.size() <= kMaxTiledUnalignedConcatInputs;
}

}  // namespace

std::vector<size_t> tiled_unaligned_concat_group_sizes(size_t num_inputs) {
    const size_t num_groups = tt::div_up(num_inputs, kMaxTiledUnalignedConcatInputs);
    std::vector<size_t> sizes(num_groups, num_inputs / num_groups);
    for (size_t i = 0; i < num_inputs % num_groups; ++i) {
        ++sizes[i];
    }
    return sizes;
}

bool can_group_tiled_unaligned_concat(
    const std::vector<Tensor>& input_tensors,
    uint32_t normalized_dim,
    unsigned int groups,
    const tt::tt_metal::MemoryConfig& output_mem_config) {
    if (input_tensors.size() <= kMaxTiledUnalignedConcatInputs ||
        !is_tiled_unaligned_candidate(input_tensors, normalized_dim, groups, output_mem_config)) {
        return false;
    }

    const auto& first = input_tensors[0];
    const uint32_t tile_bytes = tt::tile_size(datatype_to_dataformat_converter(first.dtype()));
    const BandGeometry g = compute_band_geometry(input_tensors);
    const uint64_t free_l1 = free_l1_before_output(first, g.out_wt, output_mem_config);

    struct Width {
        uint32_t logical = 0;
        uint32_t tiles = 0;
    };
    std::vector<Width> widths;
    widths.reserve(input_tensors.size());
    for (const auto& t : input_tensors) {
        widths.push_back({t.logical_shape()[-1], t.padded_shape()[-1] / TILE_WIDTH});
    }

    // Walk the stages that grouping runs, each one concatenating the outputs of the stage before it.
    while (widths.size() > 1) {
        std::vector<Width> outputs;
        auto it = widths.cbegin();
        for (const size_t size : tiled_unaligned_concat_group_sizes(widths.size())) {
            bool aligned = true;
            Width total;
            for (const auto end = it + static_cast<std::ptrdiff_t>(size); it != end; ++it) {
                aligned &= it->logical == it->tiles * TILE_WIDTH;
                total.logical += it->logical;
                total.tiles += it->tiles;
            }
            const uint32_t out_wt = tt::div_up(total.logical, TILE_WIDTH);
            // A tile-aligned group runs on ConcatProgramFactory, which does not hold a whole band.
            if (!aligned && required_dfb_bytes(total.tiles, out_wt, tile_bytes) > free_l1) {
                return false;
            }
            outputs.push_back({total.logical, out_wt});
        }
        widths = std::move(outputs);
    }
    return true;
}

bool can_use_tiled_unaligned_concat(
    const std::vector<Tensor>& input_tensors,
    uint32_t normalized_dim,
    unsigned int groups,
    const tt::tt_metal::MemoryConfig& output_mem_config,
    bool output_already_allocated) {
    using namespace ttnn::operations::data_movement;

    if (!is_supported_tiled_unaligned_config(input_tensors, normalized_dim, groups, output_mem_config)) {
        return false;
    }

    const BandGeometry g = compute_band_geometry(input_tensors);
    const auto& first = input_tensors[0];
    const DataType dtype = first.dtype();
    const tt::DataFormat df = datatype_to_dataformat_converter(dtype);
    const uint32_t tile_bytes = tt::tile_size(df);

    // The DFBs must fit in the L1 window that is actually free right now: get_max_l1_space
    // reads the allocator's lowest occupied compute address, which accounts for every live
    // L1 buffer -- this op's inputs as well as unrelated tensors a model keeps resident.
    // When called before the output buffer exists (the routing hook in ttnn::concat), its
    // worst-case per-bank footprint must be reserved on top; inside the device op the
    // launch infra has already allocated it, so the free window accounts for it and
    // reserving it again would double-count (and mis-route eligible concats).
    const uint64_t free_l1 =
        output_already_allocated ? get_max_l1_space(first) : free_l1_before_output(first, g.out_wt, output_mem_config);
    return required_dfb_bytes(g.total_in_wt, g.out_wt, tile_bytes) <= free_l1;
}

ttnn::device_operation::ProgramArtifacts ConcatTiledUnalignedProgramFactory::create_program_artifacts(
    const ConcatParams& operation_attributes, const ConcatInputs& tensor_args, Tensor& tensor_return_value) {
    using tt::tt_metal::experimental::KernelAdvancedOptions;

    const auto& input_tensors = tensor_args.input_tensors;
    Tensor& output = tensor_return_value;
    const uint32_t num_tensors = input_tensors.size();

    TT_FATAL(
        is_supported_tiled_unaligned_config(
            input_tensors,
            operation_attributes.dim,
            operation_attributes.groups,
            operation_attributes.output_mem_config),
        "ConcatTiledUnalignedProgramFactory selected for an unsupported configuration");

    // Program-scope resource names, function-local so the unity build cannot collide them across ops.
    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};
    const KernelSpecName COMPUTE{"compute"};
    const DFBSpecName IN_DFB{"in"};         // tiled input bands, all tensors sequentially
    const DFBSpecName RM_DFB{"rm"};         // untilized 32x32 blocks, one entry per input tile
    const DFBSpecName ASM_DFB{"asm_band"};  // assembled row-major output band
    const DFBSpecName OUT_DFB{"out"};       // tiled output band
    const TensorParamName OUTPUT{"output"};
    std::vector<TensorParamName> INPUTS;
    INPUTS.reserve(num_tensors);
    for (uint32_t i = 0; i < num_tensors; ++i) {
        INPUTS.emplace_back(TensorParamName{"input_" + std::to_string(i)});
    }

    const BandGeometry g = compute_band_geometry(input_tensors);
    const tt::DataFormat df = datatype_to_dataformat_converter(input_tensors[0].dtype());
    const uint32_t tile_bytes = tt::tile_size(df);
    const uint32_t tile_row_bytes = TILE_WIDTH * g.element_size;
    const uint32_t out_row_bytes = g.out_wt * TILE_WIDTH * g.element_size;
    uint32_t logical_row_bytes = 0;
    for (uint32_t b : g.in_w_bytes) {
        logical_row_bytes += b;
    }
    const uint32_t tail_bytes = out_row_bytes - logical_row_bytes;
    const bool fp32_lossless = input_tensors[0].dtype() == DataType::FLOAT32;

    TT_FATAL(
        output.padded_shape()[-1] == g.out_wt * TILE_WIDTH,
        "Output padded width {} does not match expected {}",
        output.padded_shape()[-1],
        g.out_wt * TILE_WIDTH);

    auto* device = output.device();
    const auto grid_size = device->compute_with_storage_grid_size();
    const CoreRangeSet default_grid(CoreRange({0, 0}, {grid_size.x - 1, grid_size.y - 1}));
    const CoreRangeSet available_grid = operation_attributes.sub_core_grids.value_or(default_grid);
    auto [ncores, all_cores, core_range, core_range_cliff, nbands_per_core, nbands_per_core_cliff] =
        ttnn::split_blocks_for_tilize(available_grid, g.num_bands);

    Group<DataflowBufferSpec> dataflow_buffers;
    dataflow_buffers.reserve(4);
    auto add_dfb = [&](const DFBSpecName& name, uint32_t num_entries) {
        dataflow_buffers.push_back(DataflowBufferSpec{
            .unique_id = name,
            .entry_size = tile_bytes,
            .num_entries = num_entries,
            .data_format_metadata = df,
        });
    };
    add_dfb(IN_DFB, 2 * g.total_in_wt);
    add_dfb(RM_DFB, g.total_in_wt);
    add_dfb(ASM_DFB, g.out_wt);
    add_dfb(OUT_DFB, 2 * g.out_wt);

    // Reader: per band, each input's tile-row back to back. It picks the input with a loop index,
    // so it reaches the inputs positionally through a TensorBindingSequence.
    Group<TensorBinding> reader_tensor_bindings;
    std::vector<std::string> input_accessor_names;
    reader_tensor_bindings.reserve(num_tensors);
    input_accessor_names.reserve(num_tensors);
    for (uint32_t i = 0; i < num_tensors; ++i) {
        input_accessor_names.push_back("in" + std::to_string(i));
        reader_tensor_bindings.push_back(TensorBinding{
            .tensor_parameter_name = INPUTS[i],
            .accessor_name = input_accessor_names.back(),
        });
    }
    KernelSpec reader_spec{
        .unique_id = READER,
        .source =
            "ttnn/cpp/ttnn/operations/data_movement/concat/device/kernels/dataflow/"
            "reader_concat_tiled_unaligned.cpp",
        .dfb_bindings = {ProducerOf(IN_DFB, "in")},
        .tensor_bindings = std::move(reader_tensor_bindings),
        .runtime_arg_schema =
            {
                .runtime_arg_names = {"num_bands", "band_start"},
                .runtime_array_args = {{.name = "in_wt", .size = num_tensors}},
            },
        .hw_config = ttnn::create_reader_datamovement_config(),
        .advanced_options =
            KernelAdvancedOptions{
                .tensor_binding_sequences =
                    {
                        KernelAdvancedOptions::TensorBindingSequence{
                            .sequence_name = "inputs",
                            .members = input_accessor_names,
                        },
                    },
            },
    };

    // Writer doubles as the band assembler: gathers logical rows out of the untilized blocks,
    // zero-fills the output width padding, then ships the retilized band.
    KernelSpec writer_spec{
        .unique_id = WRITER,
        .source =
            "ttnn/cpp/ttnn/operations/data_movement/concat/device/kernels/dataflow/"
            "writer_concat_tiled_unaligned.cpp",
        .dfb_bindings =
            {
                ConsumerOf(RM_DFB, "rm"),
                ProducerOf(ASM_DFB, "asm_band"),
                ConsumerOf(OUT_DFB, "out"),
            },
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = OUTPUT, .accessor_name = "dst"}},
        .compile_time_args =
            {
                {"num_tensors", num_tensors},
                {"out_wt", g.out_wt},
                {"total_in_wt", g.total_in_wt},
                {"tile_row_bytes", tile_row_bytes},
                {"out_row_bytes", out_row_bytes},
                {"tail_bytes", tail_bytes},
            },
        .runtime_arg_schema =
            {
                .runtime_arg_names = {"num_bands", "band_start"},
                .runtime_array_args =
                    {
                        {.name = "in_wt", .size = num_tensors},
                        {.name = "in_w_bytes", .size = num_tensors},
                    },
            },
        .hw_config = ttnn::create_writer_datamovement_config(),
    };

    // The legacy factory set only fp32_dest_acc_en and unpack_to_dest_mode on its compute config; the
    // ComputeHardwareConfig defaults match the rest of the legacy descriptor defaults.
    ComputeHardwareConfig::ComputeUnpackModes unpack_modes;
    if (fp32_lossless) {
        unpack_modes[IN_DFB] = UnpackMode::UnpackToDest;
        unpack_modes[ASM_DFB] = UnpackMode::UnpackToDest;
    }
    KernelSpec compute_spec{
        .unique_id = COMPUTE,
        .source =
            "ttnn/cpp/ttnn/operations/data_movement/concat/device/kernels/compute/"
            "concat_untilize_retilize.cpp",
        // Legacy compute kernels default to O3; Metal 2.0 defaults to O2.
        .compiler_options = {.opt_level = KernelBuildOptLevel::O3},
        .dfb_bindings =
            {
                ConsumerOf(IN_DFB, "in"),
                ProducerOf(RM_DFB, "rm"),
                ConsumerOf(ASM_DFB, "asm_band"),
                ProducerOf(OUT_DFB, "out"),
            },
        .compile_time_args =
            {
                {"total_in_wt", g.total_in_wt},
                {"out_wt", g.out_wt},
                {"fp32_lossless", static_cast<uint32_t>(fp32_lossless)},
            },
        .runtime_arg_schema = {.runtime_arg_names = {"num_bands"}},
        .hw_config =
            ComputeHardwareConfig{
                .fpu_math_fidelity = MathFidelity::HiFi4,
                .enable_32_bit_dest = fp32_lossless,
                .unpack_modes = std::move(unpack_modes),
            },
    };

    Group<KernelSpec> kernels;
    kernels.reserve(3);
    kernels.push_back(std::move(reader_spec));
    kernels.push_back(std::move(writer_spec));
    kernels.push_back(std::move(compute_spec));

    Group<TensorParameter> tensor_parameters;
    tensor_parameters.reserve(num_tensors + 1);
    for (uint32_t i = 0; i < num_tensors; ++i) {
        tensor_parameters.push_back(TensorParameter{
            .unique_id = INPUTS[i],
            .spec = input_tensors[i].tensor_spec(),
        });
    }
    tensor_parameters.push_back(TensorParameter{
        .unique_id = OUTPUT,
        .spec = output.tensor_spec(),
    });

    ProgramSpec spec{
        .name = "concat_tiled_unaligned",
        .kernels = std::move(kernels),
        .dataflow_buffers = std::move(dataflow_buffers),
        .tensor_parameters = std::move(tensor_parameters),
        .work_units =
            {
                WorkUnitSpec{
                    .name = "main",
                    .kernels = {READER, WRITER, COMPUTE},
                    .target_nodes = all_cores,
                },
            },
    };

    KernelRunArgs reader_run_args{.kernel = READER};
    KernelRunArgs writer_run_args{.kernel = WRITER};
    KernelRunArgs compute_run_args{.kernel = COMPUTE};

    const bool has_cliff = !core_range_cliff.empty();
    const auto cores = corerange_to_cores(all_cores);
    uint32_t band_start = 0;
    for (uint32_t i = 0; i < ncores; ++i) {
        const CoreCoord& core = cores[i];
        const uint32_t nbands = (has_cliff && i == ncores - 1) ? nbands_per_core_cliff : nbands_per_core;

        AddRuntimeArgsForNode(
            reader_run_args.runtime_arg_values, core, {{"num_bands", nbands}, {"band_start", band_start}});
        reader_run_args.runtime_array_arg_values["in_wt"][core] = g.in_wt;

        AddRuntimeArgsForNode(
            writer_run_args.runtime_arg_values, core, {{"num_bands", nbands}, {"band_start", band_start}});
        writer_run_args.runtime_array_arg_values["in_wt"][core] = g.in_wt;
        writer_run_args.runtime_array_arg_values["in_w_bytes"][core] = g.in_w_bytes;

        AddRuntimeArgsForNode(compute_run_args.runtime_arg_values, core, {{"num_bands", nbands}});

        band_start += nbands;
    }
    TT_FATAL(band_start == g.num_bands, "Band split covered {} of {} bands", band_start, g.num_bands);

    ProgramRunArgs run_args;
    run_args.kernel_run_args.reserve(3);
    run_args.kernel_run_args.push_back(std::move(reader_run_args));
    run_args.kernel_run_args.push_back(std::move(writer_run_args));
    run_args.kernel_run_args.push_back(std::move(compute_run_args));
    for (uint32_t i = 0; i < num_tensors; ++i) {
        run_args.tensor_args.emplace(INPUTS[i], input_tensors[i].mesh_tensor());
    }
    run_args.tensor_args.emplace(OUTPUT, output.mesh_tensor());

    return ttnn::device_operation::ProgramArtifacts{
        .spec = std::move(spec),
        .run_params = std::move(run_args),
    };
}

}  // namespace ttnn::prim
