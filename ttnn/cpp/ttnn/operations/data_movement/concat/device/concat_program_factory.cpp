// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/data_movement/concat/device/concat_program_factory.hpp"

#include <algorithm>
#include <functional>
#include <string>
#include <vector>

#include "ttnn/tensor/tensor.hpp"

#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>

#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"
#include "ttnn/operations/core/program_cache_l1.hpp"

namespace ttnn::prim {

uint32_t ConcatProgramFactory::quasar_tiles_per_batch(
    const ConcatParams& operation_attributes, const ConcatInputs& tensor_args) {
    using namespace tt::tt_metal;
    const auto& input = tensor_args.input_tensors.front();
    auto* device = input.device();
    if (device->arch() != tt::ARCH::QUASAR || input.layout() != Layout::TILE ||
        operation_attributes.output_mem_config.is_sharded() ||
        std::ranges::any_of(tensor_args.input_tensors, [](const Tensor& t) { return t.is_sharded(); })) {
        return 0;
    }
    // The writer's barrier waits for the acknowledgements of a whole batch, which for a DRAM output is a round trip
    // over a DRAM link, so a batch is kept to 16 KB (8 bfloat16 tiles, 4 float32 tiles) and 32 tiles.
    constexpr uint32_t max_tiles_per_batch = 32;
    constexpr uint32_t max_batch_bytes = 16 * 1024;
    const uint32_t tile_bytes = tt::tile_size(datatype_to_dataformat_converter(input.dtype()));
    const uint32_t tiles = std::clamp(max_batch_bytes / tile_bytes, 1u, max_tiles_per_batch);
    // The staging ring holds two batches where the per-tile kernels need two tiles. A batch of one tile is the
    // per-tile path.
    const uint64_t ring_bytes = uint64_t{2} * tiles * tile_bytes;
    if (tiles < 2 || ring_bytes > ttnn::operations::core::usable_program_l1_capacity(device)) {
        return 0;
    }
    return tiles;
}

ttnn::device_operation::ProgramArtifacts ConcatProgramFactory::create_program_artifacts(
    const ConcatParams& operation_attributes, const ConcatInputs& tensor_args, Tensor& tensor_return_value) {
    using namespace tt::constants;
    using namespace tt::tt_metal;
    using tt::tt_metal::experimental::AdvancedKernelRunArgs;
    using tt::tt_metal::experimental::KernelAdvancedOptions;

    const uint32_t dim = operation_attributes.dim;
    const auto& sub_core_grids = operation_attributes.sub_core_grids;

    // Work against the Metalium device-tensor type throughout; the TTNN wrappers only carry us in.
    const auto& output = tensor_return_value.mesh_tensor();
    const uint32_t num_input_tensors = tensor_args.input_tensors.size();
    std::vector<std::reference_wrapper<const MeshTensor>> inputs;
    inputs.reserve(num_input_tensors);
    for (const auto& input_tensor : tensor_args.input_tensors) {
        inputs.emplace_back(input_tensor.mesh_tensor());
    }

    // Program-scope resource names. Declared function-local (not at namespace scope) so that the
    // unity build, which concatenates every op's factory into one translation unit, cannot collide
    // these very generic identifiers across ops.
    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};
    const DFBSpecName SRC0_DFB{"src0"};
    const TensorParamName OUTPUT{"output"};
    // One TensorParameter per input. The count is an op attribute (up to 47 inputs), so these are
    // built rather than declared.
    std::vector<TensorParamName> INPUTS;
    INPUTS.reserve(num_input_tensors);
    for (uint32_t i = 0; i < num_input_tensors; ++i) {
        INPUTS.emplace_back(TensorParamName{"input_" + std::to_string(i)});
    }

    const auto& device = output.device();

    const tt::DataFormat dfb_data_format = datatype_to_dataformat_converter(output.dtype());
    const bool rm_layout = output.layout() == Layout::ROW_MAJOR;
    constexpr bool rm_orientation = false;

    uint32_t num_output_pages;
    uint32_t single_page_size;
    // Max over every input's alignment (not just inputs[0]) so mixed L1/DRAM inputs don't overflow the DFB page.
    uint32_t common_align_len = output.mesh_buffer().get_reference_buffer()->alignment();
    for (const auto& in : inputs) {
        common_align_len = std::max(common_align_len, in.get().mesh_buffer().get_reference_buffer()->alignment());
    }
    if (rm_layout) {
        num_output_pages = output.physical_volume() / output.padded_shape()[-1];
        single_page_size = tt::align(output.element_size() * output.padded_shape()[-1], common_align_len);
    } else {
        num_output_pages = output.physical_volume() / TILE_HW;
        single_page_size = tt::tile_size(dfb_data_format);
    }

    CoreRangeSet all_cores;
    CoreRangeSet core_group_1;
    CoreRangeSet core_group_2;
    uint32_t num_cores;
    uint32_t num_tiles_per_core_group_1;
    uint32_t num_tiles_per_core_group_2;
    uint32_t num_cores_x = 0;
    uint32_t num_cores_y = 0;
    std::vector<CoreCoord> cores_list;

    if (sub_core_grids.has_value() && !output.is_sharded()) {
        // Use sub_core_grids for interleaved output
        uint32_t ncores = sub_core_grids->num_cores();
        TT_FATAL(ncores != 0, "number of cores cannot be 0");

        // Find the maximum number of cores that evenly divides num_output_pages
        for (uint32_t core_id = ncores; core_id >= 1; core_id--) {
            if (num_output_pages % core_id == 0) {
                ncores = core_id;
                break;
            }
            ncores--;
        }
        TT_FATAL(
            (num_output_pages % ncores == 0),
            "{} num of pages are not split uniformly across {} num of cores",
            num_output_pages,
            ncores);

        cores_list = corerange_to_cores(sub_core_grids.value(), ncores, rm_orientation);
        all_cores =
            num_cores_to_corerangeset_in_subcoregrids(cores_list[0], ncores, sub_core_grids.value(), rm_orientation);
        if (ncores == 1) {
            all_cores = ttnn::CoreRangeSet(ttnn::CoreRange(cores_list[0]));
        }
        num_cores = ncores;
        num_tiles_per_core_group_1 = num_output_pages / ncores;
        num_tiles_per_core_group_2 = 0;
        core_group_1 = all_cores;
        core_group_2 = CoreRangeSet();
    } else {
        // Use full compute grid
        const CoreCoord compute_with_storage_grid_size = device.compute_with_storage_grid_size();
        num_cores_x = compute_with_storage_grid_size.x;
        num_cores_y = compute_with_storage_grid_size.y;
        auto
            [num_cores_result,
             all_cores_result,
             core_group_1_result,
             core_group_2_result,
             num_tiles_per_core_group_1_result,
             num_tiles_per_core_group_2_result] =
                split_work_to_cores(compute_with_storage_grid_size, num_output_pages, rm_orientation);
        num_cores = num_cores_result;
        all_cores = all_cores_result;
        core_group_1 = core_group_1_result;
        core_group_2 = core_group_2_result;
        num_tiles_per_core_group_1 = num_tiles_per_core_group_1_result;
        num_tiles_per_core_group_2 = num_tiles_per_core_group_2_result;
    }

    // Depth=2 is a prefetch optimization; fall back to depth=1 when it would overflow L1.
    const uint32_t l1_budget =
        (device.l1_size_per_core() / 2) - device.allocator()->get_base_allocator_addr(HalMemType::L1);
    const uint32_t l1_capacity =
        device.l1_size_per_core() - device.allocator()->get_base_allocator_addr(HalMemType::L1);
    TT_FATAL(
        single_page_size <= l1_capacity,
        "ttnn.concat: required DFB entry size ({} B) exceeds per-core L1 capacity ({} B); "
        "op cannot fit on this device.",
        single_page_size,
        l1_capacity);
    uint32_t num_input_pages = 2;
    if (num_input_pages * single_page_size > l1_budget) {
        num_input_pages = 1;
    }
    // On Quasar the tile path syncs the staging ring once per batch of tiles instead of once per tile: the reader
    // takes one read barrier per batch of consecutive tiles of an input and the writer one write barrier per
    // batch. The writer lays a batch out by stepping one address from the ring's read pointer, so the ring is a
    // whole number of batches; it holds two. Explicit sync needs implicit sync off.
    const uint32_t tiles_per_batch = quasar_tiles_per_batch(operation_attributes, tensor_args);
    const bool batched = tiles_per_batch != 0;
    if (batched) {
        num_input_pages = 2 * tiles_per_batch;
    }

    // The staging buffer the reader fills and the writer drains, a page at a time or, when batched, a batch of
    // pages at a time: one locked FIFO producer and one locked FIFO consumer, so a plain 1:1 DFB.
    DataflowBufferSpec src0_dfb{
        .unique_id = SRC0_DFB,
        .entry_size = single_page_size,
        .num_entries = num_input_pages,
        .data_format_metadata = dfb_data_format,
    };

    const uint32_t num_dims = output.padded_shape().rank();

    std::vector<uint32_t> num_pages_per_block(num_input_tensors);
    std::vector<uint32_t> page_id_per_tensor(num_input_tensors);
    std::vector<uint32_t> page_size_per_tensor(num_input_tensors);

    uint32_t num_accum_pages = 1;
    uint32_t scale_factor = 1;

    // RM is special cased in the loop (dim_units = 1 for last dim else it's the dim size)
    if (!rm_layout) {
        if (dim == num_dims - 2) {
            scale_factor = TILE_HEIGHT;
        } else if (dim == num_dims - 1) {
            scale_factor = TILE_WIDTH;
        }
    }

    for (uint32_t i = dim + 1; i < num_dims; ++i) {
        num_accum_pages *= output.padded_shape()[i];
    }
    if (rm_layout) {
        if (num_dims > 1 && dim < num_dims - 1) {
            num_accum_pages /= output.padded_shape()[-1];
        }
    } else {
        if (dim < num_dims - 2) {
            num_accum_pages /= TILE_HW;
        } else if (dim == num_dims - 2) {
            num_accum_pages /= TILE_WIDTH;
        }
    }

    uint32_t num_output_pages_per_block = 0;

    if (rm_layout) {
        for (uint32_t i = 0; i < num_input_tensors; ++i) {
            page_size_per_tensor[i] = inputs[i].get().mesh_buffer().page_size();
            if (dim == num_dims - 1) {
                num_pages_per_block[i] = num_accum_pages;
            } else {
                uint32_t dim_pages = inputs[i].get().padded_shape()[dim];
                num_pages_per_block[i] = num_accum_pages * dim_pages;
                num_output_pages_per_block += num_accum_pages * dim_pages;
            }
        }
        if (dim == num_dims - 1) {
            num_output_pages_per_block = 1;
        }
    } else {
        for (uint32_t i = 0; i < num_input_tensors; ++i) {
            page_size_per_tensor[i] = inputs[i].get().mesh_buffer().page_size();
            uint32_t dim_pages = inputs[i].get().padded_shape()[dim] / scale_factor;
            num_pages_per_block[i] = num_accum_pages * dim_pages;
            num_output_pages_per_block += num_accum_pages * dim_pages;
        }
    }

    // --- Reader kernel ---

    KernelSpec::CompilerOptions::Defines reader_defines;
    if (rm_layout && dim == num_dims - 1) {
        reader_defines.emplace("WIDTH_CONCAT", "1");
    }

    // One TensorBinding per input, plus a TensorBindingSequence over them. The reader picks which
    // input a page comes from with a value it advances at run time, so it needs the bindings
    // positionally as well as by name; the sequence is what makes that legal, and it carries its own
    // length, which is why no tensor-count argument is passed.
    Group<TensorBinding> reader_tensor_bindings;
    std::vector<std::string> input_accessor_names;
    reader_tensor_bindings.reserve(num_input_tensors);
    input_accessor_names.reserve(num_input_tensors);
    for (uint32_t i = 0; i < num_input_tensors; ++i) {
        input_accessor_names.push_back("in" + std::to_string(i));
        reader_tensor_bindings.push_back(TensorBinding{
            .tensor_parameter_name = INPUTS[i],
            .accessor_name = input_accessor_names.back(),
        });
    }

    KernelAdvancedOptions reader_advanced_options{
        // num_pages_per_block[N] followed by page_id_per_tensor[N] — two N-element blocks the reader
        // reads in a counted loop, N being an op attribute rather than a source literal.
        .num_runtime_varargs = 2 * num_input_tensors,
        .tensor_binding_sequences =
            {
                KernelAdvancedOptions::TensorBindingSequence{
                    .sequence_name = "inputs",
                    .members = input_accessor_names,
                },
            },
    };
    if (rm_layout) {
        // The RM reader selects a per-tensor page size with a value it advances at run time, so
        // these cannot be named compile-time arguments. The TILE reader needs none of them: it
        // takes its transfer size from the DFB's tile size.
        reader_advanced_options.compile_time_varargs = page_size_per_tensor;
    }

    KernelSpec reader_spec{
        .unique_id = READER,
        .source = rm_layout ? "ttnn/cpp/ttnn/operations/data_movement/concat/device/kernels/dataflow/"
                              "reader_concat_stick_layout_interleaved_start_id.cpp"
                            : (batched ? "ttnn/cpp/ttnn/operations/data_movement/concat/device/kernels/dataflow/"
                                         "reader_concat_interleaved_start_id_batched.cpp"
                                       : "ttnn/cpp/ttnn/operations/data_movement/concat/device/kernels/dataflow/"
                                         "reader_concat_interleaved_start_id.cpp"),
        .compiler_options = {.defines = std::move(reader_defines)},
        .dfb_bindings =
            {
                DFBBinding{
                    .dfb_spec_name = SRC0_DFB,
                    .accessor_name = "in",
                    .endpoint_type = DFBEndpointType::PRODUCER,
                },
            },
        .tensor_bindings = std::move(reader_tensor_bindings),
        .compile_time_args =
            batched
                ? KernelSpec::CompileTimeArgs{{"tiles_per_batch", tiles_per_batch}, {"ring_entries", num_input_pages}}
                : KernelSpec::CompileTimeArgs{},
        .runtime_arg_schema =
            {
                // Slot 0's name follows each reader's own local: the tiled reader counts tiles, the
                // row-major one counts pages.
                .runtime_arg_names = {rm_layout ? "num_pages" : "num_tiles", "start_tensor", "start_tensor_id"},
            },
        .hw_config = ttnn::create_reader_datamovement_config(/*disable_dfb_implicit_sync_for_all=*/batched),
        .advanced_options = std::move(reader_advanced_options),
    };

    // --- Writer kernel ---
    // Both writers are Metal 2.0 forks of shared donor kernels that live beside their originals in
    // other ops' directories. Their binding names and argument sets are the forks' interface, not
    // this op's choice.
    KernelSpec writer_spec{
        .unique_id = WRITER,
        .source = rm_layout ? "ttnn/cpp/ttnn/kernel/dataflow/writer_unary_stick_layout_interleaved_start_id_metal2.cpp"
                            : (batched ? "ttnn/cpp/ttnn/operations/eltwise/unary/device/kernels/dataflow/"
                                         "writer_unary_interleaved_start_id_batched.cpp"
                                       : "ttnn/cpp/ttnn/operations/eltwise/unary/device/kernels/dataflow/"
                                         "writer_unary_interleaved_start_id_metal2.cpp"),
        .dfb_bindings =
            {
                DFBBinding{
                    .dfb_spec_name = SRC0_DFB,
                    .accessor_name = rm_layout ? "out0" : "out",
                    .endpoint_type = DFBEndpointType::CONSUMER,
                },
            },
        .tensor_bindings =
            {
                TensorBinding{.tensor_parameter_name = OUTPUT, .accessor_name = "dst"},
            },
        .compile_time_args =
            batched ? KernelSpec::CompileTimeArgs{{"pages_per_batch", tiles_per_batch}} : KernelSpec::CompileTimeArgs{},
        .runtime_arg_schema =
            {
                .runtime_arg_names = rm_layout ? Group<std::string>{"stick_size", "num_sticks", "start_id"}
                                               : Group<std::string>{"num_pages", "start_id"},
            },
        .hw_config = ttnn::create_writer_datamovement_config(/*disable_dfb_implicit_sync_for_all=*/batched),
    };

    Group<KernelSpec> kernels;
    kernels.reserve(2);
    kernels.push_back(std::move(reader_spec));
    kernels.push_back(std::move(writer_spec));

    Group<TensorParameter> tensor_parameters;
    tensor_parameters.reserve(num_input_tensors + 1);
    for (uint32_t i = 0; i < num_input_tensors; ++i) {
        tensor_parameters.push_back(TensorParameter{
            .unique_id = INPUTS[i],
            .spec = inputs[i].get().tensor_spec(),
        });
    }
    tensor_parameters.push_back(TensorParameter{
        .unique_id = OUTPUT,
        .spec = output.tensor_spec(),
    });

    ProgramSpec spec{
        .name = "concat",
        .kernels = std::move(kernels),
        .dataflow_buffers = {std::move(src0_dfb)},
        .tensor_parameters = std::move(tensor_parameters),
        .work_units =
            {
                WorkUnitSpec{
                    .name = "main",
                    .kernels = {READER, WRITER},
                    .target_nodes = all_cores,
                },
            },
    };

    // --- Per-core runtime args ---

    const auto cores = (sub_core_grids.has_value() && !output.is_sharded())
                           ? cores_list
                           : grid_to_cores(num_cores, num_cores_x, num_cores_y, rm_orientation);
    const uint32_t g1_num_cores = core_group_1.num_cores();

    KernelRunArgs reader_run_args{.kernel = READER};
    KernelRunArgs writer_run_args{.kernel = WRITER};

    for (uint32_t i = 0, num_pages_written = 0; i < cores.size(); ++i) {
        const CoreCoord& core = cores[i];
        const uint32_t num_pages_per_core =
            (i < g1_num_cores) ? num_tiles_per_core_group_1 : num_tiles_per_core_group_2;
        const uint32_t block_id = num_pages_written / num_output_pages_per_block;
        uint32_t id_within_block = num_pages_written % num_output_pages_per_block;
        uint32_t curr_tensor = 0;
        uint32_t curr_tensor_id = 0;
        for (uint32_t j = 0; j < num_input_tensors; j++) {
            page_id_per_tensor[j] = block_id * num_pages_per_block[j];
            if (id_within_block == 0) {
                continue;
            }
            if (id_within_block >= num_pages_per_block[j]) {
                page_id_per_tensor[j] += num_pages_per_block[j];
                id_within_block -= num_pages_per_block[j];
                curr_tensor = j + 1;
            } else {
                page_id_per_tensor[j] += id_within_block;
                curr_tensor = j;
                curr_tensor_id = id_within_block;
                id_within_block = 0;
            }
        }

        AddRuntimeArgsForNode(
            reader_run_args.runtime_arg_values,
            core,
            {{rm_layout ? "num_pages" : "num_tiles", num_pages_per_core},
             {"start_tensor", curr_tensor},
             {"start_tensor_id", curr_tensor_id}});

        AdvancedKernelRunArgs::Varargs reader_varargs;
        reader_varargs.reserve(2 * num_input_tensors);
        reader_varargs.insert(reader_varargs.end(), num_pages_per_block.cbegin(), num_pages_per_block.cend());
        reader_varargs.insert(reader_varargs.end(), page_id_per_tensor.cbegin(), page_id_per_tensor.cend());
        reader_run_args.advanced_options.runtime_varargs.emplace(core, std::move(reader_varargs));

        if (rm_layout) {
            AddRuntimeArgsForNode(
                writer_run_args.runtime_arg_values,
                core,
                {{"stick_size", static_cast<uint32_t>(output.mesh_buffer().page_size())},
                 {"num_sticks", num_pages_per_core},
                 {"start_id", num_pages_written}});
        } else {
            AddRuntimeArgsForNode(
                writer_run_args.runtime_arg_values,
                core,
                {{"num_pages", num_pages_per_core}, {"start_id", num_pages_written}});
        }
        num_pages_written += num_pages_per_core;
    }

    ProgramRunArgs run_args;
    // push_back rather than brace-init: an initializer_list would copy the per-node arg tables.
    run_args.kernel_run_args.reserve(2);
    run_args.kernel_run_args.push_back(std::move(reader_run_args));
    run_args.kernel_run_args.push_back(std::move(writer_run_args));
    for (uint32_t i = 0; i < num_input_tensors; ++i) {
        run_args.tensor_args.emplace(INPUTS[i], inputs[i].get());
    }
    run_args.tensor_args.emplace(OUTPUT, output);

    return ttnn::device_operation::ProgramArtifacts{
        .spec = std::move(spec),
        .run_params = std::move(run_args),
    };
}

}  // namespace ttnn::prim
