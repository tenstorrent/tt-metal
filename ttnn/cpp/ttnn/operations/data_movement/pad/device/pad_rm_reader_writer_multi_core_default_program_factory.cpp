// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "pad_rm_reader_writer_multi_core_default_program_factory.hpp"

#include <algorithm>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/experimental/mesh_device_properties.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/utils/work_split.hpp>
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"
#include "ttnn/operations/data_movement/common/common.hpp"

using namespace tt::constants;
using namespace tt::tt_metal;
static const uint32_t max_read_size = 2048;  // max read size in bytes for reader and writer kernels

namespace ttnn::prim {
using ttnn::operations::data_movement::pack_scalar_into_uint32;

namespace {

uint32_t get_num_stick_per_barrier(uint32_t stick_size_padded_aligned) {
    return std::max(tt::div_up(max_read_size, stick_size_padded_aligned), 1u);
}

// Names are prefixed per factory: all seven pad factories land in one unity-build
// translation unit, where every anonymous namespace is merged into a single scope.
const KernelSpecName RM_DEF_READER{"reader"};
const KernelSpecName RM_DEF_WRITER{"writer"};
const DFBSpecName RM_DEF_IN0{"in0"};
const ScratchpadSpecName RM_DEF_PAD{"pad"};
const ScratchpadSpecName RM_DEF_PAD_ALIGN{"pad_align"};
const TensorParamName RM_DEF_INPUT{"input"};
const TensorParamName RM_DEF_OUTPUT{"output"};

// Returns the number of input pages per stick: 1, or one per shard column of a width-sharded input.
uint32_t input_pages_in_row(const Tensor& a) {
    if (!a.is_sharded()) {
        return 1;
    }
    uint32_t shard_width =
        a.shard_spec().has_value() ? a.shard_spec().value().shape[1] : a.nd_shard_spec().value().shard_shape[-1];
    return tt::div_up(a.logical_shape()[-1], shard_width);
}

// Returns the number of output pages per stick, as for the input.
uint32_t output_pages_in_row(const Tensor& output, uint32_t W_padded) {
    if (!output.is_sharded()) {
        return 1;
    }
    uint32_t output_shard_width = output.shard_spec().has_value() ? output.shard_spec().value().shape[1]
                                                                  : output.nd_shard_spec().value().shard_shape[-1];
    return tt::div_up(W_padded, output_shard_width);
}

uint32_t padded_stick_size_aligned(const Tensor& a, uint32_t W_padded) {
    return tt::align(
        W_padded * a.element_size(),
        tt::tt_metal::experimental::get_device_properties(*a.device()).node_local_mem_alignment());
}

// Splits the sticks of the padded output over the cores.
auto split_sticks(const PadParams& operation_attributes, const Tensor& a) {
    const auto& output_padded_shape = operation_attributes.output_padded_shape;
    const uint32_t NCH_padded = output_padded_shape[2] * output_padded_shape[1] * output_padded_shape[0];
    const auto& sub_core_grids = operation_attributes.sub_core_grids;
    return sub_core_grids.has_value()
               ? tt::tt_metal::split_work_to_cores(sub_core_grids.value(), NCH_padded)
               : tt::tt_metal::split_work_to_cores(a.device()->compute_with_storage_grid_size(), NCH_padded);
}

// Returns run args with the tensors and every kernel's common args: the sizes and the stick count. Each core
// computes from them its sticks, its first position in the padded output and the number of input sticks
// before it. A cache hit at another size needs only these, so the override sends only these.
ProgramRunArgs rm_default_common_run_args(
    const PadParams& operation_attributes, const Tensor& a, const Tensor& output) {
    const auto& output_padded_shape = operation_attributes.output_padded_shape;
    const auto& front_pad = operation_attributes.input_tensor_start;
    const auto& a_shape = a.logical_shape();
    // Count the input sticks before a core's first stick using the input's padded shape, as the legacy
    // get_runtime_args_rm() does. The reader's bounds use its logical shape.
    const auto& input_padded_shape = a.padded_shape();
    const uint32_t front_n = front_pad[-4], front_c = front_pad[-3], front_h = front_pad[-2];
    const uint32_t num_cores = std::get<0>(split_sticks(operation_attributes, a));
    const uint32_t total_sticks = output_padded_shape[2] * output_padded_shape[1] * output_padded_shape[0];

    KernelRunArgs reader_run_args{.kernel = RM_DEF_READER};
    reader_run_args.common_runtime_arg_values = {
        {"num_cores", num_cores},
        {"total_sticks", total_sticks},
        {"front_pad_n", front_n},
        {"front_pad_c", front_c},
        {"front_pad_h", front_h},
        {"N", static_cast<uint32_t>(a_shape[0] + front_n)},
        {"H", static_cast<uint32_t>(a_shape[2] + front_h)},
        {"C", static_cast<uint32_t>(a_shape[1] + front_c)},
        {"N_padded", static_cast<uint32_t>(output_padded_shape[0])},
        {"H_padded", static_cast<uint32_t>(output_padded_shape[2])},
        {"C_padded", static_cast<uint32_t>(output_padded_shape[1])},
        {"N_in", static_cast<uint32_t>(input_padded_shape[0])},
        {"C_in", static_cast<uint32_t>(input_padded_shape[1])},
        {"H_in", static_cast<uint32_t>(input_padded_shape[2])},
    };
    KernelRunArgs writer_run_args{.kernel = RM_DEF_WRITER};
    writer_run_args.common_runtime_arg_values = {
        {"num_cores", num_cores},
        {"total_sticks", total_sticks},
    };

    ProgramRunArgs run_args;
    run_args.kernel_run_args = {std::move(reader_run_args), std::move(writer_run_args)};
    run_args.tensor_args = {
        {RM_DEF_INPUT, TensorArgument{a.mesh_tensor()}},
        {RM_DEF_OUTPUT, TensorArgument{output.mesh_tensor()}},
    };
    return run_args;
}

// Returns all run args: the common ones, plus each core's index and its sticks per barrier. The per-core args
// do not depend on the size.
ProgramRunArgs rm_default_run_args(const PadParams& operation_attributes, const Tensor& a, const Tensor& output) {
    ProgramRunArgs run_args = rm_default_common_run_args(operation_attributes, a, output);
    const uint32_t num_sticks_per_barrier =
        get_num_stick_per_barrier(padded_stick_size_aligned(a, operation_attributes.output_padded_shape[3]));
    const auto split = split_sticks(operation_attributes, a);
    const uint32_t num_cores = std::get<0>(split);
    const auto cores_in_order = corerange_to_cores(std::get<1>(split), num_cores, true);
    for (auto& kernel_run_args : run_args.kernel_run_args) {
        for (uint32_t core_index = 0; core_index < num_cores; ++core_index) {
            AddRuntimeArgsForNode(
                kernel_run_args.runtime_arg_values,
                cores_in_order[core_index],
                {{"core_index", core_index}, {"num_sticks_per_barrier", num_sticks_per_barrier}});
        }
    }
    return run_args;
}

}  // namespace

bool pad_rm_default_is_shape_free(const PadParams& operation_attributes, const PadInputs& tensor_args) {
    return !tensor_args.input.is_sharded() && !operation_attributes.output_mem_config.is_sharded() &&
           !(tensor_args.preallocated_output.has_value() && tensor_args.preallocated_output->is_sharded());
}

ProgramRunArgs PadRmReaderWriterMultiCoreDefaultProgramFactory::override_runtime_arguments(
    const PadParams& operation_attributes,
    const PadInputs& tensor_args,
    Tensor& output,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_dispatch_coordinate*/) {
    return rm_default_common_run_args(operation_attributes, tensor_args.input, output);
}

ttnn::device_operation::ProgramArtifacts PadRmReaderWriterMultiCoreDefaultProgramFactory::create_program_artifacts(
    const PadParams& operation_attributes, const PadInputs& tensor_args, Tensor& output) {
    const auto& a = tensor_args.input;
    const auto& pad_value = operation_attributes.pad_value;
    const auto& output_padded_shape = operation_attributes.output_padded_shape;
    const auto& input_tensor_start = operation_attributes.input_tensor_start;

    const auto& input_mesh_tensor = a.mesh_tensor();
    const auto& output_mesh_tensor = output.mesh_tensor();

    const uint32_t W = a.logical_shape()[3];
    const uint32_t W_padded = output_padded_shape[3];

    const auto& front_pad = input_tensor_start;

    auto stick_size = W * a.element_size();
    auto stick_size_padded = W_padded * a.element_size();
    auto stick_size_padded_front = front_pad[-1] * a.element_size();
    const auto props = tt::tt_metal::experimental::get_device_properties(*a.device());
    uint32_t stick_size_padded_aligned = padded_stick_size_aligned(a, W_padded);
    uint32_t stick_size_padded_DRAM_aligned = tt::align(stick_size_padded, props.dram_alignment());

    // Page-based addressing
    const uint32_t num_input_pages_in_row = input_pages_in_row(a);
    const uint32_t num_output_pages_in_row = output_pages_in_row(output, W_padded);

    tt::DataFormat dfb_data_format = tt::tt_metal::datatype_to_dataformat_converter(a.dtype());

    MeshDevice* device = a.device();

    // Only the core set is needed here. rm_default_run_args assigns each core its sticks.
    const auto all_cores = std::get<1>(split_sticks(operation_attributes, a));

    // construct const buffer with the pad_value
    bool not_pad_by_zero = pad_value != 0;

    TT_ASSERT(output.is_allocated(), "Output buffer should be allocated on device!");

    uint32_t packed_pad_value = pack_scalar_into_uint32(a.dtype(), pad_value);

    Group<DataflowBufferSpec> dataflow_buffers;

    // pad: reused for pad-value scratch on every dispatch. Only the reader touches it — it fills the
    // entry with baby-RISCV stores and loop-back-reads it per stick, with no FIFO ops. Formerly a
    // sync-free self-loop DFB; converted to a private Scratchpad (Quasar rejects DM self-loops).
    Group<ScratchpadSpec> scratchpads;
    scratchpads.push_back(ScratchpadSpec{
        .unique_id = RM_DEF_PAD,
        .size_per_node = stick_size_padded_DRAM_aligned,  // entry_size * num_entries (1)
    });

    // pad_align: a realignment staging area, allocated only when the reader can actually take one of
    // the two branches that use it. Registration and binding stay gated on needs_pad_align_dfb /
    // PAD_ALIGN_DFB — an unbound declared scratchpad is rejected at program creation.
    bool unaligned = stick_size_padded_aligned % props.dram_alignment() != 0;
    const bool needs_pad_align_dfb = stick_size_padded_front != 0 || unaligned;
    if (needs_pad_align_dfb) {
        scratchpads.push_back(ScratchpadSpec{
            .unique_id = RM_DEF_PAD_ALIGN,
            .size_per_node = stick_size_padded_DRAM_aligned,
        });
    }

    Group<DFBBinding> reader_dfb_bindings = {
        DFBBinding{
            .dfb_spec_name = RM_DEF_IN0,
            .accessor_name = "in0",
            .endpoint_type = DFBEndpointType::PRODUCER,
        },
    };
    // pad / pad_align are reader-private scratchpads (formerly self-loop DFBs).
    Group<ScratchpadBinding> reader_scratchpad_bindings = {
        ScratchpadBinding{.scratchpad_spec_name = RM_DEF_PAD, .accessor_name = "pad"},
    };
    KernelSpec::CompilerOptions::Defines reader_defines;
    if (needs_pad_align_dfb) {
        reader_scratchpad_bindings.push_back(
            ScratchpadBinding{.scratchpad_spec_name = RM_DEF_PAD_ALIGN, .accessor_name = "pad_align"});
        reader_defines.emplace("PAD_ALIGN_DFB", "1");
    }

    KernelSpec reader{
        .unique_id = RM_DEF_READER,
        .source =
            "ttnn/cpp/ttnn/operations/data_movement/pad/device/kernels/dataflow/"
            "reader_pad_dims_rm_interleaved_v2.cpp",
        .compiler_options = {.defines = std::move(reader_defines)},
        .dfb_bindings = std::move(reader_dfb_bindings),
        .scratchpad_bindings = std::move(reader_scratchpad_bindings),
        .tensor_bindings =
            {
                TensorBinding{
                    .tensor_parameter_name = RM_DEF_INPUT,
                    .accessor_name = "src",
                },
            },
        .compile_time_args =
            {
                {"stick_size_bytes", static_cast<uint32_t>(stick_size)},
                {"stick_size_padded", static_cast<uint32_t>(stick_size_padded)},
                {"stick_size_padded_front", static_cast<uint32_t>(stick_size_padded_front)},
                {"not_pad_by_zero", static_cast<uint32_t>(not_pad_by_zero)},
                {"packed_pad_value", packed_pad_value},
                {"stick_size_padded_aligned", stick_size_padded_aligned},
                {"unaligned", static_cast<uint32_t>(unaligned)},
                {"num_input_pages_in_row", num_input_pages_in_row},
            },
        .runtime_arg_schema =
            {
                .runtime_arg_names = {"core_index", "num_sticks_per_barrier"},
                .common_runtime_arg_names =
                    {"num_cores",
                     "total_sticks",
                     "front_pad_n",
                     "front_pad_c",
                     "front_pad_h",
                     "N",
                     "H",
                     "C",
                     "N_padded",
                     "H_padded",
                     "C_padded",
                     "N_in",
                     "C_in",
                     "H_in"},
            },
        .hw_config = ttnn::create_reader_datamovement_config(),
    };

    KernelSpec writer{
        .unique_id = RM_DEF_WRITER,
        .source =
            "ttnn/cpp/ttnn/operations/data_movement/pad/device/kernels/dataflow/"
            "writer_pad_dims_rm_interleaved_v2.cpp",
        .dfb_bindings =
            {
                DFBBinding{
                    .dfb_spec_name = RM_DEF_IN0,
                    .accessor_name = "out0",
                    .endpoint_type = DFBEndpointType::CONSUMER,
                },
            },
        .tensor_bindings =
            {
                TensorBinding{
                    .tensor_parameter_name = RM_DEF_OUTPUT,
                    .accessor_name = "dst",
                },
            },
        .compile_time_args =
            {
                {"stick_size_bytes", static_cast<uint32_t>(stick_size_padded)},
                {"stick_size_padded_aligned", stick_size_padded_aligned},
                {"num_output_pages_in_row", num_output_pages_in_row},
            },
        .runtime_arg_schema =
            {
                .runtime_arg_names = {"core_index", "num_sticks_per_barrier"},
                .common_runtime_arg_names = {"num_cores", "total_sticks"},
            },
        .hw_config = ttnn::create_writer_datamovement_config(),
    };

    uint32_t dfb_npages = get_num_stick_per_barrier(stick_size_padded_aligned);
    // Depth 16 is a pipelining choice; use fewer barriers when 16 would overflow L1.
    const uint32_t barrier_bytes = dfb_npages * stick_size_padded_aligned;
    const uint32_t l1_budget =
        (device->l1_size_per_core() / 2) - device->allocator()->get_base_allocator_addr(HalMemType::L1);
    TT_FATAL(
        barrier_bytes <= l1_budget,
        "ttnn.pad: padded row of {} B does not fit in the per-core L1 budget ({} B)",
        stick_size_padded_aligned,
        l1_budget);
    const uint32_t buffer_reader_writer_async_factor = std::clamp(l1_budget / barrier_bytes, 1u, 16u);
    dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = RM_DEF_IN0,
        .entry_size = stick_size_padded_aligned,
        .num_entries = buffer_reader_writer_async_factor * dfb_npages,
        .data_format_metadata = dfb_data_format,
    });

    // For an interleaved input and output, one program works for every size with the same row widths, since
    // the kernels get the sizes and the split as runtime args. The page sizes stay in the key.
    TensorSpecRelaxations relaxations;
    relaxations.dynamic_tensor_shape = pad_rm_default_is_shape_free(operation_attributes, tensor_args);
    relaxations.match_page_size = relaxations.dynamic_tensor_shape;

    ProgramSpec spec{
        .name = "pad_rm_reader_writer_multi_core_default",
        .kernels = {std::move(reader), std::move(writer)},
        .dataflow_buffers = std::move(dataflow_buffers),
        .scratchpads = std::move(scratchpads),
        .tensor_parameters =
            {
                TensorParameter{
                    .unique_id = RM_DEF_INPUT, .spec = input_mesh_tensor.tensor_spec(), .relaxations = relaxations},
                TensorParameter{
                    .unique_id = RM_DEF_OUTPUT, .spec = output_mesh_tensor.tensor_spec(), .relaxations = relaxations},
            },
        .work_units =
            {
                WorkUnitSpec{
                    .name = "main",
                    .kernels = {RM_DEF_READER, RM_DEF_WRITER},
                    .target_nodes = all_cores,
                },
            },
    };

    return ttnn::device_operation::ProgramArtifacts{
        .spec = std::move(spec),
        .run_params = rm_default_run_args(operation_attributes, a, output),
    };
}

}  // namespace ttnn::prim
