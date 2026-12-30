// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "binary_backward_program_factory.hpp"

#include <string>
#include <vector>

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>

#include "binary_backward_op_utils.hpp"
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"

namespace ttnn::operations::binary_backward {

using namespace tt::constants;
using namespace tt::tt_metal;

namespace {

// Names of the program's kernels, dataflow buffers (DFBs) and tensor parameters. Each DFB stands for the legacy
// circular buffer named next to it.
const KernelSpecName READER_KERNEL{"reader"};
const KernelSpecName WRITER_KERNEL{"writer"};
const KernelSpecName COMPUTE_KERNEL{"compute"};

const DFBSpecName GRAD_OUT_DFB{"grad_out"};      // c_0
const DFBSpecName INPUT_DFB{"input"};            // c_1
const DFBSpecName OTHER_DFB{"other"};            // c_2
const DFBSpecName INPUT_GRAD_DFB{"input_grad"};  // c_3
const DFBSpecName OTHER_GRAD_DFB{"other_grad"};  // c_4

const TensorParamName GRAD_OUTPUT_TENSOR{"grad_output"};
const TensorParamName INPUT_TENSOR{"input"};
const TensorParamName OTHER_TENSOR{"other"};
const TensorParamName INPUT_GRAD_TENSOR{"input_grad"};
const TensorParamName OTHER_GRAD_TENSOR{"other_grad"};

// Whether the op's compute kernel reads input and other, besides grad_output. The other ops (add, sub, rsub) read
// only grad_output, and their reader then reads only that, so input / other back-pressure cannot deadlock them.
bool reads_operands(const BinaryBackwardParams& args) { return kernel_spec(args.op_type).num_input_tensors == 3; }

// Writer bindings elide the masked-off slot so the kernel never touches a DFB / tensor the factory did not add.
Group<DFBBinding> writer_dfb_bindings(bool want_input_grad, bool want_other_grad) {
    Group<DFBBinding> result;
    if (want_input_grad) {
        result.push_back(DFBBinding{
            .dfb_spec_name = INPUT_GRAD_DFB,
            .accessor_name = INPUT_GRAD_DFB.get(),
            .endpoint_type = DFBEndpointType::CONSUMER});
    }
    if (want_other_grad) {
        result.push_back(DFBBinding{
            .dfb_spec_name = OTHER_GRAD_DFB,
            .accessor_name = OTHER_GRAD_DFB.get(),
            .endpoint_type = DFBEndpointType::CONSUMER});
    }
    return result;
}

Group<TensorBinding> writer_tensor_bindings(bool want_input_grad, bool want_other_grad) {
    Group<TensorBinding> result;
    if (want_input_grad) {
        result.push_back(
            TensorBinding{.tensor_parameter_name = INPUT_GRAD_TENSOR, .accessor_name = INPUT_GRAD_TENSOR.get()});
    }
    if (want_other_grad) {
        result.push_back(
            TensorBinding{.tensor_parameter_name = OTHER_GRAD_TENSOR, .accessor_name = OTHER_GRAD_TENSOR.get()});
    }
    return result;
}

// A TensorArgument for every TensorParameter.
Table<TensorParamName, ProgramRunArgs::TensorArgument> make_tensor_args(
    const BinaryBackwardParams& args, const BinaryBackwardInputs& tensor_args, std::vector<Tensor>& outputs) {
    Table<TensorParamName, ProgramRunArgs::TensorArgument> result;
    result.emplace(GRAD_OUTPUT_TENSOR, tensor_args.grad_output.mesh_tensor());
    if (reads_operands(args)) {
        const auto& chain_reads = kernel_spec(args.op_type).chain_reads;
        const bool needs_input_operand =
            (args.are_required_outputs[0] && chain_reads.input_chain_reads_input) ||
            (args.are_required_outputs[1] && chain_reads.other_chain_reads_input);
        const bool needs_other_operand =
            (args.are_required_outputs[0] && chain_reads.input_chain_reads_other) ||
            (args.are_required_outputs[1] && chain_reads.other_chain_reads_other);
        if (needs_input_operand) {
            result.emplace(INPUT_TENSOR, tensor_args.input.mesh_tensor());
        }
        if (needs_other_operand) {
            result.emplace(OTHER_TENSOR, tensor_args.other.mesh_tensor());
        }
    }
    if (args.are_required_outputs[0]) {
        result.emplace(INPUT_GRAD_TENSOR, outputs.at(0).mesh_tensor());
    }
    if (args.are_required_outputs[1]) {
        result.emplace(OTHER_GRAD_TENSOR, outputs.at(1).mesh_tensor());
    }
    return result;
}

}  // namespace

// Fused broadcast+reduce follow-up hooks off kernel_spec.broadcast_reduce_kernel_path
// (empty here). Correctness for broadcast rows uses composite reduce_to_shape in binary_backward.cpp.

ttnn::device_operation::ProgramArtifacts BinaryBackwardProgramFactory::create_program_artifacts(
    const BinaryBackwardParams& args, const BinaryBackwardInputs& tensor_args, std::vector<Tensor>& outputs) {
    const auto& grad_output = tensor_args.grad_output;
    const auto& input = tensor_args.input;
    const auto& other = tensor_args.other;
    auto& input_grad = outputs.at(0);
    auto& other_grad = outputs.at(1);

    const auto& spec = kernel_spec(args.op_type);

    // Pair each DFB's format with the tensor bound to it, and pick fp32_dest_acc
    // from the spec flag OR from the actual destination dtype. This is the
    // symmetric fix for the two tanh_bw bugs called out in PR #56061.
    const auto grad_out_df = datatype_to_dataformat_converter(grad_output.dtype());
    const auto input_df = datatype_to_dataformat_converter(input.dtype());
    const auto other_df = datatype_to_dataformat_converter(other.dtype());
    const auto input_grad_df = datatype_to_dataformat_converter(input_grad.dtype());
    const auto other_grad_df = datatype_to_dataformat_converter(other_grad.dtype());

    const auto dest_dtype_is_wide = [](tt::DataFormat df) {
        return df == tt::DataFormat::Float32 || df == tt::DataFormat::Int32 || df == tt::DataFormat::UInt32;
    };
    // OR any FP32 input too: loading an fp32 tile into a bf16-configured DEST corrupts
    // tile alignment (#43196) — mirrors binary_ng_program_factory.cpp's fp32_dest_acc_en.
    const bool fp32_dest_acc_en = spec.force_fp32_dest_acc || dest_dtype_is_wide(grad_out_df) ||
                                  dest_dtype_is_wide(input_df) || dest_dtype_is_wide(other_df) ||
                                  dest_dtype_is_wide(input_grad_df) || dest_dtype_is_wide(other_grad_df);

    auto* device = input.device();
    const uint32_t num_tiles = input.physical_volume() / tt::constants::TILE_HW;
    const auto grid = device->compute_with_storage_grid_size();
    const uint32_t num_cores_y = grid.y;
    auto [num_cores, all_cores, core_group_1, core_group_2, tiles_g1, tiles_g2] = split_work_to_cores(grid, num_tiles);

    constexpr uint32_t double_buffered = 2;
    const bool operands = reads_operands(args);
    // Per-slot operand needs: an operand CB + its reader load are allocated only when at least
    // one *present* compute chain reads it. Grad-only ops (add/sub/rsub) leave `operands` false
    // so these flags are don't-care below.
    const auto& chain_reads = spec.chain_reads;
    const bool needs_input_operand =
        operands && ((args.are_required_outputs[0] && chain_reads.input_chain_reads_input) ||
                     (args.are_required_outputs[1] && chain_reads.other_chain_reads_input));
    const bool needs_other_operand =
        operands && ((args.are_required_outputs[0] && chain_reads.input_chain_reads_other) ||
                     (args.are_required_outputs[1] && chain_reads.other_chain_reads_other));

    ProgramSpec program_spec{.name = "binary_backward"};

    // ---- Tensor parameters ----
    // compute_program_hash keys the padded volume, not the shapes, and not the alignments. One cached program
    // therefore serves tensors of another shape, rank or alignment with the same padded volume, e.g. [1,1,64,32]
    // and [1,1,32,64], or an operand tilize_with_val_padding padded to 96x96 (whose allocated grads take an
    // alignment derived from that padding) and a plain 96x96 one. The kernels tolerate it: every operand and grad
    // has the same padded shape (validated on every call), the kernels walk flat tile ids, and the tile count is the
    // physical volume. Every tensor is interleaved and tiled (anything else takes the composite path), so the
    // accessors do not change either.
    const TensorSpecRelaxations relaxations{
        .dynamic_tensor_shape = true, .relax_logical_rank = true, .relax_tensor_layout_alignment = true};
    const bool want_input_grad = args.are_required_outputs[0];
    const bool want_other_grad = args.are_required_outputs[1];
    const auto add_tensor_parameter = [&](const TensorParamName& name, const Tensor& tensor) {
        program_spec.tensor_parameters.push_back(
            TensorParameter{.unique_id = name, .spec = tensor.tensor_spec(), .relaxations = relaxations});
    };
    add_tensor_parameter(GRAD_OUTPUT_TENSOR, grad_output);
    if (needs_input_operand) {
        add_tensor_parameter(INPUT_TENSOR, input);
    }
    if (needs_other_operand) {
        add_tensor_parameter(OTHER_TENSOR, other);
    }
    if (want_input_grad) {
        add_tensor_parameter(INPUT_GRAD_TENSOR, input_grad);
    }
    if (want_other_grad) {
        add_tensor_parameter(OTHER_GRAD_TENSOR, other_grad);
    }

    // ---- Dataflow buffers ----
    const auto add_dfb = [&](const DFBSpecName& name, tt::DataFormat df) {
        program_spec.dataflow_buffers.push_back(DataflowBufferSpec{
            .unique_id = name,
            .entry_size = tt::tile_size(df),
            .num_entries = double_buffered,
            .data_format_metadata = df,
        });
    };
    add_dfb(GRAD_OUT_DFB, grad_out_df);
    if (needs_input_operand) {
        add_dfb(INPUT_DFB, input_df);
    }
    if (needs_other_operand) {
        add_dfb(OTHER_DFB, other_df);
    }
    if (want_input_grad) {
        add_dfb(INPUT_GRAD_DFB, input_grad_df);
    }
    if (want_other_grad) {
        add_dfb(OTHER_GRAD_DFB, other_grad_df);
    }

    // ---- Reader kernel ----
    // Reader paths grouped by operand count; grad-only (add/sub/rsub) avoids DFB back-pressure deadlock.
    // The three-operand path has its own fork of the ternary reader so partial-mask callers can skip the
    // operand load whose grad chain is elided (LOAD_INPUT_OPERAND / LOAD_OTHER_OPERAND).
    constexpr std::string_view kBwReader =
        "ttnn/cpp/ttnn/operations/eltwise/binary_backward/device/kernels/dataflow/"
        "reader_binary_backward_nobcast_ttt.cpp";
    constexpr std::string_view kGradOnlyReader =
        "ttnn/cpp/ttnn/operations/eltwise/binary_backward/device/kernels/dataflow/reader_binary_backward_grad_only.cpp";
    Group<DFBBinding> reader_dfb_bindings;
    Group<TensorBinding> reader_tensor_bindings;
    KernelSpec::CompilerOptions::Defines reader_defines;
    if (operands) {
        reader_dfb_bindings.push_back(DFBBinding{
            .dfb_spec_name = GRAD_OUT_DFB,
            .accessor_name = GRAD_OUT_DFB.get(),
            .endpoint_type = DFBEndpointType::PRODUCER});
        reader_tensor_bindings.push_back(
            TensorBinding{.tensor_parameter_name = GRAD_OUTPUT_TENSOR, .accessor_name = GRAD_OUTPUT_TENSOR.get()});
        if (needs_input_operand) {
            reader_dfb_bindings.push_back(DFBBinding{
                .dfb_spec_name = INPUT_DFB,
                .accessor_name = INPUT_DFB.get(),
                .endpoint_type = DFBEndpointType::PRODUCER});
            reader_tensor_bindings.push_back(
                TensorBinding{.tensor_parameter_name = INPUT_TENSOR, .accessor_name = INPUT_TENSOR.get()});
        }
        if (needs_other_operand) {
            reader_dfb_bindings.push_back(DFBBinding{
                .dfb_spec_name = OTHER_DFB,
                .accessor_name = OTHER_DFB.get(),
                .endpoint_type = DFBEndpointType::PRODUCER});
            reader_tensor_bindings.push_back(
                TensorBinding{.tensor_parameter_name = OTHER_TENSOR, .accessor_name = OTHER_TENSOR.get()});
        }
        reader_defines = {
            {"LOAD_INPUT_OPERAND", needs_input_operand ? "1" : "0"},
            {"LOAD_OTHER_OPERAND", needs_other_operand ? "1" : "0"},
        };
    } else {
        reader_dfb_bindings = {
            DFBBinding{
                .dfb_spec_name = GRAD_OUT_DFB,
                .accessor_name = GRAD_OUT_DFB.get(),
                .endpoint_type = DFBEndpointType::PRODUCER},
        };
        reader_tensor_bindings = {
            TensorBinding{.tensor_parameter_name = GRAD_OUTPUT_TENSOR, .accessor_name = GRAD_OUTPUT_TENSOR.get()},
        };
    }
    program_spec.kernels.push_back(KernelSpec{
        .unique_id = READER_KERNEL,
        .source = std::string(operands ? kBwReader : kGradOnlyReader),
        .compiler_options = {.defines = std::move(reader_defines)},
        .dfb_bindings = std::move(reader_dfb_bindings),
        .tensor_bindings = std::move(reader_tensor_bindings),
        .runtime_arg_schema = {.runtime_arg_names = {"num_tiles", "start_id"}},
        .hw_config = ttnn::create_reader_datamovement_config(),
    });

    // ---- Writer kernel ----
    program_spec.kernels.push_back(KernelSpec{
        .unique_id = WRITER_KERNEL,
        .source = "ttnn/cpp/ttnn/operations/eltwise/binary_backward/device/kernels/dataflow/"
                  "writer_binary_backward_dual_nobcast.cpp",
        // Partial-mask: WRITE_*_GRAD=0 drops the whole wait/write/pop sequence; compute also skips its
        // push on that slot, and the matching DFB + tensor binding are elided by the factory.
        .compiler_options =
            {.defines =
                 {
                     {"WRITE_INPUT_GRAD", want_input_grad ? "1" : "0"},
                     {"WRITE_OTHER_GRAD", want_other_grad ? "1" : "0"},
                 }},
        .dfb_bindings = writer_dfb_bindings(want_input_grad, want_other_grad),
        .tensor_bindings = writer_tensor_bindings(want_input_grad, want_other_grad),
        .runtime_arg_schema = {.runtime_arg_names = {"num_tiles", "start_id"}},
        .hw_config = ttnn::create_writer_datamovement_config(),
    });

    // ---- Compute kernel ----
    Group<DFBBinding> compute_dfb_bindings = {
        DFBBinding{
            .dfb_spec_name = GRAD_OUT_DFB,
            .accessor_name = GRAD_OUT_DFB.get(),
            .endpoint_type = DFBEndpointType::CONSUMER},
    };
    if (needs_input_operand) {
        compute_dfb_bindings.push_back(DFBBinding{
            .dfb_spec_name = INPUT_DFB, .accessor_name = INPUT_DFB.get(), .endpoint_type = DFBEndpointType::CONSUMER});
    }
    if (needs_other_operand) {
        compute_dfb_bindings.push_back(DFBBinding{
            .dfb_spec_name = OTHER_DFB, .accessor_name = OTHER_DFB.get(), .endpoint_type = DFBEndpointType::CONSUMER});
    }
    if (want_input_grad) {
        compute_dfb_bindings.push_back(DFBBinding{
            .dfb_spec_name = INPUT_GRAD_DFB,
            .accessor_name = INPUT_GRAD_DFB.get(),
            .endpoint_type = DFBEndpointType::PRODUCER});
    }
    if (want_other_grad) {
        compute_dfb_bindings.push_back(DFBBinding{
            .dfb_spec_name = OTHER_GRAD_DFB,
            .accessor_name = OTHER_GRAD_DFB.get(),
            .endpoint_type = DFBEndpointType::PRODUCER});
    }

    // UnpackToDest is a no-op (and may assert) when DEST isn't accumulating in fp32; see PR #56061.
    ComputeHardwareConfig::ComputeUnpackModes unpack_modes;
    if (fp32_dest_acc_en) {
        unpack_modes.emplace(GRAD_OUT_DFB, UnpackMode::UnpackToDest);
        if (needs_input_operand) {
            unpack_modes.emplace(INPUT_DFB, UnpackMode::UnpackToDest);
        }
        if (needs_other_operand) {
            unpack_modes.emplace(OTHER_DFB, UnpackMode::UnpackToDest);
        }
    }

    program_spec.kernels.push_back(KernelSpec{
        .unique_id = COMPUTE_KERNEL,
        .source = std::string(spec.compute_kernel_path),
        // A compute kernel built from a ComputeConfigDescriptor defaulted to O3; a KernelSpec defaults to O2.
        // COMPUTE_*_GRAD gates each per-slot chain; compute must skip its push when the writer skips its pop.
        .compiler_options =
            {.defines =
                 {
                     {"COMPUTE_INPUT_GRAD", want_input_grad ? "1" : "0"},
                     {"COMPUTE_OTHER_GRAD", want_other_grad ? "1" : "0"},
                 },
             .opt_level = KernelBuildOptLevel::O3},
        .dfb_bindings = std::move(compute_dfb_bindings),
        .runtime_arg_schema = {.runtime_arg_names = {"num_tiles"}},
        // The legacy config set math_fidelity, fp32_dest_acc_en and unpack_to_dest_mode; every other field's
        // default equals the legacy default.
        .hw_config =
            ComputeHardwareConfig{
                .fpu_math_fidelity = spec.math_fidelity,
                .enable_32_bit_dest = fp32_dest_acc_en,
                .unpack_modes = std::move(unpack_modes),
            },
    });

    program_spec.work_units.push_back(WorkUnitSpec{
        .name = "binary_backward",
        .kernels = {READER_KERNEL, WRITER_KERNEL, COMPUTE_KERNEL},
        .target_nodes = all_cores,
    });

    // ---- Per-core runtime args and tensor arguments ----
    ProgramRunArgs run_args;
    run_args.tensor_args = make_tensor_args(args, tensor_args, outputs);
    KernelRunArgs reader_args{.kernel = READER_KERNEL};
    KernelRunArgs writer_args{.kernel = WRITER_KERNEL};
    KernelRunArgs compute_args{.kernel = COMPUTE_KERNEL};
    for (uint32_t i = 0, tiles_done = 0; i < num_cores; ++i) {
        const CoreCoord core = {i / num_cores_y, i % num_cores_y};
        uint32_t tiles_here = 0;
        if (core_group_1.contains(core)) {
            tiles_here = tiles_g1;
        } else if (core_group_2.contains(core)) {
            tiles_here = tiles_g2;
        } else {
            TT_THROW("binary_backward factory: core {},{} outside computed groups", core.x, core.y);
        }

        AddRuntimeArgsForNode(
            reader_args.runtime_arg_values, core, {{"num_tiles", tiles_here}, {"start_id", tiles_done}});
        AddRuntimeArgsForNode(
            writer_args.runtime_arg_values, core, {{"num_tiles", tiles_here}, {"start_id", tiles_done}});
        AddRuntimeArgsForNode(compute_args.runtime_arg_values, core, {{"num_tiles", tiles_here}});

        tiles_done += tiles_here;
    }
    run_args.kernel_run_args.push_back(std::move(reader_args));
    run_args.kernel_run_args.push_back(std::move(writer_args));
    run_args.kernel_run_args.push_back(std::move(compute_args));

    return ttnn::device_operation::ProgramArtifacts{
        .spec = std::move(program_spec),
        .run_params = std::move(run_args),
    };
}

ProgramRunArgs BinaryBackwardProgramFactory::override_runtime_arguments(
    const BinaryBackwardParams& args,
    const BinaryBackwardInputs& tensor_args,
    std::vector<Tensor>& outputs,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_dispatch_coordinate*/) {
    // Program::update_program_run_args keeps every runtime arg it is not given, and the cache-miss values still hold
    // (see the header), so only the tensor arguments are returned.
    ProgramRunArgs run_args;
    run_args.tensor_args = make_tensor_args(args, tensor_args, outputs);
    return run_args;
}

}  // namespace ttnn::operations::binary_backward
