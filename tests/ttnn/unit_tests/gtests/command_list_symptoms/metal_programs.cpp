// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "metal_programs.hpp"

#include <cstdint>
#include <string>
#include <vector>

#include <tt-metalium/memory/tensor/mesh_tensor.hpp>
#include <tt-metalium/memory/tensor/spec/tensor_spec.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>

#include "tests/tt_metal/tt_metal/api/metal2_host_api/test_helpers.hpp"

namespace command_list_symptoms {

using namespace tt::tt_metal;

namespace {

constexpr NodeCoord kNode{0, 0};

// ttnn::abs's compute kernel: eltwise_sfpu_metal2.cpp with its SFPU_OP_CHAIN_0 written out, less the DRAM work queue.
constexpr const char* kAbsComputeSource = R"(
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/compute_kernel_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    uint32_t num_tiles = get_arg(args::num_tiles);

    DataflowBuffer dfb_in(dfb::in);
    DataflowBuffer dfb_out(dfb::out);

    compute_kernel_hw_startup(dfb::in, dfb::out);
    copy_init(dfb::in);
    for (uint32_t i = 0; i < num_tiles; ++i) {
        tile_regs_acquire();

        dfb_in.wait_front(1);
        dfb_out.reserve_back(1);

        tile_regs_borrow<DstClient::MATH, DstClient::UNPACK>();
        copy_tile(dfb::in, 0, 0);
        tile_regs_return<DstClient::MATH, DstClient::UNPACK>();

        abs_tile_init();
        abs_tile(0);

        tile_regs_commit();
        tile_regs_wait();

        pack_tile(0, dfb::out);

        dfb_in.pop_front(1);
        dfb_out.push_back(1);

        tile_regs_release();
    }
}
)";

// output_tensor = abs(input_tensor), a tile at a time on kNode: reader -> DFB "in" -> compute -> DFB "out" -> writer.
// The reader and writer are the tensor-accessor loopback kernels, which call their DFB input_dfb and their tensors
// input_tensor and output_tensor.
ProgramSpec make_abs_spec(const std::string& name, const TensorSpec& tensor_spec) {
    auto reader = test_helpers::MakeMinimalGen1DMKernel("reader", DataMovementProcessor::RISCV_0);
    reader.source = "tests/tt_metal/tt_metal/test_kernels/dataflow/tensor_accessor_loopback_producer.cpp";
    reader.advanced_options.num_runtime_varargs = 1;
    auto writer = test_helpers::MakeMinimalGen1DMKernel("writer", DataMovementProcessor::RISCV_1);
    writer.source = "tests/tt_metal/tt_metal/test_kernels/dataflow/tensor_accessor_loopback_consumer.cpp";
    writer.advanced_options.num_runtime_varargs = 1;
    auto compute = test_helpers::MakeMinimalGen1ComputeKernel("compute");
    compute.source = KernelSpec::SourceCode{kAbsComputeSource};
    compute.runtime_arg_schema.runtime_arg_names = {"num_tiles"};

    const auto tile_bytes = static_cast<uint32_t>(tensor_spec.compute_page_size_bytes());
    auto in = test_helpers::MakeMinimalDFB("in", tile_bytes, /*num_entries=*/2);
    in.data_format_metadata = tt::DataFormat::Float16_b;
    auto out = test_helpers::MakeMinimalDFB("out", tile_bytes, /*num_entries=*/2);
    out.data_format_metadata = tt::DataFormat::Float16_b;

    reader.dfb_bindings.push_back(ProducerOf(DFBSpecName{"in"}, "input_dfb"));
    compute.dfb_bindings.push_back(ConsumerOf(DFBSpecName{"in"}, "in"));
    compute.dfb_bindings.push_back(ProducerOf(DFBSpecName{"out"}, "out"));
    writer.dfb_bindings.push_back(ConsumerOf(DFBSpecName{"out"}, "input_dfb"));
    test_helpers::BindTensorParameterToKernel(reader, "input_tensor", "input_tensor");
    test_helpers::BindTensorParameterToKernel(writer, "output_tensor", "output_tensor");

    return ProgramSpec{
        .name = name,
        .kernels = {reader, compute, writer},
        .dataflow_buffers = {in, out},
        .tensor_parameters =
            {
                TensorParameter{.unique_id = TensorParamName{"input_tensor"}, .spec = tensor_spec},
                TensorParameter{.unique_id = TensorParamName{"output_tensor"}, .spec = tensor_spec},
            },
        .work_units = {test_helpers::MakeMinimalWorkUnit("main", kNode, {"reader", "compute", "writer"})},
    };
}

ProgramRunArgs abs_run_args(const MeshTensor& input, const MeshTensor& output) {
    const TensorSpec& tensor_spec = input.tensor_spec();
    const auto num_tiles =
        static_cast<uint32_t>(tensor_spec.compute_packed_buffer_size_bytes() / tensor_spec.compute_page_size_bytes());
    ProgramRunArgs args;
    args.kernel_run_args = {
        ProgramRunArgs::KernelRunArgs{
            .kernel = KernelSpecName{"reader"},
            .advanced_options =
                tt::tt_metal::experimental::AdvancedKernelRunArgs{.runtime_varargs = {{kNode, {num_tiles}}}},
        },
        ProgramRunArgs::KernelRunArgs{
            .kernel = KernelSpecName{"compute"},
            .runtime_arg_values = MakeRuntimeArgsForSingleNode(kNode, {{"num_tiles", num_tiles}}),
        },
        ProgramRunArgs::KernelRunArgs{
            .kernel = KernelSpecName{"writer"},
            .advanced_options =
                tt::tt_metal::experimental::AdvancedKernelRunArgs{.runtime_varargs = {{kNode, {num_tiles}}}},
        },
    };
    args.tensor_args = {
        {TensorParamName{"input_tensor"}, ProgramRunArgs::TensorArgument{input}},
        {TensorParamName{"output_tensor"}, ProgramRunArgs::TensorArgument{output}},
    };
    return args;
}

// The stage's reader: ttnn's reader_unary.cpp, less its row-major and DRAM work queue paths. Each node pushes pages
// [start_id, start_id + num_pages) of tensor "src" into its DFB, and with ADD_WEIGHTS the same pages of tensor
// "weights" into a second one. BORROWED: the DFB is the node's own shard of "src", so the pages are already in it.
constexpr const char* kStageReaderSource = R"(
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    const uint32_t num_pages = get_arg(args::num_pages);
    const uint32_t start_id = get_arg(args::start_id);
    // Programs that differ only in SALT get different binaries.
    volatile uint32_t salt = SALT;
    (void)salt;

    Noc noc;
    DataflowBuffer dfb_src(dfb::src);

#if BORROWED
    dfb_src.reserve_back(num_pages);
    dfb_src.push_back(num_pages);
#else
    const auto src = TensorAccessor(tensor::src);
    const uint32_t page_bytes = dfb_src.get_entry_size();
#if ADD_WEIGHTS
    const auto weights = TensorAccessor(tensor::weights);
    DataflowBuffer dfb_weights(dfb::weights);
#endif

    for (uint32_t i = 0; i < num_pages; ++i) {
#if REVERSED
        const uint32_t page_id = start_id + num_pages - 1 - i;
#else
        const uint32_t page_id = start_id + i;
#endif
        dfb_src.reserve_back(1);
        noc.async_read(src, dfb_src, page_bytes, {.page_id = page_id}, {.offset_bytes = 0});
#if ADD_WEIGHTS
        dfb_weights.reserve_back(1);
        noc.async_read(weights, dfb_weights, page_bytes, {.page_id = page_id}, {.offset_bytes = 0});
#endif
        noc.async_read_barrier();
        dfb_src.push_back(1);
#if ADD_WEIGHTS
        dfb_weights.push_back(1);
#endif
    }
#endif
}
)";

// The stage's writer: ttnn's writer_unary.cpp, cut down the same way. Each node writes what arrives in its DFB to
// pages [start_id, start_id + num_pages) of tensor "dst". BORROWED: the DFB is the node's own shard of "dst".
constexpr const char* kStageWriterSource = R"(
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    const uint32_t num_pages = get_arg(args::num_pages);
    const uint32_t start_id = get_arg(args::start_id);

    Noc noc;
    DataflowBuffer dfb_dst(dfb::dst);

#if BORROWED
    // The output is already in place. The wait is only a readiness handshake.
    dfb_dst.wait_front(num_pages);
    dfb_dst.pop_front(num_pages);
#else
    const auto dst = TensorAccessor(tensor::dst);
    const uint32_t page_bytes = dfb_dst.get_entry_size();

    for (uint32_t i = start_id; i < start_id + num_pages; ++i) {
        dfb_dst.wait_front(1);
        noc.async_write(dfb_dst, dst, page_bytes, {}, {.page_id = i});
        noc.async_writes_flushed();
        dfb_dst.pop_front(1);
    }
    noc.async_write_barrier();
#endif
}
)";

// out = in + weights, a tile at a time: the loop of kAbsComputeSource around add_tiles.
constexpr const char* kAddComputeSource = R"(
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/compute_kernel_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    uint32_t num_tiles = get_arg(args::num_tiles);

    DataflowBuffer dfb_in(dfb::in);
    DataflowBuffer dfb_weights(dfb::weights);
    DataflowBuffer dfb_out(dfb::out);

    compute_kernel_hw_startup(dfb::in, dfb::weights, dfb::out);
    add_init(dfb::in, dfb::weights);
    for (uint32_t i = 0; i < num_tiles; ++i) {
        tile_regs_acquire();

        dfb_in.wait_front(1);
        dfb_weights.wait_front(1);
        dfb_out.reserve_back(1);

        add_tiles(dfb::in, dfb::weights, 0, 0, 0);

        tile_regs_commit();
        tile_regs_wait();

        pack_tile(0, dfb::out);

        dfb_in.pop_front(1);
        dfb_weights.pop_front(1);
        dfb_out.push_back(1);

        tile_regs_release();
    }
}
)";

ProgramSpec make_stage_spec(const std::string& name, const Stage& stage, const TensorSpec& tensor_spec) {
    const auto flag = [](bool on) { return std::string(on ? "1" : "0"); };

    auto reader = test_helpers::MakeMinimalGen1DMKernel("reader", DataMovementProcessor::RISCV_0);
    reader.source = KernelSpec::SourceCode{kStageReaderSource};
    reader.compiler_options.defines["BORROWED"] = flag(stage.borrowed);
    reader.compiler_options.defines["REVERSED"] = flag(stage.reversed);
    reader.compiler_options.defines["ADD_WEIGHTS"] = flag(stage.add_weights);
    reader.compiler_options.defines["SALT"] = std::to_string(stage.salt);
    reader.runtime_arg_schema.runtime_arg_names = {"num_pages", "start_id"};
    auto writer = test_helpers::MakeMinimalGen1DMKernel("writer", DataMovementProcessor::RISCV_1);
    writer.source = KernelSpec::SourceCode{kStageWriterSource};
    writer.compiler_options.defines["BORROWED"] = flag(stage.borrowed);
    writer.runtime_arg_schema.runtime_arg_names = {"num_pages", "start_id"};
    auto compute = test_helpers::MakeMinimalGen1ComputeKernel("compute");
    compute.source = KernelSpec::SourceCode{stage.add_weights ? kAddComputeSource : kAbsComputeSource};
    compute.runtime_arg_schema.runtime_arg_names = {"num_tiles"};

    // A borrowed DFB is a node's whole shard, so every node takes the same number of tiles.
    const auto tile_bytes = static_cast<uint32_t>(tensor_spec.compute_page_size_bytes());
    const uint32_t num_entries = stage.borrowed ? stage.tiles_per_node.at(0) : 2;
    auto make_dfb = [&](const std::string& dfb_name) {
        auto dfb = test_helpers::MakeMinimalDFB(dfb_name, tile_bytes, num_entries);
        dfb.data_format_metadata = tt::DataFormat::Float16_b;
        return dfb;
    };
    auto in = make_dfb("in");
    auto out = make_dfb("out");
    if (stage.borrowed) {
        in.borrowed_from = TensorParamName{"src"};
        out.borrowed_from = TensorParamName{"dst"};
    }

    reader.dfb_bindings.push_back(ProducerOf(DFBSpecName{"in"}, "src"));
    compute.dfb_bindings.push_back(ConsumerOf(DFBSpecName{"in"}, "in"));
    compute.dfb_bindings.push_back(ProducerOf(DFBSpecName{"out"}, "out"));
    writer.dfb_bindings.push_back(ConsumerOf(DFBSpecName{"out"}, "dst"));
    test_helpers::BindTensorParameterToKernel(reader, "src", "src");
    test_helpers::BindTensorParameterToKernel(writer, "dst", "dst");

    ProgramSpec spec;
    spec.name = name;
    spec.dataflow_buffers = {in, out};
    spec.tensor_parameters = {
        TensorParameter{.unique_id = TensorParamName{"src"}, .spec = tensor_spec},
        TensorParameter{.unique_id = TensorParamName{"dst"}, .spec = tensor_spec},
    };
    if (stage.add_weights) {
        reader.dfb_bindings.push_back(ProducerOf(DFBSpecName{"weights"}, "weights"));
        compute.dfb_bindings.push_back(ConsumerOf(DFBSpecName{"weights"}, "weights"));
        test_helpers::BindTensorParameterToKernel(reader, "weights", "weights");
        spec.dataflow_buffers.push_back(make_dfb("weights"));
        spec.tensor_parameters.push_back(TensorParameter{.unique_id = TensorParamName{"weights"}, .spec = tensor_spec});
    }
    spec.kernels = {reader, compute, writer};

    const auto num_nodes = static_cast<uint32_t>(stage.tiles_per_node.size());
    spec.work_units = {test_helpers::MakeMinimalWorkUnit(
        "main", NodeRange(NodeCoord{0, 0}, NodeCoord{num_nodes - 1, 0}), {"reader", "compute", "writer"})};
    return spec;
}

}  // namespace

distributed::MeshWorkload make_abs_workload(
    distributed::MeshDevice& device, const std::string& name, const MeshTensor& input, const MeshTensor& output) {
    distributed::MeshWorkload workload(device, make_abs_spec(name, input.tensor_spec()));
    workload.get_programs().begin()->second.set_program_run_args(abs_run_args(input, output));
    return workload;
}

ProgramRunArgs stage_run_args(const Stage& stage, const StageTensors& tensors) {
    ProgramRunArgs::KernelRunArgs reader{.kernel = KernelSpecName{"reader"}};
    ProgramRunArgs::KernelRunArgs compute{.kernel = KernelSpecName{"compute"}};
    ProgramRunArgs::KernelRunArgs writer{.kernel = KernelSpecName{"writer"}};
    uint32_t start_id = 0;
    for (uint32_t i = 0; i < stage.tiles_per_node.size(); ++i) {
        const NodeCoord node{i, 0};
        const uint32_t num_tiles = stage.tiles_per_node[i];
        AddRuntimeArgsForNode(reader.runtime_arg_values, node, {{"num_pages", num_tiles}, {"start_id", start_id}});
        AddRuntimeArgsForNode(compute.runtime_arg_values, node, {{"num_tiles", num_tiles}});
        AddRuntimeArgsForNode(writer.runtime_arg_values, node, {{"num_pages", num_tiles}, {"start_id", start_id}});
        start_id += num_tiles;
    }

    ProgramRunArgs args;
    args.kernel_run_args = {reader, compute, writer};
    args.tensor_args = {
        {TensorParamName{"src"}, ProgramRunArgs::TensorArgument{tensors.input}},
        {TensorParamName{"dst"}, ProgramRunArgs::TensorArgument{tensors.output}},
    };
    if (tensors.weights != nullptr) {
        args.tensor_args.emplace(TensorParamName{"weights"}, ProgramRunArgs::TensorArgument{*tensors.weights});
    }
    return args;
}

distributed::MeshWorkload make_stage_workload(
    distributed::MeshDevice& device, const std::string& name, const Stage& stage, const StageTensors& tensors) {
    distributed::MeshWorkload workload(device, make_stage_spec(name, stage, tensors.input.tensor_spec()));
    workload.get_programs().begin()->second.set_program_run_args(stage_run_args(stage, tensors));
    return workload;
}

}  // namespace command_list_symptoms
