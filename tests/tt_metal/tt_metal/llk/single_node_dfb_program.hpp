// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Shared single-node Metal 2.0 test program: the inputs stream DRAM -> reader -> DFB into the compute kernel, whose
// output DFB drains via direct_writer_unary_2_0 -> DRAM. Runs on node {0,0}.
// Readers: on Quasar one direct_reader_unary_2_0 per input. Gen1 (WH/BH) has only two DM processors, so one
// direct_reader_nary_2_0 (RISCV_1/NOC_0) feeds every input and the writer takes RISCV_0/NOC_1.

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/data_formats/data_format.hpp>
#include <tt-metalium/data_formats/tile.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt_stl/assert.hpp>
#include "impl/program/program_impl.hpp"

namespace tt::tt_metal::unit_tests::llk::single_node_dfb {

// One input: its host data, tile format and count, the compute kernel's accessor, and the DFB depth.
// tile (optional) advertises a non-default tile geometry on the DFB; entries and DRAM pages are then sized by
// tile->get_tile_size(format) instead of the full-tile tt::tile_size(format).
struct Input {
    std::vector<std::uint32_t> data;
    tt::DataFormat format = tt::DataFormat::Invalid;
    std::uint32_t num_tiles = 0;
    std::string accessor;
    std::uint32_t num_entries = 0;
    std::optional<Tile> tile = std::nullopt;
};

struct Output {
    tt::DataFormat format = tt::DataFormat::Invalid;
    std::uint32_t num_tiles = 0;
    std::string accessor;
    std::uint32_t num_entries = 0;
    std::optional<Tile> tile = std::nullopt;
};

struct Config {
    std::string name;
    std::vector<Input> inputs;
    Output output;
    std::string compute_kernel;
    KernelSpec::CompileTimeArgs compile_time_args;
    ComputeHardwareConfig hw_config;
    // Positional compile-time args, read by the compute kernel via get_compile_time_arg_val(i).
    std::vector<std::uint32_t> compile_time_varargs;
    KernelSpec::CompilerOptions::Defines defines;
};

// Size in bytes of one tile of the given format, honoring an optional non-default tile geometry.
inline std::uint32_t tile_bytes(tt::DataFormat format, const std::optional<Tile>& tile) {
    return tile.has_value() ? tile->get_tile_size(format) : tt::tile_size(format);
}

// Name of the DFB that input i streams through, for ComputeHardwareConfig::unpack_modes.
inline DFBSpecName input_dfb_name(std::size_t i) { return DFBSpecName{"in" + std::to_string(i) + "_dfb"}; }

// Runs the program and returns the output DRAM buffer.
inline std::vector<std::uint32_t> run(distributed::MeshDevice& mesh_device, const Config& p) {
    const NodeCoord node{0, 0};
    const DFBSpecName OUT_DFB{"out_dfb"};
    const KernelSpecName WRITER{"writer"};
    const KernelSpecName COMPUTE{"compute"};
    const bool gen1 = mesh_device.arch() != tt::ARCH::QUASAR;
    constexpr std::size_t kMaxGen1Inputs = 4;  // direct_reader_nary_2_0 supports 1..4 inputs
    TT_FATAL(
        !gen1 || (!p.inputs.empty() && p.inputs.size() <= kMaxGen1Inputs),
        "single_node_dfb::run '{}': Gen1 supports 1..{} inputs, got {}",
        p.name,
        kMaxGen1Inputs,
        p.inputs.size());

    // The direct reader/writer kernels address a single DRAM bank (bank_id 0). Use page_size = whole buffer so
    // the allocator places each buffer in one bank, and advance the DRAM pointer by the native tile size.
    auto make_dram = [&](std::uint32_t size) {
        return distributed::MeshBuffer::create(
            distributed::ReplicatedBufferConfig{.size = size},
            {.page_size = size, .buffer_type = BufferType::DRAM},
            &mesh_device);
    };

    ProgramSpec spec{.name = p.name};
    WorkUnitSpec wu{.name = "main", .target_nodes = node};
    KernelSpec compute_spec{
        .unique_id = COMPUTE,
        .source = p.compute_kernel,
        .num_threads = 1,
        .compile_time_args = p.compile_time_args,
        .hw_config = p.hw_config,
    };
    compute_spec.compiler_options.defines = p.defines;
    compute_spec.advanced_options.compile_time_varargs = p.compile_time_varargs;
    // Gen1: one reader for all inputs. Input i binds as "in<i>" with runtime args src_addr<i>, num_tiles<i>,
    // dram_page_stride<i>.
    const KernelSpecName NARY_READER{"reader"};
    KernelSpec nary_reader{
        .unique_id = NARY_READER,
        .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/unit_tests/dram/direct_reader_nary_2_0.cpp",
        .num_threads = 1,
        .runtime_arg_schema = {.runtime_arg_names = {"src_bank_id"}},
        .hw_config = CreateReaderDataMovementConfig(),
    };
    nary_reader.compiler_options.defines.insert({"NUM_INPUTS", std::to_string(p.inputs.size())});
    // Quasar: one reader per input.
    std::vector<KernelSpecName> readers;
    std::vector<std::shared_ptr<distributed::MeshBuffer>> src_buffers;
    for (std::size_t i = 0; i < p.inputs.size(); i++) {
        const Input& in = p.inputs[i];
        const DFBSpecName dfb = input_dfb_name(i);
        spec.dataflow_buffers.push_back({
            .unique_id = dfb,
            .entry_size = tile_bytes(in.format, in.tile),
            .num_entries = in.num_entries,
            .data_format_metadata = in.format,
            .tile_format_metadata = in.tile,
        });
        if (gen1) {
            const std::string idx = std::to_string(i);
            nary_reader.dfb_bindings.push_back(ProducerOf(dfb, "in" + idx));
            for (const char* arg : {"src_addr", "num_tiles", "dram_page_stride"}) {
                nary_reader.runtime_arg_schema.runtime_arg_names.push_back(arg + idx);
            }
        } else {
            const KernelSpecName reader{"reader" + std::to_string(i)};
            spec.kernels.push_back({
                .unique_id = reader,
                .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/unit_tests/dram/direct_reader_unary_2_0.cpp",
                .num_threads = 1,
                .dfb_bindings = {ProducerOf(dfb, "out")},
                .runtime_arg_schema =
                    {.runtime_arg_names = {"src_addr", "src_bank_id", "num_tiles", "dram_page_stride"}},
                .hw_config = DataMovementHardwareConfig{},
            });
            wu.kernels.push_back(reader);
            readers.push_back(reader);
        }
        compute_spec.dfb_bindings.push_back(ConsumerOf(dfb, in.accessor));
        src_buffers.push_back(make_dram(in.num_tiles * tile_bytes(in.format, in.tile)));
    }
    if (gen1) {
        spec.kernels.push_back(std::move(nary_reader));
        wu.kernels.push_back(NARY_READER);
    }
    const std::uint32_t out_tile_size = tile_bytes(p.output.format, p.output.tile);
    auto dst_buffer = make_dram(p.output.num_tiles * out_tile_size);
    spec.dataflow_buffers.push_back({
        .unique_id = OUT_DFB,
        .entry_size = out_tile_size,
        .num_entries = p.output.num_entries,
        .data_format_metadata = p.output.format,
        .tile_format_metadata = p.output.tile,
    });
    spec.kernels.push_back({
        .unique_id = WRITER,
        .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/unit_tests/dram/direct_writer_unary_2_0.cpp",
        .num_threads = 1,
        .dfb_bindings = {ConsumerOf(OUT_DFB, "in")},
        .runtime_arg_schema = {.runtime_arg_names = {"dst_addr", "dst_bank_id", "num_tiles", "dram_page_stride"}},
        .hw_config = gen1 ? CreateWriterDataMovementConfig() : DataMovementHardwareConfig{},
    });
    compute_spec.dfb_bindings.push_back(ProducerOf(OUT_DFB, p.output.accessor));
    spec.kernels.push_back(std::move(compute_spec));
    wu.kernels.push_back(WRITER);
    wu.kernels.push_back(COMPUTE);
    spec.work_units = {wu};

    Program program(mesh_device, spec);

    auto& cq = mesh_device.mesh_command_queue(0);
    ProgramRunArgs params;
    KernelRunArgs nary_reader_args{
        .kernel = NARY_READER, .runtime_arg_values = MakeRuntimeArgsForSingleNode(node, {{"src_bank_id", 0u}})};
    for (std::size_t i = 0; i < p.inputs.size(); i++) {
        const Input& in = p.inputs[i];
        distributed::EnqueueWriteMeshBuffer(cq, src_buffers[i], in.data, /*blocking=*/true);
        if (gen1) {
            const std::string idx = std::to_string(i);
            AddRuntimeArgsForNode(
                nary_reader_args.runtime_arg_values,
                node,
                {{"src_addr" + idx, src_buffers[i]->address()},
                 {"num_tiles" + idx, in.num_tiles},
                 {"dram_page_stride" + idx, tile_bytes(in.format, in.tile)}});
            continue;
        }
        params.kernel_run_args.push_back({
            .kernel = readers[i],
            .runtime_arg_values = MakeRuntimeArgsForSingleNode(
                node,
                {{"src_addr", src_buffers[i]->address()},
                 {"src_bank_id", 0u},
                 {"num_tiles", in.num_tiles},
                 {"dram_page_stride", tile_bytes(in.format, in.tile)}}),
        });
    }
    if (gen1) {
        params.kernel_run_args.push_back(std::move(nary_reader_args));
    }
    params.kernel_run_args.push_back({
        .kernel = WRITER,
        .runtime_arg_values = MakeRuntimeArgsForSingleNode(
            node,
            {{"dst_addr", dst_buffer->address()},
             {"dst_bank_id", 0u},
             {"num_tiles", p.output.num_tiles},
             {"dram_page_stride", out_tile_size}}),
    });
    params.kernel_run_args.push_back({.kernel = COMPUTE});
    program.set_program_run_args(params);

    LaunchProgram(mesh_device, std::move(program));

    std::vector<std::uint32_t> result_vec;
    distributed::EnqueueReadMeshBuffer(cq, result_vec, dst_buffer, /*blocking=*/true);
    return result_vec;
}

}  // namespace tt::tt_metal::unit_tests::llk::single_node_dfb
