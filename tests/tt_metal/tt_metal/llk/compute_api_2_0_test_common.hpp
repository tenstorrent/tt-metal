// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// Shared host side of the compute API 2.0 op tests (Quasar2_0* and Blackhole2_0* suites): one compute kernel
// fed by one DRAM reader per input DFB and drained by one DRAM writer per output DFB, all 1 producer x 1 consumer,
// Float16_b 32x32 tiles (Float32 with ProgramIo::fp32_l1; per-input FPU operand formats with ProgramIo::in_formats).
// Outputs are pre-filled with a sentinel so a skipped section shows as a wrong tile. ProgramIo::threads / pattern /
// readers / writers set multi-thread DFB topologies.
// Blackhole allows two DM kernels per core, so with more than one input a single reader
// (direct_reader_n_ary_2_0.cpp) fills every input DFB, each deep enough for its whole stream.
// ProgramIo::lta: no DM kernels and no DFBs; every input and output is a resident L1 tensor (one shard on the node)
// bound to the compute kernel as tensor::in<i> / tensor::out<i>, read through LocalTensorAccessor::operand<>().
// ProgramIo::mid_depth: a compute self-loop DFB `mid` (pack -> unpack inside the compute kernel), bound as producer
// dfb::mid_out and consumer dfb::mid_in. ProgramIo::scratch_tiles: a compute-only Scratchpad `pad` (scratch::pad).

#pragma once

#include "llk_device_fixture.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include <tt-metalium/memory/tensor/mesh_tensor.hpp>
#include <tt-metalium/memory/tensor/spec/tensor_spec.hpp>
#include "impl/program/program_impl.hpp"
#include "tt_metal/impl/dispatch/slow_dispatch.hpp"
#include "tt_metal/test_utils/mx_utils.hpp"

namespace tt::tt_metal::compute_api_2_0 {

constexpr std::uint32_t TILE_DIM = 32;  // rows / columns of a tile
constexpr std::uint32_t TILE_ELEMS = TILE_DIM * TILE_DIM;
constexpr std::uint32_t TILE_BYTES = TILE_ELEMS * 2;  // Float16_b
constexpr std::uint16_t SENTINEL = 0x7F81;            // a NaN no op here produces

using Tiles = std::vector<std::uint16_t>;  // bf16 bits, TILE_ELEMS per tile; Float32: (lo, hi) halves, 2 x TILE_ELEMS

inline float bf16_to_float(std::uint16_t b) {
    const std::uint32_t u = static_cast<std::uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline std::uint16_t float_to_bf16(float f) {  // round to nearest even
    std::uint32_t u;
    std::memcpy(&u, &f, 4);
    return static_cast<std::uint16_t>((u + 0x7FFF + ((u >> 16) & 1)) >> 16);
}

// Random bf16 in [-1, 1): every tile differs from every other tile.
inline Tiles random_tiles(std::uint32_t num_tiles, std::uint32_t seed) {
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    Tiles t(num_tiles * TILE_ELEMS);
    for (auto& v : t) {
        v = float_to_bf16(dist(gen));
    }
    return t;
}

// A random operand in L1 format fmt (Float16_b, Float32, or MX), and the values the device reads from it.
struct Operand {
    Tiles l1;                 // uint16 halves of the L1 tile bytes
    std::vector<float> vals;  // TILE_ELEMS per tile, as stored in fmt
};

inline Operand random_operand(tt::DataFormat fmt, std::uint32_t num_tiles, std::uint32_t seed) {
    Operand o;
    if (fmt == tt::DataFormat::Float16_b) {
        o.l1 = random_tiles(num_tiles, seed);
        for (auto v : o.l1) {
            o.vals.push_back(bf16_to_float(v));
        }
        return o;
    }
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    o.vals.resize(num_tiles * TILE_ELEMS);
    for (auto& v : o.vals) {
        v = dist(gen);
    }
    std::vector<std::uint32_t> words(o.vals.size());
    if (fmt == tt::DataFormat::Float32) {
        std::memcpy(words.data(), o.vals.data(), 4 * words.size());
    } else {  // MX: tile-major [scales | elements]
        words = tt::test_utils::pack_as_mx_tiles(fmt, ttsl::make_const_span(o.vals), /*row_major_input=*/false);
        o.vals = tt::test_utils::mx_to_floats(fmt, words);
    }
    for (auto w : words) {
        o.l1.push_back(w & 0xFFFF);
        o.l1.push_back(w >> 16);
    }
    return o;
}

// Test-name suffix of an operand format (empty for the default Float16_b).
inline std::string fmt_suffix(tt::DataFormat f) {
    switch (f) {
        case tt::DataFormat::MxFp8P: return "_mxfp8p";
        case tt::DataFormat::MxFp8R: return "_mxfp8r";
        case tt::DataFormat::MxInt8: return "_mxint8";
        case tt::DataFormat::MxFp6R: return "_mxfp6r";
        case tt::DataFormat::MxFp6P: return "_mxfp6p";
        case tt::DataFormat::MxFp4: return "_mxfp4";
        case tt::DataFormat::MxInt4: return "_mxint4";
        case tt::DataFormat::MxInt2: return "_mxint2";
        case tt::DataFormat::Float32: return "_f32in";
        default: return "";
    }
}

// Whether a Blackhole2_0 suite runs an FPU operand of L1 format f: no MX formats on Blackhole.
inline bool bh_fpu_operand(tt::DataFormat f) { return f == tt::DataFormat::Float16_b || f == tt::DataFormat::Float32; }

// Element (row, col) of a 32x32 tile stored as four 16x16 row-major faces.
inline std::uint32_t tile_elem(std::uint32_t r, std::uint32_t c) {
    return ((r / 16) * 2 + (c / 16)) * 256 + (r % 16) * 16 + (c % 16);
}

struct ProgramIo {
    std::string compute_kernel;
    std::vector<Tiles> inputs;             // one stream per input DFB (in0, in1, ...), in consumption order
    std::vector<std::uint32_t> out_tiles;  // tiles per output DFB (out0, out1, ...)
    std::vector<std::uint32_t> in_depth;   // DFB entries per input DFB
    std::vector<std::uint32_t> out_depth;  // DFB entries per output DFB
    std::vector<std::pair<std::string, std::uint32_t>> ct_args;
    std::vector<std::pair<std::string, std::uint32_t>> rt_args;  // compute kernel runtime args
    bool fp32_dest = false;
    bool full_sync = false;
    bool fp32_l1 = false;  // every DFB Float32 (needs fp32_dest); Tiles hold (lo, hi) 16-bit halves per element
    std::uint32_t fp32_in_mask = 0;  // input DFBs (bit i = in<i>) that are Float32 even without fp32_l1
    tt::DataFormat l1_format = tt::DataFormat::Float16_b;  // every DFB's L1 format, unless overridden here
    bool lta = false;  // operands are resident L1 tensors (LocalTensorAccessor), not DFBs fed by DM kernels
    // DFB topology: compute / reader / writer threads per DFB; the compute side's pattern on in<i> (pattern) and out<i>
    // (out_pattern), the DM readers' on in<i>, the DM writers' on out<i>; every BLOCKED side's block. A DM call moves
    // `block` DRAM pages on a BLOCKED side, one otherwise. An ALL writer writes each tile once per writer, in a row.
    std::uint8_t threads = 1;
    std::uint8_t readers = 1;
    std::uint8_t writers = 1;
    std::uint32_t block = 1;
    DFBAccessPattern pattern = DFBAccessPattern::STRIDED;
    DFBAccessPattern out_pattern = DFBAccessPattern::STRIDED;
    DFBAccessPattern reader_pattern = DFBAccessPattern::STRIDED;
    DFBAccessPattern writer_pattern = DFBAccessPattern::STRIDED;
    std::uint32_t entry_tiles = 1;           // tiles per entry of every DFB (a DM call moves whole entries)
    std::uint32_t mid_depth = 0;             // > 0: entries of the compute self-loop DFB `mid`
    std::uint32_t scratch_tiles = 0;         // > 0: tiles of the compute Scratchpad `pad`
    std::vector<tt::DataFormat> in_formats;  // FPU operand L1 format of in<i> (overrides the above; Float32 -> Src)
    // Tile rows of every input / output DFB (tiles rows x 32, one face row; Float16_b). Their streams, tile counts and
    // depths count tiles of that shape.
    std::uint32_t in_tile_rows = TILE_DIM;
    std::uint32_t out_tile_rows = TILE_DIM;
    // Quasar SFPU pipeline: the compute kernel's SFPU thread, not its unpack / pack thread, consumes in<i> (bit i) and
    // produces out0.
    std::uint32_t sfpu_in_mask = 0;
    bool sfpu_out = false;
};

// Builds and runs one program, returns one tile stream per output DFB.
inline std::vector<Tiles> run_program(distributed::MeshDevice& mesh_device, const ProgramIo& io) {
    auto& cq = mesh_device.mesh_command_queue();
    const NodeCoord node{0, 0};
    auto in_format = [&](std::size_t i) {
        if (i < io.in_formats.size()) {
            return io.in_formats[i];
        }
        return io.fp32_l1 || ((io.fp32_in_mask >> i) & 1) ? tt::DataFormat::Float32 : io.l1_format;
    };
    const tt::DataFormat out_format = io.fp32_l1 ? tt::DataFormat::Float32 : io.l1_format;
    // uint16 per tile of `rows` rows
    auto tile_halves = [](tt::DataFormat f, std::uint32_t rows = TILE_DIM) {
        return tt::tile_size(f) / 2 * rows / TILE_DIM;
    };

    auto make_buffer = [&](std::uint32_t tiles, tt::DataFormat f, std::uint32_t rows) {
        const std::uint32_t tile_bytes = 2 * tile_halves(f, rows);
        // The direct reader/writer address one DRAM bank: page_size = whole buffer keeps it in one bank.
        const distributed::DeviceLocalBufferConfig cfg{
            .page_size = tile_bytes * tiles, .buffer_type = BufferType::DRAM};
        return distributed::MeshBuffer::create(
            distributed::ReplicatedBufferConfig{.size = tile_bytes * tiles}, cfg, &mesh_device);
    };
    auto pack32 = [](const Tiles& t) {
        std::vector<std::uint32_t> v(t.size() / 2);
        for (std::size_t i = 0; i < v.size(); ++i) {
            v[i] = t[2 * i] | (static_cast<std::uint32_t>(t[2 * i + 1]) << 16);
        }
        return v;
    };

    // lta: one single-shard L1 tensor per operand on `node`. Reserved up front: tensor_args hold references.
    std::vector<TensorParameter> tensor_params;
    std::vector<MeshTensor> tensors;
    tensors.reserve(io.inputs.size() + io.out_tiles.size());
    auto make_tensor = [&](const std::string& name, std::uint32_t tiles, bool f32) -> MeshTensor& {
        const MemoryConfig mem{
            TensorMemoryLayout::HEIGHT_SHARDED,
            BufferType::L1,
            ShardSpec{CoreRangeSet(CoreRange({0, 0}, {0, 0})), {32 * tiles, 32}, ShardOrientation::ROW_MAJOR}};
        tensor_params.push_back(
            {.unique_id = TensorParamName{name},
             .spec = TensorSpec(
                 Shape{32 * tiles, 32},
                 TensorLayout(f32 ? DataType::FLOAT32 : DataType::BFLOAT16, PageConfig(Layout::TILE), mem))});
        return tensors.emplace_back(MeshTensor::allocate_on_device(mesh_device, tensor_params.back().spec));
    };

    std::vector<KernelSpec> kernels;
    std::vector<DataflowBufferSpec> dfbs;
    std::vector<KernelSpecName> names;
    ComputeHardwareConfig hw{.enable_32_bit_dest = io.fp32_dest, .double_buffer_dest = !io.full_sync};
    if (io.sfpu_in_mask != 0 || io.sfpu_out) {
        hw.config_2xx = ComputeHardwareConfig::Compute2XXConfig{};
        if (io.sfpu_out) {
            hw.config_2xx->sfpu_pipeline_produced_dfbs.push_back(DFBSpecName{"out0"});
        }
    }
    for (std::size_t i = 0; i < io.inputs.size(); ++i) {
        if ((io.sfpu_in_mask >> i) & 1) {
            hw.config_2xx->sfpu_pipeline_consumed_dfbs.push_back(DFBSpecName{"in" + std::to_string(i)});
            continue;  // the unpack thread never unpacks it: no unpack mode
        }
        // A Float32 DFB at a 32-bit Dest must name its unpack mode: the 2.0 copy unpacks it to Dest (COPY<Src>), an
        // FPU operand (in_formats) to Src.
        if (in_format(i) == tt::DataFormat::Float32 && !io.lta) {
            hw.unpack_modes[DFBSpecName{"in" + std::to_string(i)}] =
                i < io.in_formats.size() ? UnpackMode::UnpackToSrc : UnpackMode::UnpackToDest;
        }
    }
    KernelSpec compute{
        .unique_id = KernelSpecName{"compute"},
        .source = io.compute_kernel,
        .num_threads = io.threads,
        .hw_config = hw,
    };
    for (const auto& [k, v] : io.ct_args) {
        compute.compile_time_args[k] = v;
    }
    for (const auto& [k, v] : io.rt_args) {
        compute.runtime_arg_schema.runtime_arg_names.push_back(k);
    }
    // The kernel references only the DFB tokens it is bound to.
    compute.compiler_options.defines["NUM_IN"] = std::to_string(io.inputs.size());
    compute.compiler_options.defines["NUM_OUT"] = std::to_string(io.out_tiles.size());
    if (io.lta) {
        compute.compiler_options.defines["LTA"] = "1";
    }
    std::vector<ScratchpadSpec> scratchpads;
    if (io.scratch_tiles != 0) {
        compute.compiler_options.defines["SCRATCH"] = "1";
        scratchpads.push_back(
            {.unique_id = ScratchpadSpecName{"pad"},
             .size_per_node = io.scratch_tiles * TILE_BYTES,
             .data_format_metadata = tt::DataFormat::Float16_b});
        compute.scratchpad_bindings.push_back(
            {.scratchpad_spec_name = ScratchpadSpecName{"pad"}, .accessor_name = "pad"});
    }
    using P = DFBAccessPattern;
    auto bind = [&](P p, bool producer, const std::string& dfb, const std::string& accessor) {
        const DFBSpecName n{dfb};
        if (p == P::BLOCKED) {
            return producer ? BlockedProducerOf(n, accessor, io.block) : BlockedConsumerOf(n, accessor, io.block);
        }
        if (p == P::ALL) {
            return AllConsumerOf(n, accessor);
        }
        return producer ? ProducerOf(n, accessor) : ConsumerOf(n, accessor);
    };
    auto set_pages_per_call = [&](KernelSpec& k, P p) {
        k.compiler_options.defines["PAGES_PER_CALL"] = std::to_string(p == P::BLOCKED ? io.block : 1u);
    };
    auto dfb_spec = [&](const std::string& name, std::uint32_t depth, tt::DataFormat f, std::uint32_t rows = TILE_DIM) {
        return DataflowBufferSpec{
            .unique_id = DFBSpecName{name},
            .entry_size = io.entry_tiles * 2 * tile_halves(f, rows),
            .num_entries = depth,
            .data_format_metadata = f,
            .tile_format_metadata = rows == TILE_DIM ? std::nullopt : std::optional<Tile>(Tile({rows, TILE_DIM})),
        };
    };
    const std::uint32_t out_rows = io.out_tile_rows;

    std::vector<std::shared_ptr<distributed::MeshBuffer>> in_bufs, out_bufs;
    ProgramRunArgs params;
    // Blackhole takes two DM kernels per core: one reader (kernels[0]) feeds every input DFB.
    const bool one_reader = mesh_device.arch() != tt::ARCH::QUASAR && io.inputs.size() > 1;
    for (std::size_t i = 0; i < io.inputs.size(); ++i) {
        const std::string dfb = "in" + std::to_string(i);
        const tt::DataFormat fmt = in_format(i);
        const std::uint32_t in_rows = io.in_tile_rows;
        const std::uint32_t tiles = io.inputs[i].size() / tile_halves(fmt, in_rows);
        if (io.lta) {
            const MeshTensor& t = make_tensor(dfb, tiles, fmt == tt::DataFormat::Float32);
            slow_dispatch::WriteToBuffer(t.mesh_buffer(), pack32(io.inputs[i]));
            compute.tensor_bindings.push_back({.tensor_parameter_name = TensorParamName{dfb}, .accessor_name = dfb});
            continue;
        }
        in_bufs.push_back(make_buffer(std::max(tiles, 1u), fmt, in_rows));  // 0 tiles: the reader reads nothing
        if (tiles != 0) {
            distributed::EnqueueWriteMeshBuffer(cq, in_bufs.back(), pack32(io.inputs[i]), /*blocking=*/true);
        }
        compute.dfb_bindings.push_back(bind(io.pattern, /*producer=*/false, dfb, dfb));
        if (one_reader) {
            // The reader pushes the streams one after the other, so every DFB but the last holds its whole stream.
            const bool last = i + 1 == io.inputs.size();
            dfbs.push_back(dfb_spec(dfb, last ? io.in_depth[i] : std::max(tiles / io.entry_tiles, 1u), fmt, in_rows));
            if (i == 0) {
                kernels.push_back(KernelSpec{
                    .unique_id = KernelSpecName{"reader"},
                    .source =
                        "tests/tt_metal/tt_metal/test_kernels/dataflow/unit_tests/dram/direct_reader_n_ary_2_0.cpp",
                    .hw_config = CreateReaderDataMovementConfig(),
                });
                kernels[0].compiler_options.defines["NUM_IN"] = std::to_string(io.inputs.size());
                names.push_back(kernels[0].unique_id);
                params.kernel_run_args.push_back({.kernel = kernels[0].unique_id});
            }
            const std::string n = std::to_string(i);
            kernels[0].dfb_bindings.push_back(ProducerOf(DFBSpecName{dfb}, "out" + n));
            for (const auto& [arg, v] :
                 {std::pair{"src_addr" + n, std::uint32_t(in_bufs.back()->address())},
                  std::pair{"num_tiles" + n, tiles / io.entry_tiles}}) {
                kernels[0].runtime_arg_schema.runtime_arg_names.push_back(arg);
                params.kernel_run_args[0].runtime_arg_values[arg][node] = v;
            }
            continue;
        }
        dfbs.push_back(dfb_spec(dfb, io.in_depth[i], fmt, in_rows));
        const KernelSpecName name{"reader" + std::to_string(i)};
        kernels.push_back(KernelSpec{
            .unique_id = name,
            .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/unit_tests/dram/direct_reader_unary_2_0.cpp",
            .num_threads = io.readers,
            .dfb_bindings = {bind(io.reader_pattern, /*producer=*/true, dfb, "out")},
            .runtime_arg_schema = {.runtime_arg_names = {"src_addr", "src_bank_id", "num_tiles", "dram_page_stride"}},
            .hw_config = CreateReaderDataMovementConfig(),  // its config_1xx (Blackhole) is ignored on Quasar
        });
        set_pages_per_call(kernels.back(), io.reader_pattern);
        names.push_back(name);
        params.kernel_run_args.push_back(
            {.kernel = name,
             .runtime_arg_values = MakeRuntimeArgsForSingleNode(
                 node,
                 {{"src_addr", in_bufs.back()->address()},
                  {"src_bank_id", 0u},
                  {"num_tiles", tiles / io.entry_tiles / io.readers},
                  {"dram_page_stride", io.entry_tiles * 2 * tile_halves(fmt, in_rows)}})});
    }
    for (std::size_t i = 0; i < io.out_tiles.size(); ++i) {
        const std::string dfb = "out" + std::to_string(i);
        if (io.lta) {
            const MeshTensor& t = make_tensor(dfb, io.out_tiles[i], io.fp32_l1);
            slow_dispatch::WriteToBuffer(
                t.mesh_buffer(), pack32(Tiles(io.out_tiles[i] * tile_halves(out_format), SENTINEL)));
            compute.tensor_bindings.push_back({.tensor_parameter_name = TensorParamName{dfb}, .accessor_name = dfb});
            continue;
        }
        dfbs.push_back(dfb_spec(dfb, io.out_depth[i], out_format, out_rows));
        compute.dfb_bindings.push_back(bind(io.out_pattern, /*producer=*/true, dfb, dfb));
        const KernelSpecName name{"writer" + std::to_string(i)};
        kernels.push_back(KernelSpec{
            .unique_id = name,
            .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/unit_tests/dram/direct_writer_unary_2_0.cpp",
            .num_threads = io.writers,
            .dfb_bindings = {bind(io.writer_pattern, /*producer=*/false, dfb, "in")},
            .runtime_arg_schema = {.runtime_arg_names = {"dst_addr", "dst_bank_id", "num_tiles", "dram_page_stride"}},
            .hw_config = CreateWriterDataMovementConfig(),
        });
        set_pages_per_call(kernels.back(), io.writer_pattern);
        names.push_back(name);
        const bool all_writers =
            io.writer_pattern == P::ALL;  // each writer writes every tile: writers copies of out<i>
        const std::uint32_t buf_tiles = std::max(io.out_tiles[i] * (all_writers ? io.writers : 1u), 1u);
        out_bufs.push_back(make_buffer(buf_tiles, out_format, out_rows));
        distributed::EnqueueWriteMeshBuffer(
            cq,
            out_bufs.back(),
            pack32(Tiles(buf_tiles * tile_halves(out_format, out_rows), SENTINEL)),
            /*blocking=*/true);
        params.kernel_run_args.push_back(
            {.kernel = name,
             .runtime_arg_values = MakeRuntimeArgsForSingleNode(
                 node,
                 {{"dst_addr", out_bufs.back()->address()},
                  {"dst_bank_id", 0u},
                  {"num_tiles", io.out_tiles[i] / io.entry_tiles / (all_writers ? 1u : io.writers)},
                  {"dram_page_stride", io.entry_tiles * 2 * tile_halves(out_format, out_rows)}})});
    }
    if (io.mid_depth != 0) {
        // The self-loop's two ends need distinct accessor names (dfb_test_common.hpp, intra-Tensix DFB).
        compute.compiler_options.defines["MID"] = "1";
        dfbs.push_back(dfb_spec("mid", io.mid_depth, out_format));
        compute.dfb_bindings.push_back(ProducerOf(DFBSpecName{"mid"}, "mid_out"));
        compute.dfb_bindings.push_back(ConsumerOf(DFBSpecName{"mid"}, "mid_in"));
    }
    kernels.push_back(compute);
    names.push_back(compute.unique_id);
    if (!io.rt_args.empty()) {
        decltype(params.kernel_run_args)::value_type kra{.kernel = compute.unique_id};
        for (const auto& [k, v] : io.rt_args) {
            kra.runtime_arg_values[k][node] = v;
        }
        params.kernel_run_args.push_back(kra);
    }

    ProgramSpec spec{
        .name = "compute_api_2_0_op",
        .kernels = kernels,
        .dataflow_buffers = dfbs,
        .scratchpads = scratchpads,
        .tensor_parameters = tensor_params,
        .work_units = {WorkUnitSpec{.name = "main", .kernels = names, .target_nodes = node}},
    };
    Program program(mesh_device, spec);
    for (std::size_t i = 0; i < tensors.size(); ++i) {
        params.tensor_args.emplace(tensor_params[i].unique_id, ProgramRunArgs::TensorArgument{tensors[i]});
    }
    program.set_program_run_args(params);
    LaunchProgram(mesh_device, std::move(program));

    std::vector<Tiles> outs;
    for (std::size_t o = 0; o < io.out_tiles.size(); ++o) {
        std::vector<std::uint32_t> raw;
        if (io.lta) {
            slow_dispatch::ReadFromBuffer(tensors[io.inputs.size() + o].mesh_buffer(), raw);
        } else {
            distributed::EnqueueReadMeshBuffer(cq, raw, out_bufs[o], /*blocking=*/true);
        }
        Tiles t(raw.size() * 2);
        for (std::size_t i = 0; i < raw.size(); ++i) {
            t[2 * i] = raw[i] & 0xFFFF;
            t[2 * i + 1] = raw[i] >> 16;
        }
        outs.push_back(std::move(t));
    }
    return outs;
}

// Bit-exact compare; reports the first mismatching tile (and whether it still holds the sentinel).
inline ::testing::AssertionResult tiles_equal(const Tiles& got, const Tiles& want) {
    if (got.size() != want.size()) {
        return ::testing::AssertionFailure() << "size " << got.size() << " != " << want.size();
    }
    for (std::size_t i = 0; i < got.size(); ++i) {
        if (got[i] != want[i]) {
            std::ostringstream msg;  // AssertionResult drops std::hex, so format here
            msg << "tile " << i / TILE_ELEMS << " elem " << i % TILE_ELEMS << ": got 0x" << std::hex << got[i]
                << " want 0x" << want[i] << (got[i] == SENTINEL ? " (sentinel: never written)" : "");
            return ::testing::AssertionFailure() << msg.str();
        }
    }
    return ::testing::AssertionSuccess();
}

// Per-tile tolerance compare: |got - want| <= atol + rtol * |want| for every element, and no sentinel.
inline ::testing::AssertionResult tiles_close(
    const Tiles& got, const std::vector<float>& want, float rtol, float atol) {
    if (got.size() != want.size()) {
        return ::testing::AssertionFailure() << "size " << got.size() << " != " << want.size();
    }
    for (std::size_t i = 0; i < got.size(); ++i) {
        const float g = bf16_to_float(got[i]);
        if (got[i] == SENTINEL || !(std::fabs(g - want[i]) <= atol + rtol * std::fabs(want[i]))) {
            return ::testing::AssertionFailure()
                   << "tile " << i / TILE_ELEMS << " elem " << i % TILE_ELEMS << ": got " << g << " want " << want[i]
                   << (got[i] == SENTINEL ? " (sentinel: never written)" : "");
        }
    }
    return ::testing::AssertionSuccess();
}

// Dest tiles per section (Quasar and Blackhole): 8 (SyncHalf, 16-bit), halved for a 32-bit Dest, doubled for SyncFull.
inline std::uint32_t dest_capacity(bool full_sync, bool fp32_dest) {
    return (full_sync ? 16 : 8) / (fp32_dest ? 2 : 1);
}

}  // namespace tt::tt_metal::compute_api_2_0
