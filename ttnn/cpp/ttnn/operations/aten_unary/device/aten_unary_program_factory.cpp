// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_unary_program_factory.hpp"

#include <array>
#include <cctype>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <tt-metalium/constants.hpp>
#include <tt-metalium/hal.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>

#include "aten_unary_planner.hpp"
#include "kernels/aten_unary_args.hpp"

namespace ttnn::operations::aten_unary {

using namespace tt::tt_metal;
namespace args = ::aten_unary;

namespace {

constexpr const char* kAtenUnaryKernelDir = "ttnn/cpp/ttnn/operations/aten_unary/device/kernels/";

// unpack_to_dest_mode holds one entry per CB id, sized for the largest CB count across architectures (the Python's
// MAX_CIRCULAR_BUFFERS).
constexpr size_t kUnpackToDestModeSlots = 64;

// FACES_PER_TILE of the 32x32 tile (2x2 faces).
constexpr uint32_t kFacesPerTile =
    (tt::constants::TILE_HEIGHT / tt::constants::FACE_HEIGHT) * (tt::constants::TILE_WIDTH / tt::constants::FACE_WIDTH);
constexpr uint32_t kMaxEmptyFaces = kFacesPerTile - 1;

// The names of OPS, in AtenUnaryOp order.
constexpr std::array<std::string_view, 17> kAtenUnaryOpNames = {
    "neg",
    "abs",
    "relu",
    "square",
    "rsqrt",
    "sqrt",
    "reciprocal",
    "exp",
    "log",
    "sigmoid",
    "silu",
    "tanh",
    "gelu",
    "gelu_tanh",
    "erf",
    "cos",
    "sin",
};

std::string aten_unary_kernel_path(const char* name) { return std::string(kAtenUnaryKernelDir) + name; }

CBDescriptor aten_unary_cb(uint32_t id, DataType dtype, uint32_t page_size, uint32_t total, const CoreRangeSet& cores) {
    return CBDescriptor{
        .total_size = total,
        .core_ranges = cores,
        .format_descriptors = {CBFormatDescriptor{
            .buffer_index = static_cast<uint8_t>(id),
            .data_format = datatype_to_dataformat_converter(dtype),
            .page_size = page_size,
        }},
    };
}

}  // namespace

std::optional<AtenUnaryOp> parse_aten_unary_op(std::string_view name) {
    for (size_t i = 0; i < kAtenUnaryOpNames.size(); ++i) {
        if (kAtenUnaryOpNames[i] == name) {
            return static_cast<AtenUnaryOp>(i);
        }
    }
    return std::nullopt;
}

std::string_view aten_unary_op_name(AtenUnaryOp op) { return kAtenUnaryOpNames.at(static_cast<size_t>(op)); }

bool aten_unary_op_supports_int32(AtenUnaryOp op) {
    return op == AtenUnaryOp::NEG || op == AtenUnaryOp::ABS || op == AtenUnaryOp::RELU || op == AtenUnaryOp::SQUARE;
}

std::string aten_unary_op_define(AtenUnaryOp op) {
    std::string define = "ATEN_UNARY_OP_";
    for (const char c : aten_unary_op_name(op)) {
        define.push_back(static_cast<char>(std::toupper(static_cast<unsigned char>(c))));
    }
    return define;
}

ProgramDescriptor AtenUnaryProgramFactory::create_descriptor(
    const AtenUnaryParams& attrs, const AtenUnaryInputs& tensor_args, Tensor& output) {
    const Tensor& x = tensor_args.input;
    TT_FATAL(
        args::cb::TAIL_STAGING < hal::get_num_dataflow_buffers(),
        "aten_unary: circular-buffer id {} exceeds the {} circular buffers of this architecture",
        args::cb::TAIL_STAGING,
        hal::get_num_dataflow_buffers());

    const CoreCoord grid = x.device()->compute_with_storage_grid_size();
    const detail::AtenUnaryPlan plan = detail::solve_plan(attrs.op, x.logical_shape(), grid);
    const detail::TileGeometry& geo = plan.geometry;

    TT_FATAL(
        geo.tensor_tiles == x.buffer()->num_pages(),
        "geometry {} tiles != {} pages",
        geo.tensor_tiles,
        x.buffer()->num_pages());
    TT_FATAL(output.buffer()->num_pages() == geo.tensor_tiles, "aten_unary: output pages != {}", geo.tensor_tiles);
    const auto input_page_bytes = static_cast<uint32_t>(x.buffer()->page_size());
    const auto output_page_bytes = static_cast<uint32_t>(output.buffer()->page_size());
    TT_FATAL(output_page_bytes == input_page_bytes, "y has x's dtype: the reader's empty-face writes use x's page");
    const uint32_t output_elem_bytes = output_page_bytes / tt::constants::TILE_HW;
    const uint32_t face_bytes = output_page_bytes / kFacesPerTile;

    const CoreRangeSet& all_cores = plan.all_cores;

    // ---- Circular buffers ----
    ProgramDescriptor desc;
    desc.cbs.push_back(
        aten_unary_cb(args::cb::INPUT_TILES, x.dtype(), input_page_bytes, plan.cb_pages * input_page_bytes, all_cores));
    desc.cbs.push_back(aten_unary_cb(
        args::cb::OUTPUT_TILES, output.dtype(), output_page_bytes, plan.cb_pages * output_page_bytes, all_cores));
    if (plan.empty_faces_from_zero_page) {
        const uint32_t zero_page_bytes = kMaxEmptyFaces * face_bytes;
        desc.cbs.push_back(
            aten_unary_cb(args::cb::ZERO_FACES, output.dtype(), zero_page_bytes, zero_page_bytes, all_cores));
    }
    if (plan.stage_column_tails) {
        const uint32_t tail_staging_bytes = plan.block_tiles * 2 * face_bytes;
        desc.cbs.push_back(
            aten_unary_cb(args::cb::TAIL_STAGING, output.dtype(), tail_staging_bytes, tail_staging_bytes, all_cores));
    }

    // ---- Reader ----
    KernelDescriptor reader;
    reader.kernel_source = aten_unary_kernel_path("aten_unary_reader.cpp");
    reader.core_ranges = all_cores;
    reader.compile_time_args.assign(args::reader_ct::COUNT, 0);
    reader.compile_time_args[args::reader_ct::CB_INPUT_TILES] = args::cb::INPUT_TILES;
    reader.compile_time_args[args::reader_ct::HAS_EDGE_TILES] = plan.has_edge_tiles ? 1 : 0;
    reader.compile_time_args[args::reader_ct::BANK_STAGGER] = plan.bank_stagger ? 1 : 0;
    reader.compile_time_args[args::reader_ct::EMPTY_FACES_BY_READER] = plan.empty_faces_by_reader ? 1 : 0;
    reader.compile_time_args[args::reader_ct::CB_ZERO_FACES] = args::cb::ZERO_FACES;
    reader.compile_time_args[args::reader_ct::UNIT_SHIFT] = plan.unit_shift;
    reader.compile_time_args[args::reader_ct::HAS_ROW_TAILS] = plan.has_row_tails ? 1 : 0;
    reader.compile_time_args[args::reader_ct::STAGE_COLUMN_TAILS] = plan.stage_column_tails ? 1 : 0;
    TensorAccessorArgs(*x.buffer()).append_to(reader.compile_time_args);
    TensorAccessorArgs(*output.buffer()).append_to(reader.compile_time_args);
    // reader_common: SRC_ADDR, BLOCK_TILES, RELEASE_TILES.
    reader.emplace_common_runtime_args({x.buffer(), plan.block_tiles, plan.release_tiles});
    TT_FATAL(
        reader.common_runtime_args.size() == args::reader_common::COUNT,
        "aten_unary: reader common args out of sync with aten_unary_args.hpp");
    reader.config = ReaderConfigDescriptor{};

    // ---- Writer ----
    KernelDescriptor writer;
    writer.kernel_source = aten_unary_kernel_path("aten_unary_writer.cpp");
    writer.core_ranges = all_cores;
    writer.compile_time_args.assign(args::writer_ct::COUNT, 0);
    writer.compile_time_args[args::writer_ct::CB_OUTPUT_TILES] = args::cb::OUTPUT_TILES;
    writer.compile_time_args[args::writer_ct::HAS_EDGE_TILES] = plan.has_edge_tiles ? 1 : 0;
    writer.compile_time_args[args::writer_ct::ELEM_BYTES] = output_elem_bytes;
    writer.compile_time_args[args::writer_ct::CB_ZERO_FACES] = args::cb::ZERO_FACES;
    writer.compile_time_args[args::writer_ct::EMPTY_FACES_FROM_ZERO_PAGE] = plan.empty_faces_from_zero_page ? 1 : 0;
    writer.compile_time_args[args::writer_ct::BANK_STAGGER] = plan.bank_stagger ? 1 : 0;
    writer.compile_time_args[args::writer_ct::STAGE_COLUMN_TAILS] = plan.stage_column_tails ? 1 : 0;
    writer.compile_time_args[args::writer_ct::CB_TAIL_STAGING] = args::cb::TAIL_STAGING;
    writer.compile_time_args[args::writer_ct::EMPTY_FACES_BY_READER] = plan.empty_faces_by_reader ? 1 : 0;
    writer.compile_time_args[args::writer_ct::UNIT_SHIFT] = plan.unit_shift;
    writer.compile_time_args[args::writer_ct::HAS_ROW_TAILS] = plan.has_row_tails ? 1 : 0;
    writer.compile_time_args[args::writer_ct::IN_PLACE_COLUMN_TAILS] = plan.in_place_column_tails ? 1 : 0;
    TensorAccessorArgs(*output.buffer()).append_to(writer.compile_time_args);
    // writer_common: DST_ADDR, BLOCK_TILES.
    writer.emplace_common_runtime_args({output.buffer(), plan.block_tiles});
    TT_FATAL(
        writer.common_runtime_args.size() == args::writer_common::COUNT,
        "aten_unary: writer common args out of sync with aten_unary_args.hpp");
    writer.config = WriterConfigDescriptor{};

    // ---- Compute ----
    KernelDescriptor compute;
    compute.kernel_source = aten_unary_kernel_path("aten_unary_compute.cpp");
    compute.core_ranges = all_cores;
    compute.compile_time_args.assign(args::compute_ct::COUNT, 0);
    compute.compile_time_args[args::compute_ct::CB_INPUT_TILES] = args::cb::INPUT_TILES;
    compute.compile_time_args[args::compute_ct::CB_OUTPUT_TILES] = args::cb::OUTPUT_TILES;
    compute.compile_time_args[args::compute_ct::SFPU_VECTOR_MODE] = plan.sfpu_vector_mode;
    compute.compile_time_args[args::compute_ct::SFPU_ROW_ITERATIONS] = plan.sfpu_row_iterations;
    compute.defines = {{aten_unary_op_define(attrs.op), "1"}};
    ComputeConfigDescriptor compute_config{
        .math_fidelity = MathFidelity::HiFi4,
        .fp32_dest_acc_en = true,
        .dst_full_sync_en = false,
        .math_approx_mode = false,
    };
    if (x.dtype() == DataType::FLOAT32 || x.dtype() == DataType::INT32) {
        // 32-bit inputs go straight to DEST (no TF32 truncation through srcA).
        compute_config.unpack_to_dest_mode.assign(kUnpackToDestModeSlots, UnpackToDestMode::Default);
        compute_config.unpack_to_dest_mode[args::cb::INPUT_TILES] = UnpackToDestMode::UnpackToDestFp32;
    }
    compute.config = compute_config;

    // ---- Per-core args, in the planner's assignment order ----
    reader.runtime_args.reserve(plan.cores.size());
    writer.runtime_args.reserve(plan.cores.size());
    compute.runtime_args.reserve(plan.cores.size());
    for (size_t core_index = 0; core_index < plan.cores.size(); ++core_index) {
        const detail::CoreWork& work = plan.cores[core_index];
        const uint32_t rotation = plan.bank_stagger ? static_cast<uint32_t>(core_index % plan.block_tiles) : 0;

        std::vector<std::variant<uint32_t, Buffer*>> r(args::reader_rt::COUNT, 0u);
        r[args::reader_rt::START_TILE] = work.start_tile;
        r[args::reader_rt::CORE_TILES] = work.units;
        r[args::reader_rt::START_ROW] = work.start_row;
        r[args::reader_rt::START_COL] = work.start_col;
        r[args::reader_rt::TENSOR_ROW_TILES] = geo.row_tiles;
        r[args::reader_rt::TENSOR_COL_TILES] = geo.col_tiles;
        r[args::reader_rt::LAST_ROW_VALID] = geo.last_row_valid;
        r[args::reader_rt::LAST_COL_VALID] = geo.last_col_valid;
        r[args::reader_rt::ROTATION] = rotation;
        r[args::reader_rt::LEAD_TILES] = plan.lead_tiles;
        r[args::reader_rt::DST_ADDR] = output.buffer();
        r[args::reader_rt::WINDOW_GROUPS] = plan.window_groups;
        r[args::reader_rt::START_SUB] = work.start_sub;
        reader.emplace_runtime_args(work.core, r);

        std::vector<std::variant<uint32_t, Buffer*>> w(args::writer_rt::COUNT, 0u);
        w[args::writer_rt::START_TILE] = work.start_tile;
        w[args::writer_rt::CORE_TILES] = work.units;
        w[args::writer_rt::START_ROW] = work.start_row;
        w[args::writer_rt::START_COL] = work.start_col;
        w[args::writer_rt::TENSOR_ROW_TILES] = geo.row_tiles;
        w[args::writer_rt::TENSOR_COL_TILES] = geo.col_tiles;
        w[args::writer_rt::LAST_ROW_VALID] = geo.last_row_valid;
        w[args::writer_rt::LAST_COL_VALID] = geo.last_col_valid;
        w[args::writer_rt::ROTATION] = rotation;
        w[args::writer_rt::START_SUB] = work.start_sub;
        writer.emplace_runtime_args(work.core, w);

        std::vector<std::variant<uint32_t, Buffer*>> c(args::compute_rt::COUNT, 0u);
        c[args::compute_rt::CORE_TILES] = work.units;
        compute.emplace_runtime_args(work.core, c);
    }

    desc.kernels.resize(args::kernel_index::COUNT);
    desc.kernels[args::kernel_index::READER] = std::move(reader);
    desc.kernels[args::kernel_index::WRITER] = std::move(writer);
    desc.kernels[args::kernel_index::COMPUTE] = std::move(compute);
    return desc;
}

void AtenUnaryProgramFactory::override_runtime_arguments(
    Program& program,
    const AtenUnaryParams& /*attrs*/,
    const AtenUnaryInputs& tensor_args,
    Tensor& output,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_dispatch_coordinate*/) {
    // The key (op, x's spec, the output's spec) pins every compile-time arg, CB and per-core work slot; a hit writes
    // only x's and y's addresses. The program's own slots are the record of the last write: when both addresses
    // repeat, nothing is written.
    const uint32_t src_addr = tensor_args.input.buffer()->address();
    const uint32_t dst_addr = output.buffer()->address();
    auto& reader_common = GetCommonRuntimeArgs(program, args::kernel_index::READER);
    auto& writer_common = GetCommonRuntimeArgs(program, args::kernel_index::WRITER);
    if (reader_common[args::reader_common::SRC_ADDR] == src_addr &&
        writer_common[args::writer_common::DST_ADDR] == dst_addr) {
        return;
    }
    reader_common[args::reader_common::SRC_ADDR] = src_addr;
    writer_common[args::writer_common::DST_ADDR] = dst_addr;
    auto& reader_grid = GetRuntimeArgs(program, args::kernel_index::READER);
    for (auto& column : reader_grid) {
        for (auto& core_args : column) {
            if (core_args.size() > 0) {
                core_args[args::reader_rt::DST_ADDR] = dst_addr;
            }
        }
    }
}

}  // namespace ttnn::operations::aten_unary
