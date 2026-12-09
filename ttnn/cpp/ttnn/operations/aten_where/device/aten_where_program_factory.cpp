// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_where_program_factory.hpp"

#include <algorithm>
#include <array>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <tt-metalium/hal.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>

#include "kernels/aten_where_args.hpp"

namespace ttnn::operations::aten_where {

using namespace tt::tt_metal;
using namespace ::aten_where;

namespace {

constexpr const char* kAtenWhereKernelDir = "ttnn/cpp/ttnn/operations/aten_where/device/kernels/";

std::string aten_where_kernel_path(const char* name) { return std::string(kAtenWhereKernelDir) + name; }

bool is_word32(DataType dtype) { return dtype == DataType::FLOAT32 || dtype == DataType::INT32; }

// _RAW_FORMAT: each holder's raw bits (a bfloat16 holder is read as UInt16, never Float16_b).
tt::DataFormat raw_format(DataType dtype) {
    switch (dtype) {
        case DataType::BFLOAT16: return tt::DataFormat::UInt16;
        case DataType::FLOAT32: return tt::DataFormat::Float32;
        case DataType::INT32: return tt::DataFormat::Int32;
        default: TT_THROW("aten_where: no raw CB format for dtype {}", dtype);
    }
}

// COND_MASK by cond holder.
uint32_t cond_mask_for(DataType dtype) {
    switch (dtype) {
        case DataType::BFLOAT16: return COND_MASK_BF16;
        case DataType::FLOAT32: return COND_MASK_F32;
        default: return COND_MASK_NONE;
    }
}

std::vector<uint32_t> logical_dims(const Tensor& t) {
    const auto& shape = t.logical_shape();
    std::vector<uint32_t> dims(shape.rank());
    for (size_t i = 0; i < shape.rank(); ++i) {
        dims[i] = shape[static_cast<int32_t>(i)];
    }
    return dims;
}

// torch's broadcast shape (the entry has already refused shapes that do not broadcast).
std::vector<uint32_t> broadcast_dims(const std::array<std::optional<std::vector<uint32_t>>, 3>& shapes) {
    size_t rank = 0;
    for (const auto& s : shapes) {
        if (s.has_value()) {
            rank = std::max(rank, s->size());
        }
    }
    std::vector<uint32_t> out(rank, 1);
    for (const auto& s : shapes) {
        if (!s.has_value()) {
            continue;
        }
        const size_t off = rank - s->size();
        for (size_t i = 0; i < s->size(); ++i) {
            if ((*s)[i] != 1) {
                out[off + i] = (*s)[i];
            }
        }
    }
    return out;
}

// _last2: the last two dims, rank 1 counting as (1, W).
std::pair<uint32_t, uint32_t> last2(const std::vector<uint32_t>& s) {
    if (s.size() > 1) {
        return {s[s.size() - 2], s.back()};
    }
    return {1u, s[0]};
}

// _kind
planner::Kind operand_kind(const std::optional<std::vector<uint32_t>>& shape, const std::vector<uint32_t>& out) {
    if (!shape.has_value()) {
        return planner::Kind::NUMBER;
    }
    std::vector<uint32_t> padded(out.size() - shape->size(), 1);
    padded.insert(padded.end(), shape->begin(), shape->end());
    if (padded == out) {
        return planner::Kind::NONE;
    }
    const auto s = last2(*shape);
    const auto o = last2(out);
    if (s == o) {
        return planner::Kind::BATCH;
    }
    if (s == std::pair<uint32_t, uint32_t>{1u, 1u}) {
        return planner::Kind::SCALAR;
    }
    return s.first == 1 ? planner::Kind::ROW : planner::Kind::COL;
}

Buffer* operand_buffer(const std::optional<Tensor>& t) { return t.has_value() ? t->buffer() : nullptr; }

}  // namespace

DataType holder_dtype(ResultDtype result) {
    switch (result) {
        case ResultDtype::FLOAT32: return DataType::FLOAT32;
        case ResultDtype::INT32: return DataType::INT32;
        case ResultDtype::BFLOAT16:
        case ResultDtype::BOOL: return DataType::BFLOAT16;
    }
    TT_THROW("aten_where: unknown result dtype");
}

ComputePath compute_path(DataType cond_dtype, DataType value_holder) {
    const bool c32 = is_word32(cond_dtype);
    const bool v32 = is_word32(value_holder);
    uint32_t path = 0;
    if (v32) {
        path = c32 ? PATH_V32_C32 : PATH_V32_C16;
    } else {
        path = c32 ? PATH_V16_C32 : PATH_V16_C16;
    }
    return {.path = path, .fp32_dest_acc_en = path != PATH_V16_C16};
}

planner::PlanInputs plan_inputs(const AtenWhereParams& attrs, const AtenWhereInputs& t) {
    planner::PlanInputs in;
    in.operand_shapes = {
        logical_dims(t.cond),
        t.a.has_value() ? std::optional(logical_dims(*t.a)) : std::nullopt,
        t.b.has_value() ? std::optional(logical_dims(*t.b)) : std::nullopt};
    in.out_shape = broadcast_dims(in.operand_shapes);
    for (size_t x = 0; x < 3; ++x) {
        in.kinds[x] = operand_kind(in.operand_shapes[x], in.out_shape);
    }
    in.cond_page_bytes = tt::tile_size(raw_format(t.cond.dtype()));
    in.value_page_bytes = tt::tile_size(raw_format(holder_dtype(attrs.result_dtype)));
    const auto in_dram = [](const Tensor& x) { return x.memory_config().buffer_type() == BufferType::DRAM; };
    in.all_dram = in_dram(t.cond) && (!t.a.has_value() || in_dram(*t.a)) && (!t.b.has_value() || in_dram(*t.b)) &&
                  attrs.output_memory_config.buffer_type() == BufferType::DRAM;
    auto* device = t.cond.device();
    const CoreCoord grid = device->compute_with_storage_grid_size();
    in.grid_x = static_cast<uint32_t>(grid.x);
    in.grid_y = static_cast<uint32_t>(grid.y);
    in.device_id = device->id();
    return in;
}

ProgramDescriptor AtenWhereProgramFactory::create_descriptor(
    const AtenWhereParams& attrs, const AtenWhereInputs& t, Tensor& output) {
    TT_FATAL(
        cb::OUT < hal::get_num_dataflow_buffers(),
        "aten_where: circular-buffer id {} exceeds the {} circular buffers of this architecture",
        cb::OUT,
        hal::get_num_dataflow_buffers());

    auto* device = t.cond.device();
    const planner::PlanInputs inputs = plan_inputs(attrs, t);
    const planner::Plan& plan = planner::solve_plan(inputs, device);

    const DataType value_holder = output.dtype();
    const auto [path, fp32_dest_acc_en] = compute_path(t.cond.dtype(), value_holder);
    const tt::DataFormat cond_format = raw_format(t.cond.dtype());
    const tt::DataFormat value_format = raw_format(value_holder);
    const uint32_t cond_page = inputs.cond_page_bytes;
    const uint32_t value_page = inputs.value_page_bytes;
    TT_FATAL(
        cond_page == static_cast<uint32_t>(t.cond.buffer()->page_size()) &&
            value_page == static_cast<uint32_t>(output.buffer()->page_size()),
        "aten_where: CB page sizes ({}, {}) do not match the tensors' pages",
        cond_page,
        value_page);
    uint32_t lead_prod = 1;
    for (uint32_t s : plan.lead_sizes) {
        lead_prod *= s;
    }
    TT_FATAL(lead_prod == plan.tensor_mat, "aten_where: leading dims {} != tensor_mat {}", lead_prod, plan.tensor_mat);

    const auto& modes = plan.modes;
    const std::array<uint32_t, 3> cb_ids{cb::COND, cb::A, cb::B};
    const std::array<tt::DataFormat, 3> formats{cond_format, value_format, value_format};
    const std::array<uint32_t, 3> page_bytes{cond_page, value_page, value_page};
    const CoreRangeSet& all_cores = plan.all_cores;

    ProgramDescriptor desc;
    for (size_t x = 0; x < 3; ++x) {
        if (modes[x] == MODE_NUMBER) {
            continue;
        }
        const bool element = modes[x] == MODE_ELEMENT;
        const uint32_t page = element ? ELEM_READ_BYTES : page_bytes[x];
        const uint32_t pages = element ? 1u : plan.stream_pages;
        desc.cbs.push_back(CBDescriptor{
            .total_size = pages * page,
            .core_ranges = all_cores,
            .format_descriptors = {CBFormatDescriptor{
                .buffer_index = static_cast<uint8_t>(cb_ids[x]), .data_format = formats[x], .page_size = page}},
        });
    }
    desc.cbs.push_back(CBDescriptor{
        .total_size = plan.stream_pages * value_page,
        .core_ranges = all_cores,
        .format_descriptors = {CBFormatDescriptor{
            .buffer_index = static_cast<uint8_t>(cb::OUT), .data_format = value_format, .page_size = value_page}},
    });

    Buffer* cond_buf = t.cond.buffer();
    Buffer* a_buf = operand_buffer(t.a);
    Buffer* b_buf = operand_buffer(t.b);

    // ---- reader ----
    KernelDescriptor reader;
    reader.kernel_source = aten_where_kernel_path("aten_where_reader.cpp");
    reader.core_ranges = all_cores;
    {
        auto& ct = reader.compile_time_args;
        ct.assign(reader_ct::COUNT, 0u);
        ct[reader_ct::CB_COND] = cb::COND;
        ct[reader_ct::CB_A] = cb::A;
        ct[reader_ct::CB_B] = cb::B;
        ct[reader_ct::BLOCK_TILES] = plan.block_tiles;
        ct[reader_ct::PUSH_TILES] = plan.push_tiles;
        ct[reader_ct::WALK_ORDER] = plan.walk_order;
        ct[reader_ct::TENSOR_MAT] = plan.tensor_mat;
        ct[reader_ct::TENSOR_HT] = plan.tensor_ht;
        ct[reader_ct::TENSOR_WT] = plan.tensor_wt;
        ct[reader_ct::MODE_COND] = modes[0];
        ct[reader_ct::MODE_A] = modes[1];
        ct[reader_ct::MODE_B] = modes[2];
        ct[reader_ct::COND_PAGE_BYTES] = cond_page;
        ct[reader_ct::VALUE_PAGE_BYTES] = value_page;
        ct[reader_ct::NUM_LEAD] = static_cast<uint32_t>(plan.lead_sizes.size());
        ct.insert(ct.end(), plan.lead_sizes.begin(), plan.lead_sizes.end());
        for (const auto& strides : plan.lead_strides) {
            TT_FATAL(strides.size() == plan.lead_sizes.size(), "aten_where: lead stride table out of shape");
            ct.insert(ct.end(), strides.begin(), strides.end());
        }
        TensorAccessorArgs(cond_buf).append_to(ct);
        TensorAccessorArgs(a_buf).append_to(ct);
        TensorAccessorArgs(b_buf).append_to(ct);
    }
    reader.config = ReaderConfigDescriptor{};

    // ---- writer ----
    KernelDescriptor writer;
    writer.kernel_source = aten_where_kernel_path("aten_where_writer.cpp");
    writer.core_ranges = all_cores;
    {
        auto& ct = writer.compile_time_args;
        ct.assign(writer_ct::COUNT, 0u);
        ct[writer_ct::CB_OUT] = cb::OUT;
        ct[writer_ct::BLOCK_TILES] = plan.block_tiles;
        ct[writer_ct::PUSH_TILES] = plan.push_tiles;
        ct[writer_ct::WALK_ORDER] = plan.walk_order;
        ct[writer_ct::TENSOR_MAT] = plan.tensor_mat;
        ct[writer_ct::TENSOR_HT] = plan.tensor_ht;
        ct[writer_ct::TENSOR_WT] = plan.tensor_wt;
        ct[writer_ct::OUT_PAGE_BYTES] = value_page;
        ct[writer_ct::VALID_ROWS_LAST] = plan.valid_rows_last;
        ct[writer_ct::VALID_COLS_LAST] = plan.valid_cols_last;
        ct[writer_ct::CB_COND] = cb::COND;
        ct[writer_ct::CB_A] = cb::A;
        ct[writer_ct::CB_B] = cb::B;
        ct[writer_ct::MODE_COND] = modes[0];
        ct[writer_ct::MODE_A] = modes[1];
        ct[writer_ct::MODE_B] = modes[2];
        ct[writer_ct::COND_PAGE_BYTES] = cond_page;
        ct[writer_ct::VALUE_PAGE_BYTES] = value_page;
        TensorAccessorArgs(output.buffer()).append_to(ct);
        TensorAccessorArgs(cond_buf).append_to(ct);
        TensorAccessorArgs(a_buf).append_to(ct);
        TensorAccessorArgs(b_buf).append_to(ct);
    }
    writer.emplace_common_runtime_args({output.buffer(), cond_buf, a_buf, b_buf});
    writer.config = WriterConfigDescriptor{};

    // ---- compute ----
    KernelDescriptor compute;
    compute.kernel_source = aten_where_kernel_path("aten_where_compute.cpp");
    compute.core_ranges = all_cores;
    {
        auto& ct = compute.compile_time_args;
        ct.assign(compute_ct::COUNT, 0u);
        ct[compute_ct::CB_COND] = cb::COND;
        ct[compute_ct::CB_A] = cb::A;
        ct[compute_ct::CB_B] = cb::B;
        ct[compute_ct::CB_OUT] = cb::OUT;
        ct[compute_ct::BLOCK_TILES] = plan.block_tiles;
        ct[compute_ct::PUSH_TILES] = plan.push_tiles;
        ct[compute_ct::COMPUTE_PATH] = path;
        ct[compute_ct::COND_MASK] = cond_mask_for(t.cond.dtype());
        ct[compute_ct::MODE_COND] = modes[0];
        ct[compute_ct::MODE_A] = modes[1];
        ct[compute_ct::MODE_B] = modes[2];
        ct[compute_ct::DEST_BLOCK] = plan.dest_block;
    }
    // Number words: always present (0 for a tensor operand), so the common-arg count is constant per program.
    compute.emplace_common_runtime_args({attrs.word_a.value_or(0u), attrs.word_b.value_or(0u)});
    ComputeConfigDescriptor compute_cfg{};
    compute_cfg.fp32_dest_acc_en = fp32_dest_acc_en;
    compute_cfg.dst_full_sync_en = false;
    // 32-bit CBs unpack straight to DEST (never through the 19-bit srcA).
    compute_cfg.unpack_to_dest_mode.assign(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
    for (size_t x = 0; x < 3; ++x) {
        if (formats[x] == tt::DataFormat::Float32 || formats[x] == tt::DataFormat::Int32) {
            compute_cfg.unpack_to_dest_mode[cb_ids[x]] = UnpackToDestMode::UnpackToDestFp32;
        }
    }
    compute.config = compute_cfg;

    TT_FATAL(
        writer.common_runtime_args.size() == writer_common::COUNT &&
            compute.common_runtime_args.size() == compute_common::COUNT,
        "aten_where: common runtime argument layout is out of sync with aten_where_args.hpp");

    // ---- per-core args, in the planner's assignment order ----
    const size_t num_cores = plan.assignment.size();
    reader.runtime_args.reserve(num_cores);
    writer.runtime_args.reserve(num_cores);
    compute.runtime_args.reserve(num_cores);
    for (const auto& range : plan.assignment) {
        const auto [m, h, w] =
            planner::walk_coords(range.start, plan.walk_order, plan.tensor_mat, plan.tensor_ht, plan.tensor_wt);
        std::vector<std::variant<uint32_t, Buffer*>> rargs(reader_rt::COUNT, 0u);
        rargs[reader_rt::COND_ADDR] = cond_buf;
        rargs[reader_rt::A_ADDR] = a_buf;
        rargs[reader_rt::B_ADDR] = b_buf;
        rargs[reader_rt::M] = m;
        rargs[reader_rt::H] = h;
        rargs[reader_rt::W] = w;
        rargs[reader_rt::CORE_TILES] = range.tiles;
        rargs[reader_rt::ISSUE_ROT] = 0u;  // STAGGER_BANKS is off
        for (uint32_t v : planner::lead_tail(plan, m)) {
            rargs.emplace_back(v);
        }
        reader.emplace_runtime_args(range.core, rargs);

        KernelDescriptor::CoreRuntimeArgs wargs(writer_rt::COUNT, 0u);
        wargs[writer_rt::M] = m;
        wargs[writer_rt::H] = h;
        wargs[writer_rt::W] = w;
        wargs[writer_rt::CORE_TILES] = range.tiles;
        writer.runtime_args.emplace_back(range.core, std::move(wargs));

        KernelDescriptor::CoreRuntimeArgs cargs(compute_rt::COUNT, 0u);
        cargs[compute_rt::CORE_TILES] = range.tiles;
        compute.runtime_args.emplace_back(range.core, std::move(cargs));
    }

    desc.kernels.resize(kernel_index::COUNT);
    desc.kernels[kernel_index::READER] = std::move(reader);
    desc.kernels[kernel_index::WRITER] = std::move(writer);
    desc.kernels[kernel_index::COMPUTE] = std::move(compute);
    return desc;
}

void AtenWhereProgramFactory::override_runtime_arguments(
    Program& program,
    const AtenWhereParams& attrs,
    const AtenWhereInputs& t,
    Tensor& output,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_dispatch_coordinate*/) {
    // The key pins every compile-time arg, CB and per-core walk slot (M/H/W/CORE_TILES, lead digits); a hit
    // rewrites only the tensor addresses and the number words (left out of the key).
    const uint32_t out_addr = output.buffer()->address();
    const uint32_t cond_addr = t.cond.buffer()->address();
    const uint32_t a_addr = t.a.has_value() ? t.a->buffer()->address() : 0u;
    const uint32_t b_addr = t.b.has_value() ? t.b->buffer()->address() : 0u;
    const uint32_t word_a = attrs.word_a.value_or(0u);
    const uint32_t word_b = attrs.word_b.value_or(0u);

    auto& writer = GetCommonRuntimeArgs(program, kernel_index::WRITER);
    auto& compute = GetCommonRuntimeArgs(program, kernel_index::COMPUTE);
    // The writer's common args record what the last call wrote (the reader's per-core addresses always equal
    // them): a hit that repeats it writes nothing.
    const bool addrs_same = writer[writer_common::OUT_ADDR] == out_addr &&
                            writer[writer_common::COND_ADDR] == cond_addr && writer[writer_common::A_ADDR] == a_addr &&
                            writer[writer_common::B_ADDR] == b_addr;
    if (compute[compute_common::WORD_A] != word_a || compute[compute_common::WORD_B] != word_b) {
        compute[compute_common::WORD_A] = word_a;
        compute[compute_common::WORD_B] = word_b;
    }
    if (addrs_same) {
        return;
    }
    // Invalidate the record before the per-core writes so a throw part-way leaves no stale match.
    writer[writer_common::OUT_ADDR] = 0u;
    auto& reader_grid = GetRuntimeArgs(program, kernel_index::READER);
    for (auto& column : reader_grid) {
        for (auto& args : column) {
            if (args.size() == 0) {
                continue;
            }
            args[reader_rt::COND_ADDR] = cond_addr;
            args[reader_rt::A_ADDR] = a_addr;
            args[reader_rt::B_ADDR] = b_addr;
        }
    }
    writer[writer_common::COND_ADDR] = cond_addr;
    writer[writer_common::A_ADDR] = a_addr;
    writer[writer_common::B_ADDR] = b_addr;
    writer[writer_common::OUT_ADDR] = out_addr;
}

}  // namespace ttnn::operations::aten_where
