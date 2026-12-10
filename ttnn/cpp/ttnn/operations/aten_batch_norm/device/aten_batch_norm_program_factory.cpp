// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_batch_norm_program_factory.hpp"

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/constants.hpp>
#include <tt-metalium/hal.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>

#include "aten_batch_norm_planner.hpp"
#include "kernels/aten_batch_norm_args.hpp"
#include "ttnn/kernel_lib/mcast/host/mcast.hpp"

namespace ttnn::operations::aten_batch_norm {

using namespace tt::tt_metal;
using namespace ::aten_batch_norm;

namespace {

constexpr const char* kKernelDir = "ttnn/cpp/ttnn/operations/aten_batch_norm/device/kernels/";
// unpack_to_dest_mode holds one entry per CB slot (>= the largest architecture's circular-buffer count).
constexpr uint32_t kUnpackModeEntries = 64;
// cb_x_tiles / cb_out_tiles depth in blocks (the planner's knobs).
constexpr uint32_t kXDepth = planner::kXCbDepthBlocks;
constexpr uint32_t kOutDepth = planner::kOutCbDepthBlocks;
// Training channels outer keeps two parameter windows (the next one staged while compute reads the current one).
constexpr uint32_t kOuterParamWindows = 2;
// Page counts and record sizes shared with the kernels.
namespace sz = ::aten_batch_norm::sizes;

std::string bn_kernel_path(const char* name) { return std::string(kKernelDir) + name; }

CBDescriptor bn_cb(uint32_t index, uint32_t pages, uint32_t page_bytes, DataType dtype, const CoreRangeSet& cores) {
    return CBDescriptor{
        .total_size = pages * page_bytes,
        .core_ranges = cores,
        .format_descriptors = {CBFormatDescriptor{
            .buffer_index = static_cast<uint8_t>(index),
            .data_format = cb_dataformat_for(dtype),
            .page_size = page_bytes,
        }},
    };
}

void bn_check_cb_ids() {
    TT_FATAL(
        cb::MAX_ID < hal::get_num_dataflow_buffers(),
        "aten_batch_norm: circular-buffer id {} exceeds the {} circular buffers of this architecture",
        cb::MAX_ID,
        hal::get_num_dataflow_buffers());
}

Buffer* bn_param_buffer(const std::optional<Tensor>& t) { return t.has_value() ? t->buffer() : nullptr; }

// Buffers in slot order as an argument list (a nullptr, an absent parameter, is written as 0 with no binding).
template <size_t N>
KernelDescriptor::RTArgList bn_buffer_args(const std::array<Buffer*, N>& buffers) {
    KernelDescriptor::RTArgList list;
    list.reserve(N);
    for (Buffer* buffer : buffers) {
        list.push_back(buffer);
    }
    return list;
}

// A hit writes a slot only when its value changed.
void refresh_slot(RuntimeArgsData& args, uint32_t slot, uint32_t value) {
    if (args[slot] != value) {
        args[slot] = value;
    }
}

// The parameter's accessor tensor: absent parameters bind x's accessor as a placeholder (never read).
const Buffer& bn_accessor_buffer(const std::optional<Tensor>& t, const Tensor& x) {
    return t.has_value() ? *t->buffer() : *x.buffer();
}

ComputeConfigDescriptor bn_compute_config(const std::vector<std::pair<uint32_t, DataType>>& cb_dtypes) {
    ComputeConfigDescriptor config{.math_fidelity = MathFidelity::HiFi2, .fp32_dest_acc_en = true};
    config.unpack_to_dest_mode.assign(kUnpackModeEntries, UnpackToDestMode::Default);
    for (const auto& [index, dtype] : cb_dtypes) {
        if (dtype == DataType::FLOAT32) {
            config.unpack_to_dest_mode[index] = UnpackToDestMode::UnpackToDestFp32;
        }
    }
    return config;
}

planner::PlanInputs bn_plan_inputs(const AtenBatchNormInputs& t) {
    planner::PlanInputs in{};
    in.x_shape = t.x.logical_shape();
    in.x_dtype = t.x.dtype();
    in.x_page_bytes = static_cast<uint32_t>(t.x.buffer()->page_size());
    in.param_dtype = DataType::BFLOAT16;
    const std::array<const std::optional<Tensor>*, 4> params{&t.weight, &t.bias, &t.running_mean, &t.running_var};
    bool found = false;
    for (size_t i = 0; i < params.size(); ++i) {
        in.present[i] = params[i]->has_value();
        if (in.present[i] && !found) {
            in.param_dtype = (*params[i])->dtype();
            found = true;
        }
    }
    in.grid = t.x.device()->compute_with_storage_grid_size();
    return in;
}

void bn_check_geometry(const planner::Geometry& geo, const Tensor& x, const Tensor& save_mean) {
    TT_FATAL(
        geo.total_tiles == x.buffer()->num_pages(),
        "aten_batch_norm: {} x tiles planned, x has {} pages",
        geo.total_tiles,
        x.buffer()->num_pages());
    TT_FATAL(
        geo.param_tiles == save_mean.buffer()->num_pages(),
        "aten_batch_norm: {} parameter tiles planned, save_mean has {} pages",
        geo.param_tiles,
        save_mean.buffer()->num_pages());
}

uint32_t bn_eps_bits(const AtenBatchNormParams& attrs) {
    return std::bit_cast<uint32_t>(static_cast<float>(attrs.eps));
}
uint32_t bn_momentum_bits(const AtenBatchNormParams& attrs) {
    return std::bit_cast<uint32_t>(static_cast<float>(attrs.momentum));
}

uint32_t bn_next_semaphore(const ProgramDescriptor& desc, const CoreCoord& core) {
    const auto id = desc.find_available_semaphore_id(core, tt::CoreType::WORKER);
    TT_FATAL(id.has_value(), "aten_batch_norm: no free semaphore id on core {}", core);
    return *id;
}

}  // namespace

// ---------------------------------------------------------------------------------------------------
// Eval: eval_outer_stream / eval_outer_param_mcast / eval_rowcol (+ rowcol multicast)
// ---------------------------------------------------------------------------------------------------

ProgramDescriptor AtenBatchNormEvalProgramFactory::create_descriptor(
    const AtenBatchNormParams& attrs, const AtenBatchNormInputs& t, std::vector<Tensor>& outputs) {
    bn_check_cb_ids();
    const Tensor& x = t.x;
    const Tensor& out = outputs[output_index::OUT];
    const Tensor& save_mean = outputs[output_index::SAVE_MEAN];
    const Tensor& save_invstd = outputs[output_index::SAVE_INVSTD];

    const planner::EvalPlan plan = planner::plan_eval(bn_plan_inputs(t));
    const planner::Geometry& geo = plan.geo;
    const planner::ParamStaging& st = plan.staging;
    bn_check_geometry(geo, x, save_mean);
    const CoreRangeSet& cores = plan.core_ranges;

    const auto x_page_bytes = static_cast<uint32_t>(x.buffer()->page_size());
    const auto out_page_bytes = static_cast<uint32_t>(out.buffer()->page_size());
    const auto save_page_bytes = static_cast<uint32_t>(save_mean.buffer()->page_size());
    const uint32_t fp32_page_bytes = tile_size(DataType::FLOAT32);
    const uint32_t num_params = plan.pslots.num_params;
    const auto& slots = plan.pslots.slots;
    const bool has_weight = plan.pslots.present[0];
    const bool has_bias = plan.pslots.present[1];

    ProgramDescriptor desc;
    desc.cbs.push_back(bn_cb(cb::X_TILES, kXDepth * plan.block_tiles, x_page_bytes, x.dtype(), cores));
    desc.cbs.push_back(bn_cb(cb::OUT_TILES, kOutDepth * plan.block_tiles, out_page_bytes, out.dtype(), cores));
    desc.cbs.push_back(bn_cb(cb::PARAM_ROWS, num_params * st.table_tiles, st.page_bytes, st.dtype, cores));
    desc.cbs.push_back(bn_cb(cb::SAVE_MEAN_VALUES, st.table_tiles, fp32_page_bytes, DataType::FLOAT32, cores));
    desc.cbs.push_back(bn_cb(cb::SAVE_INVSTD_VALUES, st.table_tiles, fp32_page_bytes, DataType::FLOAT32, cores));
    desc.cbs.push_back(bn_cb(cb::SAVE_TILES, sz::SAVE_SCRATCH_PAGES, save_page_bytes, DataType::FLOAT32, cores));
    if (!geo.rowcol()) {
        desc.cbs.push_back(bn_cb(cb::CHANNEL_SCALE, st.table_tiles, fp32_page_bytes, DataType::FLOAT32, cores));
        desc.cbs.push_back(bn_cb(cb::CHANNEL_SHIFT, st.table_tiles, fp32_page_bytes, DataType::FLOAT32, cores));
    } else {
        desc.cbs.push_back(bn_cb(cb::OPERAND_SCALE, st.table_tiles, fp32_page_bytes, DataType::FLOAT32, cores));
        desc.cbs.push_back(bn_cb(cb::OPERAND_SHIFT, st.table_tiles, fp32_page_bytes, DataType::FLOAT32, cores));
    }
    desc.cbs.push_back(bn_cb(cb::SAVE_ROWS, sz::SAVE_ROWS_PARAMS * st.table_tiles, st.page_bytes, st.dtype, cores));
    if (plan.rowcol_mcast) {
        desc.cbs.push_back(bn_cb(cb::PARAM_LANDING, num_params * geo.C, 2 * st.slot_bytes, st.dtype, cores));
    }

    // ---- reader ----
    KernelDescriptor reader;
    reader.kernel_source = bn_kernel_path("aten_batch_norm_reader.cpp");
    reader.core_ranges = cores;
    reader.compile_time_args.assign(eval_reader_ct::COUNT, 0);
    {
        auto& ct = reader.compile_time_args;
        ct[eval_reader_ct::BLOCK_TILES] = plan.block_tiles;
        ct[eval_reader_ct::PLANE_TILES] = geo.plane_tiles;
        ct[eval_reader_ct::NUM_UNITS] = geo.C;
        ct[eval_reader_ct::HT_TILES] = geo.ht_tiles;
        ct[eval_reader_ct::WT_TILES] = geo.wt_tiles;
        ct[eval_reader_ct::H_VALID_LAST] = geo.h_valid_last;
        ct[eval_reader_ct::W_VALID_LAST] = geo.w_valid_last;
        ct[eval_reader_ct::HAS_ROW_PAD] = static_cast<uint32_t>(geo.has_row_pad());
        ct[eval_reader_ct::HAS_COL_PAD] = static_cast<uint32_t>(geo.has_col_pad());
        ct[eval_reader_ct::TABLE_TILES] = st.table_tiles;
        ct[eval_reader_ct::SLOT_BYTES] = st.slot_bytes;
        ct[eval_reader_ct::WINDOW_UNITS_MAX] = plan.window_units_max;
        ct[eval_reader_ct::WINDOW_PARAM_TILES_MAX] = st.window_param_tiles_max;
        ct[eval_reader_ct::NUM_PARAMS] = num_params;
        ct[eval_reader_ct::WEIGHT_SLOT] = slots[0];
        ct[eval_reader_ct::BIAS_SLOT] = slots[1];
        ct[eval_reader_ct::RMEAN_SLOT] = slots[2];
        ct[eval_reader_ct::RVAR_SLOT] = slots[3];
        ct[eval_reader_ct::READ_VALID_ROWS] = 1;
        ct[eval_reader_ct::X_ELEM_BYTES] = x.element_size();
        ct[eval_reader_ct::X_PAGE_BYTES] = x_page_bytes;
        ct[eval_reader_ct::PARAM_ELEM_BYTES] = st.elem_bytes;
        ct[eval_reader_ct::PARAM_PAGE_BYTES] = st.page_bytes;
        ct[eval_reader_ct::HAS_WEIGHT] = static_cast<uint32_t>(has_weight);
        ct[eval_reader_ct::HAS_BIAS] = static_cast<uint32_t>(has_bias);
        ct[eval_reader_ct::LAYOUT] = static_cast<uint32_t>(geo.layout);
        ct[eval_reader_ct::PARAM_MCAST] = static_cast<uint32_t>(plan.param_mcast || plan.rowcol_mcast);
        TensorAccessorArgs(*x.buffer()).append_to(ct);
        for (const auto* p : {&t.weight, &t.bias, &t.running_mean, &t.running_var}) {
            TensorAccessorArgs(bn_accessor_buffer(*p, x)).append_to(ct);
        }
    }
    {
        std::array<Buffer*, eval_reader_common::COUNT> common{};
        common[eval_reader_common::X_ADDR] = x.buffer();
        common[eval_reader_common::WEIGHT_ADDR] = bn_param_buffer(t.weight);
        common[eval_reader_common::BIAS_ADDR] = bn_param_buffer(t.bias);
        common[eval_reader_common::RMEAN_ADDR] = bn_param_buffer(t.running_mean);
        common[eval_reader_common::RVAR_ADDR] = bn_param_buffer(t.running_var);
        reader.emplace_common_runtime_args(bn_buffer_args(common));
    }
    reader.config = ReaderConfigDescriptor{};

    // ---- compute ----
    KernelDescriptor compute;
    compute.kernel_source = bn_kernel_path("aten_batch_norm_compute.cpp");
    compute.core_ranges = cores;
    compute.compile_time_args.assign(eval_compute_ct::COUNT, 0);
    {
        auto& ct = compute.compile_time_args;
        ct[eval_compute_ct::BLOCK_TILES] = plan.block_tiles;
        ct[eval_compute_ct::PLANE_TILES] = geo.plane_tiles;
        ct[eval_compute_ct::NUM_UNITS] = geo.C;
        ct[eval_compute_ct::HT_TILES] = geo.ht_tiles;
        ct[eval_compute_ct::WT_TILES] = geo.wt_tiles;
        ct[eval_compute_ct::HAS_ROW_PAD] = static_cast<uint32_t>(geo.has_row_pad());
        ct[eval_compute_ct::HAS_COL_PAD] = static_cast<uint32_t>(geo.has_col_pad());
        ct[eval_compute_ct::TABLE_TILES] = st.table_tiles;
        ct[eval_compute_ct::SLOT_ELEMS] = st.slot_elems;
        ct[eval_compute_ct::WINDOW_UNITS_MAX] = plan.window_units_max;
        ct[eval_compute_ct::WINDOW_PARAM_TILES_MAX] = st.window_param_tiles_max;
        ct[eval_compute_ct::NUM_PARAMS] = num_params;
        ct[eval_compute_ct::WEIGHT_SLOT] = slots[0];
        ct[eval_compute_ct::BIAS_SLOT] = slots[1];
        ct[eval_compute_ct::RMEAN_SLOT] = slots[2];
        ct[eval_compute_ct::RVAR_SLOT] = slots[3];
        ct[eval_compute_ct::SLOTS_PER_STAGE_TILE] = st.slots_per_stage_tile;
        ct[eval_compute_ct::HAS_WEIGHT] = static_cast<uint32_t>(has_weight);
        ct[eval_compute_ct::HAS_BIAS] = static_cast<uint32_t>(has_bias);
        ct[eval_compute_ct::H_VALID_LAST] = geo.h_valid_last;
        ct[eval_compute_ct::W_VALID_LAST] = geo.w_valid_last;
        ct[eval_compute_ct::LAYOUT] = static_cast<uint32_t>(geo.layout);
        ct[eval_compute_ct::PARAM_MCAST] = static_cast<uint32_t>(plan.param_mcast);
    }
    compute.common_runtime_args.assign(eval_compute_common::COUNT, 0);
    compute.common_runtime_args[eval_compute_common::EPS_BITS] = bn_eps_bits(attrs);
    {
        std::vector<std::pair<uint32_t, DataType>> cb_dtypes{
            {cb::X_TILES, x.dtype()}, {cb::PARAM_ROWS, st.dtype}, {cb::SAVE_ROWS, st.dtype}};
        if (geo.rowcol()) {
            for (uint32_t id : {cb::CHANNEL_SCALE, cb::CHANNEL_SHIFT, cb::OPERAND_SCALE, cb::OPERAND_SHIFT}) {
                cb_dtypes.emplace_back(id, DataType::FLOAT32);
            }
        }
        compute.config = bn_compute_config(cb_dtypes);
    }

    // ---- writer ----
    KernelDescriptor writer;
    writer.kernel_source = bn_kernel_path("aten_batch_norm_writer.cpp");
    writer.core_ranges = cores;
    writer.compile_time_args.assign(eval_writer_ct::COUNT, 0);
    {
        auto& ct = writer.compile_time_args;
        ct[eval_writer_ct::BLOCK_TILES] = plan.block_tiles;
        ct[eval_writer_ct::TABLE_TILES] = st.table_tiles;
        ct[eval_writer_ct::SLOT_ELEMS] = st.slot_elems;
        ct[eval_writer_ct::WINDOW_PARAM_TILES_MAX] = st.window_param_tiles_max;
        ct[eval_writer_ct::CHANNELS] = geo.channels;
        ct[eval_writer_ct::PARAM_TILES] = geo.param_tiles;
        ct[eval_writer_ct::OUT_PAGE_BYTES] = out_page_bytes;
        ct[eval_writer_ct::SAVE_PAGE_BYTES] = save_page_bytes;
        ct[eval_writer_ct::FLUSH_PER_BLOCK] = 1;
        ct[eval_writer_ct::LAYOUT] = static_cast<uint32_t>(geo.layout);
        ct[eval_writer_ct::PLANE_TILES] = geo.plane_tiles;
        ct[eval_writer_ct::NUM_UNITS] = geo.C;
        TensorAccessorArgs(*out.buffer()).append_to(ct);
        TensorAccessorArgs(*save_mean.buffer()).append_to(ct);
        TensorAccessorArgs(*save_invstd.buffer()).append_to(ct);
    }
    {
        std::array<Buffer*, eval_writer_common::COUNT> common{};
        common[eval_writer_common::OUT_ADDR] = out.buffer();
        common[eval_writer_common::SAVE_MEAN_ADDR] = save_mean.buffer();
        common[eval_writer_common::SAVE_INVSTD_ADDR] = save_invstd.buffer();
        writer.emplace_common_runtime_args(bn_buffer_args(common));
    }
    writer.config = WriterConfigDescriptor{};

    // ---- per-core args ----
    reader.runtime_args.reserve(plan.num_cores);
    compute.runtime_args.reserve(plan.num_cores);
    writer.runtime_args.reserve(plan.num_cores);
    for (uint32_t k = 0; k < plan.num_cores; ++k) {
        const CoreCoord& core = plan.cores[k];
        std::vector<uint32_t> r(eval_reader_rt::COUNT);
        r[eval_reader_rt::TILE_START] = plan.tile_start[k];
        r[eval_reader_rt::CORE_TILES] = plan.core_tiles[k];
        r[eval_reader_rt::SAVE_LO] = plan.save_lo[k];
        r[eval_reader_rt::SAVE_COUNT] = plan.save_count[k];
        reader.runtime_args.emplace_back(core, std::move(r));

        std::vector<uint32_t> c(eval_compute_rt::COUNT);
        c[eval_compute_rt::TILE_START] = plan.tile_start[k];
        c[eval_compute_rt::CORE_TILES] = plan.core_tiles[k];
        c[eval_compute_rt::SAVE_COUNT] = plan.save_count[k];
        compute.runtime_args.emplace_back(core, std::move(c));

        std::vector<uint32_t> w(eval_writer_rt::COUNT);
        w[eval_writer_rt::TILE_START] = plan.tile_start[k];
        w[eval_writer_rt::CORE_TILES] = plan.core_tiles[k];
        w[eval_writer_rt::SAVE_LO] = plan.save_lo[k];
        w[eval_writer_rt::SAVE_COUNT] = plan.save_count[k];
        writer.runtime_args.emplace_back(core, std::move(w));
    }

    if (plan.param_mcast || plan.rowcol_mcast) {
        // The grid's first core injects; every core of the run receives (one group, no handshake).
        const ttnn::kernel_lib::host::Mcast mcast(
            *x.device(),
            ttnn::kernel_lib::host::McastConfig{.noc = NOC::NOC_0, .handshake = false},
            cores,
            plan.num_cores,
            ttnn::kernel_lib::host::McastExplicitFixedSenderConfig{{plan.cores[0]}});
        const std::array<std::reference_wrapper<KernelDescriptor>, 1> targets{std::ref(reader)};
        mcast.attach(desc, PARAM_MCAST_PREFIX, targets, bn_next_semaphore(desc, plan.cores[0]));
    } else {
        ttnn::kernel_lib::host::attach_absent_mcast(reader, PARAM_MCAST_PREFIX);
    }

    desc.kernels.resize(kernel_index::COUNT);
    desc.kernels[kernel_index::READER] = std::move(reader);
    desc.kernels[kernel_index::WRITER] = std::move(writer);
    desc.kernels[kernel_index::COMPUTE] = std::move(compute);
    return desc;
}

void AtenBatchNormEvalProgramFactory::override_runtime_arguments(
    Program& program,
    const AtenBatchNormParams& attrs,
    const AtenBatchNormInputs& t,
    std::vector<Tensor>& outputs,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_dispatch_coordinate*/) {
    // The key pins the work split and every per-core arg; a hit rewrites what it leaves out, all common args (the
    // tensor addresses, eps), each only when it changed.
    auto address = [](const Tensor& tensor) { return static_cast<uint32_t>(tensor.buffer()->address()); };
    auto param_address = [](const std::optional<Tensor>& p) {
        return p.has_value() ? static_cast<uint32_t>(p->buffer()->address()) : 0u;
    };
    auto& reader = GetCommonRuntimeArgs(program, kernel_index::READER);
    refresh_slot(reader, eval_reader_common::X_ADDR, address(t.x));
    refresh_slot(reader, eval_reader_common::WEIGHT_ADDR, param_address(t.weight));
    refresh_slot(reader, eval_reader_common::BIAS_ADDR, param_address(t.bias));
    refresh_slot(reader, eval_reader_common::RMEAN_ADDR, param_address(t.running_mean));
    refresh_slot(reader, eval_reader_common::RVAR_ADDR, param_address(t.running_var));
    auto& writer = GetCommonRuntimeArgs(program, kernel_index::WRITER);
    refresh_slot(writer, eval_writer_common::OUT_ADDR, address(outputs[output_index::OUT]));
    refresh_slot(writer, eval_writer_common::SAVE_MEAN_ADDR, address(outputs[output_index::SAVE_MEAN]));
    refresh_slot(writer, eval_writer_common::SAVE_INVSTD_ADDR, address(outputs[output_index::SAVE_INVSTD]));
    // eps is left out of the key: re-applied here.
    auto& compute = GetCommonRuntimeArgs(program, kernel_index::COMPUTE);
    refresh_slot(compute, eval_compute_common::EPS_BITS, bn_eps_bits(attrs));
}

// ---------------------------------------------------------------------------------------------------
// Training: train_outer_resident / train_outer_stream / train_split_combine / train_rowcol
// ---------------------------------------------------------------------------------------------------

ProgramDescriptor AtenBatchNormTrainProgramFactory::create_descriptor(
    const AtenBatchNormParams& attrs, const AtenBatchNormInputs& t, std::vector<Tensor>& outputs) {
    bn_check_cb_ids();
    const Tensor& x = t.x;
    const Tensor& out = outputs[output_index::OUT];
    const Tensor& save_mean = outputs[output_index::SAVE_MEAN];
    const Tensor& save_invstd = outputs[output_index::SAVE_INVSTD];

    const planner::TrainPlan plan = planner::plan_train(bn_plan_inputs(t), x.device());
    const planner::Geometry& geo = plan.geo;
    const planner::ParamStaging& st = plan.staging;
    bn_check_geometry(geo, x, save_mean);
    TT_FATAL(plan.n_count >= 2, "aten_batch_norm: expected more than 1 value per channel when training");
    const CoreRangeSet& cores = plan.core_ranges;

    const auto x_page_bytes = static_cast<uint32_t>(x.buffer()->page_size());
    const auto out_page_bytes = static_cast<uint32_t>(out.buffer()->page_size());
    const auto save_page_bytes = static_cast<uint32_t>(save_mean.buffer()->page_size());
    const uint32_t fp32_page_bytes = tile_size(DataType::FLOAT32);
    const uint32_t num_params = plan.pslots.num_params;
    const auto& slots = plan.pslots.slots;
    const bool has_weight = plan.pslots.present[0];
    const bool has_bias = plan.pslots.present[1];
    const bool has_stats = plan.pslots.present[2];

    ProgramDescriptor desc;
    desc.cbs.push_back(bn_cb(cb::X_TILES, plan.x_pages, x_page_bytes, x.dtype(), cores));
    desc.cbs.push_back(bn_cb(cb::OUT_TILES, plan.out_pages, out_page_bytes, out.dtype(), cores));
    desc.cbs.push_back(bn_cb(cb::SAVE_TILES, sz::SAVE_SCRATCH_PAGES, save_page_bytes, DataType::FLOAT32, cores));
    desc.cbs.push_back(bn_cb(cb::GATHER_VALUES, plan.num_gather_values, fp32_page_bytes, DataType::FLOAT32, cores));
    desc.cbs.push_back(
        bn_cb(cb::STAT_GATHER, plan.max_owned_groups, sz::GROUP_RECORD_BYTES, DataType::FLOAT32, cores));
    desc.cbs.push_back(bn_cb(cb::STAT_ROWS, 1, planner::kStatRowsBytes, DataType::FLOAT32, cores));
    if (num_params > 0) {
        const uint32_t windows = geo.rowcol() ? 1 : kOuterParamWindows;
        desc.cbs.push_back(
            bn_cb(cb::PARAM_ROWS, windows * num_params * st.table_tiles, st.page_bytes, st.dtype, cores));
    }
    if (!geo.rowcol()) {
        desc.cbs.push_back(
            bn_cb(cb::MOMENTS_RAW, sz::STAT_PARTIAL_PAGES, fp32_page_bytes, DataType::FLOAT32, cores));
        desc.cbs.push_back(bn_cb(cb::MOMENTS, sz::STAT_PARTIAL_PAGES, fp32_page_bytes, DataType::FLOAT32, cores));
        desc.cbs.push_back(
            bn_cb(cb::CHANNEL_SCALARS, sz::STAT_PARTIAL_PAGES, fp32_page_bytes, DataType::FLOAT32, cores));
    } else {
        desc.cbs.push_back(
            bn_cb(cb::STAT_PARTIALS, sz::STAT_PARTIAL_PAGES, fp32_page_bytes, DataType::FLOAT32, cores));
        desc.cbs.push_back(bn_cb(cb::SAMPLE_SHIFT, 1, x_page_bytes, x.dtype(), cores));
        desc.cbs.push_back(bn_cb(cb::OPERAND_SCALE, 1, fp32_page_bytes, DataType::FLOAT32, cores));
        desc.cbs.push_back(bn_cb(cb::OPERAND_SHIFT, 1, fp32_page_bytes, DataType::FLOAT32, cores));
    }
    if (plan.split_mode) {
        desc.cbs.push_back(bn_cb(cb::MOMENTS_INBOX, 1, plan.moments_inbox_bytes, DataType::FLOAT32, cores));
        desc.cbs.push_back(bn_cb(cb::SCALARS_INBOX, 1, plan.scalars_inbox_bytes, DataType::FLOAT32, cores));
        desc.cbs.push_back(
            bn_cb(cb::MOMENTS_SUM, sz::STAT_PARTIAL_PAGES, fp32_page_bytes, DataType::FLOAT32, cores));
        desc.cbs.push_back(bn_cb(cb::PART_SCALARS, 1, fp32_page_bytes, DataType::FLOAT32, cores));
        desc.cbs.push_back(bn_cb(cb::SAMPLES, plan.max_parts, x_page_bytes, x.dtype(), cores));
    }

    // ---- semaphores (Python order: arrivals, reads done, moments, scalars) ----
    const CoreCoord& first = plan.cores[0];
    auto add_semaphore = [&]() {
        const uint32_t id = bn_next_semaphore(desc, first);
        desc.semaphores.push_back(
            SemaphoreDescriptor{.id = id, .core_type = tt::CoreType::WORKER, .core_ranges = cores, .initial_value = 0});
        return id;
    };
    const uint32_t sem_arrivals = add_semaphore();
    const uint32_t sem_reads_done = add_semaphore();
    const uint32_t sem_moments = add_semaphore();
    const uint32_t sem_scalars = add_semaphore();

    // ---- reader ----
    KernelDescriptor reader;
    reader.kernel_source = bn_kernel_path("aten_batch_norm_train_reader.cpp");
    reader.core_ranges = cores;
    reader.compile_time_args.assign(train_reader_ct::COUNT, 0);
    {
        auto& ct = reader.compile_time_args;
        ct[train_reader_ct::BLOCK_TILES] = plan.block_tiles;
        ct[train_reader_ct::PLANE_TILES] = geo.plane_tiles;
        ct[train_reader_ct::NUM_UNITS] = geo.C;
        ct[train_reader_ct::HT_TILES] = geo.ht_tiles;
        ct[train_reader_ct::WT_TILES] = geo.wt_tiles;
        ct[train_reader_ct::H_VALID_LAST] = geo.h_valid_last;
        ct[train_reader_ct::W_VALID_LAST] = geo.w_valid_last;
        ct[train_reader_ct::HAS_ROW_PAD] = static_cast<uint32_t>(geo.has_row_pad());
        ct[train_reader_ct::HAS_COL_PAD] = static_cast<uint32_t>(geo.has_col_pad());
        ct[train_reader_ct::TABLE_TILES] = st.table_tiles;
        ct[train_reader_ct::SLOT_BYTES] = st.slot_bytes;
        ct[train_reader_ct::WINDOW_UNITS_MAX] = geo.rowcol() ? st.table_tiles : st.window_channels_max;
        ct[train_reader_ct::NUM_PARAMS] = num_params;
        ct[train_reader_ct::WEIGHT_SLOT] = slots[0];
        ct[train_reader_ct::BIAS_SLOT] = slots[1];
        ct[train_reader_ct::RMEAN_SLOT] = slots[2];
        ct[train_reader_ct::RVAR_SLOT] = slots[3];
        ct[train_reader_ct::READ_VALID_ROWS] = 1;
        ct[train_reader_ct::X_ELEM_BYTES] = x.element_size();
        ct[train_reader_ct::X_PAGE_BYTES] = x_page_bytes;
        ct[train_reader_ct::PARAM_ELEM_BYTES] = st.elem_bytes;
        ct[train_reader_ct::PARAM_PAGE_BYTES] = st.page_bytes;
        ct[train_reader_ct::HAS_WEIGHT] = static_cast<uint32_t>(has_weight);
        ct[train_reader_ct::HAS_BIAS] = static_cast<uint32_t>(has_bias);
        ct[train_reader_ct::HAS_STATS] = static_cast<uint32_t>(has_stats);
        ct[train_reader_ct::CHANNEL_TILES] = plan.channel_tiles;
        ct[train_reader_ct::RESIDENT] = static_cast<uint32_t>(plan.resident);
        ct[train_reader_ct::LAYOUT] = static_cast<uint32_t>(geo.layout);
        ct[train_reader_ct::READS_DONE_SEM_ID] = sem_reads_done;
        ct[train_reader_ct::X_RING_TILES] = plan.x_pages;
        ct[train_reader_ct::READ_DEPTH] = plan.read_depth;
        ct[train_reader_ct::SPLIT_MODE] = static_cast<uint32_t>(plan.split_mode);
        TensorAccessorArgs(*x.buffer()).append_to(ct);
        for (const auto* p : {&t.weight, &t.bias, &t.running_mean, &t.running_var}) {
            TensorAccessorArgs(bn_accessor_buffer(*p, x)).append_to(ct);
        }
    }
    {
        std::array<Buffer*, train_reader_common::COUNT> common{};
        common[train_reader_common::X_ADDR] = x.buffer();
        common[train_reader_common::WEIGHT_ADDR] = bn_param_buffer(t.weight);
        common[train_reader_common::BIAS_ADDR] = bn_param_buffer(t.bias);
        common[train_reader_common::RMEAN_ADDR] = bn_param_buffer(t.running_mean);
        common[train_reader_common::RVAR_ADDR] = bn_param_buffer(t.running_var);
        reader.emplace_common_runtime_args(bn_buffer_args(common));
    }
    reader.config = ReaderConfigDescriptor{};

    // ---- compute ----
    KernelDescriptor compute;
    compute.core_ranges = cores;
    if (geo.rowcol()) {
        compute.kernel_source = bn_kernel_path("aten_batch_norm_train_rowcol_compute.cpp");
        compute.compile_time_args.assign(train_rowcol_compute_ct::COUNT, 0);
        auto& ct = compute.compile_time_args;
        ct[train_rowcol_compute_ct::BLOCK_TILES] = plan.block_tiles;
        ct[train_rowcol_compute_ct::PLANE_TILES] = geo.plane_tiles;
        ct[train_rowcol_compute_ct::NUM_UNITS] = geo.C;
        ct[train_rowcol_compute_ct::HAS_ROW_PAD] = static_cast<uint32_t>(geo.has_row_pad());
        ct[train_rowcol_compute_ct::HAS_COL_PAD] = static_cast<uint32_t>(geo.has_col_pad());
        ct[train_rowcol_compute_ct::H_VALID_LAST] = geo.h_valid_last;
        ct[train_rowcol_compute_ct::W_VALID_LAST] = geo.w_valid_last;
        ct[train_rowcol_compute_ct::TABLE_TILES] = st.table_tiles;
        ct[train_rowcol_compute_ct::WINDOW_UNITS_MAX] = st.table_tiles;
        ct[train_rowcol_compute_ct::NUM_PARAMS] = num_params;
        ct[train_rowcol_compute_ct::WEIGHT_SLOT] = slots[0];
        ct[train_rowcol_compute_ct::BIAS_SLOT] = slots[1];
        ct[train_rowcol_compute_ct::RMEAN_SLOT] = slots[2];
        ct[train_rowcol_compute_ct::RVAR_SLOT] = slots[3];
        ct[train_rowcol_compute_ct::HAS_WEIGHT] = static_cast<uint32_t>(has_weight);
        ct[train_rowcol_compute_ct::HAS_BIAS] = static_cast<uint32_t>(has_bias);
        ct[train_rowcol_compute_ct::HAS_STATS] = static_cast<uint32_t>(has_stats);
        ct[train_rowcol_compute_ct::CHANNEL_TILES] = plan.channel_tiles;
        ct[train_rowcol_compute_ct::RESIDENT] = static_cast<uint32_t>(plan.resident);
        ct[train_rowcol_compute_ct::LAYOUT] = static_cast<uint32_t>(geo.layout);
        ct[train_rowcol_compute_ct::NUM_GATHER_VALUES] = plan.num_gather_values;
    } else {
        compute.kernel_source = bn_kernel_path("aten_batch_norm_train_compute.cpp");
        compute.compile_time_args.assign(train_compute_ct::COUNT, 0);
        auto& ct = compute.compile_time_args;
        ct[train_compute_ct::BLOCK_TILES] = plan.block_tiles;
        ct[train_compute_ct::PLANE_TILES] = geo.plane_tiles;
        ct[train_compute_ct::HT_TILES] = geo.ht_tiles;
        ct[train_compute_ct::WT_TILES] = geo.wt_tiles;
        ct[train_compute_ct::HAS_ROW_PAD] = static_cast<uint32_t>(geo.has_row_pad());
        ct[train_compute_ct::HAS_COL_PAD] = static_cast<uint32_t>(geo.has_col_pad());
        ct[train_compute_ct::TABLE_TILES] = st.table_tiles;
        ct[train_compute_ct::SLOT_ELEMS] = st.slot_elems;
        ct[train_compute_ct::WINDOW_CHANNELS_MAX] = st.window_channels_max;
        ct[train_compute_ct::NUM_PARAMS] = num_params;
        ct[train_compute_ct::WEIGHT_SLOT] = slots[0];
        ct[train_compute_ct::BIAS_SLOT] = slots[1];
        ct[train_compute_ct::RMEAN_SLOT] = slots[2];
        ct[train_compute_ct::RVAR_SLOT] = slots[3];
        ct[train_compute_ct::HAS_WEIGHT] = static_cast<uint32_t>(has_weight);
        ct[train_compute_ct::HAS_BIAS] = static_cast<uint32_t>(has_bias);
        ct[train_compute_ct::HAS_STATS] = static_cast<uint32_t>(has_stats);
        ct[train_compute_ct::CHANNEL_TILES] = plan.channel_tiles;
        ct[train_compute_ct::RESIDENT] = static_cast<uint32_t>(plan.resident);
        ct[train_compute_ct::NUM_UNITS] = geo.C;
        ct[train_compute_ct::X_IS_FP32] = static_cast<uint32_t>(x.dtype() == DataType::FLOAT32);
        ct[train_compute_ct::PARAM_IS_FP32] = static_cast<uint32_t>(st.dtype == DataType::FLOAT32);
        ct[train_compute_ct::NUM_GATHER_VALUES] = plan.num_gather_values;
        ct[train_compute_ct::H_VALID_LAST] = geo.h_valid_last;
        ct[train_compute_ct::W_VALID_LAST] = geo.w_valid_last;
        ct[train_compute_ct::STATS_PASSES] = 1;  // TRAIN_CENTERED_PASS = False
        ct[train_compute_ct::SPLIT_MODE] = static_cast<uint32_t>(plan.split_mode);
        ct[train_compute_ct::MAX_PARTS] = plan.max_parts;
    }
    compute.common_runtime_args.assign(train_compute_common::COUNT, 0);
    {
        auto& common = compute.common_runtime_args;
        common[train_compute_common::EPS_BITS] = bn_eps_bits(attrs);
        common[train_compute_common::N_COUNT] = plan.n_count;
        common[train_compute_common::MOMENTUM_BITS] = bn_momentum_bits(attrs);
        common[train_compute_common::UNBIAS_BITS] = std::bit_cast<uint32_t>(
            static_cast<float>(static_cast<double>(plan.n_count) / static_cast<double>(plan.n_count - 1)));
    }
    {
        std::vector<std::pair<uint32_t, DataType>> cb_dtypes{
            {cb::X_TILES, x.dtype()},
            {cb::STAT_PARTIALS, DataType::FLOAT32},
            {cb::MOMENTS_RAW, DataType::FLOAT32},
            {cb::MOMENTS, DataType::FLOAT32}};
        if (plan.split_mode) {
            cb_dtypes.emplace_back(cb::MOMENTS_SUM, DataType::FLOAT32);
        }
        if (geo.rowcol()) {
            for (uint32_t id : {cb::CHANNEL_SCALARS, cb::OPERAND_SCALE, cb::OPERAND_SHIFT}) {
                cb_dtypes.emplace_back(id, DataType::FLOAT32);
            }
            cb_dtypes.emplace_back(cb::SAMPLE_SHIFT, x.dtype());
            if (num_params > 0) {
                cb_dtypes.emplace_back(cb::PARAM_ROWS, st.dtype);
            }
        }
        compute.config = bn_compute_config(cb_dtypes);
    }

    // ---- writer ----
    KernelDescriptor writer;
    writer.kernel_source = bn_kernel_path("aten_batch_norm_train_writer.cpp");
    writer.core_ranges = cores;
    writer.compile_time_args.assign(train_writer_ct::COUNT, 0);
    {
        auto& ct = writer.compile_time_args;
        ct[train_writer_ct::BLOCK_TILES] = plan.block_tiles;
        ct[train_writer_ct::PLANE_TILES] = geo.plane_tiles;
        ct[train_writer_ct::NUM_UNITS] = geo.C;
        ct[train_writer_ct::CHANNEL_TILES] = plan.channel_tiles;
        ct[train_writer_ct::OUT_PAGE_BYTES] = out_page_bytes;
        ct[train_writer_ct::SAVE_PAGE_BYTES] = save_page_bytes;
        ct[train_writer_ct::HAS_STATS] = static_cast<uint32_t>(has_stats);
        ct[train_writer_ct::STAT_ELEM_BYTES] = st.elem_bytes;
        ct[train_writer_ct::STAT_PAGE_BYTES] = st.page_bytes;
        ct[train_writer_ct::NUM_GATHER_VALUES] = plan.num_gather_values;
        ct[train_writer_ct::GATHER_VALUE_PAGE_BYTES] = fp32_page_bytes;
        ct[train_writer_ct::ARRIVALS_SEM_ID] = sem_arrivals;
        ct[train_writer_ct::LAYOUT] = static_cast<uint32_t>(geo.layout);
        ct[train_writer_ct::CHANNELS] = geo.channels;
        ct[train_writer_ct::FLUSH_PER_BLOCK] = 1;
        ct[train_writer_ct::SPLIT_MODE] = static_cast<uint32_t>(plan.split_mode);
        ct[train_writer_ct::OUT_RING_TILES] = plan.out_pages;
        ct[train_writer_ct::MOMENTS_SEM_ID] = sem_moments;
        ct[train_writer_ct::SCALARS_SEM_ID] = sem_scalars;
        TensorAccessorArgs(*out.buffer()).append_to(ct);
        TensorAccessorArgs(*save_mean.buffer()).append_to(ct);
        TensorAccessorArgs(*save_invstd.buffer()).append_to(ct);
        TensorAccessorArgs(bn_accessor_buffer(t.running_mean, x)).append_to(ct);
        TensorAccessorArgs(bn_accessor_buffer(t.running_var, x)).append_to(ct);
    }
    {
        std::array<Buffer*, train_writer_common::COUNT> common{};
        common[train_writer_common::OUT_ADDR] = out.buffer();
        common[train_writer_common::SAVE_MEAN_ADDR] = save_mean.buffer();
        common[train_writer_common::SAVE_INVSTD_ADDR] = save_invstd.buffer();
        common[train_writer_common::RMEAN_ADDR] = bn_param_buffer(t.running_mean);
        common[train_writer_common::RVAR_ADDR] = bn_param_buffer(t.running_var);
        writer.emplace_common_runtime_args(bn_buffer_args(common));
    }
    writer.config = WriterConfigDescriptor{};

    // ---- per-core args (the planner's lists; no address: those are common args) ----
    reader.runtime_args.reserve(plan.num_cores);
    compute.runtime_args.reserve(plan.num_cores);
    writer.runtime_args.reserve(plan.num_cores);
    for (uint32_t k = 0; k < plan.num_cores; ++k) {
        const CoreCoord& core = plan.cores[k];
        reader.runtime_args.emplace_back(core, plan.reader_core[k]);
        compute.runtime_args.emplace_back(core, plan.compute_core[k]);
        writer.runtime_args.emplace_back(core, plan.writer_core[k]);
    }

    desc.kernels.resize(kernel_index::COUNT);
    desc.kernels[kernel_index::READER] = std::move(reader);
    desc.kernels[kernel_index::WRITER] = std::move(writer);
    desc.kernels[kernel_index::COMPUTE] = std::move(compute);
    return desc;
}

void AtenBatchNormTrainProgramFactory::override_runtime_arguments(
    Program& program,
    const AtenBatchNormParams& attrs,
    const AtenBatchNormInputs& t,
    std::vector<Tensor>& outputs,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_dispatch_coordinate*/) {
    // The key pins the work split, n_count and unbias; a hit rewrites what it leaves out, all common args (the tensor
    // addresses, eps, momentum), each only when it changed.
    auto address = [](const Tensor& tensor) { return static_cast<uint32_t>(tensor.buffer()->address()); };
    auto param_address = [](const std::optional<Tensor>& p) {
        return p.has_value() ? static_cast<uint32_t>(p->buffer()->address()) : 0u;
    };
    const uint32_t rm = param_address(t.running_mean);
    const uint32_t rv = param_address(t.running_var);
    auto& reader = GetCommonRuntimeArgs(program, kernel_index::READER);
    refresh_slot(reader, train_reader_common::X_ADDR, address(t.x));
    refresh_slot(reader, train_reader_common::WEIGHT_ADDR, param_address(t.weight));
    refresh_slot(reader, train_reader_common::BIAS_ADDR, param_address(t.bias));
    refresh_slot(reader, train_reader_common::RMEAN_ADDR, rm);
    refresh_slot(reader, train_reader_common::RVAR_ADDR, rv);
    auto& writer = GetCommonRuntimeArgs(program, kernel_index::WRITER);
    refresh_slot(writer, train_writer_common::OUT_ADDR, address(outputs[output_index::OUT]));
    refresh_slot(writer, train_writer_common::SAVE_MEAN_ADDR, address(outputs[output_index::SAVE_MEAN]));
    refresh_slot(writer, train_writer_common::SAVE_INVSTD_ADDR, address(outputs[output_index::SAVE_INVSTD]));
    refresh_slot(writer, train_writer_common::RMEAN_ADDR, rm);
    refresh_slot(writer, train_writer_common::RVAR_ADDR, rv);
    // eps and momentum are left out of the key: re-applied here.
    auto& compute = GetCommonRuntimeArgs(program, kernel_index::COMPUTE);
    refresh_slot(compute, train_compute_common::EPS_BITS, bn_eps_bits(attrs));
    refresh_slot(compute, train_compute_common::MOMENTUM_BITS, bn_momentum_bits(attrs));
}

}  // namespace ttnn::operations::aten_batch_norm
