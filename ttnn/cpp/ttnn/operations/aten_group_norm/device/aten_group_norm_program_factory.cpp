// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_group_norm_program_factory.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <exception>
#include <limits>
#include <functional>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <tt-metalium/constants.hpp>
#include <tt-metalium/hal.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/math.hpp>
#include <tt-metalium/mesh_workload.hpp>
#include <tt-metalium/tensor/tensor_types.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>

#include "aten_group_norm_planner.hpp"
#include "kernels/aten_group_norm_args.hpp"
#include "ttnn/kernel_lib/mcast/host/mcast.hpp"

namespace ttnn::operations::aten_group_norm {

using namespace tt::tt_metal;
namespace gn = ::aten_group_norm;

namespace {

using NamedArgs = KernelDescriptor::NamedCompileTimeArgs;

std::string group_norm_kernel_path(const char* name) { return std::string(kKernelDir) + name; }

// Python floats are doubles packed to fp32 bits once (struct.pack("<f")).
uint32_t fp32_bits_of(double value) { return std::bit_cast<uint32_t>(static_cast<float>(value)); }

uint32_t element_bytes_of(DataType dtype) { return datum_size(datatype_to_dataformat_converter(dtype)); }

Buffer* buffer_or_null(const std::optional<Tensor>& t) { return t.has_value() ? t->buffer() : nullptr; }

// One CBDescriptor per entry of a plan's inventory: one allocation, a format per id.
void push_plan_cbs(ProgramDescriptor& desc, const std::vector<detail::CbEntry>& inventory, const CoreRangeSet& cores) {
    desc.cbs.reserve(inventory.size());
    for (const detail::CbEntry& entry : inventory) {
        CBDescriptor cb{.total_size = entry.pages * entry.page_bytes, .core_ranges = cores};
        for (const uint32_t index : entry.indices) {
            cb.format_descriptors.push_back(CBFormatDescriptor{
                .buffer_index = static_cast<uint8_t>(index),
                .data_format = datatype_to_dataformat_converter(entry.dtype),
                .page_size = entry.page_bytes,
            });
        }
        desc.cbs.push_back(std::move(cb));
    }
}

// The highest id the plan allocates exists on this architecture (the engine names roles up to
// cb::PIVOT_STATS_FP32 but allocates only those its plan takes, as the Python did).
void check_highest_cb(const std::vector<detail::CbEntry>& inventory) {
    uint32_t highest = 0;
    for (const detail::CbEntry& entry : inventory) {
        for (const uint32_t index : entry.indices) {
            highest = std::max(highest, index);
        }
    }
    TT_FATAL(
        highest < hal::get_num_dataflow_buffers(),
        "aten_group_norm: circular-buffer id {} exceeds the {} circular buffers of this architecture",
        highest,
        hal::get_num_dataflow_buffers());
}

// The kernels take semaphore ids by name from the args header: the descriptor's free id must be that one.
void claim_semaphore(ProgramDescriptor& desc, const CoreCoord& core, const CoreRangeSet& cores, uint32_t expected) {
    const auto id = desc.find_available_semaphore_id(core, tt::CoreType::WORKER);
    TT_FATAL(id.has_value(), "aten_group_norm: no free semaphore id on core {}", core);
    TT_FATAL(*id == expected, "aten_group_norm: semaphore id {} is not the kernels' {}", *id, expected);
    desc.semaphores.push_back(SemaphoreDescriptor{.id = *id, .core_ranges = cores, .initial_value = 0});
}

// compute_kernel_config() of aten_group_norm.py.
ComputeConfigDescriptor group_norm_compute_config(ComputeConfigDescriptor::UnpackToDestModes unpack_modes) {
    ComputeConfigDescriptor config;
    config.math_fidelity = MathFidelity::HiFi4;
    config.fp32_dest_acc_en = kFp32DestAccEn;
    config.dst_full_sync_en = kDstFullSyncEn;
    config.math_approx_mode = kMathApproxMode;
    config.unpack_to_dest_mode = std::move(unpack_modes);
    return config;
}

ComputeConfigDescriptor::UnpackToDestModes fp32_unpack_modes(const std::vector<uint32_t>& tagged) {
    ComputeConfigDescriptor::UnpackToDestModes modes(hal::get_num_dataflow_buffers(), UnpackToDestMode::Default);
    for (const uint32_t index : tagged) {
        TT_FATAL(index < modes.size(), "aten_group_norm: CB {} outside the unpack-to-dest table", index);
        modes[index] = UnpackToDestMode::UnpackToDestFp32;
    }
    return modes;
}

// ======================================================================================================== lanes
ProgramDescriptor lanes_descriptor(
    const AtenGroupNormParams& attrs,
    const AtenGroupNormInputs& tensor_args,
    std::vector<std::optional<Tensor>>& outputs,
    const detail::LanesPlan& plan) {
    namespace L = gn::lanes;
    check_highest_cb(plan.cbs);
    const Tensor& x = tensor_args.input;
    const Tensor& out = *outputs.at(output_index::OUT);
    const std::optional<Tensor>& mean = outputs.at(output_index::MEAN);
    const std::optional<Tensor>& rstd = outputs.at(output_index::RSTD);
    const bool write_stats = mean.has_value();
    TT_FATAL(!plan.cores.empty(), "aten_group_norm: the lanes plan has no core");
    auto* device = x.device();
    const CoreRangeSet& cores = plan.all_cores;

    ProgramDescriptor desc;
    push_plan_cbs(desc, plan.cbs, cores);
    claim_semaphore(desc, plan.cores.front().core, cores, L::sem::STATS);

    const NamedArgs named = {
        {"mode", plan.mode},
        {"cb_x", L::cb::X},
        {"cb_out", L::cb::OUT},
        {"cb_pivots", L::cb::PIVOTS},
        {"cb_partials", L::cb::PARTIALS},
        {"cb_coefs", L::cb::COEFS},
        {"cb_gstats", L::cb::GSTATS},
        {"cb_gstats_out", L::cb::GSTATS_OUT},
        {"cb_stage", L::cb::STAGE},
        {"cb_stats_inbox", L::cb::STATS_INBOX},
        {"cb_stats_tiles", L::cb::STATS_TILES},
        {"sem_stats", L::sem::STATS},
        {"n_samples", plan.n_samples},
        {"channels", plan.channels},
        {"num_groups", plan.num_groups},
        {"group_channels", plan.group_channels},
        {"group_elems", plan.group_elems},
        {"rows", plan.rows},
        {"cols", plan.cols},
        {"row_tiles", plan.row_tiles},
        {"col_tiles", plan.col_tiles},
        {"last_rows", plan.last_rows},
        {"last_cols", plan.last_cols},
        {"block_rows", plan.block_rows},
        {"units_per_mat", plan.units_per_mat},
        {"unit_tiles", plan.unit_tiles},
        {"coefs_per_window", detail::kLanesCoefsPerWindow},
        {"streamed", plan.streamed ? 1u : 0u},
        {"x_pages", plan.x_pages},
        {"unit_groups", plan.unit_groups},
        {"wb_rows", plan.wb_rows},
        {"stat_tiles", plan.stat_tiles},
        {"group_tiles", plan.group_tiles},
        {"has_weight", tensor_args.weight.has_value() ? 1u : 0u},
        {"has_bias", tensor_args.bias.has_value() ? 1u : 0u},
        {"write_stats", write_stats ? 1u : 0u},
        {"eps_bits", fp32_bits_of(attrs.eps)},
        {"inv_group_elems_bits", fp32_bits_of(1.0 / static_cast<double>(plan.group_elems))},
        {"elem_bytes", element_bytes_of(x.dtype())},
        {"load_batch_tiles", detail::kLanesLoadBatchTiles},
        {"store_batch_tiles", detail::kLanesStoreBatchTiles},
        {"row_read_bytes", detail::kNocRowReadBytes},
        {"slot_bytes", detail::kSlotBytes},
        {"seg_words", detail::kSegWords},
    };

    KernelDescriptor reader;
    reader.kernel_source = group_norm_kernel_path("lanes_group_norm_reader.cpp");
    reader.core_ranges = cores;
    TensorAccessorArgs(x.buffer()).append_to(reader.compile_time_args);
    TensorAccessorArgs(buffer_or_null(tensor_args.weight)).append_to(reader.compile_time_args);
    TensorAccessorArgs(buffer_or_null(tensor_args.bias)).append_to(reader.compile_time_args);
    reader.named_compile_time_args = named;
    const CoreCoord stats_core = device->worker_core_from_logical_core(plan.cores.front().core);
    reader.emplace_common_runtime_args(
        {x.buffer(),
         buffer_or_null(tensor_args.weight),
         buffer_or_null(tensor_args.bias),
         static_cast<uint32_t>(stats_core.x),
         static_cast<uint32_t>(stats_core.y)});
    TT_FATAL(
        reader.common_runtime_args.size() == L::reader_common::COUNT,
        "aten_group_norm: lanes reader common args out of sync with aten_group_norm_args.hpp");
    reader.config = ReaderConfigDescriptor{};

    KernelDescriptor writer;
    writer.kernel_source = group_norm_kernel_path("lanes_group_norm_writer.cpp");
    writer.core_ranges = cores;
    TensorAccessorArgs(out.buffer()).append_to(writer.compile_time_args);
    TensorAccessorArgs(buffer_or_null(mean)).append_to(writer.compile_time_args);
    TensorAccessorArgs(buffer_or_null(rstd)).append_to(writer.compile_time_args);
    writer.named_compile_time_args = named;
    writer.emplace_common_runtime_args({out.buffer(), buffer_or_null(mean), buffer_or_null(rstd)});
    TT_FATAL(
        writer.common_runtime_args.size() == L::writer_common::COUNT,
        "aten_group_norm: lanes writer common args out of sync with aten_group_norm_args.hpp");
    writer.config = WriterConfigDescriptor{};

    KernelDescriptor compute;
    compute.kernel_source = group_norm_kernel_path("lanes_group_norm_compute.cpp");
    compute.core_ranges = cores;
    compute.named_compile_time_args = named;
    std::vector<uint32_t> tagged = {L::cb::PIVOTS, L::cb::COEFS, L::cb::GSTATS};
    if (x.dtype() == DataType::FLOAT32 && kFp32DestAccEn) {
        tagged.push_back(L::cb::X);
    }
    compute.config = group_norm_compute_config(fp32_unpack_modes(tagged));

    reader.runtime_args.reserve(plan.cores.size());
    writer.runtime_args.reserve(plan.cores.size());
    compute.runtime_args.reserve(plan.cores.size());
    for (size_t i = 0; i < plan.cores.size(); ++i) {
        const detail::LanesCore& c = plan.cores[i];
        std::vector<uint32_t> r(L::reader_rt::COUNT, 0u);
        r[L::reader_rt::UNIT_FIRST] = c.unit_first;
        r[L::reader_rt::UNIT_COUNT] = c.unit_count;
        reader.runtime_args.emplace_back(c.core, std::move(r));
        std::vector<uint32_t> w(L::writer_rt::COUNT, 0u);
        w[L::writer_rt::UNIT_FIRST] = c.unit_first;
        w[L::writer_rt::UNIT_COUNT] = c.unit_count;
        w[L::writer_rt::IS_STATS_CORE] = i == 0 ? 1u : 0u;
        writer.runtime_args.emplace_back(c.core, std::move(w));
        std::vector<uint32_t> k(L::compute_rt::COUNT, 0u);
        k[L::compute_rt::UNIT_FIRST] = c.unit_first;
        k[L::compute_rt::UNIT_COUNT] = c.unit_count;
        compute.runtime_args.emplace_back(c.core, std::move(k));
    }

    desc.kernels.reserve(L::kernel::COUNT);
    desc.kernels.push_back(std::move(reader));
    desc.kernels.push_back(std::move(writer));
    desc.kernels.push_back(std::move(compute));
    return desc;
}

// ======================================================================================================== nchw
ProgramDescriptor nchw_descriptor(
    const AtenGroupNormParams& attrs,
    const AtenGroupNormInputs& tensor_args,
    std::vector<std::optional<Tensor>>& outputs,
    const detail::NchwPlan& plan) {
    namespace N = gn::nchw;
    check_highest_cb(plan.cbs);
    const Tensor& x = tensor_args.input;
    const Tensor& out = *outputs.at(output_index::OUT);
    const std::optional<Tensor>& mean = outputs.at(output_index::MEAN);
    const std::optional<Tensor>& rstd = outputs.at(output_index::RSTD);
    const bool write_stats = mean.has_value();
    TT_FATAL(!plan.cores.empty(), "aten_group_norm: the NCHW plan has no core");
    auto* device = x.device();
    const CoreRangeSet& cores = plan.all_cores;

    ProgramDescriptor desc;
    push_plan_cbs(desc, plan.cbs, cores);
    const CoreCoord first_core = plan.cores.front().core;
    claim_semaphore(desc, first_core, cores, N::sem::GATHER);
    claim_semaphore(desc, first_core, cores, N::sem::RESULT);
    claim_semaphore(desc, first_core, cores, N::sem::STATS);

    // _dram_bank_sides: per bank, whether it is east of the chip's west bank column; the first grid column east of
    // them. Without the query: no sides (every write mask 0, one output bank).
    std::vector<bool> bank_east;
    uint32_t east_from = std::numeric_limits<uint32_t>::max();
    try {
        IDevice* idevice = device;
        const std::vector<CoreCoord> workers = idevice->get_optimal_dram_bank_to_logical_worker_assignment(NOC::NOC_1);
        if (!workers.empty()) {
            size_t west = workers.front().x;
            size_t east = workers.front().x;
            for (const CoreCoord& w : workers) {
                west = std::min(west, w.x);
                east = std::max(east, w.x);
            }
            for (const CoreCoord& w : workers) {
                bank_east.push_back(w.x != west);
            }
            east_from = static_cast<uint32_t>(east + 1);
        }
    } catch (const std::exception&) {
        bank_east.clear();
    }
    const auto out_banks = static_cast<uint32_t>(std::max<size_t>(1, bank_east.size()));

    const NamedArgs named = {
        {"cb_x", N::cb::X},
        {"cb_out", N::cb::OUT},
        {"cb_partials", N::cb::PARTIALS},
        {"cb_pivots", N::cb::PIVOTS},
        {"cb_coefs", N::cb::COEFS},
        {"cb_stage", N::cb::STAGE},
        {"cb_segs", N::cb::SEGS},
        {"cb_gather", N::cb::GATHER},
        {"cb_result", N::cb::RESULT},
        {"cb_stats_inbox", N::cb::STATS_INBOX},
        {"cb_stats_tiles", N::cb::STATS_TILES},
        {"cb_x_ring", N::cb::X_RING},
        {"sem_gather", N::sem::GATHER},
        {"sem_result", N::sem::RESULT},
        {"sem_stats", N::sem::STATS},
        {"plane_tiles", plan.plane_tiles},
        {"group_tiles", plan.group_tiles},
        {"channels", plan.channels},
        {"num_groups", plan.num_groups},
        {"n_samples", plan.n_samples},
        {"group_elems", plan.group_elems},
        {"prefix_tiles", plan.prefix_tiles},
        {"has_weight", tensor_args.weight.has_value() ? 1u : 0u},
        {"has_bias", tensor_args.bias.has_value() ? 1u : 0u},
        {"write_stats", write_stats ? 1u : 0u},
        {"eps_bits", fp32_bits_of(attrs.eps)},
        {"elem_bytes", element_bytes_of(x.dtype())},
        {"load_batch_tiles", detail::kNchwLoadBatchTiles},
        {"store_batch_tiles", detail::kNchwStoreBatchTiles},
        {"pivot_elems", plan.pivot_elems},
        {"h_tiles", plan.h_tiles},
        {"w_tiles", plan.w_tiles},
        {"last_rows", plan.last_rows},
        {"last_cols", plan.last_cols},
        {"row_read_bytes", detail::kNocRowReadBytes},
        {"slot_bytes", detail::kSlotBytes},
        {"coef_words", detail::kNchwCoefWords},
        {"seg_words", detail::kSegWords},
        {"max_group_segments", plan.max_group_segments},
        {"stat_tiles", plan.stat_tiles},
        {"write_noc_policy", N::WRITE_NOC_POLICY_FIXED},
        {"out_banks", out_banks},
        {"ablate", 0u},
    };

    std::vector<uint32_t> reader_ct;
    TensorAccessorArgs(x.buffer()).append_to(reader_ct);
    TensorAccessorArgs(buffer_or_null(tensor_args.weight)).append_to(reader_ct);
    TensorAccessorArgs(buffer_or_null(tensor_args.bias)).append_to(reader_ct);
    TensorAccessorArgs(buffer_or_null(mean)).append_to(reader_ct);
    TensorAccessorArgs(buffer_or_null(rstd)).append_to(reader_ct);
    std::vector<uint32_t> writer_ct;
    TensorAccessorArgs(out.buffer()).append_to(writer_ct);

    const CoreCoord stats_core = device->worker_core_from_logical_core(first_core);
    const std::array<NOC, 2> nocs = {NOC::NOC_0, NOC::NOC_1};

    desc.kernels.reserve((N::kernel::PER_NOC_SET * plan.noc_sets.size()) + 1);
    for (const detail::NchwNocSet& set : plan.noc_sets) {
        const NOC_MODE noc_mode = set.read_noc == set.write_noc ? NOC_MODE::DM_DYNAMIC_NOC : NOC_MODE::DM_DEDICATED_NOC;
        KernelDescriptor reader;
        reader.kernel_source = group_norm_kernel_path("nchw_group_norm_reader.cpp");
        reader.core_ranges = set.ranges;
        reader.compile_time_args = reader_ct;
        reader.named_compile_time_args = named;
        reader.emplace_common_runtime_args(
            {x.buffer(),
             buffer_or_null(tensor_args.weight),
             buffer_or_null(tensor_args.bias),
             buffer_or_null(mean),
             buffer_or_null(rstd),
             static_cast<uint32_t>(stats_core.x),
             static_cast<uint32_t>(stats_core.y)});
        TT_FATAL(
            reader.common_runtime_args.size() == N::reader_common::COUNT,
            "aten_group_norm: NCHW reader common args out of sync with aten_group_norm_args.hpp");
        reader.config = DataMovementConfigDescriptor{
            .processor = DataMovementProcessor::RISCV_1, .noc = nocs.at(set.read_noc), .noc_mode = noc_mode};

        KernelDescriptor writer;
        writer.kernel_source = group_norm_kernel_path("nchw_group_norm_writer.cpp");
        writer.core_ranges = set.ranges;
        writer.compile_time_args = writer_ct;
        writer.named_compile_time_args = named;
        writer.emplace_common_runtime_args({out.buffer()});
        TT_FATAL(
            writer.common_runtime_args.size() == N::writer_common::COUNT,
            "aten_group_norm: NCHW writer common args out of sync with aten_group_norm_args.hpp");
        writer.config = DataMovementConfigDescriptor{
            .processor = DataMovementProcessor::RISCV_0, .noc = nocs.at(set.write_noc), .noc_mode = noc_mode};

        reader.runtime_args.reserve(set.core_indices.size());
        writer.runtime_args.reserve(set.core_indices.size());
        for (const uint32_t index : set.core_indices) {
            const detail::NchwCore& c = plan.cores.at(index);
            const CoreCoord root = device->worker_core_from_logical_core(c.root);
            std::vector<uint32_t> r(N::reader_rt::REMOTE_BASE, 0u);
            r[N::reader_rt::START] = c.start;
            r[N::reader_rt::COUNT_TILES] = c.count;
            r[N::reader_rt::RANK] = c.rank;
            r[N::reader_rt::ROOT_X] = static_cast<uint32_t>(root.x);
            r[N::reader_rt::ROOT_Y] = static_cast<uint32_t>(root.y);
            r[N::reader_rt::NUM_REMOTE] = static_cast<uint32_t>(c.remote.size());
            for (const CoreCoord& remote : c.remote) {
                const CoreCoord noc_core = device->worker_core_from_logical_core(remote);
                r.push_back(static_cast<uint32_t>(noc_core.x));
                r.push_back(static_cast<uint32_t>(noc_core.y));
            }
            reader.runtime_args.emplace_back(c.core, std::move(r));

            const bool core_east = c.core.x >= east_from;
            uint32_t write_noc_mask = 0;
            for (size_t b = 0; b < bank_east.size(); ++b) {
                if (bank_east[b] == core_east) {
                    write_noc_mask |= 1u << b;
                }
            }
            std::vector<uint32_t> w(N::writer_rt::COUNT, 0u);
            w[N::writer_rt::START] = c.start;
            w[N::writer_rt::COUNT_TILES] = c.count;
            w[N::writer_rt::ABLATE_BANK] = 0;
            w[N::writer_rt::WRITE_NOC_MASK] = write_noc_mask;
            writer.runtime_args.emplace_back(c.core, std::move(w));
        }
        desc.kernels.push_back(std::move(reader));
        desc.kernels.push_back(std::move(writer));
    }

    KernelDescriptor compute;
    compute.kernel_source = group_norm_kernel_path("nchw_group_norm_compute.cpp");
    compute.core_ranges = cores;
    compute.named_compile_time_args = named;
    compute.runtime_args.reserve(plan.cores.size());
    for (const detail::NchwCore& c : plan.cores) {
        std::vector<uint32_t> k(N::compute_rt::COUNT, 0u);
        k[N::compute_rt::START] = c.start;
        k[N::compute_rt::COUNT_TILES] = c.count;
        compute.runtime_args.emplace_back(c.core, std::move(k));
    }
    ComputeConfigDescriptor::UnpackToDestModes unpack_modes;
    if (x.dtype() == DataType::FLOAT32 && kFp32DestAccEn) {
        unpack_modes = fp32_unpack_modes({N::cb::X, N::cb::X_RING});
    }
    compute.config = group_norm_compute_config(std::move(unpack_modes));
    desc.kernels.push_back(std::move(compute));
    return desc;
}

// ======================================================================================================== engine
ProgramDescriptor engine_descriptor(
    const AtenGroupNormParams& attrs,
    const AtenGroupNormInputs& tensor_args,
    std::vector<std::optional<Tensor>>& outputs,
    const detail::EnginePlan& plan) {
    namespace E = gn::engine;
    namespace cb = gn::engine::cb;
    check_highest_cb(plan.cbs);
    const Tensor& input = tensor_args.input;
    const Tensor& output = *outputs.at(output_index::OUT);
    const std::optional<Tensor>& mean = outputs.at(output_index::MEAN);
    const std::optional<Tensor>& rstd = outputs.at(output_index::RSTD);
    const bool has_weight = tensor_args.weight.has_value();
    const bool has_bias = tensor_args.bias.has_value();
    TT_FATAL(!plan.cores.empty(), "aten_group_norm: the engine plan has no core");
    TT_FATAL(mean.has_value() == plan.write_stats, "aten_group_norm: mean / rstd presence differs from the plan");
    TT_FATAL(
        input.buffer()->page_size() == tt::tt_metal::tile_size(input.dtype()) &&
            output.buffer()->page_size() == tt::tt_metal::tile_size(output.dtype()),
        "aten_group_norm: the engine's x and out pages must be one tile of their dtype");
    auto* device = input.device();
    const CoreRangeSet& participating = plan.participating;
    const bool centre_in_dest = input.dtype() == DataType::FLOAT32;

    ProgramDescriptor desc;
    push_plan_cbs(desc, plan.cbs, participating);
    const CoreCoord first_core = plan.cores.front().core;
    claim_semaphore(desc, first_core, participating, E::sem::GATHER);
    claim_semaphore(desc, first_core, participating, E::sem::SPREAD);
    claim_semaphore(desc, first_core, participating, E::sem::STATS);

    const double group_elems = plan.channels_per_group;
    const double pivot_scale = plan.zero_pivot ? 0.0 : 1.0 / (static_cast<double>(plan.pivot_positions) * group_elems);
    const double stats_scale = 1.0 / (static_cast<double>(plan.positions) * group_elems);
    const double stats_matrix_scale = plan.exact_spread ? 1.0 : stats_scale;
    const uint32_t wb = plan.block_width_tiles;

    const NamedArgs shared_named = {
        {"cb_input_tiles", cb::INPUT_TILES},
        {"cb_centred_tiles", cb::CENTRED_TILES},
        {"cb_output_tiles", cb::OUTPUT_TILES},
        {"cb_pivot_src_tiles", cb::PIVOT_SRC_TILES},
        {"cb_affine_rows", cb::AFFINE_ROWS},
        {"cb_scaler", cb::SCALER},
        {"cb_group_spread", cb::GROUP_SPREAD},
        {"cb_handoff_out", cb::HANDOFF_OUT},
        {"cb_bcast_in", cb::BCAST_IN},
        {"cb_gather", cb::GATHER},
        {"cb_work_a", cb::WORK_A},
        {"cb_work_b", cb::WORK_B},
        {"cb_tail_mask", cb::TAIL_MASK},
        {"cb_input_sticks", cb::INPUT_STICKS},
        {"cb_normalized_tiles", cb::NORMALIZED_TILES},
        {"cb_output_sticks", cb::OUTPUT_STICKS},
        {"cb_input_shard", cb::INPUT_SHARD},
        {"cb_output_shard", cb::OUTPUT_SHARD},
        {"cb_row_pack", cb::ROW_PACK},
        {"cb_row_unpack", cb::ROW_UNPACK},
        {"cb_load_credit", cb::LOAD_CREDIT},
        {"cb_spread_out", cb::SPREAD_OUT},
        {"cb_spread_in", cb::SPREAD_IN},
        {"cb_packed_in", cb::PACKED_IN},
        {"cb_packed_out", cb::PACKED_OUT},
        {"cb_packed_landing", cb::PACKED_LANDING},
        {"cb_shift_rows", cb::SHIFT_ROWS},
        {"cb_pivot_rep", cb::PIVOT_REP},
        {"cb_pivot_full", cb::PIVOT_FULL},
        {"cb_pivot_src_exact", cb::PIVOT_SRC_EXACT},
        {"exact_pivot", plan.exact_pivot ? 1u : 0u},
        {"pivot_regime_dynamic", plan.pivot_regime_dynamic ? 1u : 0u},
        {"pivot_flag_bytes", E::PIVOT_FLAG_BYTES},
        {"pivot_tight_bits", detail::kEnginePivotTightBits},
        {"pivot_grid", plan.pivot_grid ? 1u : 0u},
        {"pivot_grid_samples", detail::kEnginePivotGridSamples},
        {"pivot_grid_tight_bits", detail::kEnginePivotGridTightBits},
        {"pivot_grid_margin_bits", plan.pivot_grid_margin_bits},
        {"pivot_grid_tight_margin_bits", detail::kEnginePivotGridTightMarginBits},
        {"compact_stats", 0u},
        {"group_cols", 0u},
        {"gather_cols", wb},
        {"affine_stage_tiles", 0u},
        {"spread_peers", plan.spread_peers},
        {"spread_in_tiles_per_run", plan.spread_in_tiles_per_run},
        {"sem_spread", E::sem::SPREAD},
        // One row tile per channel column: the packed solve takes bfloat16 statistics only (kEngineStatDtype).
        {"solve_tiles", wb},
        {"solve_rows_per_tile", 1u},
        {"row_select_tiles", 0u},
        {"block_width_tiles", wb},
        {"num_stats", E::NUM_STATS},
        {"handoff_tiles", plan.handoff_tiles},
        {"gather_tiles", plan.gather_tiles},
        {"spread_matrices", plan.spread_tiles},
        {"tensor_cols_tiles", plan.tensor_cols_tiles},
        {"pivot_rows_tiles", plan.pivot_rows_tiles},
        {"load_batch_tiles", plan.load_batch_tiles},
        {"stream_cols", plan.stream_cols},
        {"store_batch_tiles", plan.store_batch_tiles},
        {"output_window_tiles", plan.output_window_tiles},
        {"mcast_send_tiles", plan.mcast_send_tiles},
        {"cores_per_sample", plan.cores_per_sample},
        {"gather_rows", plan.gather_rows},
        {"row_slots", plan.row_slots ? 1u : 0u},
        {"slots_nominal", plan.slots_nominal},
        {"two_pass", plan.two_pass ? 1u : 0u},
        {"sub_block_tiles", plan.sub_block_tiles},
        {"solo_group", 0u},  // the solo combine takes bfloat16 statistics only
        {"gather_tiles_per_col", plan.gather_tiles_per_col},
        {"group_lanes", plan.group_lanes},
        {"group_tiles", plan.group_tiles},
        {"has_weight", has_weight ? 1u : 0u},
        {"has_bias", has_bias ? 1u : 0u},
        {"group_straddling", plan.group_straddling ? 1u : 0u},
        {"group_period_tiles", plan.group_period_tiles},
        {"spread_channels", plan.spread_channels},
        {"channels_per_group", plan.channels_per_group},
        {"tail_valid_rows", plan.tail_valid_rows},
        {"pivot_tail_rows", plan.pivot_tail_rows},
        {"in_elem_bytes", element_bytes_of(input.dtype())},
        {"pivot_scale_bits", fp32_bits_of(pivot_scale)},
        {"stats_scale_bits", fp32_bits_of(stats_scale)},
        {"stat_elem_bytes", element_bytes_of(detail::kEngineStatDtype)},
        {"affine_elem_bytes", element_bytes_of(plan.affine_dtype)},
        // _stat_bits of float32 statistics (kEngineStatDtype): the fp32 bits.
        {"pivot_spread_bits", fp32_bits_of(pivot_scale)},
        {"stats_spread_bits", fp32_bits_of(stats_matrix_scale)},
        {"exact_stats", plan.exact_stats ? 1u : 0u},
        {"exact_spread", plan.exact_spread ? 1u : 0u},
        {"exact_normalize", plan.exact_normalize ? 1u : 0u},
        {"cb_work_a_fp32", cb::WORK_A_FP32},
        {"cb_work_b_fp32", cb::WORK_B_FP32},
        {"cb_scale_shift_fp32", cb::SCALE_SHIFT_FP32},
        // weight / bias are the (C,) TILE tensors whenever one is given (_affine_tiled).
        {"affine_tiled", (has_weight || has_bias) ? 1u : 0u},
        {"write_stats", plan.write_stats ? 1u : 0u},
        {"cb_stats_rows", cb::STATS_ROWS},
        {"cb_stats_stage", cb::STATS_STAGE},
        {"cb_pivot_stats_fp32", cb::PIVOT_STATS_FP32},
        {"stats_on_work_b", plan.stats_on_work_b ? 1u : 0u},
        {"stats_windows", plan.stats_windows},
        {"stats_landing_blocks", plan.stats_landing_blocks},
        {"stats_row_bytes", plan.stats_row_bytes},
        {"num_samples", plan.num_samples},
        {"num_groups", plan.num_groups},
        {"sem_stats", E::sem::STATS},
        {"epsilon_bits", fp32_bits_of(attrs.eps)},
        {"rsqrt_approx", kMathApproxMode ? 1u : 0u},
        {"centre_in_dest", centre_in_dest ? 1u : 0u},
        {"sem_gather", E::sem::GATHER},
        // Interleaved input and output only: the shard regime and its ROW_MAJOR legs are unreachable.
        {"shard_resident", 0u},
        {"input_row_major", 0u},
        {"output_row_major", 0u},
        {"sticks_padded", 0u},
        {"shard_stick_bytes", 0u},
        {"shard_blocks", 1u},
        {"stage_rows_tiles", plan.block_rows_tiles},
    };

    std::vector<uint32_t> reader_ct;
    TensorAccessorArgs(input.buffer()).append_to(reader_ct);
    TensorAccessorArgs(buffer_or_null(tensor_args.weight)).append_to(reader_ct);
    TensorAccessorArgs(buffer_or_null(tensor_args.bias)).append_to(reader_ct);
    TensorAccessorArgs(buffer_or_null(mean)).append_to(reader_ct);
    TensorAccessorArgs(buffer_or_null(rstd)).append_to(reader_ct);
    std::vector<uint32_t> writer_ct;
    TensorAccessorArgs(output.buffer()).append_to(writer_ct);

    std::vector<uint32_t> tagged;
    if (centre_in_dest) {
        tagged.insert(tagged.end(), {cb::INPUT_TILES, cb::INPUT_STICKS});
    }
    if (plan.exact_pivot) {
        tagged.insert(tagged.end(), {cb::PIVOT_SRC_EXACT, cb::PIVOT_REP, cb::PIVOT_FULL});
    }
    if (plan.exact_stats) {
        tagged.insert(tagged.end(), {cb::GATHER, cb::WORK_A_FP32, cb::WORK_B_FP32});
    }
    if (plan.exact_normalize) {
        tagged.push_back(cb::SCALE_SHIFT_FP32);
    }
    if (plan.write_stats) {
        tagged.push_back(cb::PIVOT_STATS_FP32);
    }
    const ComputeConfigDescriptor compute_config = group_norm_compute_config(fp32_unpack_modes(tagged));

    std::vector<KernelDescriptor> kernels;
    kernels.reserve(E::kernel::PER_VARIANT * plan.variants.size());
    std::vector<size_t> writer_indices;
    for (const detail::EngineVariant& variant : plan.variants) {
        NamedArgs named = shared_named;
        named.emplace_back("is_root", variant.is_root ? 1u : 0u);

        KernelDescriptor reader;
        reader.kernel_source = group_norm_kernel_path("aten_group_norm_reader.cpp");
        reader.core_ranges = variant.ranges;
        reader.compile_time_args = reader_ct;
        reader.named_compile_time_args = named;
        reader.emplace_common_runtime_args(
            {input.buffer(),
             buffer_or_null(tensor_args.weight),
             buffer_or_null(tensor_args.bias),
             buffer_or_null(mean),
             buffer_or_null(rstd)});
        TT_FATAL(
            reader.common_runtime_args.size() == E::reader_common::COUNT,
            "aten_group_norm: engine reader common args out of sync with aten_group_norm_args.hpp");
        reader.config = ReaderConfigDescriptor{};

        KernelDescriptor writer;
        writer.kernel_source = group_norm_kernel_path("aten_group_norm_writer.cpp");
        writer.core_ranges = variant.ranges;
        writer.compile_time_args = writer_ct;
        writer.named_compile_time_args = named;
        writer.emplace_common_runtime_args({output.buffer()});
        TT_FATAL(
            writer.common_runtime_args.size() == E::writer_common::COUNT,
            "aten_group_norm: engine writer common args out of sync with aten_group_norm_args.hpp");
        writer.config = WriterConfigDescriptor{};

        KernelDescriptor compute;
        compute.kernel_source = group_norm_kernel_path("aten_group_norm_compute.cpp");
        compute.core_ranges = variant.ranges;
        compute.named_compile_time_args = std::move(named);
        compute.config = compute_config;

        reader.runtime_args.reserve(variant.core_indices.size());
        writer.runtime_args.reserve(variant.core_indices.size());
        compute.runtime_args.reserve(variant.core_indices.size());
        for (const uint32_t index : variant.core_indices) {
            const detail::EngineCore& c = plan.cores.at(index);
            const CoreCoord root = device->worker_core_from_logical_core(c.root);

            const bool stats_args = variant.is_root && plan.write_stats;
            std::vector<uint32_t> r(stats_args ? E::reader_rt::COUNT_WITH_STATS : E::reader_rt::STATS_BASE, 0u);
            r[E::reader_rt::NUM_BLOCKS] = c.num_blocks;
            r[E::reader_rt::FIRST_TILE_ROW] = c.first_tile_row;
            r[E::reader_rt::BLOCK_ROWS_TILES] = c.block_rows_tiles;
            r[E::reader_rt::BLOCK_COL_START] = c.block_col_start;
            r[E::reader_rt::MASKS_TAIL] = c.masks_tail;
            r[E::reader_rt::AFFINE_STICK_START] = c.affine_stick_start;
            r[E::reader_rt::STAGGER_COL] = c.stagger_col;
            r[E::reader_rt::LOAD_AHEAD_CHUNKS] = c.load_ahead_chunks;
            r[E::reader_rt::NUM_SLOTS] = c.num_slots;
            r[E::reader_rt::LAST_SLOT_ROWS] = c.last_slot_rows;
            if (stats_args) {
                const CoreCoord owner = device->worker_core_from_logical_core(c.stats_owner);
                r[E::reader_rt::STATS_SAMPLE] = c.stats_sample;
                r[E::reader_rt::STATS_G_LO] = c.stats_g_lo;
                r[E::reader_rt::STATS_G_HI] = c.stats_g_hi;
                r[E::reader_rt::STATS_RANK] = c.stats_rank;
                r[E::reader_rt::STATS_OWNER_X] = static_cast<uint32_t>(owner.x);
                r[E::reader_rt::STATS_OWNER_Y] = static_cast<uint32_t>(owner.y);
                r[E::reader_rt::STATS_CONTRIBUTORS] = c.stats_contributors;
            }
            reader.runtime_args.emplace_back(c.core, std::move(r));

            std::vector<uint32_t> w(E::writer_rt::SPREAD_BASE, 0u);
            w[E::writer_rt::NUM_BLOCKS] = c.num_blocks;
            w[E::writer_rt::FIRST_TILE_ROW] = c.first_tile_row;
            w[E::writer_rt::BLOCK_ROWS_TILES] = c.block_rows_tiles;
            w[E::writer_rt::BLOCK_COL_START] = c.block_col_start;
            w[E::writer_rt::INDEX_IN_GROUP] = c.index_in_group;
            w[E::writer_rt::ROOT_X] = static_cast<uint32_t>(root.x);
            w[E::writer_rt::ROOT_Y] = static_cast<uint32_t>(root.y);
            w[E::writer_rt::STAGGER_COL] = c.stagger_col;
            w[E::writer_rt::MOMENT_CHUNK_COLS] = c.moment_chunk_cols;
            w[E::writer_rt::NUM_SLOTS] = c.num_slots;
            w[E::writer_rt::LAST_SLOT_ROWS] = c.last_slot_rows;
            if (variant.is_root && plan.spread_peers > 0) {
                w.push_back(c.spread_peer_index);
                for (const CoreCoord& peer : c.spread_peer_roots) {
                    const CoreCoord noc_core = device->worker_core_from_logical_core(peer);
                    w.push_back(static_cast<uint32_t>(noc_core.x));
                    w.push_back(static_cast<uint32_t>(noc_core.y));
                }
            }
            writer.runtime_args.emplace_back(c.core, std::move(w));

            std::vector<uint32_t> k(E::compute_rt::COUNT, 0u);
            k[E::compute_rt::NUM_BLOCKS] = c.num_blocks;
            k[E::compute_rt::BLOCK_ROWS_TILES] = c.block_rows_tiles;
            k[E::compute_rt::MASKS_TAIL] = c.masks_tail;
            k[E::compute_rt::STAGGER_COL] = c.stagger_col;
            k[E::compute_rt::MOMENT_CHUNK_COLS] = c.moment_chunk_cols;
            k[E::compute_rt::LOAD_AHEAD_CHUNKS] = c.load_ahead_chunks;
            k[E::compute_rt::NUM_SLOTS] = c.num_slots;
            k[E::compute_rt::LAST_SLOT_ROWS] = c.last_slot_rows;
            compute.runtime_args.emplace_back(c.core, std::move(k));
        }

        kernels.push_back(std::move(reader));
        writer_indices.push_back(kernels.size());
        kernels.push_back(std::move(writer));
        kernels.push_back(std::move(compute));
    }

    // One multicast channel on the writers (the multicast NoC is the writer's): consecutive groups of
    // cores_per_sample cores in the plan's order, each group's root its fixed sender.
    std::vector<std::reference_wrapper<KernelDescriptor>> writers;
    writers.reserve(writer_indices.size());
    for (const size_t index : writer_indices) {
        writers.emplace_back(kernels[index]);
    }
    const ttnn::kernel_lib::host::Mcast mcast(
        *device,
        ttnn::kernel_lib::host::McastConfig{.noc = NOC::NOC_1},
        participating,
        plan.cores_per_sample,
        ttnn::kernel_lib::host::McastFixedSenderConfig{.sender_index = plan.mcast_sender_index},
        plan.mcast_row_major ? ttnn::kernel_lib::host::McastCoreOrder::RowMajor
                             : ttnn::kernel_lib::host::McastCoreOrder::ColumnMajor);
    mcast.attach(desc, E::MCAST_PREFIX, writers, E::sem::MCAST_BASE);
    desc.kernels.reserve(kernels.size());
    for (KernelDescriptor& kernel : kernels) {
        desc.kernels.push_back(std::move(kernel));
    }
    return desc;
}

}  // namespace

ProgramDescriptor AtenGroupNormProgramFactory::create_descriptor(
    const AtenGroupNormParams& attrs,
    const AtenGroupNormInputs& tensor_args,
    std::vector<std::optional<Tensor>>& outputs) {
    const detail::PlanInputs inputs = detail::plan_inputs(attrs, tensor_args);
    switch (inputs.path) {
        case ProgramPath::LANES: return lanes_descriptor(attrs, tensor_args, outputs, detail::solve_lanes(inputs));
        case ProgramPath::NCHW: return nchw_descriptor(attrs, tensor_args, outputs, detail::solve_nchw(inputs));
        case ProgramPath::ENGINE: return engine_descriptor(attrs, tensor_args, outputs, detail::solve_engine(inputs));
    }
    TT_THROW("aten_group_norm: unknown program path");
}

AtenGroupNormMeshWorkloadFactory::cached_mesh_workload_t AtenGroupNormMeshWorkloadFactory::create_mesh_workload(
    const AtenGroupNormParams& attrs,
    const ttnn::MeshCoordinateRangeSet& tensor_coords,
    const AtenGroupNormInputs& tensor_args,
    std::vector<std::optional<Tensor>>& outputs) {
    const ProgramPath path = detail::select_path(attrs, tensor_args.input);
    tt::tt_metal::distributed::MeshWorkload workload;
    std::unordered_map<ttnn::MeshCoordinateRange, shared_variables_t> shared_variables;
    for (const auto& range : tensor_coords.ranges()) {
        ProgramDescriptor desc = AtenGroupNormProgramFactory::create_descriptor(attrs, tensor_args, outputs);
        const size_t num_kernels = desc.kernels.size();
        Program program{desc};
        shared_variables_t sv;
        sv.path = path;
        // Kernel roles by index, in the args header's kernel order of the path.
        for (KernelHandle kernel = 0; kernel < num_kernels; ++kernel) {
            bool is_reader = false;
            bool is_writer = false;
            switch (path) {
                case ProgramPath::LANES:
                    is_reader = kernel == gn::lanes::kernel::READER;
                    is_writer = kernel == gn::lanes::kernel::WRITER;
                    break;
                case ProgramPath::NCHW:
                    if (kernel + 1 < num_kernels) {
                        is_reader = kernel % gn::nchw::kernel::PER_NOC_SET == gn::nchw::kernel::READER_IN_SET;
                        is_writer = kernel % gn::nchw::kernel::PER_NOC_SET == gn::nchw::kernel::WRITER_IN_SET;
                    }
                    break;
                case ProgramPath::ENGINE:
                    is_reader = kernel % gn::engine::kernel::PER_VARIANT == gn::engine::kernel::READER;
                    is_writer = kernel % gn::engine::kernel::PER_VARIANT == gn::engine::kernel::WRITER;
                    break;
            }
            if (is_reader) {
                sv.reader_common.emplace_back(GetCommonRuntimeArgs(program, kernel));
            } else if (is_writer) {
                sv.writer_common.emplace_back(GetCommonRuntimeArgs(program, kernel));
            }
        }
        workload.add_program(range, std::move(program));
        shared_variables.emplace(range, std::move(sv));
    }
    return cached_mesh_workload_t{std::move(workload), std::move(shared_variables)};
}

void AtenGroupNormMeshWorkloadFactory::override_runtime_arguments(
    cached_mesh_workload_t& cached_workload,
    const AtenGroupNormParams& /*attrs*/,
    const AtenGroupNormInputs& tensor_args,
    std::vector<std::optional<Tensor>>& outputs) {
    // The key pins every compile-time arg, CB and per-core argument (and the lanes stats core's coordinates in its
    // reader's common args); a hit rewrites only the common address slots, once per kernel, and nothing when the
    // addresses are those the last completed hit wrote.
    const auto address = [](const std::optional<Tensor>& t) -> uint32_t {
        return t.has_value() ? t->buffer()->address() : 0u;
    };
    const CommonArgValues values{
        .input_addr = tensor_args.input.buffer()->address(),
        .weight_addr = address(tensor_args.weight),
        .bias_addr = address(tensor_args.bias),
        .output_addr = address(outputs.at(output_index::OUT)),
        .mean_addr = address(outputs.at(output_index::MEAN)),
        .rstd_addr = address(outputs.at(output_index::RSTD)),
    };
    TT_FATAL(!cached_workload.shared_variables.empty(), "aten_group_norm: the cached workload holds no program");
    std::optional<CommonArgValues>& applied = cached_workload.shared_variables.begin()->second.applied;
    if (applied == values) {
        return;
    }
    applied.reset();  // before the first write: a throw part-way through leaves no stale match
    for (auto& entry : cached_workload.shared_variables) {
        shared_variables_t& sv = entry.second;
        switch (sv.path) {
            case ProgramPath::LANES:
                for (RuntimeArgsData& args : sv.reader_common) {
                    args[gn::lanes::reader_common::X_ADDR] = values.input_addr;
                    args[gn::lanes::reader_common::WEIGHT_ADDR] = values.weight_addr;
                    args[gn::lanes::reader_common::BIAS_ADDR] = values.bias_addr;
                }
                for (RuntimeArgsData& args : sv.writer_common) {
                    args[gn::lanes::writer_common::OUT_ADDR] = values.output_addr;
                    args[gn::lanes::writer_common::MEAN_ADDR] = values.mean_addr;
                    args[gn::lanes::writer_common::RSTD_ADDR] = values.rstd_addr;
                }
                break;
            case ProgramPath::NCHW:
                for (RuntimeArgsData& args : sv.reader_common) {
                    args[gn::nchw::reader_common::X_ADDR] = values.input_addr;
                    args[gn::nchw::reader_common::WEIGHT_ADDR] = values.weight_addr;
                    args[gn::nchw::reader_common::BIAS_ADDR] = values.bias_addr;
                    args[gn::nchw::reader_common::MEAN_ADDR] = values.mean_addr;
                    args[gn::nchw::reader_common::RSTD_ADDR] = values.rstd_addr;
                }
                for (RuntimeArgsData& args : sv.writer_common) {
                    args[gn::nchw::writer_common::OUT_ADDR] = values.output_addr;
                }
                break;
            case ProgramPath::ENGINE:
                for (RuntimeArgsData& args : sv.reader_common) {
                    args[gn::engine::reader_common::INPUT_ADDR] = values.input_addr;
                    args[gn::engine::reader_common::WEIGHT_ADDR] = values.weight_addr;
                    args[gn::engine::reader_common::BIAS_ADDR] = values.bias_addr;
                    args[gn::engine::reader_common::MEAN_ADDR] = values.mean_addr;
                    args[gn::engine::reader_common::RSTD_ADDR] = values.rstd_addr;
                }
                for (RuntimeArgsData& args : sv.writer_common) {
                    args[gn::engine::writer_common::OUTPUT_ADDR] = values.output_addr;
                }
                break;
        }
    }
    applied = values;  // after the last write: only a completed update is recorded
}

}  // namespace ttnn::operations::aten_group_norm
