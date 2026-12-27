// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "softmax_program_factory.hpp"

#include <algorithm>
#include <bit>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/utils/work_split.hpp>

#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/kernel_spec.hpp>
#include <tt-metalium/workload/specification/dataflow_buffer_spec.hpp>
#include <tt-metalium/workload/specification/tensor_parameter.hpp>
#include <tt-metalium/vocabulary/node_coord.hpp>

#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"
#include "ttnn/operations/core/program_cache_l1.hpp"

namespace ttnn::prim::qsr {

using namespace tt::tt_metal;

namespace {
namespace CMAKE_UNIQUE_NAMESPACE {

const TensorParamName INPUT{"input"};
const TensorParamName OUTPUT{"output"};

// Kernel and DFB names of one work unit. The program has up to three (see the work split), each with its own
// thread plan, so each gets its own kernels and rings; `suffix` keeps their names apart.
struct UnitNames {
    explicit UnitNames(const std::string& suffix) :
        reader("reader" + suffix),
        compute("compute" + suffix),
        writer("writer" + suffix),
        in("in" + suffix),
        scaler("scaler" + suffix),
        rowmax("rowmax" + suffix),
        exps("exps" + suffix),
        psum("psum" + suffix),
        rowsum("rowsum" + suffix),
        rsum("rsum" + suffix),
        out("out" + suffix),
        mask("mask" + suffix),
        inm("inm" + suffix) {}

    KernelSpecName reader;
    KernelSpecName compute;
    KernelSpecName writer;
    DFBSpecName in;      // reader -> compute, the row (streamed once per pass, or resident)
    DFBSpecName scaler;  // reader -> compute, one reduce-scaler tile per NEO (explicit sync)
    DFBSpecName rowmax;  // compute self-loop: per-row max, column 0
    DFBSpecName exps;    // compute self-loop: exp(x - max), a block (streamed kernel) or the row (staged kernel)
    DFBSpecName psum;    // compute self-loop: row-sum of one block, column 0 (streamed kernel only)
    DFBSpecName rowsum;  // compute self-loop: running row-sum, column 0 (streamed kernel only)
    DFBSpecName rsum;    // compute self-loop: 1 / row-sum, column 0
    DFBSpecName out;     // compute -> writer
    // Only when the softmax dim is not a multiple of the tile size:
    DFBSpecName mask;  // reader -> compute, one pad-mask tile per NEO (explicit sync): row 0, or column 0 over dim -2
    DFBSpecName inm;   // compute self-loop: the row's padded tile with the -inf mask added
};

// Rows [row_start, row_start + rows) for one node: tile rows, or tile columns over dim -2 (see the geometry).
struct NodeRows {
    CoreCoord core;
    uint32_t row_start = 0;
    uint32_t rows = 0;
};

constexpr const char* KERNEL_DIR = "ttnn/cpp/ttnn/operations/experimental/quasar/softmax/device/kernels/";

// Thread plan: DM0 (DFB ISR) and DM1 (remapper) are reserved, leaving six DM harts; 4 readers + 2 writers
// use all six, and each of the 4 NEOs takes one tile row at a time. Each writer hart drains 2 NEOs in
// rotation. The plan is an op attribute (ThreadPlan, see common/thread_plan.hpp); the host entry reads the
// TTNN_QSR_SOFTMAX_THREADS override.

// One work unit: the nodes that run one thread plan, and what their compute units keep resident.
struct UnitPlan {
    std::string suffix;
    ThreadPlan threads;
    std::vector<NodeRows> nodes;
    SoftmaxResident mode = SoftmaxResident::None;  // resolved: never Auto
};

// Everything the program is built from. It depends on the attributes, the input and, through the residency of
// each work unit, on the L1 that is free when it is made; so it is made once to key the program cache
// (SoftmaxProgramFactory::select_residency) and once more to build the program.
struct SoftmaxPlan {
    bool stable = true;
    bool dim_h = false;
    uint32_t Wt = 0;
    uint32_t Nt = 0;
    uint32_t num_pad = 0;
    bool mask_padded = false;
    bool math_approx_mode = false;
    bool fp32_dest_acc_en = false;
    bool fp32_sfpu_pre_exp = false;
    bool fp32_sfpu_post_exp = false;
    uint32_t stream_window = 0;
    uint32_t block_size = 0;
    tt::DataFormat in_df = tt::DataFormat::Invalid;
    tt::DataFormat out_df = tt::DataFormat::Invalid;
    tt::DataFormat acc_df = tt::DataFormat::Invalid;
    tt::DataFormat bulk_df = tt::DataFormat::Invalid;
    tt::DataFormat scaler_df = tt::DataFormat::Invalid;
    tt::DataFormat mask_df = tt::DataFormat::Invalid;
    Tile tile;
    std::vector<UnitPlan> units;

    uint32_t tile_bytes(tt::DataFormat df) const { return tile.get_tile_size(df); }
    // Per-compute-unit capacity of dfb::in and dfb::exps under a residency mode.
    uint32_t in_window_of(SoftmaxResident mode) const { return mode == SoftmaxResident::Row ? 2 * Nt : stream_window; }
    uint32_t exps_entries_of(SoftmaxResident mode) const { return mode == SoftmaxResident::None ? 2 * block_size : Nt; }
    // L1 bytes of the rings of one node running C compute units under a residency mode.
    uint64_t l1_bytes_of(SoftmaxResident mode, uint32_t C) const {
        auto ring_bytes = [&](tt::DataFormat df, uint32_t capacity_per_thread) {
            return static_cast<uint64_t>(tile_bytes(df)) * capacity_per_thread * C;
        };
        uint64_t bytes = ring_bytes(in_df, in_window_of(mode)) + ring_bytes(scaler_df, 1) + ring_bytes(bulk_df, 1) +
                         ring_bytes(bulk_df, exps_entries_of(mode)) + ring_bytes(acc_df, 2 + 2 + 1) +
                         ring_bytes(out_df, stream_window);
        if (mask_padded) {
            bytes += 2 * ring_bytes(mask_df, 1);
        }
        return bytes;
    }
};

SoftmaxPlan make_plan(const SoftmaxParams& operation_attributes, const Tensor& input) {
    using namespace tt::constants;

    auto* device = input.device();
    const ThreadPlan& threads = operation_attributes.threads;
    const bool stable = operation_attributes.numeric_stable;

    // ---- Geometry ----
    // The kernels work on "rows" of Nt tiles along the softmax dim: tile-rows over the last dim, tile-columns
    // over dim -2 (dim_h), where row u is column u % Wt of the u / Wt-th [Ht, Wt] matrix.
    const bool dim_h = operation_attributes.dim_h;
    const uint32_t W_padded = input.padded_shape()[-1];
    const uint32_t Wt = W_padded / TILE_WIDTH;
    uint32_t Nt = Wt;
    uint32_t num_tile_rows = input.physical_volume() / W_padded / TILE_HEIGHT;
    // Padded columns (rows over dim -2) in the last tile of each row (0 when that dim is tile-aligned). The kernels
    // add a -inf mask to that tile, so padding never wins the max and exp() turns it into 0.
    uint32_t num_pad = W_padded - input.logical_shape()[-1];
    if (dim_h) {
        const uint32_t H_padded = input.padded_shape()[-2];
        Nt = H_padded / TILE_HEIGHT;
        num_tile_rows = input.physical_volume() / (H_padded * W_padded) * Wt;
        num_pad = H_padded - input.logical_shape()[-2];
    }
    TT_FATAL(num_pad < TILE_WIDTH, "softmax: {} padded elements, expected fewer than one tile", num_pad);
    const bool mask_padded = num_pad > 0;
    const auto config_args =
        ttnn::get_compute_kernel_config_args(device->arch(), operation_attributes.compute_kernel_config);
    const bool math_approx_mode = std::get<1>(config_args);
    const bool config_fp32_dest_acc_en = std::get<2>(config_args);
    // A Float16_b running sum keeps 8 bits, so on a long row each block's sum is soon below half a step of the total
    // and is lost: with equal inputs the sum of 10000 exps stops at 8192. Past kMaxBf16SumTiles tiles the sum is kept
    // in Float32 (32-bit Dest and accumulators) whatever the compute config asks for. Measured on ttsim with
    // near-equal inputs, a bf16 sum is within about 1.5% at 64 tiles and about 2% off at 128.
    constexpr uint32_t kMaxBf16SumTiles = 64;
    const bool fp32_dest_acc_en = config_fp32_dest_acc_en || Nt > kMaxBf16SumTiles;

    // Streamed rings have a window of 2 * batch tiles per NEO, with batch a divisor of Nt: every ring's per-row
    // stream is then a whole number of DM0 ISR credit batches (half a window), so the ~DataflowBuffer drains
    // (reverse declaration order, at kernel exit) never wait on a partial batch the ISR will not complete.
    auto largest_divisor_up_to = [](uint32_t n, uint32_t cap) {
        for (uint32_t d = cap; d > 1; --d) {
            if (n % d == 0) {
                return d;
            }
        }
        return 1u;
    };
    const uint32_t batch = largest_divisor_up_to(Nt, 4);
    const uint32_t stream_window = 2 * batch;

    // ---- Formats ----
    // Same split as ttnn.softmax (softmax_program_factory_attention_optimized.cpp): the accumulators (row sum,
    // its reciprocal) follow fp32_dest_acc_en, because a 16-bit round trip of the running sum undoes what the
    // fp32 DEST earned. The bulk rings (exps, and the row max that is subtracted from the input) hold one
    // value per element and stay 16-bit under the defaulted compute config; a caller who passes a config with
    // fp32_dest_acc_en keeps them in Float32. Intermediates never use an MX format (the unpacker expands MX
    // to Float16_b, the packer converts back only for the MX output ring).
    const tt::DataFormat in_df = datatype_to_dataformat_converter(input.dtype());
    // The output keeps the input's dtype (compute_output_specs).
    const tt::DataFormat out_df = in_df;
    // A FLOAT32 input runs on the SFPU in an fp32 Dest (the FPU would read it through TF32 source registers), so
    // all of its rings are Float32. Without fast_and_approximate_mode the steps after exp stay on the SFPU too.
    const bool fp32_sfpu_pre_exp = in_df == tt::DataFormat::Float32;
    const bool fp32_sfpu_post_exp = fp32_sfpu_pre_exp && !operation_attributes.fast_and_approximate_mode;
    const tt::DataFormat acc_df = fp32_dest_acc_en ? tt::DataFormat::Float32 : tt::DataFormat::Float16_b;
    const tt::DataFormat bulk_df =
        (fp32_sfpu_pre_exp || (config_fp32_dest_acc_en && operation_attributes.has_explicit_compute_kernel_config))
            ? tt::DataFormat::Float32
            : tt::DataFormat::Float16_b;
    const tt::DataFormat scaler_df = tt::DataFormat::Float16_b;  // the reader fills a bf16 tile
    const tt::DataFormat mask_df = tt::DataFormat::Float16_b;    // likewise; the masked tile is packed at bf16
    const auto& tile = input.tensor_spec().tile();
    // Tiles per DST acquire in the exp / normalise blocks: Quasar's SyncHalf DST holds 4 fp32 tiles (8 in
    // 16-bit mode), so 4 is the cap in both modes; the FLOAT32 SFPU path keeps two of the four for the row
    // statistics. A divisor of Nt, so every block is full: a pack batch must never straddle the end of its ring
    // (the packer writes a batch linearly), and with full blocks every ring is entered on a block boundary.
    const uint32_t block_size = fp32_sfpu_pre_exp ? largest_divisor_up_to(Nt, 2) : batch;

    // ---- Work split over the compute grid ----
    // Every NEO takes whole rows, and the NEOs of a node work in lock-step: the STRIDED rings hand tiles
    // to (and take them from) the NEOs of a hart's group in a fixed rotation, so all NEOs of a node must have
    // the same number of rows. Rows are therefore dealt in groups of C, one row per NEO: a node of the main
    // work unit gets a whole number of groups. The rows left over (fewer than C) go to extra nodes whose plans
    // have exactly as many NEOs as rows, each NEO fed by its own reader hart and drained by its own writer
    // hart. A kernel runs on 1, 2 or 4 threads, so the leftover is dealt in powers of two (3 rows = a 2-NEO
    // node and a 1-NEO node). No NEO ever recomputes another's row.
    const auto grid = device->compute_with_storage_grid_size();
    const std::vector<CoreCoord> grid_cores =
        corerange_to_cores(CoreRangeSet(CoreRange({0, 0}, {grid.x - 1, grid.y - 1})), std::nullopt, true);
    ThreadPlan main_plan = threads;
    uint32_t num_groups = num_tile_rows / main_plan.compute;
    uint32_t leftover_rows = num_tile_rows % main_plan.compute;
    if (grid_cores.size() < static_cast<size_t>(std::popcount(leftover_rows)) + (num_groups > 0 ? 1 : 0)) {
        // Too few nodes for the leftover work units: one NEO per node takes every row instead.
        main_plan = ThreadPlan{.reader = 1, .compute = 1, .writer = 1};
        num_groups = num_tile_rows;
        leftover_rows = 0;
    }
    const uint32_t main_node_limit =
        static_cast<uint32_t>(grid_cores.size()) - static_cast<uint32_t>(std::popcount(leftover_rows));
    const uint32_t num_main_nodes = std::min(num_groups, main_node_limit);
    std::vector<NodeRows> main_nodes;
    uint32_t next_row = 0;
    uint32_t next_node = 0;
    for (uint32_t i = 0; i < num_main_nodes; ++i) {
        const uint32_t groups = num_groups / num_main_nodes + (i < num_groups % num_main_nodes ? 1 : 0);
        const uint32_t rows = groups * main_plan.compute;
        main_nodes.push_back({.core = grid_cores[next_node++], .row_start = next_row, .rows = rows});
        next_row += rows;
    }
    // (rows, node) of each leftover work unit, largest first.
    std::vector<NodeRows> leftover_nodes;
    for (uint32_t rows = std::bit_floor(leftover_rows); rows > 0; rows >>= 1) {
        if (leftover_rows & rows) {
            leftover_nodes.push_back({.core = grid_cores[next_node++], .row_start = next_row, .rows = rows});
            next_row += rows;
        }
    }

    SoftmaxPlan plan{
        .stable = stable,
        .dim_h = dim_h,
        .Wt = Wt,
        .Nt = Nt,
        .num_pad = num_pad,
        .mask_padded = mask_padded,
        .math_approx_mode = math_approx_mode,
        .fp32_dest_acc_en = fp32_dest_acc_en,
        .fp32_sfpu_pre_exp = fp32_sfpu_pre_exp,
        .fp32_sfpu_post_exp = fp32_sfpu_post_exp,
        .stream_window = stream_window,
        .block_size = block_size,
        .in_df = in_df,
        .out_df = out_df,
        .acc_df = acc_df,
        .bulk_df = bulk_df,
        .scaler_df = scaler_df,
        .mask_df = mask_df,
        .tile = tile,
    };

    // ---- L1 budget ----
    // The rings must end below the lowest live L1 tensor and inside the ordinary L1 bank: the occupancy query
    // does not see L1_SMALL, whose reserved region sits at the top of L1 whether or not it holds tensors
    // (operations/core/program_cache_l1.hpp caps the span at the bank's size). The margin is for the L1 users
    // that are not rings.
    constexpr uint64_t l1_margin_bytes = 64 * 1024;
    const uint64_t l1_available = ttnn::operations::core::available_program_l1_capacity(device);
    const uint64_t l1_budget = l1_available > l1_margin_bytes ? l1_available - l1_margin_bytes : 0;

    // NEOs at work in the whole program, each reading its own row (see the Auto rule below).
    constexpr uint32_t auto_row_min_neos = 32;
    const uint32_t active_neos = static_cast<uint32_t>(main_nodes.size()) * main_plan.compute + leftover_rows;

    // ---- L1 plan: what stays resident (SoftmaxResident) ----
    //   None  streamed kernel (softmax.cpp): small rings; the row is read once per pass (3 passes, 2 without
    //         numeric_stable) and exp() runs in two of them.
    //   Exps  staged kernel (softmax_staged.cpp): the row's exps stay in dfb::exps (Nt entries per NEO), so
    //         exp() runs once per tile; the row is read twice (max, exp), once without numeric_stable.
    //   Row   as Exps, and the input row stays in dfb::in between the max and the exp stage (window 2 * Nt
    //         per NEO: the row plus one DM0 ISR credit batch of the same size), so it is read once. The ISR
    //         releases tiles to the compute in batches of half the window, i.e. a whole row at a time.
    // A mode that does not fit the L1 budget falls back to the next smaller one.
    // The staged kernel covers the last dim on the FPU. Softmax over dim -2 (column reductions, row
    // broadcasts) and FLOAT32 input (every step on the SFPU) are only in the streamed kernel, so those calls
    // run it whatever residency is asked for.
    const bool staged_supported = !dim_h && !fp32_sfpu_pre_exp;
    auto resolve_mode = [&](uint32_t C) {
        // Auto: Row pays when DRAM is what binds, which is when many NEOs read at once: a second stream of
        // every row then costs its bytes at the part's DRAM rate. With few NEOs the reads are not the bound
        // and the row-sized credit batch only delays the max stage (measured on the timed simulator, 32-tile
        // rows: Exps ahead by 3% on 8 nodes, Row ahead by 9% on 12, 17% on 16, 25% on 32).
        SoftmaxResident mode = operation_attributes.resident;
        if (!staged_supported) {
            mode = SoftmaxResident::None;
        }
        if (mode == SoftmaxResident::Auto) {
            mode = active_neos > auto_row_min_neos ? SoftmaxResident::Row : SoftmaxResident::Exps;
        }
        if (mode == SoftmaxResident::Row && (!stable || plan.l1_bytes_of(mode, C) > l1_budget)) {
            mode = SoftmaxResident::Exps;  // without the max stage nothing needs the row twice
        }
        if (mode == SoftmaxResident::Exps && plan.l1_bytes_of(mode, C) > l1_budget) {
            mode = SoftmaxResident::None;
        }
        return mode;
    };

    if (!main_nodes.empty()) {
        plan.units.push_back(
            UnitPlan{.suffix = "", .threads = main_plan, .nodes = main_nodes, .mode = resolve_mode(main_plan.compute)});
    }
    for (const auto& node : leftover_nodes) {
        plan.units.push_back(UnitPlan{
            .suffix = "_leftover" + std::to_string(node.rows),
            .threads = ThreadPlan{.reader = node.rows, .compute = node.rows, .writer = node.rows},
            .nodes = {node},
            .mode = resolve_mode(node.rows)});
    }
    return plan;
}

}  // namespace CMAKE_UNIQUE_NAMESPACE
}  // namespace

std::vector<SoftmaxResident> SoftmaxProgramFactory::select_residency(
    const SoftmaxParams& operation_attributes, const SoftmaxInputs& tensor_args) {
    const auto plan = CMAKE_UNIQUE_NAMESPACE::make_plan(operation_attributes, tensor_args.input);
    std::vector<SoftmaxResident> modes;
    modes.reserve(plan.units.size());
    for (const auto& unit : plan.units) {
        modes.push_back(unit.mode);
    }
    return modes;
}

ttnn::device_operation::ProgramArtifacts SoftmaxProgramFactory::create_program_artifacts(
    const SoftmaxParams& operation_attributes, const SoftmaxInputs& tensor_args, Tensor& tensor_return_value) {
    using namespace CMAKE_UNIQUE_NAMESPACE;

    const Tensor& input = tensor_args.input;
    const Tensor& output = tensor_return_value;
    const SoftmaxPlan plan = make_plan(operation_attributes, input);
    const bool stable = plan.stable;
    const bool dim_h = plan.dim_h;
    const uint32_t Wt = plan.Wt;
    const uint32_t Nt = plan.Nt;
    const uint32_t num_pad = plan.num_pad;
    const bool mask_padded = plan.mask_padded;
    const bool math_approx_mode = plan.math_approx_mode;
    const bool fp32_dest_acc_en = plan.fp32_dest_acc_en;
    const bool fp32_sfpu_pre_exp = plan.fp32_sfpu_pre_exp;
    const bool fp32_sfpu_post_exp = plan.fp32_sfpu_post_exp;
    const uint32_t stream_window = plan.stream_window;
    const uint32_t block_size = plan.block_size;
    const tt::DataFormat in_df = plan.in_df;
    const tt::DataFormat out_df = plan.out_df;
    const tt::DataFormat acc_df = plan.acc_df;
    const tt::DataFormat bulk_df = plan.bulk_df;
    const tt::DataFormat scaler_df = plan.scaler_df;
    const tt::DataFormat mask_df = plan.mask_df;
    const auto& tile = plan.tile;
    auto tile_bytes = [&](tt::DataFormat df) { return plan.tile_bytes(df); };

    // ---- ProgramSpec / ProgramRunArgs ----
    ProgramSpec spec;
    spec.name = "quasar_softmax";
    ProgramRunArgs run_args;

    spec.tensor_parameters.push_back(TensorParameter{.unique_id = INPUT, .spec = input.tensor_spec()});
    spec.tensor_parameters.push_back(TensorParameter{.unique_id = OUTPUT, .spec = output.tensor_spec()});

    // One work unit: its kernels, rings and per-node runtime args.
    auto add_work_unit = [&](const UnitPlan& unit) {
        const std::string& suffix = unit.suffix;
        const std::vector<NodeRows>& nodes = unit.nodes;
        const SoftmaxResident mode = unit.mode;
        const UnitNames names(suffix);
        const uint32_t R = unit.threads.reader;
        const uint32_t C = unit.threads.compute;
        const uint32_t Wr = unit.threads.writer;

        const bool staged = mode != SoftmaxResident::None;
        const uint32_t in_window = plan.in_window_of(mode);
        // Times the reader streams a row: one per stage that consumes the input.
        const uint32_t passes = staged ? ((stable && mode != SoftmaxResident::Row) ? 2u : 1u) : (stable ? 3u : 2u);

        // DFBs. num_entries = per-thread capacity x NEOs: STRIDED rings slice into one sub-ring per consumer
        // NEO; compute self-loops are per-NEO intra rings.
        auto dfb = [&](const DFBSpecName& name, tt::DataFormat df, uint32_t capacity_per_thread) {
            return DataflowBufferSpec{
                .unique_id = name,
                .entry_size = tile_bytes(df),
                .num_entries = capacity_per_thread * C,
                .data_format_metadata = df,
                .tile_format_metadata = tile,
            };
        };
        // The streamed kernel binds dfb::rowmax whether or not it is used; the staged one only with the max.
        const bool has_rowmax = stable || !staged;
        spec.dataflow_buffers.push_back(dfb(names.in, in_df, in_window));
        spec.dataflow_buffers.push_back(dfb(names.scaler, scaler_df, 1));
        if (has_rowmax) {
            spec.dataflow_buffers.push_back(dfb(names.rowmax, bulk_df, 1));
        }
        spec.dataflow_buffers.push_back(dfb(names.exps, bulk_df, plan.exps_entries_of(mode)));
        if (!staged) {
            spec.dataflow_buffers.push_back(dfb(names.psum, acc_df, 2));
            spec.dataflow_buffers.push_back(dfb(names.rowsum, acc_df, 2));
        }
        spec.dataflow_buffers.push_back(dfb(names.rsum, acc_df, 1));
        spec.dataflow_buffers.push_back(dfb(names.out, out_df, stream_window));
        if (mask_padded) {
            // Both bf16: the reader fills the mask tile, and the masked input tile is packed back at bf16 (the
            // input is bf16, or MX, which the unpacker expands to bf16), so it unpacks like dfb::in. Validation
            // rejects FLOAT32 input with a padded softmax dim.
            spec.dataflow_buffers.push_back(dfb(names.mask, mask_df, 1));
            spec.dataflow_buffers.push_back(dfb(names.inm, mask_df, 1));
        }

        KernelSpec::CompilerOptions::Defines defines;
        if (dim_h) {
            defines.emplace("SOFTMAX_DIM_H", "1");
        }
        if (mask_padded) {
            // The reader streams each row's padded (last) tile first so the compute can mask it before a
            // pass's reduction starts; the writer stores the first output tile of each row at the last position.
            defines.emplace("MASK_PADDED_DATA", "1");
        }

        // Reader: implicit sync on dfb::in; the scaler and pad-mask tiles are RISC-filled and pushed explicitly.
        auto reader_hw = ttnn::create_reader_datamovement_config();
        Group<DFBSpecName> explicit_sync_dfbs{names.scaler};
        Group<DFBBinding> reader_dfbs{ProducerOf(names.in, "in"), ProducerOf(names.scaler, "scaler")};
        if (mask_padded) {
            explicit_sync_dfbs.push_back(names.mask);
            reader_dfbs.push_back(ProducerOf(names.mask, "mask"));
        }
        reader_hw.config_2xx =
            DataMovementHardwareConfig::DataMovement2XXConfig{.disable_dfb_implicit_sync_for = explicit_sync_dfbs};
        KernelSpec reader{
            .unique_id = names.reader,
            .source = std::string(KERNEL_DIR) + "dataflow/reader_softmax.cpp",
            .num_threads = R,
            .compiler_options = {.defines = defines},
            .dfb_bindings = reader_dfbs,
            .tensor_bindings = {TensorBinding{INPUT, "input"}},
            .compile_time_args =
                {{"Nt", Nt}, {"Wt", Wt}, {"compute_threads", C}, {"num_pad", num_pad}, {"passes", passes}},
            .runtime_arg_schema = {.runtime_arg_names = {"row_start", "NCHt"}},
            .hw_config = reader_hw,
        };

        // Compute: C NEOs. math_approx_mode selects the hardware exp table (always used with a 16-bit DEST).
        KernelSpec::CompilerOptions::Defines compute_defines = defines;
        compute_defines.emplace("EXP_APPROX", math_approx_mode ? "1" : "0");
        if (stable) {
            compute_defines.emplace("NUMERIC_STABLE", "1");
        }
        if (mode == SoftmaxResident::Row) {
            compute_defines.emplace("IN_RESIDENT", "1");
        }
        Group<DFBBinding> compute_dfbs{
            ConsumerOf(names.in, "in"),
            ConsumerOf(names.scaler, "scaler"),
            ProducerOf(names.exps, "exps"),
            ConsumerOf(names.exps, "exps"),
            ProducerOf(names.rsum, "rsum"),
            ConsumerOf(names.rsum, "rsum"),
            ProducerOf(names.out, "out"),
        };
        std::vector<std::pair<DFBSpecName, tt::DataFormat>> self_loops{{names.exps, bulk_df}, {names.rsum, acc_df}};
        if (has_rowmax) {
            compute_dfbs.push_back(ProducerOf(names.rowmax, "rowmax"));
            compute_dfbs.push_back(ConsumerOf(names.rowmax, "rowmax"));
            self_loops.emplace_back(names.rowmax, bulk_df);
        }
        if (!staged) {
            compute_dfbs.push_back(ProducerOf(names.psum, "psum"));
            compute_dfbs.push_back(ConsumerOf(names.psum, "psum"));
            self_loops.emplace_back(names.psum, acc_df);
            compute_dfbs.push_back(ProducerOf(names.rowsum, "rowsum"));
            compute_dfbs.push_back(ConsumerOf(names.rowsum, "rowsum"));
            self_loops.emplace_back(names.rowsum, acc_df);
        }
        if (mask_padded) {
            compute_dfbs.push_back(ConsumerOf(names.mask, "mask"));
            compute_dfbs.push_back(ProducerOf(names.inm, "inm"));
            compute_dfbs.push_back(ConsumerOf(names.inm, "inm"));
        }
        // to_compute_hardware_config carries math_fidelity, math_approx_mode, fp32_dest_acc_en and
        // dst_full_sync_en to the kernel build; a long row turns the 32-bit Dest on by itself (see
        // kMaxBf16SumTiles). Float32 rings need an explicit unpack mode, and the FPU ops unpack to SRC.
        auto compute_hw = ttnn::to_compute_hardware_config(operation_attributes.compute_kernel_config);
        compute_hw.enable_32_bit_dest = fp32_dest_acc_en;
        for (const auto& [name, df] : self_loops) {
            if (df == tt::DataFormat::Float32) {
                compute_hw.unpack_modes.emplace(name, UnpackMode::UnpackToSrc);
            }
        }
        if (!staged) {
            // The streamed kernel adds a Float32 running sum on the SFPU (SUM_ON_SFPU): through the TF32 source
            // registers the FPU add would cut it to a 10-bit mantissa on every block. rowsum and psum then unpack
            // to Dest.
            if (acc_df == tt::DataFormat::Float32) {
                compute_defines.emplace("SUM_ON_SFPU", "1");
                compute_hw.unpack_modes[names.psum] = UnpackMode::UnpackToDest;
                compute_hw.unpack_modes[names.rowsum] = UnpackMode::UnpackToDest;
            }
            if (fp32_sfpu_pre_exp) {
                compute_defines.emplace("FP32_SFPU_PRE_EXP", "1");
                if (fp32_sfpu_post_exp) {
                    compute_defines.emplace("FP32_SFPU_POST_EXP", "1");
                }
                // The FPU reads only exps and rsum, and only without FP32_SFPU_POST_EXP; everything else is
                // copied to Dest.
                compute_hw.unpack_modes[names.in] = UnpackMode::UnpackToDest;
                compute_hw.unpack_modes[names.rowmax] = UnpackMode::UnpackToDest;
                compute_hw.unpack_modes[names.exps] = UnpackMode::UnpackToSrc;
                compute_hw.unpack_modes[names.rsum] = fp32_sfpu_post_exp ? UnpackMode::UnpackToDest : UnpackMode::UnpackToSrc;
            }
        }
        KernelSpec compute{
            .unique_id = names.compute,
            .source = std::string(KERNEL_DIR) + (staged ? "compute/softmax_staged.cpp" : "compute/softmax.cpp"),
            .num_threads = C,
            .compiler_options = {.defines = compute_defines},
            .dfb_bindings = compute_dfbs,
            .compile_time_args =
                {{staged ? "Wt" : "Nt", Nt}, {"block_size", block_size}, {"compute_threads", C}},
            .runtime_arg_schema = {.runtime_arg_names = {"NCHt"}},
            .hw_config = compute_hw,
        };

        // Writer: hart w drains NEOs w, w+Wr, ... in rotation (STRIDED out ring, C producers / Wr consumers).
        KernelSpec writer{
            .unique_id = names.writer,
            .source = std::string(KERNEL_DIR) + "dataflow/writer_softmax.cpp",
            .num_threads = Wr,
            .compiler_options = {.defines = defines},
            .dfb_bindings = {ConsumerOf(names.out, "out")},
            .tensor_bindings = {TensorBinding{OUTPUT, "output"}},
            .compile_time_args = {{"Nt", Nt}, {"Wt", Wt}, {"compute_threads", C}},
            .runtime_arg_schema = {.runtime_arg_names = {"row_start", "NCHt"}},
            .hw_config = ttnn::create_writer_datamovement_config(),
        };

        std::vector<CoreCoord> cores;
        KernelRunArgs reader_run_args{.kernel = names.reader};
        KernelRunArgs compute_run_args{.kernel = names.compute};
        KernelRunArgs writer_run_args{.kernel = names.writer};
        for (const auto& node : nodes) {
            cores.push_back(node.core);
            AddRuntimeArgsForNode(
                reader_run_args.runtime_arg_values, node.core, {{"row_start", node.row_start}, {"NCHt", node.rows}});
            AddRuntimeArgsForNode(compute_run_args.runtime_arg_values, node.core, {{"NCHt", node.rows}});
            AddRuntimeArgsForNode(
                writer_run_args.runtime_arg_values, node.core, {{"row_start", node.row_start}, {"NCHt", node.rows}});
        }

        spec.kernels.push_back(std::move(reader));
        spec.kernels.push_back(std::move(compute));
        spec.kernels.push_back(std::move(writer));
        spec.work_units.push_back(WorkUnitSpec{
            .name = "wu" + suffix,
            .kernels = {names.reader, names.compute, names.writer},
            .target_nodes = CoreRangeSet(ttsl::Span<const CoreCoord>(cores)),
        });
        run_args.kernel_run_args.push_back(std::move(reader_run_args));
        run_args.kernel_run_args.push_back(std::move(compute_run_args));
        run_args.kernel_run_args.push_back(std::move(writer_run_args));
    };

    for (const auto& unit : plan.units) {
        add_work_unit(unit);
    }

    run_args.tensor_args.emplace(INPUT, input.mesh_tensor());
    run_args.tensor_args.emplace(OUTPUT, output.mesh_tensor());

    return ttnn::device_operation::ProgramArtifacts{
        .spec = std::move(spec),
        .run_params = std::move(run_args),
    };
}

}  // namespace ttnn::prim::qsr
