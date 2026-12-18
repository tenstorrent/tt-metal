// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "layernorm_welford_program_factory.hpp"

#include <algorithm>
#include <bit>
#include <string>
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

namespace ttnn::prim::qsr {

using namespace tt::tt_metal;

namespace {
namespace CMAKE_UNIQUE_NAMESPACE {

// Metal 2.0 resource names (ProgramSpec scope). Kernels refer to these as tensor::<name>,
// dfb::<name> and args::<name>.
const TensorParamName INPUT{"input"};
const TensorParamName OUTPUT{"output"};
const TensorParamName GAMMA{"gamma"};
const TensorParamName BETA{"beta"};

// Kernel and DFB names of one work unit. The program has up to two (see the work split), each with its own
// thread plan, so each gets its own kernels and rings; `suffix` keeps their names apart.
struct UnitNames {
    explicit UnitNames(const std::string& suffix) :
        reader("reader" + suffix),
        compute("compute" + suffix),
        writer("writer" + suffix),
        in("in" + suffix),
        eps("eps" + suffix),
        gamma("gamma" + suffix),
        beta("beta" + suffix),
        ex("ex" + suffix),
        ex2("ex2" + suffix),
        ex2pe("ex2pe" + suffix),
        xmm("xmm" + suffix),
        tmp("tmp" + suffix),
        shift("shift" + suffix),
        sq("sq" + suffix),
        betat("betat" + suffix),
        pstat("pstat" + suffix),
        pall("pall" + suffix),
        out("out" + suffix) {}

    KernelSpecName reader;
    KernelSpecName compute;
    KernelSpecName writer;
    DFBSpecName in;     // reader -> compute, the row window
    DFBSpecName eps;    // reader -> compute, one bf16 column-scalar tile per NEO (explicit sync)
    DFBSpecName gamma;  // reader -> compute
    DFBSpecName beta;   // reader -> compute
    DFBSpecName ex;     // compute self-loop: mean column
    DFBSpecName ex2;    // compute self-loop: var column
    DFBSpecName ex2pe;  // compute self-loop: rstd column
    DFBSpecName xmm;    // compute self-loop: normalise / affine intermediate
    DFBSpecName tmp;    // compute self-loop: mean * rstd column, fused kernel only
    DFBSpecName shift;  // compute self-loop: mean * rstd as a whole tile, fused kernel only
    DFBSpecName sq;     // compute self-loop: rms_norm split-row, the packer-accumulated squared tiles of a row
    DFBSpecName betat;  // compute self-loop: beta as whole tiles for the whole kernel, fused kernel only
    DFBSpecName pstat;  // compute -> reader: each NEO's mean and var, split-row kernel only
    DFBSpecName pall;   // reader -> compute: every NEO's mean and var, read whole by every NEO, split-row only
    DFBSpecName out;    // compute -> writer
};

// Tile rows [row_start, row_start + rows) for one node.
struct NodeRows {
    CoreCoord core;
    uint32_t row_start = 0;
    uint32_t rows = 0;
};

constexpr const char* KERNEL_DIR = "ttnn/cpp/ttnn/operations/experimental/quasar/layernorm/device/kernels/";

// Thread plan: DM0 (DFB ISR) and DM1 (remapper) are reserved, leaving six DM harts; 4 readers + 2 writers
// use all six, and each of the 4 NEOs normalises one tile row at a time. Each writer hart drains 2 NEOs in
// rotation. The plan is an op attribute (ThreadPlan, see common/thread_plan.hpp); the host entry reads the
// TTNN_QSR_LAYERNORM_THREADS override.

}  // namespace CMAKE_UNIQUE_NAMESPACE
}  // namespace

ttnn::device_operation::ProgramArtifacts LayerNormWelfordProgramFactory::create_program_artifacts(
    const LayerNormParams& operation_attributes, const LayerNormInputs& tensor_args, Tensor& tensor_return_value) {
    using namespace CMAKE_UNIQUE_NAMESPACE;
    using namespace tt::constants;

    const Tensor& input = tensor_args.input;
    const Tensor& output = tensor_return_value;
    const auto& gamma = tensor_args.weight;
    const auto& beta = tensor_args.bias;
    auto* device = input.device();
    const ThreadPlan& threads = operation_attributes.threads;

    // ---- Geometry ----
    // W is the logical width (the kernel masks the ragged last tile and scales by 1/W); Wt comes from the
    // padded width.
    const uint32_t W_row = input.logical_shape()[-1];
    const uint32_t W_padded = input.padded_shape()[-1];
    const uint32_t Wt_row = W_padded / TILE_WIDTH;
    const uint32_t num_tile_rows = input.physical_volume() / W_padded / TILE_HEIGHT;
    const float eps = operation_attributes.eps;

    const bool fp32_dest_acc_en = ttnn::get_fp32_dest_acc_en(operation_attributes.compute_kernel_config);
    // Split-row mode: one tile row is dealt to all the NEOs of a node, NEO t taking tiles t, t + C, ..., so all
    // of a node's NEOs, reader harts and writer harts work on the same row. Each NEO then has Wt / C tiles of a
    // row, and "Wt" / "W" below and in the kernels mean that share. It needs equal shares (Wt a multiple of C,
    // no ragged last tile), one reader hart per NEO for the statistics relay, and 32-bit DST (the NEOs'
    // statistics are combined there), and its row-sized rings must fit L1. Otherwise a NEO takes whole rows
    // (see the work split).
    // ---- Formats ----
    const tt::DataFormat in_df = datatype_to_dataformat_converter(input.dtype());
    const tt::DataFormat out_df = datatype_to_dataformat_converter(output.dtype());
    const tt::DataFormat stats_df = fp32_dest_acc_en ? tt::DataFormat::Float32 : in_df;
    const tt::DataFormat eps_df = tt::DataFormat::Float16_b;  // generate_bcast_col_scalar writes bf16
    const auto& tile = input.tensor_spec().tile();
    auto tile_bytes = [&](tt::DataFormat df) { return tile.get_tile_size(df); };

    constexpr uint64_t l1_margin_bytes = 64 * 1024;
    const uint64_t l1_ceiling = device->lowest_occupied_compute_l1_address().value_or(device->l1_size_per_core());
    const uint64_t l1_base = device->allocator()->get_base_allocator_addr(HalMemType::L1);
    const uint64_t l1_budget = l1_ceiling > l1_base + l1_margin_bytes ? l1_ceiling - l1_base - l1_margin_bytes : 0;

    auto largest_divisor_up_to = [](uint32_t n, uint32_t cap) {
        for (uint32_t d = cap; d > 1; --d) {
            if (n % d == 0) {
                return d;
            }
        }
        return 1u;
    };

    // The fused kernels (layernorm_welford_fused.cpp, and layernorm_welford_split.cpp in split-row mode) need
    // dfb::xmm to hold a compute unit's share of a row when there is a gamma, and a ring of whole-tile beta of
    // the same size when there is a beta. `wt` is that share in tiles, on a node of C compute units.
    const tt::DataFormat betat_df = gamma.has_value() ? datatype_to_dataformat_converter(gamma->dtype()) : stats_df;
    auto ring_bytes_for = [&](uint32_t C, tt::DataFormat df, uint32_t capacity_per_thread) {
        return static_cast<uint64_t>(tile_bytes(df)) * capacity_per_thread * C;
    };
    // gamma / beta rings, streamed once per row
    auto affine_bytes_for = [&](uint32_t C, uint32_t window) {
        uint64_t bytes = 0;
        for (const auto& t : {gamma, beta}) {
            if (t.has_value()) {
                bytes += ring_bytes_for(C, datatype_to_dataformat_converter(t->dtype()), window);
            }
        }
        return bytes;
    };
    // Four one-tile statistics rings either way: ex, ex2pe, tmp and shift in the fused kernel; ex2pe, shift,
    // pstat and pall in the split-row kernel, which computes mean * rstd in DEST and exchanges one
    // statistics tile per compute unit.
    auto fused_fixed_bytes_for = [&](uint32_t C, uint32_t wt, uint32_t window) {
        return 4 * ring_bytes_for(C, stats_df, 1) + ring_bytes_for(C, out_df, window) +
               (gamma.has_value() ? ring_bytes_for(C, stats_df, wt) : 0) +
               (beta.has_value() ? ring_bytes_for(C, betat_df, wt) : 0);
    };
    auto fused_fits = [&](uint32_t C, uint32_t wt) {
        const uint32_t wt_batch = largest_divisor_up_to(wt, 4);
        return fused_fixed_bytes_for(C, wt, 2 * wt_batch) + affine_bytes_for(C, 2 * wt_batch) +
                   ring_bytes_for(C, in_df, 2 * wt_batch) <=
               l1_budget;
    };

    // The split-row kernel only exists in the fused form, so a row whose shares do not fit L1 is not split:
    // a compute unit then takes whole rows and the per-stage kernel's two-block window is available.
    const bool split = threads.compute >= 2 && threads.reader == threads.compute && Wt_row % threads.compute == 0 &&
                       W_row % TILE_WIDTH == 0 && fp32_dest_acc_en &&
                       fused_fits(threads.compute, Wt_row / threads.compute);
    const bool rms = operation_attributes.norm_type == ttnn::prim::LayerNormType::RMSNORM;
    const uint32_t Wt = split ? Wt_row / threads.compute : Wt_row;
    const uint32_t W = split ? W_row / threads.compute : W_row;

    // Streamed rings (out, and gamma / beta when they are not resident) have a window of 2 * batch tiles per NEO:
    // one half is the DM0 ISR credit batch in flight. The batch divides Wt, so a row's stream on every ring is a
    // whole number of batches and the end-of-kernel top-up in ~DataflowBuffer() is never needed. That matters
    // because the destructors drain the rings one at a time in reverse declaration order, and a partial tail on
    // one ring whose top-up is still pending can deadlock the drain of another ring the compute consumes
    // interleaved.
    const uint32_t batch = largest_divisor_up_to(Wt, 4);
    const uint32_t stream_window = 2 * batch;
    // Pass-2 block: DST tiles per acquire. The pass-2 stages keep only the block in DST (mean / rstd are
    // read from L1) and Quasar's SyncHalf DST holds 4 fp32 tiles (8 in 16-bit mode), so 4 is the cap in
    // both modes. A divisor of Wt, so every block is full, and a divisor of every window, so a pack batch
    // never straddles the end of its ring: the packer writes a batch linearly.
    const uint32_t block_size = batch;

    // ---- Work split over the compute grid ----
    // Every NEO normalises whole tile rows, and the NEOs of a node work in lock-step: the STRIDED rings hand
    // tiles to (and take them from) the NEOs of a hart's group in a fixed rotation, so all NEOs of a node must
    // have the same number of rows. Rows are therefore dealt in groups of C, one row per NEO: a node of the
    // main work unit gets a whole number of groups. The rows left over (fewer than C) go to extra nodes whose
    // plans have exactly as many NEOs as rows, each NEO fed by its own reader hart and drained by its own
    // writer hart. A kernel runs on 1, 2 or 4 threads, so the leftover is dealt in powers of two (3 rows = a
    // 2-NEO node and a 1-NEO node).
    const auto grid = device->compute_with_storage_grid_size();
    const std::vector<CoreCoord> grid_cores =
        corerange_to_cores(CoreRangeSet(CoreRange({0, 0}, {grid.x - 1, grid.y - 1})), std::nullopt, true);
    ThreadPlan main_plan = threads;
    if (!split && !fused_fits(main_plan.compute, Wt_row) && fused_fits(1, Wt_row)) {
        // A whole row per compute unit does not fit the fused kernel's rings on a node of this plan, but it
        // does with one compute unit per node: prefer that to the per-stage kernel's two-block window.
        main_plan = ThreadPlan{.reader = 1, .compute = 1, .writer = 1};
    }
    // Split-row mode: every NEO works on every row of its node, so a node takes any number of rows.
    const uint32_t rows_per_group = split ? 1 : main_plan.compute;
    uint32_t num_groups = num_tile_rows / rows_per_group;
    uint32_t leftover_rows = num_tile_rows % rows_per_group;
    const uint32_t num_leftover_nodes = static_cast<uint32_t>(std::popcount(leftover_rows));
    if (grid_cores.size() < num_leftover_nodes + (num_groups > 0 ? 1 : 0)) {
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
        const uint32_t rows = groups * (split ? 1 : main_plan.compute);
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

    // ---- ProgramSpec / ProgramRunArgs ----
    ProgramSpec spec;
    spec.name = rms ? "quasar_rmsnorm" : "quasar_layernorm_welford";
    ProgramRunArgs run_args;

    spec.tensor_parameters.push_back(TensorParameter{.unique_id = INPUT, .spec = input.tensor_spec()});
    spec.tensor_parameters.push_back(TensorParameter{.unique_id = OUTPUT, .spec = output.tensor_spec()});
    if (gamma.has_value()) {
        spec.tensor_parameters.push_back(TensorParameter{.unique_id = GAMMA, .spec = gamma->tensor_spec()});
    }
    if (beta.has_value()) {
        spec.tensor_parameters.push_back(TensorParameter{.unique_id = BETA, .spec = beta->tensor_spec()});
    }

    // One work unit: its kernels, rings and per-node runtime args.
    auto add_work_unit = [&](const std::string& suffix, const ThreadPlan& plan, const std::vector<NodeRows>& nodes) {
        const UnitNames names(suffix);
        const uint32_t R = plan.reader;
        const uint32_t C = plan.compute;
        const uint32_t Wr = plan.writer;

        // ---- L1 plan ----
        auto ring_bytes = [&](tt::DataFormat df, uint32_t capacity_per_thread) {
            return ring_bytes_for(C, df, capacity_per_thread);
        };
        const uint64_t affine_bytes = affine_bytes_for(C, stream_window);
        const uint64_t base_bytes =
            ring_bytes(eps_df, 1) + 3 * ring_bytes(stats_df, 1) + ring_bytes(out_df, stream_window);

        // Per-stage kernel (layernorm_welford.cpp): dfb::xmm, the pass-2 intermediate, holds a whole row when
        // L1 allows, so each pass-2 stage runs once over the row with one format reconfig / op init / pack_init.
        // Otherwise two blocks, and every block re-aims the unpacker and packer for each of its stages.
        const bool xmm_row =
            base_bytes + ring_bytes(stats_df, Wt) + affine_bytes + ring_bytes(in_df, 2 * batch) <= l1_budget;
        const uint32_t xmm_window = xmm_row ? Wt : 2 * block_size;

        // Fused kernels: used whenever their row-sized rings fit (see fused_fits).
        const uint64_t fused_fixed_bytes = fused_fixed_bytes_for(C, Wt, stream_window);
        const bool fused = fused_fits(C, Wt);
        // Rows this wide would take the per-stage kernel (layernorm_welford.cpp), which has no test for them.
        // Split-row mode was only chosen when the rings of the main plan fit, and its work units all use that plan.
        TT_FATAL(
            fused,
            "Quasar {}: a row of {} tiles is too wide: with this gamma / beta its row-sized rings do not "
            "fit L1 even with one compute unit per node",
            rms ? "rms_norm" : "layer_norm",
            Wt_row);
        const uint64_t fixed_bytes = fused ? fused_fixed_bytes : base_bytes + ring_bytes(stats_df, xmm_window);

        // dfb::in: the row's tiles that stay in the window between the two passes are not read from DRAM again,
        // so the tail is the largest L1 allows: the whole row when it fits. It is a divisor of Wt and a
        // multiple of the block, so the row stream on dfb::in (Wt + head) stays a whole number of credit batches
        // and the tail never wraps the ring. (The DM0 ISR releases tiles to the compute in batches of half the
        // window, so a larger tail also delays pass 1; measured, the resident row is within a few percent on
        // small calls and well ahead once many nodes are active.)
        uint32_t tail = batch;  // the streamed-ring batch: as small as the geometry allows
        for (uint32_t parts = 1; parts <= Wt / block_size; ++parts) {
            if ((Wt / block_size) % parts != 0) {
                continue;
            }
            const uint32_t candidate = Wt / parts;  // divisor of Wt, multiple of block_size, largest first
            if (fixed_bytes + affine_bytes + ring_bytes(in_df, 2 * candidate) <= l1_budget) {
                tail = candidate;
                break;
            }
        }
        // dfb::in window per NEO: the resident tail plus one credit batch of the same size in flight.
        const uint32_t cb_length = 2 * tail;
        TT_FATAL(
            Wt % tail == 0 && tail % block_size == 0 && stream_window % block_size == 0,
            "layer_norm: window / block geometry (Wt={}, tail={}, stream window={}, block={})",
            Wt,
            tail,
            stream_window,
            block_size);

        // DFBs. num_entries = per-thread capacity x NEOs: STRIDED rings slice into one sub-ring per consumer
        // NEO (stride C); compute self-loops are per-NEO intra rings.
        auto dfb = [&](const DFBSpecName& name, tt::DataFormat df, uint32_t capacity_per_thread) {
            return DataflowBufferSpec{
                .unique_id = name,
                .entry_size = tile_bytes(df),
                .num_entries = capacity_per_thread * C,
                .data_format_metadata = df,
                .tile_format_metadata = tile,
            };
        };
        spec.dataflow_buffers.push_back(dfb(names.in, in_df, cb_length));
        if (gamma.has_value()) {
            spec.dataflow_buffers.push_back(
                dfb(names.gamma, datatype_to_dataformat_converter(gamma->dtype()), stream_window));
        }
        if (beta.has_value()) {
            spec.dataflow_buffers.push_back(
                dfb(names.beta, datatype_to_dataformat_converter(beta->dtype()), stream_window));
        }
        if (!split && !rms) {
            spec.dataflow_buffers.push_back(dfb(names.ex, stats_df, 1));
        }
        spec.dataflow_buffers.push_back(dfb(names.ex2pe, stats_df, 1));
        spec.dataflow_buffers.push_back(dfb(names.out, out_df, stream_window));
        if (split) {
            if (rms) {
                // The packer accumulates the unit's squared tiles of a row into this one tile.
                spec.dataflow_buffers.push_back(dfb(names.sq, stats_df, 1));
            }
            // One tile per compute unit and row: its mean and variance, as two slots of the tile.
            spec.dataflow_buffers.push_back(dfb(names.pstat, stats_df, 1));
            spec.dataflow_buffers.push_back(dfb(names.pall, stats_df, 1));
        }
        if (fused) {
            if (!split && !rms) {
                spec.dataflow_buffers.push_back(dfb(names.tmp, stats_df, 1));
            }
            if (!rms) {
                spec.dataflow_buffers.push_back(dfb(names.shift, stats_df, 1));
            }
            if (gamma.has_value()) {
                spec.dataflow_buffers.push_back(dfb(names.xmm, stats_df, Wt));
            }
            if (beta.has_value()) {
                spec.dataflow_buffers.push_back(dfb(names.betat, betat_df, Wt));
            }
        } else {
            spec.dataflow_buffers.push_back(dfb(names.eps, eps_df, 1));
            spec.dataflow_buffers.push_back(dfb(names.ex2, stats_df, 1));
            spec.dataflow_buffers.push_back(dfb(names.xmm, stats_df, xmm_window));
        }

        KernelSpec::CompilerOptions::Defines affine_defines;
        if (gamma.has_value()) {
            affine_defines.emplace("FUSE_GAMMA", "1");
        }
        if (beta.has_value()) {
            affine_defines.emplace("FUSE_BETA", "1");
        }
        if (xmm_row || fused) {  // the fused kernel also consumes a row stage by stage
            affine_defines.emplace("XMM_ROW", "1");
        }
        if (fused) {
            affine_defines.emplace("FUSED", "1");
        }
        if (split) {
            affine_defines.emplace("SPLIT", "1");
        }
        // rms_norm: the kernels accumulate a sum of squares instead of Welford statistics and have no mean, so
        // none of them uses dfb::ex, and the fused and split-row kernels have no shift = mean * rstd either.
        if (rms) {
            affine_defines.emplace("RMSNORM", "1");
        }

        // Reader: implicit sync on the streamed rings; eps is RISC-filled and pushed explicitly.
        Group<TensorBinding> reader_tensors{TensorBinding{INPUT, "input"}};
        Group<DFBBinding> reader_dfbs{ProducerOf(names.in, "in")};
        if (!fused) {
            reader_dfbs.push_back(ProducerOf(names.eps, "eps"));
        }
        if (gamma.has_value()) {
            reader_tensors.push_back(TensorBinding{GAMMA, "gamma"});
            reader_dfbs.push_back(ProducerOf(names.gamma, "gamma"));
        }
        if (beta.has_value()) {
            reader_tensors.push_back(TensorBinding{BETA, "beta"});
            reader_dfbs.push_back(ProducerOf(names.beta, "beta"));
        }
        Group<DFBSpecName> explicit_sync_dfbs;
        if (!fused) {
            explicit_sync_dfbs.push_back(names.eps);
        }
        if (split) {
            reader_dfbs.push_back(ConsumerOf(names.pstat, "pstat"));
            reader_dfbs.push_back(ProducerOf(names.pall, "pall"));
            explicit_sync_dfbs.push_back(names.pstat);
            explicit_sync_dfbs.push_back(names.pall);
        }
        auto reader_hw = ttnn::create_reader_datamovement_config();
        reader_hw.config_2xx =
            DataMovementHardwareConfig::DataMovement2XXConfig{.disable_dfb_implicit_sync_for = explicit_sync_dfbs};
        KernelSpec reader{
            .unique_id = names.reader,
            .source = std::string(KERNEL_DIR) + "dataflow/reader_layernorm_welford.cpp",
            .num_threads = R,
            .compiler_options = {.defines = affine_defines},
            .dfb_bindings = reader_dfbs,
            .tensor_bindings = reader_tensors,
            .compile_time_args =
                {{"Wt", Wt},
                 {"cb_length", cb_length},
                 {"tail", tail},
                 {"block_size", block_size},
                 {"compute_threads", C},
                 {"stats_tile_bytes", tile_bytes(stats_df)}},
            .runtime_arg_schema = {.runtime_arg_names = {"row_start", "NCHt", "eps"}},
            .hw_config = reader_hw,
        };

        // Compute: C NEOs.
        Group<DFBBinding> compute_dfbs{
            ConsumerOf(names.in, "in"),
            ProducerOf(names.ex2pe, "ex2pe"),
            ConsumerOf(names.ex2pe, "ex2pe"),
            ProducerOf(names.out, "out"),
        };
        auto self_loop = [&](const DFBSpecName& name, const char* accessor) {
            compute_dfbs.push_back(ProducerOf(name, accessor));
            compute_dfbs.push_back(ConsumerOf(name, accessor));
        };
        if (split) {
            compute_dfbs.push_back(ProducerOf(names.pstat, "pstat"));
            compute_dfbs.push_back(AllConsumerOf(names.pall, "pall"));
            if (rms) {
                self_loop(names.sq, "sq");
            }
        } else if (!rms) {
            self_loop(names.ex, "ex");
        }
        if (fused) {
            if (!split && !rms) {
                self_loop(names.tmp, "tmp");
            }
            if (!rms) {
                self_loop(names.shift, "shift");
            }
            if (gamma.has_value()) {
                self_loop(names.xmm, "xmm");
            }
            if (beta.has_value()) {
                self_loop(names.betat, "betat");
            }
        } else {
            compute_dfbs.push_back(ConsumerOf(names.eps, "eps"));
            self_loop(names.ex2, "ex2");
            self_loop(names.xmm, "xmm");
        }
        if (gamma.has_value()) {
            compute_dfbs.push_back(ConsumerOf(names.gamma, "gamma"));
        }
        if (beta.has_value()) {
            compute_dfbs.push_back(ConsumerOf(names.beta, "beta"));
        }
        auto compute_hw = ttnn::to_compute_hardware_config(operation_attributes.compute_kernel_config);
        // fp32 self-loop rings with fp32 dest: ValidateProgramSpec wants an explicit unpack mode, and the FPU
        // bcast ops unpack to SRC. (Input and gamma / beta are pinned to BFLOAT16 by validate; fp32 input
        // would need an UnpackToSrc mode too, see tt-llk#1559.)
        if (stats_df == tt::DataFormat::Float32) {
            std::vector<DFBSpecName> fp32_rings{names.ex2pe};
            if (!split && !rms) {
                fp32_rings.push_back(names.ex);
            }
            if (fused) {
                if (!split && !rms) {
                    fp32_rings.push_back(names.tmp);
                }
                if (!rms) {
                    fp32_rings.push_back(names.shift);
                }
                if (gamma.has_value()) {
                    fp32_rings.push_back(names.xmm);
                }
                if (beta.has_value() && betat_df == tt::DataFormat::Float32) {
                    fp32_rings.push_back(names.betat);
                }
            } else {
                fp32_rings.push_back(names.ex2);
                fp32_rings.push_back(names.xmm);
            }
            if (split && rms) {
                fp32_rings.push_back(names.sq);
            }
            for (const auto& name : fp32_rings) {
                compute_hw.unpack_modes.emplace(name, UnpackMode::UnpackToSrc);
            }
            if (split) {
                // The units' statistics are only ever copied into DEST for the combine, never a bcast operand:
                // unpacked straight to DEST they keep all 32 bits (through SRC an fp32 tile travels as Tf32 and
                // loses mantissa bits before the combine).
                compute_hw.unpack_modes.emplace(names.pall, UnpackMode::UnpackToDest);
            }
        }
        KernelSpec compute{
            .unique_id = names.compute,
            .source = std::string(KERNEL_DIR) + (split   ? "compute/layernorm_welford_split.cpp"
                                                 : fused ? "compute/layernorm_welford_fused.cpp"
                                                         : "compute/layernorm_welford.cpp"),
            .num_threads = C,
            .compiler_options = {.defines = affine_defines},
            .dfb_bindings = compute_dfbs,
            .compile_time_args =
                {{"Wt", Wt},
                 {"W", W},
                 {"cb_length", cb_length},
                 {"tail", tail},
                 {"block_size", block_size},
                 {"compute_threads", C}},
            .runtime_arg_schema = {.runtime_arg_names = {"NCHt", "eps"}},
            .hw_config = compute_hw,
        };

        // Writer: hart w drains NEOs w, w+Wr, ... in rotation (STRIDED out ring, C producers / Wr consumers).
        KernelSpec writer{
            .unique_id = names.writer,
            .source = std::string(KERNEL_DIR) + "dataflow/writer_layernorm_welford.cpp",
            .num_threads = Wr,
            .compiler_options = {.defines = affine_defines},
            .dfb_bindings = {ConsumerOf(names.out, "out")},
            .tensor_bindings = {TensorBinding{OUTPUT, "output"}},
            .compile_time_args = {{"Wt", Wt}, {"tail", tail}, {"compute_threads", C}},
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
                reader_run_args.runtime_arg_values,
                node.core,
                {{"row_start", node.row_start}, {"NCHt", node.rows}, {"eps", std::bit_cast<uint32_t>(eps)}});
            AddRuntimeArgsForNode(
                compute_run_args.runtime_arg_values,
                node.core,
                {{"NCHt", node.rows}, {"eps", std::bit_cast<uint32_t>(eps)}});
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

    if (!main_nodes.empty()) {
        add_work_unit("", main_plan, main_nodes);
    }
    for (const auto& node : leftover_nodes) {
        add_work_unit(
            "_leftover" + std::to_string(node.rows),
            ThreadPlan{.reader = node.rows, .compute = node.rows, .writer = node.rows},
            {node});
    }

    run_args.tensor_args.emplace(INPUT, input.mesh_tensor());
    run_args.tensor_args.emplace(OUTPUT, output.mesh_tensor());
    if (gamma.has_value()) {
        run_args.tensor_args.emplace(GAMMA, gamma->mesh_tensor());
    }
    if (beta.has_value()) {
        run_args.tensor_args.emplace(BETA, beta->mesh_tensor());
    }

    return ttnn::device_operation::ProgramArtifacts{
        .spec = std::move(spec),
        .run_params = std::move(run_args),
    };
}

}  // namespace ttnn::prim::qsr
