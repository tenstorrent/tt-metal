// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "softmax_program_factory.hpp"

#include <algorithm>
#include <string>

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

const KernelSpecName READER{"reader"};
const KernelSpecName COMPUTE{"compute"};
const KernelSpecName WRITER{"writer"};

const TensorParamName INPUT{"input"};
const TensorParamName OUTPUT{"output"};

const DFBSpecName IN{"in"};          // reader -> compute, the row streamed once per pass
const DFBSpecName SCALER{"scaler"};  // reader -> compute, one reduce-scaler tile per NEO (explicit sync)
const DFBSpecName ROWMAX{"rowmax"};  // compute self-loop: per-row max, column 0
const DFBSpecName EXPS{"exps"};      // compute self-loop: exp(x - max) block
const DFBSpecName PSUM{"psum"};      // compute self-loop: row-sum of one block, column 0
const DFBSpecName ROWSUM{"rowsum"};  // compute self-loop: running row-sum, column 0
const DFBSpecName RSUM{"rsum"};      // compute self-loop: 1 / row-sum, column 0
const DFBSpecName OUT{"out"};        // compute -> writer
// Only when the softmax dim is not a multiple of the tile size:
const DFBSpecName MASK{"mask"};  // reader -> compute, one pad-mask tile per NEO (explicit sync): row 0, or column 0
                                 // over dim -2
const DFBSpecName INM{"inm"};    // compute self-loop: the row's padded tile with the -inf mask added

constexpr const char* KERNEL_DIR = "ttnn/cpp/ttnn/operations/experimental/quasar/softmax/device/kernels/";

// Thread plan: DM0 (DFB ISR) and DM1 (remapper) are reserved, leaving six DM harts; 4 readers + 2 writers
// use all six, and the 4 NEOs each take a quarter of the rows. The reader streams every row two or three
// times (max pass, sum pass, normalise pass) while the writer stores it once, so the reader side gets the
// extra harts. Each writer hart drains 2 NEOs in rotation.
// The plan is an op attribute (ThreadPlan, see common/thread_plan.hpp); the host entry reads the
// TTNN_QSR_SOFTMAX_THREADS override.

}  // namespace CMAKE_UNIQUE_NAMESPACE
}  // namespace

ttnn::device_operation::ProgramArtifacts SoftmaxProgramFactory::create_program_artifacts(
    const SoftmaxParams& operation_attributes, const SoftmaxInputs& tensor_args, Tensor& tensor_return_value) {
    using namespace CMAKE_UNIQUE_NAMESPACE;
    using namespace tt::constants;

    const Tensor& input = tensor_args.input;
    const Tensor& output = tensor_return_value;
    auto* device = input.device();
    const ThreadPlan& threads = operation_attributes.threads;
    const uint32_t R = threads.reader;
    const uint32_t C = threads.compute;
    const uint32_t Wr = threads.writer;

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
    // A Float16_b running sum keeps 8 bits, so on a long row each block's sum is soon below half a step of the total
    // and is lost: with equal inputs the sum of 10000 exps stops at 8192. Past kMaxBf16SumTiles tiles the sum is kept
    // in Float32 (32-bit Dest and statistics) whatever the compute config asks for. Measured on ttsim with
    // near-equal inputs, a bf16 sum is within about 1.5% at 64 tiles and about 2% off at 128.
    constexpr uint32_t kMaxBf16SumTiles = 64;
    const bool fp32_dest_acc_en =
        ttnn::get_fp32_dest_acc_en(operation_attributes.compute_kernel_config) || Nt > kMaxBf16SumTiles;

    // Per-NEO window 2 * B with B a divisor of Nt: every ring's per-row stream (in: 2 or 3 x Nt, out: Nt)
    // is then a whole number of DM0 ISR credit batches, so the ~DataflowBuffer drains (reverse declaration
    // order, at kernel exit) never wait on a partial batch the ISR will not complete.
    auto largest_divisor_up_to = [](uint32_t n, uint32_t cap) {
        for (uint32_t d = cap; d > 1; --d) {
            if (n % d == 0) {
                return d;
            }
        }
        return 1u;
    };
    const uint32_t batch = largest_divisor_up_to(Nt, 4);
    const uint32_t cb_length = 2 * batch;
    // Tiles per DST acquire in the exp / normalise blocks (fp32 dest halves the register file). A divisor
    // of Nt, so every block is full: a pack batch must never straddle the end of its ring (the packer
    // writes a batch linearly), and with full blocks the 2 * block_size exps ring and the 2 * batch out
    // ring are always entered on a block boundary.
    const uint32_t block_size = largest_divisor_up_to(Nt, fp32_dest_acc_en ? 2u : 4u);

    // ---- Formats ----
    const tt::DataFormat in_df = datatype_to_dataformat_converter(input.dtype());
    const tt::DataFormat out_df = datatype_to_dataformat_converter(output.dtype());
    // Intermediates never use an MX format (the unpacker expands MX to Float16_b, the packer converts back
    // only for the MX output ring), so non-fp32 statistics rings are Float16_b. UNVERIFIED on device.
    const tt::DataFormat stats_df = fp32_dest_acc_en ? tt::DataFormat::Float32 : tt::DataFormat::Float16_b;
    const tt::DataFormat scaler_df = tt::DataFormat::Float16_b;  // the reader fills a bf16 tile
    const auto& tile = input.tensor_spec().tile();
    auto tile_bytes = [&](tt::DataFormat df) { return tile.get_tile_size(df); };

    // ---- Work split over the compute grid ----
    const auto grid = device->compute_with_storage_grid_size();
    const CoreRangeSet full_grid({CoreRange({0, 0}, {grid.x - 1, grid.y - 1})});
    const auto [num_cores, all_cores, core_group_1, core_group_2, rows_per_core_1, rows_per_core_2] =
        split_work_to_cores(full_grid, num_tile_rows, true);

    // ---- ProgramSpec ----
    ProgramSpec spec;
    spec.name = "quasar_softmax";

    spec.tensor_parameters.push_back(TensorParameter{.unique_id = INPUT, .spec = input.tensor_spec()});
    spec.tensor_parameters.push_back(TensorParameter{.unique_id = OUTPUT, .spec = output.tensor_spec()});

    // num_entries = per-thread capacity x NEOs: STRIDED rings slice into one sub-ring per consumer NEO;
    // compute self-loops are per-NEO intra rings.
    auto dfb = [&](const DFBSpecName& name, tt::DataFormat df, uint32_t capacity_per_thread) {
        return DataflowBufferSpec{
            .unique_id = name,
            .entry_size = tile_bytes(df),
            .num_entries = capacity_per_thread * C,
            .data_format_metadata = df,
            .tile_format_metadata = tile,
        };
    };
    spec.dataflow_buffers.push_back(dfb(IN, in_df, cb_length));
    spec.dataflow_buffers.push_back(dfb(SCALER, scaler_df, 1));
    spec.dataflow_buffers.push_back(dfb(ROWMAX, stats_df, 1));
    spec.dataflow_buffers.push_back(dfb(EXPS, stats_df, 2 * block_size));
    spec.dataflow_buffers.push_back(dfb(PSUM, stats_df, 2));
    spec.dataflow_buffers.push_back(dfb(ROWSUM, stats_df, 2));
    spec.dataflow_buffers.push_back(dfb(RSUM, stats_df, 1));
    spec.dataflow_buffers.push_back(dfb(OUT, out_df, cb_length));
    if (mask_padded) {
        // Both bf16: the reader fills the mask tile, and the masked input tile is packed back at bf16 (the
        // input is bf16, or MX, which the unpacker expands to bf16), so it unpacks like dfb::in. Validation
        // rejects FLOAT32 input with padded columns.
        spec.dataflow_buffers.push_back(dfb(MASK, tt::DataFormat::Float16_b, 1));
        spec.dataflow_buffers.push_back(dfb(INM, tt::DataFormat::Float16_b, 1));
    }

    KernelSpec::CompilerOptions::Defines defines;
    if (operation_attributes.numeric_stable) {
        defines.emplace("NUMERIC_STABLE", "1");
    }
    if (dim_h) {
        defines.emplace("SOFTMAX_DIM_H", "1");
    }
    if (mask_padded) {
        // The reader streams each row's padded (last) tile first so the compute can mask it before a pass's
        // reduction starts; the writer stores the first output tile of each row at the last position.
        defines.emplace("MASK_PADDED_DATA", "1");
    }

    // Reader: implicit sync on dfb::in; the scaler and pad-mask tiles are RISC-filled and pushed explicitly.
    auto reader_hw = ttnn::create_reader_datamovement_config();
    Group<DFBSpecName> explicit_sync_dfbs{SCALER};
    if (mask_padded) {
        explicit_sync_dfbs.push_back(MASK);
    }
    reader_hw.config_2xx =
        DataMovementHardwareConfig::DataMovement2XXConfig{.disable_dfb_implicit_sync_for = explicit_sync_dfbs};
    KernelSpec reader{
        .unique_id = READER,
        .source = std::string(KERNEL_DIR) + "dataflow/reader_softmax.cpp",
        .num_threads = R,
        .compiler_options = {.defines = defines},
        .dfb_bindings = {ProducerOf(IN, "in"), ProducerOf(SCALER, "scaler")},
        .tensor_bindings = {TensorBinding{INPUT, "input"}},
        .compile_time_args = {{"Nt", Nt}, {"Wt", Wt}, {"compute_threads", C}, {"num_pad", num_pad}},
        .runtime_arg_schema = {.runtime_arg_names = {"row_start", "NCHt"}},
        .hw_config = reader_hw,
    };

    // Compute: C NEOs. FP32 runs on the SFPU because the FPU reads FP32 through TF32 source registers.
    const bool fp32_sfpu_pre_exp = in_df == tt::DataFormat::Float32;
    const bool fp32_sfpu_post_exp = fp32_sfpu_pre_exp && !operation_attributes.fast_and_approximate_mode;
    auto compute_defines = defines;
    auto compute_hw = ttnn::to_compute_hardware_config(operation_attributes.compute_kernel_config);
    compute_hw.enable_32_bit_dest = fp32_dest_acc_en;
    if (stats_df == tt::DataFormat::Float32) {
        compute_defines.emplace("SUM_ON_SFPU", "1");
    }
    if (fp32_sfpu_pre_exp) {
        compute_defines.emplace("FP32_SFPU_PRE_EXP", "1");
        if (fp32_sfpu_post_exp) {
            compute_defines.emplace("FP32_SFPU_POST_EXP", "1");
        }
        // The FPU reads only exps and rsum, and only without FP32_SFPU_POST_EXP; everything else is copied to Dest.
        for (const auto& name : {IN, ROWMAX, ROWSUM, PSUM}) {
            compute_hw.unpack_modes.emplace(name, UnpackMode::UnpackToDest);
        }
        compute_hw.unpack_modes.emplace(EXPS, UnpackMode::UnpackToSrc);
        compute_hw.unpack_modes.emplace(RSUM, fp32_sfpu_post_exp ? UnpackMode::UnpackToDest : UnpackMode::UnpackToSrc);
    } else if (stats_df == tt::DataFormat::Float32) {
        // rowsum and psum unpack to Dest for the SFPU add (SUM_ON_SFPU); the FPU reads the rest through Src.
        for (const auto& name : {ROWMAX, EXPS, RSUM}) {
            compute_hw.unpack_modes.emplace(name, UnpackMode::UnpackToSrc);
        }
        for (const auto& name : {PSUM, ROWSUM}) {
            compute_hw.unpack_modes.emplace(name, UnpackMode::UnpackToDest);
        }
    }
    KernelSpec compute{
        .unique_id = COMPUTE,
        .source = std::string(KERNEL_DIR) + "compute/softmax.cpp",
        .num_threads = C,
        .compiler_options = {.defines = compute_defines},
        .dfb_bindings =
            {ConsumerOf(IN, "in"),
             ConsumerOf(SCALER, "scaler"),
             ProducerOf(ROWMAX, "rowmax"),
             ConsumerOf(ROWMAX, "rowmax"),
             ProducerOf(EXPS, "exps"),
             ConsumerOf(EXPS, "exps"),
             ProducerOf(PSUM, "psum"),
             ConsumerOf(PSUM, "psum"),
             ProducerOf(ROWSUM, "rowsum"),
             ConsumerOf(ROWSUM, "rowsum"),
             ProducerOf(RSUM, "rsum"),
             ConsumerOf(RSUM, "rsum"),
             ProducerOf(OUT, "out")},
        .compile_time_args = {{"Nt", Nt}, {"block_size", block_size}, {"compute_threads", C}},
        .runtime_arg_schema = {.runtime_arg_names = {"NCHt"}},
        .hw_config = compute_hw,
    };

    if (mask_padded) {
        reader.dfb_bindings.push_back(ProducerOf(MASK, "mask"));
        compute.dfb_bindings.push_back(ConsumerOf(MASK, "mask"));
        compute.dfb_bindings.push_back(ProducerOf(INM, "inm"));
        compute.dfb_bindings.push_back(ConsumerOf(INM, "inm"));
    }

    KernelSpec::CompilerOptions::Defines writer_defines;  // NUMERIC_STABLE does not change the writer
    if (dim_h) {
        writer_defines.emplace("SOFTMAX_DIM_H", "1");
    }
    if (mask_padded) {
        writer_defines.emplace("MASK_PADDED_DATA", "1");
    }
    // Writer: hart w drains NEOs w, w+Wr, ... in rotation (STRIDED out ring, C producers / Wr consumers).
    KernelSpec writer{
        .unique_id = WRITER,
        .source = std::string(KERNEL_DIR) + "dataflow/writer_softmax.cpp",
        .num_threads = Wr,
        .compiler_options = {.defines = writer_defines},
        .dfb_bindings = {ConsumerOf(OUT, "out")},
        .tensor_bindings = {TensorBinding{OUTPUT, "output"}},
        .compile_time_args = {{"Nt", Nt}, {"Wt", Wt}, {"compute_threads", C}},
        .runtime_arg_schema = {.runtime_arg_names = {"row_start", "NCHt"}},
        .hw_config = ttnn::create_writer_datamovement_config(),
    };

    spec.kernels = {reader, compute, writer};
    spec.work_units.push_back(WorkUnitSpec{
        .name = "wu",
        .kernels = {READER, COMPUTE, WRITER},
        .target_nodes = all_cores,
    });

    // ---- ProgramRunArgs ----
    ProgramRunArgs run_args;
    KernelRunArgs reader_run_args{.kernel = READER};
    KernelRunArgs compute_run_args{.kernel = COMPUTE};
    KernelRunArgs writer_run_args{.kernel = WRITER};

    uint32_t curr_row = 0;
    for (const auto& core : corerange_to_cores(all_cores, std::nullopt, true)) {
        uint32_t rows = 0;
        if (core_group_1.contains(core)) {
            rows = rows_per_core_1;
        } else if (core_group_2.contains(core)) {
            rows = rows_per_core_2;
        } else {
            TT_THROW("softmax: core ({}, {}) is not in either work group", core.x, core.y);
        }
        AddRuntimeArgsForNode(reader_run_args.runtime_arg_values, core, {{"row_start", curr_row}, {"NCHt", rows}});
        AddRuntimeArgsForNode(compute_run_args.runtime_arg_values, core, {{"NCHt", rows}});
        AddRuntimeArgsForNode(writer_run_args.runtime_arg_values, core, {{"row_start", curr_row}, {"NCHt", rows}});
        curr_row += rows;
    }
    run_args.kernel_run_args = {std::move(reader_run_args), std::move(compute_run_args), std::move(writer_run_args)};
    run_args.tensor_args.emplace(INPUT, input.mesh_tensor());
    run_args.tensor_args.emplace(OUTPUT, output.mesh_tensor());

    return ttnn::device_operation::ProgramArtifacts{
        .spec = std::move(spec),
        .run_params = std::move(run_args),
    };
}

}  // namespace ttnn::prim::qsr
