// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "sharded_rmsnorm_program_factory.hpp"

#include <bit>
#include <vector>

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>
#include <tt-metalium/utils/work_split.hpp>

namespace ttnn::operations::experimental::deepseek::sharded_rmsnorm {

namespace {

constexpr uint32_t kCbX = tt::CBIndex::c_0;
constexpr uint32_t kCbGamma = tt::CBIndex::c_1;
constexpr uint32_t kCbLocalStat = tt::CBIndex::c_2;
constexpr uint32_t kCbGather = tt::CBIndex::c_3;
constexpr uint32_t kCbScaleSrc = tt::CBIndex::c_4;
constexpr uint32_t kCbScale = tt::CBIndex::c_5;
constexpr uint32_t kCbOut = tt::CBIndex::c_6;
constexpr uint32_t kCbGammaRaw = tt::CBIndex::c_7;
constexpr uint32_t kCbIn = tt::CBIndex::c_8;
constexpr uint32_t kCbTileOut = tt::CBIndex::c_9;
// the row-block mode's fused residual add (c_10 is its ones tile)
constexpr uint32_t kCbRowRes = tt::CBIndex::c_11;  // the residual shard (aliased)
constexpr uint32_t kCbRowH = tt::CBIndex::c_12;    // x + residual, what is normed
constexpr uint32_t kCbRowHw = tt::CBIndex::c_13;   // x + residual, stored back into x by the writer

constexpr char kReaderKernelPath[] =
    "ttnn/cpp/ttnn/operations/experimental/deepseek/sharded_rmsnorm/device/kernels/dataflow/"
    "reader_sharded_rmsnorm.cpp";
constexpr char kWriterKernelPath[] =
    "ttnn/cpp/ttnn/operations/experimental/deepseek/sharded_rmsnorm/device/kernels/dataflow/"
    "writer_sharded_rmsnorm.cpp";
constexpr char kComputeKernelPath[] =
    "ttnn/cpp/ttnn/operations/experimental/deepseek/sharded_rmsnorm/device/kernels/compute/"
    "compute_sharded_rmsnorm.cpp";

constexpr uint32_t kCbOnes = tt::CBIndex::c_10;

constexpr char kRowsReaderKernelPath[] =
    "ttnn/cpp/ttnn/operations/experimental/deepseek/sharded_rmsnorm/device/kernels/dataflow/"
    "reader_sharded_rmsnorm_rows.cpp";
constexpr char kRowsWriterKernelPath[] =
    "ttnn/cpp/ttnn/operations/experimental/deepseek/sharded_rmsnorm/device/kernels/dataflow/"
    "writer_sharded_rmsnorm_rows.cpp";
constexpr char kRowsComputeKernelPath[] =
    "ttnn/cpp/ttnn/operations/experimental/deepseek/sharded_rmsnorm/device/kernels/compute/"
    "compute_sharded_rmsnorm_rows.cpp";

// Several rows in (h x 32) tiles. Each core accumulates sum_t x_t * x_t elementwise into one (h x 32) fp32
// tile (row j keeps row j's partial sums per column), the hub sums the cores' tiles and the 32 columns of each
// row at once as sum_c E_c @ ones[32, 32] (every column of row j then holds row j's sum(x^2)), takes
// rsqrt(sum / D + eps) on that tile and multicasts it back: each core then scales its tiles by it elementwise
// (a per-row scale) and by gamma (replicated in every row).
ShardedRmsNormProgramFactory::cached_program_t create_rows(
    const ShardedRmsNormParams& operation_attributes,
    const ShardedRmsNormInputs& tensor_args,
    ShardedRmsNormTensorReturn& output) {
    using namespace tt;
    using namespace tt::tt_metal;

    const auto& input = tensor_args.input_tensor;
    const auto& weight = tensor_args.weight;
    const uint32_t h = row_block_height(input);
    const auto& in_shard = input.shard_spec().value();
    const CoreRangeSet& all_cores = in_shard.grid;
    std::vector<CoreCoord> cores = corerange_to_cores(all_cores, std::nullopt, /*row_wise=*/true);
    const uint32_t num_cores = static_cast<uint32_t>(cores.size());
    const uint32_t w_tiles = in_shard.shape[1] / constants::TILE_WIDTH;
    const uint32_t d = static_cast<uint32_t>(input.logical_shape()[3]);
    const bool output_is_sharded = output.memory_config().memory_layout() == TensorMemoryLayout::WIDTH_SHARDED;
    // ROW_MAJOR output: each core un-tiles its (h x 32) tiles into its columns of every row.
    const bool output_is_rm = output.layout() == Layout::ROW_MAJOR;
    const uint32_t out_rows = static_cast<uint32_t>(input.logical_shape()[2]);
    const bool gamma_replicated = weight.tensor_spec().tile().get_height() == h;

    IDevice* device = input.device();
    Program program = CreateProgram();

    const DataFormat bf16 = DataFormat::Float16_b;
    const DataFormat fp32 = DataFormat::Float32;
    const tt::tt_metal::Tile block_tile({h, constants::TILE_WIDTH});
    const tt::tt_metal::Tile row_tile({1, constants::TILE_WIDTH});
    const tt::tt_metal::Tile full_tile({constants::TILE_HEIGHT, constants::TILE_WIDTH});
    const uint32_t block_bytes = block_tile.get_tile_size(bf16);
    const uint32_t stat_bytes = block_tile.get_tile_size(fp32);

    auto make_cb =
        [&](uint32_t idx, uint32_t num_pages, DataFormat df, const tt::tt_metal::Tile& tile, const Buffer* buffer) {
            const uint32_t page_bytes = tile.get_tile_size(df);
            auto cfg = CircularBufferConfig(num_pages * page_bytes, {{idx, df}})
                           .set_page_size(idx, page_bytes)
                           .set_tile_dims(idx, tile);
            if (buffer != nullptr) {
                cfg.set_globally_allocated_address(*buffer);
            }
            return CreateCircularBuffer(program, all_cores, cfg);
        };

    const CBHandle cb_x_handle = make_cb(kCbX, w_tiles, bf16, block_tile, input.buffer());
    const bool has_residual = tensor_args.residual.has_value();
    CBHandle cb_res_handle = 0;
    if (has_residual) {
        cb_res_handle = make_cb(kCbRowRes, w_tiles, bf16, block_tile, tensor_args.residual->buffer());
        make_cb(kCbRowH, w_tiles, bf16, block_tile, nullptr);
        make_cb(kCbRowHw, w_tiles, bf16, block_tile, nullptr);
    }
    make_cb(kCbGamma, w_tiles, bf16, block_tile, nullptr);
    if (!gamma_replicated) {
        make_cb(kCbGammaRaw, 2 * w_tiles, bf16, row_tile, nullptr);
    }
    make_cb(kCbLocalStat, 1, fp32, block_tile, nullptr);
    make_cb(kCbGather, num_cores, fp32, block_tile, nullptr);
    make_cb(kCbScaleSrc, 1, fp32, block_tile, nullptr);
    make_cb(kCbScale, 1, fp32, block_tile, nullptr);
    make_cb(kCbOnes, 1, bf16, full_tile, nullptr);
    const CBHandle cb_out_handle =
        make_cb(kCbOut, w_tiles, bf16, block_tile, output_is_sharded ? output.buffer() : nullptr);
    if (output_is_rm) {
        // The core's columns of each row, staged contiguously: h rows of w_tiles * 32 values.
        const uint32_t row_bytes = w_tiles * constants::TILE_WIDTH * 2;
        CreateCircularBuffer(
            program,
            all_cores,
            CircularBufferConfig(h * row_bytes, {{kCbTileOut, bf16}}).set_page_size(kCbTileOut, row_bytes));
    }

    const uint32_t arrive_sem_id = CreateSemaphore(program, all_cores, 0);
    const uint32_t ready_sem_id = CreateSemaphore(program, all_cores, 0);

    const CoreCoord hub_phys = device->worker_core_from_logical_core(cores[0]);
    const bool is_rect = all_cores.ranges().size() == 1;
    CoreCoord mcast_start_phys{0, 0};
    CoreCoord mcast_end_phys{0, 0};
    if (is_rect && num_cores > 1) {
        const auto& r = all_cores.ranges()[0];
        mcast_start_phys = device->worker_core_from_logical_core(r.start_coord);
        mcast_end_phys = device->worker_core_from_logical_core(r.end_coord);
    }

    std::vector<uint32_t> reader_ct_args = {
        kCbX,
        kCbGamma,
        kCbGammaRaw,
        kCbOnes,
        w_tiles,
        h,
        gamma_replicated ? 1u : 0u,
        has_residual ? 1u : 0u,
        kCbRowRes,
    };
    TensorAccessorArgs(weight.buffer()).append_to(reader_ct_args);

    std::vector<uint32_t> writer_ct_args = {
        kCbLocalStat,
        kCbGather,
        kCbScaleSrc,
        kCbScale,
        kCbOut,
        w_tiles,
        num_cores,
        stat_bytes,
        block_bytes,
        arrive_sem_id,
        ready_sem_id,
        static_cast<uint32_t>(hub_phys.x),
        static_cast<uint32_t>(hub_phys.y),
        is_rect ? 1u : 0u,
        static_cast<uint32_t>(mcast_start_phys.x),
        static_cast<uint32_t>(mcast_start_phys.y),
        static_cast<uint32_t>(mcast_end_phys.x),
        static_cast<uint32_t>(mcast_end_phys.y),
        output_is_sharded ? 1u : 0u,
        output_is_rm ? 1u : 0u,
        h,
        out_rows,
        kCbTileOut,
        has_residual ? 1u : 0u,
        kCbRowHw,
        kCbX,
    };
    TensorAccessorArgs(output_is_sharded ? static_cast<const Buffer*>(nullptr) : output.buffer())
        .append_to(writer_ct_args);

    const uint32_t inv_d_bits = std::bit_cast<uint32_t>(1.0f / static_cast<float>(d));
    const uint32_t eps_bits = std::bit_cast<uint32_t>(operation_attributes.epsilon);
    const std::vector<uint32_t> compute_ct_args = {
        kCbX,
        kCbGamma,
        kCbLocalStat,
        kCbGather,
        kCbOnes,
        kCbScaleSrc,
        kCbScale,
        kCbOut,
        w_tiles,
        num_cores,
        inv_d_bits,
        eps_bits,
        has_residual ? 1u : 0u,
        kCbRowRes,
        kCbRowH,
        kCbRowHw,
    };

    const KernelHandle reader_kernel_id =
        CreateKernel(program, kRowsReaderKernelPath, all_cores, ReaderDataMovementConfig(reader_ct_args));
    const KernelHandle writer_kernel_id =
        CreateKernel(program, kRowsWriterKernelPath, all_cores, WriterDataMovementConfig(writer_ct_args));
    const KernelHandle compute_kernel_id = CreateKernel(
        program,
        kRowsComputeKernelPath,
        all_cores,
        ComputeConfig{
            .math_fidelity = MathFidelity::HiFi4,
            .fp32_dest_acc_en = true,
            .dst_full_sync_en = false,
            .math_approx_mode = false,
            .compile_args = compute_ct_args,
        });

    const uint32_t weight_addr = weight.buffer()->address();
    const uint32_t out_addr = output.buffer()->address();
    for (uint32_t i = 0; i < num_cores; ++i) {
        const auto& core = cores[i];
        SetRuntimeArgs(program, reader_kernel_id, core, {weight_addr, i});
        SetRuntimeArgs(program, compute_kernel_id, core, {i == 0 ? 1u : 0u});
        std::vector<uint32_t> writer_rt_args = {out_addr, i};
        if (i == 0 && !is_rect && num_cores > 1) {
            for (uint32_t j = 1; j < num_cores; ++j) {
                const auto phys = device->worker_core_from_logical_core(cores[j]);
                writer_rt_args.push_back(static_cast<uint32_t>(phys.x));
                writer_rt_args.push_back(static_cast<uint32_t>(phys.y));
            }
        }
        SetRuntimeArgs(program, writer_kernel_id, core, writer_rt_args);
    }

    // The block's input and sharded output CBs alias their buffers the way the ROW_MAJOR path's do, so
    // override_runtime_arguments' ROW_MAJOR branches rebind them.
    return ShardedRmsNormProgramFactory::cached_program_t{
        std::move(program),
        {.reader_kernel_id = reader_kernel_id,
         .writer_kernel_id = writer_kernel_id,
         .cb_in = 0,
         .cb_x = cb_x_handle,
         .cb_out = cb_out_handle,
         .cb_tile_out = 0,
         .input_is_rm = true,
         .output_is_sharded = output_is_sharded,
         .output_is_rm = true,
         .cores = std::move(cores),
         .cb_res = cb_res_handle,
         .has_residual = has_residual}};
}

}  // namespace

constexpr uint32_t kCbXt = tt::CBIndex::c_11;
constexpr uint32_t kCbRes = tt::CBIndex::c_12;  // the residual row (aliases its shard)
constexpr uint32_t kCbRt = tt::CBIndex::c_13;   // the residual row in 32x32 tiles
constexpr uint32_t kCbH = tt::CBIndex::c_14;    // x + residual, for the norm
constexpr uint32_t kCbHw = tt::CBIndex::c_15;   // x + residual, for the writer to store back into x

constexpr char kWhReaderKernelPath[] =
    "ttnn/cpp/ttnn/operations/experimental/deepseek/sharded_rmsnorm/device/kernels/dataflow/"
    "reader_sharded_rmsnorm_wh.cpp";
constexpr char kWhWriterKernelPath[] =
    "ttnn/cpp/ttnn/operations/experimental/deepseek/sharded_rmsnorm/device/kernels/dataflow/"
    "writer_sharded_rmsnorm_wh.cpp";
constexpr char kWhComputeKernelPath[] =
    "ttnn/cpp/ttnn/operations/experimental/deepseek/sharded_rmsnorm/device/kernels/compute/"
    "compute_sharded_rmsnorm_wh.cpp";

// Wormhole, one row: the Blackhole program's data movement (hub gather of per-core sum(x^2), scale multicast)
// with the row in row 0 of 32x32 tiles and standard compute (see compute_sharded_rmsnorm_wh.cpp).
ShardedRmsNormProgramFactory::cached_program_t create_wh(
    const ShardedRmsNormParams& operation_attributes,
    const ShardedRmsNormInputs& tensor_args,
    ShardedRmsNormTensorReturn& output) {
    using namespace tt;
    using namespace tt::tt_metal;

    const auto& input = tensor_args.input_tensor;
    const auto& weight = tensor_args.weight;
    const auto& in_shard = input.shard_spec().value();
    const CoreRangeSet& all_cores = in_shard.grid;
    std::vector<CoreCoord> cores = corerange_to_cores(all_cores, std::nullopt, /*row_wise=*/true);
    const uint32_t num_cores = static_cast<uint32_t>(cores.size());
    const uint32_t w_tiles = in_shard.shape[1] / constants::TILE_WIDTH;
    const uint32_t d = static_cast<uint32_t>(input.logical_shape()[3]);
    const bool input_is_rm = input.layout() == Layout::ROW_MAJOR;
    const bool output_is_rm = operation_attributes.output_layout == Layout::ROW_MAJOR;
    const bool output_is_sharded = output.memory_config().memory_layout() == TensorMemoryLayout::WIDTH_SHARDED;
    const bool has_residual = tensor_args.residual.has_value();

    IDevice* device = input.device();
    Program program = CreateProgram();

    const DataFormat bf16 = DataFormat::Float16_b;
    const DataFormat fp32 = DataFormat::Float32;
    const tt::tt_metal::Tile full_tile({constants::TILE_HEIGHT, constants::TILE_WIDTH});
    const uint32_t row_bytes = constants::TILE_WIDTH * 2;  // one 32-wide slice of the row, bf16
    const uint32_t tile_bytes = full_tile.get_tile_size(bf16);
    const uint32_t stat_bytes = full_tile.get_tile_size(fp32);

    auto make_cb = [&](uint32_t idx, uint32_t pages, DataFormat df, uint32_t page_bytes, const Buffer* alias) {
        auto cfg = CircularBufferConfig(pages * page_bytes, {{idx, df}}).set_page_size(idx, page_bytes);
        if (alias != nullptr) {
            cfg.set_globally_allocated_address(*alias);
        }
        return CreateCircularBuffer(program, all_cores, cfg);
    };

    // the row: the RM input shard itself, or a scratch copy of the TILE input's row 0
    const CBHandle cb_x_handle = make_cb(kCbX, w_tiles, bf16, row_bytes, input_is_rm ? input.buffer() : nullptr);
    const CBHandle cb_in_handle = input_is_rm ? 0 : make_cb(kCbIn, w_tiles, bf16, tile_bytes, input.buffer());
    make_cb(kCbXt, w_tiles, bf16, tile_bytes, nullptr);
    CBHandle cb_res_handle = 0;
    if (has_residual) {
        cb_res_handle = make_cb(kCbRes, w_tiles, bf16, row_bytes, tensor_args.residual->buffer());
        make_cb(kCbRt, w_tiles, bf16, tile_bytes, nullptr);
        make_cb(kCbH, w_tiles, bf16, tile_bytes, nullptr);
        make_cb(kCbHw, w_tiles, bf16, tile_bytes, nullptr);
    }
    make_cb(kCbGamma, w_tiles, bf16, tile_bytes, nullptr);
    make_cb(kCbLocalStat, 1, fp32, stat_bytes, nullptr);
    make_cb(kCbGather, num_cores, fp32, stat_bytes, nullptr);
    make_cb(kCbScaleSrc, 1, fp32, stat_bytes, nullptr);
    make_cb(kCbScale, 1, fp32, stat_bytes, nullptr);
    const bool tiles_are_output = output_is_sharded && !output_is_rm;
    const CBHandle cb_tile_out_handle =
        make_cb(kCbTileOut, w_tiles, bf16, tile_bytes, tiles_are_output ? output.buffer() : nullptr);
    CBHandle cb_out_handle = 0;
    if (output_is_rm) {
        cb_out_handle = make_cb(kCbOut, w_tiles, bf16, row_bytes, output_is_sharded ? output.buffer() : nullptr);
    }

    const uint32_t arrive_sem_id = CreateSemaphore(program, all_cores, 0);
    const uint32_t ready_sem_id = CreateSemaphore(program, all_cores, 0);
    const CoreCoord hub_phys = device->worker_core_from_logical_core(cores[0]);
    const bool is_rect = all_cores.ranges().size() == 1;
    CoreCoord mcast_start_phys{0, 0};
    CoreCoord mcast_end_phys{0, 0};
    if (is_rect && num_cores > 1) {
        const auto& r = all_cores.ranges()[0];
        mcast_start_phys = device->worker_core_from_logical_core(r.start_coord);
        mcast_end_phys = device->worker_core_from_logical_core(r.end_coord);
    }

    std::vector<uint32_t> reader_ct_args = {
        kCbX, kCbIn, kCbXt, kCbGamma, w_tiles, input_is_rm ? 1u : 0u, has_residual ? 1u : 0u, kCbRes, kCbRt};
    TensorAccessorArgs(weight.buffer()).append_to(reader_ct_args);

    std::vector<uint32_t> writer_ct_args = {
        kCbLocalStat,
        kCbGather,
        kCbScaleSrc,
        kCbScale,
        kCbOut,
        kCbTileOut,
        w_tiles,
        num_cores,
        stat_bytes,
        row_bytes,
        arrive_sem_id,
        ready_sem_id,
        static_cast<uint32_t>(hub_phys.x),
        static_cast<uint32_t>(hub_phys.y),
        is_rect ? 1u : 0u,
        static_cast<uint32_t>(mcast_start_phys.x),
        static_cast<uint32_t>(mcast_start_phys.y),
        static_cast<uint32_t>(mcast_end_phys.x),
        static_cast<uint32_t>(mcast_end_phys.y),
        output_is_sharded ? 1u : 0u,
        output_is_rm ? 1u : 0u,
        std::bit_cast<uint32_t>(1.0f / static_cast<float>(d)),
        std::bit_cast<uint32_t>(operation_attributes.epsilon),
        has_residual ? 1u : 0u,
        kCbHw,
    };
    TensorAccessorArgs(output_is_sharded ? static_cast<const Buffer*>(nullptr) : output.buffer())
        .append_to(writer_ct_args);

    const std::vector<uint32_t> compute_ct_args = {
        kCbXt,
        kCbGamma,
        kCbLocalStat,
        kCbGather,
        kCbScaleSrc,
        kCbScale,
        kCbTileOut,
        w_tiles,
        num_cores,
        std::bit_cast<uint32_t>(1.0f / static_cast<float>(d)),
        std::bit_cast<uint32_t>(operation_attributes.epsilon),
        has_residual ? 1u : 0u,
        kCbRt,
        kCbH,
        kCbHw,
    };
    std::vector<UnpackToDestMode> unpack_modes(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
    unpack_modes[kCbGather] = UnpackToDestMode::UnpackToDestFp32;  // the hub's fp32 sum

    const KernelHandle reader_kernel_id =
        CreateKernel(program, kWhReaderKernelPath, all_cores, ReaderDataMovementConfig(reader_ct_args));
    const KernelHandle writer_kernel_id =
        CreateKernel(program, kWhWriterKernelPath, all_cores, WriterDataMovementConfig(writer_ct_args));
    const KernelHandle compute_kernel_id = CreateKernel(
        program,
        kWhComputeKernelPath,
        all_cores,
        ComputeConfig{
            .math_fidelity = MathFidelity::HiFi4,
            .fp32_dest_acc_en = true,
            .dst_full_sync_en = false,
            .unpack_to_dest_mode = unpack_modes,
            .math_approx_mode = false,
            .compile_args = compute_ct_args,
        });

    const uint32_t weight_addr = weight.buffer()->address();
    const uint32_t out_addr = output.buffer()->address();
    for (uint32_t i = 0; i < num_cores; ++i) {
        const auto& core = cores[i];
        SetRuntimeArgs(program, reader_kernel_id, core, {weight_addr, i});
        SetRuntimeArgs(program, compute_kernel_id, core, {i == 0 ? 1u : 0u});
        std::vector<uint32_t> writer_rt_args = {out_addr, i, input.buffer()->address()};
        if (i == 0 && !is_rect && num_cores > 1) {
            for (uint32_t j = 1; j < num_cores; ++j) {
                const auto phys = device->worker_core_from_logical_core(cores[j]);
                writer_rt_args.push_back(static_cast<uint32_t>(phys.x));
                writer_rt_args.push_back(static_cast<uint32_t>(phys.y));
            }
        }
        SetRuntimeArgs(program, writer_kernel_id, core, writer_rt_args);
    }

    // override_runtime_arguments re-points cb_x (RM input), cb_in (TILE input), cb_out (RM sharded output) and
    // cb_tile_out (TILE sharded output), as for the Blackhole program.
    return ShardedRmsNormProgramFactory::cached_program_t{
        std::move(program),
        {.reader_kernel_id = reader_kernel_id,
         .writer_kernel_id = writer_kernel_id,
         .cb_in = cb_in_handle,
         .cb_x = cb_x_handle,
         .cb_out = cb_out_handle,
         .cb_tile_out = cb_tile_out_handle,
         .input_is_rm = input_is_rm,
         .output_is_sharded = output_is_sharded,
         .output_is_rm = output_is_rm,
         .cores = std::move(cores),
         .cb_res = cb_res_handle,
         .has_residual = has_residual}};
}

ShardedRmsNormProgramFactory::cached_program_t ShardedRmsNormProgramFactory::create(
    const ShardedRmsNormParams& operation_attributes,
    const ShardedRmsNormInputs& tensor_args,
    ShardedRmsNormTensorReturn& tensor_return_value) {
    using namespace tt;
    using namespace tt::tt_metal;
    if (row_block_height(tensor_args.input_tensor) > 0) {
        return create_rows(operation_attributes, tensor_args, tensor_return_value);
    }
    if (tensor_args.input_tensor.device()->arch() == tt::ARCH::WORMHOLE_B0) {
        return create_wh(operation_attributes, tensor_args, tensor_return_value);
    }

    const auto& input = tensor_args.input_tensor;
    const auto& weight = tensor_args.weight;
    auto& output = tensor_return_value;

    const auto& in_shard = input.shard_spec().value();
    const CoreRangeSet& all_cores = in_shard.grid;
    const std::vector<CoreCoord> cores = corerange_to_cores(all_cores, std::nullopt, /*row_wise=*/true);
    const uint32_t num_cores = static_cast<uint32_t>(cores.size());
    const uint32_t shard_w = in_shard.shape[1];
    const uint32_t w_tiles = shard_w / constants::TILE_WIDTH;
    const uint32_t d = static_cast<uint32_t>(input.logical_shape()[3]);

    const bool input_is_rm = input.layout() == Layout::ROW_MAJOR;
    const bool output_is_rm = operation_attributes.output_layout == Layout::ROW_MAJOR;
    const bool output_is_sharded = output.memory_config().memory_layout() == TensorMemoryLayout::WIDTH_SHARDED;
    const bool scatter_out = output_is_sharded && !output_is_rm;

    IDevice* device = input.device();
    Program program = CreateProgram();

    const tt::DataFormat bf16 = DataFormat::Float16_b;
    const tt::DataFormat fp32 = DataFormat::Float32;
    const tt::tt_metal::Tile row_tile({1, constants::TILE_WIDTH});
    const tt::tt_metal::Tile full_tile({constants::TILE_HEIGHT, constants::TILE_WIDTH});
    const uint32_t row_tile_bytes = row_tile.get_tile_size(bf16);
    const uint32_t stat_tile_bytes = row_tile.get_tile_size(fp32);
    const uint32_t full_tile_bytes = full_tile.get_tile_size(bf16);

    auto make_row_cb = [&](uint32_t idx, uint32_t num_pages, DataFormat df, uint32_t page_bytes) {
        auto cfg = CircularBufferConfig(num_pages * page_bytes, {{idx, df}})
                       .set_page_size(idx, page_bytes)
                       .set_tile_dims(idx, row_tile);
        return CreateCircularBuffer(program, all_cores, cfg);
    };

    CBHandle cb_x_handle = 0;
    CBHandle cb_in_handle = 0;
    if (input_is_rm) {
        auto cfg = CircularBufferConfig(w_tiles * row_tile_bytes, {{kCbX, bf16}})
                       .set_page_size(kCbX, row_tile_bytes)
                       .set_tile_dims(kCbX, row_tile)
                       .set_globally_allocated_address(*input.buffer());
        cb_x_handle = CreateCircularBuffer(program, all_cores, cfg);
    } else {
        make_row_cb(kCbX, w_tiles, bf16, row_tile_bytes);
        auto in_cfg = CircularBufferConfig(w_tiles * full_tile_bytes, {{kCbIn, bf16}})
                          .set_page_size(kCbIn, full_tile_bytes)
                          .set_tile_dims(kCbIn, full_tile)
                          .set_globally_allocated_address(*input.buffer());
        cb_in_handle = CreateCircularBuffer(program, all_cores, in_cfg);
    }

    make_row_cb(kCbGamma, w_tiles, bf16, row_tile_bytes);
    make_row_cb(kCbGammaRaw, 2 * w_tiles, bf16, row_tile_bytes);
    make_row_cb(kCbLocalStat, 1, fp32, stat_tile_bytes);
    make_row_cb(kCbGather, num_cores, fp32, stat_tile_bytes);
    make_row_cb(kCbScaleSrc, 1, fp32, stat_tile_bytes);
    make_row_cb(kCbScale, 1, fp32, stat_tile_bytes);

    CBHandle cb_out_handle = 0;
    CBHandle cb_tile_out_handle = 0;
    if (output_is_sharded && output_is_rm) {
        auto cfg = CircularBufferConfig(w_tiles * row_tile_bytes, {{kCbOut, bf16}})
                       .set_page_size(kCbOut, row_tile_bytes)
                       .set_tile_dims(kCbOut, row_tile)
                       .set_globally_allocated_address(*output.buffer());
        cb_out_handle = CreateCircularBuffer(program, all_cores, cfg);
    } else {
        make_row_cb(kCbOut, w_tiles, bf16, row_tile_bytes);
        if (!output_is_rm) {
            auto tile_cfg = CircularBufferConfig(w_tiles * full_tile_bytes, {{kCbTileOut, bf16}})
                                .set_page_size(kCbTileOut, full_tile_bytes)
                                .set_tile_dims(kCbTileOut, full_tile);
            if (output_is_sharded) {
                tile_cfg.set_globally_allocated_address(*output.buffer());
            }
            cb_tile_out_handle = CreateCircularBuffer(program, all_cores, tile_cfg);
        }
    }

    const uint32_t arrive_sem_id = CreateSemaphore(program, all_cores, 0);
    const uint32_t ready_sem_id = CreateSemaphore(program, all_cores, 0);

    const CoreCoord hub_phys = device->worker_core_from_logical_core(cores[0]);
    const bool is_rect = all_cores.ranges().size() == 1;
    CoreCoord mcast_start_phys{0, 0};
    CoreCoord mcast_end_phys{0, 0};
    if (is_rect && num_cores > 1) {
        const auto& r = all_cores.ranges()[0];
        mcast_start_phys = device->worker_core_from_logical_core(r.start_coord);
        mcast_end_phys = device->worker_core_from_logical_core(r.end_coord);
    }

    std::vector<uint32_t> reader_ct_args = {
        kCbX,
        kCbGamma,
        kCbGammaRaw,
        kCbIn,
        kCbOut,
        kCbTileOut,
        w_tiles,
        input_is_rm ? 1u : 0u,
        scatter_out ? 1u : 0u,
    };
    TensorAccessorArgs(weight.buffer()).append_to(reader_ct_args);

    std::vector<uint32_t> writer_ct_args = {
        kCbLocalStat,
        kCbGather,
        kCbScaleSrc,
        kCbScale,
        kCbOut,
        kCbTileOut,
        w_tiles,
        num_cores,
        stat_tile_bytes,
        row_tile_bytes,
        arrive_sem_id,
        ready_sem_id,
        static_cast<uint32_t>(hub_phys.x),
        static_cast<uint32_t>(hub_phys.y),
        is_rect ? 1u : 0u,
        static_cast<uint32_t>(mcast_start_phys.x),
        static_cast<uint32_t>(mcast_start_phys.y),
        static_cast<uint32_t>(mcast_end_phys.x),
        static_cast<uint32_t>(mcast_end_phys.y),
        output_is_sharded ? 1u : 0u,
        output_is_rm ? 1u : 0u,
    };
    TensorAccessorArgs(output_is_sharded ? static_cast<const Buffer*>(nullptr) : output.buffer())
        .append_to(writer_ct_args);

    const uint32_t inv_d_bits = std::bit_cast<uint32_t>(1.0f / static_cast<float>(d));
    const uint32_t eps_bits = std::bit_cast<uint32_t>(operation_attributes.epsilon);
    const std::vector<uint32_t> compute_ct_args = {
        kCbX,
        kCbGamma,
        kCbLocalStat,
        kCbGather,
        kCbScaleSrc,
        kCbScale,
        kCbOut,
        w_tiles,
        num_cores,
        inv_d_bits,
        eps_bits,
    };

    const KernelHandle reader_kernel_id =
        CreateKernel(program, kReaderKernelPath, all_cores, ReaderDataMovementConfig(reader_ct_args));
    const KernelHandle writer_kernel_id =
        CreateKernel(program, kWriterKernelPath, all_cores, WriterDataMovementConfig(writer_ct_args));
    const KernelHandle compute_kernel_id = CreateKernel(
        program,
        kComputeKernelPath,
        all_cores,
        ComputeConfig{
            .math_fidelity = MathFidelity::HiFi4,
            .fp32_dest_acc_en = true,
            .dst_full_sync_en = false,
            .math_approx_mode = false,
            .compile_args = compute_ct_args,
        });

    const uint32_t weight_addr = weight.buffer()->address();
    const uint32_t out_addr = output.buffer()->address();
    for (uint32_t i = 0; i < num_cores; ++i) {
        const auto& core = cores[i];
        SetRuntimeArgs(program, reader_kernel_id, core, {weight_addr, i});
        SetRuntimeArgs(program, compute_kernel_id, core, {i == 0 ? 1u : 0u});

        std::vector<uint32_t> writer_rt_args = {out_addr, i};
        if (i == 0 && !is_rect && num_cores > 1) {
            writer_rt_args.reserve(2 + 2 * (num_cores - 1));
            for (uint32_t j = 1; j < num_cores; ++j) {
                const auto phys = device->worker_core_from_logical_core(cores[j]);
                writer_rt_args.push_back(static_cast<uint32_t>(phys.x));
                writer_rt_args.push_back(static_cast<uint32_t>(phys.y));
            }
        }
        SetRuntimeArgs(program, writer_kernel_id, core, writer_rt_args);
    }

    return cached_program_t{
        std::move(program),
        {.reader_kernel_id = reader_kernel_id,
         .writer_kernel_id = writer_kernel_id,
         .cb_in = cb_in_handle,
         .cb_x = cb_x_handle,
         .cb_out = cb_out_handle,
         .cb_tile_out = cb_tile_out_handle,
         .input_is_rm = input_is_rm,
         .output_is_sharded = output_is_sharded,
         .output_is_rm = output_is_rm,
         .cores = std::move(cores)}};
}

void ShardedRmsNormProgramFactory::override_runtime_arguments(
    cached_program_t& cached_program,
    const ShardedRmsNormParams& /*operation_attributes*/,
    const ShardedRmsNormInputs& tensor_args,
    ShardedRmsNormTensorReturn& tensor_return_value) {
    using namespace tt::tt_metal;

    auto& program = cached_program.program;
    const auto& shared = cached_program.shared_variables;

    if (shared.input_is_rm) {
        UpdateDynamicCircularBufferAddress(program, shared.cb_x, *tensor_args.input_tensor.buffer());
    } else {
        UpdateDynamicCircularBufferAddress(program, shared.cb_in, *tensor_args.input_tensor.buffer());
    }

    if (shared.output_is_sharded) {
        if (shared.output_is_rm) {
            UpdateDynamicCircularBufferAddress(program, shared.cb_out, *tensor_return_value.buffer());
        } else {
            UpdateDynamicCircularBufferAddress(program, shared.cb_tile_out, *tensor_return_value.buffer());
        }
    }

    const uint32_t weight_addr = tensor_args.weight.buffer()->address();
    const uint32_t out_addr = tensor_return_value.buffer()->address();
    auto& reader_args_by_core = GetRuntimeArgs(program, shared.reader_kernel_id);
    auto& writer_args_by_core = GetRuntimeArgs(program, shared.writer_kernel_id);
    for (const auto& core : shared.cores) {
        reader_args_by_core[core.x][core.y][0] = weight_addr;
        writer_args_by_core[core.x][core.y][0] = out_addr;
    }
    if (row_block_height(tensor_args.input_tensor) > 0 && shared.has_residual) {
        UpdateDynamicCircularBufferAddress(program, shared.cb_res, *tensor_args.residual->buffer());
    }
    if (tensor_args.input_tensor.device()->arch() == tt::ARCH::WORMHOLE_B0 &&
        row_block_height(tensor_args.input_tensor) == 0) {
        const uint32_t in_addr = tensor_args.input_tensor.buffer()->address();
        for (const auto& core : shared.cores) {
            writer_args_by_core[core.x][core.y][2] = in_addr;
        }
        if (shared.has_residual) {
            UpdateDynamicCircularBufferAddress(program, shared.cb_res, *tensor_args.residual->buffer());
        }
    }
}

}  // namespace ttnn::operations::experimental::deepseek::sharded_rmsnorm
