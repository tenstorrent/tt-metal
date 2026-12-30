// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "rmsnorm_bw_program_factory.hpp"

#include <cstdint>
#include <optional>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>

#include "metal/common/program_utils.hpp"
#include "metal/ops/common/rmsnorm_common.hpp"
#include "rmsnorm_bw_device_operation.hpp"

namespace {

constexpr auto kWriterKernelPath =
    "tt-train/sources/ttml/metal/ops/rmsnorm_bw/device/kernels/dataflow/writer_rmsnorm_bw_interleaved_start_id.cpp";

constexpr auto kReaderKernelPath =
    "tt-train/sources/ttml/metal/ops/rmsnorm_bw/device/kernels/dataflow/reader_rmsnorm_bw_interleaved_start_id.cpp";

constexpr auto kComputeKernelPath =
    "tt-train/sources/ttml/metal/ops/rmsnorm_bw/device/kernels/compute/rmsnorm_bw_kernel.cpp";

// Kernel handles are the push order into ProgramDescriptor::kernels: reader, writer, then one compute kernel per core
// group.
constexpr uint32_t kReaderKernelIdx = 0U;
constexpr uint32_t kWriterKernelIdx = 1U;

// reader runtime args
constexpr uint32_t kInputAddrIdx = 0U;
constexpr uint32_t kGammaAddrIdx = 1U;
constexpr uint32_t kRmsAddrIdx = 2U;
constexpr uint32_t kDLdoutAddrIdx = 3U;
constexpr uint32_t kGateAddrIdx = 4U;
// writer runtime args
constexpr uint32_t kDLdaAddrIdx = 0U;
constexpr uint32_t kDLdgammaComponentsAddrIdx = 1U;
constexpr uint32_t kDLdgateAddrIdx = 2U;

// CBs with input data
constexpr auto kInputCbIndex = tt::CBIndex::c_0;
constexpr auto kMaskWCbIndex = tt::CBIndex::c_1;
constexpr auto kScalerCbIndex = tt::CBIndex::c_2;
constexpr auto kGammaCbIndex = tt::CBIndex::c_3;
constexpr auto kRmsACbIndex = tt::CBIndex::c_4;
constexpr auto kDLoutCbIndex = tt::CBIndex::c_5;
constexpr auto kMatMulReduceCbIndex = tt::CBIndex::c_6;
constexpr auto kZeroCbIndex = tt::CBIndex::c_7;
constexpr auto kGateCbIndex = tt::CBIndex::c_12;
// CBs with output data
constexpr auto kDLdaCbIndex = tt::CBIndex::c_8;
constexpr auto kDLdgammaComponentsCbIndex = tt::CBIndex::c_9;
constexpr auto kDLdgateCbIndex = tt::CBIndex::c_13;
// CBs with intermediate computations
constexpr auto kRecipRmsACbIndex = tt::CBIndex::c_10;
constexpr auto kScaleCbIndex = tt::CBIndex::c_11;
constexpr auto kDuCbIndex = tt::CBIndex::c_14;
constexpr auto kSlicePartialCbIndex = tt::CBIndex::c_15;
constexpr auto kGatheredPartialsCbIndex = tt::CBIndex::c_16;

// Some of the below constants are set to 2U because we might need to push a new value before popping the old one.
constexpr uint32_t kNumMaskTiles = 1U;
constexpr uint32_t kNumScalerTiles = 1U;
constexpr uint32_t kNumRmsATiles = 2U;
constexpr uint32_t kNumMatMulReduceTiles = 1U;
constexpr uint32_t kNumRecipRmsATiles = 1U;
constexpr uint32_t kNumScaleTiles = 2U;
constexpr uint32_t kNumZeroTiles = 1U;

constexpr uint32_t kPartialsSemId = 0U;

const std::string kMaskWDefineKey = "DO_MASK_W";
const std::string kEverythingFitsInL1DefineKey = "EVERYTHING_FITS_IN_L1";
const std::string kComputeDgammaDefineKey = "COMPUTE_DGAMMA";
const std::string kComputeDaDefineKey = "COMPUTE_DA";
const std::string kGatedDefineKey = "GATED";

}  // namespace

namespace ttml::metal::ops::rmsnorm_bw::device {

namespace {

struct RMSNormBackwardBuffers {
    tt::tt_metal::Buffer* input;
    tt::tt_metal::Buffer* gamma;
    tt::tt_metal::Buffer* rms;
    tt::tt_metal::Buffer* dL_dout;
    tt::tt_metal::Buffer* gate;               // nullptr unless gated
    tt::tt_metal::Buffer* da;                 // nullptr unless compute_da
    tt::tt_metal::Buffer* dgamma_components;  // nullptr unless compute_dgamma
    tt::tt_metal::Buffer* dgate;              // nullptr unless gated
};

RMSNormBackwardBuffers get_buffers(const tensor_args_t& tensor_args, const tensor_return_value_t& output) {
    return RMSNormBackwardBuffers{
        .input = tensor_args.input.buffer(),
        .gamma = tensor_args.gamma.buffer(),
        .rms = tensor_args.rms.buffer(),
        .dL_dout = tensor_args.dL_dout.buffer(),
        .gate = get_buffer_or_null(tensor_args.gate),
        .da = get_buffer_or_null(output[0]),
        .dgamma_components = get_buffer_or_null(output[1]),
        .dgate = get_buffer_or_null(output[2]),
    };
}

// Block size for row_tiles tiles of a row, shared by the L1 fit check and the CBs so they can't disagree. At most 2,
// since the calculation needs two extra registers.
uint32_t block_size_for(const uint32_t row_tiles) {
    return get_block_size(row_tiles, 2U);
}

}  // namespace

// L1 bytes when the Wt tiles of each row a core holds stay resident: its slice with num_slices > 1, which adds the
// partial exchange when dL_da is computed.
uint64_t required_l1_bytes(
    const uint32_t Wt,
    const uint32_t num_slices,
    const uint32_t input_single_tile_size_bytes,
    const uint32_t bfloat16_single_tile_size_bytes,
    const uint32_t float32_single_tile_size_bytes,
    const bool compute_dgamma,
    const bool compute_da,
    const bool gated) {
    const uint32_t twice_block_size = 2U * block_size_for(Wt);

    // Memory of input tensors. The mask, the scaler, the matmul reduce tile and the scale are only used for dL_da;
    // gamma and the zero tile also for dL_dgate.
    const bool reads_gamma = compute_da || gated;
    const uint64_t input_memory = Wt * input_single_tile_size_bytes;
    const uint64_t mask_memory = compute_da ? kNumMaskTiles * bfloat16_single_tile_size_bytes : 0U;
    const uint64_t scaler_memory = compute_da ? kNumScalerTiles * bfloat16_single_tile_size_bytes : 0U;
    const uint64_t gamma_memory = reads_gamma ? Wt * bfloat16_single_tile_size_bytes : 0U;
    const uint64_t rms_a_memory = kNumRmsATiles * bfloat16_single_tile_size_bytes;
    // Gated mode consumes dL_dout and the gate block by block, turning them into du, which holds the whole row.
    const uint64_t dL_dout_memory = (gated ? twice_block_size : Wt) * bfloat16_single_tile_size_bytes;
    const uint64_t gate_memory = gated ? twice_block_size * bfloat16_single_tile_size_bytes : 0U;
    // du feeds dL_da and dL_dgamma_components only.
    const uint64_t du_memory = gated && (compute_da || compute_dgamma) ? Wt * float32_single_tile_size_bytes : 0U;
    const uint64_t matmul_reduce_memory = compute_da ? kNumMatMulReduceTiles * bfloat16_single_tile_size_bytes : 0U;
    const uint64_t zero_memory = reads_gamma ? kNumZeroTiles * bfloat16_single_tile_size_bytes : 0U;
    // Memory for output tensors. The output CBs are drained block-by-block by the writer, so they are
    // double-buffered (twice_block_size), independent of Wt.
    const uint64_t dL_da_memory = compute_da ? twice_block_size * bfloat16_single_tile_size_bytes : 0U;
    const uint64_t dL_dgamma_components_memory =
        compute_dgamma ? twice_block_size * bfloat16_single_tile_size_bytes : 0U;
    const uint64_t dL_dgate_memory = gated ? twice_block_size * bfloat16_single_tile_size_bytes : 0U;
    // Memory for intermediate computations
    const uint64_t recip_rms_a_bcasted_memory = kNumRecipRmsATiles * bfloat16_single_tile_size_bytes;
    const uint64_t scale_memory = compute_da ? kNumScaleTiles * float32_single_tile_size_bytes : 0U;
    // The slices of a row exchange partial scales, so only dL_da needs the exchange.
    const uint64_t partials_memory = compute_da ? rmsnorm::row_slice_exchange_l1_bytes(num_slices) : 0U;

    // Total L1 memory required
    return input_memory + mask_memory + scaler_memory + gamma_memory + rms_a_memory + dL_dout_memory + gate_memory +
           du_memory + matmul_reduce_memory + dL_da_memory + dL_dgamma_components_memory + dL_dgate_memory +
           recip_rms_a_bcasted_memory + scale_memory + zero_memory + partials_memory;
}

namespace {

// The backward's row split, with slices whose rows stay resident in L1.
rmsnorm::RowSlicePlan make_plan(const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    const auto& input = tensor_args.input;
    const bool gated = tensor_args.gate.has_value();
    const uint32_t input_single_tile_size_bytes = tt::tile_size(datatype_to_dataformat_converter(input.dtype()));
    const uint32_t bfloat16_single_tile_size_bytes = tt::tile_size(tt::DataFormat::Float16_b);
    const uint32_t float32_single_tile_size_bytes = tt::tile_size(tt::DataFormat::Float32);
    return rmsnorm::make_row_slice_plan(
        input, gated, args.max_row_slices, [&](const uint32_t slice_tiles, const uint32_t num_slices) {
            return required_l1_bytes(
                slice_tiles,
                num_slices,
                input_single_tile_size_bytes,
                bfloat16_single_tile_size_bytes,
                float32_single_tile_size_bytes,
                args.outputs.grad_gamma,
                args.outputs.grad_input,
                gated);
        });
}

}  // namespace

tt::tt_metal::ProgramDescriptor RMSNormBackwardProgramFactory::create_descriptor(
    const operation_attributes_t& args, const tensor_args_t& tensor_args, tensor_return_value_t& output) {
    // -------------------------------------------------------------------------
    // 1) Setup device, data formats, tile sizes, and compute split
    // -------------------------------------------------------------------------
    const auto& input = tensor_args.input;
    const auto& gate = tensor_args.gate;
    const bool gated = gate.has_value();
    const bool compute_dgamma = args.outputs.grad_gamma;
    const bool compute_da = args.outputs.grad_input;

    auto* device = input.device();
    tt::tt_metal::ProgramDescriptor desc;

    tt::DataFormat input_data_format = datatype_to_dataformat_converter(input.dtype());
    TT_FATAL(
        input_data_format == tt::DataFormat::Float16_b || input_data_format == tt::DataFormat::Float32,
        "Input data format must be Float16_b or Float32");

    uint32_t bfloat16_single_tile_size_bytes = tt::tile_size(tt::DataFormat::Float16_b);
    uint32_t float32_single_tile_size_bytes = tt::tile_size(tt::DataFormat::Float32);
    uint32_t input_single_tile_size_bytes = tt::tile_size(input_data_format);

    auto padded_tensor_shape = input.padded_shape();
    auto padded_tensor_volume = input.physical_volume();
    TT_FATAL(
        padded_tensor_volume % tt::constants::TILE_HW == 0, "Padded input tensor volume must be divisible by TILE_HW");
    TT_FATAL(padded_tensor_shape.rank() == 4U, "Input tensor must be 4D");
    uint32_t Wt = padded_tensor_shape[-1] / tt::constants::TILE_WIDTH;
    uint32_t Ht = padded_tensor_shape[-2] / tt::constants::TILE_HEIGHT;

    // Gated mode reads dL_dout and the gate and writes dL_dgate in the head-merged layout; <1, 1> is the identity.
    const uint32_t layout_Ht = gated ? Ht : 1U;
    const uint32_t layout_num_heads = gated ? get_num_heads_of_head_merged(input, gate.value()) : 1U;

    // Get the number of inner dimension
    uint32_t num_inner = input.logical_shape()[-1];

    // This parameter is used to determine if we need to mask tiles, i.e. if the operation applied over inner dimension
    // might produce incorrect results due to some random data in the end of the last tile.
    uint32_t mask_w = num_inner % tt::constants::TILE_WIDTH;

    // Get number of free cores
    auto compute_with_storage_grid_size = device->compute_with_storage_grid_size();

    const auto plan = make_plan(args, tensor_args);
    const uint32_t St = plan.slice_tiles;
    const uint32_t num_slices = plan.num_slices;
    const auto cores = rmsnorm::row_slice_cores(plan, compute_with_storage_grid_size);
    const auto& all_cores = cores.all_cores;
    const auto& core_group_1 = cores.core_group_1;
    const auto& core_group_2 = cores.core_group_2;

    // Compile arguments
    const uint32_t block_size = block_size_for(St);

    uint32_t packed_scaler = pack_two_bfloat16_to_uint32(static_cast<float>(1.F / num_inner));

    // -------------------------------------------------------------------------
    // 2) Create and configure circular buffers
    // -------------------------------------------------------------------------
    const uint32_t twice_block_size = 2U * block_size;

    const bool everything_fits_in_l1 = plan.fits_in_l1();
    check_gated_row_fits_in_l1(gated, everything_fits_in_l1, Wt);

    const uint32_t num_input_tiles =
        (everything_fits_in_l1) ? St : twice_block_size;  // If everything fits in L1, read St tiles, else read 2x block
    // Gated mode consumes dL_dout block by block and keeps du = dL_dout * silu(gate) for the whole row instead.
    const uint32_t num_dL_dout_tiles = gated ? twice_block_size : num_input_tiles;

    auto data_format = tt::DataFormat::Float16_b;
    auto precise_data_format = tt::DataFormat::Float32;

    // The mask, the scaler, the matmul reduce tile and the scale are only used for dL_da; gamma and the zero tile also
    // for dL_dgate.
    const bool reads_gamma = compute_da || gated;
    desc.cbs.push_back(
        make_cb_descriptor(all_cores, kInputCbIndex, input_data_format, input_single_tile_size_bytes, num_input_tiles));
    if (compute_da) {
        desc.cbs.push_back(
            make_cb_descriptor(all_cores, kMaskWCbIndex, data_format, bfloat16_single_tile_size_bytes, kNumMaskTiles));
        desc.cbs.push_back(make_cb_descriptor(
            all_cores, kScalerCbIndex, data_format, bfloat16_single_tile_size_bytes, kNumScalerTiles));
    }
    if (reads_gamma) {
        desc.cbs.push_back(make_cb_descriptor(
            all_cores, kGammaCbIndex, data_format, bfloat16_single_tile_size_bytes, num_input_tiles));
    }
    desc.cbs.push_back(
        make_cb_descriptor(all_cores, kRmsACbIndex, data_format, bfloat16_single_tile_size_bytes, kNumRmsATiles));
    desc.cbs.push_back(
        make_cb_descriptor(all_cores, kDLoutCbIndex, data_format, bfloat16_single_tile_size_bytes, num_dL_dout_tiles));
    if (compute_da) {
        desc.cbs.push_back(make_cb_descriptor(
            all_cores, kMatMulReduceCbIndex, data_format, bfloat16_single_tile_size_bytes, kNumMatMulReduceTiles));
    }
    if (reads_gamma) {
        desc.cbs.push_back(
            make_cb_descriptor(all_cores, kZeroCbIndex, data_format, bfloat16_single_tile_size_bytes, kNumZeroTiles));
    }
    // Output CBs are produced and drained one block at a time (see writer: "interleave the writes to avoid waiting
    // for the entire Wt tiles at once"), so they only need double-buffering, not a full row. Sizing them to
    // num_input_tiles (= Wt on the fits-in-L1 path) overflows L1 for large hidden dims (e.g. 32B, Wt=160).
    if (compute_da) {
        desc.cbs.push_back(make_cb_descriptor(
            all_cores, kDLdaCbIndex, data_format, bfloat16_single_tile_size_bytes, twice_block_size));
    }
    if (compute_dgamma) {
        desc.cbs.push_back(make_cb_descriptor(
            all_cores, kDLdgammaComponentsCbIndex, data_format, bfloat16_single_tile_size_bytes, twice_block_size));
    }
    desc.cbs.push_back(make_cb_descriptor(
        all_cores, kRecipRmsACbIndex, data_format, bfloat16_single_tile_size_bytes, kNumRecipRmsATiles));
    if (compute_da) {
        desc.cbs.push_back(make_cb_descriptor(
            all_cores, kScaleCbIndex, precise_data_format, float32_single_tile_size_bytes, kNumScaleTiles));
    }
    if (gated) {
        // The gate is read alongside dL_dout, so it is sized like it.
        desc.cbs.push_back(make_cb_descriptor(
            all_cores, kGateCbIndex, data_format, bfloat16_single_tile_size_bytes, num_dL_dout_tiles));
        desc.cbs.push_back(make_cb_descriptor(
            all_cores, kDLdgateCbIndex, data_format, bfloat16_single_tile_size_bytes, twice_block_size));
        // du feeds dL_da and dL_dgamma_components only.
        if (compute_da || compute_dgamma) {
            desc.cbs.push_back(
                make_cb_descriptor(all_cores, kDuCbIndex, precise_data_format, float32_single_tile_size_bytes, Wt));
        }
    }
    // The slices of a row exchange partial scales, so only dL_da needs the exchange; without it each slice is
    // independent.
    rmsnorm::add_row_slice_exchange(
        desc, all_cores, kSlicePartialCbIndex, kGatheredPartialsCbIndex, kPartialsSemId, compute_da ? num_slices : 1U);

    // -------------------------------------------------------------------------
    // 3) Create reader/writer kernels
    // -------------------------------------------------------------------------
    const auto buffers = get_buffers(tensor_args, output);

    std::map<std::string, std::string> defines;
    if (mask_w != 0) {
        defines[kMaskWDefineKey] = "1";
    }
    if (everything_fits_in_l1) {
        defines[kEverythingFitsInL1DefineKey] = "1";
    }
    if (compute_dgamma) {
        defines[kComputeDgammaDefineKey] = "1";
    }
    if (compute_da) {
        defines[kComputeDaDefineKey] = "1";
    }
    if (gated) {
        defines[kGatedDefineKey] = "1";
    }

    // An absent gate or output still appends a null accessor (two zero-valued args), so the offsets do not depend on
    // the mode.
    std::vector<uint32_t> reader_compile_time_args{
        packed_scaler, block_size, mask_w, Wt, layout_Ht, layout_num_heads, St};
    tt::tt_metal::TensorAccessorArgs(buffers.input).append_to(reader_compile_time_args);
    tt::tt_metal::TensorAccessorArgs(buffers.gamma).append_to(reader_compile_time_args);
    tt::tt_metal::TensorAccessorArgs(buffers.rms).append_to(reader_compile_time_args);
    tt::tt_metal::TensorAccessorArgs(buffers.dL_dout).append_to(reader_compile_time_args);
    tt::tt_metal::TensorAccessorArgs(buffers.gate).append_to(reader_compile_time_args);
    desc.kernels.push_back(
        make_reader_kernel_descriptor(all_cores, reader_compile_time_args, defines, kReaderKernelPath));

    std::vector<uint32_t> writer_compile_time_args{
        block_size, Wt, layout_Ht, layout_num_heads, St, num_slices, kPartialsSemId};
    tt::tt_metal::TensorAccessorArgs(buffers.da).append_to(writer_compile_time_args);
    tt::tt_metal::TensorAccessorArgs(buffers.dgamma_components).append_to(writer_compile_time_args);
    tt::tt_metal::TensorAccessorArgs(buffers.dgate).append_to(writer_compile_time_args);
    desc.kernels.push_back(
        make_writer_kernel_descriptor(all_cores, writer_compile_time_args, defines, kWriterKernelPath));

    // -------------------------------------------------------------------------
    // 4) Create compute kernels for rmsnorm_bw
    // -------------------------------------------------------------------------

    const auto unpack_to_dest_mode = rmsnorm::row_slice_unpack_to_dest_mode(kGatheredPartialsCbIndex);

    // Group 1 compile-time arguments
    std::vector<uint32_t> compute_group_1_args = {
        plan.rows_per_group_1,  // per_core_block_cnt
        block_size,             // per_core_block_size
        mask_w,                 // mask_w
        St,                     // num_inner / TILE_W
        num_slices};

    desc.kernels.push_back(make_compute_kernel_descriptor(
        core_group_1,
        compute_group_1_args,
        defines,
        kComputeKernelPath,
        /*fp32_dest_acc_en=*/true,
        unpack_to_dest_mode));

    // Group 2 (if present) compile-time arguments
    if (!core_group_2.ranges().empty()) {
        std::vector<uint32_t> compute_group_2_args = {
            plan.rows_per_group_2,  // per_core_block_cnt
            block_size,             // per_core_block_size
            mask_w,                 // mask_w
            St,                     // num_inner / TILE_W
            num_slices};

        desc.kernels.push_back(make_compute_kernel_descriptor(
            core_group_2,
            compute_group_2_args,
            defines,
            kComputeKernelPath,
            /*fp32_dest_acc_en=*/true,
            unpack_to_dest_mode));
    }
    // -------------------------------------------------------------------------
    // 5) Per-core runtime args
    // -------------------------------------------------------------------------
    // Slots as named at the top of the file; override_runtime_arguments() rewrites the addresses on every cache hit.
    // An absent gate, dL_da, dL_dgamma_components or dL_dgate goes in as nullptr, which writes 0. The row slicing
    // depends only on the hashed attributes, input spec and device.
    // Taken after the last kernel push: a later push could reallocate desc.kernels.
    auto& reader = desc.kernels[kReaderKernelIdx];
    auto& writer = desc.kernels[kWriterKernelIdx];
    rmsnorm::for_each_row_slice_core(plan, [&](const rmsnorm::RowSliceWork& work) {
        // Reader kernel: (input_addr, gamma_addr, rms_addr, dLdout_addr, gate_addr, num_rows, offset, slice_start)
        reader.emplace_runtime_args(
            work.core,
            {buffers.input,
             buffers.gamma,
             buffers.rms,
             buffers.dL_dout,
             buffers.gate,
             work.num_rows,
             work.start_row,
             work.slice * St});
        // Writer kernel: (da_addr, dgamma_addr, dgate_addr, num_rows, offset, [slice, in_one_column, peer NOC x/y...])
        tt::tt_metal::KernelDescriptor::RTArgList writer_args;
        writer_args.push_back(buffers.da);
        writer_args.push_back(buffers.dgamma_components);
        writer_args.push_back(buffers.dgate);
        writer_args.push_back(work.num_rows);
        writer_args.push_back(work.start_row);
        writer_args.append(rmsnorm::row_slice_exchange_args(plan, work, *device));
        writer.emplace_runtime_args(work.core, writer_args);
    });

    return desc;
}

void RMSNormBackwardProgramFactory::override_runtime_arguments(
    tt::tt_metal::Program& program,
    const operation_attributes_t& /*operation_attributes*/,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& output,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_dispatch_coordinate*/) {
    const auto buffers = get_buffers(tensor_args, output);

    const uint32_t input_addr = buffers.input->address();
    const uint32_t gamma_addr = buffers.gamma->address();
    const uint32_t rms_addr = buffers.rms->address();
    const uint32_t dLdout_addr = buffers.dL_dout->address();
    const uint32_t gate_addr = get_address_or_zero(buffers.gate);
    const uint32_t dL_da_addr = get_address_or_zero(buffers.da);
    const uint32_t dL_dgamma_components_addr = get_address_or_zero(buffers.dgamma_components);
    const uint32_t dL_dgate_addr = get_address_or_zero(buffers.dgate);

    auto& reader_runtime_args = tt::tt_metal::GetRuntimeArgs(program, kReaderKernelIdx);
    auto& writer_runtime_args = tt::tt_metal::GetRuntimeArgs(program, kWriterKernelIdx);
    // The reader and the writer run on the same cores.
    ttml::metal::for_each_core_with_runtime_args(writer_runtime_args, [&](const tt::tt_metal::CoreCoord& core) {
        auto& reader_args = reader_runtime_args[core.x][core.y];
        reader_args[kInputAddrIdx] = input_addr;
        reader_args[kGammaAddrIdx] = gamma_addr;
        reader_args[kRmsAddrIdx] = rms_addr;
        reader_args[kDLdoutAddrIdx] = dLdout_addr;
        reader_args[kGateAddrIdx] = gate_addr;

        auto& writer_args = writer_runtime_args[core.x][core.y];
        writer_args[kDLdaAddrIdx] = dL_da_addr;
        writer_args[kDLdgammaComponentsAddrIdx] = dL_dgamma_components_addr;
        writer_args[kDLdgateAddrIdx] = dL_dgate_addr;
    });
}

TTML_ASSERT_DESCRIPTOR_OVERRIDE(RMSNormBackwardDeviceOperation, RMSNormBackwardProgramFactory);

}  // namespace ttml::metal::ops::rmsnorm_bw::device
