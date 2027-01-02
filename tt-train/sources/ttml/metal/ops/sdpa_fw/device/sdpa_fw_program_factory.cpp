// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "sdpa_fw_program_factory.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <optional>
#include <tt-metalium/data_formats/bfloat16.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>
#include <vector>

#include "metal/common/kv_tile_ranges.hpp"
#include "metal/common/program_utils.hpp"
#include "metal/common/sdpa_item_math.hpp"
#include "sdpa_fw_config.hpp"
#include "sdpa_fw_device_operation.hpp"
#include "ttnn/operations/transformer/sdpa/device/sdpa_subblock_utils.hpp"

namespace {

constexpr auto kReaderKernelPath =
    "tt-train/sources/ttml/metal/ops/sdpa_fw/device/kernels/dataflow/sdpa_fw_reader_kernel.cpp";

constexpr auto kWriterKernelPath =
    "tt-train/sources/ttml/metal/ops/sdpa_fw/device/kernels/dataflow/sdpa_fw_writer_kernel.cpp";

constexpr auto kComputeKernelPath =
    "tt-train/sources/ttml/metal/ops/sdpa_fw/device/kernels/compute/sdpa_fw_compute_kernel.cpp";

// writer runtime args: the buffer addresses, then the work list
constexpr uint32_t kOutputBufferIdx = 0;
constexpr uint32_t kIntermediateBufferIdx = 1U;
constexpr uint32_t kWriterAddressArgs = kIntermediateBufferIdx + 1U;

// Kernel handles in the built Program: the push order of ProgramDescriptor::kernels. One compute kernel serves every
// core, which reads its item runs from the runtime args; override_runtime_arguments() touches the reader and the
// writer, and the compute kernel's key ranges.
constexpr uint32_t kReaderKernel = 0U;
constexpr uint32_t kWriterKernel = 1U;
constexpr uint32_t kComputeKernel = 2U;

const std::string kReturnIntermediates = "RETURN_INTERMEDIATES";
const std::string kUseAttnMaskDefKey = "USE_ATTN_MASK";
const std::string kCausalMaskDefKey = "CAUSAL_MASK";

const std::string kHasGateDefKey = "HAS_GATE";

}  // namespace

namespace ttml::metal::ops::sdpa_fw::device {

TTML_ASSERT_DESCRIPTOR_OVERRIDE(SDPAForwardDeviceOperation, SDPAForwardProgramFactory);
TTML_ASSERT_DESCRIPTOR_OVERRIDE(SDPAForwardDeviceOperation, SDPAForwardPerDeviceProgramFactory);

namespace {

// The program's shape, chunking and core count, from the op's arguments alone: create_descriptor() and
// override_runtime_arguments() both take it from here, so a cache hit walks the cores the miss gave work. Every input
// is in the program hash (the shapes, the mask type, the program config), so the pick is the same on a hit. Unset knobs
// follow the shape rule in sdpa_fw_config.cpp; the ring SDPA path builds the program directly, so the knobs are
// checked here as well as in validate. The cores with work are the first `num_cores` of the walk, core i being
// {i / num_cores_y, i % num_cores_y}.
struct SDPAForwardPlan {
    SDPAForwardShape shape;
    SDPAForwardChunks chunks;
    uint32_t num_available_cores;
    uint32_t num_cores;
    uint32_t num_cores_y;
};

SDPAForwardPlan plan_of(const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    auto* device = tensor_args.query.device();
    const auto grid = device->compute_with_storage_grid_size();
    const uint32_t num_available_cores = grid.x * grid.y;
    const SDPAForwardShape shape = shape_of(
        tensor_args.query,
        tensor_args.key,
        tensor_args.value,
        args.mask_type,
        args.has_gate,
        args.return_intermediates);
    const SDPAForwardChunks chunks =
        resolve_chunks(args.program_config, shape, available_l1_bytes(*device), num_available_cores);
    return SDPAForwardPlan{
        .shape = shape,
        .chunks = chunks,
        .num_available_cores = num_available_cores,
        .num_cores = std::min(num_available_cores, num_work_units(shape, chunks, num_available_cores)),
        .num_cores_y = static_cast<uint32_t>(grid.y)};
}

// Key-tile ranges (KV_RANGES): after the reader's buffer addresses and at the start of the compute kernel's args, the
// core's item count, then per item in work-list order the reader's two K/V step ranges (4 values) and the compute
// kernel's step count (their length). A Q chunk's steps cover the key ranges of all its query tile rows. The values
// change per call and are not in the program hash: override_runtime_arguments() rewrites them in place.
constexpr uint32_t kReaderRangeArgsBase = kReaderAddressArgs;  // the item count, then 4 values per item
constexpr uint32_t kComputeRangeArgsBase = 0U;                 // the item count, then 1 value per item

uint32_t num_items_of(const CoreItemRuns& runs) {
    uint32_t n = 0U;
    for (const auto& run : runs) {
        n += run.num_items;
    }
    return n;
}

// Writes one core's range args: the item count, then each item's (see above). Args is a vector on a program cache miss
// and the program's RuntimeArgsData on a hit.
template <typename ReaderArgs, typename ComputeArgs>
void write_step_range_args(
    const std::vector<uint32_t>& key_tile_ranges,
    const SDPAForwardPlan& plan,
    const CoreItemRuns& runs,
    ReaderArgs& reader_args,
    uint32_t reader_base,
    ComputeArgs& compute_args,
    uint32_t compute_base) {
    const uint32_t q_num_chunks = plan.shape.St / plan.chunks.Sq_chunk_t;
    const uint32_t num_steps = plan.shape.Kt / plan.chunks.Sk_chunk_t;
    const uint32_t num_items = num_items_of(runs);
    reader_args[reader_base++] = num_items;
    compute_args[compute_base++] = num_items;
    for (const auto& run : runs) {
        for (uint32_t item = run.first_item; item < run.first_item + run.num_items; ++item) {
            const uint32_t first_row = sdpa_items::first_row_tile_of(item, q_num_chunks, plan.chunks.Sq_chunk_t);
            const auto c = ttml::metal::row_block_step_ranges(
                key_tile_ranges, first_row, plan.chunks.Sq_chunk_t, plan.chunks.Sk_chunk_t, num_steps);
            for (const uint32_t value : c) {
                reader_args[reader_base++] = value;
            }
            compute_args[compute_base++] = ttml::metal::range_length(c);
        }
    }
}

// Runtime args: the buffer addresses (reader, writer), then with key ranges their args (see above), then the core's
// item runs for all three kernels: num_runs, (first_item, num_items) per run.
void assign_per_core_runtime_args(
    tt::tt_metal::ProgramDescriptor& desc,
    tt::tt_metal::Buffer* query_buffer,
    tt::tt_metal::Buffer* key_buffer,
    tt::tt_metal::Buffer* value_buffer,
    tt::tt_metal::Buffer* mask_buffer,
    tt::tt_metal::Buffer* gate_buffer,
    tt::tt_metal::Buffer* output_buffer,
    tt::tt_metal::Buffer* intermediates_buffer,
    const SDPAForwardPlan& plan,
    const std::vector<CoreItemRuns>& per_core_runs,
    const std::vector<uint32_t>& key_tile_ranges) {
    // The address slots are laid out by the same indices override_runtime_arguments() patches. An absent
    // optional tensor's buffer is null: RTArgList writes 0 for it, with no binding.
    std::array<tt::tt_metal::Buffer*, kReaderAddressArgs> reader_addresses{};
    reader_addresses[kReaderArgQuery] = query_buffer;
    reader_addresses[kReaderArgKey] = key_buffer;
    reader_addresses[kReaderArgValue] = value_buffer;
    reader_addresses[kReaderArgMask] = mask_buffer;
    reader_addresses[kReaderArgGate] = gate_buffer;
    std::array<tt::tt_metal::Buffer*, kWriterAddressArgs> writer_addresses{};
    writer_addresses[kOutputBufferIdx] = output_buffer;
    writer_addresses[kIntermediateBufferIdx] = intermediates_buffer;

    for_each_core(
        static_cast<uint32_t>(per_core_runs.size()),
        plan.num_cores_y,
        [&](const tt::tt_metal::CoreCoord& core, uint32_t i) {
            const auto& runs = per_core_runs[i];
            std::vector<uint32_t> work_args{static_cast<uint32_t>(runs.size())};
            for (const auto& run : runs) {
                work_args.push_back(run.first_item);
                work_args.push_back(run.num_items);
            }
            std::vector<uint32_t> reader_range_args;
            std::vector<uint32_t> compute_args;
            if (!key_tile_ranges.empty()) {
                const uint32_t num_items = num_items_of(runs);
                reader_range_args.resize(1U + ttml::metal::kRangeValuesPerRow * num_items);
                compute_args.resize(1U + num_items);
                write_step_range_args(
                    key_tile_ranges,
                    plan,
                    runs,
                    reader_range_args,
                    /*reader_base=*/0U,
                    compute_args,
                    kComputeRangeArgsBase);
            }

            tt::tt_metal::KernelDescriptor::RTArgList reader_args;
            for (tt::tt_metal::Buffer* buffer : reader_addresses) {
                reader_args.push_back(buffer);
            }
            reader_args.append(reader_range_args);
            reader_args.append(work_args);
            desc.kernels[kReaderKernel].emplace_runtime_args(core, reader_args);

            tt::tt_metal::KernelDescriptor::RTArgList writer_args;
            for (tt::tt_metal::Buffer* buffer : writer_addresses) {
                writer_args.push_back(buffer);
            }
            writer_args.append(work_args);
            desc.kernels[kWriterKernel].emplace_runtime_args(core, writer_args);

            compute_args.insert(compute_args.end(), work_args.begin(), work_args.end());
            desc.kernels[kComputeKernel].runtime_args.emplace_back(core, std::move(compute_args));
        });
}

}  // namespace

bool SDPAForwardProgramFactory::fits_tile_ranges(const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    const SDPAForwardPlan plan = plan_of(args, tensor_args);
    const auto per_core_runs = split_work(plan.shape, plan.chunks, plan.num_cores, plan.num_available_cores);
    return std::all_of(per_core_runs.begin(), per_core_runs.end(), [](const CoreItemRuns& runs) {
        return num_items_of(runs) <= ttml::metal::kMaxRangeRows;
    });
}

tt::tt_metal::ProgramDescriptor SDPAForwardProgramFactory::create_with_ranges(
    const operation_attributes_t& args,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& output,
    const std::vector<uint32_t>& key_tile_ranges) {
    // -------------------------------------------------------------------------
    // 1) Setup device, data formats, tile sizes, and compute split
    // -------------------------------------------------------------------------
    const auto& query = tensor_args.query;
    const auto& key = tensor_args.key;
    const auto& value = tensor_args.value;
    const auto& attn_mask = tensor_args.mask;
    const AttentionMaskType mask_type = args.mask_type;
    const auto& gate = tensor_args.gate;
    /*
    Shape note:
    Q: B x qNH x Sq x qE
    K: B x kNH x Sk x kE
    V: B x vNH x Sk x vE
    attn_mask: 1 x 1 x Sq x Sk
    */

    auto* device = query.device();

    tt::tt_metal::ProgramDescriptor desc;

    TT_FATAL(
        query.physical_volume() % tt::constants::TILE_WIDTH == 0 &&
            key.physical_volume() % tt::constants::TILE_WIDTH == 0 &&
            value.physical_volume() % tt::constants::TILE_WIDTH == 0,
        "Physical volume of input tensors must be multiple of TILE_WIDTH. Got query {}, key {}, value {}",
        query.physical_volume(),
        key.physical_volume(),
        value.physical_volume());

    const auto compute_with_storage_grid_size = device->compute_with_storage_grid_size();
    // The program config in tiles: Sq_chunk_t query tile-rows of heads_per_item heads are processed
    // together against one pass over K/V, Sk_chunk_t K/V tiles per step.
    const SDPAForwardPlan plan = plan_of(args, tensor_args);
    const SDPAForwardShape& shape = plan.shape;
    const uint32_t Sq_chunk_t = plan.chunks.Sq_chunk_t;
    const uint32_t Sk_chunk_t = plan.chunks.Sk_chunk_t;
    const uint32_t heads_per_item = plan.chunks.heads_per_item;
    const uint32_t rows = plan.chunks.rows();                         // tile-rows of one item
    const uint32_t heads_per_group = shape.q_heads / shape.kv_heads;  // Q heads that share one K/V head

    const float scale = 1.0F / std::sqrt(static_cast<float>(shape.qWt * tt::constants::TILE_WIDTH));
    const uint32_t scaler = std::bit_cast<uint32_t>(scale);
    // BF16 copy of the scale for the WH fused scale+exp path (SFPU multiplies P by a BF16
    // immediate there, while the LSE and the backward pass use the full FP32 scale). RNE
    // instead of `>> 16` truncation halves the worst-case rounding gap so it stays noise
    // rather than a systematic fw/bw mismatch. The conversion runs on host because the
    // kernel TU cannot see the host bfloat16 implementation.
    const uint32_t scaler_bf16 = fp32_to_bf16_bits_round_to_nearest_even(scale);
    const uint32_t minus_one = std::bit_cast<uint32_t>(-1.0F);  // used to transform mask from 1/0 to 0/-1
    const uint32_t custom_inf = std::bit_cast<uint32_t>(1e9F);  // used to transform mask from 0/-1 to 0/-1e9F

    const auto all_cores = tt::tt_metal::num_cores_to_corerangeset(plan.num_cores, compute_with_storage_grid_size);
    const std::vector<CoreItemRuns> per_core_runs =
        split_work(shape, plan.chunks, plan.num_cores, plan.num_available_cores);

    // DST is the register file the math unit computes in: 4 tiles per half in fp32 mode (8 in bf16);
    // the kernels run half-sync, so one pass gets one half.
    // Everything below is "how many tiles go through DST per pass":
    //   block_size     output tiles per pass in the element-wise loops, the accumulator rescale and the
    //                  finalize (one slot stays free for the broadcast factor they multiply by)
    //   qk_block_*     Q rows x K tiles per QK^T matmul_block call
    //   pv_block_*     Q rows x V feature tiles per PV matmul_block call
    //   sm_block_size  score tiles per pass of the exp step
    constexpr bool fp32_dest_acc_en = true;
    const uint32_t dst_size = fp32_dest_acc_en ? 4U : 8U;
    const uint32_t block_size = get_block_size(shape.vWt, dst_size - 1U);
    // The matmul rectangles come from ttnn's SDPA subblock search: the biggest h x w that fits DST and
    // tiles the rows x cols output.
    using ttnn::prim::detail::determine_largest_subblock_size;
    const auto [qk_block_h, qk_block_w] = determine_largest_subblock_size(rows, Sk_chunk_t, dst_size);
    const auto [pv_block_h, pv_block_w] = determine_largest_subblock_size(rows, shape.vWt, dst_size);
    const uint32_t sm_block_size = dst_size;

    // -------------------------------------------------------------------------
    // 2) Create the circular buffers
    // -------------------------------------------------------------------------

    // Depths and formats come from the CB plan in sdpa_fw_config.cpp, the same table l1_bytes summed when
    // resolve_chunks checked the L1 budget. The mask, gate and intermediates CBs are only created when the
    // config uses them (depth 0 otherwise).
    ttml::metal::push_cbs(desc, all_cores, cb_plan(cb_tiles(shape, plan.chunks)));

    // -------------------------------------------------------------------------
    // 3) Create reader/writer kernels
    // -------------------------------------------------------------------------

    auto* query_buffer = query.buffer();
    TT_FATAL(
        query_buffer->buffer_type() == ttnn::BufferType::DRAM,
        "Query buffer must be in DRAM. Query buffer of type {}",
        enchantum::to_string(query_buffer->buffer_type()));

    auto* key_buffer = key.buffer();
    TT_FATAL(
        key_buffer->buffer_type() == ttnn::BufferType::DRAM,
        "Key buffer must be in DRAM. Key buffer of type {}",
        enchantum::to_string(key_buffer->buffer_type()));

    auto* value_buffer = value.buffer();
    TT_FATAL(
        value_buffer->buffer_type() == ttnn::BufferType::DRAM,
        "Value buffer must be in DRAM. Value buffer of type {}",
        enchantum::to_string(value_buffer->buffer_type()));

    auto* mask_buffer = attn_mask.has_value() ? attn_mask.value().buffer() : nullptr;
    if (mask_buffer != nullptr) {
        TT_FATAL(
            mask_buffer->buffer_type() == ttnn::BufferType::DRAM,
            "Mask buffer must be in DRAM. Mask buffer of type {}",
            enchantum::to_string(mask_buffer->buffer_type()));
    }

    auto* gate_buffer = args.has_gate ? gate.value().buffer() : nullptr;
    if (gate_buffer != nullptr) {
        TT_FATAL(
            gate_buffer->buffer_type() == ttnn::BufferType::DRAM,
            "Gate buffer must be in DRAM. Gate buffer of type {}",
            enchantum::to_string(gate_buffer->buffer_type()));
    }

    auto* output_buffer = output.front().buffer();
    TT_FATAL(
        output_buffer->buffer_type() == ttnn::BufferType::DRAM,
        "Output buffer must be in DRAM. Output buffer of type {}",
        enchantum::to_string(output_buffer->buffer_type()));

    auto* intermediates_buffer = args.return_intermediates ? output.back().buffer() : nullptr;
    if (intermediates_buffer != nullptr) {
        TT_FATAL(
            intermediates_buffer->buffer_type() == ttnn::BufferType::DRAM,
            "Intermediates buffer must be in DRAM. Intermediates buffer of type {}",
            enchantum::to_string(intermediates_buffer->buffer_type()));
    }

    // configure defines
    std::map<std::string, std::string> defines;
    // setup defines for reduce
    // Compute kernel does not compile without these defines
    // LLK reduction uses define values as default template parameters
    defines["REDUCE_OP"] = "PoolType::SUM";
    defines["REDUCE_DIM"] = "ReduceDim::REDUCE_ROW";

    if (args.return_intermediates) {
        defines[kReturnIntermediates] = "1";
    }

    // Set defines based on mask type (mutually exclusive)
    switch (mask_type) {
        case AttentionMaskType::Causal: defines[kCausalMaskDefKey] = "1"; break;
        case AttentionMaskType::Arbitrary: defines[kUseAttnMaskDefKey] = "1"; break;
        case AttentionMaskType::None:
            // No mask define - kernel will just scale attention scores
            break;
    }

    if (args.has_gate) {
        defines[kHasGateDefKey] = "1";
    }

    if (!key_tile_ranges.empty()) {
        defines["KV_RANGES"] = "1";
    }

    // Per-arch math fidelity. Wormhole has HW bug TT #38306: HiFi4 + fp32_dest_acc + matmul_block
    // corrupts FP32 dest accumulation, so we use HiFi3 there. Blackhole is unaffected and uses HiFi4.
    const auto math_fidelity = (device->arch() == tt::ARCH::WORMHOLE_B0) ? tt::tt_metal::MathFidelity::HiFi3
                                                                         : tt::tt_metal::MathFidelity::HiFi4;

    // Reader compile-time arguments
    std::vector<uint32_t> reader_compile_args = {
        shape.qWt,        // num tile in inner dim in query/key (d_qk/TILE_W)
        shape.vWt,        // num tile in inner dim in value (d_v/TILE_W)
        shape.St,         // num tile in query seq len dim (Sq/TILE_H)
        shape.q_heads,    // number of heads in query
        heads_per_group,  // number of heads per group
        Sk_chunk_t,       // K/V tiles per inner-loop step
        Sq_chunk_t,       // query tile-rows per Q chunk
        heads_per_item,   // Q heads stacked in one item
        shape.Kt,         // num tile in key/value seq len dim (Sk/TILE_H)
    };
    tt::tt_metal::TensorAccessorArgs(query_buffer).append_to(reader_compile_args);
    tt::tt_metal::TensorAccessorArgs(key_buffer).append_to(reader_compile_args);
    tt::tt_metal::TensorAccessorArgs(value_buffer).append_to(reader_compile_args);
    tt::tt_metal::TensorAccessorArgs(mask_buffer).append_to(reader_compile_args);
    tt::tt_metal::TensorAccessorArgs(gate_buffer).append_to(reader_compile_args);

    // Kernels are pushed in the order of the k*Kernel handles: reader, writer, compute.
    desc.kernels.push_back(make_reader_kernel_descriptor(
        all_cores, /* reader_compile_args */ reader_compile_args, defines, kReaderKernelPath));

    std::vector<uint32_t> writer_compile_args = {
        shape.vWt,       // num tile in inner dim in output/value (d_v/TILE_W)
        shape.St,        // num tile in query seq len dim (Sq/TILE_H)
        shape.q_heads,   // number of heads in query
        Sq_chunk_t,      // query tile-rows per Q chunk
        heads_per_item,  // Q heads stacked in one item
    };
    tt::tt_metal::TensorAccessorArgs(output_buffer).append_to(writer_compile_args);
    tt::tt_metal::TensorAccessorArgs(intermediates_buffer).append_to(writer_compile_args);
    desc.kernels.push_back(make_writer_kernel_descriptor(
        all_cores, /* writer_compile_args */ writer_compile_args, defines, kWriterKernelPath));

    // -------------------------------------------------------------------------
    // 4) Create compute kernels
    // -------------------------------------------------------------------------

    // UnpackToDestFp32 for mm_out accum buffers and broadcast scratch:
    // copy_tile from these CBs bypasses SrcA and DMAs directly to DST at full FP32.
    // Only SFPU operations (mul_binary_tile, etc.) may be used on data loaded this way.
    auto create_unpack_to_dest_mode = []() {
        std::vector<tt::tt_metal::UnpackToDestMode> mode(NUM_CIRCULAR_BUFFERS, tt::tt_metal::UnpackToDestMode::Default);
        mode[kPrevMmOutCbIndex] = tt::tt_metal::UnpackToDestMode::UnpackToDestFp32;
        mode[kCurMmOutCbIndex] = tt::tt_metal::UnpackToDestMode::UnpackToDestFp32;
        // The running exp sums, so they are rescaled, reduced and read back as exactly as the output accumulator. The
        // rescale factor (c_10) keeps the default mode: both rescales read it through SrcB, so the sum and the
        // accumulator get the same factor.
        mode[kPrevSumExpCbIndex] = tt::tt_metal::UnpackToDestMode::UnpackToDestFp32;
        mode[kCurSumExpCbIndex] = tt::tt_metal::UnpackToDestMode::UnpackToDestFp32;
        return mode;
    };

    const std::vector<uint32_t> compute_compile_args = {
        block_size,      // output tiles per DST pass in the element-wise loops
        shape.qWt,       // num tile in inner dim in query/key (d_qk/TILE_W)
        shape.vWt,       // num tile in inner dim in value (d_v/TILE_W)
        shape.St,        // query seq len / TILE_H
        scaler,          // 1/sqrt(d) softmax scale, fp32 bits
        scaler_bf16,     // BF16 (RNE) scale for the WH fused scale+exp path
        minus_one,       // used to transform mask from 1/0 to 0/-1
        custom_inf,      // used to transform mask from 0/-1 to 0/-1e9F
        Sq_chunk_t,      // query tile-rows per Q chunk
        Sk_chunk_t,      // K/V tiles per inner-loop step
        qk_block_h,      // item rows per QK^T matmul_block call
        qk_block_w,      // K tiles per QK^T matmul_block call
        pv_block_h,      // item rows per PV matmul_block call
        pv_block_w,      // V feature tiles per PV matmul_block call
        sm_block_size,   // score tiles per DST pass in the exp step
        heads_per_item,  // Q heads stacked in one item
        shape.Kt,        // key/value seq len / TILE_H
    };
    desc.kernels.push_back(make_compute_kernel_descriptor(
        all_cores,
        compute_compile_args,
        defines,
        kComputeKernelPath,
        fp32_dest_acc_en,
        create_unpack_to_dest_mode(),
        math_fidelity,
        /*math_approx_mode=*/false));

    // -------------------------------------------------------------------------
    // 5) Assign runtime args for each core
    // -------------------------------------------------------------------------
    // On a cache hit override_runtime_arguments() rewrites the buffer addresses (the kReaderArg* and k*BufferIdx
    // slots) on the reader and the writer, and the key ranges. The item runs follow from the plan, which the program
    // hash keys on.
    assign_per_core_runtime_args(
        desc,
        query_buffer,
        key_buffer,
        value_buffer,
        mask_buffer,
        gate_buffer,
        output_buffer,
        intermediates_buffer,
        plan,
        per_core_runs,
        key_tile_ranges);

    // -------------------------------------------------------------------------
    // 6) Return the program descriptor
    // -------------------------------------------------------------------------
    return desc;
}

void SDPAForwardProgramFactory::override_with_ranges(
    tt::tt_metal::Program& program,
    const operation_attributes_t& operation_attributes,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& tensor_return_value,
    const std::vector<uint32_t>& key_tile_ranges) {
    const auto* query_buffer = tensor_args.query.buffer();
    const auto* key_buffer = tensor_args.key.buffer();
    const auto* value_buffer = tensor_args.value.buffer();
    const auto* mask_buffer = tensor_args.mask.has_value() ? tensor_args.mask.value().buffer() : nullptr;
    const auto* gate_buffer = tensor_args.gate.has_value() ? tensor_args.gate.value().buffer() : nullptr;
    const auto* output_buffer = tensor_return_value.front().buffer();
    const auto* intermediates_buffer =
        operation_attributes.return_intermediates ? tensor_return_value.back().buffer() : nullptr;

    // The item runs stay as create_descriptor() wrote them; plan_of() gives the same cores with work.
    const SDPAForwardPlan plan = plan_of(operation_attributes, tensor_args);

    // The address arguments, and below the key ranges; tile counts remain the same as in create_descriptor().
    auto& reader_runtime_args = tt::tt_metal::GetRuntimeArgs(program, kReaderKernel);
    auto& writer_runtime_args = tt::tt_metal::GetRuntimeArgs(program, kWriterKernel);

    for_each_core(plan.num_cores, plan.num_cores_y, [&](const tt::tt_metal::CoreCoord& core) {
        // Update input buffers for the reader kernel
        {
            auto& runtime_args = reader_runtime_args[core.x][core.y];
            runtime_args[kReaderArgQuery] = query_buffer->address();
            runtime_args[kReaderArgKey] = key_buffer->address();
            runtime_args[kReaderArgValue] = value_buffer->address();
            // For causal mask, mask is generated on-chip (mask_buffer is nullptr)
            // For DRAM mask, use actual mask buffer address
            runtime_args[kReaderArgMask] = get_address_or_zero(mask_buffer);
            runtime_args[kReaderArgGate] = get_address_or_zero(gate_buffer);
        }

        // Update output buffer for the writer kernel
        {
            auto& runtime_args = writer_runtime_args[core.x][core.y];
            runtime_args[kOutputBufferIdx] = output_buffer->address();
            runtime_args[kIntermediateBufferIdx] = get_address_or_zero(intermediates_buffer);
        }
    });

    // Key ranges change per call (they are not in the program hash): validate them and rewrite each core's range
    // args. The plan, and so each core's items, is the one create_with_ranges() used.
    if (!key_tile_ranges.empty()) {
        ttml::metal::validate_tile_ranges(key_tile_ranges, plan.shape.St, plan.shape.Kt, "SDPAForward");
        const std::vector<CoreItemRuns> per_core_runs =
            split_work(plan.shape, plan.chunks, plan.num_cores, plan.num_available_cores);
        auto& compute_runtime_args = tt::tt_metal::GetRuntimeArgs(program, kComputeKernel);
        for_each_core(plan.num_cores, plan.num_cores_y, [&](const tt::tt_metal::CoreCoord& core, uint32_t i) {
            write_step_range_args(
                key_tile_ranges,
                plan,
                per_core_runs[i],
                reader_runtime_args[core.x][core.y],
                kReaderRangeArgsBase,
                compute_runtime_args[core.x][core.y],
                kComputeRangeArgsBase);
        });
    }
}

tt::tt_metal::ProgramDescriptor SDPAForwardProgramFactory::create_descriptor(
    const operation_attributes_t& args, const tensor_args_t& tensor_args, tensor_return_value_t& output) {
    return create_with_ranges(args, tensor_args, output, ttml::metal::shared_tile_ranges(args.key_tile_ranges));
}

void SDPAForwardProgramFactory::override_runtime_arguments(
    tt::tt_metal::Program& program,
    const operation_attributes_t& args,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& output,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_coordinate*/) {
    override_with_ranges(program, args, tensor_args, output, ttml::metal::shared_tile_ranges(args.key_tile_ranges));
}

tt::tt_metal::ProgramDescriptor SDPAForwardPerDeviceProgramFactory::create_descriptor(
    const operation_attributes_t& args,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& output,
    const std::optional<ttnn::MeshCoordinate>& mesh_coordinate) {
    return SDPAForwardProgramFactory::create_with_ranges(
        args,
        tensor_args,
        output,
        ttml::metal::tile_ranges_of_device(args.key_tile_ranges, mesh_coordinate, tensor_args.query.device()->shape()));
}

void SDPAForwardPerDeviceProgramFactory::override_runtime_arguments(
    tt::tt_metal::Program& program,
    const operation_attributes_t& args,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& output,
    const std::optional<ttnn::MeshCoordinate>& mesh_coordinate) {
    SDPAForwardProgramFactory::override_with_ranges(
        program,
        args,
        tensor_args,
        output,
        ttml::metal::tile_ranges_of_device(args.key_tile_ranges, mesh_coordinate, tensor_args.query.device()->shape()));
}

}  // namespace ttml::metal::ops::sdpa_fw::device
