// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/experimental/quasar/matmul/device/factory/matmul_multicore_reuse_mcast_1d_program_factory.hpp"
#include "ttnn/operations/experimental/quasar/matmul/device/utilities/matmul_utilities.hpp"
#include <algorithm>
#include <limits>
#include <utility>

#include "hostdevcommon/common_values.hpp"
#include <tt-metalium/execution/slow_dispatch.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/discovery/hal.hpp>

#include "ttnn/operations/eltwise/unary/common/unary_op_types.hpp"
#include "ttnn/operations/compute_throttle_utils.hpp"
#include "ttnn/operations/ccl/ccl_op_fusion.hpp"
#include "ttnn/tensor/shape/shape.hpp"
#include "ttnn/operations/experimental/quasar/matmul/shared_with_host/activation_type.hpp"

#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/kernel_spec.hpp>
#include <tt-metalium/workload/specification/dataflow_buffer_spec.hpp>
#include <tt-metalium/workload/specification/semaphore_spec.hpp>
#include <tt-metalium/workload/specification/tensor_parameter.hpp>
#include <tt-metalium/vocabulary/node_coord.hpp>
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"

using namespace tt;
using namespace tt::tt_metal;

using ttnn::operations::unary::UnaryOpType;
using ttnn::operations::unary::UnaryWithParam;

using tt::tt_metal::CBDescriptor;
using tt::tt_metal::CBFormatDescriptor;
using tt::tt_metal::ComputeConfigDescriptor;
using tt::tt_metal::DataMovementConfigDescriptor;
using tt::tt_metal::KernelDescriptor;
using tt::tt_metal::MeshTensor;
using tt::tt_metal::ProgramDescriptor;

namespace ttnn::prim::qsr {

namespace reuse_mcast_1d_optimized_helpers {

uint32_t get_preferred_noc(
    const ttnn::CoreCoord src,
    const ttnn::CoreCoord dst,
    const tt_metal::distributed::MeshDevice& device,
    const bool use_dedicated_noc = false) {
    /*
        NOC0: Preferred +x -> +y
        NOC1: Preferred -y -> -x
    */

    uint32_t src_x = src.x, src_y = src.y;
    uint32_t dst_x = dst.x, dst_y = dst.y;

    uint32_t MAX_X = device.grid_size().x;
    uint32_t MAX_Y = device.grid_size().y;

    // Get the wrapped distances
    uint32_t dist_right = src_x <= dst_x ? dst_x - src_x : MAX_X - src_x + dst_x;
    uint32_t dist_left = src_x < dst_x ? src_x + MAX_X - dst_x : src_x - dst_x;

    uint32_t dist_bottom = src_y <= dst_y ? dst_y - src_y : MAX_Y - src_y + dst_y;
    uint32_t dist_top = src_y < dst_y ? src_y + MAX_Y - dst_y : src_y - dst_y;

    uint32_t dist_noc_0 = dist_right + dist_bottom;
    uint32_t dist_noc_1 = dist_top + dist_left;

    uint32_t noc = dist_noc_0 < dist_noc_1 ? 0 : 1;

    // Debug print if needed
    // std::cout << "src: (" << src_x << ", " << src_y << "), dst: (" << dst_x << ", " << dst_y << "), noc: " << noc <<
    // std::endl;

    return use_dedicated_noc ? 1 : noc;
}

MatmulMultiCoreReuseMcast1DProgramFactory::shared_variables_t process_mcast_in0_program_and_create_override_variables(
    tt_metal::Program& program,
    const ttnn::Tensor& a,
    const tt_metal::distributed::MeshDevice& device,
    tt::tt_metal::MathFidelity math_fidelity,
    bool fp32_dest_acc_en,
    bool math_approx_mode,
    bool packer_l1_acc,
    CoreCoord compute_with_storage_grid_size,
    ttnn::operations::compute_throttle_utils::ThrottleLevel throttle_level,
    uint32_t B,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    bool bcast_batch,
    bool transpose_a,
    bool transpose_b,
    uint32_t in0_block_w,
    uint32_t out_subblock_h,
    uint32_t out_subblock_w,
    uint32_t out_block_h,
    uint32_t out_block_w,
    uint32_t per_core_M,
    uint32_t per_core_N,
    std::optional<UnaryWithParam> fused_activation,
    const MeshTensor& in0_tensor,
    const MeshTensor& in1_tensor,
    ttsl::optional_reference<const MeshTensor> bias_tensor,
    const MeshTensor& out_tensor,
    const tt::tt_metal::Tile& in0_tile,
    const tt::tt_metal::Tile& in1_tile,
    const tt::tt_metal::Tile& bias_tile,
    const tt::tt_metal::Tile& output_tile,
    tt::DataFormat in0_data_format,
    tt::DataFormat in1_data_format,
    tt::DataFormat bias_data_format,
    tt::DataFormat output_data_format,
    bool in0_is_sharded,
    bool in1_is_sharded,
    bool bias_is_sharded,
    bool output_is_sharded,
    bool untilize_out,
    std::optional<ttnn::experimental::ccl::MatmulFusedOpSignaler>& fused_op_signaler,
    bool row_broadcast_bias = true,
    CoreCoord sub_device_start_core = {0, 0}) {
    using tt::tt_metal::num_cores_to_corerangeset_in_subcoregrids;

    // currently only support transpose of the full tile
    bool in0_transpose_tile = in0_tile.get_transpose_of_faces() && in0_tile.get_transpose_within_face();
    bool in1_transpose_tile = in1_tile.get_transpose_of_faces() && in1_tile.get_transpose_within_face();

    bool fuse_op = fused_op_signaler.has_value();

    uint32_t num_blocks = K / in0_block_w;
    // Only enable packer l1 accumulation when there are spills, otherwise
    // unnecessary overhead for reconfigs are added
    bool packer_l1_acc_en = packer_l1_acc && num_blocks > 1;

    // if fp32 enabled then we pack fp32 in l1, if not, then we pack fp16 in l1
    tt::DataFormat interm0_data_format = operations::experimental::quasar::matmul::utilities::get_interm_data_format(
        packer_l1_acc_en, fp32_dest_acc_en, output_data_format);

    uint32_t in0_single_tile_size = in0_tile.get_tile_size(in0_data_format);
    uint32_t in1_single_tile_size = in1_tile.get_tile_size(in1_data_format);
    uint32_t bias_single_tile_size = bias_tile.get_tile_size(bias_data_format);
    uint32_t output_single_tile_size = output_tile.get_tile_size(output_data_format);
    uint32_t interm0_single_tile_size = output_tile.get_tile_size(interm0_data_format);

    // A sharded output can share its region with the partials only when the core computes a single output
    // block: spill and reload advance the region's pointers by one block, which only wraps back to the start
    // when the region holds exactly one block (#58046).
    bool do_not_inplace_interm0_out_CB = output_is_sharded && (per_core_M != out_block_h || per_core_N != out_block_w);

    uint32_t in0_block_h = out_block_h;
    uint32_t in1_block_w = out_block_w;
    uint32_t in0_num_blocks_y = per_core_M / out_block_h;
    uint32_t in1_num_blocks_x = per_core_N / out_block_w;
    uint32_t out_num_blocks_x = in1_num_blocks_x;
    uint32_t out_num_blocks_y = in0_num_blocks_y;

    uint32_t in0_block_tiles = in0_block_h * in0_block_w;
    uint32_t in0_CB_tiles = in0_block_tiles;
    if (B * num_blocks > 1) {
        in0_CB_tiles *= operations::experimental::quasar::matmul::utilities::MCAST_INPUT_BUFFERING_DEPTH;
    }
    // Interleaved tiles are laid out in L1 at the NOC-aligned DRAM page stride (see get_interleaved_tile_stride);
    // tensor-backed sharded operands keep their natural stride.
    const uint32_t in0_aligned_tile_size =
        in0_is_sharded ? in0_single_tile_size
                       : operations::experimental::quasar::matmul::utilities::get_interleaved_tile_stride(
                             device, in0_single_tile_size);
    const uint32_t in1_aligned_tile_size =
        in1_is_sharded ? in1_single_tile_size
                       : operations::experimental::quasar::matmul::utilities::get_interleaved_tile_stride(
                             device, in1_single_tile_size);
    uint32_t in0_CB_size = in0_CB_tiles * in0_aligned_tile_size;

    uint32_t in2_block_tiles = 0;
    uint32_t in0_shard_width_in_tiles = 0;
    uint32_t in0_shard_height_in_tiles = 0;
    if (in0_is_sharded) {
        in0_shard_width_in_tiles = in0_tensor.shard_spec()->shape[1] / in0_tile.get_width();
        in0_shard_height_in_tiles = in0_tensor.shard_spec()->shape[0] / in0_tile.get_height();
        in2_block_tiles = per_core_M * in0_shard_width_in_tiles;
    }
    uint32_t in2_CB_tiles = in2_block_tiles;
    uint32_t in2_CB_size = in2_CB_tiles * in0_single_tile_size;

    uint32_t in1_block_tiles = out_block_w * in0_block_w;
    uint32_t in1_CB_tiles = in1_block_tiles;
    if (B * num_blocks > 1) {
        in1_CB_tiles *= operations::experimental::quasar::matmul::utilities::MCAST_INPUT_BUFFERING_DEPTH;
    }
    if (in1_is_sharded) {
        uint32_t in1_shard_height_in_tiles = in1_tensor.shard_spec()->shape[0] / in1_tile.get_height();
        in1_CB_tiles = per_core_N * in1_shard_height_in_tiles;
    }

    uint32_t in1_CB_size = in1_CB_tiles * in1_aligned_tile_size;

    uint32_t out_block_tiles = out_block_h * out_block_w;
    uint32_t out_shard_tiles = per_core_M * per_core_N;
    uint32_t out_CB_tiles = out_block_tiles;  // No double buffer
    if (output_is_sharded) {
        out_CB_tiles = out_shard_tiles;
    }
    uint32_t out_CB_size = out_CB_tiles * output_single_tile_size;
    uint32_t interm0_CB_tiles = out_block_tiles;  // No double buffer
    uint32_t interm0_CB_size = interm0_CB_tiles * interm0_single_tile_size;

    uint32_t in3_block_tiles = out_block_w;
    uint32_t in3_CB_tiles = in3_block_tiles;  // No double buffer
    const uint32_t bias_aligned_tile_size =
        bias_is_sharded
            ? bias_single_tile_size
            : operations::experimental::quasar::matmul::utilities::get_interleaved_tile_stride(bias_single_tile_size);
    uint32_t in3_CB_size = in3_CB_tiles * bias_aligned_tile_size;

    CoreCoord start_core = sub_device_start_core;
    uint32_t start_core_x = start_core.x;
    uint32_t start_core_y = start_core.y;
    uint32_t num_cores_c = compute_with_storage_grid_size.x;

    // The matmul region is the rectangle of size `compute_with_storage_grid_size`
    // anchored at `start_core`. Callers must ensure this rectangle lies entirely
    // within the active sub-device's worker cores (validated upstream). Using a
    // CoreRangeSet here lets num_cores_to_corerangeset_in_subcoregrids honour the
    // start offset when the sub-device is not anchored at (0, 0).
    CoreRangeSet matmul_core_rect(CoreRange(
        start_core,
        CoreCoord(
            start_core_x + compute_with_storage_grid_size.x - 1, start_core_y + compute_with_storage_grid_size.y - 1)));

    uint32_t num_blocks_y = ((M - 1) / per_core_M) + 1;
    uint32_t num_blocks_x = ((N - 1) / per_core_N) + 1;
    uint32_t num_blocks_total = num_blocks_y * num_blocks_x;
    uint32_t num_cores_with_work = num_blocks_total;

    // mcast_in0 broadcasts a single M-block across all cores; only the start_core gets in0 sender
    // runtime args (with output_idx_y == 0), so M must fit within per_core_M.
    TT_FATAL(
        num_blocks_y == 1,
        "matmul_multicore_reuse_mcast_1d requires num_blocks_y == 1 (M <= per_core_M) for mcast_in0. "
        "Got M={}, per_core_M={}, num_blocks_y={}.",
        M,
        per_core_M,
        num_blocks_y);

    uint32_t in0_sender_num_cores = in0_is_sharded ? a.shard_spec().value().grid.num_cores() : 1;
    uint32_t num_cores = in0_is_sharded ? std::max(num_cores_with_work, in0_sender_num_cores) : num_cores_with_work;

    constexpr bool row_major = true;
    CoreRangeSet all_cores =
        num_cores_to_corerangeset_in_subcoregrids(start_core, num_cores, matmul_core_rect, row_major);

    CoreRangeSet in0_mcast_sender_cores =
        num_cores_to_corerangeset_in_subcoregrids(start_core, in0_sender_num_cores, matmul_core_rect, row_major);
    CoreCoord in0_mcast_sender_cores_grid = in0_mcast_sender_cores.bounding_box().grid_size();

    CoreRangeSet all_cores_with_work =
        num_cores_to_corerangeset_in_subcoregrids(start_core, num_cores_with_work, matmul_core_rect, row_major);
    CoreRange in0_mcast_receiver_cores_bounding_box = all_cores_with_work.bounding_box();
    uint32_t in0_mcast_receiver_num_cores = in0_mcast_receiver_cores_bounding_box.size();  // always mcast to full grid
    uint32_t in0_mcast_receiver_num_dests = std::min(
        in0_mcast_receiver_num_cores,
        num_cores);  // should always be number of cores in receiver grid up to number of active cores

    CoreRangeSet in0_mcast_cores_with_work_and_in_receiver_grid;
    CoreRangeSet in0_mcast_cores_without_work_and_in_receiver_grid;
    CoreRangeSet in0_mcast_cores_without_work_and_not_in_receiver_grid;
    CoreRangeSet in0_mcast_receivers;
    std::vector<uint32_t> in0_mcast_noc_x;
    std::vector<uint32_t> in0_mcast_noc_y;
    if (in0_is_sharded) {
        in0_mcast_cores_with_work_and_in_receiver_grid = all_cores_with_work;

        if (in0_mcast_receiver_num_dests > num_cores_with_work) {
            const uint32_t in0_mcast_cores_without_work_and_in_receiver_grid_num_cores =
                in0_mcast_receiver_num_dests - num_cores_with_work;
            uint32_t core_idx_x = num_cores_with_work % num_cores_c;
            uint32_t core_idx_y = num_cores_with_work / num_cores_c;
            CoreCoord start_core = {(std::size_t)start_core_x + core_idx_x, (std::size_t)start_core_y + core_idx_y};
            in0_mcast_cores_without_work_and_in_receiver_grid = num_cores_to_corerangeset_in_subcoregrids(
                start_core, in0_mcast_cores_without_work_and_in_receiver_grid_num_cores, matmul_core_rect, row_major);
        }

        if (in0_sender_num_cores > in0_mcast_receiver_num_dests) {
            const uint32_t in0_mcast_cores_without_work_and_not_in_receiver_grid_num_cores =
                in0_sender_num_cores - in0_mcast_receiver_num_dests;
            uint32_t core_idx_x = in0_mcast_receiver_num_dests % num_cores_c;
            uint32_t core_idx_y = in0_mcast_receiver_num_dests / num_cores_c;
            CoreCoord start_core = {(std::size_t)start_core_x + core_idx_x, (std::size_t)start_core_y + core_idx_y};
            in0_mcast_cores_without_work_and_not_in_receiver_grid = num_cores_to_corerangeset_in_subcoregrids(
                start_core,
                in0_mcast_cores_without_work_and_not_in_receiver_grid_num_cores,
                matmul_core_rect,
                row_major);
        }

        in0_mcast_noc_x.reserve(in0_mcast_sender_cores_grid.x);
        in0_mcast_noc_y.reserve(in0_mcast_sender_cores_grid.y);
        for (uint32_t core_idx_x = 0; core_idx_x < in0_mcast_sender_cores_grid.x; ++core_idx_x) {
            in0_mcast_noc_x.push_back(
                device.worker_core_from_logical_core({start_core_x + core_idx_x, start_core_y}).x);
        }
        for (uint32_t core_idx_y = 0; core_idx_y < in0_mcast_sender_cores_grid.y; ++core_idx_y) {
            in0_mcast_noc_y.push_back(
                device.worker_core_from_logical_core({start_core_x, start_core_y + core_idx_y}).y);
        }
    } else {
        in0_mcast_cores_with_work_and_in_receiver_grid = CoreRangeSet({CoreRange(start_core, start_core)});
        if (in0_mcast_receiver_num_cores > 1) {
            // Check against the actual rectangle width (instead of bare grid_size.x-1) so that
            // sub-devices anchored away from (0, 0) wrap correctly.
            auto receiver_start_core = compute_with_storage_grid_size.x > 1 ? CoreCoord{start_core.x + 1, start_core.y}
                                                                            : CoreCoord{start_core.x, start_core.y + 1};
            in0_mcast_receivers = num_cores_to_corerangeset_in_subcoregrids(
                receiver_start_core, num_cores - 1, matmul_core_rect, row_major);
        }
    }

    // Mcast args
    auto in0_mcast_sender_semaphore_id = tt_metal::CreateSemaphore(program, all_cores, INVALID);
    auto in0_mcast_receiver_semaphore_id = tt_metal::CreateSemaphore(program, all_cores, INVALID);

    CoreCoord top_left_core = in0_mcast_receiver_cores_bounding_box.start_coord;
    CoreCoord bottom_right_core = in0_mcast_receiver_cores_bounding_box.end_coord;
    auto top_left_core_physical = device.worker_core_from_logical_core(top_left_core);
    auto bottom_right_core_physical = device.worker_core_from_logical_core(bottom_right_core);

    uint32_t in0_num_subblocks = (out_block_h / out_subblock_h);
    uint32_t in0_block_num_tiles = out_subblock_h * in0_block_w * in0_num_subblocks;
    const auto& a_shape_logical =
        operations::experimental::quasar::matmul::utilities::get_matmul_tensor_logical_shape(a, transpose_a);
    // When transpose_a is true, the K dimension maps to the row dimension of the raw tile,
    // which is already zero-padded during tile layout conversion. pad_last_ktile operates on
    // columns, so applying it would incorrectly zero valid data that becomes output rows
    // after the compute kernel transposes the tile.
    const auto in0_last_ktile_w = transpose_a ? 0 : a_shape_logical[-1] % in0_tile.get_width();
    const auto in0_last_ktile_h = transpose_a ? a_shape_logical[-1] % in0_tile.get_width() : 0;
    TT_FATAL(
        in0_last_ktile_w == 0 || in0_last_ktile_h == 0,
        "At most one of in0_last_ktile_w ({}) and in0_last_ktile_h ({}) can be non-zero",
        in0_last_ktile_w,
        in0_last_ktile_h);

    const auto& a_padded_shape =
        operations::experimental::quasar::matmul::utilities::get_matmul_tensor_padded_shape(a, transpose_a);
    const uint32_t M_per_batch = a_padded_shape[-2] / in0_tile.get_height();
    const auto [in0_tensor_stride_w, in0_tensor_stride_h] =
        operations::experimental::quasar::matmul::utilities::get_in0_transpose_strides(M, M_per_batch, transpose_a, K);
    const auto in0_tensor_next_block_stride = in0_block_w * in0_tensor_stride_w;
    const auto in0_tensor_next_h_dim_block_stride = in0_block_h * in0_tensor_stride_h;
    const auto in0_tensor_start_tile_id_stride = per_core_M * in0_tensor_stride_h;

    const auto in1_tensor_stride_w = transpose_b ? K : 1;
    const auto in1_tensor_stride_h = transpose_b ? 1 : N;
    const auto in1_tensor_next_block_stride = in0_block_w * in1_tensor_stride_h;
    const auto in1_tensor_next_w_dim_block_stride = in1_block_w * in1_tensor_stride_w;
    const auto in1_tensor_start_tile_id_stride = per_core_N * in1_tensor_stride_w;

    std::vector<uint32_t> in0_sender_compile_time_args;
    if (in0_is_sharded) {
        in0_sender_compile_time_args = {
            (std::uint32_t)1,  // core_has_output_block_work
            (std::uint32_t)1,  // core_in_in0_receiver_mcast_grid

            (std::uint32_t)in0_block_num_tiles,                         // in0_block_num_tiles
            (std::uint32_t)in0_block_num_tiles * in0_single_tile_size,  // in0_block_size_bytes
            (std::uint32_t)in0_last_ktile_w,
            (std::uint32_t)in0_last_ktile_h,

            // in0/in1 common args
            (std::uint32_t)num_blocks,        // num_blocks
            (std::uint32_t)out_num_blocks_x,  // num_blocks_x
            (std::uint32_t)out_num_blocks_y,  // num_blocks_y
            // in0 mcast args
            (std::uint32_t)in0_mcast_sender_semaphore_id,
            (std::uint32_t)in0_mcast_receiver_semaphore_id,
            (std::uint32_t)in0_mcast_receiver_num_dests,  // in0_mcast_num_dests
            (std::uint32_t)in0_mcast_receiver_num_cores,  // in0_mcast_num_cores
            (std::uint32_t)(in0_mcast_sender_cores_grid.x),
            (std::uint32_t)(in0_mcast_sender_cores_grid.y),
            (std::uint32_t)(false),
            (std::uint32_t)(in0_shard_width_in_tiles),
            (std::uint32_t)(in0_shard_height_in_tiles),
            (std::uint32_t)(in0_block_w),
            (std::uint32_t)in0_block_h,  // in0_block_h

            // batch args
            (std::uint32_t)B  // batch
        };
    } else {
        in0_sender_compile_time_args = {
            // in0 tensor args
            (std::uint32_t)in0_tensor_stride_w,
            (std::uint32_t)in0_tensor_stride_h,
            (std::uint32_t)in0_tensor_next_block_stride,
            (std::uint32_t)in0_tensor_next_h_dim_block_stride,
            // in0 block args
            (std::uint32_t)in0_block_w,          // in0_block_w
            (std::uint32_t)in0_block_h,          // in0_block_h
            (std::uint32_t)in0_block_num_tiles,  // in0_block_num_tiles
            (std::uint32_t)in0_last_ktile_w,
            (std::uint32_t)in0_last_ktile_h,
            (std::uint32_t)false,  // extract_shard_sub_blocks (not used for interleaved)
            (std::uint32_t)0,      // shard_width_in_tiles (not used for interleaved)
            (std::uint32_t)0,      // shard_height_in_tiles (not used for interleaved)
            // in0/in1 common args
            (std::uint32_t)num_blocks,        // num_blocks
            (std::uint32_t)out_num_blocks_x,  // num_blocks_x
            (std::uint32_t)out_num_blocks_y,  // num_blocks_y
            // in0 mcast args
            (std::uint32_t)in0_mcast_sender_semaphore_id,
            (std::uint32_t)in0_mcast_receiver_semaphore_id,
            (std::uint32_t)num_cores - 1,                     // in0_mcast_num_dests
            (std::uint32_t)in0_mcast_receiver_num_cores - 1,  // in0_mcast_num_cores
            // batch args
            (std::uint32_t)M * K,  // MtKt
            (std::uint32_t)B,      // batch
            (std::uint32_t)B,      // batch
            (std::uint32_t)false,  // reuse_in0_in_CB
            // sparsity args
            (std::uint32_t)0,     // batchB
            (std::uint32_t)0,     // sparsity_pagesize (placeholder since sparsity not used in this case)
            (std::uint32_t)true,  // bcast_A
            (std::uint32_t)false  // get_batch_from_reader
        };
    }
    in0_sender_compile_time_args.push_back((std::uint32_t)(fuse_op && fused_op_signaler->is_all_gather()));
    tt::tt_metal::TensorAccessorArgs(in0_tensor).append_to(in0_sender_compile_time_args);
    tt::tt_metal::TensorAccessorArgs().append_to(in0_sender_compile_time_args);  // placeholder for sparsity
    in0_sender_compile_time_args.push_back((std::uint32_t)0);  // num_batch_compute (unused, sparsity disabled)

    std::vector<uint32_t> in1_sender_writer_compile_time_args = {
        // READER
        // in1 tensor args
        (std::uint32_t)in1_tensor_stride_w,
        (std::uint32_t)in1_tensor_stride_h,
        (std::uint32_t)in1_tensor_next_block_stride,
        (std::uint32_t)in1_tensor_next_w_dim_block_stride,
        // in1 block args
        (std::uint32_t)in1_block_w,                // in1_block_w
        (std::uint32_t)in0_block_w,                // in1_block_h
        (std::uint32_t)in1_block_w * in0_block_w,  // in1_block_num_tiles
        // in0/in1 common args
        (std::uint32_t)num_blocks,        // num_blocks
        (std::uint32_t)out_num_blocks_x,  // out_num_blocks_x
        (std::uint32_t)out_num_blocks_y,  // out_num_blocks_y
        // in1 mcast args
        (std::uint32_t)0,
        (std::uint32_t)0,
        (std::uint32_t)0,  // in1_mcast_num_dests
        (std::uint32_t)0,  // in1_mcast_num_cores
        // batch args
        (std::uint32_t)K * N,        // KtNt
        (std::uint32_t)B,            // batch
        (std::uint32_t)bcast_batch,  // bcast_B
        // sparsity args
        (std::uint32_t)0,  // batchB
        (std::uint32_t)0,  // sparsity_pagesize (placeholder since sparsity not used in this case)

        // WRITER
        // out tensor args
        (std::uint32_t)1,                   // out_tensor_stride_w
        (std::uint32_t)N,                   // out_tensor_stride_h
        (std::uint32_t)out_subblock_w,      // out_tensor_next_subblock_stride_w
        (std::uint32_t)out_subblock_h * N,  // out_tensor_next_subblock_stride_h
        (std::uint32_t)out_block_w,         // out_tensor_next_w_dim_block_stride
        (std::uint32_t)out_block_h * N,     // out_tensor_next_h_dim_block_stride
        // out subblock args
        (std::uint32_t)out_subblock_w,                     // out_subblock_w
        (std::uint32_t)out_subblock_h,                     // out_subblock_h
        (std::uint32_t)(out_subblock_w * out_subblock_h),  // out_subblocks_w * out_subblocks_h
        // batch args
        (std::uint32_t)M * N  // MtNt
    };
    if (bias_tensor.has_value()) {
        in1_sender_writer_compile_time_args.push_back((std::uint32_t)1);  // in3_tensor_stride_w
    } else {
        in1_sender_writer_compile_time_args.push_back(0);  // Placeholder; not used
    }

    in1_sender_writer_compile_time_args.push_back((std::uint32_t)(fuse_op && fused_op_signaler->is_all_gather()));
    in1_sender_writer_compile_time_args.push_back((std::uint32_t)(fuse_op && fused_op_signaler->is_reduce_scatter()));

    // Append TensorAccessorArgs
    tt::tt_metal::TensorAccessorArgs(in1_tensor).append_to(in1_sender_writer_compile_time_args);
    tt::tt_metal::TensorAccessorArgs().append_to(in1_sender_writer_compile_time_args);  // placeholder for sparsity
    tt::tt_metal::TensorAccessorArgs(out_tensor).append_to(in1_sender_writer_compile_time_args);
    if (bias_tensor.has_value()) {
        tt::tt_metal::TensorAccessorArgs(*bias_tensor).append_to(in1_sender_writer_compile_time_args);
    }

    std::vector<uint32_t> in0_receiver_compile_time_args = {
        // in0 block args
        (std::uint32_t)in0_block_num_tiles,  // in0_block_num_tiles
        // in0/in1 common args
        (std::uint32_t)num_blocks,        // num_blocks
        (std::uint32_t)out_num_blocks_x,  // out_num_blocks_x
        (std::uint32_t)out_num_blocks_y,  // out_num_blocks_y
        // in0 mcast args
        (std::uint32_t)in0_mcast_sender_semaphore_id,
        (std::uint32_t)in0_mcast_receiver_semaphore_id,
        // batch args
        (std::uint32_t)B,     // batch
        (std::uint32_t)false  // get_batch_from_reader
    };

    std::map<std::string, std::string> mm_kernel_defines;
    std::map<std::string, std::string> mm_kernel_in0_sender_writer_defines;
    std::map<std::string, std::string> mm_kernel_in1_sender_writer_defines;
    if (bias_tensor.has_value()) {
        mm_kernel_defines["FUSE_BIAS"] = "1";
        mm_kernel_in1_sender_writer_defines["FUSE_BIAS"] = "1";
    }
    if (fused_activation.has_value()) {
        if (fused_activation.value().op_type == UnaryOpType::RELU) {
            mm_kernel_defines["PACK_RELU"] = "1";
        } else {
            mm_kernel_defines["SFPU_ACTIVATION"] = "1";
        }
    }
    if (packer_l1_acc_en) {
        mm_kernel_defines["PACKER_L1_ACC"] = "1";
    }
    if (fp32_dest_acc_en) {
        mm_kernel_defines["FP32_DEST_ACC_EN"] = "1";
    }
    if (in1_transpose_tile) {
        mm_kernel_defines["IN1_TRANSPOSE_TILE"] = "1";
    }

    ttnn::operations::compute_throttle_utils::add_stagger_defines_if_needed(
        device.arch(), num_cores, mm_kernel_defines);
    ttnn::operations::compute_throttle_utils::throttle_mm_perf(
        device.arch(), num_cores, mm_kernel_defines, throttle_level);

    if (in1_is_sharded) {
        mm_kernel_in1_sender_writer_defines["IN1_SHARDED"] = "1";
    }

    if (bias_is_sharded) {
        mm_kernel_in1_sender_writer_defines["BIAS_SHARDED"] = "1";
    }

    if (output_is_sharded) {
        mm_kernel_in1_sender_writer_defines["OUT_SHARDED"] = "1";
    }

    // TODO: SKIP_MCAST flag isn't used for the sharded reader kernel because internal mcast logic already works without
    // skipping We can use this flag to turn off unnecessary mcast overhead if necessary
    if (in0_mcast_receiver_num_cores == 1) {
        mm_kernel_in0_sender_writer_defines["SKIP_MCAST"] = "1";
    }

    mm_kernel_in1_sender_writer_defines["SKIP_MCAST"] = "1";

    // Intermediate CB read
    /*
    Blackhole architecture alignment issue workaround for tiny tiles:

    Problem: When reading tiny tiles from DRAM to circular buffers (CB), address alignment
    issues occur. DRAM tile addresses are 64-byte aligned within each block, but L1 CB
    addresses are not necessarily aligned due to non-64-byte-aligned page sizes.

    Example scenario:
    - Two consecutive 544-byte tiles (16x32 tile of dtype bfloat8_b) stored on different DRAM banks
    - CB configured with size=2 to hold both tiles

    Result:
    - Tile 0: DRAM Bank 0, Address 64    → CB L1 Address 0   (64-byte aligned ✓)
    - Tile 1: DRAM Bank 1, Address 64    → CB L1 Address 544 (not 64-byte aligned ✗)

    Solution: Use an intermediate single-tile CB as a staging area. Read each tile into
    the intermediate CB first, then copy to the destination CB. This ensures proper
    alignment at the cost of additional memory bandwidth overhead.

    Note: This workaround should only be used for this specific alignment issue case.
    */

    // in1 is the reader of weights/output writer, and we choose to make it use the optimized reader noc
    tt_metal::NOC in0_noc = tt::tt_metal::detail::preferred_noc_for_dram_write(device.arch());
    tt_metal::NOC in1_noc = tt::tt_metal::detail::preferred_noc_for_dram_read(device.arch());

    if (fuse_op && fused_op_signaler->is_all_gather()) {
        // Create semaphores
        fused_op_signaler->init_fused_op(
            program,
            &device,
            in0_mcast_sender_cores,
            in0_is_sharded ? ttnn::experimental::ccl::FusedOpSignalerMode::SINGLE
                           : ttnn::experimental::ccl::FusedOpSignalerMode::MULTI);
    }

    auto mm_kernel_in0_mcast_cores_with_work_and_in_receiver_grid_id = tt_metal::CreateKernel(
        program,
        in0_is_sharded ? "ttnn/cpp/ttnn/operations/experimental/quasar/matmul/device/kernels/dataflow/"
                         "reader_bmm_tile_layout_in0_sender_receiver_padding_block_sharded.cpp"
                       : "ttnn/cpp/ttnn/operations/experimental/quasar/matmul/device/kernels/dataflow/"
                         "reader_bmm_tile_layout_in0_sender_padding.cpp",
        in0_mcast_cores_with_work_and_in_receiver_grid,
        tt_metal::DataMovementConfig{
            .processor = tt_metal::DataMovementProcessor::RISCV_1,
            .noc = in0_noc,
            .compile_args = in0_sender_compile_time_args,
            .defines = mm_kernel_in0_sender_writer_defines,
            .named_compile_args = {
                {"cb_in0", tt::CBIndex::c_0},
                {"cb_in0_sharded", tt::CBIndex::c_2},
                {"cb_l1_array", tt::CBIndex::c_6},
                {"cb_sparsity", tt::CBIndex::c_6},
            }});

    tt::tt_metal::KernelHandle mm_kernel_in0_mcast_cores_without_work_and_in_receiver_grid_id = 0;
    tt::tt_metal::KernelHandle mm_kernel_in0_mcast_cores_without_work_and_not_in_receiver_grid_id = 0;
    if (in0_is_sharded) {
        if (in0_mcast_cores_without_work_and_in_receiver_grid.num_cores() > 0) {
            in0_sender_compile_time_args[0] = 0;  // core_has_output_block_work
            in0_sender_compile_time_args[1] = 1;  // core_in_in0_receiver_mcast_grid
            mm_kernel_in0_mcast_cores_without_work_and_in_receiver_grid_id = tt_metal::CreateKernel(
                program,
                "ttnn/cpp/ttnn/operations/experimental/quasar/matmul/device/kernels/dataflow/"
                "reader_bmm_tile_layout_in0_sender_receiver_padding_block_sharded.cpp",
                in0_mcast_cores_without_work_and_in_receiver_grid,
                tt_metal::DataMovementConfig{
                    .processor = tt_metal::DataMovementProcessor::RISCV_1,
                    .noc = in0_noc,
                    .compile_args = in0_sender_compile_time_args,
                    .defines = mm_kernel_in0_sender_writer_defines,
                    .named_compile_args = {
                        {"cb_in0", tt::CBIndex::c_0},
                        {"cb_in0_sharded", tt::CBIndex::c_2},
                        {"cb_l1_array", tt::CBIndex::c_6},
                    }});
        }
        if (in0_mcast_cores_without_work_and_not_in_receiver_grid.num_cores() > 0) {
            in0_sender_compile_time_args[0] = 0;  // core_has_output_block_work
            in0_sender_compile_time_args[1] = 0;  // core_in_in0_receiver_mcast_grid
            mm_kernel_in0_mcast_cores_without_work_and_not_in_receiver_grid_id = tt_metal::CreateKernel(
                program,
                "ttnn/cpp/ttnn/operations/experimental/quasar/matmul/device/kernels/dataflow/"
                "reader_bmm_tile_layout_in0_sender_receiver_padding_block_sharded.cpp",
                in0_mcast_cores_without_work_and_not_in_receiver_grid,
                tt_metal::DataMovementConfig{
                    .processor = tt_metal::DataMovementProcessor::RISCV_1,
                    .noc = in0_noc,
                    .compile_args = in0_sender_compile_time_args,
                    .defines = mm_kernel_in0_sender_writer_defines,
                    .named_compile_args = {
                        {"cb_in0", tt::CBIndex::c_0},
                        {"cb_in0_sharded", tt::CBIndex::c_2},
                        {"cb_l1_array", tt::CBIndex::c_6},
                    }});
        }
    }

    tt::tt_metal::KernelHandle mm_kernel_in0_receiver_id = 0;
    if (!in0_is_sharded and in0_mcast_receivers.num_cores() > 0) {
        mm_kernel_in0_receiver_id = tt_metal::CreateKernel(
            program,
            "ttnn/cpp/ttnn/operations/experimental/quasar/matmul/device/kernels/dataflow/"
            "reader_bmm_tile_layout_in0_receiver.cpp",
            in0_mcast_receivers,
            tt_metal::DataMovementConfig{
                .processor = tt_metal::DataMovementProcessor::RISCV_1,
                .noc = in0_noc,
                .compile_args = in0_receiver_compile_time_args,
                .named_compile_args = {
                    {"cb_in0", tt::CBIndex::c_0},
                }});
    }

    auto mm_kernel_in1_sender_writer_id = tt_metal::CreateKernel(
        program,
        "ttnn/cpp/ttnn/operations/experimental/quasar/matmul/device/kernels/dataflow/"
        "reader_bmm_tile_layout_in1_sender_writer_padding.cpp",
        all_cores_with_work,
        tt_metal::DataMovementConfig{
            .processor = tt_metal::DataMovementProcessor::RISCV_0,
            .noc = in1_noc,
            .compile_args = in1_sender_writer_compile_time_args,
            .defines = mm_kernel_in1_sender_writer_defines,
            .named_compile_args = {
                {"cb_in1", tt::CBIndex::c_1},
                {"cb_bias", tt::CBIndex::c_3},
                {"cb_out", tt::CBIndex::c_4},
                {"cb_sparsity", tt::CBIndex::c_7},
            }});

    // Compute kernel compile time args

    uint32_t in0_subblock_num_tiles = out_subblock_h * in0_block_w;

    uint32_t in1_num_subblocks = (out_block_w / out_subblock_w);
    uint32_t in1_block_num_tiles = out_subblock_w * in0_block_w * in1_num_subblocks;
    uint32_t in1_per_core_w = out_subblock_w * in1_num_subblocks;

    uint32_t out_subblock_num_tiles = out_subblock_h * out_subblock_w;

    std::vector<uint32_t> compute_kernel_args = {
        in0_block_w,             // in0_block_w
        in0_num_subblocks,       // in0_num_subblocks
        in0_block_num_tiles,     // in0_block_num_tiles
        in0_subblock_num_tiles,  // in0_subblock_num_tiles

        in1_num_subblocks,    // in1_num_subblocks
        in1_block_num_tiles,  // in1_block_num_tiles
        in1_per_core_w,       // in1_per_core_w

        num_blocks,        // num_blocks
        out_num_blocks_x,  // out_num_blocks_x
        out_num_blocks_y,  // out_num_blocks_y

        out_subblock_h,          // out_subblock_h
        out_subblock_w,          // out_subblock_w
        out_subblock_num_tiles,  // out_subblock_num_tiles
        B,                       // batch
        out_block_tiles,         // out_block_num_tiles

        untilize_out,  // untilize_out
        false,         // get_batch_from_reader
        in0_transpose_tile,
    };
    if (bias_tensor.has_value()) {
        compute_kernel_args.push_back(row_broadcast_bias ? 1u : 0u);
    }

    std::unordered_map<std::string, uint32_t> compute_named_compile_args = {
        {"cb_in0", tt::CBIndex::c_0},
        {"cb_in1", tt::CBIndex::c_1},
        {"cb_bias", tt::CBIndex::c_3},
        {"cb_out", tt::CBIndex::c_4},
        {"cb_intermed0", tt::CBIndex::c_5},
        {"cb_in0_transposed", tt::CBIndex::c_10},
        {"bias_ntiles", in1_per_core_w},
    };

    if (fused_activation.has_value() && fused_activation.value().op_type != UnaryOpType::RELU) {
        using ttnn::operations::experimental::quasar::matmul::utilities::get_activation_params;
        const auto& activation = fused_activation.value();
        const auto params = get_activation_params(activation);
        compute_named_compile_args["activation_type"] = static_cast<uint32_t>(params.type);
        compute_named_compile_args["activation_param0"] = params.param0;
        compute_named_compile_args["activation_param1"] = params.param1;
        compute_named_compile_args["activation_param2"] = params.param2;
    }

    // Create compute kernel
    // bool fp32_dest_acc_en = false;
    // Gelu currently has better accuracy when run in approx mode
    // bool math_approx_mode = false;
    tt_metal::CreateKernel(
        program,
        "ttnn/cpp/ttnn/operations/experimental/quasar/matmul/device/kernels/compute/"
        "bmm_large_block_zm_fused_bias_activation.cpp",
        all_cores_with_work,
        tt_metal::ComputeConfig{
            .math_fidelity = math_fidelity,
            .fp32_dest_acc_en = fp32_dest_acc_en,
            .math_approx_mode = math_approx_mode,
            .compile_args = compute_kernel_args,
            .defines = mm_kernel_defines,
            .named_compile_args = compute_named_compile_args});

    // Create circular buffers
    uint32_t src0_cb_index = tt::CBIndex::c_0;
    tt_metal::CircularBufferConfig src0_cb_config =
        tt_metal::CircularBufferConfig(in0_CB_size, {{src0_cb_index, in0_data_format}})
            .set_page_size(src0_cb_index, in0_aligned_tile_size)
            .set_tile_dims(src0_cb_index, in0_tile);
    tt_metal::CreateCircularBuffer(program, all_cores, src0_cb_config);
    log_debug(
        LogOp,
        "CB {} :: PS = {}, NP = {}, TOTAL = {}",
        src0_cb_index,
        in0_single_tile_size,
        in0_CB_size / in0_single_tile_size,
        in0_CB_size);

    uint32_t src1_cb_index = tt::CBIndex::c_1;
    tt_metal::CircularBufferConfig src1_cb_config =
        tt_metal::CircularBufferConfig(in1_CB_size, {{src1_cb_index, in1_data_format}})
            .set_page_size(src1_cb_index, in1_aligned_tile_size)
            .set_tile_dims(src1_cb_index, in1_tile);

    if (in1_is_sharded) {
        src1_cb_config = src1_cb_config.set_globally_allocated_address(in1_tensor);
    }

    auto cb_src1 = tt_metal::CreateCircularBuffer(program, all_cores, src1_cb_config);
    log_debug(
        LogOp,
        "CB {} :: PS = {}, NP = {}, TOTAL = {}",
        src1_cb_index,
        in1_single_tile_size,
        in1_CB_size / in1_single_tile_size,
        in1_CB_size);

    uint32_t src2_cb_index = tt::CBIndex::c_2;
    tt::tt_metal::CBHandle cb_src2 = 0;
    if (in0_is_sharded) {
        tt_metal::CircularBufferConfig src2_cb_config =
            tt_metal::CircularBufferConfig(in2_CB_size, {{src2_cb_index, in0_data_format}})
                .set_page_size(src2_cb_index, in0_single_tile_size)
                .set_globally_allocated_address(in0_tensor)
                .set_tile_dims(src2_cb_index, in0_tile);
        cb_src2 = tt_metal::CreateCircularBuffer(program, all_cores, src2_cb_config);
        log_debug(
            LogOp,
            "CB {} :: PS = {}, NP = {}, TOTAL = {}",
            src2_cb_index,
            in0_single_tile_size,
            in2_CB_size / in0_single_tile_size,
            in2_CB_size);

        // Local L1 to store temp vars
        uint32_t l1_cb_index = tt::CBIndex::c_6;
        tt::tt_metal::CircularBufferConfig cb_for_l1_array_config =
            tt::tt_metal::CircularBufferConfig(32 * 2, {{l1_cb_index, tt::DataFormat::Float16_b}})
                .set_page_size(l1_cb_index, 32 * 2);
        tt_metal::CreateCircularBuffer(program, all_cores, cb_for_l1_array_config);
    }

    uint32_t output_cb_index = tt::CBIndex::c_4;
    uint32_t interm0_cb_index = tt::CBIndex::c_5;
    tt_metal::CircularBufferConfig interm0_cb_config =
        tt_metal::CircularBufferConfig(0, {{interm0_cb_index, interm0_data_format}});
    tt_metal::CircularBufferConfig output_cb_config =
        tt_metal::CircularBufferConfig(0, {{output_cb_index, output_data_format}});

    if (do_not_inplace_interm0_out_CB || (interm0_data_format != output_data_format) ||
        (untilize_out && (in1_num_subblocks > 1))) {
        // output
        std::map<uint8_t, tt::DataFormat> output_cb_data_format_spec{
            {output_cb_index, output_data_format},
        };
        output_cb_config = tt_metal::CircularBufferConfig(out_CB_size, output_cb_data_format_spec)
                               .set_page_size(output_cb_index, output_single_tile_size)
                               .set_tile_dims(output_cb_index, output_tile);
        // interm0
        std::map<uint8_t, tt::DataFormat> interm0_cb_data_format_spec{
            {interm0_cb_index, interm0_data_format},
        };
        interm0_cb_config = tt_metal::CircularBufferConfig(interm0_CB_size, interm0_cb_data_format_spec)
                                .set_page_size(interm0_cb_index, interm0_single_tile_size)
                                .set_tile_dims(interm0_cb_index, output_tile);

        tt_metal::CreateCircularBuffer(program, CoreRangeSet({all_cores}), interm0_cb_config);
        log_debug(
            LogOp,
            "CB {} :: PS = {}, NP = {}, TOTAL = {}",
            interm0_cb_index,
            interm0_single_tile_size,
            interm0_CB_size / interm0_single_tile_size,
            interm0_CB_size);
    } else {
        // share buffer
        std::map<uint8_t, tt::DataFormat> output_cb_data_format_spec{
            {output_cb_index, output_data_format}, {interm0_cb_index, interm0_data_format}};
        output_cb_config = tt_metal::CircularBufferConfig(out_CB_size, output_cb_data_format_spec)
                               .set_page_size(output_cb_index, output_single_tile_size)
                               .set_page_size(interm0_cb_index, interm0_single_tile_size)
                               .set_tile_dims(output_cb_index, output_tile)
                               .set_tile_dims(interm0_cb_index, output_tile);
    }

    if (output_is_sharded) {
        output_cb_config = output_cb_config.set_globally_allocated_address(out_tensor);
    }
    auto cb_output = tt_metal::CreateCircularBuffer(program, all_cores, output_cb_config);
    log_debug(
        LogOp,
        "CB {} :: PS = {}, NP = {}, TOTAL = {}",
        output_cb_index,
        output_single_tile_size,
        out_CB_size / output_single_tile_size,
        out_CB_size);

    tt_metal::CBHandle cb_src3 = 0;
    if (bias_tensor.has_value()) {
        uint32_t src3_cb_index = tt::CBIndex::c_3;
        tt_metal::CircularBufferConfig cb_src3_config =
            tt_metal::CircularBufferConfig(in3_CB_size, {{src3_cb_index, bias_data_format}})
                .set_page_size(src3_cb_index, bias_aligned_tile_size)
                .set_tile_dims(src3_cb_index, bias_tile);

        if (bias_is_sharded) {
            cb_src3_config = cb_src3_config.set_globally_allocated_address(*bias_tensor);
        }

        cb_src3 = tt_metal::CreateCircularBuffer(program, all_cores, cb_src3_config);
        log_debug(
            LogOp,
            "CB {} :: PS = {}, NP = {}, TOTAL = {}",
            src3_cb_index,
            bias_aligned_tile_size,
            in3_CB_size / bias_aligned_tile_size,
            in3_CB_size);
    }

    // Intermediate CB read

    // Transpose CB for input0
    if (in0_transpose_tile) {
        const uint32_t in0_transpose_cb_index = tt::CBIndex::c_10;
        auto in0_transpose_cb_config =
            tt_metal::CircularBufferConfig(in0_CB_size, {{in0_transpose_cb_index, in0_data_format}})
                .set_page_size(in0_transpose_cb_index, in0_aligned_tile_size)
                .set_tile_dims(in0_transpose_cb_index, in0_tile);
        tt_metal::CreateCircularBuffer(program, all_cores, in0_transpose_cb_config);
    }

    // Parameters for last row, col, or block. mcast_in0 replicates M across all cores
    // (num_blocks_y == 1), so any M-direction padding lives entirely within a single h-block.
    uint32_t last_per_core_N = N % per_core_N == 0 ? per_core_N : N % per_core_N;
    uint32_t last_out_block_w = last_per_core_N % out_block_w == 0 ? out_block_w : last_per_core_N % out_block_w;
    uint32_t last_out_num_blocks_w = ((last_per_core_N - 1) / out_block_w) + 1;
    uint32_t last_block_num_nonzero_subblocks_w = ((last_out_block_w - 1) / out_subblock_w) + 1;
    uint32_t last_subblock_of_last_block_w =
        last_out_block_w % out_subblock_w == 0 ? out_subblock_w : last_out_block_w % out_subblock_w;
    uint32_t last_block_padded_subblock_tiles_addr_skip =
        output_single_tile_size * (out_subblock_w - last_subblock_of_last_block_w);
    uint32_t last_block_padded_block_tiles_w_skip =
        (out_subblock_w * out_subblock_h) * (out_block_w / out_subblock_w - last_block_num_nonzero_subblocks_w);

    // M-direction padding when M < per_core_M. With num_blocks_y == 1 the last (only) h-block
    // holds last_out_block_h valid tile rows out of out_block_h.
    uint32_t in0_last_per_core_M = M < per_core_M ? M : per_core_M;
    uint32_t in0_last_out_block_h =
        in0_last_per_core_M % out_block_h == 0 ? out_block_h : in0_last_per_core_M % out_block_h;
    uint32_t in0_last_block_num_nonzero_subblocks_h = ((in0_last_out_block_h - 1) / out_subblock_h) + 1;
    uint32_t in0_last_subblock_of_last_block_h =
        in0_last_out_block_h % out_subblock_h == 0 ? out_subblock_h : in0_last_out_block_h % out_subblock_h;
    uint32_t in0_last_block_padded_block_tiles_h_skip =
        (out_block_h / out_subblock_h - in0_last_block_num_nonzero_subblocks_h) * (out_block_w * out_subblock_h);

    CoreCoord start_core_noc = top_left_core_physical;
    CoreCoord end_core_noc = bottom_right_core_physical;
    // A multicast rectangle must be specified with start <= end. Two arch paths:
    //  * WH/BH (2 NOCs, torus): a NOC_1 multicast runs high->low, so swap start/end (unchanged).
    //  * Quasar (single NOC, non-torus): ascending regardless of NOC. in0_noc defaults to NOC_1 on Quasar
    //    too, so the WH/BH swap would degenerate the rectangle to [max..min] and hang the sender on mcast
    //    acks. Force ascending via component-wise min/max. (#48552)
    if (device.arch() == tt::ARCH::QUASAR) {
        CoreCoord lo = {std::min(start_core_noc.x, end_core_noc.x), std::min(start_core_noc.y, end_core_noc.y)};
        CoreCoord hi = {std::max(start_core_noc.x, end_core_noc.x), std::max(start_core_noc.y, end_core_noc.y)};
        start_core_noc = lo;
        end_core_noc = hi;
    } else if (in0_noc == tt::tt_metal::NOC::NOC_1) {
        std::swap(start_core_noc, end_core_noc);
    }

    const auto& cores = corerange_to_cores(all_cores, std::nullopt, row_major);
    for (uint32_t i = 0; i < num_cores; ++i) {
        const auto& core = cores[i];
        uint32_t output_idx_x = i % num_blocks_x;
        uint32_t output_idx_y = i / num_blocks_x;

        if (in0_is_sharded) {
            std::vector<uint32_t> mm_in0_sender_args;
            mm_in0_sender_args.reserve(5 + in0_mcast_noc_x.size() + in0_mcast_noc_y.size());
            mm_in0_sender_args.push_back(i);
            mm_in0_sender_args.push_back(start_core_noc.x);
            mm_in0_sender_args.push_back(start_core_noc.y);
            mm_in0_sender_args.push_back(end_core_noc.x);
            mm_in0_sender_args.push_back(end_core_noc.y);
            mm_in0_sender_args.insert(mm_in0_sender_args.end(), in0_mcast_noc_x.begin(), in0_mcast_noc_x.end());
            mm_in0_sender_args.insert(mm_in0_sender_args.end(), in0_mcast_noc_y.begin(), in0_mcast_noc_y.end());

            if (fuse_op && fused_op_signaler->is_all_gather()) {
                fused_op_signaler->push_matmul_fused_op_rt_args(mm_in0_sender_args, false);
            }

            if (i < num_cores_with_work) {
                tt_metal::SetRuntimeArgs(
                    program,
                    mm_kernel_in0_mcast_cores_with_work_and_in_receiver_grid_id,
                    core,
                    mm_in0_sender_args);  // RISCV_0_default
            } else if (i < in0_mcast_receiver_num_dests) {
                tt_metal::SetRuntimeArgs(
                    program,
                    mm_kernel_in0_mcast_cores_without_work_and_in_receiver_grid_id,
                    core,
                    mm_in0_sender_args);  // RISCV_0_default
            } else {
                tt_metal::SetRuntimeArgs(
                    program,
                    mm_kernel_in0_mcast_cores_without_work_and_not_in_receiver_grid_id,
                    core,
                    mm_in0_sender_args);  // RISCV_0_default
            }
        }
        // in0 sender and in1 sender
        else if (core == start_core) {
            std::vector<uint32_t> mm_in0_sender_args = {
                // in0 tensor args
                (std::uint32_t)in0_tensor.address(),
                (std::uint32_t)in0_tensor_start_tile_id_stride * output_idx_y,  // in0_tensor_start_tile_id
                // in0 mcast args
                (std::uint32_t)start_core_noc.x,  // in0_mcast_dest_noc_start_x
                (std::uint32_t)start_core_noc.y,  // in0_mcast_dest_noc_start_y
                (std::uint32_t)end_core_noc.x,    // in0_mcast_dest_noc_end_x
                (std::uint32_t)end_core_noc.y,    // in0_mcast_dest_noc_end_y

                // padding args
                (std::uint32_t)in0_last_out_block_h,  // last_block_h

                // sparsity args
                (std::uint32_t)0,  // sparsity_addr
            };

            if (fuse_op && fused_op_signaler->is_all_gather()) {
                fused_op_signaler->push_matmul_fused_op_rt_args(mm_in0_sender_args, false);
            }

            tt_metal::SetRuntimeArgs(
                program,
                mm_kernel_in0_mcast_cores_with_work_and_in_receiver_grid_id,
                core,
                mm_in0_sender_args);  // RISCV_0_default
        }
        // in0 receiver and in 1 sender
        else {
            std::vector<uint32_t> mm_in0_receiver_args = {
                // in0 mcast args
                (std::uint32_t)top_left_core_physical.x,  // in0_mcast_sender_noc_x
                (std::uint32_t)top_left_core_physical.y   // in0_mcast_sender_noc_y
            };
            tt_metal::SetRuntimeArgs(
                program, mm_kernel_in0_receiver_id, core, mm_in0_receiver_args);  // RISCV_1_default
        }
        if (i < num_cores_with_work) {
            std::vector<uint32_t> mm_in1_sender_writer_args = {
                // READER
                // in1 tensor args
                (std::uint32_t)in1_tensor.address(),
                (std::uint32_t)in1_tensor_start_tile_id_stride * output_idx_x,  // in1_tensor_start_tile_id
                // in1 mcast args
                (std::uint32_t)0,  // in1_mcast_dest_noc_start_x
                (std::uint32_t)0,  // in1_mcast_dest_noc_start_y
                (std::uint32_t)0,  // in1_mcast_dest_noc_end_x
                (std::uint32_t)0,  // in1_mcast_dest_noc_end_y

                // sparsity args
                (std::uint32_t)0,  // sparsity_addr

                // WRITER
                // out tensor args
                (std::uint32_t)out_tensor.address(),
                ((std::uint32_t)output_idx_x * per_core_N) +
                    (output_idx_y * per_core_M * N)  // out_tensor_start_tile_id
            };

            if (output_idx_x == num_blocks_x - 1) {
                // padding args (READER)
                mm_in1_sender_writer_args.push_back(last_out_block_w);

                // padding args (WRITER)
                mm_in1_sender_writer_args.push_back(in0_last_block_num_nonzero_subblocks_h);
                mm_in1_sender_writer_args.push_back(in0_last_subblock_of_last_block_h);
                mm_in1_sender_writer_args.push_back(in0_last_block_padded_block_tiles_h_skip);
                mm_in1_sender_writer_args.push_back(out_block_w / out_subblock_w);  // out_num_nonzero_subblocks_w
                mm_in1_sender_writer_args.push_back(last_block_num_nonzero_subblocks_w);
                mm_in1_sender_writer_args.push_back(last_subblock_of_last_block_w);
                mm_in1_sender_writer_args.push_back(last_block_padded_subblock_tiles_addr_skip);
                mm_in1_sender_writer_args.push_back(last_block_padded_block_tiles_w_skip);
            } else {
                // padding args (READER)
                mm_in1_sender_writer_args.push_back(out_block_w);

                // padding args (WRITER)
                mm_in1_sender_writer_args.push_back(in0_last_block_num_nonzero_subblocks_h);
                mm_in1_sender_writer_args.push_back(in0_last_subblock_of_last_block_h);
                mm_in1_sender_writer_args.push_back(in0_last_block_padded_block_tiles_h_skip);
                mm_in1_sender_writer_args.push_back(out_block_w / out_subblock_w);  // out_num_nonzero_subblocks_w
                mm_in1_sender_writer_args.push_back(out_block_w / out_subblock_w);
                mm_in1_sender_writer_args.push_back(out_subblock_w);
                mm_in1_sender_writer_args.push_back(0);
                mm_in1_sender_writer_args.push_back(0);
            }

            mm_in1_sender_writer_args.push_back(
                bias_tensor.has_value() ? (std::uint32_t)bias_tensor->address() : 0);  // smuggled-rta-ok
            mm_in1_sender_writer_args.push_back(
                bias_tensor.has_value() ? (std::uint32_t)per_core_N * output_idx_x : 0);  // in3_tensor_start_tile_id
            if (!output_is_sharded) {
                if (output_idx_x == num_blocks_x - 1) {
                    mm_in1_sender_writer_args.push_back(last_out_num_blocks_w);
                } else {
                    mm_in1_sender_writer_args.push_back(out_num_blocks_x);
                }
            }

            if (fuse_op && fused_op_signaler->is_all_gather()) {
                fused_op_signaler->push_matmul_fused_op_rt_args(mm_in1_sender_writer_args, true);
            }

            tt_metal::SetRuntimeArgs(
                program, mm_kernel_in1_sender_writer_id, core, mm_in1_sender_writer_args);  // RISCV_0_default
        }
    }

    return MatmulMultiCoreReuseMcast1DProgramFactory::shared_variables_t{
        {mm_kernel_in0_mcast_cores_with_work_and_in_receiver_grid_id, mm_kernel_in1_sender_writer_id},
        {cb_src1, cb_src2, cb_src3, cb_output},
        false,
        start_core,
        cores,
        num_cores_with_work,
        ttnn::prim::qsr::Matmul1DType::MCAST_IN0};
}

MatmulMultiCoreReuseMcast1DProgramFactory::shared_variables_t process_mcast_in1_program_and_create_override_variables(
    tt_metal::Program& program,
    const ttnn::Tensor& a,
    const tt_metal::distributed::MeshDevice& device,
    tt::tt_metal::MathFidelity math_fidelity,
    bool fp32_dest_acc_en,
    bool math_approx_mode,
    bool packer_l1_acc,
    CoreCoord compute_with_storage_grid_size,
    ttnn::operations::compute_throttle_utils::ThrottleLevel throttle_level,
    uint32_t in0_B,
    uint32_t in1_B,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    bool bcast_batch,
    bool transpose_a,
    bool transpose_b,
    uint32_t in0_block_w,
    uint32_t out_subblock_h,
    uint32_t out_subblock_w,
    uint32_t out_block_h,
    uint32_t out_block_w,
    uint32_t per_core_M,
    uint32_t per_core_N,
    std::optional<UnaryWithParam> fused_activation,
    const MeshTensor& in0_tensor,
    const MeshTensor& in1_tensor,
    ttsl::optional_reference<const MeshTensor> bias_tensor,
    const MeshTensor& out_tensor,
    const tt::tt_metal::Tile& in0_tile,
    const tt::tt_metal::Tile& in1_tile,
    const tt::tt_metal::Tile& bias_tile,
    const tt::tt_metal::Tile& output_tile,
    tt::DataFormat in0_data_format,
    tt::DataFormat in1_data_format,
    tt::DataFormat bias_data_format,
    tt::DataFormat output_data_format,
    bool in0_is_sharded,
    bool output_is_sharded,
    bool untilize_out,
    bool row_broadcast_bias = true,
    CoreCoord sub_device_start_core = {0, 0}) {
    // currently only support transpose of the full tile
    bool in0_transpose_tile = in0_tile.get_transpose_of_faces() && in0_tile.get_transpose_within_face();
    bool in1_transpose_tile = in1_tile.get_transpose_of_faces() && in1_tile.get_transpose_within_face();

    bool fuse_op = false;

    uint32_t num_blocks = K / in0_block_w;
    // Honor packer_l1_acc whenever partials are kept between K blocks. The partials CB takes the output
    // format without it, which rounds partial sums through a block-float output (e.g. two K blocks).
    bool packer_l1_acc_en = packer_l1_acc && num_blocks > 1;

    // if fp32 enabled then we pack fp32 in l1, if not, then we pack fp16 in l1
    tt::DataFormat interm0_data_format = operations::experimental::quasar::matmul::utilities::get_interm_data_format(
        packer_l1_acc_en, fp32_dest_acc_en, output_data_format);

    uint32_t in0_single_tile_size = in0_tile.get_tile_size(in0_data_format);
    uint32_t in1_single_tile_size = in1_tile.get_tile_size(in1_data_format);
    uint32_t bias_single_tile_size = bias_tile.get_tile_size(bias_data_format);
    uint32_t output_single_tile_size = output_tile.get_tile_size(output_data_format);
    uint32_t interm0_single_tile_size = output_tile.get_tile_size(interm0_data_format);

    // A sharded output can share its region with the partials only when the core computes a single output
    // block: spill and reload advance the region's pointers by one block, which only wraps back to the start
    // when the region holds exactly one block (#58046).
    bool do_not_inplace_interm0_out_CB = output_is_sharded && (per_core_M != out_block_h || per_core_N != out_block_w);

    uint32_t in0_block_h = out_block_h;
    uint32_t in1_block_w = out_block_w;
    uint32_t in0_num_blocks_y = per_core_M / out_block_h;
    uint32_t in1_num_blocks_x = per_core_N / out_block_w;
    uint32_t out_num_blocks_x = in1_num_blocks_x;
    uint32_t out_num_blocks_y = in0_num_blocks_y;

    uint32_t in0_block_tiles = in0_block_h * in0_block_w;
    uint32_t in0_CB_tiles = in0_block_tiles;

    bool reuse_in0_in_CB =
        ((in0_B == 1 && in1_B > 1) && !in0_is_sharded && !output_is_sharded && !bcast_batch &&
         !fused_activation.has_value());

    if (reuse_in0_in_CB) {
        in0_CB_tiles = per_core_M * num_blocks * in0_block_w;
    } else if (in0_is_sharded) {
        in0_CB_tiles = num_blocks * per_core_M * in0_block_w * in0_B;
    } else if (in0_B * num_blocks > 1) {
        in0_CB_tiles = in0_CB_tiles * 2;  // double buffer
    }
    // Interleaved tiles are laid out in L1 at the NOC-aligned DRAM page stride (see get_interleaved_tile_stride);
    // tensor-backed sharded operands keep their natural stride.
    const uint32_t in0_aligned_tile_size =
        in0_is_sharded ? in0_single_tile_size
                       : operations::experimental::quasar::matmul::utilities::get_interleaved_tile_stride(
                             device, in0_single_tile_size);
    const uint32_t in1_aligned_tile_size =
        operations::experimental::quasar::matmul::utilities::get_interleaved_tile_stride(device, in1_single_tile_size);
    uint32_t in0_CB_size = in0_CB_tiles * in0_aligned_tile_size;

    const auto& a_shape_logical =
        operations::experimental::quasar::matmul::utilities::get_matmul_tensor_logical_shape(a, transpose_a);
    // When transpose_a is true, the K dimension maps to the row dimension of the raw tile,
    // which is already zero-padded during tile layout conversion. pad_last_ktile operates on
    // columns, so applying it would incorrectly zero valid data that becomes output rows
    // after the compute kernel transposes the tile.
    const auto in0_last_ktile_w = transpose_a ? 0 : a_shape_logical[-1] % in0_tile.get_width();
    const auto in0_last_ktile_h = transpose_a ? a_shape_logical[-1] % in0_tile.get_width() : 0;
    TT_FATAL(
        in0_last_ktile_w == 0 || in0_last_ktile_h == 0,
        "At most one of in0_last_ktile_w ({}) and in0_last_ktile_h ({}) can be non-zero",
        in0_last_ktile_w,
        in0_last_ktile_h);

    bool extract_shard_sub_blocks = false;
    uint32_t in0_shard_height_in_tiles = 0;
    uint32_t in0_shard_width_in_tiles = 0;
    if (in0_is_sharded) {
        in0_shard_height_in_tiles = in0_tensor.shard_spec()->shape[0] / in0_tile.get_height();
        in0_shard_width_in_tiles = in0_tensor.shard_spec()->shape[1] / in0_tile.get_width();
        // NOTE: Criteria for extract_shard_sub_blocks is different from mcast in0
        // In the reader kernel, always need to copy to cb0 even for height=1 shards since we may not always do mcast
        // In mcast in0 sharded reader kernel, this is handled by mcast with loopback src
        // For mcast in1, if we don't need to extract_shard_sub_blocks, set the sharded in0 cb to cb0
        // For mcast in0, sharded in0 cb is always cb2
        if (in0_shard_width_in_tiles / in0_block_w > 1) {
            extract_shard_sub_blocks = true;
        }
    }
    uint32_t in2_CB_tiles = in0_block_tiles;
    uint32_t in2_CB_size = in2_CB_tiles * in0_single_tile_size;

    uint32_t in1_block_tiles = out_block_w * in0_block_w;
    uint32_t in1_CB_tiles = in1_block_tiles;
    if (in1_B * num_blocks > 1) {
        in1_CB_tiles = in1_CB_tiles * 2;  // double buffer
    }

    uint32_t in1_CB_size = in1_CB_tiles * in1_aligned_tile_size;

    uint32_t out_block_tiles = out_block_h * out_block_w;
    uint32_t out_shard_tiles = per_core_M * per_core_N;
    uint32_t out_CB_tiles = out_block_tiles;  // No double buffer
    if (output_is_sharded) {
        out_CB_tiles = out_shard_tiles;
    }
    uint32_t out_CB_size = out_CB_tiles * output_single_tile_size;
    uint32_t interm0_CB_tiles = out_block_tiles;  // No double buffer
    uint32_t interm0_CB_size = interm0_CB_tiles * interm0_single_tile_size;

    uint32_t in3_block_tiles = out_block_w;
    uint32_t in3_CB_tiles = in3_block_tiles;  // No double buffer
    const uint32_t bias_aligned_tile_size =
        operations::experimental::quasar::matmul::utilities::get_interleaved_tile_stride(bias_single_tile_size);
    uint32_t in3_CB_size = in3_CB_tiles * bias_aligned_tile_size;

    CoreCoord start_core = sub_device_start_core;

    // The matmul region is the rectangle of size `compute_with_storage_grid_size`
    // anchored at `start_core`. Callers must ensure this rectangle lies entirely
    // within the active sub-device's worker cores (validated upstream).
    CoreRangeSet matmul_core_rect(CoreRange(
        start_core,
        CoreCoord(
            start_core.x + compute_with_storage_grid_size.x - 1, start_core.y + compute_with_storage_grid_size.y - 1)));

    uint32_t num_blocks_y = ((M - 1) / per_core_M) + 1;
    uint32_t num_blocks_x = ((N - 1) / per_core_N) + 1;
    uint32_t num_blocks_total = num_blocks_y * num_blocks_x;
    uint32_t num_cores = num_blocks_total;

    constexpr bool row_major = true;
    CoreRangeSet all_cores =
        tt::tt_metal::num_cores_to_corerangeset_in_subcoregrids(start_core, num_cores, matmul_core_rect, row_major);
    CoreRange in1_mcast_receiver_cores_bounding_box = all_cores.bounding_box();
    uint32_t in1_mcast_receiver_num_cores = in1_mcast_receiver_cores_bounding_box.size();  // always mcast to full grid

    CoreRange in1_mcast_sender(start_core, start_core);
    CoreRangeSet in1_mcast_receivers;
    if (in1_mcast_receiver_num_cores > 1) {
        // Check against the actual rectangle width (instead of bare grid_size.x-1) so that
        // sub-devices anchored away from (0, 0) wrap correctly.
        auto receiver_start_core = compute_with_storage_grid_size.x > 1 ? CoreCoord{start_core.x + 1, start_core.y}
                                                                        : CoreCoord{start_core.x, start_core.y + 1};
        in1_mcast_receivers = tt::tt_metal::num_cores_to_corerangeset_in_subcoregrids(
            receiver_start_core, num_cores - 1, matmul_core_rect, row_major);
    }

    // Mcast args
    auto in1_mcast_sender_semaphore_id = tt_metal::CreateSemaphore(program, all_cores, INVALID);
    auto in1_mcast_receiver_semaphore_id = tt_metal::CreateSemaphore(program, all_cores, INVALID);

    CoreCoord top_left_core = in1_mcast_receiver_cores_bounding_box.start_coord;
    CoreCoord bottom_right_core = in1_mcast_receiver_cores_bounding_box.end_coord;
    auto top_left_core_physical = device.worker_core_from_logical_core(top_left_core);
    auto bottom_right_core_physical = device.worker_core_from_logical_core(bottom_right_core);

    const auto& a_padded_shape =
        operations::experimental::quasar::matmul::utilities::get_matmul_tensor_padded_shape(a, transpose_a);
    const uint32_t M_per_batch = a_padded_shape[-2] / in0_tile.get_height();
    const auto [in0_tensor_stride_w, in0_tensor_stride_h] =
        operations::experimental::quasar::matmul::utilities::get_in0_transpose_strides(M, M_per_batch, transpose_a, K);
    const auto in0_tensor_next_block_stride = in0_block_w * in0_tensor_stride_w;
    const auto in0_tensor_next_h_dim_block_stride = in0_block_h * in0_tensor_stride_h;
    const auto in0_tensor_start_tile_id_stride = per_core_M * in0_tensor_stride_h;

    const auto in1_tensor_stride_w = transpose_b ? K : 1;
    const auto in1_tensor_stride_h = transpose_b ? 1 : N;
    const auto in1_tensor_next_block_stride = in0_block_w * in1_tensor_stride_h;
    const auto in1_tensor_next_w_dim_block_stride = in1_block_w * in1_tensor_stride_w;
    const auto in1_tensor_start_tile_id_stride = per_core_N * in1_tensor_stride_w;

    std::vector<uint32_t> in0_sender_compile_time_args = {
        // in0 tensor args
        (std::uint32_t)in0_tensor_stride_w,
        (std::uint32_t)in0_tensor_stride_h,
        (std::uint32_t)in0_tensor_next_block_stride,
        (std::uint32_t)in0_tensor_next_h_dim_block_stride,
        // in0 block args
        (std::uint32_t)in0_block_w,                // in0_block_w
        (std::uint32_t)in0_block_h,                // in0_block_h
        (std::uint32_t)in0_block_w * in0_block_h,  // in0_block_num_tiles
        (std::uint32_t)in0_last_ktile_w,
        (std::uint32_t)in0_last_ktile_h,

        (std::uint32_t)extract_shard_sub_blocks,
        (std::uint32_t)in0_shard_width_in_tiles,
        (std::uint32_t)in0_shard_height_in_tiles,
        // in0/in1 common args
        (std::uint32_t)num_blocks,        // num_blocks
        (std::uint32_t)out_num_blocks_x,  // out_num_blocks_x
        (std::uint32_t)out_num_blocks_y,  // out_num_blocks_y
        // in0 mcast args
        (std::uint32_t)0,
        (std::uint32_t)0,
        (std::uint32_t)0,  // in0_mcast_num_dests
        (std::uint32_t)0,  // in0_mcast_num_cores
        // batch args
        (std::uint32_t)M * K,            // MtKt
        (std::uint32_t)in0_B,            // batch
        (std::uint32_t)in1_B,            // batch
        (std::uint32_t)reuse_in0_in_CB,  // reuse_in0_in_CB
        // sparsity args
        (std::uint32_t)0,     // batchB
        (std::uint32_t)0,     // sparsity_pagesize (placeholder since sparsity not used in this case)
        (std::uint32_t)true,  // bcast_A
        (std::uint32_t)false  // get_batch_from_reader
    };
    in0_sender_compile_time_args.push_back((std::uint32_t)fuse_op);
    tt::tt_metal::TensorAccessorArgs(in0_tensor).append_to(in0_sender_compile_time_args);
    tt::tt_metal::TensorAccessorArgs().append_to(in0_sender_compile_time_args);  // placeholder for sparsity
    in0_sender_compile_time_args.push_back((std::uint32_t)0);  // num_batch_compute (unused, sparsity disabled)

    std::vector<uint32_t> in1_sender_writer_compile_time_args = {
        // READER
        // in1 tensor args
        (std::uint32_t)in1_tensor_stride_w,
        (std::uint32_t)in1_tensor_stride_h,
        (std::uint32_t)in1_tensor_next_block_stride,
        (std::uint32_t)in1_tensor_next_w_dim_block_stride,
        // in1 block args
        (std::uint32_t)in1_block_w,                // in1_block_w
        (std::uint32_t)in0_block_w,                // in1_block_h
        (std::uint32_t)in1_block_w * in0_block_w,  // in1_block_num_tiles
        // in0/in1 common args
        (std::uint32_t)num_blocks,        // num_blocks
        (std::uint32_t)out_num_blocks_x,  // out_num_blocks_x
        (std::uint32_t)out_num_blocks_y,  // out_num_blocks_y
        // in1 mcast args
        (std::uint32_t)in1_mcast_sender_semaphore_id,
        (std::uint32_t)in1_mcast_receiver_semaphore_id,
        (std::uint32_t)num_cores - 1,                     // in1_mcast_num_dests
        (std::uint32_t)in1_mcast_receiver_num_cores - 1,  // in1_mcast_num_cores
        // batch args
        (std::uint32_t)K * N,                              // KtNt
        (std::uint32_t)(reuse_in0_in_CB ? in1_B : in0_B),  // batch
        (std::uint32_t)bcast_batch,                        // bcast_B
        // sparsity args
        (std::uint32_t)0,  // batchB
        (std::uint32_t)0,  // sparsity_pagesize (placeholder since sparsity not used in this case)

        // WRITER
        // out tensor args
        (std::uint32_t)1,                   // out_tensor_stride_w
        (std::uint32_t)N,                   // out_tensor_stride_h
        (std::uint32_t)out_subblock_w,      // out_tensor_next_subblock_stride_w
        (std::uint32_t)out_subblock_h * N,  // out_tensor_next_subblock_stride_h
        (std::uint32_t)out_block_w,         // out_tensor_next_w_dim_block_stride
        (std::uint32_t)out_block_h * N,     // out_tensor_next_h_dim_block_stride
        // out subblock args
        (std::uint32_t)out_subblock_w,                     // out_subblock_w
        (std::uint32_t)out_subblock_h,                     // out_subblock_h
        (std::uint32_t)(out_subblock_w * out_subblock_h),  // out_subblocks_w * out_subblocks_h
        // batch args
        (std::uint32_t)M * N  // MtNt
    };

    if (bias_tensor.has_value()) {
        in1_sender_writer_compile_time_args.push_back((std::uint32_t)1);  // in3_tensor_stride_w
    } else {
        in1_sender_writer_compile_time_args.push_back(0);  // Placeholder; not used
    }

    in1_sender_writer_compile_time_args.push_back((std::uint32_t)fuse_op);
    in1_sender_writer_compile_time_args.push_back((std::uint32_t)fuse_op);

    // Append TensorAccessorArgs
    tt::tt_metal::TensorAccessorArgs(in1_tensor).append_to(in1_sender_writer_compile_time_args);
    tt::tt_metal::TensorAccessorArgs().append_to(in1_sender_writer_compile_time_args);  // placeholder for sparsity
    tt::tt_metal::TensorAccessorArgs(out_tensor).append_to(in1_sender_writer_compile_time_args);
    if (bias_tensor.has_value()) {
        tt::tt_metal::TensorAccessorArgs(*bias_tensor).append_to(in1_sender_writer_compile_time_args);
    }

    std::vector<uint32_t> in1_receiver_writer_compile_time_args = {
        // READER
        // in1 block args
        (std::uint32_t)in1_block_w * in0_block_w,  // in1_block_num_tiles
        // in0/in1 common args
        (std::uint32_t)num_blocks,        // num_blocks
        (std::uint32_t)out_num_blocks_x,  // out_num_blocks_x
        (std::uint32_t)out_num_blocks_y,  // out_num_blocks_y
        // in1 mcast args
        (std::uint32_t)in1_mcast_sender_semaphore_id,
        (std::uint32_t)in1_mcast_receiver_semaphore_id,
        // batch args
        (std::uint32_t)(reuse_in0_in_CB ? in1_B : in0_B),  // batch

        // WRITER
        // out tensor args
        (std::uint32_t)1,                   // out_tensor_stride_w
        (std::uint32_t)N,                   // out_tensor_stride_h
        (std::uint32_t)out_subblock_w,      // out_tensor_next_subblock_stride_w
        (std::uint32_t)out_subblock_h * N,  // out_tensor_next_subblock_stride_h
        (std::uint32_t)out_block_w,         // out_tensor_next_w_dim_block_stride
        (std::uint32_t)out_block_h * N,     // out_tensor_next_h_dim_block_stride
        // out subblock args
        (std::uint32_t)out_subblock_w,                     // out_subblock_w
        (std::uint32_t)out_subblock_h,                     // out_subblock_h
        (std::uint32_t)(out_subblock_w * out_subblock_h),  // out_subblocks_w * out_subblocks_h
        // batch args
        (std::uint32_t)M * N  // MtNt
    };

    if (bias_tensor.has_value()) {
        in1_receiver_writer_compile_time_args.push_back((std::uint32_t)in1_block_w);
    } else {
        in1_receiver_writer_compile_time_args.push_back(0);  // Placeholder; not used
    }
    in1_receiver_writer_compile_time_args.push_back((std::uint32_t)fuse_op);
    tt::tt_metal::TensorAccessorArgs(out_tensor).append_to(in1_receiver_writer_compile_time_args);

    std::map<std::string, std::string> mm_kernel_defines;
    std::map<std::string, std::string> mm_kernel_in0_sender_defines;
    std::map<std::string, std::string> mm_kernel_in1_sender_writer_defines;
    std::map<std::string, std::string> mm_kernel_in1_receiver_writer_defines;
    if (bias_tensor.has_value()) {
        mm_kernel_defines["FUSE_BIAS"] = "1";
        mm_kernel_in1_sender_writer_defines["FUSE_BIAS"] = "1";
        mm_kernel_in1_receiver_writer_defines["FUSE_BIAS"] = "1";
    }
    if (fused_activation.has_value()) {
        if (fused_activation.value().op_type == UnaryOpType::RELU) {
            mm_kernel_defines["PACK_RELU"] = "1";
        } else {
            mm_kernel_defines["SFPU_ACTIVATION"] = "1";
        }
    }
    if (packer_l1_acc_en) {
        mm_kernel_defines["PACKER_L1_ACC"] = "1";
    }
    if (fp32_dest_acc_en) {
        mm_kernel_defines["FP32_DEST_ACC_EN"] = "1";
    }
    if (in1_transpose_tile) {
        mm_kernel_defines["IN1_TRANSPOSE_TILE"] = "1";
    }

    ttnn::operations::compute_throttle_utils::add_stagger_defines_if_needed(
        device.arch(), num_cores, mm_kernel_defines);
    ttnn::operations::compute_throttle_utils::throttle_mm_perf(
        device.arch(), num_cores, mm_kernel_defines, throttle_level);

    if (in0_is_sharded) {
        mm_kernel_in0_sender_defines["IN0_SHARDED"] = "1";
    }
    if (output_is_sharded) {
        mm_kernel_in1_sender_writer_defines["OUT_SHARDED"] = "1";
        mm_kernel_in1_receiver_writer_defines["OUT_SHARDED"] = "1";
    }

    mm_kernel_in0_sender_defines["SKIP_MCAST"] = "1";

    if (in1_mcast_receiver_num_cores == 1) {
        mm_kernel_in1_sender_writer_defines["SKIP_MCAST"] = "1";
    }

    // Intermediate CB read
    /*
    Blackhole architecture alignment issue workaround for tiny tiles:

    Problem: When reading tiny tiles from DRAM to circular buffers (CB), address alignment
    issues occur. DRAM tile addresses are 64-byte aligned within each block, but L1 CB
    addresses are not necessarily aligned due to non-64-byte-aligned page sizes.

    Example scenario:
    - Two consecutive 544-byte tiles (16x32 tile of dtype bfloat8_b) stored on different DRAM banks
    - CB configured with size=2 to hold both tiles

    Result:
    - Tile 0: DRAM Bank 0, Address 64    → CB L1 Address 0   (64-byte aligned ✓)
    - Tile 1: DRAM Bank 1, Address 64    → CB L1 Address 544 (not 64-byte aligned ✗)

    Solution: Use an intermediate single-tile CB as a staging area. Read each tile into
    the intermediate CB first, then copy to the destination CB. This ensures proper
    alignment at the cost of additional memory bandwidth overhead.

    Note: This workaround should only be used for this specific alignment issue case.
    */

    // in1 is the reader of weights/output writer, and we choose to make it use the optimized reader noc
    tt_metal::NOC in0_noc = tt::tt_metal::detail::preferred_noc_for_dram_write(device.arch());
    tt_metal::NOC in1_noc = tt::tt_metal::detail::preferred_noc_for_dram_read(device.arch());

    auto mm_kernel_in0_sender_id = tt_metal::CreateKernel(
        program,
        "ttnn/cpp/ttnn/operations/experimental/quasar/matmul/device/kernels/dataflow/"
        "reader_bmm_tile_layout_in0_sender_padding.cpp",
        all_cores,
        tt_metal::DataMovementConfig{
            .processor = tt_metal::DataMovementProcessor::RISCV_1,
            .noc = in0_noc,
            .compile_args = in0_sender_compile_time_args,
            .defines = mm_kernel_in0_sender_defines,
            .named_compile_args = {
                {"cb_in0", tt::CBIndex::c_0},
                {"cb_in0_sharded", tt::CBIndex::c_2},
                {"cb_sparsity", tt::CBIndex::c_6},
            }});

    auto mm_kernel_in1_sender_writer_id = tt_metal::CreateKernel(
        program,
        "ttnn/cpp/ttnn/operations/experimental/quasar/matmul/device/kernels/dataflow/"
        "reader_bmm_tile_layout_in1_sender_writer_padding.cpp",
        in1_mcast_sender,
        tt_metal::DataMovementConfig{
            .processor = tt_metal::DataMovementProcessor::RISCV_0,
            .noc = in1_noc,
            .compile_args = in1_sender_writer_compile_time_args,
            .defines = mm_kernel_in1_sender_writer_defines,
            .named_compile_args = {
                {"cb_in1", tt::CBIndex::c_1},
                {"cb_bias", tt::CBIndex::c_3},
                {"cb_out", tt::CBIndex::c_4},
                {"cb_sparsity", tt::CBIndex::c_7},
            }});

    tt::tt_metal::KernelHandle mm_kernel_in1_receiver_writer_id = 0;
    if (in1_mcast_receivers.num_cores() > 0) {
        mm_kernel_in1_receiver_writer_id = tt_metal::CreateKernel(
            program,
            "ttnn/cpp/ttnn/operations/experimental/quasar/matmul/device/kernels/dataflow/"
            "reader_bmm_tile_layout_in1_receiver_writer_padding.cpp",
            in1_mcast_receivers,
            tt_metal::DataMovementConfig{
                .processor = tt_metal::DataMovementProcessor::RISCV_0,
                .noc = in1_noc,
                .compile_args = in1_receiver_writer_compile_time_args,
                .defines = mm_kernel_in1_receiver_writer_defines,
                .named_compile_args = {
                    {"cb_in1", tt::CBIndex::c_1},
                    {"cb_bias", tt::CBIndex::c_3},
                    {"cb_out", tt::CBIndex::c_4},
                }});
    }

    // Compute kernel compile time args

    uint32_t in0_num_subblocks = (out_block_h / out_subblock_h);
    uint32_t in0_block_num_tiles = out_subblock_h * in0_block_w * in0_num_subblocks;
    uint32_t in0_subblock_num_tiles = out_subblock_h * in0_block_w;

    uint32_t in1_num_subblocks = (out_block_w / out_subblock_w);
    uint32_t in1_block_num_tiles = out_subblock_w * in0_block_w * in1_num_subblocks;
    uint32_t in1_per_core_w = out_subblock_w * in1_num_subblocks;

    uint32_t out_subblock_num_tiles = out_subblock_h * out_subblock_w;

    std::vector<uint32_t> compute_kernel_args = {
        in0_block_w,             // in0_block_w
        in0_num_subblocks,       // in0_num_subblocks
        in0_block_num_tiles,     // in0_block_num_tiles
        in0_subblock_num_tiles,  // in0_subblock_num_tiles

        in1_num_subblocks,    // in1_num_subblocks
        in1_block_num_tiles,  // in1_block_num_tiles
        in1_per_core_w,       // in1_per_core_w

        num_blocks,        // num_blocks
        out_num_blocks_x,  // out_num_blocks_x
        out_num_blocks_y,  // out_num_blocks_y

        out_subblock_h,                     // out_subblock_h
        out_subblock_w,                     // out_subblock_w
        out_subblock_num_tiles,             // out_subblock_num_tiles
        (reuse_in0_in_CB ? in1_B : in0_B),  // batch
        out_block_tiles,                    // out_block_num_tiles

        untilize_out,  // untilize_out
        false,         // get_batch_from_reader
        in0_transpose_tile,
    };
    if (bias_tensor.has_value()) {
        compute_kernel_args.push_back(row_broadcast_bias ? 1u : 0u);
    }

    // Setup named compile args
    std::unordered_map<std::string, uint32_t> compute_named_compile_args = {
        {"cb_in0", tt::CBIndex::c_0},
        {"cb_in1", tt::CBIndex::c_1},
        {"cb_bias", tt::CBIndex::c_3},
        {"cb_out", tt::CBIndex::c_4},
        {"cb_intermed0", tt::CBIndex::c_5},
        {"cb_in0_transposed", tt::CBIndex::c_10},
        {"bias_ntiles", in1_per_core_w},
    };

    // Add activation type if needed
    if (fused_activation.has_value() && fused_activation.value().op_type != UnaryOpType::RELU) {
        using ttnn::operations::experimental::quasar::matmul::utilities::get_activation_params;
        const auto& activation = fused_activation.value();
        const auto params = get_activation_params(activation);
        compute_named_compile_args["activation_type"] = static_cast<uint32_t>(params.type);
        compute_named_compile_args["activation_param0"] = params.param0;
        compute_named_compile_args["activation_param1"] = params.param1;
        compute_named_compile_args["activation_param2"] = params.param2;
    }

    // Create compute kernel
    // bool fp32_dest_acc_en = false;
    // Gelu currently has better accuracy when run in approx mode
    // bool math_approx_mode = false;
    tt_metal::CreateKernel(
        program,
        "ttnn/cpp/ttnn/operations/experimental/quasar/matmul/device/kernels/compute/"
        "bmm_large_block_zm_fused_bias_activation.cpp",
        all_cores,
        tt_metal::ComputeConfig{
            .math_fidelity = math_fidelity,
            .fp32_dest_acc_en = fp32_dest_acc_en,
            .math_approx_mode = math_approx_mode,
            .compile_args = compute_kernel_args,
            .defines = mm_kernel_defines,
            .named_compile_args = compute_named_compile_args});

    // Create circular buffers
    uint32_t src0_cb_index = tt::CBIndex::c_0;
    tt_metal::CircularBufferConfig src0_cb_config =
        tt_metal::CircularBufferConfig(in0_CB_size, {{src0_cb_index, in0_data_format}})
            .set_page_size(src0_cb_index, in0_aligned_tile_size)
            .set_tile_dims(src0_cb_index, in0_tile);
    if (in0_is_sharded and not extract_shard_sub_blocks) {
        src0_cb_config = src0_cb_config.set_globally_allocated_address(in0_tensor);
    }
    auto cb_src0 = tt_metal::CreateCircularBuffer(program, all_cores, src0_cb_config);
    log_debug(
        LogOp,
        "CB {} :: PS = {}, NP = {}, TOTAL = {}",
        src0_cb_index,
        in0_single_tile_size,
        in0_CB_size / in0_single_tile_size,
        in0_CB_size);

    uint32_t src2_cb_index = tt::CBIndex::c_2;
    tt::tt_metal::CBHandle cb_src2 = 0;
    if (in0_is_sharded and extract_shard_sub_blocks) {  // in0_is_sharded is technically redundant
        tt_metal::CircularBufferConfig src2_cb_config =
            tt_metal::CircularBufferConfig(in2_CB_size, {{src2_cb_index, in0_data_format}})
                .set_page_size(src2_cb_index, in0_single_tile_size)
                .set_globally_allocated_address(in0_tensor)
                .set_tile_dims(src2_cb_index, in0_tile);
        cb_src2 = tt_metal::CreateCircularBuffer(program, all_cores, src2_cb_config);
        log_debug(
            LogOp,
            "CB {} :: PS = {}, NP = {}, TOTAL = {}",
            src2_cb_index,
            in0_single_tile_size,
            in2_CB_size / in0_single_tile_size,
            in2_CB_size);
    }

    uint32_t src1_cb_index = tt::CBIndex::c_1;
    tt_metal::CircularBufferConfig src1_cb_config =
        tt_metal::CircularBufferConfig(in1_CB_size, {{src1_cb_index, in1_data_format}})
            .set_page_size(src1_cb_index, in1_aligned_tile_size)
            .set_tile_dims(src1_cb_index, in1_tile);
    tt_metal::CreateCircularBuffer(program, all_cores, src1_cb_config);
    log_debug(
        LogOp,
        "CB {} :: PS = {}, NP = {}, TOTAL = {}",
        src1_cb_index,
        in1_single_tile_size,
        in1_CB_size / in1_single_tile_size,
        in1_CB_size);

    uint32_t output_cb_index = tt::CBIndex::c_4;
    uint32_t interm0_cb_index = tt::CBIndex::c_5;
    tt_metal::CircularBufferConfig interm0_cb_config =
        tt_metal::CircularBufferConfig(0, {{interm0_cb_index, interm0_data_format}});
    tt_metal::CircularBufferConfig output_cb_config =
        tt_metal::CircularBufferConfig(0, {{output_cb_index, output_data_format}});

    if (do_not_inplace_interm0_out_CB || (interm0_data_format != output_data_format) ||
        (untilize_out && (in1_num_subblocks > 1))) {
        // output
        std::map<uint8_t, tt::DataFormat> output_cb_data_format_spec{
            {output_cb_index, output_data_format},
        };
        output_cb_config = tt_metal::CircularBufferConfig(out_CB_size, output_cb_data_format_spec)
                               .set_page_size(output_cb_index, output_single_tile_size)
                               .set_tile_dims(output_cb_index, output_tile);
        // interm0
        std::map<uint8_t, tt::DataFormat> interm0_cb_data_format_spec{
            {interm0_cb_index, interm0_data_format},
        };
        interm0_cb_config = tt_metal::CircularBufferConfig(interm0_CB_size, interm0_cb_data_format_spec)
                                .set_page_size(interm0_cb_index, interm0_single_tile_size)
                                .set_tile_dims(interm0_cb_index, output_tile);

        tt_metal::CreateCircularBuffer(program, CoreRangeSet({all_cores}), interm0_cb_config);
        log_debug(
            LogOp,
            "CB {} :: PS = {}, NP = {}, TOTAL = {}",
            interm0_cb_index,
            interm0_single_tile_size,
            interm0_CB_size / interm0_single_tile_size,
            interm0_CB_size);
    } else {
        // share buffer
        std::map<uint8_t, tt::DataFormat> output_cb_data_format_spec{
            {output_cb_index, output_data_format}, {interm0_cb_index, interm0_data_format}};
        output_cb_config = tt_metal::CircularBufferConfig(out_CB_size, output_cb_data_format_spec)
                               .set_page_size(output_cb_index, output_single_tile_size)
                               .set_page_size(interm0_cb_index, interm0_single_tile_size)
                               .set_tile_dims(output_cb_index, output_tile)
                               .set_tile_dims(interm0_cb_index, output_tile);
    }

    if (output_is_sharded) {
        output_cb_config = output_cb_config.set_globally_allocated_address(out_tensor);
    }
    auto cb_output = tt_metal::CreateCircularBuffer(program, all_cores, output_cb_config);
    log_debug(
        LogOp,
        "CB {} :: PS = {}, NP = {}, TOTAL = {}",
        output_cb_index,
        output_single_tile_size,
        out_CB_size / output_single_tile_size,
        out_CB_size);

    if (bias_tensor.has_value()) {
        uint32_t src3_cb_index = tt::CBIndex::c_3;
        tt_metal::CircularBufferConfig cb_src3_config =
            tt_metal::CircularBufferConfig(in3_CB_size, {{src3_cb_index, bias_data_format}})
                .set_page_size(src3_cb_index, bias_aligned_tile_size)
                .set_tile_dims(src3_cb_index, bias_tile);
        tt_metal::CreateCircularBuffer(program, all_cores, cb_src3_config);
        log_debug(
            LogOp,
            "CB {} :: PS = {}, NP = {}, TOTAL = {}",
            src3_cb_index,
            bias_aligned_tile_size,
            in3_CB_size / bias_aligned_tile_size,
            in3_CB_size);
    }

    // Intermediate CB read

    if (in0_transpose_tile) {
        const uint32_t in0_transpose_cb_index = tt::CBIndex::c_10;
        auto in0_transpose_cb_config =
            tt_metal::CircularBufferConfig(in0_CB_size, {{in0_transpose_cb_index, in0_data_format}})
                .set_page_size(in0_transpose_cb_index, in0_aligned_tile_size)
                .set_tile_dims(in0_transpose_cb_index, in0_tile);
        tt_metal::CreateCircularBuffer(program, all_cores, in0_transpose_cb_config);
    }

    // Parameters for last row, col, or block
    uint32_t last_per_core_M = M % per_core_M == 0 ? per_core_M : M % per_core_M;
    uint32_t last_out_block_h = last_per_core_M % out_block_h == 0 ? out_block_h : last_per_core_M % out_block_h;
    uint32_t last_out_num_blocks_h = ((last_per_core_M - 1) / out_block_h) + 1;
    uint32_t last_block_num_nonzero_subblocks_h = ((last_out_block_h - 1) / out_subblock_h) + 1;
    uint32_t last_subblock_of_last_block_h =
        last_out_block_h % out_subblock_h == 0 ? out_subblock_h : last_out_block_h % out_subblock_h;
    uint32_t last_block_padded_block_tiles_h_skip =
        (out_block_h / out_subblock_h - last_block_num_nonzero_subblocks_h) * (out_block_w * out_subblock_h);

    // W-dim padding parameters for the last block in X (ported from tt-metal PR #48923). Without these,
    // the receiver-writer emits full per_core_N-wide writes for the last X block even when N is not
    // divisible by per_core_N, sending pages past the tensor's logical extent -> OOB writes past the L1
    // allocation on the far banks (can manifest as a hang). The 2D factory already handles this.
    uint32_t last_per_core_N = N % per_core_N == 0 ? per_core_N : N % per_core_N;
    uint32_t last_out_block_w = last_per_core_N % out_block_w == 0 ? out_block_w : last_per_core_N % out_block_w;
    uint32_t last_block_num_nonzero_subblocks_w = ((last_out_block_w - 1) / out_subblock_w) + 1;
    uint32_t last_subblock_of_last_block_w =
        last_out_block_w % out_subblock_w == 0 ? out_subblock_w : last_out_block_w % out_subblock_w;
    uint32_t last_block_padded_subblock_tiles_addr_skip =
        output_single_tile_size * (out_subblock_w - last_subblock_of_last_block_w);
    uint32_t last_block_padded_block_tiles_w_skip =
        (out_subblock_w * out_subblock_h) * (out_block_w / out_subblock_w - last_block_num_nonzero_subblocks_w);

    CoreCoord start_core_noc = bottom_right_core_physical;
    CoreCoord end_core_noc = top_left_core_physical;
    // A multicast rectangle must be specified with start <= end. Two arch paths (see the in0 note above):
    //  * WH/BH: an in1 NOC_0 multicast runs high->low, so swap start/end (unchanged).
    //  * Quasar (single NOC, non-torus): force ascending via component-wise min/max regardless of NOC,
    //    else the reversed [max..min] rectangle hangs the sender on mcast acks. (#48552)
    if (device.arch() == tt::ARCH::QUASAR) {
        CoreCoord lo = {std::min(start_core_noc.x, end_core_noc.x), std::min(start_core_noc.y, end_core_noc.y)};
        CoreCoord hi = {std::max(start_core_noc.x, end_core_noc.x), std::max(start_core_noc.y, end_core_noc.y)};
        start_core_noc = lo;
        end_core_noc = hi;
    } else if (in1_noc == tt::tt_metal::NOC::NOC_0) {
        std::swap(start_core_noc, end_core_noc);
    }

    const auto& cores = corerange_to_cores(all_cores, std::nullopt, row_major);
    for (uint32_t i = 0; i < num_cores; ++i) {
        const auto& core = cores[i];
        uint32_t output_idx_x = i / num_blocks_y;
        uint32_t output_idx_y = i % num_blocks_y;

        // in0 sender and in1 sender
        if (core == start_core) {
            std::vector<uint32_t> mm_in1_sender_writer_args = {
                // READER
                // in1 tensor args
                (std::uint32_t)in1_tensor.address(),
                (std::uint32_t)in1_tensor_start_tile_id_stride * output_idx_x,  // in1_tensor_start_tile_id
                // in1 mcast args
                (std::uint32_t)start_core_noc.x,  // in1_mcast_dest_noc_start_x
                (std::uint32_t)start_core_noc.y,  // in1_mcast_dest_noc_start_y
                (std::uint32_t)end_core_noc.x,    // in1_mcast_dest_noc_end_x
                (std::uint32_t)end_core_noc.y,    // in1_mcast_dest_noc_end_y

                // sparsity args
                (std::uint32_t)0,  // sparsity_addr

                // WRITER
                // out tensor args
                (std::uint32_t)out_tensor.address(),
                ((std::uint32_t)output_idx_x * per_core_N) +
                    (output_idx_y * per_core_M * N),  // out_tensor_start_tile_id

                // padding args (READER)
                (std::uint32_t)out_block_w,  // last_block_w
                // padding args (WRITER)
                (std::uint32_t)out_block_h / out_subblock_h,
                (std::uint32_t)out_subblock_h,
                (std::uint32_t)0,
                (std::uint32_t)out_block_w / out_subblock_w,
                (std::uint32_t)out_block_w / out_subblock_w,
                (std::uint32_t)out_subblock_w,
                (std::uint32_t)0,
                (std::uint32_t)0};

            if (bias_tensor.has_value()) {
                mm_in1_sender_writer_args.push_back((std::uint32_t)bias_tensor->address());  // smuggled-rta-ok
                mm_in1_sender_writer_args.push_back(
                    (std::uint32_t)per_core_N * output_idx_x);  // in3_tensor_start_tile_id
            } else {
                mm_in1_sender_writer_args.push_back(0);
                mm_in1_sender_writer_args.push_back(0);
            }
            if (!output_is_sharded) {
                mm_in1_sender_writer_args.push_back(out_num_blocks_x);
            }

            tt_metal::SetRuntimeArgs(
                program, mm_kernel_in1_sender_writer_id, core, mm_in1_sender_writer_args);  // RISCV_1_default
        }
        // in0 sender and in1 receiver
        else {
            std::vector<uint32_t> mm_in1_receiver_writer_args = {
                // READER
                // in1 mcast args
                (std::uint32_t)top_left_core_physical.x,  // in1_mcast_sender_noc_x
                (std::uint32_t)top_left_core_physical.y,  // in1_mcast_sender_noc_y

                // WRITER
                // out tensor args
                (std::uint32_t)out_tensor.address(),  // out_tensor_addr
                ((std::uint32_t)output_idx_x * per_core_N) +
                    (output_idx_y * per_core_M * N)  // out_tensor_start_tile_id
            };

            {
                // padding args (WRITER): H-dim tail depends on output_idx_y == num_blocks_y - 1;
                // W-dim tail depends on output_idx_x == num_blocks_x - 1. Independent (PR #48923).
                bool last_y = (output_idx_y == num_blocks_y - 1);
                bool last_x = (output_idx_x == num_blocks_x - 1);
                mm_in1_receiver_writer_args.push_back(out_block_h / out_subblock_h);
                mm_in1_receiver_writer_args.push_back(
                    last_y ? last_block_num_nonzero_subblocks_h : out_block_h / out_subblock_h);
                mm_in1_receiver_writer_args.push_back(last_y ? last_subblock_of_last_block_h : out_subblock_h);
                mm_in1_receiver_writer_args.push_back(last_y ? last_block_padded_block_tiles_h_skip : 0);
                mm_in1_receiver_writer_args.push_back(out_block_w / out_subblock_w);
                mm_in1_receiver_writer_args.push_back(
                    last_x ? last_block_num_nonzero_subblocks_w : out_block_w / out_subblock_w);
                mm_in1_receiver_writer_args.push_back(last_x ? last_subblock_of_last_block_w : out_subblock_w);
                mm_in1_receiver_writer_args.push_back(last_x ? last_block_padded_subblock_tiles_addr_skip : 0);
                mm_in1_receiver_writer_args.push_back(last_x ? last_block_padded_block_tiles_w_skip : 0);
            }
            if (!output_is_sharded) {
                if (output_idx_y == num_blocks_y - 1) {
                    mm_in1_receiver_writer_args.push_back(last_out_num_blocks_h);
                    mm_in1_receiver_writer_args.push_back(out_num_blocks_x);
                } else {
                    mm_in1_receiver_writer_args.push_back(out_num_blocks_y);
                    mm_in1_receiver_writer_args.push_back(out_num_blocks_x);
                }
            }

            tt_metal::SetRuntimeArgs(
                program,
                mm_kernel_in1_receiver_writer_id,
                core,
                mm_in1_receiver_writer_args);  // RISCV_0_default
        }
        std::vector<uint32_t> mm_in0_sender_args = {
            // in0 tensor args
            (std::uint32_t)in0_tensor.address(),
            (std::uint32_t)in0_tensor_start_tile_id_stride * output_idx_y,  // in0_tensor_start_tile_id
            // in0 mcast args
            (std::uint32_t)0,  // in0_mcast_dest_noc_start_x
            (std::uint32_t)0,  // in0_mcast_dest_noc_start_y
            (std::uint32_t)0,  // in0_mcast_dest_noc_end_x
            (std::uint32_t)0,  // in0_mcast_dest_noc_end_y

            // padding args
            (std::uint32_t)per_core_M,  // last_block_h

            // sparsity args
            (std::uint32_t)0,  // sparsity_addr
        };
        tt_metal::SetRuntimeArgs(program, mm_kernel_in0_sender_id, core, mm_in0_sender_args);  // RISCV_1_default
    }
    return MatmulMultiCoreReuseMcast1DProgramFactory::shared_variables_t{
        {mm_kernel_in0_sender_id, mm_kernel_in1_sender_writer_id, mm_kernel_in1_receiver_writer_id},
        {cb_src0, cb_src2, cb_output},
        extract_shard_sub_blocks,
        start_core,
        cores,
        0,
        ttnn::prim::qsr::Matmul1DType::MCAST_IN1};
}

enum class CORE_TYPE : uint32_t { IDLE_CORE = 0, WORKER_CORE = 1, HOP_CORE = 2 };

MatmulMultiCoreReuseMcast1DProgramFactory::shared_variables_t process_gather_in0_program_and_create_override_variables(
    tt_metal::Program& program,
    const ttnn::Tensor& a,
    const std::vector<ttnn::Tensor>& b_tensors,
    const tt_metal::distributed::MeshDevice& device,
    tt::tt_metal::MathFidelity math_fidelity,
    bool fp32_dest_acc_en,
    bool math_approx_mode,
    bool packer_l1_acc,
    bool dst_full_sync_en,
    CoreCoord /*compute_with_storage_grid_size*/,
    ttnn::operations::compute_throttle_utils::ThrottleLevel throttle_level,
    uint32_t base_cb_index,
    uint32_t /*B*/,
    uint32_t /*M*/,
    uint32_t /*N*/,
    uint32_t K,
    bool /*bcast_batch*/,
    uint32_t in0_block_w,
    uint32_t out_subblock_h,
    uint32_t out_subblock_w,
    uint32_t per_core_M,
    uint32_t per_core_N,
    std::optional<UnaryWithParam> fused_activation,
    const CoreRangeSet& hop_cores,
    const MeshTensor& in0_tensor,
    const MeshTensor& in1_tensor,
    std::vector<std::reference_wrapper<const tt::tt_metal::MeshTensor>> out_buffers,
    const tt::tt_metal::Tile& in0_tile,
    const tt::tt_metal::Tile& in1_tile,
    const tt::tt_metal::Tile& output_tile,
    tt::DataFormat in0_data_format,
    tt::DataFormat in1_data_format,
    tt::DataFormat output_data_format,
    bool untilize_out,
    const std::optional<const tt::tt_metal::experimental::GlobalCircularBuffer>& global_cb,
    uint32_t num_global_cb_receivers,
    const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id,
    std::optional<CoreRangeSet> restricted_cores,
    std::optional<ttnn::experimental::ccl::MatmulFusedOpSignaler>& fused_op_signaler) {
    const auto& b = b_tensors[0];
    const auto num_output_cb = out_buffers.size();
    const auto batch = b_tensors.size();
    const bool in1_is_dram_interleaved = in1_tensor.memory_config().is_dram() && !b.is_sharded();
    const bool in1_is_dram_sharded =
        in1_tensor.memory_config().is_dram() && b.is_sharded() && !global_cb.has_value();  // read from DRAM directly

    /* Core setup */
    constexpr bool row_major = true;
    CoreRangeSet all_worker_cores = a.shard_spec().value().grid;
    CoreRangeSet non_idle_cores = all_worker_cores.merge(hop_cores);
    CoreRangeSet all_cores = non_idle_cores;
    std::vector<CoreRange> non_idle_cores_vec;
    auto subdevice_cores = device.worker_cores(
        tt::tt_metal::HalProgrammableCoreType::TENSIX,
        sub_device_id.has_value() ? *sub_device_id : device.get_sub_device_ids().at(0));
    if (restricted_cores.has_value()) {
        subdevice_cores = subdevice_cores.subtract(restricted_cores.value());
    }
    for (const auto& cr : subdevice_cores.ranges()) {
        auto intersection = non_idle_cores.intersection(cr);
        if (intersection.empty()) {
            continue;
        }
        bool is_rectangular = cr.end_coord.x > cr.start_coord.x && cr.end_coord.y > cr.start_coord.y;
        if (is_rectangular) {
            non_idle_cores_vec.push_back(intersection.bounding_box());
        } else {
            for (const auto& ir : intersection.ranges()) {
                non_idle_cores_vec.push_back(ir);
            }
        }
    }
    all_cores = CoreRangeSet(non_idle_cores_vec);
    std::vector<CoreRange> ring_list = all_worker_cores.ranges();
    std::vector<CoreRange> hop_list = hop_cores.ranges();
    ring_list.insert(ring_list.end(), hop_list.begin(), hop_list.end());

    CoreRangeSet ring_cores = CoreRangeSet(ring_list);
    const uint32_t num_cores = all_worker_cores.num_cores();
    const uint32_t ring_size = num_cores;

    uint32_t num_hop_cores = hop_cores.num_cores();
    bool use_hop_cores = num_hop_cores > 0;

    /* Inner dim padding */
    const uint32_t Kt_pad = in0_tensor.shard_spec()->shape[1] / in0_tile.get_width() * num_cores;
    in0_block_w = Kt_pad / num_cores;

    uint32_t num_blocks = Kt_pad / in0_block_w;
    // Only enable packer l1 accumulation when there are spills, otherwise
    // unnecessary overhead for reconfigs are added
    bool packer_l1_acc_en = packer_l1_acc && num_blocks > 1;

    bool use_global_cb = global_cb.has_value();

    // if fp32 enabled then we pack fp32 in l1, if not, then we pack fp16 in l1
    tt::DataFormat interm0_data_format = operations::experimental::quasar::matmul::utilities::get_interm_data_format(
        packer_l1_acc_en, fp32_dest_acc_en, output_data_format);

    uint32_t in0_single_tile_size = in0_tile.get_tile_size(in0_data_format);
    uint32_t in1_single_tile_size = in1_tile.get_tile_size(in1_data_format);
    uint32_t output_single_tile_size = output_tile.get_tile_size(output_data_format);
    uint32_t interm0_single_tile_size = output_tile.get_tile_size(interm0_data_format);

    /* in0 */
    uint32_t in0_shard_width_in_tiles = in0_tensor.shard_spec()->shape[1] / in0_tile.get_width();
    uint32_t in0_CB_tiles = per_core_M * in0_shard_width_in_tiles;
    uint32_t in0_CB_size = in0_CB_tiles * in0_single_tile_size;

    /* in1 */
    uint32_t in1_shard_height_in_tiles = 0;
    uint32_t in1_shard_width_in_tiles = 0;
    uint32_t in1_CB_tiles = 0;

    const auto& bshape =
        operations::experimental::quasar::matmul::utilities::get_matmul_tensor_padded_shape(b, /*transpose=*/false);
    uint32_t in1_tensor_width_in_tiles = bshape[-1] / in1_tile.get_width();

    if (in1_is_dram_sharded || in1_is_dram_interleaved) {
        in1_CB_tiles = 2 * in0_shard_width_in_tiles * per_core_N;  // Double buffered
    } else if (use_global_cb) {
        // in1 is fed via the remote GCB CB (created from global_cb->size() below), so this
        // local in1_CB_size is dead. Skip reading the weight's legacy shard_spec — a
        // receiver-contiguous weight is allocated with an NdShardSpec (no legacy shard_spec),
        // and the per-receiver block geometry is fully described by per_core_N / the GCB page.
        in1_shard_height_in_tiles = in0_block_w;
        in1_shard_width_in_tiles = per_core_N;
        in1_CB_tiles = in1_shard_height_in_tiles * in1_shard_width_in_tiles;
    } else {
        in1_shard_height_in_tiles = in1_tensor.shard_spec()->shape[0] / in1_tile.get_height();
        in1_shard_width_in_tiles = in1_tensor.shard_spec()->shape[1] / in1_tile.get_width() / num_global_cb_receivers;
        in1_CB_tiles = in1_shard_height_in_tiles * in1_shard_width_in_tiles;
    }
    uint32_t in1_CB_size = in1_CB_tiles * in1_single_tile_size;

    // get the max page size based on num tiles
    uint32_t per_core_N_size_bytes = per_core_N * in1_single_tile_size;
    uint32_t max_packet_size = 8192;
    uint32_t in1_block_page_size = per_core_N_size_bytes > max_packet_size ? max_packet_size : per_core_N_size_bytes;
    uint32_t in1_block_page_size_last =
        per_core_N_size_bytes > max_packet_size ? per_core_N_size_bytes % max_packet_size : per_core_N_size_bytes;
    uint32_t in1_block_width_num_pages = (per_core_N_size_bytes + in1_block_page_size - 1) / in1_block_page_size;
    uint32_t in1_shard_width_in_dram = 0;
    if (in1_is_dram_sharded) {
        in1_shard_width_in_dram = in1_tensor.shard_spec()->shape[1] / in1_tile.get_width();
    }

    /* in2 */
    uint32_t in2_single_tile_size = in0_single_tile_size;
    uint32_t in2_CB_tiles = (ring_size - 1) * in0_CB_tiles;  // All shards except local
    // A one-core ring has no remote shards, but a circular buffer cannot be zero-sized.
    uint32_t in2_CB_size = std::max(in2_CB_tiles, 1u) * in2_single_tile_size;

    /* out */
    uint32_t out_block_tiles = per_core_M * per_core_N;
    uint32_t out_CB_tiles = out_block_tiles;  // No double buffer
    uint32_t out_CB_size = out_CB_tiles * output_single_tile_size;
    uint32_t interm0_CB_size = out_CB_tiles * interm0_single_tile_size;

    uint32_t K_ = K;
    std::vector<uint32_t> unpadded_in0_shard_widths_in_tiles(num_cores, 0);
    for (uint32_t i = 0; i < num_cores && K_ > 0; ++i) {
        unpadded_in0_shard_widths_in_tiles[i] = std::min(K_, in0_shard_width_in_tiles);
        K_ -= unpadded_in0_shard_widths_in_tiles[i];
    }

    /* semaphores */
    auto in0_signal_semaphore_id = tt_metal::CreateSemaphore(program, all_cores, INVALID);

    uint32_t in0_num_subblocks = (per_core_M / out_subblock_h);
    uint32_t in0_block_num_tiles = out_subblock_h * in0_block_w * in0_num_subblocks;
    uint32_t in0_subblock_num_tiles = out_subblock_h * in0_block_w;
    uint32_t in1_num_subblocks = per_core_N / out_subblock_w;
    uint32_t in1_block_height_in_tiles = in0_block_w;
    uint32_t in1_block_num_tiles = out_subblock_w * in1_block_height_in_tiles * in1_num_subblocks;
    uint32_t in1_block_size_bytes = in1_block_num_tiles * in1_single_tile_size;
    uint32_t in1_tensor_size_bytes = in1_block_num_tiles * num_blocks * in1_single_tile_size;
    uint32_t in1_per_core_w = out_subblock_w * in1_num_subblocks;
    uint32_t out_subblock_num_tiles = out_subblock_h * out_subblock_w;

    /* Create circular buffers */
    uint32_t src0_cb_index = base_cb_index;
    tt_metal::CircularBufferConfig src0_cb_config =
        tt_metal::CircularBufferConfig(in0_CB_size, {{src0_cb_index, in0_data_format}})
            .set_page_size(src0_cb_index, in0_single_tile_size)
            .set_tile_dims(src0_cb_index, in0_tile)
            .set_globally_allocated_address(in0_tensor);
    auto cb_src0 = tt_metal::CreateCircularBuffer(program, all_cores, src0_cb_config);

    uint32_t src1_cb_index = base_cb_index + 1;
    tt::tt_metal::CBHandle cb_src1;
    uint32_t remote_cb_index = tt::CBIndex::c_31;
    if (use_global_cb) {
        uint32_t in1_block_size_bytes = in1_single_tile_size * in1_block_num_tiles;
        tt_metal::CircularBufferConfig remote_cb_config =
            tt_metal::CircularBufferConfig((global_cb->size() / in1_block_size_bytes) * in1_block_size_bytes);
        remote_cb_config.remote_index(remote_cb_index)
            .set_page_size(in1_block_size_bytes)
            .set_data_format(in1_data_format);
        remote_cb_config.index(src1_cb_index).set_page_size(in1_single_tile_size).set_data_format(in1_data_format);
        cb_src1 = tt_metal::experimental::CreateCircularBuffer(program, all_cores, remote_cb_config, *global_cb);
    } else {
        tt_metal::CircularBufferConfig src1_cb_config =
            tt_metal::CircularBufferConfig(in1_CB_size, {{src1_cb_index, in1_data_format}})
                .set_page_size(src1_cb_index, in1_single_tile_size)
                .set_tile_dims(src1_cb_index, in1_tile);
        if (!in1_is_dram_interleaved && !in1_is_dram_sharded) {
            src1_cb_config = src1_cb_config.set_globally_allocated_address(in1_tensor);
        }
        cb_src1 = tt_metal::CreateCircularBuffer(program, all_cores, src1_cb_config);
    }

    uint32_t src2_cb_index = base_cb_index + 2;
    tt_metal::CircularBufferConfig src2_cb_config =
        tt_metal::CircularBufferConfig(in2_CB_size, {{src2_cb_index, in0_data_format}})
            .set_page_size(src2_cb_index, in2_single_tile_size)
            .set_tile_dims(src2_cb_index, in0_tile);
    tt_metal::CreateCircularBuffer(program, all_cores, src2_cb_config);

    uint32_t sync_cb_index = base_cb_index + 3;
    uint32_t sync_cb_size_bytes = 16;
    tt_metal::CircularBufferConfig sync_cb_config =
        tt_metal::CircularBufferConfig(sync_cb_size_bytes, {{sync_cb_index, DataFormat::UInt16}})
            .set_page_size(sync_cb_index, sync_cb_size_bytes);
    tt_metal::CreateCircularBuffer(program, all_cores, sync_cb_config);

    uint32_t sync_cb2_index = base_cb_index + 4;
    uint32_t sync_cb2_size_bytes = 16;
    tt_metal::CircularBufferConfig sync_cb2_config =
        tt_metal::CircularBufferConfig(sync_cb2_size_bytes, {{sync_cb2_index, DataFormat::UInt16}})
            .set_page_size(sync_cb2_index, sync_cb2_size_bytes);
    tt_metal::CreateCircularBuffer(program, all_cores, sync_cb2_config);

    const uint32_t output_cb_index_base = base_cb_index + 5;  // output operands start at index 16
    const uint32_t interm0_cb_index_base = base_cb_index + 6;
    tt_metal::CircularBufferConfig interm0_cb_config =
        tt_metal::CircularBufferConfig(0, {{interm0_cb_index_base, interm0_data_format}});
    tt_metal::CircularBufferConfig output_cb_config =
        tt_metal::CircularBufferConfig(0, {{output_cb_index_base, output_data_format}});
    std::vector<tt::tt_metal::CBHandle> cb_outputs;
    std::vector<tt::tt_metal::CBHandle> output_cb_indices;
    std::vector<tt::tt_metal::CBHandle> interm_cb_indices;

    if ((interm0_data_format != output_data_format) || (untilize_out && (in1_num_subblocks > 1))) {
        // interm0
        std::map<uint8_t, tt::DataFormat> interm0_cb_data_format_spec{
            {interm0_cb_index_base, interm0_data_format},
        };
        interm0_cb_config = tt_metal::CircularBufferConfig(interm0_CB_size, interm0_cb_data_format_spec)
                                .set_page_size(interm0_cb_index_base, interm0_single_tile_size)
                                .set_tile_dims(interm0_cb_index_base, output_tile);

        tt_metal::CreateCircularBuffer(program, all_cores, interm0_cb_config);

        for (uint32_t i = 0; i < out_buffers.size(); ++i) {
            const auto& out_buffer = out_buffers[i];
            const uint32_t output_cb_index = output_cb_index_base + i * 2;  // 5, 7, 9...
            TT_FATAL(
                output_cb_index <= tt::CBIndex::c_31,
                "Output circular buffer index {} exceeds maximum value {}",
                output_cb_index,
                tt::CBIndex::c_31);
            // output
            std::map<uint8_t, tt::DataFormat> output_cb_data_format_spec{
                {output_cb_index, output_data_format},
            };
            output_cb_config = tt_metal::CircularBufferConfig(out_CB_size, output_cb_data_format_spec)
                                   .set_page_size(output_cb_index, output_single_tile_size)
                                   .set_tile_dims(output_cb_index, output_tile)
                                   .set_globally_allocated_address(out_buffer);
            auto cb_output = tt_metal::CreateCircularBuffer(program, all_cores, output_cb_config);
            cb_outputs.push_back(cb_output);
            output_cb_indices.push_back(output_cb_index);
            interm_cb_indices.push_back(interm0_cb_index_base);
        }
    } else {
        for (uint32_t i = 0; i < out_buffers.size(); ++i) {
            const auto& out_buffer = out_buffers[i];
            const uint32_t output_cb_index = output_cb_index_base + i * 2;    // 5, 7, 9...
            const uint32_t interm0_cb_index = interm0_cb_index_base + i * 2;  // 6, 8, 10...
            TT_FATAL(
                output_cb_index <= tt::CBIndex::c_31,
                "Output circular buffer index {} exceeds maximum value {}",
                output_cb_index,
                tt::CBIndex::c_31);
            TT_FATAL(
                interm0_cb_index <= tt::CBIndex::c_31,
                "Interm circular buffer index {} exceeds maximum value {}",
                interm0_cb_index,
                tt::CBIndex::c_31);
            // share buffer
            std::map<uint8_t, tt::DataFormat> output_cb_data_format_spec{
                {output_cb_index, output_data_format}, {interm0_cb_index, interm0_data_format}};
            output_cb_config = tt_metal::CircularBufferConfig(out_CB_size, output_cb_data_format_spec)
                                   .set_page_size(output_cb_index, output_single_tile_size)
                                   .set_page_size(interm0_cb_index, interm0_single_tile_size)
                                   .set_tile_dims(output_cb_index, output_tile)
                                   .set_tile_dims(interm0_cb_index, output_tile)
                                   .set_globally_allocated_address(out_buffer);
            auto cb_output = tt_metal::CreateCircularBuffer(program, all_cores, output_cb_config);
            cb_outputs.push_back(cb_output);
            output_cb_indices.push_back(output_cb_index);
            interm_cb_indices.push_back(interm0_cb_index);
        }
    }

    /* Compile time args */
    std::vector<uint32_t> in0_sender_compile_time_args = {
        (std::uint32_t)in0_shard_width_in_tiles,
        (std::uint32_t)per_core_M,  // in0_shard_height_in_tiles
        (std::uint32_t)batch,       // batch
        (std::uint32_t)ring_size,   // ring_size
        (std::uint32_t)in0_signal_semaphore_id,
    };

    std::vector<uint32_t> in1_sender_writer_compile_time_args = {
        (std::uint32_t)in1_is_dram_interleaved,    // in1_is_dram_interleaved
        (std::uint32_t)in1_is_dram_sharded,        // in1_is_dram_sharded
        (std::uint32_t)in1_block_height_in_tiles,  // in1_block_height_in_tiles
        (std::uint32_t)per_core_N,                 // in1_block_width_in_tiles
        (std::uint32_t)in1_tensor_width_in_tiles,  // in1_tensor_width_in_tiles
        (std::uint32_t)num_blocks,                 // num_blocks
        (std::uint32_t)batch,                      // batch
        (std::uint32_t)in1_block_page_size,
        (std::uint32_t)in1_block_page_size_last,
        (std::uint32_t)in1_block_width_num_pages,
        (std::uint32_t)in1_shard_width_in_dram,
        (std::uint32_t)fused_op_signaler.has_value(),
    };
    tt::tt_metal::TensorAccessorArgs(in1_tensor).append_to(in1_sender_writer_compile_time_args);

    /* compute kernel args */
    const uint32_t out_block_num_subblocks = out_block_tiles / out_subblock_num_tiles;
    TT_FATAL(
        out_block_num_subblocks == 1 || !untilize_out,
        "untilize_out is not supported for cases that out_block_num_subblocks > 1");
    std::vector<uint32_t> compute_kernel_args = {
        in0_block_w,             // in0_block_w
        in0_num_subblocks,       // in0_num_subblocks
        in0_block_num_tiles,     // in0_block_num_tiles
        in0_subblock_num_tiles,  // in0_subblock_num_tiles

        in1_num_subblocks,      // in1_num_subblocks
        in1_block_num_tiles,    // in1_block_num_tiles
        in1_block_size_bytes,   // in1_block_size_bytes
        in1_tensor_size_bytes,  // in1_tensor_size_bytes
        in1_per_core_w,         // in1_per_core_w

        num_blocks,  // num_blocks

        out_subblock_h,          // out_subblock_h
        out_subblock_w,          // out_subblock_w
        out_subblock_num_tiles,  // out_subblock_num_tiles
        batch,                   // batch
        out_block_tiles,         // out_block_num_tiles

        untilize_out,             // untilize_out
        in1_is_dram_interleaved,  // in1_is_dram_interleaved
        in1_is_dram_sharded,      // in1_is_dram_sharded
    };
    std::unordered_map<std::string, uint32_t> compute_named_compile_args = {
        {"cb_in0", src0_cb_index},
        {"cb_in1", src1_cb_index},
        {"cb_in2", src2_cb_index},
        {"cb_sync", sync_cb_index},
        {"cb_sync2", sync_cb2_index},
    };
    for (uint32_t i = 0; i < num_output_cb; ++i) {
        compute_named_compile_args["cb_mm_out_" + std::to_string(i)] = output_cb_indices[i];
    }
    for (uint32_t i = 0; i < num_output_cb; ++i) {
        compute_named_compile_args["cb_mm_partials_" + std::to_string(i)] = interm_cb_indices[i];
    }

    /* Kernel defines */
    std::map<std::string, std::string> mm_in1_kernel_defines;
    std::map<std::string, std::string> mm_kernel_defines;

    if (use_global_cb) {
        mm_in1_kernel_defines["ENABLE_GLOBAL_CB"] = "1";
        mm_kernel_defines["ENABLE_GLOBAL_CB"] = "1";
    }

    if (fused_activation.has_value()) {
        const auto& activation = fused_activation.value();
        const auto& op_type = activation.op_type;
        if (op_type == UnaryOpType::RELU) {
            mm_kernel_defines["PACK_RELU"] = "1";
        } else {
            mm_kernel_defines["SFPU_ACTIVATION"] = "1";
            using ttnn::operations::experimental::quasar::matmul::utilities::get_activation_params;
            const auto params = get_activation_params(activation);
            compute_named_compile_args["activation_type"] = static_cast<uint32_t>(params.type);
            compute_named_compile_args["activation_param0"] = params.param0;
            compute_named_compile_args["activation_param1"] = params.param1;
            compute_named_compile_args["activation_param2"] = params.param2;
        }
    }
    if (packer_l1_acc_en) {
        mm_kernel_defines["PACKER_L1_ACC"] = "1";
    }
    if (fp32_dest_acc_en) {
        mm_kernel_defines["FP32_DEST_ACC_EN"] = "1";
    }
    ttnn::operations::compute_throttle_utils::add_stagger_defines_if_needed(
        device.arch(), num_cores, mm_kernel_defines);
    ttnn::operations::compute_throttle_utils::throttle_mm_perf(
        device.arch(), num_cores, mm_kernel_defines, throttle_level);

    // in1 is the reader of weights/output writer, and we choose to make it use the optimized reader noc
    tt_metal::NOC in0_noc = tt::tt_metal::detail::preferred_noc_for_dram_write(device.arch());
    tt_metal::NOC in1_noc = tt::tt_metal::detail::preferred_noc_for_dram_read(device.arch());

    bool use_dedicated_noc = true;
    tt_metal::NOC_MODE noc_mode =
        use_dedicated_noc ? tt_metal::NOC_MODE::DM_DEDICATED_NOC : tt_metal::NOC_MODE::DM_DYNAMIC_NOC;

    // Init the signaler
    if (fused_op_signaler.has_value()) {
        ttnn::experimental::ccl::MatmulFusedOpSignaler& signaler = fused_op_signaler.value();
        signaler.init_llama_rs_cores_mm(all_cores, program, &device, 0);
    }
    /* Create the kernels */
    auto mm_kernel_in0_id = tt_metal::CreateKernel(
        program,
        "ttnn/cpp/ttnn/operations/experimental/quasar/matmul/device/kernels/dataflow/"
        "reader_bmm_tile_layout_in0_ring_all_gather.cpp",
        all_cores,
        tt_metal::DataMovementConfig{
            .processor = tt_metal::DataMovementProcessor::RISCV_1,
            .noc = in0_noc,
            .noc_mode = noc_mode,
            .compile_args = in0_sender_compile_time_args,
            .named_compile_args = {{"cb_in0", src0_cb_index}, {"cb_in2", src2_cb_index}}});
    // Each core needs to signal to all RS cores, need to get a count of how many cores are in all_cores
    auto mm_kernel_in1_sender_writer_id = tt_metal::CreateKernel(
        program,
        "ttnn/cpp/ttnn/operations/experimental/quasar/matmul/device/kernels/dataflow/"
        "reader_bmm_tile_layout_in1_ring_all_gather.cpp",
        all_cores,
        tt_metal::DataMovementConfig{
            .processor = tt_metal::DataMovementProcessor::RISCV_0,
            .noc = in1_noc,
            .noc_mode = noc_mode,
            .compile_args = in1_sender_writer_compile_time_args,
            .defines = mm_in1_kernel_defines,
            .named_compile_args = {
                {"cb_in1", src1_cb_index},
                {"cb_sync", sync_cb_index},
                {"cb_sync2", sync_cb2_index},
                {"cb_remote", remote_cb_index}}});

    std::vector<tt::tt_metal::UnpackToDestMode> unpack_to_dest_mode(
        NUM_CIRCULAR_BUFFERS, tt::tt_metal::UnpackToDestMode::Default);
    if (fp32_dest_acc_en && interm0_data_format == tt::DataFormat::Float32) {
        for (const auto interm_cb_index : interm_cb_indices) {
            unpack_to_dest_mode[interm_cb_index] = tt::tt_metal::UnpackToDestMode::UnpackToDestFp32;
        }
    }

    auto mm_kernel = tt_metal::CreateKernel(
        program,
        "ttnn/cpp/ttnn/operations/experimental/quasar/matmul/device/kernels/compute/"
        "bmm_large_block_zm_fused_bias_activation_gathered.cpp",
        all_cores,
        tt_metal::ComputeConfig{
            .math_fidelity = math_fidelity,
            .fp32_dest_acc_en = fp32_dest_acc_en,
            .dst_full_sync_en = dst_full_sync_en,
            .unpack_to_dest_mode = unpack_to_dest_mode,
            .math_approx_mode = math_approx_mode,
            .compile_args = compute_kernel_args,
            .defines = mm_kernel_defines,
            .named_compile_args = compute_named_compile_args});

    // for all the cores in the rect grid, we send one rt arg to determine if they are worker core
    auto all_cores_vec = corerange_to_cores(all_cores, std::nullopt, row_major);
    auto worker_cores_vec = corerange_to_cores(all_worker_cores, std::nullopt, row_major);
    auto hop_cores_vec = corerange_to_cores(hop_cores, std::nullopt, row_major);
    for (auto core : all_cores_vec) {
        auto all_worker_cores_iter = std::find(worker_cores_vec.begin(), worker_cores_vec.end(), core);
        auto hop_cores_iter = std::find(hop_cores_vec.begin(), hop_cores_vec.end(), core);
        bool core_is_in_all_worker_cores = all_worker_cores_iter != worker_cores_vec.end();
        bool core_is_in_hop_cores = hop_cores_iter != hop_cores_vec.end();
        if (!use_hop_cores) {
            core_is_in_hop_cores = false;
        }

        if (!core_is_in_all_worker_cores && !core_is_in_hop_cores) {  // not worker core and not hop core
            auto core_type = CORE_TYPE::IDLE_CORE;                    // idle core
            // in0
            std::vector<uint32_t> mm_kernel_in0_args;
            mm_kernel_in0_args.push_back((std::uint32_t)core_type);
            tt_metal::SetRuntimeArgs(program, mm_kernel_in0_id, core, mm_kernel_in0_args);

            // in1
            std::vector<uint32_t> mm_kernel_in1_sender_writer_args;
            mm_kernel_in1_sender_writer_args.push_back((std::uint32_t)core_type);
            if (fused_op_signaler.has_value()) {
                ttnn::experimental::ccl::MatmulFusedOpSignaler& signaler = fused_op_signaler.value();
                signaler.push_llama_rs_rt_args_for_mm(mm_kernel_in1_sender_writer_args, core, in1_noc, &device);
            }

            tt_metal::SetRuntimeArgs(program, mm_kernel_in1_sender_writer_id, core, mm_kernel_in1_sender_writer_args);

            // compute
            std::vector<uint32_t> mm_kernel_args;
            mm_kernel_args.push_back((std::uint32_t)core_type);
            tt_metal::SetRuntimeArgs(program, mm_kernel, core, mm_kernel_args);
        }
    }

    /* Runtime args */
    // Mapping from worker core y-coordinate (and column group) to DRAM bank IDs.
    // The DRAM banks are split into two column groups (left and right halves of the chip).
    // On Wormhole: hardcoded mapping; banks 0-3 left column (x <= 3), banks 4-11 right column.
    // On Blackhole: dynamically derived from optimal DRAM bank API; banks split at x <= 6.
    std::map<uint32_t, uint32_t> worker_y_to_dram_bank_first_col;
    std::map<uint32_t, uint32_t> worker_y_to_dram_bank_second_col;
    uint32_t first_col_max_x = device.arch() == tt::ARCH::WORMHOLE_B0 ? 3 : 7;
    uint32_t num_receiver_cores_per_dram = 2;  // default to 2 for wormhole b0 and blackhole
    if (in1_is_dram_sharded) {
        num_receiver_cores_per_dram = ring_size / in1_tensor.shard_spec()->grid.num_cores();
        if (device.arch() == tt::ARCH::WORMHOLE_B0) {
            worker_y_to_dram_bank_first_col[0] = 1;
            worker_y_to_dram_bank_first_col[4] = 2;
            worker_y_to_dram_bank_first_col[5] = 3;
            worker_y_to_dram_bank_first_col[9] = 0;

            worker_y_to_dram_bank_second_col[0] = 4;
            worker_y_to_dram_bank_second_col[1] = 6;
            worker_y_to_dram_bank_second_col[2] = 9;
            worker_y_to_dram_bank_second_col[4] = 10;
            worker_y_to_dram_bank_second_col[5] = 11;
            worker_y_to_dram_bank_second_col[6] = 8;
            worker_y_to_dram_bank_second_col[7] = 7;
            worker_y_to_dram_bank_second_col[9] = 5;
        } else {
            // Dynamically derive mapping from optimal DRAM bank API
            auto optimal_dram_workers = device.get_optimal_dram_bank_to_logical_worker_assignment(in1_noc);
            uint32_t num_banks = optimal_dram_workers.size();
            uint32_t banks_in_first_col = num_banks / 2;

            std::vector<std::pair<uint32_t, uint32_t>> first_col_anchors;   // (y, bank_id)
            std::vector<std::pair<uint32_t, uint32_t>> second_col_anchors;  // (y, bank_id)

            for (uint32_t bank = 0; bank < num_banks; ++bank) {
                const auto& core = optimal_dram_workers[bank];
                if (bank < banks_in_first_col) {
                    first_col_anchors.push_back({core.y, bank});
                } else {
                    second_col_anchors.push_back({core.y, bank});
                }
            }

            // Sort anchors by y-coordinate for nearest-neighbor lookup
            auto sort_by_y = [](const auto& a, const auto& b) { return a.first < b.first; };
            std::sort(first_col_anchors.begin(), first_col_anchors.end(), sort_by_y);
            std::sort(second_col_anchors.begin(), second_col_anchors.end(), sort_by_y);

            // Helper to find nearest bank for a given y-coordinate
            auto find_nearest_bank = [](uint32_t y,
                                        const std::vector<std::pair<uint32_t, uint32_t>>& anchors) -> uint32_t {
                if (anchors.empty()) {
                    return 0;  // Fallback
                }
                uint32_t best_bank = anchors[0].second;
                uint32_t best_dist = std::abs((int)y - (int)anchors[0].first);
                for (const auto& [anchor_y, bank] : anchors) {
                    uint32_t dist = std::abs((int)y - (int)anchor_y);
                    if (dist < best_dist) {
                        best_dist = dist;
                        best_bank = bank;
                    }
                }
                return best_bank;
            };

            // Build complete maps for all possible y-coordinates (0 to max worker y)
            auto compute_grid = device.compute_with_storage_grid_size();
            for (uint32_t y = 0; y < compute_grid.y; ++y) {
                if (!first_col_anchors.empty()) {
                    worker_y_to_dram_bank_first_col[y] = find_nearest_bank(y, first_col_anchors);
                }
                if (!second_col_anchors.empty()) {
                    worker_y_to_dram_bank_second_col[y] = find_nearest_bank(y, second_col_anchors);
                }
            }
        }
    }

    uint32_t bank_id = 0;
    std::vector<uint32_t> bank_ids;
    for (uint32_t i = 0; i < num_cores; ++i) {
        bool send_to_hop_core = i == 0 && use_hop_cores;
        const auto& core = worker_cores_vec[i];
        const auto& core_noc = device.worker_core_from_logical_core(core);

        /* in0 */
        auto core_type = CORE_TYPE::WORKER_CORE;  // worker core
        CoreCoord next_core;
        if (send_to_hop_core) {
            next_core = hop_cores_vec[0];  // Send to first hop core
        } else {
            uint32_t next_i = i == 0 ? num_cores - 1 : i - 1;
            next_core = worker_cores_vec[next_i % num_cores];
        }
        const auto& next_core_noc = device.worker_core_from_logical_core(next_core);
        uint32_t noc = get_preferred_noc(core_noc, next_core_noc, device, use_dedicated_noc);

        std::vector<uint32_t> mm_in0_args = {
            (std::uint32_t)core_type,
            i,                // ring_index
            next_core_noc.x,  // next_core_noc_x
            next_core_noc.y,  // next_core_noc_y
            noc,
            (std::uint32_t)false,  // end_of_hop
        };

        mm_in0_args.insert(
            mm_in0_args.end(), unpadded_in0_shard_widths_in_tiles.begin(), unpadded_in0_shard_widths_in_tiles.end());
        tt_metal::SetRuntimeArgs(program, mm_kernel_in0_id, core, mm_in0_args);

        /* in1 */
        std::vector<uint32_t> mm_in1_args = {
            (std::uint32_t)core_type,
            in1_tensor.address(),  // in1_tensor_addr
            i,                     // ring_idx
        };
        if (in1_is_dram_sharded) {
            // Look up bank_id based on core.y and which column group core.x belongs to
            if (core.x <= first_col_max_x) {
                auto it = worker_y_to_dram_bank_first_col.find(core.y);
                TT_FATAL(
                    it != worker_y_to_dram_bank_first_col.end(),
                    "Worker core ({}, {}) NOT FOUND in first-col map",
                    core.x,
                    core.y);
                bank_id = it->second;
            } else {
                auto it = worker_y_to_dram_bank_second_col.find(core.y);
                TT_FATAL(
                    it != worker_y_to_dram_bank_second_col.end(),
                    "Worker core ({}, {}) NOT FOUND in second-col map",
                    core.x,
                    core.y);
                bank_id = it->second;
            }

            uint32_t dram_read_offset = 0;
            /* TODO: This is a temporary solution to handle the dram read offset for the wormhole b0. */
            /* TODO: The dram read offset is x coordinate dependent for wormhole because all usage on wormhole assumes
             * input core range is column major, whereas blackhole usage is row major*/
            /* TODO: The correct behaviour is that first core next to dram bank always has offset 0 and then offset
             * increases by 1 for each core in the same row*/
            /* TODO: This logic should be removed once all usage of ring matmul asserts that the input core ranges are
             * arranged in row major order*/
            if (device.arch() == tt::ARCH::WORMHOLE_B0) {
                if (core.x % 2 == 0) {
                    dram_read_offset = 1;
                }
            } else {
                // For iterating through ring matmul cores in row major order
                dram_read_offset = i % num_receiver_cores_per_dram;
            }

            bank_ids.push_back(bank_id);
            uint32_t vc = 0;
            for (uint32_t j = 0; j < i; ++j) {
                auto core_prev = worker_cores_vec[j];
                if (core_prev.y == core.y) {
                    vc = (vc + 1) & 0x3;
                }
            }
            mm_in1_args.push_back((std::uint32_t)bank_id);
            mm_in1_args.push_back((std::uint32_t)vc);
            mm_in1_args.push_back((std::uint32_t)dram_read_offset);
        }
        if (fused_op_signaler.has_value()) {
            ttnn::experimental::ccl::MatmulFusedOpSignaler& signaler = fused_op_signaler.value();
            signaler.push_llama_rs_rt_args_for_mm(mm_in1_args, core, in1_noc, &device);
        }
        tt_metal::SetRuntimeArgs(program, mm_kernel_in1_sender_writer_id, core, mm_in1_args);

        /* compute */
        std::vector<uint32_t> mm_kernel_compute_args = {
            (std::uint32_t)core_type,
            i,  // ring_idx
        };
        mm_kernel_compute_args.insert(
            mm_kernel_compute_args.end(),
            unpadded_in0_shard_widths_in_tiles.begin(),
            unpadded_in0_shard_widths_in_tiles.end());

        tt_metal::SetRuntimeArgs(program, mm_kernel, core, mm_kernel_compute_args);
    }

    // Runtime args for hop cores
    for (uint32_t i = 0; i < num_hop_cores; ++i) {
        bool end_of_hop = i == num_hop_cores - 1;

        auto core_type = CORE_TYPE::HOP_CORE;  // hop core
        const auto& core = hop_cores_vec[i];
        const auto& core_noc = device.worker_core_from_logical_core(core);

        /* in0 */
        CoreCoord next_core = end_of_hop ? worker_cores_vec[num_cores - 1] : hop_cores_vec[i + 1];
        const auto& next_core_noc = device.worker_core_from_logical_core(next_core);
        uint32_t noc = get_preferred_noc(core_noc, next_core_noc, device, use_dedicated_noc);

        std::vector<uint32_t> mm_in0_args = {
            (std::uint32_t)core_type,
            0,                // ring_index
            next_core_noc.x,  // next_core_noc_x
            next_core_noc.y,  // next_core_noc_y
            noc,
            (std::uint32_t)end_of_hop,  // end_of_hop
        };
        tt_metal::SetRuntimeArgs(program, mm_kernel_in0_id, core, mm_in0_args);

        // in1
        std::vector<uint32_t> mm_kernel_in1_sender_writer_args;
        mm_kernel_in1_sender_writer_args.push_back((std::uint32_t)core_type);
        if (fused_op_signaler.has_value()) {
            ttnn::experimental::ccl::MatmulFusedOpSignaler& signaler = fused_op_signaler.value();
            signaler.push_llama_rs_rt_args_for_mm(mm_kernel_in1_sender_writer_args, core, in1_noc, &device);
        }
        tt_metal::SetRuntimeArgs(program, mm_kernel_in1_sender_writer_id, core, mm_kernel_in1_sender_writer_args);

        // compute
        std::vector<uint32_t> mm_kernel_args;
        mm_kernel_args.push_back((std::uint32_t)core_type);
        tt_metal::SetRuntimeArgs(program, mm_kernel, core, mm_kernel_args);
    }
    std::vector<tt::tt_metal::CBHandle> shared_cbs = {cb_src0, cb_src1};
    shared_cbs.insert(shared_cbs.end(), cb_outputs.begin(), cb_outputs.end());

    return MatmulMultiCoreReuseMcast1DProgramFactory::shared_variables_t{
        {mm_kernel_in1_sender_writer_id},
        shared_cbs,
        false,
        CoreCoord{0, 0},
        worker_cores_vec,
        0,
        ttnn::prim::qsr::Matmul1DType::GATHER_IN0};
}

inline void override_mcast_in1_program_parameters(
    tt_metal::Program& program,
    const MatmulMultiCoreReuseMcast1DProgramFactory::shared_variables_t& override_variables,
    const ttnn::prim::qsr::MatmulInputs& tensor_args,
    const std::vector<ttnn::Tensor>& output_tensors) {
    const auto& input_tensors = tensor_args.input_tensors;
    const auto& optional_input_tensors = tensor_args.optional_input_tensors;

    TT_FATAL(
        input_tensors.size() + optional_input_tensors.size() == 3,
        "mcast in1 requires 3 input tensors, {} + {} = {} provided",
        input_tensors.size(),
        optional_input_tensors.size(),
        optional_input_tensors.size() + input_tensors.size());
    TT_FATAL(
        output_tensors.size() == 1, "matmul mcast in1 requires 1 output tensor, {} provided", output_tensors.size());

    const MeshTensor& src_a_tensor = input_tensors.at(0).mesh_tensor();
    const MeshTensor& src_b_tensor = input_tensors.at(1).mesh_tensor();
    const auto& bias_tensor = optional_input_tensors.at(0);

    ttsl::optional_reference<const MeshTensor> bias_mesh_tensor;
    if (bias_tensor.has_value()) {
        bias_mesh_tensor = bias_tensor.value().mesh_tensor();
    }

    const MeshTensor& dst_tensor = output_tensors.at(0).mesh_tensor();

    bool src0_sharded = input_tensors[0].is_sharded();
    bool out_sharded = output_tensors[0].is_sharded();

    auto& reader_runtime_args_by_core = GetRuntimeArgs(program, override_variables.kernels.at(0));

    // Manually unroll sender core
    {
        // in0 sender
        auto& reader_runtime_args =
            reader_runtime_args_by_core[override_variables.start_core.x][override_variables.start_core.y];
        reader_runtime_args[0] = src_a_tensor.address();

        // in1 sender
        auto& sender_writer_runtime_args =
            GetRuntimeArgs(program, override_variables.kernels.at(1), override_variables.start_core);
        sender_writer_runtime_args[0] = src_b_tensor.address();
        sender_writer_runtime_args[7] = dst_tensor.address();
        if (bias_tensor.has_value()) {
            sender_writer_runtime_args[18] = bias_mesh_tensor->address();
        }
    }

    auto& receiver_writer_runtime_args_by_core = GetRuntimeArgs(program, override_variables.kernels.at(2));

    for (uint32_t i = 1; i < override_variables.cores.size(); ++i) {
        const CoreCoord& core = override_variables.cores[i];

        auto& reader_runtime_args = reader_runtime_args_by_core[core.x][core.y];

        auto& writer_runtime_args = receiver_writer_runtime_args_by_core[core.x][core.y];

        // in0 sender
        reader_runtime_args[0] = src_a_tensor.address();
        // in1 receiver
        writer_runtime_args[2] = dst_tensor.address();
    }

    if (src0_sharded) {
        if (override_variables.extract_shard_sub_blocks) {
            UpdateDynamicCircularBufferAddress(program, override_variables.cbs.at(1), src_a_tensor);
        } else {
            UpdateDynamicCircularBufferAddress(program, override_variables.cbs.at(0), src_a_tensor);
        }
    }

    if (out_sharded) {
        UpdateDynamicCircularBufferAddress(program, override_variables.cbs.at(2), dst_tensor);
    }
}

static void override_mcast_in0_program_parameters(
    tt_metal::Program& program,
    const MatmulMultiCoreReuseMcast1DProgramFactory::shared_variables_t& override_variables,
    const ttnn::prim::qsr::MatmulInputs& tensor_args,
    const std::vector<ttnn::Tensor>& output_tensors) {
    const auto& input_tensors = tensor_args.input_tensors;
    const auto& optional_input_tensors = tensor_args.optional_input_tensors;

    TT_FATAL(
        input_tensors.size() + optional_input_tensors.size() == 3,
        "mcast in0 requires 3 input tensors, {} + {} = {} provided",
        input_tensors.size(),
        optional_input_tensors.size(),
        optional_input_tensors.size() + input_tensors.size());
    TT_FATAL(
        output_tensors.size() == 1, "matmul mcast in0 requires 1 output tensor, {} provided", output_tensors.size());

    const MeshTensor& src_a_tensor = input_tensors.at(0).mesh_tensor();
    const MeshTensor& src_b_tensor = input_tensors.at(1).mesh_tensor();
    const auto& bias_tensor = optional_input_tensors.at(0);

    ttsl::optional_reference<const MeshTensor> bias_mesh_tensor;
    if (bias_tensor.has_value()) {
        bias_mesh_tensor = bias_tensor.value().mesh_tensor();
    }

    const MeshTensor& dst_tensor = output_tensors.at(0).mesh_tensor();

    bool src0_sharded = input_tensors[0].is_sharded();
    bool src1_sharded = input_tensors[1].is_sharded();
    bool out_sharded = output_tensors[0].is_sharded();

    // Manually unroll sender core
    if (src0_sharded) {
        UpdateDynamicCircularBufferAddress(program, override_variables.cbs.at(1), src_a_tensor);
    } else {
        // in0 sender
        auto& reader_sender_runtime_args =
            GetRuntimeArgs(program, override_variables.kernels.at(0), override_variables.start_core);
        reader_sender_runtime_args[0] = src_a_tensor.address();
    }

    if (src1_sharded) {
        UpdateDynamicCircularBufferAddress(program, override_variables.cbs.at(0), src_b_tensor);
    }

    if (bias_tensor.has_value() && bias_tensor.value().is_sharded()) {
        UpdateDynamicCircularBufferAddress(program, override_variables.cbs.at(2), *bias_mesh_tensor);
    }

    auto& writer_runtime_args_by_core = GetRuntimeArgs(program, override_variables.kernels.at(1));

    for (uint32_t i = 0; i < override_variables.num_cores_with_work; ++i) {
        const auto& core = override_variables.cores[i];

        auto& writer_runtime_args = writer_runtime_args_by_core[core.x][core.y];

        // in1 sender
        writer_runtime_args[0] = src_b_tensor.address();
        writer_runtime_args[7] = dst_tensor.address();
        if (bias_tensor.has_value()) {
            writer_runtime_args[18] = bias_mesh_tensor->address();
        }
    }

    if (out_sharded) {
        UpdateDynamicCircularBufferAddress(program, override_variables.cbs.at(3), dst_tensor);
    }
}

inline void override_gather_in0_program_parameters(
    tt_metal::Program& program,
    const MatmulMultiCoreReuseMcast1DProgramFactory::shared_variables_t& override_variables,
    const std::optional<const tt::tt_metal::experimental::GlobalCircularBuffer>& global_cb,
    const ttnn::prim::qsr::MatmulInputs& tensor_args,
    const std::vector<ttnn::Tensor>& output_tensors) {
    const auto& input_tensors = tensor_args.input_tensors;

    const MeshTensor& src_a_tensor = input_tensors[0].mesh_tensor();
    const MeshTensor& src_b_tensor = input_tensors[1].mesh_tensor();

    bool src0_sharded = input_tensors[0].is_sharded();
    bool src1_sharded = input_tensors[1].is_sharded();
    bool out_sharded = output_tensors[0].is_sharded();

    // Manually unroll sender core
    if (src0_sharded) {
        UpdateDynamicCircularBufferAddress(program, override_variables.cbs[0], src_a_tensor);
    }
    if (src1_sharded) {
        if (!global_cb.has_value() && !src_b_tensor.memory_config().is_dram()) {
            UpdateDynamicCircularBufferAddress(program, override_variables.cbs[1], src_b_tensor);
        }
    }
    if (out_sharded) {
        for (uint32_t i = 0; i < override_variables.cbs.size() - 2; ++i) {
            // cbs 0 and 1 contain cb_src0 and cb_src1
            // the rest contains the actual output cbs
            const auto& cb_output = override_variables.cbs[i + 2];
            const MeshTensor& out_tensor = output_tensors[i].mesh_tensor();
            UpdateDynamicCircularBufferAddress(program, cb_output, out_tensor);
        }
    }

    // Update in1 tensor address for all worker cores.
    // Note: override_variables.cores only contains worker cores (not hop/idle cores),
    // so it's safe to unconditionally update index [1] which holds in1_tensor_addr.
    auto& writer_runtime_args_by_core = GetRuntimeArgs(program, override_variables.kernels.at(0));
    for (const auto& core : override_variables.cores) {
        auto& writer_runtime_args = writer_runtime_args_by_core[core.x][core.y];

        /* in1 */
        writer_runtime_args[1] = src_b_tensor.address();
    }
}

void override_program_parameters(
    const MatmulMultiCoreReuseMcast1DProgramFactory::shared_variables_t& override_variables,
    const std::optional<const tt::tt_metal::experimental::GlobalCircularBuffer>& global_cb,
    Program& program,
    const ttnn::prim::qsr::MatmulInputs& tensor_args,
    const std::vector<ttnn::Tensor>& tensor_return_value) {
    switch (override_variables.type) {
        case ttnn::prim::qsr::Matmul1DType::MCAST_IN0:
            override_mcast_in0_program_parameters(program, override_variables, tensor_args, tensor_return_value);
            break;
        case ttnn::prim::qsr::Matmul1DType::GATHER_IN0: {
            override_gather_in0_program_parameters(
                program, override_variables, global_cb, tensor_args, tensor_return_value);
            break;
        }
        case ttnn::prim::qsr::Matmul1DType::MCAST_IN1:
            override_mcast_in1_program_parameters(program, override_variables, tensor_args, tensor_return_value);
            break;
    }
}

// NOTE: This legacy ProgramDescriptor builder is retained for reference but is no longer called now
// that the factory's create_descriptor entry has been ported to create_program_artifacts (Metal 2.0).
// [[maybe_unused]] suppresses -Wunused-function until it is removed in a follow-up cleanup.
[[maybe_unused]] static ProgramDescriptor create_program_mcast_in0_descriptor(
    const ttnn::Tensor& a,
    const tt_metal::distributed::MeshDevice& device,
    tt::tt_metal::MathFidelity math_fidelity,
    bool fp32_dest_acc_en,
    bool math_approx_mode,
    bool packer_l1_acc,
    CoreCoord compute_with_storage_grid_size,
    ttnn::operations::compute_throttle_utils::ThrottleLevel throttle_level,
    uint32_t in0_B,
    uint32_t in1_B,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    bool bcast_batch,
    bool transpose_a,
    bool transpose_b,
    uint32_t in0_block_w,
    uint32_t out_subblock_h,
    uint32_t out_subblock_w,
    uint32_t out_block_h,
    uint32_t out_block_w,
    uint32_t per_core_M,
    uint32_t per_core_N,
    std::optional<UnaryWithParam> fused_activation,
    const MeshTensor& in0_tensor,
    const MeshTensor& in1_tensor,
    ttsl::optional_reference<const MeshTensor> bias_tensor,
    const MeshTensor& out_tensor,
    const tt::tt_metal::Tile& in0_tile,
    const tt::tt_metal::Tile& in1_tile,
    const tt::tt_metal::Tile& bias_tile,
    const tt::tt_metal::Tile& output_tile,
    tt::DataFormat in0_data_format,
    tt::DataFormat in1_data_format,
    tt::DataFormat bias_data_format,
    tt::DataFormat output_data_format,
    bool in0_is_sharded,
    bool in1_is_sharded,
    bool bias_is_sharded,
    bool output_is_sharded,
    bool untilize_out,
    std::optional<ttnn::experimental::ccl::MatmulFusedOpSignaler>& fused_op_signaler,
    bool row_broadcast_bias = true,
    CoreCoord sub_device_start_core = {0, 0}) {
    using tt::tt_metal::num_cores_to_corerangeset_in_subcoregrids;

    // currently only support transpose of the full tile
    bool in0_transpose_tile = in0_tile.get_transpose_of_faces() && in0_tile.get_transpose_within_face();
    bool in1_transpose_tile = in1_tile.get_transpose_of_faces() && in1_tile.get_transpose_within_face();

    bool fuse_op = fused_op_signaler.has_value();

    uint32_t num_blocks = K / in0_block_w;
    // Only enable packer l1 accumulation when there are spills, otherwise
    // unnecessary overhead for reconfigs are added
    bool packer_l1_acc_en = packer_l1_acc && num_blocks > 1;

    // if fp32 enabled then we pack fp32 in l1, if not, then we pack fp16 in l1
    tt::DataFormat interm0_data_format = operations::experimental::quasar::matmul::utilities::get_interm_data_format(
        packer_l1_acc_en, fp32_dest_acc_en, output_data_format);

    uint32_t in0_single_tile_size = in0_tile.get_tile_size(in0_data_format);
    uint32_t in1_single_tile_size = in1_tile.get_tile_size(in1_data_format);
    uint32_t bias_single_tile_size = bias_tile.get_tile_size(bias_data_format);

    // Interleaved tiles are laid out in L1 at the NOC-aligned DRAM page stride (see get_interleaved_tile_stride);
    // tensor-backed sharded operands keep their natural stride.
    const uint32_t in0_aligned_tile_size =
        in0_is_sharded ? in0_single_tile_size
                       : operations::experimental::quasar::matmul::utilities::get_interleaved_tile_stride(
                             device, in0_single_tile_size);
    const uint32_t in1_aligned_tile_size =
        in1_is_sharded ? in1_single_tile_size
                       : operations::experimental::quasar::matmul::utilities::get_interleaved_tile_stride(
                             device, in1_single_tile_size);
    uint32_t output_single_tile_size = output_tile.get_tile_size(output_data_format);
    uint32_t interm0_single_tile_size = output_tile.get_tile_size(interm0_data_format);

    // A sharded output can share its region with the partials only when the core computes a single output
    // block: spill and reload advance the region's pointers by one block, which only wraps back to the start
    // when the region holds exactly one block (#58046).
    bool do_not_inplace_interm0_out_CB = output_is_sharded && (per_core_M != out_block_h || per_core_N != out_block_w);

    uint32_t in0_block_h = out_block_h;
    uint32_t in1_block_w = out_block_w;
    uint32_t in0_num_blocks_y = per_core_M / out_block_h;
    uint32_t in1_num_blocks_x = per_core_N / out_block_w;
    uint32_t out_num_blocks_x = in1_num_blocks_x;
    uint32_t out_num_blocks_y = in0_num_blocks_y;

    uint32_t in0_block_tiles = in0_block_h * in0_block_w;
    uint32_t in0_CB_tiles = in0_block_tiles;
    if (in0_B * num_blocks > 1) {
        in0_CB_tiles *= operations::experimental::quasar::matmul::utilities::MCAST_INPUT_BUFFERING_DEPTH;
    }
    uint32_t in0_CB_size = in0_CB_tiles * in0_aligned_tile_size;

    uint32_t in2_block_tiles = 0;
    uint32_t in0_shard_width_in_tiles = 0;
    uint32_t in0_shard_height_in_tiles = 0;
    if (in0_is_sharded) {
        in0_shard_width_in_tiles = in0_tensor.shard_spec()->shape[1] / in0_tile.get_width();
        in0_shard_height_in_tiles = in0_tensor.shard_spec()->shape[0] / in0_tile.get_height();
        in2_block_tiles = per_core_M * in0_shard_width_in_tiles;
    }
    uint32_t in2_CB_tiles = in2_block_tiles;
    uint32_t in2_CB_size = in2_CB_tiles * in0_single_tile_size;

    uint32_t in1_block_tiles = out_block_w * in0_block_w;
    uint32_t in1_CB_tiles = in1_block_tiles;
    if (in1_B * num_blocks > 1) {
        in1_CB_tiles *= operations::experimental::quasar::matmul::utilities::MCAST_INPUT_BUFFERING_DEPTH;
    }
    if (in1_is_sharded) {
        uint32_t in1_shard_height_in_tiles = in1_tensor.shard_spec()->shape[0] / in1_tile.get_height();
        in1_CB_tiles = per_core_N * in1_shard_height_in_tiles;
    }

    uint32_t in1_CB_size = in1_CB_tiles * in1_aligned_tile_size;

    uint32_t out_block_tiles = out_block_h * out_block_w;
    uint32_t out_shard_tiles = per_core_M * per_core_N;
    uint32_t out_CB_tiles = out_block_tiles;  // No double buffer
    if (output_is_sharded) {
        out_CB_tiles = out_shard_tiles;
    }
    uint32_t out_CB_size = out_CB_tiles * output_single_tile_size;
    uint32_t interm0_CB_tiles = out_block_tiles;  // No double buffer
    uint32_t interm0_CB_size = interm0_CB_tiles * interm0_single_tile_size;

    uint32_t in3_block_tiles = out_block_w;
    uint32_t in3_CB_tiles = in3_block_tiles;  // No double buffer
    const uint32_t bias_aligned_tile_size =
        bias_is_sharded
            ? bias_single_tile_size
            : operations::experimental::quasar::matmul::utilities::get_interleaved_tile_stride(bias_single_tile_size);
    uint32_t in3_CB_size = in3_CB_tiles * bias_aligned_tile_size;

    CoreCoord start_core = sub_device_start_core;
    uint32_t start_core_x = start_core.x;
    uint32_t start_core_y = start_core.y;
    uint32_t num_cores_c = compute_with_storage_grid_size.x;

    // The matmul region is the rectangle of size `compute_with_storage_grid_size`
    // anchored at `start_core`. Callers must ensure this rectangle lies entirely
    // within the active sub-device's worker cores (validated upstream).
    CoreRangeSet matmul_core_rect(CoreRange(
        start_core,
        CoreCoord(
            start_core_x + compute_with_storage_grid_size.x - 1, start_core_y + compute_with_storage_grid_size.y - 1)));

    uint32_t num_blocks_y = ((M - 1) / per_core_M) + 1;
    uint32_t num_blocks_x = ((N - 1) / per_core_N) + 1;
    uint32_t num_blocks_total = num_blocks_y * num_blocks_x;
    uint32_t num_cores_with_work = num_blocks_total;

    // mcast_in0 broadcasts a single M-block across all cores; only the start_core gets in0 sender
    // runtime args (with output_idx_y == 0), so M must fit within per_core_M.
    TT_FATAL(
        num_blocks_y == 1,
        "matmul_multicore_reuse_mcast_1d requires num_blocks_y == 1 (M <= per_core_M) for mcast_in0. "
        "Got M={}, per_core_M={}, num_blocks_y={}.",
        M,
        per_core_M,
        num_blocks_y);

    uint32_t in0_sender_num_cores = in0_is_sharded ? a.shard_spec().value().grid.num_cores() : 1;
    uint32_t num_cores = in0_is_sharded ? std::max(num_cores_with_work, in0_sender_num_cores) : num_cores_with_work;

    constexpr bool row_major = true;
    CoreRangeSet all_cores =
        num_cores_to_corerangeset_in_subcoregrids(start_core, num_cores, matmul_core_rect, row_major);

    CoreRangeSet in0_mcast_sender_cores =
        num_cores_to_corerangeset_in_subcoregrids(start_core, in0_sender_num_cores, matmul_core_rect, row_major);
    CoreCoord in0_mcast_sender_cores_grid = in0_mcast_sender_cores.bounding_box().grid_size();

    CoreRangeSet all_cores_with_work =
        num_cores_to_corerangeset_in_subcoregrids(start_core, num_cores_with_work, matmul_core_rect, row_major);
    CoreRange in0_mcast_receiver_cores_bounding_box = all_cores_with_work.bounding_box();
    uint32_t in0_mcast_receiver_num_cores = in0_mcast_receiver_cores_bounding_box.size();  // always mcast to full grid
    uint32_t in0_mcast_receiver_num_dests = std::min(
        in0_mcast_receiver_num_cores,
        num_cores);  // should always be number of cores in receiver grid up to number of active cores

    CoreRangeSet in0_mcast_cores_with_work_and_in_receiver_grid;
    CoreRangeSet in0_mcast_cores_without_work_and_in_receiver_grid;
    CoreRangeSet in0_mcast_cores_without_work_and_not_in_receiver_grid;
    CoreRangeSet in0_mcast_receivers;
    std::vector<uint32_t> in0_mcast_noc_x;
    std::vector<uint32_t> in0_mcast_noc_y;
    if (in0_is_sharded) {
        in0_mcast_cores_with_work_and_in_receiver_grid = all_cores_with_work;

        if (in0_mcast_receiver_num_dests > num_cores_with_work) {
            const uint32_t in0_mcast_cores_without_work_and_in_receiver_grid_num_cores =
                in0_mcast_receiver_num_dests - num_cores_with_work;
            uint32_t core_idx_x = num_cores_with_work % num_cores_c;
            uint32_t core_idx_y = num_cores_with_work / num_cores_c;
            CoreCoord start_core = {(std::size_t)start_core_x + core_idx_x, (std::size_t)start_core_y + core_idx_y};
            in0_mcast_cores_without_work_and_in_receiver_grid = num_cores_to_corerangeset_in_subcoregrids(
                start_core, in0_mcast_cores_without_work_and_in_receiver_grid_num_cores, matmul_core_rect, row_major);
        }

        if (in0_sender_num_cores > in0_mcast_receiver_num_dests) {
            const uint32_t in0_mcast_cores_without_work_and_not_in_receiver_grid_num_cores =
                in0_sender_num_cores - in0_mcast_receiver_num_dests;
            uint32_t core_idx_x = in0_mcast_receiver_num_dests % num_cores_c;
            uint32_t core_idx_y = in0_mcast_receiver_num_dests / num_cores_c;
            CoreCoord start_core = {(std::size_t)start_core_x + core_idx_x, (std::size_t)start_core_y + core_idx_y};
            in0_mcast_cores_without_work_and_not_in_receiver_grid = num_cores_to_corerangeset_in_subcoregrids(
                start_core,
                in0_mcast_cores_without_work_and_not_in_receiver_grid_num_cores,
                matmul_core_rect,
                row_major);
        }

        in0_mcast_noc_x.reserve(in0_mcast_sender_cores_grid.x);
        in0_mcast_noc_y.reserve(in0_mcast_sender_cores_grid.y);
        for (uint32_t core_idx_x = 0; core_idx_x < in0_mcast_sender_cores_grid.x; ++core_idx_x) {
            in0_mcast_noc_x.push_back(
                device.worker_core_from_logical_core({start_core_x + core_idx_x, start_core_y}).x);
        }
        for (uint32_t core_idx_y = 0; core_idx_y < in0_mcast_sender_cores_grid.y; ++core_idx_y) {
            in0_mcast_noc_y.push_back(
                device.worker_core_from_logical_core({start_core_x, start_core_y + core_idx_y}).y);
        }
    } else {
        in0_mcast_cores_with_work_and_in_receiver_grid = CoreRangeSet({CoreRange(start_core, start_core)});
        if (in0_mcast_receiver_num_cores > 1) {
            // Check against the actual rectangle width (instead of bare grid_size.x-1) so that
            // sub-devices anchored away from (0, 0) wrap correctly.
            auto receiver_start_core = compute_with_storage_grid_size.x > 1 ? CoreCoord{start_core.x + 1, start_core.y}
                                                                            : CoreCoord{start_core.x, start_core.y + 1};
            in0_mcast_receivers = num_cores_to_corerangeset_in_subcoregrids(
                receiver_start_core, num_cores - 1, matmul_core_rect, row_major);
        }
    }

    // Mcast args — semaphore IDs assigned sequentially (0, 1)
    uint32_t in0_mcast_sender_semaphore_id = 0;
    uint32_t in0_mcast_receiver_semaphore_id = 1;

    CoreCoord top_left_core = in0_mcast_receiver_cores_bounding_box.start_coord;
    CoreCoord bottom_right_core = in0_mcast_receiver_cores_bounding_box.end_coord;
    auto top_left_core_physical = device.worker_core_from_logical_core(top_left_core);
    auto bottom_right_core_physical = device.worker_core_from_logical_core(bottom_right_core);

    uint32_t in0_num_subblocks = (out_block_h / out_subblock_h);
    uint32_t in0_block_num_tiles = out_subblock_h * in0_block_w * in0_num_subblocks;
    const auto& a_shape_logical =
        operations::experimental::quasar::matmul::utilities::get_matmul_tensor_logical_shape(a, transpose_a);
    // When transpose_a is true, the K dimension maps to the row dimension of the raw tile,
    // which is already zero-padded during tile layout conversion. pad_last_ktile operates on
    // columns, so applying it would incorrectly zero valid data that becomes output rows
    // after the compute kernel transposes the tile.
    const auto in0_last_ktile_w = transpose_a ? 0 : a_shape_logical[-1] % in0_tile.get_width();
    const auto in0_last_ktile_h = transpose_a ? a_shape_logical[-1] % in0_tile.get_width() : 0;
    TT_FATAL(
        in0_last_ktile_w == 0 || in0_last_ktile_h == 0,
        "At most one of in0_last_ktile_w ({}) and in0_last_ktile_h ({}) can be non-zero",
        in0_last_ktile_w,
        in0_last_ktile_h);

    const auto& a_padded_shape =
        operations::experimental::quasar::matmul::utilities::get_matmul_tensor_padded_shape(a, transpose_a);
    const uint32_t M_per_batch = a_padded_shape[-2] / in0_tile.get_height();
    const auto [in0_tensor_stride_w, in0_tensor_stride_h] =
        operations::experimental::quasar::matmul::utilities::get_in0_transpose_strides(M, M_per_batch, transpose_a, K);
    const auto in0_tensor_next_block_stride = in0_block_w * in0_tensor_stride_w;
    const auto in0_tensor_next_h_dim_block_stride = in0_block_h * in0_tensor_stride_h;
    const auto in0_tensor_start_tile_id_stride = per_core_M * in0_tensor_stride_h;

    const auto in1_tensor_stride_w = transpose_b ? K : 1;
    const auto in1_tensor_stride_h = transpose_b ? 1 : N;
    const auto in1_tensor_next_block_stride = in0_block_w * in1_tensor_stride_h;
    const auto in1_tensor_next_w_dim_block_stride = in1_block_w * in1_tensor_stride_w;
    const auto in1_tensor_start_tile_id_stride = per_core_N * in1_tensor_stride_w;

    std::vector<uint32_t> in0_sender_compile_time_args;
    if (in0_is_sharded) {
        in0_sender_compile_time_args = {
            (std::uint32_t)1,  // core_has_output_block_work
            (std::uint32_t)1,  // core_in_in0_receiver_mcast_grid

            (std::uint32_t)in0_block_num_tiles,                         // in0_block_num_tiles
            (std::uint32_t)in0_block_num_tiles * in0_single_tile_size,  // in0_block_size_bytes
            (std::uint32_t)in0_last_ktile_w,
            (std::uint32_t)in0_last_ktile_h,

            // in0/in1 common args
            (std::uint32_t)num_blocks,        // num_blocks
            (std::uint32_t)out_num_blocks_x,  // num_blocks_x
            (std::uint32_t)out_num_blocks_y,  // num_blocks_y
            // in0 mcast args
            (std::uint32_t)in0_mcast_sender_semaphore_id,
            (std::uint32_t)in0_mcast_receiver_semaphore_id,
            (std::uint32_t)in0_mcast_receiver_num_dests,  // in0_mcast_num_dests
            (std::uint32_t)in0_mcast_receiver_num_cores,  // in0_mcast_num_cores
            (std::uint32_t)(in0_mcast_sender_cores_grid.x),
            (std::uint32_t)(in0_mcast_sender_cores_grid.y),
            (std::uint32_t)(false),
            (std::uint32_t)(in0_shard_width_in_tiles),
            (std::uint32_t)(in0_shard_height_in_tiles),
            (std::uint32_t)(in0_block_w),
            (std::uint32_t)in0_block_h,  // in0_block_h

            // batch args
            (std::uint32_t)in0_B  // batch
        };
    } else {
        in0_sender_compile_time_args = {
            // in0 tensor args
            (std::uint32_t)in0_tensor_stride_w,
            (std::uint32_t)in0_tensor_stride_h,
            (std::uint32_t)in0_tensor_next_block_stride,
            (std::uint32_t)in0_tensor_next_h_dim_block_stride,
            // in0 block args
            (std::uint32_t)in0_block_w,          // in0_block_w
            (std::uint32_t)in0_block_h,          // in0_block_h
            (std::uint32_t)in0_block_num_tiles,  // in0_block_num_tiles
            (std::uint32_t)in0_last_ktile_w,
            (std::uint32_t)in0_last_ktile_h,
            (std::uint32_t)false,  // extract_shard_sub_blocks (not used for interleaved)
            (std::uint32_t)0,      // shard_width_in_tiles (not used for interleaved)
            (std::uint32_t)0,      // shard_height_in_tiles (not used for interleaved)
            // in0/in1 common args
            (std::uint32_t)num_blocks,        // num_blocks
            (std::uint32_t)out_num_blocks_x,  // num_blocks_x
            (std::uint32_t)out_num_blocks_y,  // num_blocks_y
            // in0 mcast args
            (std::uint32_t)in0_mcast_sender_semaphore_id,
            (std::uint32_t)in0_mcast_receiver_semaphore_id,
            (std::uint32_t)num_cores - 1,                     // in0_mcast_num_dests
            (std::uint32_t)in0_mcast_receiver_num_cores - 1,  // in0_mcast_num_cores
            // batch args
            (std::uint32_t)M * K,  // MtKt
            (std::uint32_t)in0_B,  // batch
            (std::uint32_t)in1_B,  // batch
            (std::uint32_t)false,  // reuse_in0_in_CB
            // sparsity args
            (std::uint32_t)0,     // batchB
            (std::uint32_t)0,     // sparsity_pagesize (placeholder since sparsity not used in this case)
            (std::uint32_t)true,  // bcast_A
            (std::uint32_t)false  // get_batch_from_reader
        };
    }
    in0_sender_compile_time_args.push_back((std::uint32_t)(fuse_op && fused_op_signaler->is_all_gather()));
    tt::tt_metal::TensorAccessorArgs(in0_tensor).append_to(in0_sender_compile_time_args);
    tt::tt_metal::TensorAccessorArgs().append_to(in0_sender_compile_time_args);  // placeholder for sparsity
    in0_sender_compile_time_args.push_back((std::uint32_t)0);  // num_batch_compute (unused, sparsity disabled)

    std::vector<uint32_t> in1_sender_writer_compile_time_args = {
        // READER
        // in1 tensor args
        (std::uint32_t)in1_tensor_stride_w,
        (std::uint32_t)in1_tensor_stride_h,
        (std::uint32_t)in1_tensor_next_block_stride,
        (std::uint32_t)in1_tensor_next_w_dim_block_stride,
        // in1 block args
        (std::uint32_t)in1_block_w,                // in1_block_w
        (std::uint32_t)in0_block_w,                // in1_block_h
        (std::uint32_t)in1_block_w * in0_block_w,  // in1_block_num_tiles
        // in0/in1 common args
        (std::uint32_t)num_blocks,        // num_blocks
        (std::uint32_t)out_num_blocks_x,  // out_num_blocks_x
        (std::uint32_t)out_num_blocks_y,  // out_num_blocks_y
        // in1 mcast args
        (std::uint32_t)0,
        (std::uint32_t)0,
        (std::uint32_t)0,  // in1_mcast_num_dests
        (std::uint32_t)0,  // in1_mcast_num_cores
        // batch args
        (std::uint32_t)K * N,        // KtNt
        (std::uint32_t)in0_B,        // batch
        (std::uint32_t)bcast_batch,  // bcast_B
        // sparsity args
        (std::uint32_t)0,  // batchB
        (std::uint32_t)0,  // sparsity_pagesize (placeholder since sparsity not used in this case)

        // WRITER
        // out tensor args
        (std::uint32_t)1,                   // out_tensor_stride_w
        (std::uint32_t)N,                   // out_tensor_stride_h
        (std::uint32_t)out_subblock_w,      // out_tensor_next_subblock_stride_w
        (std::uint32_t)out_subblock_h * N,  // out_tensor_next_subblock_stride_h
        (std::uint32_t)out_block_w,         // out_tensor_next_w_dim_block_stride
        (std::uint32_t)out_block_h * N,     // out_tensor_next_h_dim_block_stride
        // out subblock args
        (std::uint32_t)out_subblock_w,                     // out_subblock_w
        (std::uint32_t)out_subblock_h,                     // out_subblock_h
        (std::uint32_t)(out_subblock_w * out_subblock_h),  // out_subblocks_w * out_subblocks_h
        // batch args
        (std::uint32_t)M * N  // MtNt
    };
    if (bias_tensor.has_value()) {
        in1_sender_writer_compile_time_args.push_back((std::uint32_t)1);  // in3_tensor_stride_w
    } else {
        in1_sender_writer_compile_time_args.push_back(0);  // Placeholder; not used
    }

    in1_sender_writer_compile_time_args.push_back((std::uint32_t)(fuse_op && fused_op_signaler->is_all_gather()));
    in1_sender_writer_compile_time_args.push_back((std::uint32_t)(fuse_op && fused_op_signaler->is_reduce_scatter()));

    // Append TensorAccessorArgs
    tt::tt_metal::TensorAccessorArgs(in1_tensor).append_to(in1_sender_writer_compile_time_args);
    tt::tt_metal::TensorAccessorArgs().append_to(in1_sender_writer_compile_time_args);  // placeholder for sparsity
    tt::tt_metal::TensorAccessorArgs(out_tensor).append_to(in1_sender_writer_compile_time_args);
    if (bias_tensor.has_value()) {
        tt::tt_metal::TensorAccessorArgs(*bias_tensor).append_to(in1_sender_writer_compile_time_args);
    }

    std::vector<uint32_t> in0_receiver_compile_time_args = {
        // in0 block args
        (std::uint32_t)in0_block_num_tiles,  // in0_block_num_tiles
        // in0/in1 common args
        (std::uint32_t)num_blocks,        // num_blocks
        (std::uint32_t)out_num_blocks_x,  // out_num_blocks_x
        (std::uint32_t)out_num_blocks_y,  // out_num_blocks_y
        // in0 mcast args
        (std::uint32_t)in0_mcast_sender_semaphore_id,
        (std::uint32_t)in0_mcast_receiver_semaphore_id,
        // batch args
        (std::uint32_t)in0_B,  // batch
        (std::uint32_t)false   // get_batch_from_reader
    };

    std::map<std::string, std::string> mm_kernel_defines;
    std::map<std::string, std::string> mm_kernel_in0_sender_writer_defines;
    std::map<std::string, std::string> mm_kernel_in1_sender_writer_defines;
    if (bias_tensor.has_value()) {
        mm_kernel_defines["FUSE_BIAS"] = "1";
        mm_kernel_in1_sender_writer_defines["FUSE_BIAS"] = "1";
    }
    if (fused_activation.has_value()) {
        if (fused_activation.value().op_type == UnaryOpType::RELU) {
            mm_kernel_defines["PACK_RELU"] = "1";
        } else {
            mm_kernel_defines["SFPU_ACTIVATION"] = "1";
        }
    }
    if (packer_l1_acc_en) {
        mm_kernel_defines["PACKER_L1_ACC"] = "1";
    }
    if (fp32_dest_acc_en) {
        mm_kernel_defines["FP32_DEST_ACC_EN"] = "1";
    }
    if (in1_transpose_tile) {
        mm_kernel_defines["IN1_TRANSPOSE_TILE"] = "1";
    }

    ttnn::operations::compute_throttle_utils::add_stagger_defines_if_needed(
        device.arch(), num_cores, mm_kernel_defines);
    ttnn::operations::compute_throttle_utils::throttle_mm_perf(
        device.arch(), num_cores, mm_kernel_defines, throttle_level);

    if (in1_is_sharded) {
        mm_kernel_in1_sender_writer_defines["IN1_SHARDED"] = "1";
    }

    if (bias_is_sharded) {
        mm_kernel_in1_sender_writer_defines["BIAS_SHARDED"] = "1";
    }

    if (output_is_sharded) {
        mm_kernel_in1_sender_writer_defines["OUT_SHARDED"] = "1";
    }

    // TODO: SKIP_MCAST flag isn't used for the sharded reader kernel because internal mcast logic already works without
    // skipping We can use this flag to turn off unnecessary mcast overhead if necessary
    if (in0_mcast_receiver_num_cores == 1) {
        mm_kernel_in0_sender_writer_defines["SKIP_MCAST"] = "1";
    }

    mm_kernel_in1_sender_writer_defines["SKIP_MCAST"] = "1";

    // Intermediate CB read

    // Helper to convert std::map defines to KernelDescriptor::Defines (vector of pairs)
    auto map_to_defines = [](const std::map<std::string, std::string>& m) -> KernelDescriptor::Defines {
        KernelDescriptor::Defines result;
        result.reserve(m.size());
        for (const auto& [k, v] : m) {
            result.emplace_back(k, v);
        }
        return result;
    };

    // in1 is the reader of weights/output writer, and we choose to make it use the optimized reader noc
    tt_metal::NOC in0_noc = tt::tt_metal::detail::preferred_noc_for_dram_write(device.arch());
    tt_metal::NOC in1_noc = tt::tt_metal::detail::preferred_noc_for_dram_read(device.arch());

    ////////////////////////////////////////////////////////////////////////////
    //                      Build Kernel Descriptors
    ////////////////////////////////////////////////////////////////////////////
    KernelDescriptor in0_sender_kernel_desc;
    KernelDescriptor in0_no_work_in_receiver_kernel_desc;
    bool has_in0_no_work_in_receiver_kernel = false;
    KernelDescriptor in0_no_work_not_in_receiver_kernel_desc;
    bool has_in0_no_work_not_in_receiver_kernel = false;
    KernelDescriptor in0_receiver_kernel_desc;
    bool has_in0_receiver_kernel = false;
    KernelDescriptor in1_sender_writer_kernel_desc;
    KernelDescriptor compute_kernel_desc;

    in0_sender_kernel_desc.kernel_source =
        in0_is_sharded ? "ttnn/cpp/ttnn/operations/experimental/quasar/matmul/device/kernels/dataflow/"
                         "reader_bmm_tile_layout_in0_sender_receiver_padding_block_sharded.cpp"
                       : "ttnn/cpp/ttnn/operations/experimental/quasar/matmul/device/kernels/dataflow/"
                         "reader_bmm_tile_layout_in0_sender_padding.cpp";
    in0_sender_kernel_desc.source_type = KernelDescriptor::SourceType::FILE_PATH;
    in0_sender_kernel_desc.core_ranges = in0_mcast_cores_with_work_and_in_receiver_grid;
    in0_sender_kernel_desc.compile_time_args = in0_sender_compile_time_args;
    in0_sender_kernel_desc.defines = map_to_defines(mm_kernel_in0_sender_writer_defines);
    if (in0_is_sharded) {
        in0_sender_kernel_desc.named_compile_time_args = {
            {"cb_in0", tt::CBIndex::c_0},
            {"cb_in0_sharded", tt::CBIndex::c_2},
            {"cb_l1_array", tt::CBIndex::c_6},
            {"cb_sparsity", tt::CBIndex::c_6},
        };
    } else {
        in0_sender_kernel_desc.named_compile_time_args = {
            {"cb_in0", tt::CBIndex::c_0},
            {"cb_in0_sharded", tt::CBIndex::c_2},
            {"cb_sparsity", tt::CBIndex::c_6},
        };
    }
    in0_sender_kernel_desc.config =
        DataMovementConfigDescriptor{.processor = tt_metal::DataMovementProcessor::RISCV_1, .noc = in0_noc};

    if (in0_is_sharded) {
        if (in0_mcast_cores_without_work_and_in_receiver_grid.num_cores() > 0) {
            has_in0_no_work_in_receiver_kernel = true;
            auto no_work_ct_args = in0_sender_compile_time_args;
            no_work_ct_args[0] = 0;  // core_has_output_block_work
            no_work_ct_args[1] = 1;  // core_in_in0_receiver_mcast_grid
            in0_no_work_in_receiver_kernel_desc.kernel_source =
                "ttnn/cpp/ttnn/operations/experimental/quasar/matmul/device/kernels/dataflow/"
                "reader_bmm_tile_layout_in0_sender_receiver_padding_block_sharded.cpp";
            in0_no_work_in_receiver_kernel_desc.source_type = KernelDescriptor::SourceType::FILE_PATH;
            in0_no_work_in_receiver_kernel_desc.core_ranges = in0_mcast_cores_without_work_and_in_receiver_grid;
            in0_no_work_in_receiver_kernel_desc.compile_time_args = no_work_ct_args;
            in0_no_work_in_receiver_kernel_desc.defines = map_to_defines(mm_kernel_in0_sender_writer_defines);
            in0_no_work_in_receiver_kernel_desc.named_compile_time_args = {
                {"cb_in0", tt::CBIndex::c_0},
                {"cb_in0_sharded", tt::CBIndex::c_2},
                {"cb_l1_array", tt::CBIndex::c_6},
            };
            in0_no_work_in_receiver_kernel_desc.config =
                DataMovementConfigDescriptor{.processor = tt_metal::DataMovementProcessor::RISCV_1, .noc = in0_noc};
        }
        if (in0_mcast_cores_without_work_and_not_in_receiver_grid.num_cores() > 0) {
            has_in0_no_work_not_in_receiver_kernel = true;
            auto no_work_ct_args = in0_sender_compile_time_args;
            no_work_ct_args[0] = 0;  // core_has_output_block_work
            no_work_ct_args[1] = 0;  // core_in_in0_receiver_mcast_grid
            in0_no_work_not_in_receiver_kernel_desc.kernel_source =
                "ttnn/cpp/ttnn/operations/experimental/quasar/matmul/device/kernels/dataflow/"
                "reader_bmm_tile_layout_in0_sender_receiver_padding_block_sharded.cpp";
            in0_no_work_not_in_receiver_kernel_desc.source_type = KernelDescriptor::SourceType::FILE_PATH;
            in0_no_work_not_in_receiver_kernel_desc.core_ranges = in0_mcast_cores_without_work_and_not_in_receiver_grid;
            in0_no_work_not_in_receiver_kernel_desc.compile_time_args = no_work_ct_args;
            in0_no_work_not_in_receiver_kernel_desc.defines = map_to_defines(mm_kernel_in0_sender_writer_defines);
            in0_no_work_not_in_receiver_kernel_desc.named_compile_time_args = {
                {"cb_in0", tt::CBIndex::c_0},
                {"cb_in0_sharded", tt::CBIndex::c_2},
                {"cb_l1_array", tt::CBIndex::c_6},
            };
            in0_no_work_not_in_receiver_kernel_desc.config =
                DataMovementConfigDescriptor{.processor = tt_metal::DataMovementProcessor::RISCV_1, .noc = in0_noc};
        }
    }

    if (!in0_is_sharded && in0_mcast_receivers.num_cores() > 0) {
        has_in0_receiver_kernel = true;
        in0_receiver_kernel_desc.kernel_source =
            "ttnn/cpp/ttnn/operations/experimental/quasar/matmul/device/kernels/dataflow/"
            "reader_bmm_tile_layout_in0_receiver.cpp";
        in0_receiver_kernel_desc.source_type = KernelDescriptor::SourceType::FILE_PATH;
        in0_receiver_kernel_desc.core_ranges = in0_mcast_receivers;
        in0_receiver_kernel_desc.compile_time_args = in0_receiver_compile_time_args;
        in0_receiver_kernel_desc.named_compile_time_args = {
            {"cb_in0", tt::CBIndex::c_0},
        };
        in0_receiver_kernel_desc.config =
            DataMovementConfigDescriptor{.processor = tt_metal::DataMovementProcessor::RISCV_1, .noc = in0_noc};
    }

    in1_sender_writer_kernel_desc.kernel_source =
        "ttnn/cpp/ttnn/operations/experimental/quasar/matmul/device/kernels/dataflow/"
        "reader_bmm_tile_layout_in1_sender_writer_padding.cpp";
    in1_sender_writer_kernel_desc.source_type = KernelDescriptor::SourceType::FILE_PATH;
    in1_sender_writer_kernel_desc.core_ranges = all_cores_with_work;
    in1_sender_writer_kernel_desc.compile_time_args = in1_sender_writer_compile_time_args;
    in1_sender_writer_kernel_desc.defines = map_to_defines(mm_kernel_in1_sender_writer_defines);
    in1_sender_writer_kernel_desc.named_compile_time_args = {
        {"cb_in1", tt::CBIndex::c_1},
        {"cb_bias", tt::CBIndex::c_3},
        {"cb_out", tt::CBIndex::c_4},
        {"cb_sparsity", tt::CBIndex::c_7},
    };
    in1_sender_writer_kernel_desc.config =
        DataMovementConfigDescriptor{.processor = tt_metal::DataMovementProcessor::RISCV_0, .noc = in1_noc};

    // Compute kernel compile time args
    uint32_t in0_subblock_num_tiles = out_subblock_h * in0_block_w;

    uint32_t in1_num_subblocks = (out_block_w / out_subblock_w);
    uint32_t in1_block_num_tiles = out_subblock_w * in0_block_w * in1_num_subblocks;
    uint32_t in1_per_core_w = out_subblock_w * in1_num_subblocks;

    uint32_t out_subblock_num_tiles = out_subblock_h * out_subblock_w;

    std::vector<uint32_t> compute_kernel_args = {
        in0_block_w,             // in0_block_w
        in0_num_subblocks,       // in0_num_subblocks
        in0_block_num_tiles,     // in0_block_num_tiles
        in0_subblock_num_tiles,  // in0_subblock_num_tiles

        in1_num_subblocks,    // in1_num_subblocks
        in1_block_num_tiles,  // in1_block_num_tiles
        in1_per_core_w,       // in1_per_core_w

        num_blocks,        // num_blocks
        out_num_blocks_x,  // out_num_blocks_x
        out_num_blocks_y,  // out_num_blocks_y

        out_subblock_h,          // out_subblock_h
        out_subblock_w,          // out_subblock_w
        out_subblock_num_tiles,  // out_subblock_num_tiles
        in0_B,                   // batch
        out_block_tiles,         // out_block_num_tiles

        untilize_out,  // untilize_out
        false,         // get_batch_from_reader
        in0_transpose_tile,
    };
    if (bias_tensor.has_value()) {
        compute_kernel_args.push_back(row_broadcast_bias ? 1u : 0u);
    }

    compute_kernel_desc.kernel_source =
        "ttnn/cpp/ttnn/operations/experimental/quasar/matmul/device/kernels/compute/"
        "bmm_large_block_zm_fused_bias_activation.cpp";
    compute_kernel_desc.source_type = KernelDescriptor::SourceType::FILE_PATH;
    compute_kernel_desc.core_ranges = all_cores_with_work;
    compute_kernel_desc.compile_time_args = compute_kernel_args;
    compute_kernel_desc.defines = map_to_defines(mm_kernel_defines);
    {
        KernelDescriptor::NamedCompileTimeArgs named_compile_args = {
            {"cb_in0", tt::CBIndex::c_0},
            {"cb_in1", tt::CBIndex::c_1},
            {"cb_bias", tt::CBIndex::c_3},
            {"cb_out", tt::CBIndex::c_4},
            {"cb_intermed0", tt::CBIndex::c_5},
            {"cb_in0_transposed", tt::CBIndex::c_10},
            {"bias_ntiles", in1_per_core_w},
        };
        if (fused_activation.has_value() && fused_activation.value().op_type != UnaryOpType::RELU) {
            using ttnn::operations::experimental::quasar::matmul::utilities::get_activation_params;
            const auto params = get_activation_params(fused_activation.value());
            named_compile_args.push_back({"activation_type", static_cast<uint32_t>(params.type)});
            named_compile_args.push_back({"activation_param0", params.param0});
            named_compile_args.push_back({"activation_param1", params.param1});
            named_compile_args.push_back({"activation_param2", params.param2});
        }
        compute_kernel_desc.named_compile_time_args = std::move(named_compile_args);
    }
    compute_kernel_desc.config = ComputeConfigDescriptor{
        .math_fidelity = math_fidelity, .fp32_dest_acc_en = fp32_dest_acc_en, .math_approx_mode = math_approx_mode};

    ////////////////////////////////////////////////////////////////////////////
    //                      Build CBDescriptors
    ////////////////////////////////////////////////////////////////////////////
    ProgramDescriptor desc;

    tt::tt_metal::TileDescriptor in0_tile_desc{in0_tile};
    tt::tt_metal::TileDescriptor in1_tile_desc{in1_tile};
    tt::tt_metal::TileDescriptor bias_tile_desc{bias_tile};
    tt::tt_metal::TileDescriptor output_tile_desc{output_tile};

    // CB 0: in0
    {
        CBDescriptor cb_desc;
        cb_desc.total_size = in0_CB_size;
        cb_desc.core_ranges = all_cores;
        cb_desc.format_descriptors.push_back(CBFormatDescriptor{
            .buffer_index = tt::CBIndex::c_0,
            .data_format = in0_data_format,
            .page_size = in0_aligned_tile_size,
            .tile = in0_tile_desc});
        desc.cbs.push_back(std::move(cb_desc));
    }

    // CB 1: in1
    {
        CBDescriptor cb_desc;
        cb_desc.total_size = in1_CB_size;
        cb_desc.core_ranges = all_cores;
        cb_desc.format_descriptors.push_back(CBFormatDescriptor{
            .buffer_index = tt::CBIndex::c_1,
            .data_format = in1_data_format,
            .page_size = in1_aligned_tile_size,
            .tile = in1_tile_desc});
        if (in1_is_sharded) {
            cb_desc.tensor = &in1_tensor;
        }
        desc.cbs.push_back(std::move(cb_desc));
    }

    // CB 2: in0 sharded
    if (in0_is_sharded) {
        {
            CBDescriptor cb_desc;
            cb_desc.total_size = in2_CB_size;
            cb_desc.core_ranges = all_cores;
            cb_desc.format_descriptors.push_back(CBFormatDescriptor{
                .buffer_index = tt::CBIndex::c_2,
                .data_format = in0_data_format,
                .page_size = in0_single_tile_size,
                .tile = in0_tile_desc});
            cb_desc.tensor = &in0_tensor;
            desc.cbs.push_back(std::move(cb_desc));
        }

        // Local L1 to store temp vars
        {
            CBDescriptor cb_desc;
            cb_desc.total_size = 32 * 2;
            cb_desc.core_ranges = all_cores;
            cb_desc.format_descriptors.push_back(CBFormatDescriptor{
                .buffer_index = tt::CBIndex::c_6, .data_format = tt::DataFormat::Float16_b, .page_size = 32 * 2});
            desc.cbs.push_back(std::move(cb_desc));
        }
    }

    // CB 4 and CB 5: output and intermediate
    if (do_not_inplace_interm0_out_CB || (interm0_data_format != output_data_format) ||
        (untilize_out && (in1_num_subblocks > 1))) {
        // Separate output and intermediate CBs
        // output
        {
            CBDescriptor cb_desc;
            cb_desc.total_size = out_CB_size;
            cb_desc.core_ranges = all_cores;
            cb_desc.format_descriptors.push_back(CBFormatDescriptor{
                .buffer_index = tt::CBIndex::c_4,
                .data_format = output_data_format,
                .page_size = output_single_tile_size,
                .tile = output_tile_desc});
            if (output_is_sharded) {
                cb_desc.tensor = &out_tensor;
            }
            desc.cbs.push_back(std::move(cb_desc));
        }
        // interm0
        {
            CBDescriptor cb_desc;
            cb_desc.total_size = interm0_CB_size;
            cb_desc.core_ranges = CoreRangeSet({all_cores});
            cb_desc.format_descriptors.push_back(CBFormatDescriptor{
                .buffer_index = tt::CBIndex::c_5,
                .data_format = interm0_data_format,
                .page_size = interm0_single_tile_size,
                .tile = output_tile_desc});
            desc.cbs.push_back(std::move(cb_desc));
        }
    } else {
        // share buffer
        CBDescriptor cb_desc;
        cb_desc.total_size = out_CB_size;
        cb_desc.core_ranges = all_cores;
        cb_desc.format_descriptors.push_back(CBFormatDescriptor{
            .buffer_index = tt::CBIndex::c_4,
            .data_format = output_data_format,
            .page_size = output_single_tile_size,
            .tile = output_tile_desc});
        cb_desc.format_descriptors.push_back(CBFormatDescriptor{
            .buffer_index = tt::CBIndex::c_5,
            .data_format = interm0_data_format,
            .page_size = interm0_single_tile_size,
            .tile = output_tile_desc});
        if (output_is_sharded) {
            cb_desc.tensor = &out_tensor;
        }
        desc.cbs.push_back(std::move(cb_desc));
    }

    // CB for bias
    if (bias_tensor.has_value()) {
        CBDescriptor cb_desc;
        cb_desc.total_size = in3_CB_size;
        cb_desc.core_ranges = all_cores;
        cb_desc.format_descriptors.push_back(CBFormatDescriptor{
            .buffer_index = tt::CBIndex::c_3,
            .data_format = bias_data_format,
            .page_size = bias_aligned_tile_size,
            .tile = bias_tile_desc});
        if (bias_is_sharded) {
            cb_desc.tensor = &*bias_tensor;
        }
        desc.cbs.push_back(std::move(cb_desc));
    }

    // Intermediate CB read

    // Transpose CB for input0
    if (in0_transpose_tile) {
        CBDescriptor cb_desc;
        cb_desc.total_size = in0_CB_size;
        cb_desc.core_ranges = all_cores;
        cb_desc.format_descriptors.push_back(CBFormatDescriptor{
            .buffer_index = tt::CBIndex::c_10,
            .data_format = in0_data_format,
            .page_size = in0_aligned_tile_size,
            .tile = in0_tile_desc});
        desc.cbs.push_back(std::move(cb_desc));
    }

    ////////////////////////////////////////////////////////////////////////////
    //                      Semaphore Descriptors
    ////////////////////////////////////////////////////////////////////////////
    desc.semaphores.push_back(tt::tt_metal::SemaphoreDescriptor{
        .id = in0_mcast_sender_semaphore_id, .core_ranges = all_cores, .initial_value = INVALID});
    desc.semaphores.push_back(tt::tt_metal::SemaphoreDescriptor{
        .id = in0_mcast_receiver_semaphore_id, .core_ranges = all_cores, .initial_value = INVALID});

    ////////////////////////////////////////////////////////////////////////////
    //                      Runtime Args (per-core loop)
    ////////////////////////////////////////////////////////////////////////////
    // Parameters for last row, col, or block. mcast_in0 replicates M across all cores
    // (num_blocks_y == 1), so any M-direction padding lives entirely within a single h-block.
    uint32_t last_per_core_N = N % per_core_N == 0 ? per_core_N : N % per_core_N;
    uint32_t last_out_block_w = last_per_core_N % out_block_w == 0 ? out_block_w : last_per_core_N % out_block_w;
    uint32_t last_out_num_blocks_w = ((last_per_core_N - 1) / out_block_w) + 1;
    uint32_t last_block_num_nonzero_subblocks_w = ((last_out_block_w - 1) / out_subblock_w) + 1;
    uint32_t last_subblock_of_last_block_w =
        last_out_block_w % out_subblock_w == 0 ? out_subblock_w : last_out_block_w % out_subblock_w;
    uint32_t last_block_padded_subblock_tiles_addr_skip =
        output_single_tile_size * (out_subblock_w - last_subblock_of_last_block_w);
    uint32_t last_block_padded_block_tiles_w_skip =
        (out_subblock_w * out_subblock_h) * (out_block_w / out_subblock_w - last_block_num_nonzero_subblocks_w);

    // M-direction padding when M < per_core_M. With num_blocks_y == 1 the last (only) h-block
    // holds last_out_block_h valid tile rows out of out_block_h.
    uint32_t in0_last_per_core_M = M < per_core_M ? M : per_core_M;
    uint32_t in0_last_out_block_h =
        in0_last_per_core_M % out_block_h == 0 ? out_block_h : in0_last_per_core_M % out_block_h;
    uint32_t in0_last_block_num_nonzero_subblocks_h = ((in0_last_out_block_h - 1) / out_subblock_h) + 1;
    uint32_t in0_last_subblock_of_last_block_h =
        in0_last_out_block_h % out_subblock_h == 0 ? out_subblock_h : in0_last_out_block_h % out_subblock_h;
    uint32_t in0_last_block_padded_block_tiles_h_skip =
        (out_block_h / out_subblock_h - in0_last_block_num_nonzero_subblocks_h) * (out_block_w * out_subblock_h);

    CoreCoord start_core_noc = top_left_core_physical;
    CoreCoord end_core_noc = bottom_right_core_physical;
    // A multicast rectangle must be specified with start <= end. Two arch paths:
    //  * WH/BH (2 NOCs, torus): a NOC_1 multicast runs high->low, so swap start/end (unchanged).
    //  * Quasar (single NOC, non-torus): ascending regardless of NOC. in0_noc defaults to NOC_1 on Quasar
    //    too, so the WH/BH swap would degenerate the rectangle to [max..min] and hang the sender on mcast
    //    acks. Force ascending via component-wise min/max. (#48552)
    if (device.arch() == tt::ARCH::QUASAR) {
        CoreCoord lo = {std::min(start_core_noc.x, end_core_noc.x), std::min(start_core_noc.y, end_core_noc.y)};
        CoreCoord hi = {std::max(start_core_noc.x, end_core_noc.x), std::max(start_core_noc.y, end_core_noc.y)};
        start_core_noc = lo;
        end_core_noc = hi;
    } else if (in0_noc == tt::tt_metal::NOC::NOC_1) {
        std::swap(start_core_noc, end_core_noc);
    }

    const auto& cores = corerange_to_cores(all_cores, std::nullopt, row_major);
    for (uint32_t i = 0; i < num_cores; ++i) {
        const auto& core = cores[i];
        uint32_t output_idx_x = i % num_blocks_x;
        uint32_t output_idx_y = i / num_blocks_x;

        if (in0_is_sharded) {
            std::vector<uint32_t> mm_in0_sender_args;
            mm_in0_sender_args.reserve(5 + in0_mcast_noc_x.size() + in0_mcast_noc_y.size());
            mm_in0_sender_args.push_back(i);
            mm_in0_sender_args.push_back(start_core_noc.x);
            mm_in0_sender_args.push_back(start_core_noc.y);
            mm_in0_sender_args.push_back(end_core_noc.x);
            mm_in0_sender_args.push_back(end_core_noc.y);
            mm_in0_sender_args.insert(mm_in0_sender_args.end(), in0_mcast_noc_x.begin(), in0_mcast_noc_x.end());
            mm_in0_sender_args.insert(mm_in0_sender_args.end(), in0_mcast_noc_y.begin(), in0_mcast_noc_y.end());

            if (fuse_op && fused_op_signaler->is_all_gather()) {
                fused_op_signaler->push_matmul_fused_op_rt_args(mm_in0_sender_args, false);
            }

            if (i < num_cores_with_work) {
                in0_sender_kernel_desc.runtime_args.emplace_back(core, mm_in0_sender_args);
            } else if (i < in0_mcast_receiver_num_dests) {
                in0_no_work_in_receiver_kernel_desc.runtime_args.emplace_back(core, mm_in0_sender_args);
            } else {
                in0_no_work_not_in_receiver_kernel_desc.runtime_args.emplace_back(core, mm_in0_sender_args);
            }
        }
        // in0 sender and in1 sender
        else if (core == start_core) {
            std::vector<uint32_t> mm_in0_sender_args = {
                // in0 tensor args
                (std::uint32_t)in0_tensor.address(),
                (std::uint32_t)in0_tensor_start_tile_id_stride * output_idx_y,  // in0_tensor_start_tile_id
                // in0 mcast args
                (std::uint32_t)start_core_noc.x,  // in0_mcast_dest_noc_start_x
                (std::uint32_t)start_core_noc.y,  // in0_mcast_dest_noc_start_y
                (std::uint32_t)end_core_noc.x,    // in0_mcast_dest_noc_end_x
                (std::uint32_t)end_core_noc.y,    // in0_mcast_dest_noc_end_y

                // padding args
                (std::uint32_t)in0_last_out_block_h,  // last_block_h

                // sparsity args
                (std::uint32_t)0,  // sparsity_addr
            };

            if (fuse_op && fused_op_signaler->is_all_gather()) {
                fused_op_signaler->push_matmul_fused_op_rt_args(mm_in0_sender_args, false);
            }

            {
                std::vector<std::variant<uint32_t, std::reference_wrapper<const MeshTensor>>> in0_sender_variant(
                    mm_in0_sender_args.begin(), mm_in0_sender_args.end());
                in0_sender_variant[0] = in0_tensor;
                in0_sender_kernel_desc.emplace_runtime_args(core, in0_sender_variant);
            }
        }
        // in0 receiver and in 1 sender
        else {
            std::vector<uint32_t> mm_in0_receiver_args = {
                // in0 mcast args
                (std::uint32_t)top_left_core_physical.x,  // in0_mcast_sender_noc_x
                (std::uint32_t)top_left_core_physical.y   // in0_mcast_sender_noc_y
            };
            in0_receiver_kernel_desc.runtime_args.emplace_back(core, mm_in0_receiver_args);
        }
        if (i < num_cores_with_work) {
            std::vector<uint32_t> mm_in1_sender_writer_args = {
                // READER
                // in1 tensor args
                (std::uint32_t)in1_tensor.address(),
                (std::uint32_t)in1_tensor_start_tile_id_stride * output_idx_x,  // in1_tensor_start_tile_id
                // in1 mcast args
                (std::uint32_t)0,  // in1_mcast_dest_noc_start_x
                (std::uint32_t)0,  // in1_mcast_dest_noc_start_y
                (std::uint32_t)0,  // in1_mcast_dest_noc_end_x
                (std::uint32_t)0,  // in1_mcast_dest_noc_end_y

                // sparsity args
                (std::uint32_t)0,  // sparsity_addr

                // WRITER
                // out tensor args
                (std::uint32_t)out_tensor.address(),
                ((std::uint32_t)output_idx_x * per_core_N) +
                    (output_idx_y * per_core_M * N)  // out_tensor_start_tile_id
            };

            if (output_idx_x == num_blocks_x - 1) {
                // padding args (READER)
                mm_in1_sender_writer_args.push_back(last_out_block_w);

                // padding args (WRITER)
                mm_in1_sender_writer_args.push_back(in0_last_block_num_nonzero_subblocks_h);
                mm_in1_sender_writer_args.push_back(in0_last_subblock_of_last_block_h);
                mm_in1_sender_writer_args.push_back(in0_last_block_padded_block_tiles_h_skip);
                mm_in1_sender_writer_args.push_back(out_block_w / out_subblock_w);  // out_num_nonzero_subblocks_w
                mm_in1_sender_writer_args.push_back(last_block_num_nonzero_subblocks_w);
                mm_in1_sender_writer_args.push_back(last_subblock_of_last_block_w);
                mm_in1_sender_writer_args.push_back(last_block_padded_subblock_tiles_addr_skip);
                mm_in1_sender_writer_args.push_back(last_block_padded_block_tiles_w_skip);
            } else {
                // padding args (READER)
                mm_in1_sender_writer_args.push_back(out_block_w);

                // padding args (WRITER)
                mm_in1_sender_writer_args.push_back(in0_last_block_num_nonzero_subblocks_h);
                mm_in1_sender_writer_args.push_back(in0_last_subblock_of_last_block_h);
                mm_in1_sender_writer_args.push_back(in0_last_block_padded_block_tiles_h_skip);
                mm_in1_sender_writer_args.push_back(out_block_w / out_subblock_w);  // out_num_nonzero_subblocks_w
                mm_in1_sender_writer_args.push_back(out_block_w / out_subblock_w);
                mm_in1_sender_writer_args.push_back(out_subblock_w);
                mm_in1_sender_writer_args.push_back(0);
                mm_in1_sender_writer_args.push_back(0);
            }

            mm_in1_sender_writer_args.push_back(
                bias_tensor.has_value() ? (std::uint32_t)bias_tensor->address() : 0);  // smuggled-rta-ok
            mm_in1_sender_writer_args.push_back(
                bias_tensor.has_value() ? (std::uint32_t)per_core_N * output_idx_x : 0);  // in3_tensor_start_tile_id
            if (!output_is_sharded) {
                if (output_idx_x == num_blocks_x - 1) {
                    mm_in1_sender_writer_args.push_back(last_out_num_blocks_w);
                } else {
                    mm_in1_sender_writer_args.push_back(out_num_blocks_x);
                }
            }

            if (fuse_op && fused_op_signaler->is_all_gather()) {
                fused_op_signaler->push_matmul_fused_op_rt_args(mm_in1_sender_writer_args, true);
            }

            {
                std::vector<std::variant<uint32_t, std::reference_wrapper<const MeshTensor>>> in1_sender_variant(
                    mm_in1_sender_writer_args.begin(), mm_in1_sender_writer_args.end());
                in1_sender_variant[0] = in1_tensor;
                in1_sender_variant[7] = out_tensor;
                if (bias_tensor.has_value()) {
                    in1_sender_variant[18] = *bias_tensor;
                }
                in1_sender_writer_kernel_desc.emplace_runtime_args(core, in1_sender_variant);
            }
        }
    }

    ////////////////////////////////////////////////////////////////////////////
    //                      Push kernels to descriptor
    ////////////////////////////////////////////////////////////////////////////
    desc.kernels.push_back(std::move(in0_sender_kernel_desc));
    if (has_in0_no_work_in_receiver_kernel) {
        desc.kernels.push_back(std::move(in0_no_work_in_receiver_kernel_desc));
    }
    if (has_in0_no_work_not_in_receiver_kernel) {
        desc.kernels.push_back(std::move(in0_no_work_not_in_receiver_kernel_desc));
    }
    if (has_in0_receiver_kernel) {
        desc.kernels.push_back(std::move(in0_receiver_kernel_desc));
    }
    desc.kernels.push_back(std::move(in1_sender_writer_kernel_desc));
    desc.kernels.push_back(std::move(compute_kernel_desc));

    return desc;
}

// See note on create_program_mcast_in0_descriptor: legacy builder, no longer called after the
// create_program_artifacts port. [[maybe_unused]] suppresses -Wunused-function pending removal.
[[maybe_unused]] static ProgramDescriptor create_program_mcast_in1_descriptor(
    const ttnn::Tensor& a,
    const tt_metal::distributed::MeshDevice& device,
    tt::tt_metal::MathFidelity math_fidelity,
    bool fp32_dest_acc_en,
    bool math_approx_mode,
    bool packer_l1_acc,
    CoreCoord compute_with_storage_grid_size,
    ttnn::operations::compute_throttle_utils::ThrottleLevel throttle_level,
    uint32_t in0_B,
    uint32_t in1_B,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    bool bcast_batch,
    bool transpose_a,
    bool transpose_b,
    uint32_t in0_block_w,
    uint32_t out_subblock_h,
    uint32_t out_subblock_w,
    uint32_t out_block_h,
    uint32_t out_block_w,
    uint32_t per_core_M,
    uint32_t per_core_N,
    std::optional<UnaryWithParam> fused_activation,
    const MeshTensor& in0_tensor,
    const MeshTensor& in1_tensor,
    ttsl::optional_reference<const MeshTensor> bias_tensor,
    const MeshTensor& out_tensor,
    const tt::tt_metal::Tile& in0_tile,
    const tt::tt_metal::Tile& in1_tile,
    const tt::tt_metal::Tile& bias_tile,
    const tt::tt_metal::Tile& output_tile,
    tt::DataFormat in0_data_format,
    tt::DataFormat in1_data_format,
    tt::DataFormat bias_data_format,
    tt::DataFormat output_data_format,
    bool in0_is_sharded,
    bool output_is_sharded,
    bool untilize_out,
    bool row_broadcast_bias = true,
    CoreCoord sub_device_start_core = {0, 0}) {
    // currently only support transpose of the full tile
    bool in0_transpose_tile = in0_tile.get_transpose_of_faces() && in0_tile.get_transpose_within_face();
    bool in1_transpose_tile = in1_tile.get_transpose_of_faces() && in1_tile.get_transpose_within_face();

    bool fuse_op = false;

    uint32_t num_blocks = K / in0_block_w;
    // Honor packer_l1_acc whenever partials are kept between K blocks. The partials CB takes the output
    // format without it, which rounds partial sums through a block-float output (e.g. two K blocks).
    bool packer_l1_acc_en = packer_l1_acc && num_blocks > 1;

    // if fp32 enabled then we pack fp32 in l1, if not, then we pack fp16 in l1
    tt::DataFormat interm0_data_format = operations::experimental::quasar::matmul::utilities::get_interm_data_format(
        packer_l1_acc_en, fp32_dest_acc_en, output_data_format);

    uint32_t in0_single_tile_size = in0_tile.get_tile_size(in0_data_format);
    uint32_t in1_single_tile_size = in1_tile.get_tile_size(in1_data_format);
    uint32_t bias_single_tile_size = bias_tile.get_tile_size(bias_data_format);

    // Interleaved tiles are laid out in L1 at the NOC-aligned DRAM page stride (see get_interleaved_tile_stride);
    // tensor-backed sharded operands keep their natural stride.
    const uint32_t in0_aligned_tile_size =
        in0_is_sharded ? in0_single_tile_size
                       : operations::experimental::quasar::matmul::utilities::get_interleaved_tile_stride(
                             device, in0_single_tile_size);
    const uint32_t in1_aligned_tile_size =
        operations::experimental::quasar::matmul::utilities::get_interleaved_tile_stride(device, in1_single_tile_size);
    uint32_t output_single_tile_size = output_tile.get_tile_size(output_data_format);
    uint32_t interm0_single_tile_size = output_tile.get_tile_size(interm0_data_format);

    // A sharded output can share its region with the partials only when the core computes a single output
    // block: spill and reload advance the region's pointers by one block, which only wraps back to the start
    // when the region holds exactly one block (#58046).
    bool do_not_inplace_interm0_out_CB = output_is_sharded && (per_core_M != out_block_h || per_core_N != out_block_w);

    uint32_t in0_block_h = out_block_h;
    uint32_t in1_block_w = out_block_w;
    uint32_t in0_num_blocks_y = per_core_M / out_block_h;
    uint32_t in1_num_blocks_x = per_core_N / out_block_w;
    uint32_t out_num_blocks_x = in1_num_blocks_x;
    uint32_t out_num_blocks_y = in0_num_blocks_y;

    uint32_t in0_block_tiles = in0_block_h * in0_block_w;
    uint32_t in0_CB_tiles = in0_block_tiles;

    if (in0_B == 1 && in1_B > 1) {
        in0_CB_tiles = per_core_M * num_blocks * in0_block_w;
    } else if (in0_is_sharded) {
        in0_CB_tiles = num_blocks * per_core_M * in0_block_w * in0_B;
    } else if (in0_B * num_blocks > 1) {
        in0_CB_tiles = in0_CB_tiles * 2;  // double buffer
    }
    uint32_t in0_CB_size = in0_CB_tiles * in0_aligned_tile_size;

    const auto& a_shape_logical =
        operations::experimental::quasar::matmul::utilities::get_matmul_tensor_logical_shape(a, transpose_a);
    const auto in0_last_ktile_w = transpose_a ? 0 : a_shape_logical[-1] % in0_tile.get_width();
    const auto in0_last_ktile_h = transpose_a ? a_shape_logical[-1] % in0_tile.get_width() : 0;
    TT_FATAL(
        in0_last_ktile_w == 0 || in0_last_ktile_h == 0,
        "At most one of in0_last_ktile_w ({}) and in0_last_ktile_h ({}) can be non-zero",
        in0_last_ktile_w,
        in0_last_ktile_h);

    bool extract_shard_sub_blocks = false;
    uint32_t in0_shard_height_in_tiles = 0;
    uint32_t in0_shard_width_in_tiles = 0;
    if (in0_is_sharded) {
        in0_shard_height_in_tiles = in0_tensor.shard_spec()->shape[0] / in0_tile.get_height();
        in0_shard_width_in_tiles = in0_tensor.shard_spec()->shape[1] / in0_tile.get_width();
        if (in0_shard_width_in_tiles / in0_block_w > 1) {
            extract_shard_sub_blocks = true;
        }
    }
    uint32_t in2_CB_tiles = in0_block_tiles;
    uint32_t in2_CB_size = in2_CB_tiles * in0_single_tile_size;

    uint32_t in1_block_tiles = out_block_w * in0_block_w;
    uint32_t in1_CB_tiles = in1_block_tiles;
    if (in1_B * num_blocks > 1) {
        in1_CB_tiles = in1_CB_tiles * 2;  // double buffer
    }
    uint32_t in1_CB_size = in1_CB_tiles * in1_aligned_tile_size;

    uint32_t out_block_tiles = out_block_h * out_block_w;
    uint32_t out_shard_tiles = per_core_M * per_core_N;
    uint32_t out_CB_tiles = out_block_tiles;  // No double buffer
    if (output_is_sharded) {
        out_CB_tiles = out_shard_tiles;
    }
    uint32_t out_CB_size = out_CB_tiles * output_single_tile_size;
    uint32_t interm0_CB_tiles = out_block_tiles;  // No double buffer
    uint32_t interm0_CB_size = interm0_CB_tiles * interm0_single_tile_size;

    uint32_t in3_block_tiles = out_block_w;
    uint32_t in3_CB_tiles = in3_block_tiles;  // No double buffer
    const uint32_t bias_aligned_tile_size =
        operations::experimental::quasar::matmul::utilities::get_interleaved_tile_stride(bias_single_tile_size);
    uint32_t in3_CB_size = in3_CB_tiles * bias_aligned_tile_size;

    CoreCoord start_core = sub_device_start_core;

    // The matmul region is the rectangle of size `compute_with_storage_grid_size`
    // anchored at `start_core`. Callers must ensure this rectangle lies entirely
    // within the active sub-device's worker cores (validated upstream).
    CoreRangeSet matmul_core_rect(CoreRange(
        start_core,
        CoreCoord(
            start_core.x + compute_with_storage_grid_size.x - 1, start_core.y + compute_with_storage_grid_size.y - 1)));

    uint32_t num_blocks_y = ((M - 1) / per_core_M) + 1;
    uint32_t num_blocks_x = ((N - 1) / per_core_N) + 1;
    uint32_t num_blocks_total = num_blocks_y * num_blocks_x;
    uint32_t num_cores = num_blocks_total;

    constexpr bool row_major = true;
    CoreRangeSet all_cores =
        tt::tt_metal::num_cores_to_corerangeset_in_subcoregrids(start_core, num_cores, matmul_core_rect, row_major);
    CoreRange in1_mcast_receiver_cores_bounding_box = all_cores.bounding_box();
    uint32_t in1_mcast_receiver_num_cores = in1_mcast_receiver_cores_bounding_box.size();  // always mcast to full grid

    CoreRange in1_mcast_sender(start_core, start_core);
    CoreRangeSet in1_mcast_receivers;
    if (in1_mcast_receiver_num_cores > 1) {
        // Check against the actual rectangle width (instead of bare grid_size.x-1) so that
        // sub-devices anchored away from (0, 0) wrap correctly.
        auto receiver_start_core = compute_with_storage_grid_size.x > 1 ? CoreCoord{start_core.x + 1, start_core.y}
                                                                        : CoreCoord{start_core.x, start_core.y + 1};
        in1_mcast_receivers = tt::tt_metal::num_cores_to_corerangeset_in_subcoregrids(
            receiver_start_core, num_cores - 1, matmul_core_rect, row_major);
    }

    // Mcast args — semaphore IDs assigned sequentially (0, 1)
    uint32_t in1_mcast_sender_semaphore_id = 0;
    uint32_t in1_mcast_receiver_semaphore_id = 1;

    CoreCoord top_left_core = in1_mcast_receiver_cores_bounding_box.start_coord;
    CoreCoord bottom_right_core = in1_mcast_receiver_cores_bounding_box.end_coord;
    auto top_left_core_physical = device.worker_core_from_logical_core(top_left_core);
    auto bottom_right_core_physical = device.worker_core_from_logical_core(bottom_right_core);

    const auto& a_padded_shape =
        operations::experimental::quasar::matmul::utilities::get_matmul_tensor_padded_shape(a, transpose_a);
    const uint32_t M_per_batch = a_padded_shape[-2] / in0_tile.get_height();
    const auto [in0_tensor_stride_w, in0_tensor_stride_h] =
        operations::experimental::quasar::matmul::utilities::get_in0_transpose_strides(M, M_per_batch, transpose_a, K);
    const auto in0_tensor_next_block_stride = in0_block_w * in0_tensor_stride_w;
    const auto in0_tensor_next_h_dim_block_stride = in0_block_h * in0_tensor_stride_h;
    const auto in0_tensor_start_tile_id_stride = per_core_M * in0_tensor_stride_h;

    const auto in1_tensor_stride_w = transpose_b ? K : 1;
    const auto in1_tensor_stride_h = transpose_b ? 1 : N;
    const auto in1_tensor_next_block_stride = in0_block_w * in1_tensor_stride_h;
    const auto in1_tensor_next_w_dim_block_stride = in1_block_w * in1_tensor_stride_w;
    const auto in1_tensor_start_tile_id_stride = per_core_N * in1_tensor_stride_w;

    const bool reuse_in0_in_CB = (in0_B == 1 && in1_B > 1) && !in0_is_sharded && !output_is_sharded && !bcast_batch &&
                                 !fused_activation.has_value();

    std::vector<uint32_t> in0_sender_compile_time_args = {
        // in0 tensor args
        (std::uint32_t)in0_tensor_stride_w,
        (std::uint32_t)in0_tensor_stride_h,
        (std::uint32_t)in0_tensor_next_block_stride,
        (std::uint32_t)in0_tensor_next_h_dim_block_stride,
        // in0 block args
        (std::uint32_t)in0_block_w,                // in0_block_w
        (std::uint32_t)in0_block_h,                // in0_block_h
        (std::uint32_t)in0_block_w * in0_block_h,  // in0_block_num_tiles
        (std::uint32_t)in0_last_ktile_w,
        (std::uint32_t)in0_last_ktile_h,

        (std::uint32_t)extract_shard_sub_blocks,
        (std::uint32_t)in0_shard_width_in_tiles,
        (std::uint32_t)in0_shard_height_in_tiles,
        // in0/in1 common args
        (std::uint32_t)num_blocks,        // num_blocks
        (std::uint32_t)out_num_blocks_x,  // out_num_blocks_x
        (std::uint32_t)out_num_blocks_y,  // out_num_blocks_y
        // in0 mcast args
        (std::uint32_t)0,
        (std::uint32_t)0,
        (std::uint32_t)0,  // in0_mcast_num_dests
        (std::uint32_t)0,  // in0_mcast_num_cores
        // batch args
        (std::uint32_t)M * K,            // MtKt
        (std::uint32_t)in0_B,            // batch
        (std::uint32_t)in1_B,            // batch
        (std::uint32_t)reuse_in0_in_CB,  // reuse_in0_in_CB

        // sparsity args
        (std::uint32_t)0,     // batchB
        (std::uint32_t)0,     // sparsity_pagesize (placeholder since sparsity not used in this case)
        (std::uint32_t)true,  // bcast_A
        (std::uint32_t)false  // get_batch_from_reader
    };
    in0_sender_compile_time_args.push_back((std::uint32_t)fuse_op);
    tt::tt_metal::TensorAccessorArgs(in0_tensor).append_to(in0_sender_compile_time_args);
    tt::tt_metal::TensorAccessorArgs().append_to(in0_sender_compile_time_args);  // placeholder for sparsity
    in0_sender_compile_time_args.push_back((std::uint32_t)0);  // num_batch_compute (unused, sparsity disabled)

    std::vector<uint32_t> in1_sender_writer_compile_time_args = {
        // READER
        // in1 tensor args
        (std::uint32_t)in1_tensor_stride_w,
        (std::uint32_t)in1_tensor_stride_h,
        (std::uint32_t)in1_tensor_next_block_stride,
        (std::uint32_t)in1_tensor_next_w_dim_block_stride,
        // in1 block args
        (std::uint32_t)in1_block_w,                // in1_block_w
        (std::uint32_t)in0_block_w,                // in1_block_h
        (std::uint32_t)in1_block_w * in0_block_w,  // in1_block_num_tiles
        // in0/in1 common args
        (std::uint32_t)num_blocks,        // num_blocks
        (std::uint32_t)out_num_blocks_x,  // out_num_blocks_x
        (std::uint32_t)out_num_blocks_y,  // out_num_blocks_y
        // in1 mcast args
        (std::uint32_t)in1_mcast_sender_semaphore_id,
        (std::uint32_t)in1_mcast_receiver_semaphore_id,
        (std::uint32_t)num_cores - 1,                     // in1_mcast_num_dests
        (std::uint32_t)in1_mcast_receiver_num_cores - 1,  // in1_mcast_num_cores
        // batch args
        (std::uint32_t)K * N,                              // KtNt
        (std::uint32_t)(reuse_in0_in_CB ? in1_B : in0_B),  // batch
        (std::uint32_t)bcast_batch,                        // bcast_B
        // sparsity args
        (std::uint32_t)0,  // batchB
        (std::uint32_t)0,  // sparsity_pagesize (placeholder since sparsity not used in this case)

        // WRITER
        // out tensor args
        (std::uint32_t)1,                   // out_tensor_stride_w
        (std::uint32_t)N,                   // out_tensor_stride_h
        (std::uint32_t)out_subblock_w,      // out_tensor_next_subblock_stride_w
        (std::uint32_t)out_subblock_h * N,  // out_tensor_next_subblock_stride_h
        (std::uint32_t)out_block_w,         // out_tensor_next_w_dim_block_stride
        (std::uint32_t)out_block_h * N,     // out_tensor_next_h_dim_block_stride
        // out subblock args
        (std::uint32_t)out_subblock_w,                     // out_subblock_w
        (std::uint32_t)out_subblock_h,                     // out_subblock_h
        (std::uint32_t)(out_subblock_w * out_subblock_h),  // out_subblocks_w * out_subblocks_h
        // batch args
        (std::uint32_t)M * N  // MtNt
    };

    if (bias_tensor.has_value()) {
        in1_sender_writer_compile_time_args.push_back((std::uint32_t)1);  // in3_tensor_stride_w
    } else {
        in1_sender_writer_compile_time_args.push_back(0);  // Placeholder; not used
    }

    in1_sender_writer_compile_time_args.push_back((std::uint32_t)fuse_op);
    in1_sender_writer_compile_time_args.push_back((std::uint32_t)fuse_op);

    // Append TensorAccessorArgs
    tt::tt_metal::TensorAccessorArgs(in1_tensor).append_to(in1_sender_writer_compile_time_args);
    tt::tt_metal::TensorAccessorArgs().append_to(in1_sender_writer_compile_time_args);  // placeholder for sparsity
    tt::tt_metal::TensorAccessorArgs(out_tensor).append_to(in1_sender_writer_compile_time_args);
    if (bias_tensor.has_value()) {
        tt::tt_metal::TensorAccessorArgs(*bias_tensor).append_to(in1_sender_writer_compile_time_args);
    }

    std::vector<uint32_t> in1_receiver_writer_compile_time_args = {
        // READER
        // in1 block args
        (std::uint32_t)in1_block_w * in0_block_w,  // in1_block_num_tiles
        // in0/in1 common args
        (std::uint32_t)num_blocks,        // num_blocks
        (std::uint32_t)out_num_blocks_x,  // out_num_blocks_x
        (std::uint32_t)out_num_blocks_y,  // out_num_blocks_y
        // in1 mcast args
        (std::uint32_t)in1_mcast_sender_semaphore_id,
        (std::uint32_t)in1_mcast_receiver_semaphore_id,
        // batch args
        (std::uint32_t)(reuse_in0_in_CB ? in1_B : in0_B),  // batch (must match in1 sender)

        // WRITER
        // out tensor args
        (std::uint32_t)1,                   // out_tensor_stride_w
        (std::uint32_t)N,                   // out_tensor_stride_h
        (std::uint32_t)out_subblock_w,      // out_tensor_next_subblock_stride_w
        (std::uint32_t)out_subblock_h * N,  // out_tensor_next_subblock_stride_h
        (std::uint32_t)out_block_w,         // out_tensor_next_w_dim_block_stride
        (std::uint32_t)out_block_h * N,     // out_tensor_next_h_dim_block_stride
        // out subblock args
        (std::uint32_t)out_subblock_w,                     // out_subblock_w
        (std::uint32_t)out_subblock_h,                     // out_subblock_h
        (std::uint32_t)(out_subblock_w * out_subblock_h),  // out_subblocks_w * out_subblocks_h
        // batch args
        (std::uint32_t)M * N  // MtNt
    };

    if (bias_tensor.has_value()) {
        in1_receiver_writer_compile_time_args.push_back((std::uint32_t)in1_block_w);
    } else {
        in1_receiver_writer_compile_time_args.push_back(0);  // Placeholder; not used
    }
    in1_receiver_writer_compile_time_args.push_back((std::uint32_t)fuse_op);
    tt::tt_metal::TensorAccessorArgs(out_tensor).append_to(in1_receiver_writer_compile_time_args);

    std::map<std::string, std::string> mm_kernel_defines;
    std::map<std::string, std::string> mm_kernel_in0_sender_defines;
    std::map<std::string, std::string> mm_kernel_in1_sender_writer_defines;
    std::map<std::string, std::string> mm_kernel_in1_receiver_writer_defines;
    if (bias_tensor.has_value()) {
        mm_kernel_defines["FUSE_BIAS"] = "1";
        mm_kernel_in1_sender_writer_defines["FUSE_BIAS"] = "1";
        mm_kernel_in1_receiver_writer_defines["FUSE_BIAS"] = "1";
    }
    if (fused_activation.has_value()) {
        if (fused_activation.value().op_type == UnaryOpType::RELU) {
            mm_kernel_defines["PACK_RELU"] = "1";
        } else {
            mm_kernel_defines["SFPU_ACTIVATION"] = "1";
        }
    }
    if (packer_l1_acc_en) {
        mm_kernel_defines["PACKER_L1_ACC"] = "1";
    }
    if (fp32_dest_acc_en) {
        mm_kernel_defines["FP32_DEST_ACC_EN"] = "1";
    }
    if (in1_transpose_tile) {
        mm_kernel_defines["IN1_TRANSPOSE_TILE"] = "1";
    }

    ttnn::operations::compute_throttle_utils::add_stagger_defines_if_needed(
        device.arch(), num_cores, mm_kernel_defines);
    ttnn::operations::compute_throttle_utils::throttle_mm_perf(
        device.arch(), num_cores, mm_kernel_defines, throttle_level);

    if (in0_is_sharded) {
        mm_kernel_in0_sender_defines["IN0_SHARDED"] = "1";
    }
    if (output_is_sharded) {
        mm_kernel_in1_sender_writer_defines["OUT_SHARDED"] = "1";
        mm_kernel_in1_receiver_writer_defines["OUT_SHARDED"] = "1";
    }

    mm_kernel_in0_sender_defines["SKIP_MCAST"] = "1";

    if (in1_mcast_receiver_num_cores == 1) {
        mm_kernel_in1_sender_writer_defines["SKIP_MCAST"] = "1";
    }

    // Intermediate CB read

    // Helper to convert std::map defines to KernelDescriptor::Defines (vector of pairs)
    auto map_to_defines = [](const std::map<std::string, std::string>& m) -> KernelDescriptor::Defines {
        KernelDescriptor::Defines result;
        result.reserve(m.size());
        for (const auto& [k, v] : m) {
            result.emplace_back(k, v);
        }
        return result;
    };

    // in1 is the reader of weights/output writer, and we choose to make it use the optimized reader noc
    tt_metal::NOC in0_noc = tt::tt_metal::detail::preferred_noc_for_dram_write(device.arch());
    tt_metal::NOC in1_noc = tt::tt_metal::detail::preferred_noc_for_dram_read(device.arch());

    ////////////////////////////////////////////////////////////////////////////
    //                      Build Kernel Descriptors
    ////////////////////////////////////////////////////////////////////////////
    KernelDescriptor in0_sender_kernel_desc;
    KernelDescriptor in1_sender_writer_kernel_desc;
    KernelDescriptor in1_receiver_writer_kernel_desc;
    bool has_in1_receiver_writer_kernel = false;
    KernelDescriptor compute_kernel_desc;

    in0_sender_kernel_desc.kernel_source =
        "ttnn/cpp/ttnn/operations/experimental/quasar/matmul/device/kernels/dataflow/"
        "reader_bmm_tile_layout_in0_sender_padding.cpp";
    in0_sender_kernel_desc.source_type = KernelDescriptor::SourceType::FILE_PATH;
    in0_sender_kernel_desc.core_ranges = all_cores;
    in0_sender_kernel_desc.compile_time_args = in0_sender_compile_time_args;
    in0_sender_kernel_desc.defines = map_to_defines(mm_kernel_in0_sender_defines);
    in0_sender_kernel_desc.named_compile_time_args = {
        {"cb_in0", tt::CBIndex::c_0},
        {"cb_in0_sharded", tt::CBIndex::c_2},
        {"cb_sparsity", tt::CBIndex::c_6},
    };
    in0_sender_kernel_desc.config =
        DataMovementConfigDescriptor{.processor = tt_metal::DataMovementProcessor::RISCV_1, .noc = in0_noc};

    in1_sender_writer_kernel_desc.kernel_source =
        "ttnn/cpp/ttnn/operations/experimental/quasar/matmul/device/kernels/dataflow/"
        "reader_bmm_tile_layout_in1_sender_writer_padding.cpp";
    in1_sender_writer_kernel_desc.source_type = KernelDescriptor::SourceType::FILE_PATH;
    in1_sender_writer_kernel_desc.core_ranges = CoreRangeSet(in1_mcast_sender);
    in1_sender_writer_kernel_desc.compile_time_args = in1_sender_writer_compile_time_args;
    in1_sender_writer_kernel_desc.defines = map_to_defines(mm_kernel_in1_sender_writer_defines);
    in1_sender_writer_kernel_desc.named_compile_time_args = {
        {"cb_in1", tt::CBIndex::c_1},
        {"cb_bias", tt::CBIndex::c_3},
        {"cb_out", tt::CBIndex::c_4},
        {"cb_sparsity", tt::CBIndex::c_7},
    };
    in1_sender_writer_kernel_desc.config =
        DataMovementConfigDescriptor{.processor = tt_metal::DataMovementProcessor::RISCV_0, .noc = in1_noc};

    if (in1_mcast_receivers.num_cores() > 0) {
        has_in1_receiver_writer_kernel = true;
        in1_receiver_writer_kernel_desc.kernel_source =
            "ttnn/cpp/ttnn/operations/experimental/quasar/matmul/device/kernels/dataflow/"
            "reader_bmm_tile_layout_in1_receiver_writer_padding.cpp";
        in1_receiver_writer_kernel_desc.source_type = KernelDescriptor::SourceType::FILE_PATH;
        in1_receiver_writer_kernel_desc.core_ranges = in1_mcast_receivers;
        in1_receiver_writer_kernel_desc.compile_time_args = in1_receiver_writer_compile_time_args;
        in1_receiver_writer_kernel_desc.defines = map_to_defines(mm_kernel_in1_receiver_writer_defines);
        in1_receiver_writer_kernel_desc.named_compile_time_args = {
            {"cb_in1", tt::CBIndex::c_1},
            {"cb_bias", tt::CBIndex::c_3},
            {"cb_out", tt::CBIndex::c_4},
        };
        in1_receiver_writer_kernel_desc.config =
            DataMovementConfigDescriptor{.processor = tt_metal::DataMovementProcessor::RISCV_0, .noc = in1_noc};
    }

    // Compute kernel compile time args
    uint32_t in0_num_subblocks = (out_block_h / out_subblock_h);
    uint32_t in0_block_num_tiles = out_subblock_h * in0_block_w * in0_num_subblocks;
    uint32_t in0_subblock_num_tiles = out_subblock_h * in0_block_w;

    uint32_t in1_num_subblocks = (out_block_w / out_subblock_w);
    uint32_t in1_block_num_tiles = out_subblock_w * in0_block_w * in1_num_subblocks;
    uint32_t in1_per_core_w = out_subblock_w * in1_num_subblocks;

    uint32_t out_subblock_num_tiles = out_subblock_h * out_subblock_w;

    std::vector<uint32_t> compute_kernel_args = {
        in0_block_w,             // in0_block_w
        in0_num_subblocks,       // in0_num_subblocks
        in0_block_num_tiles,     // in0_block_num_tiles
        in0_subblock_num_tiles,  // in0_subblock_num_tiles

        in1_num_subblocks,    // in1_num_subblocks
        in1_block_num_tiles,  // in1_block_num_tiles
        in1_per_core_w,       // in1_per_core_w

        num_blocks,        // num_blocks
        out_num_blocks_x,  // out_num_blocks_x
        out_num_blocks_y,  // out_num_blocks_y

        out_subblock_h,                   // out_subblock_h
        out_subblock_w,                   // out_subblock_w
        out_subblock_num_tiles,           // out_subblock_num_tiles
        reuse_in0_in_CB ? in1_B : in0_B,  // batch
        out_block_tiles,                  // out_block_num_tiles

        untilize_out,  // untilize_out
        false,         // get_batch_from_reader
        in0_transpose_tile,
    };
    if (bias_tensor.has_value()) {
        compute_kernel_args.push_back(row_broadcast_bias ? 1u : 0u);
    }

    compute_kernel_desc.kernel_source =
        "ttnn/cpp/ttnn/operations/experimental/quasar/matmul/device/kernels/compute/"
        "bmm_large_block_zm_fused_bias_activation.cpp";
    compute_kernel_desc.source_type = KernelDescriptor::SourceType::FILE_PATH;
    compute_kernel_desc.core_ranges = all_cores;
    compute_kernel_desc.compile_time_args = compute_kernel_args;
    compute_kernel_desc.defines = map_to_defines(mm_kernel_defines);
    {
        KernelDescriptor::NamedCompileTimeArgs named_compile_args = {
            {"cb_in0", tt::CBIndex::c_0},
            {"cb_in1", tt::CBIndex::c_1},
            {"cb_bias", tt::CBIndex::c_3},
            {"cb_out", tt::CBIndex::c_4},
            {"cb_intermed0", tt::CBIndex::c_5},
            {"cb_in0_transposed", tt::CBIndex::c_10},
            {"bias_ntiles", in1_per_core_w},
        };
        if (fused_activation.has_value() && fused_activation.value().op_type != UnaryOpType::RELU) {
            using ttnn::operations::experimental::quasar::matmul::utilities::get_activation_params;
            const auto params = get_activation_params(fused_activation.value());
            named_compile_args.push_back({"activation_type", static_cast<uint32_t>(params.type)});
            named_compile_args.push_back({"activation_param0", params.param0});
            named_compile_args.push_back({"activation_param1", params.param1});
            named_compile_args.push_back({"activation_param2", params.param2});
        }
        compute_kernel_desc.named_compile_time_args = std::move(named_compile_args);
    }
    compute_kernel_desc.config = ComputeConfigDescriptor{
        .math_fidelity = math_fidelity, .fp32_dest_acc_en = fp32_dest_acc_en, .math_approx_mode = math_approx_mode};

    ////////////////////////////////////////////////////////////////////////////
    //                      Build CBDescriptors
    ////////////////////////////////////////////////////////////////////////////
    ProgramDescriptor desc;

    tt::tt_metal::TileDescriptor in0_tile_desc{in0_tile};
    tt::tt_metal::TileDescriptor in1_tile_desc{in1_tile};
    tt::tt_metal::TileDescriptor bias_tile_desc{bias_tile};
    tt::tt_metal::TileDescriptor output_tile_desc{output_tile};

    // CB 0: in0
    {
        CBDescriptor cb_desc;
        cb_desc.total_size = in0_CB_size;
        cb_desc.core_ranges = all_cores;
        cb_desc.format_descriptors.push_back(CBFormatDescriptor{
            .buffer_index = tt::CBIndex::c_0,
            .data_format = in0_data_format,
            .page_size = in0_aligned_tile_size,
            .tile = in0_tile_desc});
        if (in0_is_sharded && !extract_shard_sub_blocks) {
            cb_desc.tensor = &in0_tensor;
        }
        desc.cbs.push_back(std::move(cb_desc));
    }

    // CB 2: in0 sharded (only for extract_shard_sub_blocks)
    if (in0_is_sharded && extract_shard_sub_blocks) {
        CBDescriptor cb_desc;
        cb_desc.total_size = in2_CB_size;
        cb_desc.core_ranges = all_cores;
        cb_desc.format_descriptors.push_back(CBFormatDescriptor{
            .buffer_index = tt::CBIndex::c_2,
            .data_format = in0_data_format,
            .page_size = in0_single_tile_size,
            .tile = in0_tile_desc});
        cb_desc.tensor = &in0_tensor;
        desc.cbs.push_back(std::move(cb_desc));
    }

    // CB 1: in1
    {
        CBDescriptor cb_desc;
        cb_desc.total_size = in1_CB_size;
        cb_desc.core_ranges = all_cores;
        cb_desc.format_descriptors.push_back(CBFormatDescriptor{
            .buffer_index = tt::CBIndex::c_1,
            .data_format = in1_data_format,
            .page_size = in1_aligned_tile_size,
            .tile = in1_tile_desc});
        desc.cbs.push_back(std::move(cb_desc));
    }

    // CB 4 and CB 5: output and intermediate
    if (do_not_inplace_interm0_out_CB || (interm0_data_format != output_data_format) ||
        (untilize_out && (in1_num_subblocks > 1))) {
        // Separate output and intermediate CBs
        // output
        {
            CBDescriptor cb_desc;
            cb_desc.total_size = out_CB_size;
            cb_desc.core_ranges = all_cores;
            cb_desc.format_descriptors.push_back(CBFormatDescriptor{
                .buffer_index = tt::CBIndex::c_4,
                .data_format = output_data_format,
                .page_size = output_single_tile_size,
                .tile = output_tile_desc});
            if (output_is_sharded) {
                cb_desc.tensor = &out_tensor;
            }
            desc.cbs.push_back(std::move(cb_desc));
        }
        // interm0
        {
            CBDescriptor cb_desc;
            cb_desc.total_size = interm0_CB_size;
            cb_desc.core_ranges = CoreRangeSet({all_cores});
            cb_desc.format_descriptors.push_back(CBFormatDescriptor{
                .buffer_index = tt::CBIndex::c_5,
                .data_format = interm0_data_format,
                .page_size = interm0_single_tile_size,
                .tile = output_tile_desc});
            desc.cbs.push_back(std::move(cb_desc));
        }
    } else {
        // share buffer
        CBDescriptor cb_desc;
        cb_desc.total_size = out_CB_size;
        cb_desc.core_ranges = all_cores;
        cb_desc.format_descriptors.push_back(CBFormatDescriptor{
            .buffer_index = tt::CBIndex::c_4,
            .data_format = output_data_format,
            .page_size = output_single_tile_size,
            .tile = output_tile_desc});
        cb_desc.format_descriptors.push_back(CBFormatDescriptor{
            .buffer_index = tt::CBIndex::c_5,
            .data_format = interm0_data_format,
            .page_size = interm0_single_tile_size,
            .tile = output_tile_desc});
        if (output_is_sharded) {
            cb_desc.tensor = &out_tensor;
        }
        desc.cbs.push_back(std::move(cb_desc));
    }

    // CB for bias
    if (bias_tensor.has_value()) {
        CBDescriptor cb_desc;
        cb_desc.total_size = in3_CB_size;
        cb_desc.core_ranges = all_cores;
        cb_desc.format_descriptors.push_back(CBFormatDescriptor{
            .buffer_index = tt::CBIndex::c_3,
            .data_format = bias_data_format,
            .page_size = bias_aligned_tile_size,
            .tile = bias_tile_desc});
        desc.cbs.push_back(std::move(cb_desc));
    }

    // Intermediate CB read

    if (in0_transpose_tile) {
        CBDescriptor cb_desc;
        cb_desc.total_size = in0_CB_size;
        cb_desc.core_ranges = all_cores;
        cb_desc.format_descriptors.push_back(CBFormatDescriptor{
            .buffer_index = tt::CBIndex::c_10,
            .data_format = in0_data_format,
            .page_size = in0_aligned_tile_size,
            .tile = in0_tile_desc});
        desc.cbs.push_back(std::move(cb_desc));
    }

    ////////////////////////////////////////////////////////////////////////////
    //                      Semaphore Descriptors
    ////////////////////////////////////////////////////////////////////////////
    desc.semaphores.push_back(tt::tt_metal::SemaphoreDescriptor{
        .id = in1_mcast_sender_semaphore_id, .core_ranges = all_cores, .initial_value = INVALID});
    desc.semaphores.push_back(tt::tt_metal::SemaphoreDescriptor{
        .id = in1_mcast_receiver_semaphore_id, .core_ranges = all_cores, .initial_value = INVALID});

    ////////////////////////////////////////////////////////////////////////////
    //                      Runtime Args (per-core loop)
    ////////////////////////////////////////////////////////////////////////////
    // Parameters for last row, col, or block
    uint32_t last_per_core_M = M % per_core_M == 0 ? per_core_M : M % per_core_M;
    uint32_t last_out_block_h = last_per_core_M % out_block_h == 0 ? out_block_h : last_per_core_M % out_block_h;
    uint32_t last_out_num_blocks_h = ((last_per_core_M - 1) / out_block_h) + 1;
    uint32_t last_block_num_nonzero_subblocks_h = ((last_out_block_h - 1) / out_subblock_h) + 1;
    uint32_t last_subblock_of_last_block_h =
        last_out_block_h % out_subblock_h == 0 ? out_subblock_h : last_out_block_h % out_subblock_h;
    uint32_t last_block_padded_block_tiles_h_skip =
        (out_block_h / out_subblock_h - last_block_num_nonzero_subblocks_h) * (out_block_w * out_subblock_h);

    // W-dim padding parameters for the last block in X (ported from tt-metal PR #48923). Without these,
    // the receiver-writer emits full per_core_N-wide writes for the last X block even when N is not
    // divisible by per_core_N, sending pages past the tensor's logical extent -> OOB writes past the L1
    // allocation on the far banks (can manifest as a hang). The 2D factory already handles this.
    uint32_t last_per_core_N = N % per_core_N == 0 ? per_core_N : N % per_core_N;
    uint32_t last_out_block_w = last_per_core_N % out_block_w == 0 ? out_block_w : last_per_core_N % out_block_w;
    uint32_t last_block_num_nonzero_subblocks_w = ((last_out_block_w - 1) / out_subblock_w) + 1;
    uint32_t last_subblock_of_last_block_w =
        last_out_block_w % out_subblock_w == 0 ? out_subblock_w : last_out_block_w % out_subblock_w;
    uint32_t last_block_padded_subblock_tiles_addr_skip =
        output_single_tile_size * (out_subblock_w - last_subblock_of_last_block_w);
    uint32_t last_block_padded_block_tiles_w_skip =
        (out_subblock_w * out_subblock_h) * (out_block_w / out_subblock_w - last_block_num_nonzero_subblocks_w);

    CoreCoord start_core_noc = bottom_right_core_physical;
    CoreCoord end_core_noc = top_left_core_physical;
    // A multicast rectangle must be specified with start <= end. Two arch paths (see the in0 note above):
    //  * WH/BH: an in1 NOC_0 multicast runs high->low, so swap start/end (unchanged).
    //  * Quasar (single NOC, non-torus): force ascending via component-wise min/max regardless of NOC,
    //    else the reversed [max..min] rectangle hangs the sender on mcast acks. (#48552)
    if (device.arch() == tt::ARCH::QUASAR) {
        CoreCoord lo = {std::min(start_core_noc.x, end_core_noc.x), std::min(start_core_noc.y, end_core_noc.y)};
        CoreCoord hi = {std::max(start_core_noc.x, end_core_noc.x), std::max(start_core_noc.y, end_core_noc.y)};
        start_core_noc = lo;
        end_core_noc = hi;
    } else if (in1_noc == tt::tt_metal::NOC::NOC_0) {
        std::swap(start_core_noc, end_core_noc);
    }

    const auto& cores = corerange_to_cores(all_cores, std::nullopt, row_major);
    for (uint32_t i = 0; i < num_cores; ++i) {
        const auto& core = cores[i];
        uint32_t output_idx_x = i / num_blocks_y;
        uint32_t output_idx_y = i % num_blocks_y;

        // in0 sender and in1 sender
        if (core == start_core) {
            std::vector<std::variant<uint32_t, std::reference_wrapper<const MeshTensor>>> mm_in1_sender_writer_args = {
                // READER
                // in1 tensor args
                in1_tensor,
                (std::uint32_t)in1_tensor_start_tile_id_stride * output_idx_x,  // in1_tensor_start_tile_id
                // in1 mcast args
                (std::uint32_t)start_core_noc.x,  // in1_mcast_dest_noc_start_x
                (std::uint32_t)start_core_noc.y,  // in1_mcast_dest_noc_start_y
                (std::uint32_t)end_core_noc.x,    // in1_mcast_dest_noc_end_x
                (std::uint32_t)end_core_noc.y,    // in1_mcast_dest_noc_end_y

                // sparsity args
                (std::uint32_t)0,  // sparsity_addr

                // WRITER
                // out tensor args
                out_tensor,
                ((std::uint32_t)output_idx_x * per_core_N) +
                    (output_idx_y * per_core_M * N),  // out_tensor_start_tile_id

                // padding args (READER)
                (std::uint32_t)out_block_w,  // last_block_w
                // padding args (WRITER)
                (std::uint32_t)out_block_h / out_subblock_h,
                (std::uint32_t)out_subblock_h,
                (std::uint32_t)0,
                (std::uint32_t)out_block_w / out_subblock_w,
                (std::uint32_t)out_block_w / out_subblock_w,
                (std::uint32_t)out_subblock_w,
                (std::uint32_t)0,
                (std::uint32_t)0};

            if (bias_tensor.has_value()) {
                mm_in1_sender_writer_args.push_back(*bias_tensor);
                mm_in1_sender_writer_args.push_back(
                    (std::uint32_t)per_core_N * output_idx_x);  // in3_tensor_start_tile_id
            } else {
                mm_in1_sender_writer_args.push_back(0u);
                mm_in1_sender_writer_args.push_back(0u);
            }
            if (!output_is_sharded) {
                mm_in1_sender_writer_args.push_back(out_num_blocks_x);
            }

            {
                std::vector<std::variant<uint32_t, std::reference_wrapper<const MeshTensor>>> in1_sender_variant(
                    mm_in1_sender_writer_args.begin(), mm_in1_sender_writer_args.end());
                in1_sender_variant[0] = in1_tensor;
                in1_sender_variant[7] = out_tensor;
                if (bias_tensor.has_value()) {
                    in1_sender_variant[18] = *bias_tensor;
                }
                in1_sender_writer_kernel_desc.emplace_runtime_args(core, in1_sender_variant);
            }
        }
        // in0 sender and in1 receiver
        else {
            std::vector<std::variant<uint32_t, std::reference_wrapper<const MeshTensor>>> mm_in1_receiver_writer_args =
                {
                    // READER
                    // in1 mcast args
                    (std::uint32_t)top_left_core_physical.x,  // in1_mcast_sender_noc_x
                    (std::uint32_t)top_left_core_physical.y,  // in1_mcast_sender_noc_y

                    // WRITER
                    // out tensor args
                    out_tensor,  // out_tensor_addr
                    ((std::uint32_t)output_idx_x * per_core_N) +
                        (output_idx_y * per_core_M * N)  // out_tensor_start_tile_id
                };

            {
                // padding args (WRITER): H-dim tail depends on output_idx_y == num_blocks_y - 1;
                // W-dim tail depends on output_idx_x == num_blocks_x - 1. Independent (PR #48923).
                bool last_y = (output_idx_y == num_blocks_y - 1);
                bool last_x = (output_idx_x == num_blocks_x - 1);
                mm_in1_receiver_writer_args.push_back(out_block_h / out_subblock_h);
                mm_in1_receiver_writer_args.push_back(
                    last_y ? last_block_num_nonzero_subblocks_h : out_block_h / out_subblock_h);
                mm_in1_receiver_writer_args.push_back(last_y ? last_subblock_of_last_block_h : out_subblock_h);
                mm_in1_receiver_writer_args.push_back(last_y ? last_block_padded_block_tiles_h_skip : 0u);
                mm_in1_receiver_writer_args.push_back(out_block_w / out_subblock_w);
                mm_in1_receiver_writer_args.push_back(
                    last_x ? last_block_num_nonzero_subblocks_w : out_block_w / out_subblock_w);
                mm_in1_receiver_writer_args.push_back(last_x ? last_subblock_of_last_block_w : out_subblock_w);
                mm_in1_receiver_writer_args.push_back(last_x ? last_block_padded_subblock_tiles_addr_skip : 0u);
                mm_in1_receiver_writer_args.push_back(last_x ? last_block_padded_block_tiles_w_skip : 0u);
            }
            if (!output_is_sharded) {
                if (output_idx_y == num_blocks_y - 1) {
                    mm_in1_receiver_writer_args.push_back(last_out_num_blocks_h);
                    mm_in1_receiver_writer_args.push_back(out_num_blocks_x);
                } else {
                    mm_in1_receiver_writer_args.push_back(out_num_blocks_y);
                    mm_in1_receiver_writer_args.push_back(out_num_blocks_x);
                }
            }

            {
                std::vector<std::variant<uint32_t, std::reference_wrapper<const MeshTensor>>> in1_recv_variant(
                    mm_in1_receiver_writer_args.begin(), mm_in1_receiver_writer_args.end());
                in1_recv_variant[2] = out_tensor;
                in1_receiver_writer_kernel_desc.emplace_runtime_args(core, in1_recv_variant);
            }
        }
        std::vector<std::variant<uint32_t, std::reference_wrapper<const MeshTensor>>> mm_in0_sender_args = {
            // in0 tensor args
            in0_tensor,
            (std::uint32_t)in0_tensor_start_tile_id_stride * output_idx_y,  // in0_tensor_start_tile_id
            // in0 mcast args
            (std::uint32_t)0,  // in0_mcast_dest_noc_start_x
            (std::uint32_t)0,  // in0_mcast_dest_noc_start_y
            (std::uint32_t)0,  // in0_mcast_dest_noc_end_x
            (std::uint32_t)0,  // in0_mcast_dest_noc_end_y

            // padding args
            (std::uint32_t)per_core_M,  // last_block_h

            // sparsity args
            (std::uint32_t)0,  // sparsity_addr
        };
        {
            std::vector<std::variant<uint32_t, std::reference_wrapper<const MeshTensor>>> in0_sender_variant(
                mm_in0_sender_args.begin(), mm_in0_sender_args.end());
            in0_sender_variant[0] = in0_tensor;
            in0_sender_kernel_desc.emplace_runtime_args(core, in0_sender_variant);
        }
    }

    ////////////////////////////////////////////////////////////////////////////
    //                      Push kernels to descriptor
    ////////////////////////////////////////////////////////////////////////////
    desc.kernels.push_back(std::move(in0_sender_kernel_desc));
    desc.kernels.push_back(std::move(in1_sender_writer_kernel_desc));
    if (has_in1_receiver_writer_kernel) {
        desc.kernels.push_back(std::move(in1_receiver_writer_kernel_desc));
    }
    desc.kernels.push_back(std::move(compute_kernel_desc));

    return desc;
}

}  // namespace reuse_mcast_1d_optimized_helpers

MatmulMultiCoreReuseMcast1DProgramFactory::shared_variables_t matmul_multi_core_reuse_mcast_1d_optimized_(
    tt_metal::Program& program,
    const Tensor& a,
    const std::vector<Tensor>& b_tensors,
    const std::optional<const Tensor>& bias,
    const std::vector<Tensor>& output_tensors,
    bool bcast_batch,
    bool transpose_a,
    bool transpose_b,
    CoreCoord compute_with_storage_grid_size,
    DeviceComputeKernelConfig compute_kernel_config,
    ttnn::operations::compute_throttle_utils::ThrottleLevel throttle_level,
    uint32_t in0_block_w,
    uint32_t out_subblock_h,
    uint32_t out_subblock_w,
    uint32_t out_block_h,
    uint32_t out_block_w,
    uint32_t per_core_M,
    uint32_t per_core_N,
    bool fuse_batch,
    const std::optional<UnaryWithParam>& fused_activation,
    bool mcast_in0,
    bool gather_in0,
    const CoreRangeSet& hop_cores,
    bool untilize_out,
    std::optional<ttnn::experimental::ccl::MatmulFusedOpSignaler>& fused_op_signaler,
    const std::optional<const tt::tt_metal::experimental::GlobalCircularBuffer>& global_cb,
    uint32_t num_global_cb_receivers,
    const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id,
    uint32_t start_cb_index,
    std::optional<CoreRangeSet> restricted_cores) {
    const auto& b = b_tensors[0];
    const auto& output = output_tensors[0].mesh_tensor();

    TT_FATAL(output_tensors.size() == b_tensors.size(), "number of outputs must match number of inputs b");

    const auto& ashape =
        operations::experimental::quasar::matmul::utilities::get_matmul_tensor_padded_shape(a, transpose_a);
    const auto& bshape =
        operations::experimental::quasar::matmul::utilities::get_matmul_tensor_padded_shape(b, transpose_b);
    auto in0_tile = operations::experimental::quasar::matmul::utilities::get_matmul_tile(a, transpose_a);
    auto in1_tile = operations::experimental::quasar::matmul::utilities::get_matmul_tile(b, transpose_b);
    // cannot use the output tensor tile directly as that might be changed by user override
    auto output_tile = tt::tt_metal::Tile({in0_tile.get_height(), in1_tile.get_width()});

    // CB dataformats
    tt::DataFormat in0_data_format = tt_metal::datatype_to_dataformat_converter(a.dtype());  // in0
    const MeshTensor& in1_tensor = b.mesh_tensor();
    tt::DataFormat in1_data_format = tt_metal::datatype_to_dataformat_converter(in1_tensor.dtype());  // in1
    tt::DataFormat output_data_format = tt_metal::datatype_to_dataformat_converter(output.dtype());   // output

    ttsl::optional_reference<const MeshTensor> bias_mesh_tensor;
    tt::DataFormat bias_data_format = tt::DataFormat::Bfp8_b;  // bias; doesn't matter if bias=nullptr
    if (bias.has_value()) {
        const auto& c = bias.value();
        TT_FATAL(
            c.storage_type() == StorageType::DEVICE,
            "Bias tensor must be on device, got storage type: {}",
            c.storage_type());
        TT_FATAL(a.device() == c.device(), "Operands to matmul need to be on the same device!");

        bias_mesh_tensor = c.mesh_tensor();

        bias_data_format = tt_metal::datatype_to_dataformat_converter(c.dtype());
    }

    const tt_metal::distributed::MeshDevice& device = a.mesh_tensor().device();

    uint32_t in0_single_tile_size = in0_tile.get_tile_size(in0_data_format);
    uint32_t in1_single_tile_size = in1_tile.get_tile_size(in1_data_format);
    const MeshTensor& in0_tensor = a.mesh_tensor();
    TT_FATAL(
        in0_tensor.mesh_buffer().device_local_size() % in0_single_tile_size == 0,
        "Input A buffer size ({}) must be divisible by single tile size ({})",
        in0_tensor.mesh_buffer().device_local_size(),
        in0_single_tile_size);
    TT_FATAL(
        in1_tensor.mesh_buffer().device_local_size() % in1_single_tile_size == 0,
        "Input B buffer size ({}) must be divisible by single tile size ({})",
        in1_tensor.mesh_buffer().device_local_size(),
        in1_single_tile_size);

    TT_FATAL(
        ashape[-1] == bshape[-2],
        "Dimension K (A.shape[-1] and B.shape[-2]) must match for A and B in bmm_op");  // A.K == B.K
    TT_FATAL(
        ashape[-2] % in0_tile.get_height() == 0,
        "A.shape[-2] ({}) must be divisible by tile height ({})",
        ashape[-2],
        in0_tile.get_height());
    TT_FATAL(
        ashape[-1] % in0_tile.get_width() == 0,
        "A.shape[-1] ({}) must be divisible by tile width ({})",
        ashape[-1],
        in0_tile.get_width());
    TT_FATAL(
        bshape[-2] % in1_tile.get_height() == 0,
        "B.shape[-2] ({}) must be divisible by tile height ({})",
        bshape[-2],
        in1_tile.get_height());
    TT_FATAL(
        bshape[-1] % in1_tile.get_width() == 0,
        "B.shape[-1] ({}) must be divisible by tile width ({})",
        bshape[-1],
        in1_tile.get_width());

    auto [math_fidelity, math_approx_mode, fp32_dest_acc_en, packer_l1_acc, dst_full_sync_en] =
        get_compute_kernel_config_args(device.arch(), compute_kernel_config);

    ////////////////////////////////////////////////////////////////////////////
    //                      Matmul Parameters Setup
    ////////////////////////////////////////////////////////////////////////////
    // NOTE: Pads matmul input dims to 512 x 512 multiples (ie. multiples of 16*32 x 16*32)
    // NOTE: Maximum number of tiles in output is 120 * 16^2 = 30,720 (eg. [1, 1, 5120, 6144])
    const auto in0_B = fuse_batch ? 1 : get_batch_size(ashape);
    const auto in1_B = fuse_batch ? 1 : get_batch_size(bshape);
    const auto Mt = operations::experimental::quasar::matmul::utilities::get_M_dim(ashape, in0_tile, fuse_batch);
    const auto Kt = operations::experimental::quasar::matmul::utilities::get_K_dim(ashape, in0_tile);
    const auto Nt = operations::experimental::quasar::matmul::utilities::get_N_dim(bshape, in1_tile);

    TT_FATAL(Kt % in0_block_w == 0, "Kt ({}) must be divisible by in0_block_w ({})", Kt, in0_block_w);

    // This should allocate a DRAM buffer on the device
    uint32_t num_cores_x = compute_with_storage_grid_size.x;
    uint32_t num_cores_y = compute_with_storage_grid_size.y;
    uint32_t num_cores = num_cores_x * num_cores_y;

    // Calculate number of blocks along x and y; tensor dims are padded up to 512
    uint32_t num_blocks_y = ((Mt - 1) / per_core_M) + 1;
    uint32_t num_blocks_x = ((Nt - 1) / per_core_N) + 1;
    uint32_t num_blocks_total = num_blocks_y * num_blocks_x;

    // TODO: Max used grid can actually exceed mcast receiver grid if in0 is sharded
    // TODO: Move these validates to op validate and properly check for this
    TT_FATAL(
        num_blocks_total <= num_cores,
        "Number of blocks exceeds number of cores: {} blocks > {} cores",
        num_blocks_total,
        num_cores);

    if (!gather_in0) {
        TT_FATAL(hop_cores.empty(), "Hop cores are not supported for any mode besides gather_in0.");
    }

    ////////////////////////////////////////////////////////////////////////////
    //                      Grayskull Device Setup
    ////////////////////////////////////////////////////////////////////////////

    ////////////////////////////////////////////////////////////////////////////
    //                      Application Setup
    ////////////////////////////////////////////////////////////////////////////

    if (gather_in0) {
        TT_FATAL(
            !transpose_a,
            "Transpose A is ({}) not supported for gather_in0, please use a different program configuration",
            transpose_a);
        TT_FATAL(
            !transpose_b,
            "Transpose B is ({}) not supported for gather_in0, please use a different program configuration",
            transpose_b);
        std::vector<std::reference_wrapper<const tt::tt_metal::MeshTensor>> out_buffers;
        out_buffers.reserve(output_tensors.size());
        for (const auto& output_tensor : output_tensors) {
            out_buffers.push_back(output_tensor.mesh_tensor());
        }
        return reuse_mcast_1d_optimized_helpers::process_gather_in0_program_and_create_override_variables(
            program,
            a,
            b_tensors,
            device,
            math_fidelity,
            fp32_dest_acc_en,
            math_approx_mode,
            packer_l1_acc,
            dst_full_sync_en,
            compute_with_storage_grid_size,
            throttle_level,
            start_cb_index,
            in0_B,
            Mt,
            Nt,
            Kt,
            bcast_batch,
            in0_block_w,
            out_subblock_h,
            out_subblock_w,
            per_core_M,
            per_core_N,
            fused_activation,
            hop_cores,
            in0_tensor,
            in1_tensor,
            out_buffers,
            in0_tile,
            in1_tile,
            output_tile,
            in0_data_format,
            in1_data_format,
            output_data_format,
            untilize_out,
            global_cb,
            num_global_cb_receivers,
            sub_device_id,
            std::move(restricted_cores),
            fused_op_signaler);
    }
    TT_FATAL(start_cb_index == tt::CBIndex::c_0, "mcast does not support a non-zero start cb index");

    ////////////////////////////////////////////////////////////////////////////
    //                      Sub-device start core
    ////////////////////////////////////////////////////////////////////////////
    // The 1D mcast matmul only supports rectangular sub-device worker grids, because the in0/in1
    // multicast targets a single bounding-box rectangle and the per-core index math assumes a
    // contiguous row-major rectangle of width `compute_with_storage_grid_size.x`.
    CoreCoord sub_device_start_core = {0, 0};
    if (sub_device_id.has_value()) {
        auto sd_worker_cores =
            device.worker_cores(tt::tt_metal::HalProgrammableCoreType::TENSIX, sub_device_id.value());
        auto bbox = sd_worker_cores.bounding_box();
        TT_FATAL(
            sd_worker_cores.num_cores() == bbox.size(),
            "matmul_multicore_reuse_mcast_1d only supports rectangular sub-device worker grids. "
            "Got sub-device worker cores: {} (bounding box: {})",
            sd_worker_cores,
            bbox);
        TT_FATAL(
            bbox.start_coord.x + compute_with_storage_grid_size.x - 1 <= bbox.end_coord.x &&
                bbox.start_coord.y + compute_with_storage_grid_size.y - 1 <= bbox.end_coord.y,
            "matmul_multicore_reuse_mcast_1d compute_with_storage_grid_size {} anchored at sub-device start {} "
            "extends past the sub-device's worker bounding box {}",
            compute_with_storage_grid_size,
            bbox.start_coord,
            bbox);
        sub_device_start_core = bbox.start_coord;
    }

    if (mcast_in0) {
        return reuse_mcast_1d_optimized_helpers::process_mcast_in0_program_and_create_override_variables(
            program,
            a,
            device,
            math_fidelity,
            fp32_dest_acc_en,
            math_approx_mode,
            packer_l1_acc,
            compute_with_storage_grid_size,
            throttle_level,
            in0_B,
            Mt,
            Nt,
            Kt,
            bcast_batch,
            transpose_a,
            transpose_b,
            in0_block_w,
            out_subblock_h,
            out_subblock_w,
            out_block_h,
            out_block_w,
            per_core_M,
            per_core_N,
            fused_activation,
            in0_tensor,
            in1_tensor,
            bias_mesh_tensor,
            output,
            in0_tile,
            in1_tile,
            bias.has_value() ? bias->tensor_spec().tile() : output_tile,
            output_tile,
            in0_data_format,
            in1_data_format,
            bias_data_format,
            output_data_format,
            a.memory_config().is_sharded(),
            in1_tensor.memory_config().is_sharded(),
            bias.has_value() ? bias->memory_config().is_sharded() : false,
            output.memory_config().is_sharded(),
            untilize_out,
            fused_op_signaler,
            operations::experimental::quasar::matmul::utilities::fused_matmul_bias_row_broadcastable(bias),
            sub_device_start_core);
    }
    return reuse_mcast_1d_optimized_helpers::process_mcast_in1_program_and_create_override_variables(
        program,
        a,
        device,
        math_fidelity,
        fp32_dest_acc_en,
        math_approx_mode,
        packer_l1_acc,
        compute_with_storage_grid_size,
        throttle_level,
        in0_B,
        in1_B,
        Mt,
        Nt,
        Kt,
        bcast_batch,
        transpose_a,
        transpose_b,
        in0_block_w,
        out_subblock_h,
        out_subblock_w,
        out_block_h,
        out_block_w,
        per_core_M,
        per_core_N,
        fused_activation,
        in0_tensor,
        in1_tensor,
        bias_mesh_tensor,
        output,
        in0_tile,
        in1_tile,
        bias.has_value() ? bias->tensor_spec().tile() : output_tile,
        output_tile,
        in0_data_format,
        in1_data_format,
        bias_data_format,
        output_data_format,
        a.memory_config().is_sharded(),
        output.memory_config().is_sharded(),
        untilize_out,
        operations::experimental::quasar::matmul::utilities::fused_matmul_bias_row_broadcastable(bias),
        sub_device_start_core);
}

void MatmulMultiCoreReuseMcast1DProgramFactory::override_runtime_arguments(
    tt::tt_metal::Program& program,
    const shared_variables_t& shared_variables,
    const ttnn::prim::qsr::MatmulParams& operation_attributes,
    const ttnn::prim::qsr::MatmulInputs& tensor_args,
    std::vector<ttnn::Tensor>& tensor_return_value) {
    reuse_mcast_1d_optimized_helpers::override_program_parameters(
        shared_variables, operation_attributes.global_cb, program, tensor_args, tensor_return_value);
}

namespace {
namespace CMAKE_UNIQUE_NAMESPACE {

// ===========================================================================================
// Metal 2.0 (ProgramArtifacts) port of the resnet50 mcast_1d paths.
//
// These builders mirror reuse_mcast_1d_optimized_helpers::create_program_mcast_in{0,1}_descriptor
// (the active ProgramDescriptor path) but emit a ProgramSpec + ProgramRunArgs. The kernel sources
// point at the op-local _metal2 forks. global_cb (prefetch) and gather_in0 are NOT reachable here
// (gather_in0 is TT_FATAL-rejected in the entry; global_cb never enters this factory for resnet50).
//
// Resource-name constants are RO_-prefixed to avoid anonymous-namespace duplicate-symbol collisions
// under unity builds; the StrongType string *values* are the plain accessor names the kernels expect.
// ===========================================================================================

namespace m2 = tt::tt_metal;

namespace CMAKE_UNIQUE_NAMESPACE {
// Create a generation-agnostic data movement hardware config: Gen1 (WH/BH) takes the given
// processor & NOC; Gen2 (Quasar) uses the default config, optionally opting the kernel's DFBs
// out of implicit-sync credit accounting (disable_dfb_implicit_sync_for_all) — a Gen2-only concept
// ignored on Gen1.
m2::DataMovementHardwareConfig make_datamovement_hardware_config(
    tt::ARCH arch,
    tt::tt_metal::DataMovementProcessor processor,
    tt::tt_metal::NOC noc,
    bool disable_dfb_implicit_sync_for_all = false) {
    if (arch == tt::ARCH::QUASAR) {
        return m2::DataMovementHardwareConfig{
            .config_2xx =
                m2::DataMovementHardwareConfig::DataMovement2XXConfig{
                    .disable_dfb_implicit_sync_for_all = disable_dfb_implicit_sync_for_all,
                },
        };
    }
    return m2::DataMovementHardwareConfig{
        .config_1xx = m2::DataMovementHardwareConfig::DataMovement1XXConfig{.processor = processor, .noc = noc},
    };
}
}  // namespace CMAKE_UNIQUE_NAMESPACE

const m2::DFBSpecName RO_IN0_DFB{"cb_in0"};
const m2::DFBSpecName RO_IN1_DFB{"cb_in1"};
const m2::DFBSpecName RO_BIAS_DFB{"cb_bias"};
const m2::DFBSpecName RO_OUT_DFB{"cb_out"};
const m2::DFBSpecName RO_INTERM0_DFB{"cb_intermed0"};
const m2::DFBSpecName RO_SPARSITY_DFB{"cb_sparsity"};
// The in0 sender and in1 sender writer both reference dfb::cb_sparsity (inert scratch:
// batchB == 0 for these non-sparse forks, so it is never actually filled/read), and they
// run on overlapping cores. A single shared DFB self-looped on both kernels would put two
// producers on the overlap cores (per-node census violation), so give each kernel its own
// sparsity scratch DFB (each a single-kernel PRODUCER+CONSUMER self-loop).
const m2::DFBSpecName RO_SPARSITY_IN1_DFB{"cb_sparsity_in1"};
const m2::DFBSpecName RO_IN0_TRANSPOSE_DFB{"cb_in0_transposed"};

const m2::TensorParamName RO_IN0_TENSOR{"in0"};
const m2::TensorParamName RO_IN1_TENSOR{"in1"};
const m2::TensorParamName RO_OUT_TENSOR{"out"};
const m2::TensorParamName RO_BIAS_TENSOR{"bias"};

const m2::SemaphoreSpecName RO_IN0_SENDER_SEM{"in0_sender"};
const m2::SemaphoreSpecName RO_IN0_RECEIVER_SEM{"in0_receiver"};
const m2::SemaphoreSpecName RO_IN1_SENDER_SEM{"in1_sender"};
const m2::SemaphoreSpecName RO_IN1_RECEIVER_SEM{"in1_receiver"};

const m2::KernelSpecName RO_IN0_SENDER_KERNEL{"in0_sender"};
const m2::KernelSpecName RO_IN0_NO_WORK_IN_RECV_KERNEL{"in0_no_work_in_recv"};
const m2::KernelSpecName RO_IN0_NO_WORK_NOT_IN_RECV_KERNEL{"in0_no_work_not_in_recv"};
const m2::KernelSpecName RO_IN0_RECEIVER_KERNEL{"in0_receiver"};
const m2::KernelSpecName RO_IN1_SENDER_WRITER_KERNEL{"in1_sender_writer"};
const m2::KernelSpecName RO_IN1_RECEIVER_WRITER_KERNEL{"in1_receiver_writer"};
const m2::KernelSpecName RO_COMPUTE_KERNEL{"compute"};
// Noop-pad kernels: placed on the multicast bounding-box cores that have no matmul work ("phantom"
// cores on a ragged grid) so every core the in1/bias multicast rectangle touches is program-owned.
const m2::KernelSpecName RO_NOOP_BRISC_KERNEL{"noop_brisc"};
const m2::KernelSpecName RO_NOOP_NCRISC_KERNEL{"noop_ncrisc"};
const m2::KernelSpecName RO_NOOP_COMPUTE_KERNEL{"noop_compute"};

constexpr const char* IN0_SENDER_PADDING_KERNEL_PATH =
    "ttnn/cpp/ttnn/operations/experimental/quasar/matmul/device/kernels/dataflow/"
    "reader_bmm_tile_layout_in0_sender_padding_metal2.cpp";
constexpr const char* IN0_SENDER_BLOCK_SHARDED_KERNEL_PATH =
    "ttnn/cpp/ttnn/operations/experimental/quasar/matmul/device/kernels/dataflow/"
    "reader_bmm_tile_layout_in0_sender_receiver_padding_block_sharded_metal2.cpp";
constexpr const char* IN0_RECEIVER_KERNEL_PATH =
    "ttnn/cpp/ttnn/operations/experimental/quasar/matmul/device/kernels/dataflow/"
    "reader_bmm_tile_layout_in0_receiver_metal2.cpp";
constexpr const char* IN1_SENDER_WRITER_KERNEL_PATH =
    "ttnn/cpp/ttnn/operations/experimental/quasar/matmul/device/kernels/dataflow/"
    "reader_bmm_tile_layout_in1_sender_writer_padding_metal2.cpp";
constexpr const char* IN1_RECEIVER_WRITER_KERNEL_PATH =
    "ttnn/cpp/ttnn/operations/experimental/quasar/matmul/device/kernels/dataflow/"
    "reader_bmm_tile_layout_in1_receiver_writer_padding_metal2.cpp";
constexpr const char* COMPUTE_KERNEL_PATH =
    "ttnn/cpp/ttnn/operations/experimental/quasar/matmul/device/kernels/compute/"
    "bmm_large_block_zm_fused_bias_activation_metal2.cpp";
// No-op kernels for the matmul's idle ("noop") cores, co-located with this op (the old
// tt_metal/kernels/{dataflow,compute}/blank.cpp were moved to tests/ by #44980 and are not shipped).
constexpr const char* NOOP_DM_KERNEL_PATH =
    "ttnn/cpp/ttnn/operations/experimental/quasar/matmul/device/kernels/dataflow/blank.cpp";
constexpr const char* NOOP_COMPUTE_KERNEL_PATH =
    "ttnn/cpp/ttnn/operations/experimental/quasar/matmul/device/kernels/compute/blank.cpp";

// std::map<string,string> defines -> Metal 2.0 Defines (Table<string,string>).
m2::KernelSpec::CompilerOptions::Defines to_m2_defines(const std::map<std::string, std::string>& m) {
    m2::KernelSpec::CompilerOptions::Defines result;
    for (const auto& [k, v] : m) {
        result.insert({k, v});
    }
    return result;
}

// Build the compute KernelSpec (shared by in0 / in1 mcast). Mirrors reuse_optimized: per-group block
// count is the compute "batch" CTA, in0_transpose handled via the IN0_TRANSPOSE_TILE_PATH define +
// the self-loop transposed DFB bindings (NOT a CTA).
m2::KernelSpec make_compute_kernel(
    uint32_t in0_block_w,
    uint32_t in0_num_subblocks,
    uint32_t in0_block_num_tiles,
    uint32_t in0_subblock_num_tiles,
    uint32_t in1_num_subblocks,
    uint32_t in1_block_num_tiles,
    uint32_t in1_per_core_w,
    uint32_t num_blocks,
    uint32_t out_num_blocks_x,
    uint32_t out_num_blocks_y,
    uint32_t out_subblock_h,
    uint32_t out_subblock_w,
    uint32_t out_subblock_num_tiles,
    uint32_t batch,
    uint32_t out_block_tiles,
    bool untilize_out,
    bool in0_transpose_tile,
    bool has_bias,
    uint32_t bias_ntiles,
    bool row_broadcast_bias,
    const std::map<std::string, std::string>& mm_kernel_defines,
    const m2::ComputeHardwareConfig& compute_hw_config) {
    std::vector<m2::DFBBinding> dfb_bindings = {
        m2::DFBBinding{
            .dfb_spec_name = RO_IN0_DFB, .accessor_name = "cb_in0", .endpoint_type = m2::DFBEndpointType::CONSUMER},
        m2::DFBBinding{
            .dfb_spec_name = RO_IN1_DFB, .accessor_name = "cb_in1", .endpoint_type = m2::DFBEndpointType::CONSUMER},
        m2::DFBBinding{
            .dfb_spec_name = RO_OUT_DFB, .accessor_name = "cb_out", .endpoint_type = m2::DFBEndpointType::PRODUCER},
        m2::DFBBinding{
            .dfb_spec_name = RO_INTERM0_DFB,
            .accessor_name = "cb_intermed0",
            .endpoint_type = m2::DFBEndpointType::PRODUCER},
        m2::DFBBinding{
            .dfb_spec_name = RO_INTERM0_DFB,
            .accessor_name = "cb_intermed0",
            .endpoint_type = m2::DFBEndpointType::CONSUMER},
    };
    if (has_bias) {
        dfb_bindings.push_back(m2::DFBBinding{
            .dfb_spec_name = RO_BIAS_DFB, .accessor_name = "cb_bias", .endpoint_type = m2::DFBEndpointType::CONSUMER});
    }
    if (in0_transpose_tile) {
        // The compute kernel both produces (transposes into) and consumes the transposed in0 DFB.
        dfb_bindings.push_back(m2::DFBBinding{
            .dfb_spec_name = RO_IN0_TRANSPOSE_DFB,
            .accessor_name = "cb_in0_transposed",
            .endpoint_type = m2::DFBEndpointType::PRODUCER});
        dfb_bindings.push_back(m2::DFBBinding{
            .dfb_spec_name = RO_IN0_TRANSPOSE_DFB,
            .accessor_name = "cb_in0_transposed",
            .endpoint_type = m2::DFBEndpointType::CONSUMER});
    }

    m2::KernelSpec::CompileTimeArgs cta = {
        {"in0_block_w", in0_block_w},
        {"in0_num_subblocks", in0_num_subblocks},
        {"in0_block_num_tiles", in0_block_num_tiles},
        {"in0_subblock_num_tiles", in0_subblock_num_tiles},
        {"in1_num_subblocks", in1_num_subblocks},
        {"in1_block_num_tiles", in1_block_num_tiles},
        {"in1_block_w", in1_per_core_w},
        {"num_blocks_inner_dim", num_blocks},
        {"num_blocks_w_dim", out_num_blocks_x},
        {"num_blocks_h_dim", out_num_blocks_y},
        {"out_subblock_h", out_subblock_h},
        {"out_subblock_w", out_subblock_w},
        {"out_subblock_num_tiles", out_subblock_num_tiles},
        {"batch", batch},
        {"out_block_num_tiles", out_block_tiles},
        {"untilize_out", (uint32_t)untilize_out},
        {"get_batch_from_reader", 0u},
        {"bias_ntiles", bias_ntiles},
    };
    if (has_bias) {
        cta.insert({"row_broadcast_bias", row_broadcast_bias ? 1u : 0u});
    }

    // The matmul compute reads every input it consumes (in0, in1, bias, transposed in0) through SrcA/SrcB.
    // With 32-bit Dest, Metal 2.0 needs an explicit unpack mode for each Float32 one, so state UnpackToSrc
    // (the TT-1.x default) for all of them. emplace keeps the existing intermed0 entry.
    auto hw_config = compute_hw_config;
    for (const auto& binding : dfb_bindings) {
        if (binding.endpoint_type == m2::DFBEndpointType::CONSUMER) {
            hw_config.unpack_modes.emplace(binding.dfb_spec_name, m2::UnpackMode::UnpackToSrc);
        }
    }

    return m2::KernelSpec{
        .unique_id = RO_COMPUTE_KERNEL,
        .source = std::filesystem::path(COMPUTE_KERNEL_PATH),
        .compiler_options = {.defines = to_m2_defines(mm_kernel_defines)},
        .dfb_bindings = std::move(dfb_bindings),
        .compile_time_args = std::move(cta),
        .hw_config = std::move(hw_config),
    };
}

// ---------------------------------------------------------------------------------------------------
// mcast_in0 (ProgramArtifacts). Mirrors create_program_mcast_in0_descriptor.
// ---------------------------------------------------------------------------------------------------
ttnn::device_operation::ProgramArtifacts create_program_mcast_in0_artifacts(
    const ttnn::Tensor& a,
    const tt_metal::distributed::MeshDevice& device,
    tt::tt_metal::MathFidelity math_fidelity,
    bool fp32_dest_acc_en,
    bool math_approx_mode,
    bool packer_l1_acc,
    CoreCoord compute_with_storage_grid_size,
    ttnn::operations::compute_throttle_utils::ThrottleLevel throttle_level,
    uint32_t in0_B,
    uint32_t in1_B,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    bool bcast_batch,
    bool transpose_a,
    bool transpose_b,
    uint32_t in0_block_w,
    uint32_t out_subblock_h,
    uint32_t out_subblock_w,
    uint32_t out_block_h,
    uint32_t out_block_w,
    uint32_t per_core_M,
    uint32_t per_core_N,
    std::optional<UnaryWithParam> fused_activation,
    const MeshTensor& in0_tensor,
    const MeshTensor& in1_tensor,
    ttsl::optional_reference<const MeshTensor> bias_tensor,
    const MeshTensor& out_tensor,
    const tt::tt_metal::Tile& in0_tile,
    const tt::tt_metal::Tile& in1_tile,
    const tt::tt_metal::Tile& bias_tile,
    const tt::tt_metal::Tile& output_tile,
    tt::DataFormat in0_data_format,
    tt::DataFormat in1_data_format,
    tt::DataFormat bias_data_format,
    tt::DataFormat output_data_format,
    bool in0_is_sharded,
    bool in1_is_sharded,
    bool bias_is_sharded,
    bool output_is_sharded,
    bool untilize_out,
    bool row_broadcast_bias,
    CoreCoord sub_device_start_core) {
    using tt::tt_metal::num_cores_to_corerangeset_in_subcoregrids;

    bool in0_transpose_tile = in0_tile.get_transpose_of_faces() && in0_tile.get_transpose_within_face();
    bool in1_transpose_tile = in1_tile.get_transpose_of_faces() && in1_tile.get_transpose_within_face();

    // gather_in0 / fused-op are not reachable here (resnet50). Keep the fuse_op flag wired but false.
    const bool fuse_op = false;

    uint32_t num_blocks = K / in0_block_w;
    bool packer_l1_acc_en = packer_l1_acc && num_blocks > 1;

    tt::DataFormat interm0_data_format = operations::experimental::quasar::matmul::utilities::get_interm_data_format(
        packer_l1_acc_en, fp32_dest_acc_en, output_data_format);

    uint32_t in0_single_tile_size = in0_tile.get_tile_size(in0_data_format);
    uint32_t in1_single_tile_size = in1_tile.get_tile_size(in1_data_format);
    uint32_t bias_single_tile_size = bias_tile.get_tile_size(bias_data_format);

    // Interleaved tiles are laid out in L1 at the NOC-aligned DRAM page stride (see get_interleaved_tile_stride);
    // tensor-backed sharded operands keep their natural stride.
    const uint32_t in0_aligned_tile_size =
        in0_is_sharded ? in0_single_tile_size
                       : operations::experimental::quasar::matmul::utilities::get_interleaved_tile_stride(
                             device, in0_single_tile_size);
    const uint32_t in1_aligned_tile_size =
        in1_is_sharded ? in1_single_tile_size
                       : operations::experimental::quasar::matmul::utilities::get_interleaved_tile_stride(
                             device, in1_single_tile_size);
    uint32_t output_single_tile_size = output_tile.get_tile_size(output_data_format);
    uint32_t interm0_single_tile_size = output_tile.get_tile_size(interm0_data_format);

    // A sharded output can share its region with the partials only when the core computes a single output
    // block: spill and reload advance the region's pointers by one block, which only wraps back to the start
    // when the region holds exactly one block (#58046).
    bool do_not_inplace_interm0_out_CB = output_is_sharded && (per_core_M != out_block_h || per_core_N != out_block_w);

    uint32_t in0_block_h = out_block_h;
    uint32_t in1_block_w = out_block_w;
    uint32_t in0_num_blocks_y = per_core_M / out_block_h;
    uint32_t in1_num_blocks_x = per_core_N / out_block_w;
    uint32_t out_num_blocks_x = in1_num_blocks_x;
    uint32_t out_num_blocks_y = in0_num_blocks_y;

    uint32_t in0_block_tiles = in0_block_h * in0_block_w;
    uint32_t in0_CB_tiles = in0_block_tiles;
    if (in0_B * num_blocks > 1) {
        in0_CB_tiles *= operations::experimental::quasar::matmul::utilities::MCAST_INPUT_BUFFERING_DEPTH;
    }

    uint32_t in2_block_tiles = 0;
    uint32_t in0_shard_width_in_tiles = 0;
    uint32_t in0_shard_height_in_tiles = 0;
    if (in0_is_sharded) {
        in0_shard_width_in_tiles = in0_tensor.shard_spec()->shape[1] / in0_tile.get_width();
        in0_shard_height_in_tiles = in0_tensor.shard_spec()->shape[0] / in0_tile.get_height();
        in2_block_tiles = per_core_M * in0_shard_width_in_tiles;
    }
    [[maybe_unused]] uint32_t in2_CB_tiles = in2_block_tiles;

    uint32_t in1_block_tiles = out_block_w * in0_block_w;
    uint32_t in1_CB_tiles = in1_block_tiles;
    if (in1_B * num_blocks > 1) {
        in1_CB_tiles *= operations::experimental::quasar::matmul::utilities::MCAST_INPUT_BUFFERING_DEPTH;
    }
    if (in1_is_sharded) {
        uint32_t in1_shard_height_in_tiles = in1_tensor.shard_spec()->shape[0] / in1_tile.get_height();
        in1_CB_tiles = per_core_N * in1_shard_height_in_tiles;
    }

    uint32_t out_block_tiles = out_block_h * out_block_w;
    uint32_t out_shard_tiles = per_core_M * per_core_N;
    uint32_t out_CB_tiles = out_block_tiles;
    if (output_is_sharded) {
        out_CB_tiles = out_shard_tiles;
    }
    uint32_t interm0_CB_tiles = out_block_tiles;

    uint32_t in3_block_tiles = out_block_w;
    uint32_t in3_CB_tiles = in3_block_tiles;

    CoreCoord start_core = sub_device_start_core;
    uint32_t start_core_x = start_core.x;
    uint32_t start_core_y = start_core.y;
    uint32_t num_cores_c = compute_with_storage_grid_size.x;

    CoreRangeSet matmul_core_rect(CoreRange(
        start_core,
        CoreCoord(
            start_core_x + compute_with_storage_grid_size.x - 1, start_core_y + compute_with_storage_grid_size.y - 1)));

    uint32_t num_blocks_y = ((M - 1) / per_core_M) + 1;
    uint32_t num_blocks_x = ((N - 1) / per_core_N) + 1;
    uint32_t num_blocks_total = num_blocks_y * num_blocks_x;
    uint32_t num_cores_with_work = num_blocks_total;

    TT_FATAL(
        num_blocks_y == 1,
        "matmul_multicore_reuse_mcast_1d requires num_blocks_y == 1 (M <= per_core_M) for mcast_in0. "
        "Got M={}, per_core_M={}, num_blocks_y={}.",
        M,
        per_core_M,
        num_blocks_y);

    uint32_t in0_sender_num_cores = in0_is_sharded ? a.shard_spec().value().grid.num_cores() : 1;
    uint32_t num_cores = in0_is_sharded ? std::max(num_cores_with_work, in0_sender_num_cores) : num_cores_with_work;

    constexpr bool row_major = true;
    CoreRangeSet all_cores =
        num_cores_to_corerangeset_in_subcoregrids(start_core, num_cores, matmul_core_rect, row_major);

    CoreRangeSet in0_mcast_sender_cores =
        num_cores_to_corerangeset_in_subcoregrids(start_core, in0_sender_num_cores, matmul_core_rect, row_major);
    CoreCoord in0_mcast_sender_cores_grid = in0_mcast_sender_cores.bounding_box().grid_size();

    CoreRangeSet all_cores_with_work =
        num_cores_to_corerangeset_in_subcoregrids(start_core, num_cores_with_work, matmul_core_rect, row_major);
    CoreRange in0_mcast_receiver_cores_bounding_box = all_cores_with_work.bounding_box();
    uint32_t in0_mcast_receiver_num_cores = in0_mcast_receiver_cores_bounding_box.size();
    uint32_t in0_mcast_receiver_num_dests = std::min(in0_mcast_receiver_num_cores, num_cores);

    CoreRangeSet in0_mcast_cores_with_work_and_in_receiver_grid;
    CoreRangeSet in0_mcast_cores_without_work_and_in_receiver_grid;
    CoreRangeSet in0_mcast_cores_without_work_and_not_in_receiver_grid;
    CoreRangeSet in0_mcast_receivers;
    std::vector<uint32_t> in0_mcast_noc_x;
    std::vector<uint32_t> in0_mcast_noc_y;
    if (in0_is_sharded) {
        in0_mcast_cores_with_work_and_in_receiver_grid = all_cores_with_work;

        if (in0_mcast_receiver_num_dests > num_cores_with_work) {
            const uint32_t in0_mcast_cores_without_work_and_in_receiver_grid_num_cores =
                in0_mcast_receiver_num_dests - num_cores_with_work;
            uint32_t core_idx_x = num_cores_with_work % num_cores_c;
            uint32_t core_idx_y = num_cores_with_work / num_cores_c;
            CoreCoord nw_start_core = {(std::size_t)start_core_x + core_idx_x, (std::size_t)start_core_y + core_idx_y};
            in0_mcast_cores_without_work_and_in_receiver_grid = num_cores_to_corerangeset_in_subcoregrids(
                nw_start_core,
                in0_mcast_cores_without_work_and_in_receiver_grid_num_cores,
                matmul_core_rect,
                row_major);
        }

        if (in0_sender_num_cores > in0_mcast_receiver_num_dests) {
            const uint32_t in0_mcast_cores_without_work_and_not_in_receiver_grid_num_cores =
                in0_sender_num_cores - in0_mcast_receiver_num_dests;
            uint32_t core_idx_x = in0_mcast_receiver_num_dests % num_cores_c;
            uint32_t core_idx_y = in0_mcast_receiver_num_dests / num_cores_c;
            CoreCoord nw_start_core = {(std::size_t)start_core_x + core_idx_x, (std::size_t)start_core_y + core_idx_y};
            in0_mcast_cores_without_work_and_not_in_receiver_grid = num_cores_to_corerangeset_in_subcoregrids(
                nw_start_core,
                in0_mcast_cores_without_work_and_not_in_receiver_grid_num_cores,
                matmul_core_rect,
                row_major);
        }

        in0_mcast_noc_x.reserve(in0_mcast_sender_cores_grid.x);
        in0_mcast_noc_y.reserve(in0_mcast_sender_cores_grid.y);
        for (uint32_t core_idx_x = 0; core_idx_x < in0_mcast_sender_cores_grid.x; ++core_idx_x) {
            in0_mcast_noc_x.push_back(
                device.worker_core_from_logical_core({start_core_x + core_idx_x, start_core_y}).x);
        }
        for (uint32_t core_idx_y = 0; core_idx_y < in0_mcast_sender_cores_grid.y; ++core_idx_y) {
            in0_mcast_noc_y.push_back(
                device.worker_core_from_logical_core({start_core_x, start_core_y + core_idx_y}).y);
        }
    } else {
        in0_mcast_cores_with_work_and_in_receiver_grid = CoreRangeSet({CoreRange(start_core, start_core)});
        if (in0_mcast_receiver_num_cores > 1) {
            auto receiver_start_core = compute_with_storage_grid_size.x > 1 ? CoreCoord{start_core.x + 1, start_core.y}
                                                                            : CoreCoord{start_core.x, start_core.y + 1};
            in0_mcast_receivers = num_cores_to_corerangeset_in_subcoregrids(
                receiver_start_core, num_cores - 1, matmul_core_rect, row_major);
        }
    }

    CoreCoord top_left_core = in0_mcast_receiver_cores_bounding_box.start_coord;
    CoreCoord bottom_right_core = in0_mcast_receiver_cores_bounding_box.end_coord;
    auto top_left_core_physical = device.worker_core_from_logical_core(top_left_core);
    auto bottom_right_core_physical = device.worker_core_from_logical_core(bottom_right_core);

    uint32_t in0_num_subblocks = (out_block_h / out_subblock_h);
    uint32_t in0_block_num_tiles = out_subblock_h * in0_block_w * in0_num_subblocks;
    const auto& a_shape_logical =
        operations::experimental::quasar::matmul::utilities::get_matmul_tensor_logical_shape(a, transpose_a);
    const auto in0_last_ktile_w = transpose_a ? 0 : a_shape_logical[-1] % in0_tile.get_width();
    const auto in0_last_ktile_h = transpose_a ? a_shape_logical[-1] % in0_tile.get_width() : 0;
    TT_FATAL(
        in0_last_ktile_w == 0 || in0_last_ktile_h == 0,
        "At most one of in0_last_ktile_w ({}) and in0_last_ktile_h ({}) can be non-zero",
        in0_last_ktile_w,
        in0_last_ktile_h);

    const auto& a_padded_shape =
        operations::experimental::quasar::matmul::utilities::get_matmul_tensor_padded_shape(a, transpose_a);
    const uint32_t M_per_batch = a_padded_shape[-2] / in0_tile.get_height();
    const auto [in0_tensor_stride_w, in0_tensor_stride_h] =
        operations::experimental::quasar::matmul::utilities::get_in0_transpose_strides(M, M_per_batch, transpose_a, K);
    const auto in0_tensor_next_block_stride = in0_block_w * in0_tensor_stride_w;
    const auto in0_tensor_next_h_dim_block_stride = in0_block_h * in0_tensor_stride_h;
    const auto in0_tensor_start_tile_id_stride = per_core_M * in0_tensor_stride_h;

    const auto in1_tensor_stride_w = transpose_b ? K : 1;
    const auto in1_tensor_stride_h = transpose_b ? 1 : N;
    const auto in1_tensor_next_block_stride = in0_block_w * in1_tensor_stride_h;
    const auto in1_tensor_next_w_dim_block_stride = in1_block_w * in1_tensor_stride_w;
    const auto in1_tensor_start_tile_id_stride = per_core_N * in1_tensor_stride_w;

    uint32_t in0_subblock_num_tiles = out_subblock_h * in0_block_w;
    uint32_t in1_num_subblocks = (out_block_w / out_subblock_w);
    uint32_t in1_block_num_tiles = out_subblock_w * in0_block_w * in1_num_subblocks;
    uint32_t in1_per_core_w = out_subblock_w * in1_num_subblocks;
    uint32_t out_subblock_num_tiles = out_subblock_h * out_subblock_w;

    // ---- Defines ----
    std::map<std::string, std::string> mm_kernel_defines;
    std::map<std::string, std::string> mm_kernel_in0_sender_defines;
    std::map<std::string, std::string> mm_kernel_in1_sender_writer_defines;
    if (bias_tensor.has_value()) {
        mm_kernel_defines["FUSE_BIAS"] = "1";
        mm_kernel_in1_sender_writer_defines["FUSE_BIAS"] = "1";
    }
    if (fused_activation.has_value()) {
        TT_FATAL(
            fused_activation.value().op_type == UnaryOpType::RELU,
            "Quasar 1D matmul fused activation only supports RELU (packer); packer-thread SFPU "
            "activations (SFPU_ACTIVATION) are not supported.");
        mm_kernel_defines["PACK_RELU"] = "1";
    }
    if (packer_l1_acc_en) {
        mm_kernel_defines["PACKER_L1_ACC"] = "1";
    }
    if (fp32_dest_acc_en) {
        mm_kernel_defines["FP32_DEST_ACC_EN"] = "1";
    }
    if (in1_transpose_tile) {
        mm_kernel_defines["IN1_TRANSPOSE_TILE"] = "1";
    }
    if (in0_transpose_tile) {
        mm_kernel_defines["IN0_TRANSPOSE_TILE_PATH"] = "1";
    }
    ttnn::operations::compute_throttle_utils::add_stagger_defines_if_needed(
        device.arch(), num_cores, mm_kernel_defines);
    ttnn::operations::compute_throttle_utils::throttle_mm_perf(
        device.arch(), num_cores, mm_kernel_defines, throttle_level);

    if (in0_is_sharded) {
        mm_kernel_in0_sender_defines["IN0_SHARDED"] = "1";
    }
    if (in1_is_sharded) {
        mm_kernel_in1_sender_writer_defines["IN1_SHARDED"] = "1";
    }
    if (bias_is_sharded) {
        mm_kernel_in1_sender_writer_defines["BIAS_SHARDED"] = "1";
    }
    if (output_is_sharded) {
        // The in1 writer pops batch * out_shard_tiles tiles in one wait_front/pop_front call, which takes a uint16_t.
        TT_FATAL(
            in0_B * out_shard_tiles <= std::numeric_limits<uint16_t>::max(),
            "matmul_multicore_reuse_mcast_1d: a sharded output of {} tiles per core exceeds the maximum of {} "
            "supported by this program factory",
            in0_B * out_shard_tiles,
            std::numeric_limits<uint16_t>::max());
        mm_kernel_in1_sender_writer_defines["OUT_SHARDED"] = "1";
    }
    if (in0_mcast_receiver_num_cores == 1) {
        mm_kernel_in0_sender_defines["SKIP_MCAST"] = "1";
    }
    mm_kernel_in1_sender_writer_defines["SKIP_MCAST"] = "1";

    // ---- Tensor parameters (replace buffer-address RTAs + TensorAccessorArgs) ----
    m2::Group<m2::TensorParameter> tensor_parameters = {
        m2::TensorParameter{.unique_id = RO_IN0_TENSOR, .spec = in0_tensor.tensor_spec()},
        m2::TensorParameter{.unique_id = RO_IN1_TENSOR, .spec = in1_tensor.tensor_spec()},
        m2::TensorParameter{.unique_id = RO_OUT_TENSOR, .spec = out_tensor.tensor_spec()},
    };
    if (bias_tensor.has_value()) {
        tensor_parameters.push_back(
            m2::TensorParameter{.unique_id = RO_BIAS_TENSOR, .spec = bias_tensor->tensor_spec()});
    }

    // ---- Dataflow buffers ----
    m2::Group<m2::DataflowBufferSpec> dataflow_buffers;
    {
        m2::DataflowBufferSpec in0_dfb{
            .unique_id = RO_IN0_DFB,
            .entry_size = in0_aligned_tile_size,
            .num_entries = in0_CB_tiles,
            .data_format_metadata = in0_data_format,
            .tile_format_metadata = in0_tile,
        };
        dataflow_buffers.push_back(std::move(in0_dfb));
    }
    // Sparsity scratch DFBs are a single-kernel DMA-landing self-loop (PRODUCER+CONSUMER on one DM
    // kernel), rejected by the Metal 2.0 DM-kernel self-loop validator. This factory never enables
    // sparsity (batchB hardcoded 0; sparse matmul runs through ttnn.sparse_matmul), so the sparsity DFBs/
    // bindings, the sparsity TensorParameter, and the kernels' SPARSITY-gated cb_sparsity / tensor::sparsity
    // usage are absent. To enable sparsity here, flip sparsity_enabled, define
    // SPARSITY on the senders, declare a sparsity TensorParameter bound to the real sparsity tensor
    // (never an alias of an io tensor: the mesh adapter resolves each binding to its own tensor slot),
    // and replace the self-loop with a scratchpad/LocalTensorAccessor.
    const bool sparsity_enabled = false;
    if (sparsity_enabled) {
        dataflow_buffers.push_back(m2::DataflowBufferSpec{
            .unique_id = RO_SPARSITY_DFB,
            .entry_size = in0_single_tile_size,
            .num_entries = 1,
            .data_format_metadata = in0_data_format,
            .tile_format_metadata = in0_tile,
        });
        dataflow_buffers.push_back(m2::DataflowBufferSpec{
            .unique_id = RO_SPARSITY_IN1_DFB,
            .entry_size = in0_single_tile_size,
            .num_entries = 1,
            .data_format_metadata = in0_data_format,
            .tile_format_metadata = in0_tile,
        });
    }
    {
        m2::DataflowBufferSpec in1_dfb{
            .unique_id = RO_IN1_DFB,
            .entry_size = in1_aligned_tile_size,
            .num_entries = in1_CB_tiles,
            .data_format_metadata = in1_data_format,
            .tile_format_metadata = in1_tile,
        };
        if (in1_is_sharded) {
            in1_dfb.borrowed_from = RO_IN1_TENSOR;
        }
        dataflow_buffers.push_back(std::move(in1_dfb));
    }
    // Block/height-sharded in0: the resident shard is read by L1 base address from a local
    // TensorAccessor over the in0 tensor in the sender kernel (no borrowed self-loop CB, which
    // Metal 2.0 forbids on DM kernels), so no DataflowBuffer is needed here.

    // out / intermed0: separate or aliased (shared memory) — predicate matches the legacy CB-sharing.
    const bool separate_out_interm = do_not_inplace_interm0_out_CB || (interm0_data_format != output_data_format) ||
                                     (untilize_out && (in1_num_subblocks > 1));
    {
        m2::DataflowBufferSpec out_dfb{
            .unique_id = RO_OUT_DFB,
            .entry_size = output_single_tile_size,
            .num_entries = out_CB_tiles,
            .data_format_metadata = output_data_format,
            .tile_format_metadata = output_tile,
        };
        if (output_is_sharded) {
            out_dfb.borrowed_from = RO_OUT_TENSOR;
        }
        m2::DataflowBufferSpec interm0_dfb{
            .unique_id = RO_INTERM0_DFB,
            .entry_size = interm0_single_tile_size,
            .num_entries = interm0_CB_tiles,
            .data_format_metadata = interm0_data_format,
            .tile_format_metadata = output_tile,
        };
        if (!separate_out_interm) {
            out_dfb.advanced_options.alias_with = {RO_INTERM0_DFB};
            interm0_dfb.advanced_options.alias_with = {RO_OUT_DFB};
            if (output_is_sharded) {
                interm0_dfb.borrowed_from = RO_OUT_TENSOR;
            }
        }
        dataflow_buffers.push_back(std::move(out_dfb));
        dataflow_buffers.push_back(std::move(interm0_dfb));
    }
    if (bias_tensor.has_value()) {
        const uint32_t bias_aligned_tile_size =
            bias_is_sharded
                ? bias_single_tile_size
                : operations::experimental::quasar::matmul::utilities::get_interleaved_tile_stride(bias_single_tile_size);
        m2::DataflowBufferSpec bias_dfb{
            .unique_id = RO_BIAS_DFB,
            .entry_size = bias_aligned_tile_size,
            .num_entries = in3_CB_tiles,
            .data_format_metadata = bias_data_format,
            .tile_format_metadata = bias_tile,
        };
        if (bias_is_sharded) {
            bias_dfb.borrowed_from = RO_BIAS_TENSOR;
        }
        dataflow_buffers.push_back(std::move(bias_dfb));
    }
    if (in0_transpose_tile) {
        dataflow_buffers.push_back(m2::DataflowBufferSpec{
            .unique_id = RO_IN0_TRANSPOSE_DFB,
            .entry_size = in0_aligned_tile_size,
            .num_entries = in0_CB_tiles,
            .data_format_metadata = in0_data_format,
            .tile_format_metadata = in0_tile,
        });
    }

    // ---- Semaphores (in0 sender / receiver + in1 sender / receiver). Default init; kernels set
    // VALID/INVALID. The in1_sender_writer SKIP_MCASTs here but still binds the in1 semaphores. ----
    m2::Group<m2::SemaphoreSpec> semaphores = {
        m2::SemaphoreSpec{.unique_id = RO_IN0_SENDER_SEM, .target_nodes = all_cores},
        m2::SemaphoreSpec{.unique_id = RO_IN0_RECEIVER_SEM, .target_nodes = all_cores},
        m2::SemaphoreSpec{.unique_id = RO_IN1_SENDER_SEM, .target_nodes = all_cores},
        m2::SemaphoreSpec{.unique_id = RO_IN1_RECEIVER_SEM, .target_nodes = all_cores},
    };

    m2::ComputeHardwareConfig compute_hw_config = ttnn::to_compute_hardware_config(ttnn::ComputeKernelConfig{
        .math_fidelity = math_fidelity,
        .math_approx_mode = math_approx_mode,
        .fp32_dest_acc_en = fp32_dest_acc_en,
        .dst_full_sync_en = false});
    // With a 32-bit DST every consumed 32-bit DFB needs an explicit unpack mode, and cb_intermed0 holds 32-bit
    // partials under fp32 accumulation. UnpackToDest reloads them between K blocks without the TF32 rounding of
    // SrcA; the kernel wraps the copy in tile_regs_borrow/return. A fused bias add reads the partials as an FPU
    // SrcA operand, which UnpackToDest cannot feed, so with a bias they stay UnpackToSrc (TF32 reload) until the
    // bias path reads an alias DFB like the WH/BH factories (#50250, #67010).
    const bool interm0_is_32bit = interm0_data_format == tt::DataFormat::Float32 ||
                                  interm0_data_format == tt::DataFormat::Int32 ||
                                  interm0_data_format == tt::DataFormat::UInt32;
    if (fp32_dest_acc_en && interm0_is_32bit) {
        compute_hw_config.unpack_modes.emplace(
            RO_INTERM0_DFB, bias_tensor.has_value() ? m2::UnpackMode::UnpackToSrc : m2::UnpackMode::UnpackToDest);
    }

    // ---- in0 sender kernel CTAs (named) ----
    auto make_in0_sender_cta = [&](uint32_t core_has_output_block_work,
                                   uint32_t core_in_in0_receiver_mcast_grid) -> m2::KernelSpec::CompileTimeArgs {
        if (in0_is_sharded) {
            return {
                {"core_has_output_block_work", core_has_output_block_work},
                {"core_in_in0_receiver_mcast_grid", core_in_in0_receiver_mcast_grid},
                {"in0_block_num_tiles", in0_block_num_tiles},
                {"in0_block_size_bytes", (uint32_t)(in0_block_num_tiles * in0_single_tile_size)},
                {"in0_last_ktile_w", (uint32_t)in0_last_ktile_w},
                {"in0_last_ktile_h", (uint32_t)in0_last_ktile_h},
                {"num_blocks_inner_dim", num_blocks},
                {"num_blocks_w_dim", out_num_blocks_x},
                {"num_blocks_h_dim", out_num_blocks_y},
                {"in0_mcast_num_dests", in0_mcast_receiver_num_dests},
                {"in0_mcast_num_cores", in0_mcast_receiver_num_cores},
                {"num_x", in0_mcast_sender_cores_grid.x},
                {"num_y", in0_mcast_sender_cores_grid.y},
                {"transpose_mcast", 0u},
                {"shard_width_in_tiles", in0_shard_width_in_tiles},
                {"shard_height_in_tiles", in0_shard_height_in_tiles},
                {"in0_block_w", in0_block_w},
                {"in0_block_h", in0_block_h},
                {"batch", in0_B},
                {"fuse_op", (uint32_t)(fuse_op)},
            };
        }
        return {
            {"in0_tensor_stride_w", (uint32_t)in0_tensor_stride_w},
            {"in0_tensor_stride_h", (uint32_t)in0_tensor_stride_h},
            {"in0_tensor_next_inner_dim_block_stride", (uint32_t)in0_tensor_next_block_stride},
            {"in0_tensor_next_h_dim_block_stride", (uint32_t)in0_tensor_next_h_dim_block_stride},
            {"in0_block_w", in0_block_w},
            {"in0_block_h", in0_block_h},
            {"in0_block_num_tiles", in0_block_num_tiles},
            {"in0_last_ktile_w", (uint32_t)in0_last_ktile_w},
            {"in0_last_ktile_h", (uint32_t)in0_last_ktile_h},
            {"extract_shard_sub_blocks", 0u},
            {"shard_width_in_tiles", 0u},
            {"shard_height_in_tiles", 0u},
            {"num_blocks_inner_dim", num_blocks},
            {"num_blocks_w_dim", out_num_blocks_x},
            {"num_blocks_h_dim", out_num_blocks_y},
            {"in0_mcast_num_dests", num_cores - 1},
            {"in0_mcast_num_cores", in0_mcast_receiver_num_cores - 1},
            {"MtKt", M * K},
            {"in0_B", in0_B},
            {"in1_B", in1_B},
            {"in0_reuse_in_CB", 0u},
            {"batchB", 0u},
            {"sparsity_pagesize", 0u},
            {"bcast_A", 1u},
            {"get_batch_from_reader", 0u},
            {"fuse_op", (uint32_t)(fuse_op)},
            {"num_batch_compute", 0u},
        };
    };

    tt_metal::NOC in0_noc = tt::tt_metal::detail::preferred_noc_for_dram_write(device.arch());
    // [#47797] in1 reader/writer must run on in1_noc (NOC0), the opposite NOC from the in0 mcast
    // (NOC1), exactly like legacy. Relying on the WRITER role hint instead lands it on NOC1 once in0
    // is explicitly pinned, so in1's writes contend with the in0 mcast on NOC1 and never drain
    // (npw_sent=0 -> hang at the final barrier).
    tt_metal::NOC in1_noc = tt::tt_metal::detail::preferred_noc_for_dram_read(device.arch());

    // in0 sender DFB / semaphore / tensor bindings (interleaved vs sharded).
    auto in0_dfb_bindings = [&]() -> std::vector<m2::DFBBinding> {
        std::vector<m2::DFBBinding> b = {
            m2::DFBBinding{
                .dfb_spec_name = RO_IN0_DFB, .accessor_name = "cb_in0", .endpoint_type = m2::DFBEndpointType::PRODUCER},
        };
        if (sparsity_enabled) {
            // Sparsity scratch self-loop — gated off (kernels build without SPARSITY so they do
            // not reference dfb::cb_sparsity).
            b.push_back(m2::DFBBinding{
                .dfb_spec_name = RO_SPARSITY_DFB,
                .accessor_name = "cb_sparsity",
                .endpoint_type = m2::DFBEndpointType::PRODUCER});
            b.push_back(m2::DFBBinding{
                .dfb_spec_name = RO_SPARSITY_DFB,
                .accessor_name = "cb_sparsity",
                .endpoint_type = m2::DFBEndpointType::CONSUMER});
        }
        // in0 sharded reads its resident shard via tensor::in0 in the sender kernel, so it needs no
        // extra DFB bindings here (only cb_in0 above, the mcast staging buffer).
        return b;
    };

    const char* in0_sender_source =
        in0_is_sharded ? IN0_SENDER_BLOCK_SHARDED_KERNEL_PATH : IN0_SENDER_PADDING_KERNEL_PATH;

    // Named runtime args read by the in0 sender kernels (must match the per-core run-arg values set
    // below and the kernel-side get_arg(args::...) reads). The sharded sender + both no-work variants
    // take {sender_id, 4 mcast dest-noc coords}; the interleaved (padding) sender instead takes the in0
    // tensor start tile id, the 4 dest-noc coords, last_block_h and sparsity_addr.
    const m2::Group<std::string> in0_sender_rta_names =
        in0_is_sharded ? m2::Group<std::string>{
                             "sender_id",
                             "in0_mcast_dest_noc_start_x",
                             "in0_mcast_dest_noc_start_y",
                             "in0_mcast_dest_noc_end_x",
                             "in0_mcast_dest_noc_end_y",
                         }
                       : m2::Group<std::string>{
                             "in0_tensor_start_tile_id",
                             "in0_mcast_dest_noc_start_x",
                             "in0_mcast_dest_noc_start_y",
                             "in0_mcast_dest_noc_end_x",
                             "in0_mcast_dest_noc_end_y",
                             "last_block_h",
                             "sparsity_addr",
                         };
    const m2::Group<std::string> in0_no_work_rta_names = {
        "sender_id",
        "in0_mcast_dest_noc_start_x",
        "in0_mcast_dest_noc_start_y",
        "in0_mcast_dest_noc_end_x",
        "in0_mcast_dest_noc_end_y",
    };

    m2::Group<m2::KernelSpec> kernels;

    // in0 sender (work cores in receiver grid).
    kernels.push_back(m2::KernelSpec{
        .unique_id = RO_IN0_SENDER_KERNEL,
        .source = std::filesystem::path(in0_sender_source),
        .compiler_options = {.defines = to_m2_defines(mm_kernel_in0_sender_defines)},
        .dfb_bindings = in0_dfb_bindings(),
        .semaphore_bindings =
            {
                m2::SemaphoreBinding{.semaphore_spec_name = RO_IN0_SENDER_SEM, .accessor_name = "in0_sender"},
                m2::SemaphoreBinding{.semaphore_spec_name = RO_IN0_RECEIVER_SEM, .accessor_name = "in0_receiver"},
            },
        .tensor_bindings =
            {
                m2::TensorBinding{.tensor_parameter_name = RO_IN0_TENSOR, .accessor_name = "in0"},
            },
        .compile_time_args = make_in0_sender_cta(1, 1),
        .runtime_arg_schema = {.runtime_arg_names = in0_sender_rta_names},
        // [#47797] Pin RISCV_1 + in0_noc instead of a plain READER role hint. The in0 block-sharded
        // mcast dest rectangle is swapped for in0_noc (start>end on NOC1), so the multicast MUST
        // issue on in0_noc; a READER hint resolves to NOC0, inverts the rectangle into a degenerate
        // multicast that never delivers VALID, and the whole grid hangs at receiver_sem.wait(VALID).
        // Matches the working mcast_2d factory.
        .hw_config = CMAKE_UNIQUE_NAMESPACE::make_datamovement_hardware_config(
            device.arch(),
            tt::tt_metal::DataMovementProcessor::RISCV_1,
            in0_noc,
            /*disable_dfb_implicit_sync_for_all=*/true),
    });

    const bool has_no_work_in_recv =
        in0_is_sharded && in0_mcast_cores_without_work_and_in_receiver_grid.num_cores() > 0;
    const bool has_no_work_not_in_recv =
        in0_is_sharded && in0_mcast_cores_without_work_and_not_in_receiver_grid.num_cores() > 0;
    if (has_no_work_in_recv) {
        kernels.push_back(m2::KernelSpec{
            .unique_id = RO_IN0_NO_WORK_IN_RECV_KERNEL,
            .source = std::filesystem::path(IN0_SENDER_BLOCK_SHARDED_KERNEL_PATH),
            .compiler_options = {.defines = to_m2_defines(mm_kernel_in0_sender_defines)},
            .dfb_bindings = in0_dfb_bindings(),
            .semaphore_bindings =
                {
                    m2::SemaphoreBinding{.semaphore_spec_name = RO_IN0_SENDER_SEM, .accessor_name = "in0_sender"},
                    m2::SemaphoreBinding{.semaphore_spec_name = RO_IN0_RECEIVER_SEM, .accessor_name = "in0_receiver"},
                },
            .tensor_bindings =
                {
                    m2::TensorBinding{.tensor_parameter_name = RO_IN0_TENSOR, .accessor_name = "in0"},
                },
            .compile_time_args = make_in0_sender_cta(0, 1),
            .runtime_arg_schema = {.runtime_arg_names = in0_no_work_rta_names},
            // [#47797] Pin RISCV_1 + in0_noc (see in0 sender above); block-sharded mcast geometry.
            .hw_config = CMAKE_UNIQUE_NAMESPACE::make_datamovement_hardware_config(
                device.arch(),
                tt::tt_metal::DataMovementProcessor::RISCV_1,
                in0_noc,
                /*disable_dfb_implicit_sync_for_all=*/true),
        });
    }
    if (has_no_work_not_in_recv) {
        kernels.push_back(m2::KernelSpec{
            .unique_id = RO_IN0_NO_WORK_NOT_IN_RECV_KERNEL,
            .source = std::filesystem::path(IN0_SENDER_BLOCK_SHARDED_KERNEL_PATH),
            .compiler_options = {.defines = to_m2_defines(mm_kernel_in0_sender_defines)},
            .dfb_bindings = in0_dfb_bindings(),
            .semaphore_bindings =
                {
                    m2::SemaphoreBinding{.semaphore_spec_name = RO_IN0_SENDER_SEM, .accessor_name = "in0_sender"},
                    m2::SemaphoreBinding{.semaphore_spec_name = RO_IN0_RECEIVER_SEM, .accessor_name = "in0_receiver"},
                },
            .tensor_bindings =
                {
                    m2::TensorBinding{.tensor_parameter_name = RO_IN0_TENSOR, .accessor_name = "in0"},
                },
            .compile_time_args = make_in0_sender_cta(0, 0),
            .runtime_arg_schema = {.runtime_arg_names = in0_no_work_rta_names},
            // [#47797] Pin RISCV_1 + in0_noc (see in0 sender above); block-sharded mcast geometry.
            .hw_config = CMAKE_UNIQUE_NAMESPACE::make_datamovement_hardware_config(
                device.arch(),
                tt::tt_metal::DataMovementProcessor::RISCV_1,
                in0_noc,
                /*disable_dfb_implicit_sync_for_all=*/true),
        });
    }

    // in0 receiver (interleaved path only).
    const bool has_in0_receiver = !in0_is_sharded && in0_mcast_receivers.num_cores() > 0;
    if (has_in0_receiver) {
        kernels.push_back(m2::KernelSpec{
            .unique_id = RO_IN0_RECEIVER_KERNEL,
            .source = std::filesystem::path(IN0_RECEIVER_KERNEL_PATH),
            .dfb_bindings =
                {
                    m2::DFBBinding{
                        .dfb_spec_name = RO_IN0_DFB,
                        .accessor_name = "cb_in0",
                        .endpoint_type = m2::DFBEndpointType::PRODUCER},
                },
            .semaphore_bindings =
                {
                    m2::SemaphoreBinding{.semaphore_spec_name = RO_IN0_SENDER_SEM, .accessor_name = "in0_sender"},
                    m2::SemaphoreBinding{.semaphore_spec_name = RO_IN0_RECEIVER_SEM, .accessor_name = "in0_receiver"},
                },
            .compile_time_args =
                {
                    {"in0_block_num_tiles", in0_block_num_tiles},
                    {"num_blocks_inner_dim", num_blocks},
                    {"num_blocks_w_dim", out_num_blocks_x},
                    {"num_blocks_h_dim", out_num_blocks_y},
                    {"batch", in0_B},
                    {"get_batch_from_reader", 0u},
                },
            .runtime_arg_schema = {.runtime_arg_names = {"in0_mcast_sender_noc_x", "in0_mcast_sender_noc_y"}},
            // [#47797] Pin RISCV_1 + in0_noc for NOC parity with the in0 sender (the receiver's
            // sender_sem.up to the sender must use the same NOC as the mcast geometry).
            .hw_config = CMAKE_UNIQUE_NAMESPACE::make_datamovement_hardware_config(
                device.arch(),
                tt::tt_metal::DataMovementProcessor::RISCV_1,
                in0_noc,
                /*disable_dfb_implicit_sync_for_all=*/true),
        });
    }

    // in1 sender writer (SKIP_MCAST; on all_cores_with_work).
    {
        std::vector<m2::DFBBinding> b = {
            m2::DFBBinding{
                .dfb_spec_name = RO_IN1_DFB, .accessor_name = "cb_in1", .endpoint_type = m2::DFBEndpointType::PRODUCER},
            m2::DFBBinding{
                .dfb_spec_name = RO_OUT_DFB, .accessor_name = "cb_out", .endpoint_type = m2::DFBEndpointType::CONSUMER},
        };
        if (sparsity_enabled) {
            // Sparsity scratch self-loop — gated off (kernel builds without SPARSITY so it does
            // not reference dfb::cb_sparsity).
            b.push_back(m2::DFBBinding{
                .dfb_spec_name = RO_SPARSITY_IN1_DFB,
                .accessor_name = "cb_sparsity",
                .endpoint_type = m2::DFBEndpointType::PRODUCER});
            b.push_back(m2::DFBBinding{
                .dfb_spec_name = RO_SPARSITY_IN1_DFB,
                .accessor_name = "cb_sparsity",
                .endpoint_type = m2::DFBEndpointType::CONSUMER});
        }
        std::vector<m2::TensorBinding> tb = {
            m2::TensorBinding{.tensor_parameter_name = RO_IN1_TENSOR, .accessor_name = "in1"},
            m2::TensorBinding{.tensor_parameter_name = RO_OUT_TENSOR, .accessor_name = "out"},
        };
        if (bias_tensor.has_value()) {
            b.push_back(m2::DFBBinding{
                .dfb_spec_name = RO_BIAS_DFB,
                .accessor_name = "cb_bias",
                .endpoint_type = m2::DFBEndpointType::PRODUCER});
            tb.push_back(m2::TensorBinding{.tensor_parameter_name = RO_BIAS_TENSOR, .accessor_name = "bias"});
        }
        m2::KernelSpec::CompileTimeArgs cta = {
            {"in1_tensor_stride_w", (uint32_t)in1_tensor_stride_w},
            {"in1_tensor_stride_h", (uint32_t)in1_tensor_stride_h},
            {"in1_tensor_next_block_stride", (uint32_t)in1_tensor_next_block_stride},
            {"in1_tensor_next_w_dim_block_stride", (uint32_t)in1_tensor_next_w_dim_block_stride},
            {"in1_block_w", in1_block_w},
            {"in1_block_h", in0_block_w},
            {"in1_block_num_tiles", in1_block_w * in0_block_w},
            {"num_blocks_inner_dim", num_blocks},
            {"num_blocks_w_dim", out_num_blocks_x},
            {"num_blocks_h_dim", out_num_blocks_y},
            {"in1_mcast_num_dests", 0u},
            {"in1_mcast_num_cores", 0u},
            {"KtNt", K * N},
            {"batch", in0_B},
            {"out_block_num_tiles", out_block_tiles},
            {"bcast_B", (uint32_t)bcast_batch},
            {"batchB", 0u},
            {"sparsity_pagesize", 0u},
            {"out_tensor_stride_w", 1u},
            {"out_tensor_stride_h", N},
            {"out_tensor_next_subblock_stride_w", out_subblock_w},
            {"out_tensor_next_subblock_stride_h", out_subblock_h * N},
            {"out_tensor_next_w_dim_block_stride", out_block_w},
            {"out_tensor_next_h_dim_block_stride", out_block_h * N},
            {"out_subblock_w", out_subblock_w},
            {"out_subblock_h", out_subblock_h},
            {"out_subblock_tile_count", out_subblock_w * out_subblock_h},
            {"MtNt", M * N},
            {"in3_tensor_stride_w", bias_tensor.has_value() ? 1u : 0u},
            {"fuse_op_all_gather", 0u},
            {"fuse_op_reduce_scatter", 0u},
        };
        // Named RTAs. The legacy per-core padding-arg block is modeled as fixed named slots; last-col
        // vs interior cores fill the same slot set (padded to the max). The !output_is_sharded tail
        // adds last_num_blocks_w_dim. Bias RTA is present only with bias.
        m2::Group<std::string> rta_names = {
            "in1_tensor_start_tile_id",
            "in1_mcast_dest_noc_start_x",
            "in1_mcast_dest_noc_start_y",
            "in1_mcast_dest_noc_end_x",
            "in1_mcast_dest_noc_end_y",
            "sparsity_addr",
            "out_tensor_start_tile_id",
            "last_block_w",
            "out_num_nonzero_subblocks_h",
            "out_last_subblock_h",
            "padded_block_tiles_h_skip",
            "out_num_nonzero_subblocks_w",
            "out_last_num_nonzero_subblocks_w",
            "out_last_subblock_w",
            "padded_subblock_tiles_addr_skip",
            "padded_block_tiles_w_skip",
        };
        if (bias_tensor.has_value()) {
            rta_names.push_back("in3_tensor_start_tile_id");
        }
        if (!output_is_sharded) {
            rta_names.push_back("last_num_blocks_w_dim");
        }
        kernels.push_back(m2::KernelSpec{
            .unique_id = RO_IN1_SENDER_WRITER_KERNEL,
            .source = std::filesystem::path(IN1_SENDER_WRITER_KERNEL_PATH),
            .compiler_options = {.defines = to_m2_defines(mm_kernel_in1_sender_writer_defines)},
            .dfb_bindings = std::move(b),
            .semaphore_bindings =
                {
                    m2::SemaphoreBinding{.semaphore_spec_name = RO_IN1_SENDER_SEM, .accessor_name = "in1_sender"},
                    m2::SemaphoreBinding{.semaphore_spec_name = RO_IN1_RECEIVER_SEM, .accessor_name = "in1_receiver"},
                },
            .tensor_bindings = std::move(tb),
            .compile_time_args = std::move(cta),
            .runtime_arg_schema = {.runtime_arg_names = std::move(rta_names)},
            // [#47797] Pin RISCV_0 + in1_noc (NOC0) instead of a plain WRITER role hint, so in1's
            // reads/output-writes run on the opposite NOC from the in0 mcast (NOC1) — legacy parity.
            // The bare WRITER hint resolves to NOC1 here and the writes never leave the NIU
            // (npw_sent=0), hanging the final barrier.
            .hw_config = CMAKE_UNIQUE_NAMESPACE::make_datamovement_hardware_config(
                device.arch(),
                tt::tt_metal::DataMovementProcessor::RISCV_0,
                in1_noc,
                /*disable_dfb_implicit_sync_for_all=*/true),
        });
    }

    // compute (on all_cores_with_work).
    kernels.push_back(make_compute_kernel(
        in0_block_w,
        in0_num_subblocks,
        in0_block_num_tiles,
        in0_subblock_num_tiles,
        in1_num_subblocks,
        in1_block_num_tiles,
        in1_per_core_w,
        num_blocks,
        out_num_blocks_x,
        out_num_blocks_y,
        out_subblock_h,
        out_subblock_w,
        out_subblock_num_tiles,
        in0_B,
        out_block_tiles,
        untilize_out,
        in0_transpose_tile,
        bias_tensor.has_value(),
        in1_per_core_w,
        row_broadcast_bias,
        mm_kernel_defines,
        compute_hw_config));

    // ---- Work units ----
    // WorkUnitSpec target_nodes must be DISJOINT, and each work unit must list ALL kernels that
    // run on those cores (a kernel's placement is the union of the work units listing it). Cores
    // that send in0 (or receive it) and also do matmul work therefore carry the in0 kernel together
    // with in1_sender_writer + compute in a single work unit, rather than splitting them across an
    // in0 work unit and a separate "wu_work" that would overlap.
    m2::Group<m2::WorkUnitSpec> work_units;
    work_units.push_back(m2::WorkUnitSpec{
        .name = "wu_in0_sender_work",
        .kernels = {RO_IN0_SENDER_KERNEL, RO_IN1_SENDER_WRITER_KERNEL, RO_COMPUTE_KERNEL},
        .target_nodes = in0_mcast_cores_with_work_and_in_receiver_grid,
    });
    if (has_no_work_in_recv) {
        work_units.push_back(m2::WorkUnitSpec{
            .name = "wu_in0_no_work_in_recv",
            .kernels = {RO_IN0_NO_WORK_IN_RECV_KERNEL},
            .target_nodes = in0_mcast_cores_without_work_and_in_receiver_grid,
        });
    }
    if (has_no_work_not_in_recv) {
        work_units.push_back(m2::WorkUnitSpec{
            .name = "wu_in0_no_work_not_in_recv",
            .kernels = {RO_IN0_NO_WORK_NOT_IN_RECV_KERNEL},
            .target_nodes = in0_mcast_cores_without_work_and_not_in_receiver_grid,
        });
    }
    if (has_in0_receiver) {
        // Non-sharded path: in0 receivers may or may not have matmul work. Partition them so each
        // group lists exactly the kernels that run on it.
        CoreRangeSet receivers_with_work = in0_mcast_receivers.intersection(all_cores_with_work);
        CoreRangeSet receivers_without_work = in0_mcast_receivers.subtract(all_cores_with_work);
        if (receivers_with_work.num_cores() > 0) {
            work_units.push_back(m2::WorkUnitSpec{
                .name = "wu_in0_receiver_work",
                .kernels = {RO_IN0_RECEIVER_KERNEL, RO_IN1_SENDER_WRITER_KERNEL, RO_COMPUTE_KERNEL},
                .target_nodes = receivers_with_work,
            });
        }
        if (receivers_without_work.num_cores() > 0) {
            work_units.push_back(m2::WorkUnitSpec{
                .name = "wu_in0_receiver_no_work",
                .kernels = {RO_IN0_RECEIVER_KERNEL},
                .target_nodes = receivers_without_work,
            });
        }
    }

    // ---- Per-core runtime args ----
    uint32_t last_per_core_N = N % per_core_N == 0 ? per_core_N : N % per_core_N;
    uint32_t last_out_block_w = last_per_core_N % out_block_w == 0 ? out_block_w : last_per_core_N % out_block_w;
    uint32_t last_out_num_blocks_w = ((last_per_core_N - 1) / out_block_w) + 1;
    uint32_t last_block_num_nonzero_subblocks_w = ((last_out_block_w - 1) / out_subblock_w) + 1;
    uint32_t last_subblock_of_last_block_w =
        last_out_block_w % out_subblock_w == 0 ? out_subblock_w : last_out_block_w % out_subblock_w;
    uint32_t last_block_padded_subblock_tiles_addr_skip =
        output_single_tile_size * (out_subblock_w - last_subblock_of_last_block_w);
    uint32_t last_block_padded_block_tiles_w_skip =
        (out_subblock_w * out_subblock_h) * (out_block_w / out_subblock_w - last_block_num_nonzero_subblocks_w);

    uint32_t in0_last_per_core_M = M < per_core_M ? M : per_core_M;
    uint32_t in0_last_out_block_h =
        in0_last_per_core_M % out_block_h == 0 ? out_block_h : in0_last_per_core_M % out_block_h;
    uint32_t in0_last_block_num_nonzero_subblocks_h = ((in0_last_out_block_h - 1) / out_subblock_h) + 1;
    uint32_t in0_last_subblock_of_last_block_h =
        in0_last_out_block_h % out_subblock_h == 0 ? out_subblock_h : in0_last_out_block_h % out_subblock_h;
    uint32_t in0_last_block_padded_block_tiles_h_skip =
        (out_block_h / out_subblock_h - in0_last_block_num_nonzero_subblocks_h) * (out_block_w * out_subblock_h);

    CoreCoord start_core_noc = top_left_core_physical;
    CoreCoord end_core_noc = bottom_right_core_physical;
    // A multicast rectangle must be specified with start <= end. Two arch paths:
    //  * WH/BH (2 NOCs, torus): a NOC_1 multicast runs high->low, so swap start/end (unchanged).
    //  * Quasar (single NOC, non-torus): ascending regardless of NOC. in0_noc defaults to NOC_1 on Quasar
    //    too, so the WH/BH swap would degenerate the rectangle to [max..min] and hang the sender on mcast
    //    acks. Force ascending via component-wise min/max. (#48552)
    if (device.arch() == tt::ARCH::QUASAR) {
        CoreCoord lo = {std::min(start_core_noc.x, end_core_noc.x), std::min(start_core_noc.y, end_core_noc.y)};
        CoreCoord hi = {std::max(start_core_noc.x, end_core_noc.x), std::max(start_core_noc.y, end_core_noc.y)};
        start_core_noc = lo;
        end_core_noc = hi;
    } else if (in0_noc == tt::tt_metal::NOC::NOC_1) {
        std::swap(start_core_noc, end_core_noc);
    }

    m2::ProgramRunArgs run_args;
    m2::KernelRunArgs in0_sender_run_args{.kernel = RO_IN0_SENDER_KERNEL};
    m2::KernelRunArgs in0_no_work_in_recv_run_args{.kernel = RO_IN0_NO_WORK_IN_RECV_KERNEL};
    m2::KernelRunArgs in0_no_work_not_in_recv_run_args{.kernel = RO_IN0_NO_WORK_NOT_IN_RECV_KERNEL};
    m2::KernelRunArgs in0_receiver_run_args{.kernel = RO_IN0_RECEIVER_KERNEL};
    m2::KernelRunArgs in1_sender_writer_run_args{.kernel = RO_IN1_SENDER_WRITER_KERNEL};

    // For the sharded sender kernels, the noc_x/noc_y arrays are runtime varargs.
    const uint32_t in0_sharded_num_varargs =
        in0_is_sharded ? (in0_mcast_sender_cores_grid.x + in0_mcast_sender_cores_grid.y) : 0;

    const auto& cores = corerange_to_cores(all_cores, std::nullopt, row_major);
    for (uint32_t i = 0; i < num_cores; ++i) {
        const auto& core = cores[i];
        uint32_t output_idx_x = i % num_blocks_x;
        uint32_t output_idx_y = i / num_blocks_x;

        if (in0_is_sharded) {
            m2::experimental::AdvancedKernelRunArgs::Varargs v;
            v.reserve(in0_sharded_num_varargs);
            for (auto x : in0_mcast_noc_x) {
                v.push_back(x);
            }
            for (auto y : in0_mcast_noc_y) {
                v.push_back(y);
            }
            m2::KernelRunArgs* in0_sharded_run_args = nullptr;
            if (i < num_cores_with_work) {
                in0_sharded_run_args = &in0_sender_run_args;
            } else if (i < in0_mcast_receiver_num_dests) {
                in0_sharded_run_args = &in0_no_work_in_recv_run_args;
            } else {
                in0_sharded_run_args = &in0_no_work_not_in_recv_run_args;
            }
            m2::AddRuntimeArgsForNode(
                in0_sharded_run_args->runtime_arg_values,
                core,
                {
                    {"sender_id", i},
                    {"in0_mcast_dest_noc_start_x", (uint32_t)start_core_noc.x},
                    {"in0_mcast_dest_noc_start_y", (uint32_t)start_core_noc.y},
                    {"in0_mcast_dest_noc_end_x", (uint32_t)end_core_noc.x},
                    {"in0_mcast_dest_noc_end_y", (uint32_t)end_core_noc.y},
                });
            in0_sharded_run_args->advanced_options.runtime_varargs.emplace(core, v);
        } else if (core == start_core) {
            m2::KernelRunArgs::RuntimeArgValues& in0_sender_rtas = in0_sender_run_args.runtime_arg_values;
            m2::AddRuntimeArgsForNode(
                in0_sender_rtas,
                core,
                {
                    {"in0_tensor_start_tile_id", (uint32_t)in0_tensor_start_tile_id_stride * output_idx_y},
                    {"in0_mcast_dest_noc_start_x", (uint32_t)start_core_noc.x},
                    {"in0_mcast_dest_noc_start_y", (uint32_t)start_core_noc.y},
                    {"in0_mcast_dest_noc_end_x", (uint32_t)end_core_noc.x},
                    {"in0_mcast_dest_noc_end_y", (uint32_t)end_core_noc.y},
                    {"last_block_h", in0_last_out_block_h},
                    {"sparsity_addr", 0u},
                });
        } else if (has_in0_receiver) {
            m2::KernelRunArgs::RuntimeArgValues& in0_receiver_rtas = in0_receiver_run_args.runtime_arg_values;
            m2::AddRuntimeArgsForNode(
                in0_receiver_rtas,
                core,
                {
                    {"in0_mcast_sender_noc_x", (uint32_t)top_left_core_physical.x},
                    {"in0_mcast_sender_noc_y", (uint32_t)top_left_core_physical.y},
                });
        }

        if (i < num_cores_with_work) {
            m2::KernelRunArgs::RuntimeArgValues& in1_sender_writer_rtas = in1_sender_writer_run_args.runtime_arg_values;
            m2::AddRuntimeArgsForNode(
                in1_sender_writer_rtas,
                core,
                {
                    {"in1_tensor_start_tile_id", (uint32_t)in1_tensor_start_tile_id_stride * output_idx_x},
                    {"in1_mcast_dest_noc_start_x", 0u},
                    {"in1_mcast_dest_noc_start_y", 0u},
                    {"in1_mcast_dest_noc_end_x", 0u},
                    {"in1_mcast_dest_noc_end_y", 0u},
                    {"sparsity_addr", 0u},
                    {"out_tensor_start_tile_id",
                     ((uint32_t)output_idx_x * per_core_N) + (output_idx_y * per_core_M * N)},
                });
            if (output_idx_x == num_blocks_x - 1) {
                m2::AddRuntimeArgsForNode(
                    in1_sender_writer_rtas,
                    core,
                    {
                        {"last_block_w", last_out_block_w},
                        {"out_num_nonzero_subblocks_h", in0_last_block_num_nonzero_subblocks_h},
                        {"out_last_subblock_h", in0_last_subblock_of_last_block_h},
                        {"padded_block_tiles_h_skip", in0_last_block_padded_block_tiles_h_skip},
                        {"out_num_nonzero_subblocks_w", out_block_w / out_subblock_w},
                        {"out_last_num_nonzero_subblocks_w", last_block_num_nonzero_subblocks_w},
                        {"out_last_subblock_w", last_subblock_of_last_block_w},
                        {"padded_subblock_tiles_addr_skip", last_block_padded_subblock_tiles_addr_skip},
                        {"padded_block_tiles_w_skip", last_block_padded_block_tiles_w_skip},
                    });
            } else {
                m2::AddRuntimeArgsForNode(
                    in1_sender_writer_rtas,
                    core,
                    {
                        {"last_block_w", out_block_w},
                        {"out_num_nonzero_subblocks_h", in0_last_block_num_nonzero_subblocks_h},
                        {"out_last_subblock_h", in0_last_subblock_of_last_block_h},
                        {"padded_block_tiles_h_skip", in0_last_block_padded_block_tiles_h_skip},
                        {"out_num_nonzero_subblocks_w", out_block_w / out_subblock_w},
                        {"out_last_num_nonzero_subblocks_w", out_block_w / out_subblock_w},
                        {"out_last_subblock_w", out_subblock_w},
                        {"padded_subblock_tiles_addr_skip", 0u},
                        {"padded_block_tiles_w_skip", 0u},
                    });
            }
            if (bias_tensor.has_value()) {
                in1_sender_writer_rtas["in3_tensor_start_tile_id"][core] = (uint32_t)per_core_N * output_idx_x;
            }
            if (!output_is_sharded) {
                in1_sender_writer_rtas["last_num_blocks_w_dim"][core] =
                    output_idx_x == num_blocks_x - 1 ? last_out_num_blocks_w : out_num_blocks_x;
            }
        }
    }

    if (in0_is_sharded) {
        // wire vararg counts onto the sharded sender kernels
        for (auto& k : kernels) {
            if (k.unique_id == RO_IN0_SENDER_KERNEL || k.unique_id == RO_IN0_NO_WORK_IN_RECV_KERNEL ||
                k.unique_id == RO_IN0_NO_WORK_NOT_IN_RECV_KERNEL) {
                k.advanced_options.num_runtime_varargs = in0_sharded_num_varargs;
            }
        }
    }

    run_args.kernel_run_args.push_back(std::move(in0_sender_run_args));
    if (has_no_work_in_recv) {
        run_args.kernel_run_args.push_back(std::move(in0_no_work_in_recv_run_args));
    }
    if (has_no_work_not_in_recv) {
        run_args.kernel_run_args.push_back(std::move(in0_no_work_not_in_recv_run_args));
    }
    if (has_in0_receiver) {
        run_args.kernel_run_args.push_back(std::move(in0_receiver_run_args));
    }
    run_args.kernel_run_args.push_back(std::move(in1_sender_writer_run_args));

    run_args.tensor_args.emplace(RO_IN0_TENSOR, in0_tensor);
    run_args.tensor_args.emplace(RO_IN1_TENSOR, in1_tensor);
    run_args.tensor_args.emplace(RO_OUT_TENSOR, out_tensor);
    if (bias_tensor.has_value()) {
        run_args.tensor_args.emplace(RO_BIAS_TENSOR, *bias_tensor);
    }

    m2::ProgramSpec spec{
        .name = "matmul_multicore_reuse_mcast_1d_in0",
        .kernels = std::move(kernels),
        .dataflow_buffers = std::move(dataflow_buffers),
        .semaphores = std::move(semaphores),
        .tensor_parameters = std::move(tensor_parameters),
        .work_units = std::move(work_units),
    };

    return ttnn::device_operation::ProgramArtifacts{
        .spec = std::move(spec),
        .run_params = std::move(run_args),
    };
}

// ---------------------------------------------------------------------------------------------------
// mcast_in1 (ProgramArtifacts). Mirrors create_program_mcast_in1_descriptor.
// ---------------------------------------------------------------------------------------------------
ttnn::device_operation::ProgramArtifacts create_program_mcast_in1_artifacts(
    const ttnn::Tensor& a,
    const tt_metal::distributed::MeshDevice& device,
    tt::tt_metal::MathFidelity math_fidelity,
    bool fp32_dest_acc_en,
    bool math_approx_mode,
    bool packer_l1_acc,
    CoreCoord compute_with_storage_grid_size,
    ttnn::operations::compute_throttle_utils::ThrottleLevel throttle_level,
    uint32_t in0_B,
    uint32_t in1_B,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    bool bcast_batch,
    bool transpose_a,
    bool transpose_b,
    uint32_t in0_block_w,
    uint32_t out_subblock_h,
    uint32_t out_subblock_w,
    uint32_t out_block_h,
    uint32_t out_block_w,
    uint32_t per_core_M,
    uint32_t per_core_N,
    std::optional<UnaryWithParam> fused_activation,
    const MeshTensor& in0_tensor,
    const MeshTensor& in1_tensor,
    ttsl::optional_reference<const MeshTensor> bias_tensor,
    const MeshTensor& out_tensor,
    const tt::tt_metal::Tile& in0_tile,
    const tt::tt_metal::Tile& in1_tile,
    const tt::tt_metal::Tile& bias_tile,
    const tt::tt_metal::Tile& output_tile,
    tt::DataFormat in0_data_format,
    tt::DataFormat in1_data_format,
    tt::DataFormat bias_data_format,
    tt::DataFormat output_data_format,
    bool in0_is_sharded,
    bool output_is_sharded,
    bool untilize_out,
    bool row_broadcast_bias,
    CoreCoord sub_device_start_core) {
    bool in0_transpose_tile = in0_tile.get_transpose_of_faces() && in0_tile.get_transpose_within_face();
    bool in1_transpose_tile = in1_tile.get_transpose_of_faces() && in1_tile.get_transpose_within_face();

    const bool fuse_op = false;

    uint32_t num_blocks = K / in0_block_w;
    // Honor packer_l1_acc whenever partials are kept between K blocks. The partials CB takes the output
    // format without it, which rounds partial sums through a block-float output (e.g. two K blocks).
    bool packer_l1_acc_en = packer_l1_acc && num_blocks > 1;

    tt::DataFormat interm0_data_format = operations::experimental::quasar::matmul::utilities::get_interm_data_format(
        packer_l1_acc_en, fp32_dest_acc_en, output_data_format);

    uint32_t in0_single_tile_size = in0_tile.get_tile_size(in0_data_format);
    uint32_t in1_single_tile_size = in1_tile.get_tile_size(in1_data_format);
    uint32_t bias_single_tile_size = bias_tile.get_tile_size(bias_data_format);

    // Interleaved tiles are laid out in L1 at the NOC-aligned DRAM page stride (see get_interleaved_tile_stride);
    // tensor-backed sharded operands keep their natural stride.
    const uint32_t in0_aligned_tile_size =
        in0_is_sharded ? in0_single_tile_size
                       : operations::experimental::quasar::matmul::utilities::get_interleaved_tile_stride(
                             device, in0_single_tile_size);
    const uint32_t in1_aligned_tile_size =
        operations::experimental::quasar::matmul::utilities::get_interleaved_tile_stride(device, in1_single_tile_size);
    uint32_t output_single_tile_size = output_tile.get_tile_size(output_data_format);
    uint32_t interm0_single_tile_size = output_tile.get_tile_size(interm0_data_format);

    // A sharded output can share its region with the partials only when the core computes a single output
    // block: spill and reload advance the region's pointers by one block, which only wraps back to the start
    // when the region holds exactly one block (#58046).
    bool do_not_inplace_interm0_out_CB = output_is_sharded && (per_core_M != out_block_h || per_core_N != out_block_w);

    uint32_t in0_block_h = out_block_h;
    uint32_t in1_block_w = out_block_w;
    uint32_t in0_num_blocks_y = per_core_M / out_block_h;
    uint32_t in1_num_blocks_x = per_core_N / out_block_w;
    uint32_t out_num_blocks_x = in1_num_blocks_x;
    uint32_t out_num_blocks_y = in0_num_blocks_y;

    uint32_t in0_block_tiles = in0_block_h * in0_block_w;
    uint32_t in0_CB_tiles = in0_block_tiles;
    if (in0_B == 1 && in1_B > 1) {
        in0_CB_tiles = per_core_M * num_blocks * in0_block_w;
    } else if (in0_is_sharded) {
        in0_CB_tiles = num_blocks * per_core_M * in0_block_w * in0_B;
    } else if (in0_B * num_blocks > 1) {
        in0_CB_tiles = in0_CB_tiles * 2;
    }

    const auto& a_shape_logical =
        operations::experimental::quasar::matmul::utilities::get_matmul_tensor_logical_shape(a, transpose_a);
    const auto in0_last_ktile_w = transpose_a ? 0 : a_shape_logical[-1] % in0_tile.get_width();
    const auto in0_last_ktile_h = transpose_a ? a_shape_logical[-1] % in0_tile.get_width() : 0;
    TT_FATAL(
        in0_last_ktile_w == 0 || in0_last_ktile_h == 0,
        "At most one of in0_last_ktile_w ({}) and in0_last_ktile_h ({}) can be non-zero",
        in0_last_ktile_w,
        in0_last_ktile_h);

    bool extract_shard_sub_blocks = false;
    uint32_t in0_shard_height_in_tiles = 0;
    uint32_t in0_shard_width_in_tiles = 0;
    if (in0_is_sharded) {
        in0_shard_height_in_tiles = in0_tensor.shard_spec()->shape[0] / in0_tile.get_height();
        in0_shard_width_in_tiles = in0_tensor.shard_spec()->shape[1] / in0_tile.get_width();
        // Do a real per-block copy (not point the in0 buffer at L1) when K needs splitting, or when there's more
        // than 1 row-block AND col-block: a row-block's data is needed twice, but advancing lands on the wrong one.
        if (in0_shard_width_in_tiles / in0_block_w > 1 || (in0_num_blocks_y > 1 && in1_num_blocks_x > 1)) {
            extract_shard_sub_blocks = true;
        }
    }
    [[maybe_unused]] uint32_t in2_CB_tiles = in0_block_tiles;

    uint32_t in1_block_tiles = out_block_w * in0_block_w;
    uint32_t in1_CB_tiles = in1_block_tiles;
    if (in1_B * num_blocks > 1) {
        in1_CB_tiles = in1_CB_tiles * 2;
    }

    uint32_t out_block_tiles = out_block_h * out_block_w;
    uint32_t out_shard_tiles = per_core_M * per_core_N;
    uint32_t out_CB_tiles = out_block_tiles;
    if (output_is_sharded) {
        out_CB_tiles = out_shard_tiles;
    }
    uint32_t interm0_CB_tiles = out_block_tiles;

    uint32_t in3_block_tiles = out_block_w;
    uint32_t in3_CB_tiles = in3_block_tiles;

    CoreCoord start_core = sub_device_start_core;

    CoreRangeSet matmul_core_rect(CoreRange(
        start_core,
        CoreCoord(
            start_core.x + compute_with_storage_grid_size.x - 1, start_core.y + compute_with_storage_grid_size.y - 1)));

    uint32_t num_blocks_y = ((M - 1) / per_core_M) + 1;
    uint32_t num_blocks_x = ((N - 1) / per_core_N) + 1;
    uint32_t num_blocks_total = num_blocks_y * num_blocks_x;
    uint32_t num_cores = num_blocks_total;

    constexpr bool row_major = true;
    CoreRangeSet all_cores =
        tt::tt_metal::num_cores_to_corerangeset_in_subcoregrids(start_core, num_cores, matmul_core_rect, row_major);
    CoreRange in1_mcast_receiver_cores_bounding_box = all_cores.bounding_box();
    uint32_t in1_mcast_receiver_num_cores = in1_mcast_receiver_cores_bounding_box.size();

    // Noop-pad set: cores inside the multicast bounding-box rectangle that are NOT real work cores.
    // The in1/bias multicast and the receiver_sem VALID broadcast hit the whole rectangle, so on a
    // ragged grid these "phantom" cores would receive stray writes into un-owned L1. We give them
    // blank kernels that reserve the same in1/bias CBs (self-loop DFB bindings) + semaphores, so the
    // writes land in program-owned buffers. Empty (and thus a no-op) whenever the grid is rectangular
    // (bbox == all_cores) -- e.g. the Quasar 1x1 / 1x2 / 4x8 grids.
    const CoreRangeSet noop_cores = CoreRangeSet(in1_mcast_receiver_cores_bounding_box).subtract(all_cores);

    CoreRange in1_mcast_sender(start_core, start_core);
    CoreRangeSet in1_mcast_receivers;
    if (in1_mcast_receiver_num_cores > 1) {
        auto receiver_start_core = compute_with_storage_grid_size.x > 1 ? CoreCoord{start_core.x + 1, start_core.y}
                                                                        : CoreCoord{start_core.x, start_core.y + 1};
        in1_mcast_receivers = tt::tt_metal::num_cores_to_corerangeset_in_subcoregrids(
            receiver_start_core, num_cores - 1, matmul_core_rect, row_major);
    }

    CoreCoord top_left_core = in1_mcast_receiver_cores_bounding_box.start_coord;
    CoreCoord bottom_right_core = in1_mcast_receiver_cores_bounding_box.end_coord;
    auto top_left_core_physical = device.worker_core_from_logical_core(top_left_core);
    auto bottom_right_core_physical = device.worker_core_from_logical_core(bottom_right_core);

    const auto& a_padded_shape =
        operations::experimental::quasar::matmul::utilities::get_matmul_tensor_padded_shape(a, transpose_a);
    const uint32_t M_per_batch = a_padded_shape[-2] / in0_tile.get_height();
    const auto [in0_tensor_stride_w, in0_tensor_stride_h] =
        operations::experimental::quasar::matmul::utilities::get_in0_transpose_strides(M, M_per_batch, transpose_a, K);
    const auto in0_tensor_next_block_stride = in0_block_w * in0_tensor_stride_w;
    const auto in0_tensor_next_h_dim_block_stride = in0_block_h * in0_tensor_stride_h;
    const auto in0_tensor_start_tile_id_stride = per_core_M * in0_tensor_stride_h;

    const auto in1_tensor_stride_w = transpose_b ? K : 1;
    const auto in1_tensor_stride_h = transpose_b ? 1 : N;
    const auto in1_tensor_next_block_stride = in0_block_w * in1_tensor_stride_h;
    const auto in1_tensor_next_w_dim_block_stride = in1_block_w * in1_tensor_stride_w;
    const auto in1_tensor_start_tile_id_stride = per_core_N * in1_tensor_stride_w;

    const bool reuse_in0_in_CB = (in0_B == 1 && in1_B > 1) && !in0_is_sharded && !output_is_sharded && !bcast_batch &&
                                 !fused_activation.has_value();

    uint32_t in0_num_subblocks = (out_block_h / out_subblock_h);
    uint32_t in0_block_num_tiles = out_subblock_h * in0_block_w * in0_num_subblocks;
    uint32_t in0_subblock_num_tiles = out_subblock_h * in0_block_w;
    uint32_t in1_num_subblocks = (out_block_w / out_subblock_w);
    uint32_t in1_block_num_tiles = out_subblock_w * in0_block_w * in1_num_subblocks;
    uint32_t in1_per_core_w = out_subblock_w * in1_num_subblocks;
    uint32_t out_subblock_num_tiles = out_subblock_h * out_subblock_w;

    // ---- Defines ----
    std::map<std::string, std::string> mm_kernel_defines;
    std::map<std::string, std::string> mm_kernel_in0_sender_defines;
    std::map<std::string, std::string> mm_kernel_in1_sender_writer_defines;
    std::map<std::string, std::string> mm_kernel_in1_receiver_writer_defines;
    if (bias_tensor.has_value()) {
        mm_kernel_defines["FUSE_BIAS"] = "1";
        mm_kernel_in1_sender_writer_defines["FUSE_BIAS"] = "1";
        mm_kernel_in1_receiver_writer_defines["FUSE_BIAS"] = "1";
    }
    if (fused_activation.has_value()) {
        TT_FATAL(
            fused_activation.value().op_type == UnaryOpType::RELU,
            "Quasar 1D matmul fused activation only supports RELU (packer); packer-thread SFPU "
            "activations (SFPU_ACTIVATION) are not supported.");
        mm_kernel_defines["PACK_RELU"] = "1";
    }
    if (packer_l1_acc_en) {
        mm_kernel_defines["PACKER_L1_ACC"] = "1";
    }
    if (fp32_dest_acc_en) {
        mm_kernel_defines["FP32_DEST_ACC_EN"] = "1";
    }
    if (in1_transpose_tile) {
        mm_kernel_defines["IN1_TRANSPOSE_TILE"] = "1";
    }
    if (in0_transpose_tile) {
        mm_kernel_defines["IN0_TRANSPOSE_TILE_PATH"] = "1";
    }
    ttnn::operations::compute_throttle_utils::add_stagger_defines_if_needed(
        device.arch(), num_cores, mm_kernel_defines);
    ttnn::operations::compute_throttle_utils::throttle_mm_perf(
        device.arch(), num_cores, mm_kernel_defines, throttle_level);

    if (in0_is_sharded) {
        mm_kernel_in0_sender_defines["IN0_SHARDED"] = "1";
    }
    // Gate the kernel's dfb::cb_in0_sharded reference to exactly when the DFB is bound below
    // (in0_is_sharded && extract_shard_sub_blocks). IN0_SHARDED alone is broader, so the kernel
    // must key the token off this narrower define instead.
    if (in0_is_sharded && extract_shard_sub_blocks) {
        mm_kernel_in0_sender_defines["EXTRACT_SHARD_SUB_BLOCKS"] = "1";
    }
    if (output_is_sharded) {
        // The in1 writer pops batch * out_shard_tiles tiles in one wait_front/pop_front call, which takes a uint16_t.
        TT_FATAL(
            in0_B * out_shard_tiles <= std::numeric_limits<uint16_t>::max(),
            "matmul_multicore_reuse_mcast_1d: a sharded output of {} tiles per core exceeds the maximum of {} "
            "supported by this program factory",
            in0_B * out_shard_tiles,
            std::numeric_limits<uint16_t>::max());
        mm_kernel_in1_sender_writer_defines["OUT_SHARDED"] = "1";
        mm_kernel_in1_receiver_writer_defines["OUT_SHARDED"] = "1";
    }
    mm_kernel_in0_sender_defines["SKIP_MCAST"] = "1";
    if (in1_mcast_receiver_num_cores == 1) {
        mm_kernel_in1_sender_writer_defines["SKIP_MCAST"] = "1";
    }

    // ---- Tensor parameters ----
    m2::Group<m2::TensorParameter> tensor_parameters = {
        m2::TensorParameter{.unique_id = RO_IN0_TENSOR, .spec = in0_tensor.tensor_spec()},
        m2::TensorParameter{.unique_id = RO_IN1_TENSOR, .spec = in1_tensor.tensor_spec()},
        m2::TensorParameter{.unique_id = RO_OUT_TENSOR, .spec = out_tensor.tensor_spec()},
    };
    if (bias_tensor.has_value()) {
        tensor_parameters.push_back(
            m2::TensorParameter{.unique_id = RO_BIAS_TENSOR, .spec = bias_tensor->tensor_spec()});
    }

    // ---- Dataflow buffers ----
    m2::Group<m2::DataflowBufferSpec> dataflow_buffers;
    {
        m2::DataflowBufferSpec in0_dfb{
            .unique_id = RO_IN0_DFB,
            .entry_size = in0_aligned_tile_size,
            .num_entries = in0_CB_tiles,
            .data_format_metadata = in0_data_format,
            .tile_format_metadata = in0_tile,
        };
        if (in0_is_sharded && !extract_shard_sub_blocks) {
            in0_dfb.borrowed_from = RO_IN0_TENSOR;
        }
        dataflow_buffers.push_back(std::move(in0_dfb));
    }
    // Sparsity scratch DFBs are a single-kernel DMA-landing self-loop (PRODUCER+CONSUMER on one DM
    // kernel), rejected by the Metal 2.0 DM-kernel self-loop validator. This factory never enables
    // sparsity (batchB hardcoded 0; sparse matmul runs through ttnn.sparse_matmul), so the sparsity DFBs/
    // bindings, the sparsity TensorParameter, and the kernels' SPARSITY-gated cb_sparsity / tensor::sparsity
    // usage are absent. To enable sparsity here, flip sparsity_enabled, define
    // SPARSITY on the senders, declare a sparsity TensorParameter bound to the real sparsity tensor
    // (never an alias of an io tensor: the mesh adapter resolves each binding to its own tensor slot),
    // and replace the self-loop with a scratchpad/LocalTensorAccessor.
    const bool sparsity_enabled = false;
    if (sparsity_enabled) {
        dataflow_buffers.push_back(m2::DataflowBufferSpec{
            .unique_id = RO_SPARSITY_DFB,
            .entry_size = in0_single_tile_size,
            .num_entries = 1,
            .data_format_metadata = in0_data_format,
            .tile_format_metadata = in0_tile,
        });
        dataflow_buffers.push_back(m2::DataflowBufferSpec{
            .unique_id = RO_SPARSITY_IN1_DFB,
            .entry_size = in0_single_tile_size,
            .num_entries = 1,
            .data_format_metadata = in0_data_format,
            .tile_format_metadata = in0_tile,
        });
    }
    // in0 sharded + extract_shard_sub_blocks: the resident shard is read by L1 base address from a
    // local TensorAccessor over the in0 tensor in the sender kernel (no borrowed self-loop CB), so no
    // DataflowBuffer is needed here.
    {
        m2::DataflowBufferSpec in1_dfb{
            .unique_id = RO_IN1_DFB,
            .entry_size = in1_aligned_tile_size,
            .num_entries = in1_CB_tiles,
            .data_format_metadata = in1_data_format,
            .tile_format_metadata = in1_tile,
        };
        dataflow_buffers.push_back(std::move(in1_dfb));
    }

    const bool separate_out_interm = do_not_inplace_interm0_out_CB || (interm0_data_format != output_data_format) ||
                                     (untilize_out && (in1_num_subblocks > 1));
    {
        m2::DataflowBufferSpec out_dfb{
            .unique_id = RO_OUT_DFB,
            .entry_size = output_single_tile_size,
            .num_entries = out_CB_tiles,
            .data_format_metadata = output_data_format,
            .tile_format_metadata = output_tile,
        };
        if (output_is_sharded) {
            out_dfb.borrowed_from = RO_OUT_TENSOR;
        }
        m2::DataflowBufferSpec interm0_dfb{
            .unique_id = RO_INTERM0_DFB,
            .entry_size = interm0_single_tile_size,
            .num_entries = interm0_CB_tiles,
            .data_format_metadata = interm0_data_format,
            .tile_format_metadata = output_tile,
        };
        if (!separate_out_interm) {
            out_dfb.advanced_options.alias_with = {RO_INTERM0_DFB};
            interm0_dfb.advanced_options.alias_with = {RO_OUT_DFB};
            if (output_is_sharded) {
                interm0_dfb.borrowed_from = RO_OUT_TENSOR;
            }
        }
        dataflow_buffers.push_back(std::move(out_dfb));
        dataflow_buffers.push_back(std::move(interm0_dfb));
    }
    if (bias_tensor.has_value()) {
        const uint32_t bias_aligned_tile_size =
            operations::experimental::quasar::matmul::utilities::get_interleaved_tile_stride(bias_single_tile_size);
        dataflow_buffers.push_back(m2::DataflowBufferSpec{
            .unique_id = RO_BIAS_DFB,
            .entry_size = bias_aligned_tile_size,
            .num_entries = in3_CB_tiles,
            .data_format_metadata = bias_data_format,
            .tile_format_metadata = bias_tile,
        });
    }
    if (in0_transpose_tile) {
        dataflow_buffers.push_back(m2::DataflowBufferSpec{
            .unique_id = RO_IN0_TRANSPOSE_DFB,
            .entry_size = in0_aligned_tile_size,
            .num_entries = in0_CB_tiles,
            .data_format_metadata = in0_data_format,
            .tile_format_metadata = in0_tile,
        });
    }

    // ---- Semaphores. in0_sender SKIP_MCASTs here but still binds in0 sender/receiver; in1 mcast uses
    // in1 sender/receiver. The in1 sems span the multicast bounding box (== all_cores on a rectangular
    // grid; includes the bbox-only noop-pad cores on a ragged grid) so the receiver_sem VALID
    // broadcast lands in program-owned L1 on every core the multicast rectangle touches. ----
    m2::Group<m2::SemaphoreSpec> semaphores = {
        m2::SemaphoreSpec{.unique_id = RO_IN0_SENDER_SEM, .target_nodes = all_cores},
        m2::SemaphoreSpec{.unique_id = RO_IN0_RECEIVER_SEM, .target_nodes = all_cores},
        m2::SemaphoreSpec{
            .unique_id = RO_IN1_SENDER_SEM, .target_nodes = CoreRangeSet(in1_mcast_receiver_cores_bounding_box)},
        m2::SemaphoreSpec{
            .unique_id = RO_IN1_RECEIVER_SEM, .target_nodes = CoreRangeSet(in1_mcast_receiver_cores_bounding_box)},
    };

    m2::ComputeHardwareConfig compute_hw_config = ttnn::to_compute_hardware_config(ttnn::ComputeKernelConfig{
        .math_fidelity = math_fidelity,
        .math_approx_mode = math_approx_mode,
        .fp32_dest_acc_en = fp32_dest_acc_en,
        .dst_full_sync_en = false});
    // With a 32-bit DST every consumed 32-bit DFB needs an explicit unpack mode, and cb_intermed0 holds 32-bit
    // partials under fp32 accumulation. UnpackToDest reloads them between K blocks without the TF32 rounding of
    // SrcA; the kernel wraps the copy in tile_regs_borrow/return. A fused bias add reads the partials as an FPU
    // SrcA operand, which UnpackToDest cannot feed, so with a bias they stay UnpackToSrc (TF32 reload) until the
    // bias path reads an alias DFB like the WH/BH factories (#50250, #67010).
    const bool interm0_is_32bit = interm0_data_format == tt::DataFormat::Float32 ||
                                  interm0_data_format == tt::DataFormat::Int32 ||
                                  interm0_data_format == tt::DataFormat::UInt32;
    if (fp32_dest_acc_en && interm0_is_32bit) {
        compute_hw_config.unpack_modes.emplace(
            RO_INTERM0_DFB, bias_tensor.has_value() ? m2::UnpackMode::UnpackToSrc : m2::UnpackMode::UnpackToDest);
    }

    // The in1 sender multicasts weights/bias over a dest rectangle whose start/end are swapped based
    // on in1_noc (below). The in1 sender/receiver writer kernels MUST issue NoC ops on that same NOC,
    // or the rectangle is inverted for the actual NOC and the multicast degenerates (delivering only
    // to the corner cores -> receivers never get VALID -> hang). The legacy descriptor pins
    // in1 writers to RISCV_0 + in1_noc; mirror that here instead of leaving the NOC to the role hint.
    const tt_metal::NOC in1_noc = tt::tt_metal::detail::preferred_noc_for_dram_read(device.arch());
    // in0 sender is pinned to RISCV_1 + in0_noc (below). Leaving it to a plain READER role hint resolves to
    // NOC_0, which collides with the in1 sender/receiver writers (RISCV_0 + in1_noc == NOC_0 on WH): both
    // become dedicated-NOC DM kernels on NOC_0 on the same core, which the program-spec validator rejects
    // (noc_inserted) and which hangs the device. in0_noc (DRAM-write pref) is the opposite NOC of in1_noc
    // (DRAM-read pref), so this gives them distinct NOCs. Mirrors the mcast_in0 factory / legacy descriptor.
    const tt_metal::NOC in0_noc = tt::tt_metal::detail::preferred_noc_for_dram_write(device.arch());

    m2::Group<m2::KernelSpec> kernels;

    // in0 sender (SKIP_MCAST; on all_cores). Uses the sender_padding fork.
    {
        std::vector<m2::DFBBinding> b = {
            m2::DFBBinding{
                .dfb_spec_name = RO_IN0_DFB, .accessor_name = "cb_in0", .endpoint_type = m2::DFBEndpointType::PRODUCER},
        };
        if (sparsity_enabled) {
            // Sparsity scratch self-loop — gated off (kernels build without SPARSITY so they do
            // not reference dfb::cb_sparsity).
            b.push_back(m2::DFBBinding{
                .dfb_spec_name = RO_SPARSITY_DFB,
                .accessor_name = "cb_sparsity",
                .endpoint_type = m2::DFBEndpointType::PRODUCER});
            b.push_back(m2::DFBBinding{
                .dfb_spec_name = RO_SPARSITY_DFB,
                .accessor_name = "cb_sparsity",
                .endpoint_type = m2::DFBEndpointType::CONSUMER});
        }
        // in0 sharded + extract reads its resident shard via tensor::in0 in the sender kernel, so it
        // needs no extra DFB bindings here (only cb_in0 above, the mcast staging buffer).
        kernels.push_back(m2::KernelSpec{
            .unique_id = RO_IN0_SENDER_KERNEL,
            .source = std::filesystem::path(IN0_SENDER_PADDING_KERNEL_PATH),
            .compiler_options = {.defines = to_m2_defines(mm_kernel_in0_sender_defines)},
            .dfb_bindings = std::move(b),
            .semaphore_bindings =
                {
                    m2::SemaphoreBinding{.semaphore_spec_name = RO_IN0_SENDER_SEM, .accessor_name = "in0_sender"},
                    m2::SemaphoreBinding{.semaphore_spec_name = RO_IN0_RECEIVER_SEM, .accessor_name = "in0_receiver"},
                },
            .tensor_bindings =
                {
                    m2::TensorBinding{.tensor_parameter_name = RO_IN0_TENSOR, .accessor_name = "in0"},
                },
            .compile_time_args =
                {
                    {"in0_tensor_stride_w", (uint32_t)in0_tensor_stride_w},
                    {"in0_tensor_stride_h", (uint32_t)in0_tensor_stride_h},
                    {"in0_tensor_next_inner_dim_block_stride", (uint32_t)in0_tensor_next_block_stride},
                    {"in0_tensor_next_h_dim_block_stride", (uint32_t)in0_tensor_next_h_dim_block_stride},
                    {"in0_block_w", in0_block_w},
                    {"in0_block_h", in0_block_h},
                    {"in0_block_num_tiles", in0_block_w * in0_block_h},
                    {"in0_last_ktile_w", (uint32_t)in0_last_ktile_w},
                    {"in0_last_ktile_h", (uint32_t)in0_last_ktile_h},
                    {"extract_shard_sub_blocks", (uint32_t)extract_shard_sub_blocks},
                    {"shard_width_in_tiles", in0_shard_width_in_tiles},
                    {"shard_height_in_tiles", in0_shard_height_in_tiles},
                    {"num_blocks_inner_dim", num_blocks},
                    {"num_blocks_w_dim", out_num_blocks_x},
                    {"num_blocks_h_dim", out_num_blocks_y},
                    {"in0_mcast_num_dests", 0u},
                    {"in0_mcast_num_cores", 0u},
                    {"MtKt", M * K},
                    {"in0_B", in0_B},
                    {"in1_B", in1_B},
                    {"in0_reuse_in_CB", (uint32_t)reuse_in0_in_CB},
                    {"batchB", 0u},
                    {"sparsity_pagesize", 0u},
                    {"bcast_A", 1u},
                    {"get_batch_from_reader", 0u},
                    {"fuse_op", (uint32_t)(fuse_op)},
                    {"num_batch_compute", 0u},
                },
            .runtime_arg_schema =
                {.runtime_arg_names =
                     {
                         "in0_tensor_start_tile_id",
                         "in0_mcast_dest_noc_start_x",
                         "in0_mcast_dest_noc_start_y",
                         "in0_mcast_dest_noc_end_x",
                         "in0_mcast_dest_noc_end_y",
                         "last_block_h",
                         "sparsity_addr",
                     }},
            // Pin RISCV_1 + in0_noc (not a plain READER hint -> NOC_0) so this does not collide with the
            // in1 sender writer on NOC_0. See the in0_noc comment above.
            .hw_config = CMAKE_UNIQUE_NAMESPACE::make_datamovement_hardware_config(
                device.arch(),
                tt::tt_metal::DataMovementProcessor::RISCV_1,
                in0_noc,
                /*disable_dfb_implicit_sync_for_all=*/true),
        });
    }

    // in1 sender writer (on the single in1 sender core).
    {
        std::vector<m2::DFBBinding> b = {
            m2::DFBBinding{
                .dfb_spec_name = RO_IN1_DFB, .accessor_name = "cb_in1", .endpoint_type = m2::DFBEndpointType::PRODUCER},
            m2::DFBBinding{
                .dfb_spec_name = RO_OUT_DFB, .accessor_name = "cb_out", .endpoint_type = m2::DFBEndpointType::CONSUMER},
        };
        if (sparsity_enabled) {
            // Sparsity scratch self-loop — gated off (kernel builds without SPARSITY so it does
            // not reference dfb::cb_sparsity).
            b.push_back(m2::DFBBinding{
                .dfb_spec_name = RO_SPARSITY_IN1_DFB,
                .accessor_name = "cb_sparsity",
                .endpoint_type = m2::DFBEndpointType::PRODUCER});
            b.push_back(m2::DFBBinding{
                .dfb_spec_name = RO_SPARSITY_IN1_DFB,
                .accessor_name = "cb_sparsity",
                .endpoint_type = m2::DFBEndpointType::CONSUMER});
        }
        std::vector<m2::TensorBinding> tb = {
            m2::TensorBinding{.tensor_parameter_name = RO_IN1_TENSOR, .accessor_name = "in1"},
            m2::TensorBinding{.tensor_parameter_name = RO_OUT_TENSOR, .accessor_name = "out"},
        };
        if (bias_tensor.has_value()) {
            b.push_back(m2::DFBBinding{
                .dfb_spec_name = RO_BIAS_DFB,
                .accessor_name = "cb_bias",
                .endpoint_type = m2::DFBEndpointType::PRODUCER});
            tb.push_back(m2::TensorBinding{.tensor_parameter_name = RO_BIAS_TENSOR, .accessor_name = "bias"});
        }
        m2::KernelSpec::CompileTimeArgs cta = {
            {"in1_tensor_stride_w", (uint32_t)in1_tensor_stride_w},
            {"in1_tensor_stride_h", (uint32_t)in1_tensor_stride_h},
            {"in1_tensor_next_block_stride", (uint32_t)in1_tensor_next_block_stride},
            {"in1_tensor_next_w_dim_block_stride", (uint32_t)in1_tensor_next_w_dim_block_stride},
            {"in1_block_w", in1_block_w},
            {"in1_block_h", in0_block_w},
            {"in1_block_num_tiles", in1_block_w * in0_block_w},
            {"num_blocks_inner_dim", num_blocks},
            {"num_blocks_w_dim", out_num_blocks_x},
            {"num_blocks_h_dim", out_num_blocks_y},
            {"in1_mcast_num_dests", num_cores - 1},
            {"in1_mcast_num_cores", in1_mcast_receiver_num_cores - 1},
            {"KtNt", K * N},
            {"batch", reuse_in0_in_CB ? in1_B : in0_B},
            {"out_block_num_tiles", out_block_tiles},
            {"bcast_B", (uint32_t)bcast_batch},
            {"batchB", 0u},
            {"sparsity_pagesize", 0u},
            {"out_tensor_stride_w", 1u},
            {"out_tensor_stride_h", N},
            {"out_tensor_next_subblock_stride_w", out_subblock_w},
            {"out_tensor_next_subblock_stride_h", out_subblock_h * N},
            {"out_tensor_next_w_dim_block_stride", out_block_w},
            {"out_tensor_next_h_dim_block_stride", out_block_h * N},
            {"out_subblock_w", out_subblock_w},
            {"out_subblock_h", out_subblock_h},
            {"out_subblock_tile_count", out_subblock_w * out_subblock_h},
            {"MtNt", M * N},
            {"in3_tensor_stride_w", bias_tensor.has_value() ? 1u : 0u},
            {"fuse_op_all_gather", 0u},
            {"fuse_op_reduce_scatter", 0u},
        };
        m2::Group<std::string> rta_names = {
            "in1_tensor_start_tile_id",
            "in1_mcast_dest_noc_start_x",
            "in1_mcast_dest_noc_start_y",
            "in1_mcast_dest_noc_end_x",
            "in1_mcast_dest_noc_end_y",
            "sparsity_addr",
            "out_tensor_start_tile_id",
            "last_block_w",
            "out_num_nonzero_subblocks_h",
            "out_last_subblock_h",
            "padded_block_tiles_h_skip",
            "out_num_nonzero_subblocks_w",
            "out_last_num_nonzero_subblocks_w",
            "out_last_subblock_w",
            "padded_subblock_tiles_addr_skip",
            "padded_block_tiles_w_skip",
        };
        if (bias_tensor.has_value()) {
            rta_names.push_back("in3_tensor_start_tile_id");
        }
        if (!output_is_sharded) {
            rta_names.push_back("last_num_blocks_w_dim");
        }
        kernels.push_back(m2::KernelSpec{
            .unique_id = RO_IN1_SENDER_WRITER_KERNEL,
            .source = std::filesystem::path(IN1_SENDER_WRITER_KERNEL_PATH),
            .compiler_options = {.defines = to_m2_defines(mm_kernel_in1_sender_writer_defines)},
            .dfb_bindings = std::move(b),
            .semaphore_bindings =
                {
                    m2::SemaphoreBinding{.semaphore_spec_name = RO_IN1_SENDER_SEM, .accessor_name = "in1_sender"},
                    m2::SemaphoreBinding{.semaphore_spec_name = RO_IN1_RECEIVER_SEM, .accessor_name = "in1_receiver"},
                },
            .tensor_bindings = std::move(tb),
            .compile_time_args = std::move(cta),
            .runtime_arg_schema = {.runtime_arg_names = std::move(rta_names)},
            // Pin RISCV_0 + in1_noc (legacy parity): the multicast dest rectangle was swapped for
            // in1_noc, so the mcast must issue on in1_noc or it inverts and degenerates.
            .hw_config = CMAKE_UNIQUE_NAMESPACE::make_datamovement_hardware_config(
                device.arch(),
                tt::tt_metal::DataMovementProcessor::RISCV_0,
                in1_noc,
                /*disable_dfb_implicit_sync_for_all=*/true),
        });
    }

    // in1 receiver writer (on receivers).
    const bool has_in1_receiver = in1_mcast_receivers.num_cores() > 0;
    if (has_in1_receiver) {
        std::vector<m2::DFBBinding> b = {
            m2::DFBBinding{
                .dfb_spec_name = RO_IN1_DFB, .accessor_name = "cb_in1", .endpoint_type = m2::DFBEndpointType::PRODUCER},
            m2::DFBBinding{
                .dfb_spec_name = RO_OUT_DFB, .accessor_name = "cb_out", .endpoint_type = m2::DFBEndpointType::CONSUMER},
        };
        if (bias_tensor.has_value()) {
            b.push_back(m2::DFBBinding{
                .dfb_spec_name = RO_BIAS_DFB,
                .accessor_name = "cb_bias",
                .endpoint_type = m2::DFBEndpointType::PRODUCER});
        }
        m2::KernelSpec::CompileTimeArgs cta = {
            {"in1_block_num_tiles", in1_block_w * in0_block_w},
            {"num_blocks_inner_dim", num_blocks},
            {"num_blocks_w_dim", out_num_blocks_x},
            {"num_blocks_h_dim", out_num_blocks_y},
            {"batch", reuse_in0_in_CB ? in1_B : in0_B},
            {"out_block_num_tiles", out_block_tiles},
            {"out_tensor_stride_w", 1u},
            {"out_tensor_stride_h", N},
            {"out_tensor_next_subblock_stride_w", out_subblock_w},
            {"out_tensor_next_subblock_stride_h", out_subblock_h * N},
            {"out_tensor_next_w_dim_block_stride", out_block_w},
            {"out_tensor_next_h_dim_block_stride", out_block_h * N},
            {"out_subblock_w", out_subblock_w},
            {"out_subblock_h", out_subblock_h},
            {"out_subblock_tile_count", out_subblock_w * out_subblock_h},
            {"MtNt", M * N},
            {"in3_block_w", bias_tensor.has_value() ? in1_block_w : 0u},
            {"fuse_op_reduce_scatter", 0u},
        };
        // The kernel reads last_num_blocks_h_dim/last_num_blocks_w_dim only under
        // #ifndef OUT_SHARDED, and the run-args below add them only when !output_is_sharded.
        // The schema must match (output_is_sharded == output.is_sharded(), true for
        // height/width/block sharded) or the per-node named-RTA count check fails.
        m2::Group<std::string> in1_recv_rta_names = {
            "in1_mcast_sender_noc_x",
            "in1_mcast_sender_noc_y",
            "out_tensor_start_tile_id",
            "out_num_nonzero_subblocks_h",
            "out_last_num_nonzero_subblocks_h",
            "out_last_subblock_h",
            "padded_block_tiles_h_skip",
            "out_num_nonzero_subblocks_w",
            "out_last_num_nonzero_subblocks_w",
            "out_last_subblock_w",
            "padded_subblock_tiles_addr_skip",
            "padded_block_tiles_w_skip",
        };
        if (!output_is_sharded) {
            in1_recv_rta_names.push_back("last_num_blocks_h_dim");
            in1_recv_rta_names.push_back("last_num_blocks_w_dim");
        }
        kernels.push_back(m2::KernelSpec{
            .unique_id = RO_IN1_RECEIVER_WRITER_KERNEL,
            .source = std::filesystem::path(IN1_RECEIVER_WRITER_KERNEL_PATH),
            .compiler_options = {.defines = to_m2_defines(mm_kernel_in1_receiver_writer_defines)},
            .dfb_bindings = std::move(b),
            .semaphore_bindings =
                {
                    m2::SemaphoreBinding{.semaphore_spec_name = RO_IN1_SENDER_SEM, .accessor_name = "in1_sender"},
                    m2::SemaphoreBinding{.semaphore_spec_name = RO_IN1_RECEIVER_SEM, .accessor_name = "in1_receiver"},
                },
            .tensor_bindings =
                {
                    m2::TensorBinding{.tensor_parameter_name = RO_OUT_TENSOR, .accessor_name = "out"},
                },
            .compile_time_args = std::move(cta),
            .runtime_arg_schema = {.runtime_arg_names = std::move(in1_recv_rta_names)},
            // Pin RISCV_0 + in1_noc (legacy parity) so the receiver's NoC ops use the same NOC as
            // the sender's multicast geometry.
            .hw_config = CMAKE_UNIQUE_NAMESPACE::make_datamovement_hardware_config(
                device.arch(),
                tt::tt_metal::DataMovementProcessor::RISCV_0,
                in1_noc,
                /*disable_dfb_implicit_sync_for_all=*/true),
        });
    }

    // compute (on all_cores).
    kernels.push_back(make_compute_kernel(
        in0_block_w,
        in0_num_subblocks,
        in0_block_num_tiles,
        in0_subblock_num_tiles,
        in1_num_subblocks,
        in1_block_num_tiles,
        in1_per_core_w,
        num_blocks,
        out_num_blocks_x,
        out_num_blocks_y,
        out_subblock_h,
        out_subblock_w,
        out_subblock_num_tiles,
        reuse_in0_in_CB ? in1_B : in0_B,
        out_block_tiles,
        untilize_out,
        in0_transpose_tile,
        bias_tensor.has_value(),
        in1_per_core_w,
        row_broadcast_bias,
        mm_kernel_defines,
        compute_hw_config));

    // ---- Work units ----
    m2::Group<m2::WorkUnitSpec> work_units;
    work_units.push_back(m2::WorkUnitSpec{
        .name = "wu_sender",
        .kernels = {RO_IN0_SENDER_KERNEL, RO_IN1_SENDER_WRITER_KERNEL, RO_COMPUTE_KERNEL},
        .target_nodes = CoreRangeSet(in1_mcast_sender),
    });
    if (has_in1_receiver) {
        work_units.push_back(m2::WorkUnitSpec{
            .name = "wu_receiver",
            .kernels = {RO_IN0_SENDER_KERNEL, RO_IN1_RECEIVER_WRITER_KERNEL, RO_COMPUTE_KERNEL},
            .target_nodes = in1_mcast_receivers,
        });
    }

    // ---- Noop-pad the multicast bounding box (ragged-grid hardening; no-op when rectangular) ----
    // Blank kernels on the phantom cores (bbox - work cores) that RESERVE the in1/bias CBs via inert
    // self-loop DFB bindings, so the in1/bias multicast writes land in program-owned L1. They run on
    // all three programmable RISCs (BNT) so the cores complete normally. They do NOT bump the in1
    // sender semaphore, so in1_mcast_num_dests (real receivers) is unchanged.
    if (noop_cores.num_cores() > 0) {
        // Reserve in1/bias CBs on the phantom cores via inert self-loop DFB bindings. The bindings
        // must match the kind of each DFB role program-wide (program_spec.cpp:1134): the real in1/bias
        // PRODUCER is the DM writer and the CONSUMER is compute, so split the self-loop accordingly --
        // PRODUCER on the DM noop kernel, CONSUMER on the compute noop kernel.
        std::vector<m2::DFBBinding> noop_dm_dfb = {
            m2::DFBBinding{
                .dfb_spec_name = RO_IN1_DFB, .accessor_name = "cb_in1", .endpoint_type = m2::DFBEndpointType::PRODUCER},
        };
        std::vector<m2::DFBBinding> noop_compute_dfb = {
            m2::DFBBinding{
                .dfb_spec_name = RO_IN1_DFB, .accessor_name = "cb_in1", .endpoint_type = m2::DFBEndpointType::CONSUMER},
        };
        if (bias_tensor.has_value()) {
            noop_dm_dfb.push_back(m2::DFBBinding{
                .dfb_spec_name = RO_BIAS_DFB,
                .accessor_name = "cb_bias",
                .endpoint_type = m2::DFBEndpointType::PRODUCER});
            noop_compute_dfb.push_back(m2::DFBBinding{
                .dfb_spec_name = RO_BIAS_DFB,
                .accessor_name = "cb_bias",
                .endpoint_type = m2::DFBEndpointType::CONSUMER});
        }
        kernels.push_back(m2::KernelSpec{
            .unique_id = RO_NOOP_BRISC_KERNEL,
            .source = std::filesystem::path(NOOP_DM_KERNEL_PATH),
            .dfb_bindings = std::move(noop_dm_dfb),
            .hw_config = CMAKE_UNIQUE_NAMESPACE::make_datamovement_hardware_config(
                device.arch(),
                tt::tt_metal::DataMovementProcessor::RISCV_0,
                in1_noc,
                /*disable_dfb_implicit_sync_for_all=*/true),
        });
        kernels.push_back(m2::KernelSpec{
            .unique_id = RO_NOOP_NCRISC_KERNEL,
            .source = std::filesystem::path(NOOP_DM_KERNEL_PATH),
            // RISCV_1 + in0_noc (not in1_noc): the BRISC noop above is RISCV_0 + in1_noc (== NOC_0 on WH), so
            // pinning both to in1_noc puts two dedicated-NOC DM kernels on NOC_0 on the same noop core, which
            // the program-spec validator rejects (noc_inserted). in0_noc is the opposite NOC -> distinct.
            // Mirrors the worker-core split (in0 reader on in0_noc, in1 writer on in1_noc).
            .hw_config = CMAKE_UNIQUE_NAMESPACE::make_datamovement_hardware_config(
                device.arch(),
                tt::tt_metal::DataMovementProcessor::RISCV_1,
                in0_noc,
                /*disable_dfb_implicit_sync_for_all=*/true),
        });
        // The noop compute does not bind the partials DFB, and unpack_modes may only name bound DFBs.
        m2::ComputeHardwareConfig noop_compute_hw_config = compute_hw_config;
        noop_compute_hw_config.unpack_modes.erase(RO_INTERM0_DFB);
        // It does consume in1 (and bias), so with a 32-bit Dest each needs the explicit mode the real compute
        // kernel states for it.
        for (const auto& binding : noop_compute_dfb) {
            noop_compute_hw_config.unpack_modes.emplace(binding.dfb_spec_name, m2::UnpackMode::UnpackToSrc);
        }
        kernels.push_back(m2::KernelSpec{
            .unique_id = RO_NOOP_COMPUTE_KERNEL,
            .source = std::filesystem::path(NOOP_COMPUTE_KERNEL_PATH),
            .dfb_bindings = std::move(noop_compute_dfb),
            .hw_config = std::move(noop_compute_hw_config),
        });
        work_units.push_back(m2::WorkUnitSpec{
            .name = "wu_noop",
            .kernels = {RO_NOOP_BRISC_KERNEL, RO_NOOP_NCRISC_KERNEL, RO_NOOP_COMPUTE_KERNEL},
            .target_nodes = noop_cores,
        });
    }

    // ---- Per-core runtime args ----
    uint32_t last_per_core_M = M % per_core_M == 0 ? per_core_M : M % per_core_M;
    uint32_t last_out_block_h = last_per_core_M % out_block_h == 0 ? out_block_h : last_per_core_M % out_block_h;
    uint32_t last_out_num_blocks_h = ((last_per_core_M - 1) / out_block_h) + 1;
    uint32_t last_block_num_nonzero_subblocks_h = ((last_out_block_h - 1) / out_subblock_h) + 1;
    uint32_t last_subblock_of_last_block_h =
        last_out_block_h % out_subblock_h == 0 ? out_subblock_h : last_out_block_h % out_subblock_h;
    uint32_t last_block_padded_block_tiles_h_skip =
        (out_block_h / out_subblock_h - last_block_num_nonzero_subblocks_h) * (out_block_w * out_subblock_h);

    // W-dim padding parameters for the last block in X (ported from tt-metal PR #48923). Without these,
    // the receiver-writer emits full per_core_N-wide writes for the last X block when N % per_core_N != 0,
    // -> OOB writes past the tensor extent on the far banks (can hang). The 2D factory already handles this.
    uint32_t last_per_core_N = N % per_core_N == 0 ? per_core_N : N % per_core_N;
    uint32_t last_out_block_w = last_per_core_N % out_block_w == 0 ? out_block_w : last_per_core_N % out_block_w;
    uint32_t last_block_num_nonzero_subblocks_w = ((last_out_block_w - 1) / out_subblock_w) + 1;
    uint32_t last_subblock_of_last_block_w =
        last_out_block_w % out_subblock_w == 0 ? out_subblock_w : last_out_block_w % out_subblock_w;
    uint32_t last_block_padded_subblock_tiles_addr_skip =
        output_single_tile_size * (out_subblock_w - last_subblock_of_last_block_w);
    uint32_t last_block_padded_block_tiles_w_skip =
        (out_subblock_w * out_subblock_h) * (out_block_w / out_subblock_w - last_block_num_nonzero_subblocks_w);

    CoreCoord start_core_noc = bottom_right_core_physical;
    CoreCoord end_core_noc = top_left_core_physical;
    // in1_noc is defined above (hoisted before kernel creation so the in1 writers pin the same NOC).
    // A multicast rectangle must be specified with start <= end. Two arch paths (see the in0 note above):
    //  * WH/BH: an in1 NOC_0 multicast runs high->low, so swap start/end (unchanged).
    //  * Quasar (single NOC, non-torus): force ascending via component-wise min/max regardless of NOC,
    //    else the reversed [max..min] rectangle hangs the sender on mcast acks. (#48552)
    if (device.arch() == tt::ARCH::QUASAR) {
        CoreCoord lo = {std::min(start_core_noc.x, end_core_noc.x), std::min(start_core_noc.y, end_core_noc.y)};
        CoreCoord hi = {std::max(start_core_noc.x, end_core_noc.x), std::max(start_core_noc.y, end_core_noc.y)};
        start_core_noc = lo;
        end_core_noc = hi;
    } else if (in1_noc == tt::tt_metal::NOC::NOC_0) {
        std::swap(start_core_noc, end_core_noc);
    }

    m2::ProgramRunArgs run_args;
    m2::KernelRunArgs in0_sender_run_args{.kernel = RO_IN0_SENDER_KERNEL};
    m2::KernelRunArgs in1_sender_writer_run_args{.kernel = RO_IN1_SENDER_WRITER_KERNEL};
    m2::KernelRunArgs in1_receiver_writer_run_args{.kernel = RO_IN1_RECEIVER_WRITER_KERNEL};

    const auto& cores = corerange_to_cores(all_cores, std::nullopt, row_major);
    for (uint32_t i = 0; i < num_cores; ++i) {
        const auto& core = cores[i];
        uint32_t output_idx_x = i / num_blocks_y;
        uint32_t output_idx_y = i % num_blocks_y;

        if (core == start_core) {
            m2::KernelRunArgs::RuntimeArgValues& in1_sender_writer_rtas = in1_sender_writer_run_args.runtime_arg_values;
            m2::AddRuntimeArgsForNode(
                in1_sender_writer_rtas,
                core,
                {
                    {"in1_tensor_start_tile_id", (uint32_t)in1_tensor_start_tile_id_stride * output_idx_x},
                    {"in1_mcast_dest_noc_start_x", (uint32_t)start_core_noc.x},
                    {"in1_mcast_dest_noc_start_y", (uint32_t)start_core_noc.y},
                    {"in1_mcast_dest_noc_end_x", (uint32_t)end_core_noc.x},
                    {"in1_mcast_dest_noc_end_y", (uint32_t)end_core_noc.y},
                    {"sparsity_addr", 0u},
                    {"out_tensor_start_tile_id",
                     ((uint32_t)output_idx_x * per_core_N) + (output_idx_y * per_core_M * N)},
                    {"last_block_w", out_block_w},
                    {"out_num_nonzero_subblocks_h", out_block_h / out_subblock_h},
                    {"out_last_subblock_h", out_subblock_h},
                    {"padded_block_tiles_h_skip", 0u},
                    {"out_num_nonzero_subblocks_w", out_block_w / out_subblock_w},
                    {"out_last_num_nonzero_subblocks_w", out_block_w / out_subblock_w},
                    {"out_last_subblock_w", out_subblock_w},
                    {"padded_subblock_tiles_addr_skip", 0u},
                    {"padded_block_tiles_w_skip", 0u},
                });
            if (bias_tensor.has_value()) {
                in1_sender_writer_rtas["in3_tensor_start_tile_id"][core] = (uint32_t)per_core_N * output_idx_x;
            }
            if (!output_is_sharded) {
                in1_sender_writer_rtas["last_num_blocks_w_dim"][core] = out_num_blocks_x;
            }
        } else if (has_in1_receiver) {
            m2::KernelRunArgs::RuntimeArgValues& in1_receiver_writer_rtas =
                in1_receiver_writer_run_args.runtime_arg_values;
            m2::AddRuntimeArgsForNode(
                in1_receiver_writer_rtas,
                core,
                {
                    {"in1_mcast_sender_noc_x", (uint32_t)top_left_core_physical.x},
                    {"in1_mcast_sender_noc_y", (uint32_t)top_left_core_physical.y},
                    {"out_tensor_start_tile_id",
                     ((uint32_t)output_idx_x * per_core_N) + (output_idx_y * per_core_M * N)},
                });
            {
                // H-dim tail depends on output_idx_y == num_blocks_y - 1; W-dim tail depends on
                // output_idx_x == num_blocks_x - 1. Independent (PR #48923).
                bool last_y = (output_idx_y == num_blocks_y - 1);
                bool last_x = (output_idx_x == num_blocks_x - 1);
                m2::AddRuntimeArgsForNode(
                    in1_receiver_writer_rtas,
                    core,
                    {
                        {"out_num_nonzero_subblocks_h", out_block_h / out_subblock_h},
                        {"out_last_num_nonzero_subblocks_h",
                         last_y ? last_block_num_nonzero_subblocks_h : out_block_h / out_subblock_h},
                        {"out_last_subblock_h", last_y ? last_subblock_of_last_block_h : out_subblock_h},
                        {"padded_block_tiles_h_skip", last_y ? last_block_padded_block_tiles_h_skip : 0u},
                        {"out_num_nonzero_subblocks_w", out_block_w / out_subblock_w},
                        {"out_last_num_nonzero_subblocks_w",
                         last_x ? last_block_num_nonzero_subblocks_w : out_block_w / out_subblock_w},
                        {"out_last_subblock_w", last_x ? last_subblock_of_last_block_w : out_subblock_w},
                        {"padded_subblock_tiles_addr_skip", last_x ? last_block_padded_subblock_tiles_addr_skip : 0u},
                        {"padded_block_tiles_w_skip", last_x ? last_block_padded_block_tiles_w_skip : 0u},
                    });
            }
            if (!output_is_sharded) {
                m2::AddRuntimeArgsForNode(
                    in1_receiver_writer_rtas,
                    core,
                    {
                        {"last_num_blocks_h_dim",
                         output_idx_y == num_blocks_y - 1 ? last_out_num_blocks_h : out_num_blocks_y},
                        {"last_num_blocks_w_dim", out_num_blocks_x},
                    });
            }
        }

        m2::KernelRunArgs::RuntimeArgValues& in0_sender_rtas = in0_sender_run_args.runtime_arg_values;
        m2::AddRuntimeArgsForNode(
            in0_sender_rtas,
            core,
            {
                {"in0_tensor_start_tile_id", (uint32_t)in0_tensor_start_tile_id_stride * output_idx_y},
                {"in0_mcast_dest_noc_start_x", 0u},
                {"in0_mcast_dest_noc_start_y", 0u},
                {"in0_mcast_dest_noc_end_x", 0u},
                {"in0_mcast_dest_noc_end_y", 0u},
                {"last_block_h", per_core_M},
                {"sparsity_addr", 0u},
            });
    }

    run_args.kernel_run_args.push_back(std::move(in0_sender_run_args));
    run_args.kernel_run_args.push_back(std::move(in1_sender_writer_run_args));
    if (has_in1_receiver) {
        run_args.kernel_run_args.push_back(std::move(in1_receiver_writer_run_args));
    }

    run_args.tensor_args.emplace(RO_IN0_TENSOR, in0_tensor);
    run_args.tensor_args.emplace(RO_IN1_TENSOR, in1_tensor);
    run_args.tensor_args.emplace(RO_OUT_TENSOR, out_tensor);
    if (bias_tensor.has_value()) {
        run_args.tensor_args.emplace(RO_BIAS_TENSOR, *bias_tensor);
    }

    m2::ProgramSpec spec{
        .name = "matmul_multicore_reuse_mcast_1d_in1",
        .kernels = std::move(kernels),
        .dataflow_buffers = std::move(dataflow_buffers),
        .semaphores = std::move(semaphores),
        .tensor_parameters = std::move(tensor_parameters),
        .work_units = std::move(work_units),
    };

    return ttnn::device_operation::ProgramArtifacts{
        .spec = std::move(spec),
        .run_params = std::move(run_args),
    };
}

}  // namespace CMAKE_UNIQUE_NAMESPACE
}  // namespace

ttnn::device_operation::ProgramArtifacts MatmulMultiCoreReuseMcast1DProgramFactory::create_program_artifacts(
    const ttnn::prim::qsr::MatmulParams& operation_attributes,
    const ttnn::prim::qsr::MatmulInputs& tensor_args,
    std::vector<ttnn::Tensor>& tensor_return_value) {
    using namespace tt;
    using namespace operations::experimental::quasar::matmul::utilities;

    const auto& a = tensor_args.input_tensors.at(0);
    const auto& b = tensor_args.input_tensors.at(1);
    const auto& bias = tensor_args.optional_input_tensors.at(0);
    const auto& output = tensor_return_value.at(0).mesh_tensor();

    TT_FATAL(operation_attributes.bcast_batch.has_value(), "Error: bcast_batch field should have been populated");
    TT_FATAL(operation_attributes.program_config.has_value(), "Error: program_config field should have been populated");
    bool bcast_batch = operation_attributes.bcast_batch.value();
    bool transpose_a = operation_attributes.transpose_a;
    bool transpose_b = operation_attributes.transpose_b;

    auto program_config =
        std::get<operations::experimental::quasar::matmul::MatmulMultiCoreReuseMultiCast1DProgramConfig>(
            operation_attributes.program_config.value());

    auto fuse_batch = program_config.fuse_batch;
    auto in0_block_w = program_config.in0_block_w;
    auto out_subblock_h = program_config.out_subblock_h;
    auto out_subblock_w = program_config.out_subblock_w;
    auto out_block_h = program_config.out_block_h;
    auto out_block_w = program_config.out_block_w;
    auto per_core_M = program_config.per_core_M;
    auto per_core_N = program_config.per_core_N;
    auto mcast_in0 = program_config.mcast_in0;
    auto gather_in0 = program_config.gather_in0;

    TT_FATAL(!gather_in0, "create_program_artifacts does not support gather_in0 mode");

    TT_FATAL(
        operation_attributes.compute_kernel_config.has_value(),
        "Error: compute_kernel_config field should have been populated");
    auto compute_kernel_config = operation_attributes.compute_kernel_config.value();
    auto untilize_out = operation_attributes.untilize_out;

    const auto& a_shape_padded = get_matmul_tensor_padded_shape(a, transpose_a);
    const auto& b_shape_padded = get_matmul_tensor_padded_shape(b, transpose_b);
    const auto in0_tile = get_matmul_tile(a, transpose_a);
    const auto in1_tile = get_matmul_tile(b, transpose_b);

    // cannot use the output tensor tile directly as that might be changed by user override
    const auto output_tile = tt::tt_metal::Tile({in0_tile.get_height(), in1_tile.get_width()});

    // CB dataformats
    const MeshTensor& in0_tensor = a.mesh_tensor();
    tt::DataFormat in0_data_format = tt_metal::datatype_to_dataformat_converter(in0_tensor.dtype());
    const MeshTensor& in1_tensor = b.mesh_tensor();
    tt::DataFormat in1_data_format = tt_metal::datatype_to_dataformat_converter(in1_tensor.dtype());
    tt::DataFormat output_data_format = tt_metal::datatype_to_dataformat_converter(output.dtype());

    ttsl::optional_reference<const MeshTensor> bias_mesh_tensor;
    tt::DataFormat bias_data_format = tt::DataFormat::Bfp8_b;
    if (bias.has_value()) {
        const auto& c = bias.value();
        bias_mesh_tensor = c.mesh_tensor();
        bias_data_format = tt_metal::datatype_to_dataformat_converter(c.dtype());
    }

    const tt_metal::distributed::MeshDevice& device = in0_tensor.device();

    auto [math_fidelity, math_approx_mode, fp32_dest_acc_en, packer_l1_acc, dst_full_sync_en] =
        get_compute_kernel_config_args(device.arch(), compute_kernel_config);
    (void)dst_full_sync_en;

    const auto in0_B = fuse_batch ? 1 : get_batch_size(a_shape_padded);
    const auto in1_B = fuse_batch ? 1 : get_batch_size(b_shape_padded);
    const auto Mt = get_M_dim(a_shape_padded, in0_tile, fuse_batch);
    const auto Kt = get_K_dim(a_shape_padded, in0_tile);
    const auto Nt = get_N_dim(b_shape_padded, in1_tile);

    if (!program_config.allowed_worker_cores.has_value()) {
        log_warning(
            tt::LogOp,
            "MatmulMultiCoreReuseMcast1DProgramFactory::create_program_artifacts: program_config.allowed_worker_cores "
            "not populated; auto-populating from compute_with_storage_grid_size. Callers that bypass "
            "ttnn::prim::qsr::matmul() should invoke "
            "ttnn::operations::experimental::quasar::matmul::normalize_program_config() on the "
            "program config first. This will become a hard error in a future release.");
        program_config.allowed_worker_cores = CoreRangeSet(CoreRange(
            CoreCoord(0, 0),
            CoreCoord(
                program_config.compute_with_storage_grid_size.x - 1,
                program_config.compute_with_storage_grid_size.y - 1)));
    }
    auto grid_size = program_config.allowed_worker_cores.value().bounding_box().grid_size();

    CoreCoord sub_device_start_core = program_config.allowed_worker_cores.value().bounding_box().start_coord;
    if (operation_attributes.sub_device_id.has_value()) {
        auto sd_worker_cores = device.worker_cores(
            tt::tt_metal::HalProgrammableCoreType::TENSIX, operation_attributes.sub_device_id.value());
        auto bbox = sd_worker_cores.bounding_box();
        TT_FATAL(
            sd_worker_cores.num_cores() == bbox.size(),
            "matmul_multicore_reuse_mcast_1d only supports rectangular sub-device worker grids. "
            "Got sub-device worker cores: {} (bounding box: {})",
            sd_worker_cores,
            bbox);
        TT_FATAL(
            bbox.start_coord.x + grid_size.x - 1 <= bbox.end_coord.x &&
                bbox.start_coord.y + grid_size.y - 1 <= bbox.end_coord.y,
            "matmul_multicore_reuse_mcast_1d grid_size {} anchored at sub-device start {} "
            "extends past the sub-device's worker bounding box {}",
            grid_size,
            bbox.start_coord,
            bbox);
        sub_device_start_core = bbox.start_coord;
    }

    if (mcast_in0) {
        return CMAKE_UNIQUE_NAMESPACE::create_program_mcast_in0_artifacts(
            a,
            device,
            math_fidelity,
            fp32_dest_acc_en,
            math_approx_mode,
            packer_l1_acc,
            grid_size,
            ttnn::get_throttle_level(compute_kernel_config),
            in0_B,
            in1_B,
            Mt,
            Nt,
            Kt,
            bcast_batch,
            transpose_a,
            transpose_b,
            in0_block_w,
            out_subblock_h,
            out_subblock_w,
            out_block_h,
            out_block_w,
            per_core_M,
            per_core_N,
            program_config.fused_activation,
            in0_tensor,
            in1_tensor,
            bias_mesh_tensor,
            output,
            in0_tile,
            in1_tile,
            bias.has_value() ? bias->tensor_spec().tile() : output_tile,
            output_tile,
            in0_data_format,
            in1_data_format,
            bias_data_format,
            output_data_format,
            in0_tensor.memory_config().is_sharded(),
            in1_tensor.memory_config().is_sharded(),
            bias.has_value() ? bias->memory_config().is_sharded() : false,
            output.memory_config().is_sharded(),
            untilize_out,
            fused_matmul_bias_row_broadcastable(bias),
            sub_device_start_core);
    }
    return CMAKE_UNIQUE_NAMESPACE::create_program_mcast_in1_artifacts(
        a,
        device,
        math_fidelity,
        fp32_dest_acc_en,
        math_approx_mode,
        packer_l1_acc,
        grid_size,
        ttnn::get_throttle_level(compute_kernel_config),
        in0_B,
        in1_B,
        Mt,
        Nt,
        Kt,
        bcast_batch,
        transpose_a,
        transpose_b,
        in0_block_w,
        out_subblock_h,
        out_subblock_w,
        out_block_h,
        out_block_w,
        per_core_M,
        per_core_N,
        program_config.fused_activation,
        in0_tensor,
        in1_tensor,
        bias_mesh_tensor,
        output,
        in0_tile,
        in1_tile,
        bias.has_value() ? bias->tensor_spec().tile() : output_tile,
        output_tile,
        in0_data_format,
        in1_data_format,
        bias_data_format,
        output_data_format,
        in0_tensor.memory_config().is_sharded(),
        output.memory_config().is_sharded(),
        untilize_out,
        fused_matmul_bias_row_broadcastable(bias),
        sub_device_start_core);
}

MatmulMultiCoreReuseMcast1DProgramFactory::shared_variables_t matmul_multi_core_reuse_mcast_1d_optimized_helper(
    tt_metal::Program& program,
    const Tensor& a,
    const std::vector<Tensor>& b_tensors,
    const std::optional<const Tensor>& bias,
    const std::vector<Tensor>& output_tensors,
    bool broadcast_batch,
    DeviceComputeKernelConfig compute_kernel_config,
    const operations::experimental::quasar::matmul::MatmulProgramConfig& program_config,
    bool untilize_out,
    std::optional<ttnn::experimental::ccl::MatmulFusedOpSignaler>& fused_op_signaler,
    const std::optional<const tt::tt_metal::experimental::GlobalCircularBuffer>& global_cb,
    const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id,
    uint32_t start_cb_index,
    std::optional<CoreRangeSet> restricted_cores) {
    auto config = std::get<operations::experimental::quasar::matmul::MatmulMultiCoreReuseMultiCast1DProgramConfig>(
        program_config);

    if (!config.allowed_worker_cores.has_value()) {
        log_warning(
            tt::LogOp,
            "matmul_multi_core_reuse_mcast_1d_optimized_helper: program_config.allowed_worker_cores not populated; "
            "auto-populating from compute_with_storage_grid_size. Callers that bypass ttnn::prim::qsr::matmul() (e.g. "
            "CCL fused ops) should invoke ttnn::operations::experimental::quasar::matmul::normalize_program_config() "
            "on the program "
            "config first. This will become a hard error in a future release.");
        config.allowed_worker_cores = CoreRangeSet(CoreRange(
            CoreCoord(0, 0),
            CoreCoord(config.compute_with_storage_grid_size.x - 1, config.compute_with_storage_grid_size.y - 1)));
    }
    auto resolved_grid = config.allowed_worker_cores.value().bounding_box().grid_size();

    return matmul_multi_core_reuse_mcast_1d_optimized_(
        program,
        a,
        b_tensors,
        bias,
        output_tensors,
        broadcast_batch,
        /*transpose_a=*/false,
        /*transpose_b=*/false,
        resolved_grid,
        compute_kernel_config,
        ttnn::get_throttle_level(compute_kernel_config),
        config.in0_block_w,
        config.out_subblock_h,
        config.out_subblock_w,
        config.out_block_h,
        config.out_block_w,
        config.per_core_M,
        config.per_core_N,
        config.fuse_batch,
        config.fused_activation,
        config.mcast_in0,
        config.gather_in0,
        config.hop_cores,
        untilize_out,
        fused_op_signaler,
        global_cb,
        config.num_global_cb_receivers,
        sub_device_id,
        start_cb_index,
        std::move(restricted_cores));
}

MatmulMeshWorkloadMultiCoreReuseMcast1DProgramFactory::cached_mesh_workload_t
MatmulMeshWorkloadMultiCoreReuseMcast1DProgramFactory::create_mesh_workload(
    const ttnn::prim::qsr::MatmulParams& attributes,
    const ttnn::MeshCoordinateRangeSet& tensor_coords,
    const ttnn::prim::qsr::MatmulInputs& tensor_args,
    std::vector<ttnn::Tensor>& tensor_return_value) {
    tt::tt_metal::distributed::MeshWorkload workload;
    std::unordered_map<ttnn::MeshCoordinateRange, shared_variables_t> shared_variables;
    for (const auto& mesh_coord_range : tensor_coords.ranges()) {
        for (const auto& mesh_coord : mesh_coord_range) {
            const ttnn::MeshCoordinateRange mesh_coord_range{mesh_coord, mesh_coord};
            auto pc = std::get<operations::experimental::quasar::matmul::MatmulMultiCoreReuseMultiCast1DProgramConfig>(
                attributes.program_config.value());
            if (!pc.allowed_worker_cores.has_value()) {
                log_warning(
                    tt::LogOp,
                    "MatmulMeshWorkloadMultiCoreReuseMcast1DProgramFactory::create_mesh_workload: "
                    "program_config.allowed_worker_cores not populated; auto-populating from "
                    "compute_with_storage_grid_size. Callers that bypass ttnn::prim::qsr::matmul() should invoke "
                    "ttnn::operations::experimental::quasar::matmul::normalize_program_config() on the program config "
                    "first. This will "
                    "become a hard error in a future release.");
                pc.allowed_worker_cores = CoreRangeSet(CoreRange(
                    CoreCoord(0, 0),
                    CoreCoord(pc.compute_with_storage_grid_size.x - 1, pc.compute_with_storage_grid_size.y - 1)));
            }
            auto mesh_grid = pc.allowed_worker_cores.value().bounding_box().grid_size();
            DeviceComputeKernelConfig ckc = attributes.compute_kernel_config.value();
            tt_metal::Program program = tt_metal::CreateProgram(*tensor_args.input_tensors.at(0).device());
            std::optional<ttnn::experimental::ccl::MatmulFusedOpSignaler> empty_signaler = std::nullopt;
            auto b_tensors =
                std::vector<Tensor>{tensor_args.input_tensors.begin() + 1, tensor_args.input_tensors.end()};
            auto shared_vars = matmul_multi_core_reuse_mcast_1d_optimized_(
                program,
                tensor_args.input_tensors.at(0),
                b_tensors,
                tensor_args.optional_input_tensors.at(0),
                tensor_return_value,
                attributes.bcast_batch.value_or(false),
                attributes.transpose_a,
                attributes.transpose_b,
                mesh_grid,
                ckc,
                ttnn::get_throttle_level(ckc),
                pc.in0_block_w,
                pc.out_subblock_h,
                pc.out_subblock_w,
                pc.out_block_h,
                pc.out_block_w,
                pc.per_core_M,
                pc.per_core_N,
                pc.fuse_batch,
                pc.fused_activation,
                pc.mcast_in0,
                pc.gather_in0,
                pc.hop_cores,
                attributes.untilize_out,
                empty_signaler,
                attributes.global_cb,
                pc.num_global_cb_receivers,
                attributes.sub_device_id,
                tt::CBIndex::c_0,
                std::nullopt);
            shared_variables[mesh_coord_range] = std::move(shared_vars);
            workload.add_program(mesh_coord_range, std::move(program));
        }
    }
    return {std::move(workload), std::move(shared_variables)};
}

void MatmulMeshWorkloadMultiCoreReuseMcast1DProgramFactory::override_runtime_arguments(
    cached_mesh_workload_t& cached_workload,
    const ttnn::prim::qsr::MatmulParams& attributes,
    const ttnn::prim::qsr::MatmulInputs& tensor_args,
    std::vector<ttnn::Tensor>& tensor_return_value) {
    for (auto& [mesh_coord_range, program] : cached_workload.workload.get_programs()) {
        MatmulMultiCoreReuseMcast1DProgramFactory::override_runtime_arguments(
            program,
            cached_workload.shared_variables.at(mesh_coord_range),
            attributes,
            tensor_args,
            tensor_return_value);
    }
}

ttnn::device_operation::CachedProgram<MatmulMultiCoreReuseMcast1DProgramFactory::shared_variables_t>
matmul_multi_core_reuse_mcast_1d_optimized_helper(
    tt_metal::Program& program,
    const Tensor& a,
    const std::vector<Tensor>& b_tensors,
    const std::optional<const Tensor>& bias,
    const std::vector<Tensor>& output_tensors,
    bool broadcast_batch,
    DeviceComputeKernelConfig compute_kernel_config,
    const operations::experimental::quasar::matmul::MatmulProgramConfig& program_config,
    bool untilize_out,
    std::optional<ttnn::experimental::ccl::MatmulFusedOpSignaler>& fused_op_signaler,
    const std::optional<const tt::tt_metal::experimental::GlobalCircularBuffer>& global_cb,
    const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id) {
    MatmulMultiCoreReuseMcast1DProgramFactory::shared_variables_t shared_vars =
        matmul_multi_core_reuse_mcast_1d_optimized_helper(
            program,
            a,
            b_tensors,
            bias,
            output_tensors,
            broadcast_batch,
            compute_kernel_config,
            program_config,
            untilize_out,
            fused_op_signaler,
            global_cb,
            sub_device_id,
            tt::CBIndex::c_0,
            std::nullopt);

    return {std::move(program), std::move(shared_vars)};
}

}  // namespace ttnn::prim::qsr
