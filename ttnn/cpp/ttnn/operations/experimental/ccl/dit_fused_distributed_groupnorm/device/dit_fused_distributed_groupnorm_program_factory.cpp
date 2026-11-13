// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "dit_fused_distributed_groupnorm_program_factory.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <limits>
#include <set>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/experimental/metal2_host_api/fabric_connections_spec.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/utils/math.hpp>

#include "ttnn/operations/ccl/ccl_common.hpp"
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"
#include "ttnn/operations/experimental/ccl/dit_fused_norm_common/dit_fused_norm_fabric.hpp"
#include "ttnn/operations/eltwise/unary/common/unary_op_utils.hpp"
#include "ttnn/operations/math.hpp"
#include "ttnn/operations/normalization/groupnorm/device/groupnorm_program_utils.hpp"
#include "ttnn/operations/normalization/groupnorm/groupnorm_grid_utils.hpp"
#include "dit_fused_distributed_groupnorm_device_operation_types.hpp"

using namespace tt::tt_metal;
using namespace tt::constants;

namespace ttnn::experimental::prim {

// Multi-core mcast GroupNorm across the device grid — the on-device reduction is identical to the
// stock ttnn::group_norm mcast path (groupnorm_mcast_program_factory.cpp): cores split into
// num_virtual_cols group-columns × spatial-row stacks; one mcast-group master per column reduces
// its column over the spatial rows, NoC-reads its peers' partials, and Welford-combines them into
// the device-global (mean, var). The ONLY additions for the distributed op are, on the master
// reader: (1) after the intra-device combine and BEFORE the mcast-back, the masters coalesce their
// per-group (mean, var) sub-sticks over one forwarder, ring all-gather every device's stats, and
// Chan-merge them into the GLOBAL (mean, var); (2) the master then mcasts the GLOBAL stat (not the
// device-local one) back to its column. Compute + writer run verbatim on every reduction core and
// are agnostic to sender/receiver role and to whether the stat is device-local or global. At
// ring_size==1 there is no fabric and the result is bit-exact with stock local GroupNorm.
namespace {
namespace CMAKE_UNIQUE_NAMESPACE {
ttnn::device_operation::MeshWorkloadArtifacts::PerCoordProgram build_program(
    const DitFusedDistributedGroupnormParams& args,
    const ttnn::MeshCoordinate& mesh_coordinate,
    const ttnn::MeshCoordinateRange& program_range,
    const DitFusedDistributedGroupnormInputs& tensor_args,
    std::vector<Tensor>& tensor_return_value) {
    Tensor& output_tensor = tensor_return_value.at(0);
    Tensor* stats_dram_tensor = tensor_return_value.size() > 1 ? &tensor_return_value[1] : nullptr;
    const auto& input_tensor = tensor_args.input;
    const auto& gamma = tensor_args.gamma;
    const auto& beta = tensor_args.beta;
    const auto& input_mask = tensor_args.input_mask;

    MeshDevice* device = input_tensor.device();
    auto* mesh_device = input_tensor.device();

    const bool is_local = (args.ring_size <= 1);
    const bool use_mux = !is_local;
    // For input sharded on both mesh axes, a second forwarder exchanges the
    // merged stats over the second axis.
    const bool two_axes = use_mux && args.second_ring_size > 1;
    const uint32_t num_forwarders = use_mux ? (two_axes ? 2u : 1u) : 0u;

    TT_FATAL(input_mask.has_value(), "dit_fused_distributed_groupnorm requires an input_mask (welford GroupNorm)");

    // ------------------------------------------------------------------------
    // Shapes
    // ------------------------------------------------------------------------
    const uint32_t tile_h = TILE_HEIGHT;
    const uint32_t tile_w = TILE_WIDTH;
    const uint32_t datum_size_bytes = 2;  // bfloat16

    const auto& shape = input_tensor.padded_shape();
    const uint32_t num_batches = shape[0];
    const uint32_t H = shape[1] * shape[2] * num_batches;  // folded spatial (per-device shard)
    const uint32_t Ht = H / tile_h;
    const uint32_t W = shape[3];  // channels
    const uint32_t Wt = W / tile_w;
    const uint32_t num_groups = args.num_groups;

    TT_FATAL(num_batches == 1, "dit_fused_distributed_groupnorm currently supports N==1 (got {})", num_batches);
    TT_FATAL(W % tile_w == 0, "channels ({}) must be divisible by {}", W, tile_w);
    TT_FATAL(W % num_groups == 0, "channels ({}) must be divisible by num_groups ({})", W, num_groups);
    TT_FATAL(H % tile_h == 0, "folded HW ({}) must be divisible by {}", H, tile_h);

    const uint32_t num_channels_per_group = W / num_groups;
    const uint32_t num_channels_per_group_mod_tile_w =
        (num_channels_per_group % tile_w == 0) ? tile_w : (num_channels_per_group % tile_w);

    // ------------------------------------------------------------------------
    // Multi-core mcast grid (mirror groupnorm_mcast_program_factory.cpp:118-164)
    // ------------------------------------------------------------------------
    const auto grid_size = device->compute_with_storage_grid_size();
    const CoreRange core_grid({0, 0}, {grid_size.x - 1, grid_size.y - 1});
    const uint32_t max_cores = core_grid.size();

    const uint32_t num_virtual_cols =
        ttnn::operations::normalization::compute_num_virtual_cols(grid_size.x, static_cast<int>(num_groups), W);
    const uint32_t col_rep_max = grid_size.x / num_virtual_cols;  // ≥ 1

    // Spatial-row split. Unlike stock GroupNorm — which fills the whole grid.y and FATALs when the
    // input is too short — the per-device shard height Ht may be small (H is sharded across the
    // cluster). Pick the largest num_virtual_rows that (a) divides Ht, (b) factors as
    // col_replication × num_actual_rows within the grid (col_replication ≤ grid.x/num_virtual_cols,
    // num_actual_rows ≤ grid.y), and (c) leaves a core free for each fabric forwarder. This
    // maximizes
    // the reduction parallelism while keeping per_core_Mt integral. vr==1 is always feasible.
    const uint32_t reduction_core_budget = max_cores - num_forwarders;
    uint32_t num_virtual_rows = 1, num_actual_rows = 1, col_replication = 1;
    for (uint32_t cr = 1; cr <= col_rep_max; ++cr) {
        for (uint32_t nr = 1; nr <= grid_size.y; ++nr) {
            const uint32_t vr = cr * nr;
            if (vr <= Ht && (Ht % vr) == 0 && (num_virtual_cols * vr) <= reduction_core_budget &&
                vr > num_virtual_rows) {
                num_virtual_rows = vr;
                num_actual_rows = nr;
                col_replication = cr;
            }
        }
    }
    const uint32_t num_actual_cols = num_virtual_cols * col_replication;
    const uint32_t num_reduction_cores = num_actual_cols * num_actual_rows;
    TT_FATAL(Ht % num_virtual_rows == 0, "internal: num_virtual_rows ({}) must divide Ht ({})", num_virtual_rows, Ht);

    const uint32_t per_core_Mt = Ht / num_virtual_rows;
    const uint32_t per_core_M = per_core_Mt * tile_h;
    const uint32_t per_core_N = W / num_virtual_cols;
    const uint32_t per_core_Nt = (per_core_N + tile_w - 1) / tile_w;
    const uint32_t num_shards_c = W / per_core_N;  // == num_virtual_cols
    const uint32_t num_groups_per_core = (num_groups > num_shards_c) ? (num_groups / num_shards_c) : 1u;
    const uint32_t num_batches_per_core = 1;         // N == 1
    const uint32_t num_rows_per_group = per_core_M;  // per-core rows per group (N == 1, one batch)

    auto [block_wt, num_groups_per_reset] = ttnn::prim::find_max_tile_span(per_core_N, num_channels_per_group);
    const uint32_t block_ht = per_core_Mt;  // num_batches_per_core == 1
    const uint32_t block_wt_last = (per_core_Nt + num_groups_per_core - 1) / num_groups_per_core;
    const uint32_t input_mask_num_tiles_per_core = block_wt * num_groups_per_core;
    const uint32_t per_core_N_bytes_padded =
        tt::round_up(per_core_N * datum_size_bytes, output_tensor.mesh_buffer().alignment());

    // num_out_blocks: L1 safety net that splits the (now per-core) block height so height-scaled CBs
    // fit L1. With the multi-core split per_core_M is small, so this is typically 1. The stock
    // heuristic is keyed on the whole-tensor volume divided across cores; pass the per-core
    // footprint with a core count of 1 for the same result, then clamp to the block height.
    const uint32_t num_out_blocks =
        std::min(ttnn::prim::groupnorm_heuristic_num_out_blocks(per_core_M * per_core_N, 1u), block_ht);
    TT_FATAL(
        num_out_blocks >= 1 && num_out_blocks <= block_ht,
        "num_out_blocks ({}) must be in [1, block_ht ({})]",
        num_out_blocks,
        block_ht);

    TT_FATAL(num_groups_per_core <= 16, "num_groups_per_core ({}) must be <= 16 for welford", num_groups_per_core);
    TT_FATAL(
        input_mask->padded_shape()[3] == block_wt * tile_w,
        "input mask width ({}) must equal block_wt * TILE_WIDTH ({})",
        input_mask->padded_shape()[3],
        block_wt * tile_w);

    // ------------------------------------------------------------------------
    // Data formats
    // ------------------------------------------------------------------------
    const tt::DataFormat in_data_format = datatype_to_dataformat_converter(input_tensor.dtype());
    const tt::DataFormat out_data_format = datatype_to_dataformat_converter(output_tensor.dtype());
    // Pinned to bf16: the cross-device gather packs each group's [mean, var] as a bf16 pair
    // (stick_bytes = num_groups_per_core * 4), so fp32 stats would need a different stick layout.
    const tt::DataFormat cb_data_format = tt::DataFormat::Float16_b;
    tt::DataFormat gamma_beta_cb_data_format = tt::DataFormat::Float16_b;
    if (gamma.has_value()) {
        gamma_beta_cb_data_format = datatype_to_dataformat_converter(gamma->dtype());
    } else if (beta.has_value()) {
        gamma_beta_cb_data_format = datatype_to_dataformat_converter(beta->dtype());
    }
    const tt::DataFormat in_mask_cb_data_format = datatype_to_dataformat_converter(input_mask->dtype());

    const uint32_t in_single_tile_size = tt::tile_size(in_data_format);
    const uint32_t out_single_tile_size = tt::tile_size(out_data_format);
    const uint32_t single_tile_size = tt::tile_size(cb_data_format);
    const uint32_t gamma_beta_single_tile_size = tt::tile_size(gamma_beta_cb_data_format);
    const uint32_t in_mask_single_tile_size = tt::tile_size(in_mask_cb_data_format);

    auto [math_fidelity, math_approx_mode, fp32_dest_acc_en, packer_l1_acc, dst_full_sync_en] =
        get_compute_kernel_config_args(device->arch(), args.compute_kernel_config);
    TT_FATAL(fp32_dest_acc_en, "dit_fused_distributed_groupnorm requires fp32_dest_acc_en=true");

    const bool welford_unpack_fp32_active = (in_data_format == tt::DataFormat::Float32) && fp32_dest_acc_en;
    const bool welford_fp32_alias = welford_unpack_fp32_active;  // tilize_in == false
    // V1 accepts tiled BF16 input, so the FP32 aliases remain inactive. Its input CB holds one streamed
    // block rather than the complete local input, requiring the reader to supply both statistics passes.
    // V1 has no dedicated FP32 normalization aliases; keep its standard FPU finalizer even if FP32 input is added.
    constexpr bool fp32_sfpu_normalizer = false;
    constexpr bool sfpu_two_pass_l1_replay = false;

    const bool has_gamma = gamma.has_value();
    const bool has_beta = beta.has_value();
    const uint32_t groupnorm_mode = static_cast<uint32_t>(ttnn::prim::GroupNormMode::TWO_PASS);

    // ------------------------------------------------------------------------
    // The topology is a ring, with one line per exchanged mesh axis. Forwarder
    // 0 exchanges over cluster_axis, forwarder 1 (two_axes only) over
    // second_cluster_axis.
    // ------------------------------------------------------------------------
    struct AxisExchange {
        uint32_t cluster_axis = 0;
        uint32_t ring_size = 1;
        ttnn::ccl::Topology topology = ttnn::ccl::Topology::Linear;
        std::optional<ttnn::MeshCoordinate> forward_coord;
        std::optional<ttnn::MeshCoordinate> backward_coord;
        std::optional<tt::tt_fabric::FabricNodeId> forward_fabric_node_id;
        std::optional<tt::tt_fabric::FabricNodeId> backward_fabric_node_id;
        uint32_t device_index = 0;
        uint32_t num_targets_forward = 0;
        uint32_t num_targets_backward = 0;
        // First stats page this axis's forwarder writes; it gets this as its
        // forwarder_index, so its pages are page_offset + device_index
        // (num_chunks_per_device == 1, max_rounds == 1).
        uint32_t page_offset = 0;
    };
    std::vector<AxisExchange> exchanges;
    if (use_mux) {
        exchanges.push_back(
            {.cluster_axis = args.cluster_axis, .ring_size = args.ring_size, .topology = args.topology});
    }
    if (two_axes) {
        exchanges.push_back(
            {.cluster_axis = args.second_cluster_axis,
             .ring_size = args.second_ring_size,
             .topology = args.second_topology,
             .page_offset = args.ring_size});
    }
    for (auto& ex : exchanges) {
        ex.forward_coord = ttnn::ccl::get_physical_neighbor_from_physical_coord(
            input_tensor, mesh_coordinate, /*offset=*/1, ex.topology, ex.cluster_axis);
        ex.backward_coord = ttnn::ccl::get_physical_neighbor_from_physical_coord(
            input_tensor, mesh_coordinate, /*offset=*/-1, ex.topology, ex.cluster_axis);
        ex.device_index =
            ttnn::ccl::get_linearized_index_from_physical_coord(input_tensor, mesh_coordinate, ex.cluster_axis);
        if (ex.forward_coord.has_value()) {
            ex.forward_fabric_node_id = mesh_device->get_fabric_node_id(ex.forward_coord.value());
        }
        if (ex.backward_coord.has_value()) {
            ex.backward_fabric_node_id = mesh_device->get_fabric_node_id(ex.backward_coord.value());
        }
        std::tie(ex.num_targets_forward, ex.num_targets_backward) = ttnn::ccl::get_forward_backward_line_mcast_distance(
            ex.ring_size, ex.device_index, ex.topology, /*static_alternate=*/true);
    }

    // ------------------------------------------------------------------------
    // The cores are the reduction grid (num_actual_cols × num_actual_rows)
    // plus one forwarder per exchanged axis.
    // ------------------------------------------------------------------------
    const std::vector<CoreCoord> core_coords =
        grid_to_cores(num_reduction_cores, num_actual_cols, num_actual_rows, /*row_wise=*/false);
    const std::vector<CoreCoord> virtual_core_coords =
        grid_to_cores(num_reduction_cores, num_virtual_cols, num_virtual_rows, /*row_wise=*/false);

    // One range, not one per core: Watcher checks the semaphore multicasts against the semaphores' node ranges, and
    // on BH per-core ranges miscount a rectangle that crosses the non-worker columns.
    const CoreRangeSet all_reduction_cores(CoreRange({0, 0}, {num_actual_cols - 1, num_actual_rows - 1}));

    // The forwarders are spare cores outside the reduction grid, one per
    // exchanged axis. The reduction grid was sized to leave them free
    // (reduction_core_budget).
    std::vector<CoreCoord> forwarder_cores;
    if (use_mux) {
        std::unordered_set<uint32_t> reduction_lookup;
        for (const auto& c : core_coords) {
            reduction_lookup.insert(c.y * grid_size.x + c.x);
        }
        const auto grid_cores = corerange_to_cores(core_grid, max_cores, /*row_wise=*/true);
        for (const auto& c : grid_cores) {
            if (forwarder_cores.size() == num_forwarders) {
                break;
            }
            if (!reduction_lookup.contains(c.y * grid_size.x + c.x)) {
                forwarder_cores.push_back(c);
            }
        }
        TT_FATAL(
            forwarder_cores.size() == num_forwarders,
            "distributed dit_fused_distributed_groupnorm needs {} spare cores for the fabric forwarders, but the "
            "reduction grid ({}x{}={}) leaves {} of the device's {} cores.",
            num_forwarders,
            num_actual_cols,
            num_actual_rows,
            num_reduction_cores,
            forwarder_cores.size(),
            max_cores);
    }

    CoreRangeSet forwarder_core_set;
    for (const auto& c : forwarder_cores) {
        forwarder_core_set = forwarder_core_set.merge(CoreRangeSet({CoreRange(c, c)}));
    }

    // ------------------------------------------------------------------------
    // Mcast groups (mirror groupnorm_mcast_program_factory.cpp:324-364). For N==1 the senders are
    // core_coords[0], [num_virtual_rows], [2*num_virtual_rows], … — one master per group-column.
    // ------------------------------------------------------------------------
    const uint32_t num_cores_per_batch = num_virtual_rows;  // N == 1
    const uint32_t sender_stride = num_virtual_rows;
    std::set<CoreRange> mcast_sender_core_ranges;
    {
        uint32_t core_index = 0;
        for (uint32_t j = 0; j < num_groups / num_groups_per_core; ++j) {
            mcast_sender_core_ranges.insert(CoreRange(core_coords[core_index]));
            core_index += sender_stride;
        }
    }
    (void)num_cores_per_batch;

    std::vector<std::vector<CoreCoord>> mcast_groups;
    std::vector<std::vector<CoreCoord>> mcast_virtual_groups;
    int group_index = -1;
    for (size_t i = 0; i < core_coords.size(); ++i) {
        if (mcast_sender_core_ranges.contains(CoreRange(core_coords[i]))) {
            group_index += 1;
        }
        if (group_index >= static_cast<int>(mcast_groups.size())) {
            mcast_groups.emplace_back();
            mcast_virtual_groups.emplace_back();
        }
        mcast_groups[group_index].push_back(core_coords[i]);
        mcast_virtual_groups[group_index].push_back(virtual_core_coords[i]);
    }
    const uint32_t num_cores_per_mcast_group = mcast_groups[0].size();
    const uint32_t num_masters = static_cast<uint32_t>(mcast_groups.size());

    std::set<CoreRange> mcast_receiver_core_ranges;
    for (const auto& c : core_coords) {
        if (!mcast_sender_core_ranges.contains(CoreRange(c))) {
            mcast_receiver_core_ranges.insert(CoreRange(c));
        }
    }
    const CoreRangeSet mcast_sender_cores(mcast_sender_core_ranges);
    const CoreRangeSet mcast_receiver_cores(mcast_receiver_core_ranges);
    const bool has_receivers = !mcast_receiver_core_ranges.empty();

    // ------------------------------------------------------------------------
    // Fabric geometry (single source of truth shared with create_stats_buffer / validate).
    // ------------------------------------------------------------------------
    const auto sizing = compute_sizing(args, input_tensor);
    TT_FATAL(
        !use_mux || sizing.num_masters == num_masters,
        "internal: sizing masters ({}) != program masters ({})",
        sizing.num_masters,
        num_masters);
    const uint32_t stick_bytes = sizing.stick_bytes;  // per-master, 64 B-aligned
    const uint32_t num_chunks_per_device = sizing.num_chunks_per_device;
    constexpr uint32_t max_rounds = 1u;

    TT_FATAL(
        !use_mux || stats_dram_tensor != nullptr,
        "dit_fused_distributed_groupnorm requires the stats DRAM scratch at tensor_return_value[1] when ring_size > 1");

    if (use_mux) {
        const uint32_t max_payload = tt::tt_fabric::get_tt_fabric_max_payload_size_bytes();
        TT_FATAL(
            num_masters * stick_bytes <= max_payload,
            "coalesced GN stats packet ({} masters × {} B = {} B) exceeds fabric max payload ({} B)",
            num_masters,
            stick_bytes,
            num_masters * stick_bytes,
            max_payload);
    }

    // ------------------------------------------------------------------------
    // Dataflow buffers, scratchpads and semaphores
    // ------------------------------------------------------------------------
    const KernelSpecName READER_SENDER{"reader_sender"};
    const KernelSpecName READER_RECEIVER{"reader_receiver"};
    const KernelSpecName WRITER{"writer"};
    const KernelSpecName COMPUTE{"compute"};
    // Forwarder f, its fabric arrival and go semaphores, its global semaphore and its fabric
    // connections are entry f of these, f = 0 for cluster_axis and f = 1 for second_cluster_axis.
    const std::array<KernelSpecName, 2> FORWARDER{KernelSpecName{"forwarder"}, KernelSpecName{"second_forwarder"}};

    const SemaphoreSpecName REDUCE_SENDER_SEM{"reduce_sender"};
    const SemaphoreSpecName REDUCE_RECEIVER_SEM{"reduce_receiver"};
    const std::array<SemaphoreSpecName, 2> ARRIVAL_SEM{
        SemaphoreSpecName{"arrival"}, SemaphoreSpecName{"second_arrival"}};
    const std::array<SemaphoreSpecName, 2> GO_SEM{SemaphoreSpecName{"go"}, SemaphoreSpecName{"second_go"}};

    const TensorParamName INPUT{"input"};
    const TensorParamName OUTPUT{"output"};
    const TensorParamName GAMMA{"gamma"};
    const TensorParamName BETA{"beta"};
    const TensorParamName INPUT_MASK{"input_mask"};
    const TensorParamName STATS_DRAM{"stats_dram"};
    const std::array<GlobalSemaphoreParamName, 2> OUT_READY{
        GlobalSemaphoreParamName{"out_ready"}, GlobalSemaphoreParamName{"second_out_ready"}};

    const ScratchpadSpecName PACKET{"packet"};
    const ScratchpadSpecName STATS_LOCAL{"stats_local"};
    const ScratchpadSpecName STATS_GATHERED{"stats_gathered"};
    using tt::tt_metal::experimental::FabricConnectionsSpecName;
    const std::array<FabricConnectionsSpecName, 2> FORWARD{
        FabricConnectionsSpecName{"forward"}, FabricConnectionsSpecName{"second_forward"}};
    const std::array<FabricConnectionsSpecName, 2> BACKWARD{
        FabricConnectionsSpecName{"backward"}, FabricConnectionsSpecName{"second_backward"}};

    const uint32_t in0_block_tiles = block_ht / num_out_blocks * block_wt;
    const uint32_t interm_block_tiles = in0_block_tiles;

    // Kernels are the stock welford GroupNorm _metal2 kernels plus the shared fused-norm CCL forwarder. The
    // fused-specific behaviour lives behind two defines in the two reader kernels, GN_DISTRIBUTED_AG (the
    // cross-device stats exchange, set when ring_size > 1) and GN_RUNTIME_SIZE_ARGS (the Welford combines
    // that take the size-dependent counts at run time). The arithmetic is the stock one.
    const std::string gn_kernel_base = "ttnn/cpp/ttnn/operations/normalization/groupnorm/device/kernels/";
    const std::string ccl_kernel_base = "ttnn/cpp/ttnn/operations/experimental/ccl/dit_fused_norm_common/kernels/";

    // Refers to the welford stats DFBs (ex_partial / ex_global / ex2pe), not the fabric staging scratchpads.
    const bool stats_is_fp32 = cb_data_format == tt::DataFormat::Float32;
    const bool enable_fp32_reconfig = ttnn::prim::groupnorm_needs_fp32_reconfig(
        {in_data_format, out_data_format, cb_data_format, gamma_beta_cb_data_format, in_mask_cb_data_format});
    const bool row_stats_normalize = ttnn::prim::groupnorm_uses_row_stats_cb(
        /*use_welford=*/true, fp32_sfpu_normalizer, num_channels_per_group, tile_w);

    // ------------------------------------------------------------------------
    // Readers. Named args mirror the stock welford GN readers.
    // ------------------------------------------------------------------------
    KernelSpec::CompilerOptions::Defines reader_defines;
    if (has_gamma) {
        reader_defines["FUSE_GAMMA"] = "1";
    }
    if (has_beta) {
        reader_defines["FUSE_BETA"] = "1";
    }
    if (welford_fp32_alias) {
        reader_defines["WELFORD_FP32_ALIAS"] = "1";
    }
    // Only the cross-device path enables the fabric AG + batched handshake. ring_size == 1 leaves
    // the stock per-group lock-step untouched.
    if (use_mux) {
        reader_defines["GN_DISTRIBUTED_AG"] = "1";
    }

    // Values that depend on the input's spatial size go to the kernels as
    // common runtime args instead of compile-time args, so a new input size
    // reuses the compiled kernels. The kernels read them with the same get_arg
    // either way; the readers' runtime Welford combines support bf16 stats
    // only, which cb_data_format pins.
    TT_FATAL(!stats_is_fp32, "dit_fused_distributed_groupnorm requires bf16 stats");
    reader_defines["GN_RUNTIME_SIZE_ARGS"] = "1";
    // A spatial extent that is not whole tiles leaves padding rows in the last
    // tile row. The readers zero them and the sender corrects the statistics,
    // which cover the padded extent, for the zeros.
    const uint32_t logical_H = input_tensor.logical_shape()[2];
    const bool has_pad_rows = logical_H != H;
    const uint32_t pad_row_first_page = has_pad_rows ? (Ht - 1) * Wt : std::numeric_limits<uint32_t>::max();
    const uint32_t pad_row_valid_rows = has_pad_rows ? logical_H - ((Ht - 1) * tile_h) : tile_h;
    const uint32_t pad_stats_scale = std::bit_cast<uint32_t>(static_cast<float>(H) / static_cast<float>(logical_H));
    const std::unordered_map<std::string, uint32_t> size_arg_values = {
        {"per_core_M", per_core_Mt},
        {"block_h", block_ht},
        {"num_out_blocks", num_out_blocks},
        {"num_tiles_per_batch", per_core_Mt * Wt / num_batches_per_core},
        {"num_mcast_cores", num_cores_per_mcast_group},
        {"sfpu_two_pass_reciprocal",
         std::bit_cast<uint32_t>(
             1.0f / static_cast<float>(std::max(1U, num_channels_per_group * num_rows_per_group / tile_w)))},
        {"per_core_MN", per_core_Mt * per_core_Nt},
        {"num_rows_per_group", num_rows_per_group},
        {"pad_row_first_page", pad_row_first_page},
        {"pad_row_valid_rows", pad_row_valid_rows},
        {"pad_stats_scale", pad_stats_scale},
    };
    const std::vector<std::string> reader_size_args = {
        "per_core_M",
        "block_h",
        "num_out_blocks",
        "num_tiles_per_batch",
        "num_rows_per_group",
        "pad_row_first_page",
        "pad_row_valid_rows"};
    const std::vector<std::string> writer_size_args = {"block_h", "num_out_blocks", "num_tiles_per_batch"};
    const std::vector<std::string> compute_size_args = {
        "per_core_M", "block_h", "num_out_blocks", "per_core_MN", "sfpu_two_pass_reciprocal"};
    // An mcast group has at most this many cores, whatever the input height, so the noc coordinate arrays
    // keep one size.
    const uint32_t max_cores_per_mcast_group = col_rep_max * grid_size.y;

    KernelSpec::CompileTimeArgs reader_receiver_ct = {
        {"num_batch_group", num_groups_per_core * num_batches_per_core},
        {"num_batches", num_batches_per_core},
        {"per_core_N", per_core_Nt},
        {"per_core_N_bytes", per_core_N_bytes_padded},
        {"per_core_N_bytes_with_stride", per_core_Nt * tile_w * datum_size_bytes},
        {"tile_height", tile_h},
        {"tile_width", tile_w},
        {"block_w", block_wt},
        {"num_channels_per_group", num_channels_per_group},
        {"stats_is_fp32", static_cast<uint32_t>(stats_is_fp32)},
        {"sfpu_two_pass_l1_replay", static_cast<uint32_t>(sfpu_two_pass_l1_replay)},
    };
    KernelSpec::CompileTimeArgs reader_sender_ct = reader_receiver_ct;
    if (use_mux) {
        reader_sender_ct["ring_size"] = args.ring_size;
        reader_sender_ct["stick_bytes"] = stick_bytes;
        reader_sender_ct["num_chunks_per_device"] = num_chunks_per_device;
    }
    // Only the master runs the exchanges, so only it gets the second one.
    KernelSpec::CompilerOptions::Defines sender_reader_defines = reader_defines;
    if (two_axes) {
        sender_reader_defines["GN_DISTRIBUTED_AG_2D"] = "1";
        reader_sender_ct["second_ring_size"] = args.second_ring_size;
    }

    // The readers move data by address and count tiles with explicit push/pop: opt their DFBs out of
    // implicit sync on Quasar (ignored on WH/BH).
    KernelSpec reader_sender_spec{
        .unique_id = READER_SENDER,
        .source = gn_kernel_base + "dataflow/welford_reader_mcast_sender_unary_gn_metal2.cpp",
        .compiler_options = {.defines = sender_reader_defines},
        .compile_time_args = reader_sender_ct,
        .runtime_arg_schema =
            {
                .runtime_arg_names =
                    {
                        "start_id",
                        "has_mcast_first_group",
                        "has_mcast_last_group",
                        "mcast_dest_noc_start_x",
                        "mcast_dest_noc_start_y",
                        "mcast_dest_noc_end_x",
                        "mcast_dest_noc_end_y",
                        "num_mcast_cores_mid_group",
                        "mcast_first_group_dest_noc_start_x",
                        "mcast_first_group_dest_noc_start_y",
                        "mcast_first_group_dest_noc_end_x",
                        "mcast_first_group_dest_noc_end_y",
                        "num_mcast_cores_first_group",
                        "mcast_last_group_dest_noc_start_x",
                        "mcast_last_group_dest_noc_start_y",
                        "mcast_last_group_dest_noc_end_x",
                        "mcast_last_group_dest_noc_end_y",
                        "num_mcast_cores_last_group",
                    },
                .common_runtime_arg_names = {"num_channels_tiles"},
                // NOC x / y of every core in the mcast group (the sender first), read by index.
                .runtime_array_args =
                    {
                        {.name = "noc_coord_x", .size = max_cores_per_mcast_group},
                        {.name = "noc_coord_y", .size = max_cores_per_mcast_group},
                    },
            },
        .hw_config = ttnn::create_reader_datamovement_config(/*disable_dfb_implicit_sync_for_all=*/true),
    };
    if (use_mux) {
        reader_sender_spec.runtime_arg_schema.runtime_arg_names.push_back("my_slot");
        for (const char* name : {"fwd_noc_x", "fwd_noc_y", "my_forwarder_index"}) {
            reader_sender_spec.runtime_arg_schema.common_runtime_arg_names.push_back(name);
        }
    }
    if (two_axes) {
        for (const char* name : {"second_fwd_noc_x", "second_fwd_noc_y"}) {
            reader_sender_spec.runtime_arg_schema.common_runtime_arg_names.push_back(name);
        }
    }

    KernelSpec reader_receiver_spec{
        .unique_id = READER_RECEIVER,
        .source = gn_kernel_base + "dataflow/welford_reader_mcast_receiver_unary_gn_metal2.cpp",
        .compiler_options = {.defines = reader_defines},
        .compile_time_args = reader_receiver_ct,
        .runtime_arg_schema =
            {
                .runtime_arg_names = {"start_id", "mcast_sender_noc_x", "mcast_sender_noc_y"},
                .common_runtime_arg_names = {"num_channels_tiles"},
            },
        .hw_config = ttnn::create_reader_datamovement_config(/*disable_dfb_implicit_sync_for_all=*/true),
    };

    for (KernelSpec* reader : {&reader_sender_spec, &reader_receiver_spec}) {
        auto& names = reader->runtime_arg_schema.common_runtime_arg_names;
        names.insert(names.end(), reader_size_args.begin(), reader_size_args.end());
    }
    for (const char* name : {"num_mcast_cores", "pad_stats_scale"}) {
        reader_sender_spec.runtime_arg_schema.common_runtime_arg_names.push_back(name);
    }

    for (KernelSpec* reader : {&reader_sender_spec, &reader_receiver_spec}) {
        reader->semaphore_bindings = {
            SemaphoreBinding{.semaphore_spec_name = REDUCE_SENDER_SEM, .accessor_name = "reduce_sender"},
            SemaphoreBinding{.semaphore_spec_name = REDUCE_RECEIVER_SEM, .accessor_name = "reduce_receiver"},
        };
        reader->tensor_bindings.push_back(TensorBinding{.tensor_parameter_name = INPUT, .accessor_name = "src"});
    }
    if (use_mux) {
        // The kernel names each semaphore by its spec name: arrival and go for cluster_axis,
        // second_arrival and second_go for second_cluster_axis.
        for (uint32_t f = 0; f < num_forwarders; f++) {
            reader_sender_spec.semaphore_bindings.push_back(
                SemaphoreBinding{.semaphore_spec_name = ARRIVAL_SEM[f], .accessor_name = ARRIVAL_SEM[f].get()});
            reader_sender_spec.semaphore_bindings.push_back(
                SemaphoreBinding{.semaphore_spec_name = GO_SEM[f], .accessor_name = GO_SEM[f].get()});
        }
        reader_sender_spec.tensor_bindings.push_back(
            TensorBinding{.tensor_parameter_name = STATS_DRAM, .accessor_name = "stats_dram"});
        for (const auto& name : {PACKET, STATS_LOCAL, STATS_GATHERED}) {
            reader_sender_spec.scratchpad_bindings.push_back(
                ScratchpadBinding{.scratchpad_spec_name = name, .accessor_name = name.get()});
        }
    }

    // ------------------------------------------------------------------------
    // Writer (stock welford GN gamma/beta + output) — identical on every reduction core.
    // ------------------------------------------------------------------------
    KernelSpec::CompilerOptions::Defines writer_defines;
    if (has_gamma) {
        writer_defines["FUSE_GAMMA"] = "1";
    }
    if (has_beta) {
        writer_defines["FUSE_BETA"] = "1";
    }
    KernelSpec writer_spec{
        .unique_id = WRITER,
        .source = gn_kernel_base + "dataflow/welford_writer_unary_gn_rm_gb_metal2.cpp",
        .compiler_options = {.defines = writer_defines},
        .compile_time_args =
            {
                {"is_mcast_sender", 1u},  // stock hardcodes 1 on all cores
                {"num_cols_tile_gamma_beta", per_core_Nt},
                {"per_core_M", 0u},  // unused by the writer; zero keeps the size out of the kernel
                {"per_core_N", per_core_Nt},
                {"per_core_N_bytes", per_core_N * datum_size_bytes},
                {"per_core_N_bytes_with_stride", per_core_Nt * tile_w * datum_size_bytes},
                {"num_groups_per_core", num_groups_per_core},
                {"num_batches_per_core", num_batches_per_core},
                {"num_cols_per_group", num_channels_per_group_mod_tile_w},
                {"num_channels_per_group", num_channels_per_group},
                {"block_w_last", block_wt_last},
                {"GROUP_SIZE_IS_POWER_OF_2",
                 static_cast<uint32_t>(
                     (num_channels_per_group_mod_tile_w & (num_channels_per_group_mod_tile_w - 1)) == 0)},
                {"GROUP_SIZE_SMALLER_THAN_TILE_W", static_cast<uint32_t>(num_channels_per_group < tile_w)},
                {"group_row_offset", num_channels_per_group - ((block_wt - 1) * tile_w)},
                {"block_w", block_wt},
                {"block_hw", 0u},  // unused by the writer; zero keeps the size out of the kernel
                {"groupnorm_mode", groupnorm_mode},
                {"tile_width", tile_w},
            },
        .runtime_arg_schema =
            {
                .runtime_arg_names =
                    {"out_start_id", "gamma_tile_start_id", "beta_tile_start_id", "input_mask_tile_start_id"},
                .common_runtime_arg_names = {"eps", "num_channels_tiles"},
            },
        .hw_config = ttnn::create_writer_datamovement_config(/*disable_dfb_implicit_sync_for_all=*/true),
    };
    writer_spec.runtime_arg_schema.common_runtime_arg_names.insert(
        writer_spec.runtime_arg_schema.common_runtime_arg_names.end(),
        writer_size_args.begin(),
        writer_size_args.end());
    writer_spec.tensor_bindings.push_back(TensorBinding{.tensor_parameter_name = OUTPUT, .accessor_name = "out"});
    if (has_gamma) {
        writer_spec.tensor_bindings.push_back(TensorBinding{.tensor_parameter_name = GAMMA, .accessor_name = "gamma"});
    }
    if (has_beta) {
        writer_spec.tensor_bindings.push_back(TensorBinding{.tensor_parameter_name = BETA, .accessor_name = "beta"});
    }
    writer_spec.tensor_bindings.push_back(
        TensorBinding{.tensor_parameter_name = INPUT_MASK, .accessor_name = "input_mask"});

    // ------------------------------------------------------------------------
    // Compute (stock welford GroupNorm PRE/POST) — identical on every reduction core.
    // ------------------------------------------------------------------------
    KernelSpec::CompilerOptions::Defines compute_defines;
    if (has_gamma) {
        compute_defines["FUSE_GAMMA"] = "1";
    }
    if (has_beta) {
        compute_defines["FUSE_BETA"] = "1";
    }
    if (welford_fp32_alias) {
        compute_defines["WELFORD_FP32_ALIAS"] = "1";
    }
    if (row_stats_normalize) {
        compute_defines["ROW_STATS_NORMALIZE"] = "1";
    }
    // Optional fused unary activation. "dst0" is the DEST index the final output tile lives in
    // when the compute kernel applies the activation (see welford_groupnorm_metal2.cpp).
    if (args.fused_activation.has_value()) {
        const auto& act = args.fused_activation.value();
        for (auto& [key, val] : ttnn::operations::unary::utils::get_defines(
                 act.op_type, act.params, "ACTIVATION", "dst0", output_tensor.dtype())) {
            compute_defines[key] = val;
        }
    }
    KernelSpec compute_spec{
        .unique_id = COMPUTE,
        .source = gn_kernel_base + "compute/welford_groupnorm_metal2.cpp",
        // A compute kernel with no explicit level built at O3 under the legacy API.
        .compiler_options = {.defines = compute_defines, .opt_level = KernelBuildOptLevel::O3},
        .compile_time_args =
            {
                {"num_cores_per_mcast_group", 0u},  // unused by compute; zero keeps the size out of the kernel
                {"batch", num_batches_per_core},
                {"group", num_groups_per_core},
                {"block_w", block_wt},
                {"per_core_N", per_core_Nt},
                {"single_tile_size_bytes", single_tile_size},
                {"num_tiles_input_mask", num_groups_per_core * block_wt},
                {"num_channels_per_group", num_channels_per_group},
                {"tile_width", tile_w},
                {"welford_unpack_fp32_active", static_cast<uint32_t>(welford_unpack_fp32_active)},
                {"enable_fp32_reconfig", static_cast<uint32_t>(enable_fp32_reconfig)},
                {"sfpu_two_pass_l1_replay", static_cast<uint32_t>(sfpu_two_pass_l1_replay)},
            },
        .runtime_arg_schema = {.common_runtime_arg_names = compute_size_args},
        .hw_config = ttnn::to_compute_hardware_config(args.compute_kernel_config),
    };

    // ------------------------------------------------------------------------
    // Dataflow buffers (the legacy CBs the welford kernels use)
    // ------------------------------------------------------------------------
    ProgramSpec spec{.name = "dit_fused_distributed_groupnorm"};
    constexpr auto PRODUCER = DFBEndpointType::PRODUCER;
    constexpr auto CONSUMER = DFBEndpointType::CONSUMER;
    auto add_dfb = [&](const char* name, uint32_t entry_size, uint32_t num_entries, tt::DataFormat data_format) {
        spec.dataflow_buffers.push_back(DataflowBufferSpec{
            .unique_id = DFBSpecName{name},
            .entry_size = entry_size,
            .num_entries = num_entries,
            .data_format_metadata = data_format,
        });
    };
    auto bind = [](KernelSpec& kernel, const char* name, DFBEndpointType endpoint_type) {
        kernel.dfb_bindings.push_back(
            DFBBinding{.dfb_spec_name = DFBSpecName{name}, .accessor_name = name, .endpoint_type = endpoint_type});
    };
    auto bind_readers = [&](const char* name, DFBEndpointType endpoint_type) {
        bind(reader_sender_spec, name, endpoint_type);
        bind(reader_receiver_spec, name, endpoint_type);
    };
    auto self_loop_compute = [&](const char* name) {
        bind(compute_spec, name, PRODUCER);
        bind(compute_spec, name, CONSUMER);
    };
    auto writer_to_compute = [&](const char* name) {
        bind(writer_spec, name, PRODUCER);
        bind(compute_spec, name, CONSUMER);
    };

    // in0: the readers stream input tiles in, compute consumes them.
    add_dfb("in0", in_single_tile_size, in0_block_tiles, in_data_format);
    bind_readers("in0", PRODUCER);
    bind(compute_spec, "in0", CONSUMER);
    if (welford_fp32_alias) {
        // Same allocation as in0, pushed by the readers in lockstep and unpacked to DEST by compute.
        add_dfb("in0_welford", in_single_tile_size, in0_block_tiles, in_data_format);
        bind_readers("in0_welford", PRODUCER);
        bind(compute_spec, "in0_welford", CONSUMER);
        spec.dataflow_buffers[spec.dataflow_buffers.size() - 2].advanced_options.alias_with.push_back(
            DFBSpecName{"in0_welford"});
        spec.dataflow_buffers.back().advanced_options.alias_with.push_back(DFBSpecName{"in0"});
    }
    // out0: the affine result, drained by the writer; reread_write_out: the normalized block before
    // gamma / beta, drained by the writer when there is neither.
    add_dfb("out0", out_single_tile_size, in0_block_tiles, out_data_format);
    add_dfb("reread_write_out", single_tile_size, interm_block_tiles, cb_data_format);
    if (has_gamma || has_beta) {
        bind(compute_spec, "out0", PRODUCER);
        bind(writer_spec, "out0", CONSUMER);
        self_loop_compute("reread_write_out");
    } else {
        self_loop_compute("out0");
        bind(compute_spec, "reread_write_out", PRODUCER);
        bind(writer_spec, "reread_write_out", CONSUMER);
    }
    add_dfb("in", in_single_tile_size, in0_block_tiles, in_data_format);
    self_loop_compute("in");
    add_dfb("eps", single_tile_size, 1, cb_data_format);
    writer_to_compute("eps");
    if (has_gamma) {
        add_dfb("gamma", gamma_beta_single_tile_size, per_core_Nt, gamma_beta_cb_data_format);
        writer_to_compute("gamma");
    }
    if (has_beta) {
        add_dfb("beta", gamma_beta_single_tile_size, per_core_Nt, gamma_beta_cb_data_format);
        writer_to_compute("beta");
    }
    add_dfb("input_mask", in_mask_single_tile_size, input_mask_num_tiles_per_core, in_mask_cb_data_format);
    writer_to_compute("input_mask");
    add_dfb("x", single_tile_size, 1, cb_data_format);
    self_loop_compute("x");
    add_dfb("xmm", single_tile_size, 3, cb_data_format);
    self_loop_compute("xmm");
    // ex_partial: compute packs the local partial statistics, the readers read them.
    add_dfb("ex_partial", single_tile_size, 2, cb_data_format);
    bind(compute_spec, "ex_partial", PRODUCER);
    bind_readers("ex_partial", CONSUMER);
    // ex_global: the readers fill it on every core (the master multicasts it), compute reads it.
    add_dfb("ex_global", single_tile_size, 2u * num_groups_per_core, cb_data_format);
    bind_readers("ex_global", PRODUCER);
    bind(compute_spec, "ex_global", CONSUMER);
    add_dfb("ex2pe", single_tile_size, num_groups_per_core, cb_data_format);
    self_loop_compute("ex2pe");
    // row_stats: per-channel mean and 1/std rows, when a tile holds several groups.
    if (row_stats_normalize) {
        add_dfb("row_stats", single_tile_size, 2 * per_core_Nt, cb_data_format);
        self_loop_compute("row_stats");
    }

    // UnpackToDest on the welford alias; every other Float32 DFB compute consumes keeps the default
    // (unpack to SrcA/B), which Metal 2.0 requires to be stated under fp32 DEST.
    {
        auto& compute_hw = std::get<ComputeHardwareConfig>(compute_spec.hw_config);
        if (welford_fp32_alias) {
            compute_hw.unpack_modes[DFBSpecName{"in0_welford"}] = UnpackMode::UnpackToDest;
        }
        for (const auto& binding : compute_spec.dfb_bindings) {
            if (binding.endpoint_type != CONSUMER) {
                continue;
            }
            const auto dfb = std::find_if(
                spec.dataflow_buffers.begin(), spec.dataflow_buffers.end(), [&](const DataflowBufferSpec& d) {
                    return d.unique_id == binding.dfb_spec_name;
                });
            if (dfb->data_format_metadata == tt::DataFormat::Float32 &&
                !compute_hw.unpack_modes.contains(binding.dfb_spec_name)) {
                compute_hw.unpack_modes[binding.dfb_spec_name] = UnpackMode::UnpackToSrc;
            }
        }
    }

    // ------------------------------------------------------------------------
    // Tensor parameters and run args
    // ------------------------------------------------------------------------
    ProgramRunArgs run_args;
    auto add_tensor = [&](const TensorParamName& name, const Tensor& tensor) {
        const auto& mesh_tensor = tensor.mesh_tensor();
        spec.tensor_parameters.push_back(TensorParameter{.unique_id = name, .spec = mesh_tensor.tensor_spec()});
        run_args.tensor_args.emplace(name, mesh_tensor);
    };
    add_tensor(INPUT, input_tensor);
    add_tensor(OUTPUT, output_tensor);
    if (has_gamma) {
        add_tensor(GAMMA, gamma.value());
    }
    if (has_beta) {
        add_tensor(BETA, beta.value());
    }
    add_tensor(INPUT_MASK, input_mask.value());

    const tt::tt_metal::NOC reader_noc = tt::tt_metal::detail::preferred_noc_for_dram_read(device->arch());

    std::vector<CoreCoord> forwarder_virtual;
    forwarder_virtual.reserve(forwarder_cores.size());
    for (const auto& c : forwarder_cores) {
        forwarder_virtual.push_back(mesh_device->worker_core_from_logical_core(c));
    }

    KernelRunArgs reader_sender_run_args{.kernel = READER_SENDER};
    KernelRunArgs reader_receiver_run_args{.kernel = READER_RECEIVER};
    for (auto* reader_run_args : {&reader_sender_run_args, &reader_receiver_run_args}) {
        reader_run_args->common_runtime_arg_values = {{"num_channels_tiles", Wt}};
        for (const auto& name : reader_size_args) {
            reader_run_args->common_runtime_arg_values.emplace(name, size_arg_values.at(name));
        }
    }
    if (use_mux) {
        reader_sender_run_args.common_runtime_arg_values.emplace("fwd_noc_x", forwarder_virtual[0].x);
        reader_sender_run_args.common_runtime_arg_values.emplace("fwd_noc_y", forwarder_virtual[0].y);
        // my_forwarder_index (one forwarder per axis)
        reader_sender_run_args.common_runtime_arg_values.emplace("my_forwarder_index", 0u);
    }
    if (two_axes) {
        reader_sender_run_args.common_runtime_arg_values.emplace("second_fwd_noc_x", forwarder_virtual[1].x);
        reader_sender_run_args.common_runtime_arg_values.emplace("second_fwd_noc_y", forwarder_virtual[1].y);
    }

    for (size_t i = 0; i < mcast_groups.size(); ++i) {
        std::vector<CoreCoord> group = mcast_groups[i];  // non-const: split_and_form_rectangle_grids mutates it
        const auto& virtual_group = mcast_virtual_groups[i];
        const bool rectangle_grid = ttnn::prim::is_rectangle_grid(group);

        for (size_t j = 0; j < group.size(); ++j) {
            const CoreCoord core = group[j];
            const CoreCoord virtual_core = virtual_group[j];
            const uint32_t in0_start_id = per_core_Mt * Wt * virtual_core.y + per_core_Nt * virtual_core.x;

            if (j == 0) {  // mcast-group master (sender reader + fabric)
                std::vector<CoreCoord> mcast_group_first;
                std::vector<CoreCoord> mcast_group_mid(group);
                std::vector<CoreCoord> mcast_group_last;
                if (!rectangle_grid) {
                    ttnn::prim::split_and_form_rectangle_grids(
                        group, mcast_group_first, mcast_group_mid, mcast_group_last);
                }

                CoreCoord mcast_start = device->worker_core_from_logical_core(mcast_group_mid.front());
                CoreCoord mcast_end = device->worker_core_from_logical_core(mcast_group_mid.back());
                if (reader_noc == NOC::NOC_1) {
                    std::swap(mcast_start, mcast_end);
                }
                // The first / last group rectangles are only read when their flag is set; nodes
                // without one get zeros.
                CoreCoord first_start{0, 0};
                CoreCoord first_end{0, 0};
                uint32_t num_mcast_cores_first_group = 0;
                if (!mcast_group_first.empty()) {
                    first_start = device->worker_core_from_logical_core(mcast_group_first.front());
                    first_end = device->worker_core_from_logical_core(mcast_group_first.back());
                    num_mcast_cores_first_group = mcast_group_first.size() - 1;
                }
                CoreCoord last_start{0, 0};
                CoreCoord last_end{0, 0};
                uint32_t num_mcast_cores_last_group = 0;
                if (!mcast_group_last.empty()) {
                    last_start = device->worker_core_from_logical_core(mcast_group_last.front());
                    last_end = device->worker_core_from_logical_core(mcast_group_last.back());
                    num_mcast_cores_last_group = mcast_group_last.size();
                }
                AddRuntimeArgsForNode(
                    reader_sender_run_args.runtime_arg_values,
                    core,
                    {
                        {"start_id", in0_start_id},
                        {"has_mcast_first_group", static_cast<uint32_t>(!mcast_group_first.empty())},
                        {"has_mcast_last_group", static_cast<uint32_t>(!mcast_group_last.empty())},
                        {"mcast_dest_noc_start_x", mcast_start.x},
                        {"mcast_dest_noc_start_y", mcast_start.y},
                        {"mcast_dest_noc_end_x", mcast_end.x},
                        {"mcast_dest_noc_end_y", mcast_end.y},
                        {"num_mcast_cores_mid_group",
                         static_cast<uint32_t>(
                             mcast_group_first.empty() ? (mcast_group_mid.size() - 1) : mcast_group_mid.size())},
                        {"mcast_first_group_dest_noc_start_x", first_start.x},
                        {"mcast_first_group_dest_noc_start_y", first_start.y},
                        {"mcast_first_group_dest_noc_end_x", first_end.x},
                        {"mcast_first_group_dest_noc_end_y", first_end.y},
                        {"num_mcast_cores_first_group", num_mcast_cores_first_group},
                        {"mcast_last_group_dest_noc_start_x", last_start.x},
                        {"mcast_last_group_dest_noc_start_y", last_start.y},
                        {"mcast_last_group_dest_noc_end_x", last_end.x},
                        {"mcast_last_group_dest_noc_end_y", last_end.y},
                        {"num_mcast_cores_last_group", num_mcast_cores_last_group},
                    });
                if (use_mux) {
                    TT_FATAL(
                        group.size() == num_cores_per_mcast_group,
                        "mcast group {} has {} cores but the kernels are given num_cores_per_mcast_group={}",
                        i,
                        group.size(),
                        num_cores_per_mcast_group);
                    AddRuntimeArgsForNode(
                        reader_sender_run_args.runtime_arg_values,
                        core,
                        {{"my_slot", static_cast<uint32_t>(i)}});  // master index
                }
                std::vector<uint32_t> noc_x;
                std::vector<uint32_t> noc_y;
                noc_x.reserve(group.size());
                noc_y.reserve(group.size());
                for (const auto& gcore : group) {
                    const CoreCoord vc = device->worker_core_from_logical_core(gcore);
                    noc_x.push_back(vc.x);
                    noc_y.push_back(vc.y);
                }
                noc_x.resize(max_cores_per_mcast_group, 0);
                noc_y.resize(max_cores_per_mcast_group, 0);
                reader_sender_run_args.runtime_array_arg_values["noc_coord_x"][core] = noc_x;
                reader_sender_run_args.runtime_array_arg_values["noc_coord_y"][core] = noc_y;
            } else {  // receiver reader
                const CoreCoord sender_virtual = device->worker_core_from_logical_core(group.front());
                AddRuntimeArgsForNode(
                    reader_receiver_run_args.runtime_arg_values,
                    core,
                    {
                        {"start_id", in0_start_id},
                        {"mcast_sender_noc_x", static_cast<uint32_t>(sender_virtual.x)},
                        {"mcast_sender_noc_y", static_cast<uint32_t>(sender_virtual.y)},
                    });
            }
        }
    }

    // Writer run args per reduction core, with per-column gamma/beta/mask offsets.
    KernelRunArgs writer_run_args{.kernel = WRITER};
    writer_run_args.common_runtime_arg_values = {
        {"eps", std::bit_cast<uint32_t>(args.eps)},
        {"num_channels_tiles", Wt},
    };
    uint32_t gamma_tile_start_id = 0;
    uint32_t beta_tile_start_id = 0;
    uint32_t input_mask_tile_start_id = 0;
    uint32_t curr_virtual_core_x = 0;
    const uint32_t gamma_beta_num_cols_tile_per_core = per_core_Nt;
    for (size_t i = 0; i < core_coords.size(); ++i) {
        const CoreCoord core = core_coords[i];
        const CoreCoord virtual_core = virtual_core_coords[i];
        const uint32_t out_tile_start_id = per_core_Mt * Wt * virtual_core.y + per_core_Nt * virtual_core.x;

        if (virtual_core.x > curr_virtual_core_x) {
            curr_virtual_core_x++;
            if (has_gamma) {
                gamma_tile_start_id =
                    (gamma_tile_start_id + gamma_beta_num_cols_tile_per_core) % (gamma->physical_volume() / tile_w);
            }
            if (has_beta) {
                beta_tile_start_id =
                    (beta_tile_start_id + gamma_beta_num_cols_tile_per_core) % (beta->physical_volume() / tile_w);
            }
            input_mask_tile_start_id = (input_mask_tile_start_id + input_mask_num_tiles_per_core) %
                                       (input_mask->physical_volume() / (tile_h * tile_w));
        }
        AddRuntimeArgsForNode(
            writer_run_args.runtime_arg_values,
            core,
            {
                {"out_start_id", out_tile_start_id},
                {"gamma_tile_start_id", gamma_tile_start_id},
                {"beta_tile_start_id", beta_tile_start_id},
                {"input_mask_tile_start_id", input_mask_tile_start_id},
            });
    }

    spec.semaphores = {
        SemaphoreSpec{.unique_id = REDUCE_SENDER_SEM, .target_nodes = all_reduction_cores},
        SemaphoreSpec{.unique_id = REDUCE_RECEIVER_SEM, .target_nodes = all_reduction_cores},
    };
    spec.kernels = {reader_sender_spec, writer_spec, compute_spec};
    spec.work_units = {WorkUnitSpec{
        .name = "senders",
        .kernels = {READER_SENDER, WRITER, COMPUTE},
        .target_nodes = mcast_sender_cores,
    }};
    for (const char* name : {"num_mcast_cores", "pad_stats_scale"}) {
        reader_sender_run_args.common_runtime_arg_values.emplace(name, size_arg_values.at(name));
    }
    for (const auto& name : writer_size_args) {
        writer_run_args.common_runtime_arg_values.emplace(name, size_arg_values.at(name));
    }
    KernelRunArgs compute_run_args{.kernel = COMPUTE};
    for (const auto& name : compute_size_args) {
        compute_run_args.common_runtime_arg_values.emplace(name, size_arg_values.at(name));
    }
    run_args.kernel_run_args = {reader_sender_run_args, writer_run_args, compute_run_args};
    if (has_receivers) {
        spec.kernels.push_back(reader_receiver_spec);
        spec.work_units.push_back(WorkUnitSpec{
            .name = "receivers",
            .kernels = {READER_RECEIVER, WRITER, COMPUTE},
            .target_nodes = mcast_receiver_cores,
        });
        run_args.kernel_run_args.push_back(reader_receiver_run_args);
    }

    // ------------------------------------------------------------------------
    // There is one forwarder per exchanged axis. Each forwarder runs a fabric
    // line all-gather and coalesces all masters' sub-sticks.
    // ------------------------------------------------------------------------
    if (use_mux) {
        const uint32_t packet_bytes = num_masters * stick_bytes;  // one coalesced packet
        // Forwarder f's peers fuse-inc global semaphore f.
        TT_FATAL(
            args.global_semaphores.size() >= num_forwarders,
            "{} forwarders need {} GlobalSemaphores, got {}",
            num_forwarders,
            num_forwarders,
            args.global_semaphores.size());
        std::vector<uint32_t> master_noc_x;
        std::vector<uint32_t> master_noc_y;
        for (uint32_t m = 0; m < num_masters; m++) {
            const CoreCoord mv = device->worker_core_from_logical_core(mcast_groups[m].front());
            master_noc_x.push_back(mv.x);
            master_noc_y.push_back(mv.y);
        }
        const auto local_node_id = mesh_device->get_fabric_node_id(mesh_coordinate);
        // The packet scratchpad is at one L1 address on every master and the forwarders; the arrival and go
        // semaphores live on the same cores.
        const CoreRangeSet fabric_cores = mcast_sender_cores.merge(forwarder_core_set);

        for (uint32_t f = 0; f < num_forwarders; f++) {
            const auto& ex = exchanges[f];
            const CoreCoord forwarder_core = forwarder_cores[f];
            // 2D fabric multicasts N hops in one physical direction, so each
            // exchanged axis must be a straight physical line.
            TT_FATAL(
                !tt::tt_fabric::is_2d_fabric_config(tt::tt_fabric::GetFabricConfig(*mesh_device)) ||
                    ttnn::ccl::is_axis_straight(*mesh_device, ex.cluster_axis),
                "Fused distributed norm requires a straight physical cluster axis on 2D fabric");
            const auto [forward_route, backward_route] = ttnn::ccl::get_forward_backward_line_mcast_configuration(
                mesh_coordinate,
                ex.forward_coord,
                ex.backward_coord,
                ex.num_targets_forward,
                ex.num_targets_backward,
                mesh_device);

            KernelSpec forwarder_spec{
                .unique_id = FORWARDER[f],
                .source = ccl_kernel_base + "dataflow/dit_fused_norm_forwarder.cpp",
                .compile_time_args =
                    {
                        {"ring_size", ex.ring_size},
                        {"num_forwarders", 1u},  // on this axis
                        {"stick_bytes", stick_bytes},
                        {"packet_bytes", packet_bytes},
                        {"max_rounds", max_rounds},
                        {"num_chunks_per_device", num_chunks_per_device},
                    },
                .runtime_arg_schema =
                    {
                        .runtime_arg_names = {"forwarder_index", "group_size"},
                        .common_runtime_arg_names = {"my_device_index"},
                        .runtime_array_args =
                            {
                                {.name = "worker_noc_x", .size = num_masters},
                                {.name = "worker_noc_y", .size = num_masters},
                            },
                        .common_runtime_array_args =
                            {
                                {.name = "forward_route", .size = static_cast<uint32_t>(forward_route.size())},
                                {.name = "backward_route", .size = static_cast<uint32_t>(backward_route.size())},
                                {.name = "present_count", .size = max_rounds},
                            },
                    },
                .hw_config = ttnn::create_writer_datamovement_config(),
            };
            forwarder_spec.semaphore_bindings = {
                SemaphoreBinding{.semaphore_spec_name = ARRIVAL_SEM[f], .accessor_name = "arrival"},
                SemaphoreBinding{.semaphore_spec_name = GO_SEM[f], .accessor_name = "go"},
            };
            forwarder_spec.tensor_bindings.push_back(
                TensorBinding{.tensor_parameter_name = STATS_DRAM, .accessor_name = "stats_dram"});
            forwarder_spec.global_semaphore_bindings.push_back(
                GlobalSemaphoreBinding{.global_semaphore_parameter_name = OUT_READY[f], .accessor_name = "out_ready"});
            // Both forwarders use this one packet scratchpad, as each is its own
            // core with its own copy of it.
            forwarder_spec.scratchpad_bindings.push_back(
                ScratchpadBinding{.scratchpad_spec_name = PACKET, .accessor_name = "packet"});

            // The chip's fabric connections on this axis, one spec per side it has. Each forwarder uses link 0
            // of its own axis.
            for (const auto& [side, accessor_name, neighbor] :
                 {std::tuple{FORWARD[f], "forward", ex.forward_fabric_node_id},
                  std::tuple{BACKWARD[f], "backward", ex.backward_fabric_node_id}}) {
                if (!neighbor.has_value()) {
                    continue;
                }
                tt::tt_metal::Table<tt::tt_metal::NodeCoord, uint32_t> links;
                links.emplace(forwarder_core, 0u);
                spec.advanced_options.fabric_connections.push_back(tt::tt_metal::experimental::FabricConnectionsSpec{
                    .unique_id = side,
                    .targets =
                        ttnn::experimental::ccl::dit_fused_norm_fabric_target(*mesh_device, local_node_id, *neighbor),
                    .links = std::move(links),
                });
                forwarder_spec.advanced_options.fabric_connection_bindings.push_back(
                    tt::tt_metal::experimental::FabricConnectionBinding{
                        .fabric_connections_spec_name = side,
                        .accessor_name = accessor_name,
                    });
            }

            KernelRunArgs forwarder_run_args{.kernel = FORWARDER[f]};
            forwarder_run_args.common_runtime_arg_values = {{"my_device_index", ex.device_index}};
            // forwarder_index. The kernel writes page device_index *
            // num_chunks_per_device + forwarder_index * max_rounds, so this
            // places the axis's pages at page_offset. group_size: the masters
            // coalesced by this forwarder.
            AddRuntimeArgsForNode(
                forwarder_run_args.runtime_arg_values,
                forwarder_core,
                {{"forwarder_index", ex.page_offset}, {"group_size", num_masters}});
            forwarder_run_args.runtime_array_arg_values["worker_noc_x"][forwarder_core] = master_noc_x;
            forwarder_run_args.runtime_array_arg_values["worker_noc_y"][forwarder_core] = master_noc_y;
            forwarder_run_args.common_runtime_array_arg_values = {
                {"forward_route", std::vector<uint32_t>(forward_route.begin(), forward_route.end())},
                {"backward_route", std::vector<uint32_t>(backward_route.begin(), backward_route.end())},
                {"present_count", std::vector<uint32_t>(max_rounds, num_masters)},
            };

            spec.semaphores.push_back(SemaphoreSpec{.unique_id = ARRIVAL_SEM[f], .target_nodes = fabric_cores});
            spec.semaphores.push_back(SemaphoreSpec{.unique_id = GO_SEM[f], .target_nodes = fabric_cores});
            spec.global_semaphore_parameters.push_back(GlobalSemaphoreParameter{.unique_id = OUT_READY[f]});
            run_args.global_semaphore_args.emplace(OUT_READY[f], std::cref(args.global_semaphores.at(f)));

            spec.kernels.push_back(std::move(forwarder_spec));
            spec.work_units.push_back(WorkUnitSpec{
                .name = FORWARDER[f].get(),
                .kernels = {FORWARDER[f]},
                .target_nodes = CoreRangeSet(CoreRange(forwarder_core))});
            run_args.kernel_run_args.push_back(std::move(forwarder_run_args));
        }

        tt::tt_metal::ScratchpadSpec packet_spec{.unique_id = PACKET, .size_per_node = 2 * packet_bytes};
        packet_spec.advanced_options.override_placement = fabric_cores;
        // The second exchange stages its stick in a second stats_local slot and gathers its
        // second_ring_size sticks after the first exchange's ring_size.
        const uint32_t gathered_sticks = args.ring_size + (two_axes ? args.second_ring_size : 0u);
        spec.scratchpads = {
            std::move(packet_spec),
            tt::tt_metal::ScratchpadSpec{.unique_id = STATS_LOCAL, .size_per_node = stick_bytes * num_forwarders},
            tt::tt_metal::ScratchpadSpec{.unique_id = STATS_GATHERED, .size_per_node = stick_bytes * gathered_sticks},
        };
        add_tensor(STATS_DRAM, *stats_dram_tensor);
    }

    return {
        .range = program_range,
        .spec = std::move(spec),
        .run_params = std::move(run_args),
    };
}
}  // namespace CMAKE_UNIQUE_NAMESPACE
}  // namespace

ttnn::device_operation::MeshWorkloadArtifacts
DitFusedDistributedGroupnormMeshWorkloadFactory::create_mesh_workload_artifacts(
    const DitFusedDistributedGroupnormParams& operation_attributes,
    const DitFusedDistributedGroupnormInputs& tensor_args,
    std::vector<Tensor>& tensor_return_value,
    const ttnn::MeshCoordinateRangeSet& tensor_coords) {
    ttnn::device_operation::MeshWorkloadArtifacts artifacts;
    for (const auto& range : tensor_coords.ranges()) {
        // The local path (ring_size == 1) runs one program per range; the all-gather path one per chip, whose
        // device index, fabric routes and fabric sides differ.
        if (operation_attributes.ring_size <= 1) {
            artifacts.programs.push_back(CMAKE_UNIQUE_NAMESPACE::build_program(
                operation_attributes, range.start_coord(), range, tensor_args, tensor_return_value));
            continue;
        }
        for (const auto& coord : range) {
            artifacts.programs.push_back(CMAKE_UNIQUE_NAMESPACE::build_program(
                operation_attributes, coord, ttnn::MeshCoordinateRange(coord), tensor_args, tensor_return_value));
        }
    }
    return artifacts;
}

}  // namespace ttnn::experimental::prim
