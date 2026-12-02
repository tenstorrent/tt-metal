// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/transformer/sdpa/device/exp_ring_joint_sdpa_program_factory.hpp"
#include "ttnn/operations/transformer/sdpa/device/sdpa_subblock_utils.hpp"
#include "ttnn/operations/transformer/sdpa/device/kernels/ring_joint_derived_slots.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <cmath>
#include <limits>
#include <set>
#include <string>

#include <fmt/format.h>

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/experimental/fabric/pipeline_builder.hpp>
#include <tt-metalium/experimental/metal2_host_api/fabric_mux_spec.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <hostdevcommon/common_values.hpp>
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"
#include "ttnn/operations/math.hpp"
#include "ttnn/operation.hpp"

using namespace tt::tt_metal;

namespace ttnn::prim {

namespace {
namespace CMAKE_UNIQUE_NAMESPACE {

using namespace tt::tt_metal::experimental;
using ttnn::device_operation::MeshWorkloadArtifacts;

const KernelSpecName READER{"reader"};
const KernelSpecName WRITER{"writer"};
const KernelSpecName COMPUTE{"compute"};

// Dataflow buffers. Each kernel binds a buffer under the buffer's own name.
const DFBSpecName Q_IN{"q_in"};
const DFBSpecName K_IN{"k_in"};
const DFBSpecName V_IN{"v_in"};
const DFBSpecName MASK_IN{"mask_in"};
const DFBSpecName SCALE_IN{"scale_in"};
const DFBSpecName IDENTITY_SCALE_IN{"identity_scale_in"};
const DFBSpecName MAX_IN{"max_in"};
const DFBSpecName PREV_OUT{"prev_out"};
const DFBSpecName COL_IDENTITY{"col_identity"};
const DFBSpecName RECIP_SCRATCH{"recip_scratch"};
const DFBSpecName SUM_OUT{"sum_out"};
const DFBSpecName SUM_IN{"sum_in"};
const DFBSpecName SIGNAL{"signal"};
const DFBSpecName DERIVED{"derived"};
const DFBSpecName K_WRITER_IN{"k_writer_in"};
const DFBSpecName V_WRITER_IN{"v_writer_in"};
const DFBSpecName OUT{"out"};
const DFBSpecName MAX_OUT{"max_out"};
const DFBSpecName QK_IM{"qk_im"};
const DFBSpecName OUT_IM_A{"out_im_A"};
const DFBSpecName OUT_IM_B{"out_im_B"};
const DFBSpecName MAX_A{"max_A"};
const DFBSpecName MAX_B{"max_B"};
const DFBSpecName SUM_A{"sum_A"};
const DFBSpecName SUM_B{"sum_B"};
const DFBSpecName EXP_MAX_DIFF{"exp_max_diff"};

// The entry size of a placeholder buffer: the smallest L1-aligned entry.
constexpr uint32_t kPlaceholderEntrySize = 32;

// Semaphores of the reader's K/V store-and-forward chains.
const SemaphoreSpecName SENDER_SEM{"sender"};
const SemaphoreSpecName RECEIVER_SEM{"receiver"};
const SemaphoreSpecName VALID_SEM{"valid"};
const SemaphoreSpecName RECEIVER_B_SEM{"receiver_b"};
const SemaphoreSpecName SENDER_V_SEM{"sender_v"};
const SemaphoreSpecName BUDDY_GATE_SEM{"buddy_gate"};

const TensorParamName INPUT_Q{"input_q"};
const TensorParamName INPUT_K{"input_k"};
const TensorParamName INPUT_V{"input_v"};
const TensorParamName GATHERED_K{"gathered_k"};
const TensorParamName GATHERED_V{"gathered_v"};
const TensorParamName JOINT_Q{"joint_q"};
const TensorParamName JOINT_K{"joint_k"};
const TensorParamName JOINT_V{"joint_v"};
const TensorParamName OUTPUT{"output"};
const TensorParamName JOINT_OUTPUT{"joint_output"};
const TensorParamName LOGICAL_N{"logical_n"};

// The caller's per-link GlobalSemaphores: the semaphore of link i counts the K/V chunks that the previous device
// forwarded on link i.
const std::array<GlobalSemaphoreParamName, 2> LINK_SEMAPHORES = {
    GlobalSemaphoreParamName{"link_0"}, GlobalSemaphoreParamName{"link_1"}};

// The fabric target of `peer`, resolved the way legacy append_fabric_connection_rt_args resolves it: the peer itself
// on a 2D fabric, else the first direction (N, S, E, W, Z) in which the peer is an immediate neighbour.
FabricTarget fabric_target(
    const tt::tt_metal::distributed::MeshDevice& mesh_device,
    tt::tt_fabric::FabricNodeId self,
    tt::tt_fabric::FabricNodeId peer) {
    using tt::tt_fabric::RoutingDirection;
    if (tt::tt_fabric::is_2d_fabric_config(tt::tt_fabric::GetFabricConfig(mesh_device))) {
        return peer;
    }
    for (const auto direction :
         {RoutingDirection::N, RoutingDirection::S, RoutingDirection::E, RoutingDirection::W, RoutingDirection::Z}) {
        const auto neighbours = tt::tt_fabric::pipeline_get_chip_neighbors(mesh_device, self, direction);
        const auto it = neighbours.find(*peer.mesh_id);
        if (it != neighbours.end() && std::ranges::find(it->second, peer.chip_id) != it->second.end()) {
            return direction;
        }
    }
    TT_THROW("Could not find any forwarding direction from {} to {}", self, peer);
}

// A binding of `dfb` as `endpoint_type`, under the buffer's own name.
DFBBinding dfb_binding(const DFBSpecName& dfb, DFBEndpointType endpoint_type) {
    return DFBBinding{
        .dfb_spec_name = dfb,
        .accessor_name = *dfb,
        .endpoint_type = endpoint_type,
    };
}

// A binding of tensor parameter `tensor`, under the parameter's own name.
TensorBinding tensor_binding(const TensorParamName& tensor) {
    return TensorBinding{
        .tensor_parameter_name = tensor,
        .accessor_name = *tensor,
    };
}

// The tensor arguments of every tensor parameter, and the GlobalSemaphore arguments of both links.
// postcondition: without joint inputs, input_q is the argument of the joint parameters.
void bind_parameters(
    const ExpRingJointSDPAParams& args,
    const ExpRingJointSDPAInputs& tensor_args,
    const ExpRingJointSDPAResult& tensor_return_value,
    ProgramRunArgs& run_args) {
    const MeshTensor& input_q = tensor_args.input_q.mesh_tensor();
    const bool has_joint = tensor_args.joint_q.has_value();
    run_args.tensor_args.emplace(INPUT_Q, input_q);
    run_args.tensor_args.emplace(INPUT_K, tensor_args.input_k.mesh_tensor());
    run_args.tensor_args.emplace(INPUT_V, tensor_args.input_v.mesh_tensor());
    run_args.tensor_args.emplace(GATHERED_K, tensor_args.gathered_k.mesh_tensor());
    run_args.tensor_args.emplace(GATHERED_V, tensor_args.gathered_v.mesh_tensor());
    run_args.tensor_args.emplace(JOINT_Q, has_joint ? tensor_args.joint_q->mesh_tensor() : input_q);
    run_args.tensor_args.emplace(JOINT_K, has_joint ? tensor_args.joint_k->mesh_tensor() : input_q);
    run_args.tensor_args.emplace(JOINT_V, has_joint ? tensor_args.joint_v->mesh_tensor() : input_q);
    run_args.tensor_args.emplace(OUTPUT, tensor_return_value[EXP_RING_JOINT_SDPA_OUTPUT_IDX].mesh_tensor());
    run_args.tensor_args.emplace(JOINT_OUTPUT, tensor_return_value[EXP_RING_JOINT_SDPA_JOINT_OUTPUT_IDX].mesh_tensor());
    if (tensor_args.has_logical_n_tensor()) {
        run_args.tensor_args.emplace(LOGICAL_N, tensor_args.logical_n_tensor->mesh_tensor());
    }
    for (uint32_t link = 0; link < LINK_SEMAPHORES.size(); ++link) {
        run_args.global_semaphore_args.emplace(LINK_SEMAPHORES[link], std::cref(args.semaphore.at(link)));
    }
}

// Per-coord program build. One program per mesh coordinate: the device index, the fabric targets of the MUXes and
// the direction of each core depend on the coordinate.
// Op-specific name suffix avoids Unity-build collisions with sibling ring sdpa factories.
MeshWorkloadArtifacts::PerCoordProgram build_exp_ring_joint_sdpa_program_at(
    const ExpRingJointSDPAParams& operation_attributes,
    const ExpRingJointSDPAInputs& tensor_args,
    ExpRingJointSDPAResult& tensor_return_value,
    const ttnn::MeshCoordinate& coord) {
    const auto& args = operation_attributes;
    auto& output_tensors = tensor_return_value;
    /*
    The QKV inputs are fractured on the sequence dimension across ring_size.
    The sequence length comes in padded such that it is divisible by `TILE_HEIGHT * ring_size`.
    Therefore each device has `padded_N / ring_size` local tokens.

    Naming:
        - padded_N: the global, padded sequence length
        - local_padded_N: the local shard of the padded sequence length. local_padded_N = padded_N / ring_size
        - logical_n: the logical global sequence length. logical_n <= padded_N.
        - L: the logical joint sequence length

    input_tensor_q: B x NH x local_padded_N x DH
    input_tensor_k: B x NH x local_padded_N x DH
    input_tensor_v: B x NH x local_padded_N x DH

    gathered_input_tensor_k: B x NH x padded_N x DH
    gathered_input_tensor_v: B x NH x padded_N x DH

    joint_tensor_q: B x NH x L x DH
    joint_tensor_k: B x NH x L x DH
    joint_tensor_v: B x NH x L x DH

    output_tensor: B x NH x local_padded_N x DH
    joint_output_tensor: B x NH x L x DH


    The algorithm is roughly described below.
    - for each ring iteration:
        - read a Q chunk from input_tensor_q
        - for each KV chunk in local_padded_N:
            - on the first ring iteration, read from local input_tensor_k and input_tensor_v
            - otherwise, read from gathered_input_tensor_k and gathered_input_tensor_v
            - on the last ring iteration, also read from joint_tensor_k and joint_tensor_v
            - if the KV chunk is from the non-joint input and contains the global token index (logical_n - 1), generate
    a mask
            - else if the KV chunk is from non-joint input and contains the local token index (local_padded_N - 1),
    generate an attention mask
            - else if the KV chunk is from the joint input and contains the local token index (L - 1), generate a mask
            - compute attention
        - write the output Q chunk
        - if this is not the first ring iteration, do the LSE update.
    */

    log_debug(tt::LogOp, "DEBUG: create_descriptor is called");

    const auto& input_tensor_q = tensor_args.input_q;
    const auto& input_tensor_k = tensor_args.input_k;
    const auto& input_tensor_v = tensor_args.input_v;

    // Joint inputs are optional. The reader binds the joint tensors whether or not joints are present.
    // When absent, source the joint placeholder from input_q (see bind_parameters); L is forced to 0
    // below, so zero joint chunks run and the placeholder is never read.
    const bool has_joint = tensor_args.joint_q.has_value();
    const auto& joint_tensor_q = has_joint ? tensor_args.joint_q.value() : input_tensor_q;
    const auto& joint_tensor_k = has_joint ? tensor_args.joint_k.value() : input_tensor_q;
    const auto& joint_tensor_v = has_joint ? tensor_args.joint_v.value() : input_tensor_q;

    const auto& gathered_input_tensor_k = tensor_args.gathered_k;
    const auto& gathered_input_tensor_v = tensor_args.gathered_v;

    auto& output_tensor = output_tensors[EXP_RING_JOINT_SDPA_OUTPUT_IDX];
    auto& joint_output_tensor = output_tensors[EXP_RING_JOINT_SDPA_JOINT_OUTPUT_IDX];

    std::size_t q_chunk_size = args.get_q_chunk_size();
    std::size_t k_chunk_size = args.get_k_chunk_size();

    auto* mesh_device = input_tensor_q.device();
    uint32_t device_index = ccl::get_linearized_index_from_physical_coord(
        input_tensor_q, coord, args.cluster_axis);

    std::optional<MeshCoordinate> forward_coord = ccl::get_physical_neighbor_from_physical_coord(
        input_tensor_q,
        coord,
        1,
        args.topology,
        args.cluster_axis);

    std::optional<MeshCoordinate> backward_coord = ccl::get_physical_neighbor_from_physical_coord(
        input_tensor_q,
        coord,
        -1,
        args.topology,
        args.cluster_axis);

    auto scale = args.scale;
    if (not scale.has_value()) {
        scale = 1.0f / std::sqrt(static_cast<float>(input_tensor_q.logical_shape()[-1]));
    }

    const auto& q_shape = input_tensor_q.logical_shape();
    const auto& k_shape = gathered_input_tensor_k.logical_shape();
    const uint32_t B = q_shape[0], NH = q_shape[1], local_padded_N = q_shape[2], DH = q_shape[3];
    const uint32_t padded_N = k_shape[2];
    // Zero joint sequence length when there are no joint inputs (placeholder joint == input_q).
    const uint32_t L = has_joint ? joint_tensor_q.logical_shape()[2] : 0;

    const uint32_t local_padded_Nt = local_padded_N / tt::constants::TILE_HEIGHT;
    const uint32_t padded_Nt = padded_N / tt::constants::TILE_HEIGHT;
    // Find unpadded sequence lengths in tiles
    const uint32_t Lt = tt::div_up(L, tt::constants::TILE_HEIGHT);
    const uint32_t DHt = DH / tt::constants::TILE_WIDTH;
    const uint32_t logical_nt = tt::div_up(static_cast<uint32_t>(args.logical_n), tt::constants::TILE_HEIGHT);

    /*
    For non-causal case we must provide a padded mask if the K sequence length has been padded
    Note that we dont have this issue in non-causal case if Q is padded, since those pad tokens
    don't affect attention of unpadded tokens.
    In causal case, the causal mask takes care of masking K pad tokens.
    */

    const uint32_t Sq_chunk_t = q_chunk_size / tt::constants::TILE_HEIGHT;
    const uint32_t Sk_chunk_t = k_chunk_size / tt::constants::TILE_HEIGHT;

    // Trace-safe logical_n: args.logical_n is the worst-case placeholder (padded_N) and the kernels read
    // the live value. The placeholder already worst-cases every size derivation below EXCEPT three, which
    // a chunk-aligned placeholder resolves the wrong way — the two mask derivations (resolve to "no mask")
    // and the state-FIFO spare (resolves to "no one-chunk iter", the ANTI-worst case). CB geometry is
    // fixed at program creation, so all three are forced whenever the tensor is present.
    const bool has_logical_n_tensor = tensor_args.has_logical_n_tensor();

    // Lightweight mask: only needed when any K/joint dimension has padding that doesn't fill a chunk.
    const bool local_n_has_padding = (local_padded_Nt % Sk_chunk_t) != 0;
    const bool global_n_has_padding =
        has_logical_n_tensor || (args.logical_n % (Sk_chunk_t * tt::constants::TILE_HEIGHT)) != 0;
    const bool joint_has_padding = L > 0 && (L % (Sk_chunk_t * tt::constants::TILE_HEIGHT)) != 0;
    const bool needs_lightweight_mask = local_n_has_padding || global_n_has_padding || joint_has_padding;

    // Partial tile support when padding boundary falls inside a tile. The kernels stamp the live column
    // into the forced tile and gate the stamp off when that column is 0 (see partial_tile_present).
    const uint32_t global_n_partial_col = args.logical_n % tt::constants::TILE_HEIGHT;
    const uint32_t joint_l_partial_col = L % tt::constants::TILE_HEIGHT;
    const bool has_global_n_partial_tile = ttnn::operations::transformer::sdpa::ring_joint::partial_tile_present(
        global_n_partial_col, has_logical_n_tensor);
    const uint32_t partial_mask_tiles = (has_global_n_partial_tile ? 1 : 0) + (joint_l_partial_col != 0 ? 1 : 0);
    // Single CB holds: 1 neginf tile + up to 2 partial mask tiles
    const uint32_t total_lightweight_mask_tiles = 1 + partial_mask_tiles;

    const uint32_t num_local_q_chunks = tt::div_up(local_padded_N, q_chunk_size);
    const uint32_t num_joint_q_chunks = tt::div_up(L, q_chunk_size);
    const uint32_t num_q_chunks = num_local_q_chunks + num_joint_q_chunks;
    const uint32_t num_local_k_chunks = tt::div_up(local_padded_N, k_chunk_size);
    const uint32_t num_joint_k_chunks = tt::div_up(L, k_chunk_size);

    log_debug(tt::LogOp, "B: {}", B);
    log_debug(tt::LogOp, "NH: {}", NH);
    log_debug(tt::LogOp, "L: {}", L);
    log_debug(tt::LogOp, "DH: {}", DH);

    // Log padded dimensions
    log_debug(tt::LogOp, "local_padded_N: {}", local_padded_N);
    log_debug(tt::LogOp, "padded_N: {}", padded_N);
    log_debug(tt::LogOp, "L: {}", L);

    // Log tile dimensions
    log_debug(tt::LogOp, "DHt: {}", DHt);
    log_debug(tt::LogOp, "local_padded_Nt: {}", local_padded_Nt);
    log_debug(tt::LogOp, "padded_Nt: {}", padded_Nt);
    log_debug(tt::LogOp, "Lt: {}", Lt);

    // Log chunking parameters
    log_debug(tt::LogOp, "Sq_chunk_t: {}", Sq_chunk_t);
    log_debug(tt::LogOp, "Sk_chunk_t: {}", Sk_chunk_t);
    log_debug(tt::LogOp, "num_local_q_chunks: {}", num_local_q_chunks);
    log_debug(tt::LogOp, "num_joint_q_chunks: {}", num_joint_q_chunks);
    log_debug(tt::LogOp, "q_chunk_size: {}", q_chunk_size);
    log_debug(tt::LogOp, "k_chunk_size: {}", k_chunk_size);
    log_debug(tt::LogOp, "num_q_chunks: {}", num_q_chunks);
    log_debug(tt::LogOp, "num_local_k_chunks: {}", num_local_k_chunks);
    log_debug(tt::LogOp, "num_joint_k_chunks: {}", num_joint_k_chunks);

    MeshDevice* device = input_tensor_q.device();

    auto [math_fidelity, math_approx_mode, fp32_dest_acc_en, packer_l1_acc, dst_full_sync_en] =
        get_compute_kernel_config_args(mesh_device->arch(), args.compute_kernel_config);

    // Grid layout:
    //   user_grid:        Full grid from program_config (or device default). Contains SDPA workers + fabric MUX.
    //   sdpa_grid:        user_grid[:,:-1] — all columns except the last. SDPA workers (some are MUX writers).
    //   fabric_mux_col:   user_grid.x - 1 — last column reserved for fabric MUX kernel.
    //   sdpa_writer_range:  sdpa_grid columns 0..(sdpa_grid.x-3) — non-MUX SDPA writer cores.
    //   mux_writer_range:   sdpa_grid columns (sdpa_grid.x-2)..(sdpa_grid.x-1) — MUX fabric writer cores (2 links).
    const auto device_grid = mesh_device->compute_with_storage_grid_size();
    CoreCoord user_grid =
        args.program_config.has_value() ? args.program_config->compute_with_storage_grid_size : device_grid;
    const bool mux_on_bottom_row = exp_sdpa_mux_on_bottom_row();
    // Bottom-row experiment: SDPA keeps every column but gives up the two bottom rows (row y-1
    // hosts the MUX kernels, row y-2 idles so the SDPA row count stays even for the direction
    // split). Default: SDPA keeps every row but gives up the last column to the MUX kernels.
    CoreCoord sdpa_grid =
        mux_on_bottom_row ? CoreCoord{user_grid.x, user_grid.y - 2} : CoreCoord{user_grid.x - 1, user_grid.y};

    TT_FATAL(
        user_grid.x <= device_grid.x && user_grid.y <= device_grid.y,
        "user_grid ({}x{}) exceeds device grid ({}x{}).",
        user_grid.x,
        user_grid.y,
        device_grid.x,
        device_grid.y);
    TT_FATAL(
        sdpa_grid.x >= 3,
        "SDPA grid must have at least 3 columns (1+ pure SDPA + 2 MUX writers). "
        "user_grid has {} cols, sdpa_grid has {} cols.",
        user_grid.x,
        sdpa_grid.x);
    TT_FATAL(
        sdpa_grid.y % 2 == 0,
        "SDPA grid rows ({}) must be even so the backward/forward MUX client halves match.",
        sdpa_grid.y);
    // The row-half split determines the per-link worker count; derive it from the grid so the
    // bottom-row experiment (fewer rows) keeps the direction and termination groups uniform.
    const uint32_t num_workers_per_link = sdpa_grid.y / 2;
    TT_FATAL(
        num_workers_per_link == args.num_workers_per_link || mux_on_bottom_row,
        "num_workers_per_link ({}) must equal sdpa_grid.y / 2 ({}).",
        args.num_workers_per_link,
        num_workers_per_link);

    bool exp_approx_mode =
        args.program_config.has_value()
            ? (args.program_config->exp_approx_mode.has_value() ? args.program_config->exp_approx_mode.value() : true)
            : true;

    auto sdpa_grid_range = CoreRange({0, 0}, {sdpa_grid.x - 1, sdpa_grid.y - 1});
    uint32_t num_sdpa_cores = sdpa_grid.x * sdpa_grid.y;

    log_debug(tt::LogOp, "user_grid: {}", user_grid);
    log_debug(tt::LogOp, "sdpa_grid: {}", sdpa_grid);
    log_debug(tt::LogOp, "num_sdpa_cores: {}", num_sdpa_cores);

    /**
     * Head-serial passes over row-sized SEGMENTS. A head's num_q_chunks Q chunks are split into
     * segs_per_head = num_q_chunks / sdpa_grid.x segments of one row each; segment s (flat over
     * batch x head x segment) runs as pass p = s / rows on row y = s % rows, and core (x, y) owns
     * that segment's Q chunk x. segs_per_head == 1 is the original one-row-per-head layout.
     *
     * Per pass the pipeline is exactly the single-head pipeline: each core holds one Q chunk per
     * pass (all resident, read once) and one flash-attention accumulator state per pass (kept in
     * the L1 state FIFO, see cb_prev_out). A split head's K/V shard is streamed — and all-gather
     * forwarded — once per segment: the duplicate fabric writes carry identical bytes to identical
     * addresses, and each row's chunk-ready signals come from the same row on the previous device,
     * so every row's pipeline stays self-contained exactly as in the one-row-per-head layout.
     *
     * Splitting heads balances the grid when B*NH does not divide the row count: e.g. 14 heads on
     * 10 rows is 2 passes of 10-tile chunks (20 Q tile-rows on the bottleneck cores, 6 rows idle
     * on the second pass), while segs_per_head=2 makes it 3 passes of 5-tile chunks (15 Q
     * tile-rows on every core) — the per-core matmul work drops by a quarter.
     */
    const uint32_t rows = sdpa_grid.y;
    // Every segment must fill its row exactly: fewer chunks than columns would idle the trailing
    // columns, and the last two SDPA columns are the fabric MUX clients that perform the K/V
    // all-gather — an idle MUX column means that link never forwards its shard.
    TT_FATAL(
        num_q_chunks % sdpa_grid.x == 0,
        "Exp ring joint SDPA requires a head's Q chunks to fill a whole number of rows. Got "
        "num_q_chunks={} with {} columns. Adjust q_chunk_size so ceil(local_padded_N / "
        "q_chunk_size) is a multiple of {}.",
        num_q_chunks,
        sdpa_grid.x,
        sdpa_grid.x);
    const uint32_t segs_per_head = num_q_chunks / sdpa_grid.x;
    const uint32_t total_segments = B * NH * segs_per_head;
    const uint32_t num_passes = tt::div_up(total_segments, rows);

    // L1-bound: the CB budget must hold num_passes resident Q chunks + state-FIFO entries. The
    // caller's program config is responsible for picking (q_chunk, k_chunk, segs) that fit; an
    // oversized combination fails CB allocation at program build.
    constexpr uint32_t kMaxPasses = 3;
    TT_FATAL(
        num_passes <= kMaxPasses,
        "Exp ring joint SDPA supports at most {} head-segments per core row. "
        "Got B*NH={} x segs_per_head={} with {} rows (P={}).",
        kMaxPasses,
        B * NH,
        segs_per_head,
        rows,
        num_passes);

    log_debug(tt::LogOp, "num_passes (heads per row): {}", num_passes);

    // Depth of the L1 state FIFO (max_in max / sum_in sum / prev_out partial-out), in entries.
    //
    // A pass pops its own entry at its FIRST K chunk (the merge consumes `prev`) and pushes the
    // updated entry at its LAST K chunk, so num_passes entries are enough as long as a pass has at
    // least two K chunks: the pop has already freed the slot the push needs. A pass with exactly one
    // K chunk is the only case that reserves `cur` before popping `prev` (sdpa_inner_loop_step
    // reserves the new entry up front), which would deadlock at full depth — so give that case one
    // spare entry. The last active ring iteration is the only one that can be partial, and it
    // normalizes into cb_out instead of pushing to the FIFO, so it never needs the spare.
    // A pass that processes exactly ONE K/V chunk runs the state-FIFO entry (read + POST-step pop
    // of this pass's previous state) and the FIFO exit (PRE-step reserve + push of its new state)
    // around the SAME sdpa_inner_loop_step call — so the exit's reserve precedes the pop it needs.
    // Rows whose pass count fills the FIFO deadlock on that reserve. Give the FIFO one spare entry
    // whenever any ring iteration can process a single chunk: a one-chunk shard, or the
    // beyond-logical_n whole-chunk skip shaving a shard down to one chunk (a pad tail that
    // covers at least one full K chunk — first hit by the fl2va 1024x768 canvas at 4x32).
    bool some_iter_processes_one_chunk = has_logical_n_tensor || (num_local_k_chunks <= 1);
    for (uint32_t rid = 0; rid < args.ring_size && !some_iter_processes_one_chunk; ++rid) {
        uint32_t iter_chunks = 0;
        for (uint32_t kc = 0; kc < num_local_k_chunks; ++kc) {
            // Mirrors the kernels' kv_chunk_is_beyond_logical_n skip (joint chunks never skip).
            if (local_padded_Nt * rid + kc * Sk_chunk_t < logical_nt) {
                iter_chunks++;
            }
        }
        if (rid == args.ring_size - 1) {
            iter_chunks += num_joint_k_chunks;
        }
        some_iter_processes_one_chunk = (iter_chunks == 1);
    }
    const uint32_t state_fifo_entries = num_passes + (some_iter_processes_one_chunk ? 1 : 0);
    log_debug(tt::LogOp, "state_fifo_entries: {}", state_fifo_entries);

    // These tile capacity counts for CBs need to match the number of tiles expected by the kernel (softmax.cpp)
    // Q holds one chunk per pass; all of them stay resident for the whole op (read once).
    uint32_t q_tiles = num_passes * Sq_chunk_t * DHt;
    uint32_t k_tiles = Sk_chunk_t * DHt * 2;  // double buffer
    uint32_t v_tiles = Sk_chunk_t * DHt * 2;  // double buffer
    uint32_t qk_tiles = Sq_chunk_t * Sk_chunk_t;
    uint32_t out_im_tiles = Sq_chunk_t * DHt;
    uint32_t out0_t = Sq_chunk_t * DHt;  // finalized below once out_out_subblock_h is known
    uint32_t scale_tiles = 1;
    uint32_t statistics_tiles = Sq_chunk_t;  // Single column of values in each iteration

    // log all values
    log_debug(tt::LogOp, "q_tiles: {}", q_tiles);
    log_debug(tt::LogOp, "k_tiles: {}", k_tiles);
    log_debug(tt::LogOp, "v_tiles: {}", v_tiles);
    log_debug(tt::LogOp, "qk_tiles: {}", qk_tiles);
    log_debug(tt::LogOp, "statistics_tiles: {}", statistics_tiles);

    // Host code is responsible for determining matmul configuration
    const uint32_t dst_size = ttnn::get_dest_reg_count(args.compute_kernel_config);
    auto [qk_out_subblock_h, qk_out_subblock_w] =
        detail::determine_largest_subblock_size(Sq_chunk_t, Sk_chunk_t, dst_size);

    TT_FATAL(
        Sq_chunk_t % qk_out_subblock_h == 0,
        "Sq_chunk_t ({}) must be divisible by qk_out_subblock_h ({})",
        Sq_chunk_t,
        qk_out_subblock_h);
    const uint32_t qk_in0_num_subblocks = Sq_chunk_t / qk_out_subblock_h;

    // Streaming compute v2: eliminates row buffers via cb_push_back_hold_wr_ptr.
    // Ring joint has no causal/mask/sink/sliding/chunked flags — gating is simpler.
    // Streaming v2 requires q_num_subblocks > 1 (Sq_chunk_t > subblock_h) because the Phase 2
    // pipeline assumes at least one q_subblock iteration for correct softmax drain + SALAD overlap.
    const bool use_streaming_compute = !fp32_dest_acc_en && qk_out_subblock_h <= 2 &&
                                       Sk_chunk_t % (dst_size / qk_out_subblock_h) == 0 && qk_in0_num_subblocks > 1;

    auto [out_out_subblock_h, out_out_subblock_w] =
        detail::determine_largest_subblock_size(Sq_chunk_t, DHt, dst_size, use_streaming_compute ? 2 : UINT32_MAX);

    // Streaming: shrink cb_out to a 2-slot ping-pong (see sdpa_subblock_utils.hpp). Safe here
    // because every pass runs with q_per_core == 1 (one Q chunk per pass, head-serial), so
    // Phase-2's save_to_staging branch (pack at offset qktv_h*vDHt into a 2*qktv_h*vDHt buffer)
    // never fires — cross-ring-iteration state lives in the L1 state FIFO instead.
    if (use_streaming_compute) {
        out0_t = detail::streaming_cb_out_tiles(out_out_subblock_h, out_out_subblock_w, dst_size, Sq_chunk_t, DHt);
        TT_FATAL(
            Sq_chunk_t % out_out_subblock_h == 0,
            "Streaming cb_out drain requires Sq_chunk_t ({}) divisible by out_out_subblock_h ({})",
            Sq_chunk_t,
            out_out_subblock_h);
    }
    log_debug(tt::LogOp, "out0_t: {}", out0_t);
    log_debug(tt::LogOp, "use_streaming_compute: {}", use_streaming_compute);

    // log all values
    log_debug(tt::LogOp, "dst_size: {}", dst_size);
    log_debug(tt::LogOp, "qk_out_subblock_w: {}", qk_out_subblock_w);
    log_debug(tt::LogOp, "qk_out_subblock_h: {}", qk_out_subblock_h);
    log_debug(tt::LogOp, "qk_in0_num_subblocks: {}", qk_in0_num_subblocks);
    log_debug(tt::LogOp, "out_out_subblock_w: {}", out_out_subblock_w);
    log_debug(tt::LogOp, "out_out_subblock_h: {}", out_out_subblock_h);

    // Determine granularity for statistics computation
    // Each granularity must evenly divide its tile count to avoid dropping tiles
    const uint32_t stats_granularity = detail::find_valid_granularity(Sq_chunk_t, dst_size);
    const uint32_t sub_exp_granularity = detail::find_valid_granularity(Sk_chunk_t, dst_size);
    const uint32_t dht_granularity = detail::find_valid_granularity(DHt, dst_size);
    const uint32_t reduce_granularity = detail::find_valid_granularity(Sq_chunk_t, dst_size / 2);

    // Log these
    log_debug(tt::LogOp, "stats_granularity: {}", stats_granularity);
    log_debug(tt::LogOp, "sub_exp_granularity: {}", sub_exp_granularity);
    log_debug(tt::LogOp, "dht_granularity: {}", dht_granularity);
    log_debug(tt::LogOp, "reduce_granularity: {}", reduce_granularity);

    // Reduce ops need to multiply by a scalar. We always want to multiply by 1.0f
    class bfloat16 bfloat_identity_scalar(1.0f);
    uint32_t packed_identity_scalar = pack_two_bfloat16_into_uint32({bfloat_identity_scalar, bfloat_identity_scalar});

    const float scale_value = scale.value_or(1.0f);
    const uint32_t scale_packed = std::bit_cast<uint32_t>(scale_value);

    // log scale
    log_debug(tt::LogOp, "scale: {}", scale_value);

    /**
     * Create semaphores used for L1-L1 store-and-forward of KV between cores.
     * All of them start at 0 (INVALID). The reader sets the valid semaphore to VALID before any use.
     */
    const CoreRangeSet sdpa_grid_nodes(sdpa_grid_range);
    Group<SemaphoreSpec> semaphores;
    semaphores.push_back(SemaphoreSpec{.unique_id = SENDER_SEM, .target_nodes = sdpa_grid_nodes});
    semaphores.push_back(SemaphoreSpec{.unique_id = RECEIVER_SEM, .target_nodes = sdpa_grid_nodes});
    semaphores.push_back(SemaphoreSpec{.unique_id = VALID_SEM, .target_nodes = sdpa_grid_nodes});
    // Second receiver valid flag for the mcast ping-pong: K chunks land on receiver_semaphore_id,
    // V chunks on receiver_semaphore_b_id. With separate flags a receiver can post the
    // (reserve + flag-reset + ack) credit for chunk n+1 of a channel right after consuming chunk n,
    // so two row-broadcasts (V of chunk n, K of chunk n+1) can be in flight at once instead of the
    // injector paying a full receiver round trip between every mcast.
    semaphores.push_back(SemaphoreSpec{.unique_id = RECEIVER_B_SEM, .target_nodes = sdpa_grid_nodes});
    // Separate V-channel ack counter. The K/V ack totals must be counted independently: a
    // receiver's K credits run one chunk ahead of its V credits, so a single combined counter
    // would let the fast receivers' K(n+1) credits stand in for a slow receiver's missing V(n)
    // credit — the injector would multicast V(n) before that receiver reset its V flag, and the
    // relayed VALID would be erased by the late reset (observed deadlock). Counted per channel,
    // a receiver can be at most one credit ahead, and that credit is exactly the event the
    // injector waits on, so total >= 10*event_index implies every receiver posted this event.
    semaphores.push_back(SemaphoreSpec{.unique_id = SENDER_V_SEM, .target_nodes = sdpa_grid_nodes});
    // Split-head forwarding dedup buddy gate. With segs_per_head == 2 the two rows of an adjacent
    // pair (2i, 2i+1) process the SAME head against the SAME deterministic ring sequence in every
    // pass (when both rows are in the same fabric direction half), so their mux clients forward
    // byte-identical packets to identical remote addresses. The follower (odd) row's clients skip
    // forwarding entirely; the leader (even) row's injector — after its own per-link gate passes —
    // relays one on-chip semaphore inc per chunk to the follower's injector, which gates on this
    // semaphore instead of the (now silent) per-link semaphores.
    semaphores.push_back(SemaphoreSpec{.unique_id = BUDDY_GATE_SEM, .target_nodes = sdpa_grid_nodes});

    std::map<std::string, std::string> defines;
    defines["STATS_GRANULARITY"] = std::to_string(stats_granularity);
    defines["SUB_EXP_GRANULARITY"] = std::to_string(sub_exp_granularity);
    defines["DHT_GRANULARITY"] = std::to_string(dht_granularity);
    defines["REDUCE_GRANULARITY"] = std::to_string(reduce_granularity);
    defines["EXP_APPROX_MODE"] = std::to_string(exp_approx_mode);
    if (args.program_config.has_value() && args.program_config->min_blocked_pack_tiles.has_value()) {
        defines["SDPA_MIN_BLOCKED_PACK_TILES"] = std::to_string(*args.program_config->min_blocked_pack_tiles);
    }
    // The kernels gate their uses of the logical_n tensor and of the lightweight mask buffer on these defines.
    if (has_logical_n_tensor) {
        defines["HAS_LOGICAL_N_TENSOR"] = "1";
    }
    if (needs_lightweight_mask) {
        defines["NEEDS_LIGHTWEIGHT_MASK"] = "1";
    }

    tt::DataFormat q_df = tt::tt_metal::datatype_to_dataformat_converter(input_tensor_q.dtype());
    tt::DataFormat k_df = tt::tt_metal::datatype_to_dataformat_converter(gathered_input_tensor_k.dtype());
    tt::DataFormat v_df = tt::tt_metal::datatype_to_dataformat_converter(gathered_input_tensor_v.dtype());
    // Lightweight mask: both streaming and non-streaming paths use Float16_b
    // to support L1-accumulation and avoid Bfp4_b precision loss.
    tt::DataFormat mask_df = tt::DataFormat::Float16_b;
    tt::DataFormat out_df = tt::tt_metal::datatype_to_dataformat_converter(output_tensor.dtype());
    tt::DataFormat scalar_df = tt::DataFormat::Float16_b;
    tt::DataFormat im_df = tt::DataFormat::Float16_b;  // need to disable fp32 cbs (Issue #13364) fp32_dest_acc_en ?
                                                       // tt::DataFormat::Float32 : tt::DataFormat::Float16_b;
    tt::DataFormat stats_df = im_df;

    uint32_t q_tile_size = tt::tile_size(q_df);
    uint32_t k_tile_size = tt::tile_size(k_df);
    uint32_t v_tile_size = tt::tile_size(v_df);
    uint32_t mask_tile_size = tt::tile_size(mask_df);
    uint32_t out_tile_size = tt::tile_size(out_df);
    uint32_t scalar_tile_size = tt::tile_size(scalar_df);
    uint32_t im_tile_size = tt::tile_size(im_df);
    uint32_t stats_tile_size = tt::tile_size(stats_df);

    log_debug(tt::LogOp, "q_data_format: {}", q_df);
    log_debug(tt::LogOp, "k_data_format: {}", k_df);
    log_debug(tt::LogOp, "v_data_format: {}", v_df);
    log_debug(tt::LogOp, "mask_data_format: {}", mask_df);
    log_debug(tt::LogOp, "out_data_format: {}", out_df);
    log_debug(tt::LogOp, "scalar_data_format: {}", scalar_df);
    log_debug(tt::LogOp, "intermediate_data_format: {}", im_df);
    log_debug(tt::LogOp, "statistics_data_format: {}", stats_df);

    const auto sdpa_grid_set = CoreRangeSet(sdpa_grid_range);

    // Q input. NOTE: sized for resident Q here; the streamed-Q fallback below (search stream_q)
    // patches its num_entries down to one chunk when the resident total does not fit L1.
    Group<DataflowBufferSpec> dataflow_buffers;
    dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = Q_IN,
        .entry_size = q_tile_size,
        .num_entries = q_tiles,
        .data_format_metadata = q_df,
    });
    // K and V input buffers with aliased views (k_in + k_writer_in for K, v_in + v_writer_in for V) so
    // both compute and MUX writer can pop independently from the same L1 address space.
    dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = K_IN,
        .entry_size = k_tile_size,
        .num_entries = k_tiles,
        .data_format_metadata = k_df,
        .advanced_options = {.alias_with = {K_WRITER_IN}},
    });
    dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = K_WRITER_IN,
        .entry_size = k_tile_size,
        .num_entries = k_tiles,
        .data_format_metadata = k_df,
        .advanced_options = {.alias_with = {K_IN}},
    });
    dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = V_IN,
        .entry_size = v_tile_size,
        .num_entries = v_tiles,
        .data_format_metadata = v_df,
        .advanced_options = {.alias_with = {V_WRITER_IN}},
    });
    dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = V_WRITER_IN,
        .entry_size = v_tile_size,
        .num_entries = v_tiles,
        .data_format_metadata = v_df,
        .advanced_options = {.alias_with = {V_IN}},
    });

    // Lightweight mask: single buffer holds 1 neginf tile + up to 2 partial mask tiles
    if (needs_lightweight_mask) {
        dataflow_buffers.push_back(DataflowBufferSpec{
            .unique_id = MASK_IN,
            .entry_size = mask_tile_size,
            .num_entries = total_lightweight_mask_tiles,
            .data_format_metadata = mask_df,
        });
    }

    // scale input
    dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = SCALE_IN,
        .entry_size = scalar_tile_size,
        .num_entries = scale_tiles,
        .data_format_metadata = scalar_df,
    });

    // identity scale input
    dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = IDENTITY_SCALE_IN,
        .entry_size = scalar_tile_size,
        .num_entries = scale_tiles,
        .data_format_metadata = scalar_df,
    });

    // Running-max half of the L1 state FIFO (num_passes + 1 entries; see prev_out below).
    dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = MAX_IN,
        .entry_size = im_tile_size,
        .num_entries = state_fifo_entries * statistics_tiles,
        .data_format_metadata = im_df,
    });

    // Partial-output half of the L1 state FIFO.
    //
    // Head-serial passes keep one flash-attention accumulator state (max + sum + partial out) per
    // pass live across all ring iterations. The three state buffers (max_in, sum_in, prev_out) are
    // used as FIFOs: a pass pops its own state at its first K chunk and pushes the updated state at
    // its last K chunk, so the fixed cyclic pass order keeps each pass's state at the front when it
    // runs. See state_fifo_entries above for the depth derivation. Sizing stays an exact multiple of
    // the per-entry tile count so no entry straddles the ring-buffer wrap — intra-entry reads index
    // tiles relative to the CB front.
    //
    // Format is im_df (not out_df): these tiles are accumulator intermediates shared with the
    // out_im_A/out_im_B scratch halves, not DRAM-formatted output.
    dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = PREV_OUT,
        .entry_size = im_tile_size,
        .num_entries = state_fifo_entries * out_im_tiles,
        .data_format_metadata = im_df,
    });

    // column identity input
    dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = COL_IDENTITY,
        .entry_size = scalar_tile_size,
        .num_entries = scale_tiles,
        .data_format_metadata = scalar_df,
    });

    // cb_qk_im
    dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = QK_IM,
        .entry_size = im_tile_size,
        .num_entries = qk_tiles,
        .data_format_metadata = im_df,
    });

    // cb_out_im
    dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = OUT_IM_A,
        .entry_size = im_tile_size,
        .num_entries = out_im_tiles,
        .data_format_metadata = im_df,
    });

    // cb_out_accumulate_im
    dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = OUT_IM_B,
        .entry_size = im_tile_size,
        .num_entries = out_im_tiles,
        .data_format_metadata = im_df,
    });

    // cb_cur_max
    dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = MAX_A,
        .entry_size = stats_tile_size,
        .num_entries = statistics_tiles,
        .data_format_metadata = stats_df,
    });

    // cb_prev_max
    dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = MAX_B,
        .entry_size = stats_tile_size,
        .num_entries = statistics_tiles,
        .data_format_metadata = stats_df,
    });

    // cb_cur_sum
    dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = SUM_A,
        .entry_size = stats_tile_size,
        .num_entries = statistics_tiles,
        .data_format_metadata = stats_df,
    });

    // cb_prev_sum
    dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = SUM_B,
        .entry_size = stats_tile_size,
        .num_entries = statistics_tiles,
        .data_format_metadata = stats_df,
    });

    // cb_exp_max_diff
    dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = EXP_MAX_DIFF,
        .entry_size = stats_tile_size,
        .num_entries = statistics_tiles,
        .data_format_metadata = stats_df,
    });

    // Output
    dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = OUT,
        .entry_size = out_tile_size,
        .num_entries = out0_t,
        .data_format_metadata = out_df,
    });

    // stats output
    dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = MAX_OUT,
        .entry_size = im_tile_size,
        .num_entries = statistics_tiles,
        .data_format_metadata = im_df,
    });

    // Streaming compute v2: 1-tile recip scratch buffer for normalize_row_streaming.
    // Ring joint keeps a separate scale_in buffer, so the recip scratch is its own buffer.
    if (use_streaming_compute) {
        dataflow_buffers.push_back(DataflowBufferSpec{
            .unique_id = RECIP_SCRATCH,
            .entry_size = im_tile_size,
            .num_entries = 1,
            .data_format_metadata = im_df,
        });
    }

    // Compute RISCs cannot NoC-read DRAM, so the reader publishes derived values here (slots per
    // ring_joint_derived_slots.hpp) and compute reads them with read_tile_value. Must be UInt32:
    // read_tile_value's indexing follows the buffer format, and a float format misreads these raw words.
    if (has_logical_n_tensor) {
        constexpr uint32_t kDerivedPageBytes = 64;
        static_assert(
            ttnn::operations::transformer::sdpa::ring_joint::kDerivedSlotCount * sizeof(uint32_t) <= kDerivedPageBytes,
            "derived slots must fit the page");
        dataflow_buffers.push_back(DataflowBufferSpec{
            .unique_id = DERIVED,
            .entry_size = kDerivedPageBytes,
            .num_entries = 1,
            .data_format_metadata = tt::DataFormat::UInt32,
        });
    }

    // sum_out belongs to the multi-Q DRAM round-trip, which head-serial passes never take (every
    // pass runs with q_per_core == 1); the kernel's cb_sum_out is only touched in the staging branch,
    // which is dead at q_per_core == 1. sum_out and signal are placeholders (see below).
    // sum_in is the running-sum half of the L1 state FIFO — see prev_out.
    if (use_streaming_compute) {
        dataflow_buffers.push_back(DataflowBufferSpec{
            .unique_id = SUM_IN,
            .entry_size = stats_tile_size,
            .num_entries = state_fifo_entries * statistics_tiles,
            .data_format_metadata = stats_df,
        });
    }

    // The compute kernel names sum_out and signal as operands of the multi-Q staging branch, which this op never takes
    // (q_per_core == 1). Each is the smallest buffer that gives the kernel a valid name. The legacy op allocated
    // neither, so the streamed-Q decision below leaves them out; the final L1 check counts them.
    for (const auto& placeholder : {SUM_OUT, SIGNAL}) {
        dataflow_buffers.push_back(DataflowBufferSpec{
            .unique_id = placeholder,
            .entry_size = kPlaceholderEntrySize,
            .num_entries = 1,
            .data_format_metadata = im_df,
        });
    }

    // Streamed-Q fallback: if the buffers do not fit L1 with all num_passes Q chunks resident, keep
    // only one chunk resident; the reader then re-reads each pass's Q every ring iteration and
    // compute pops it at the end of the pass. Buys back (num_passes - 1) * Sq_chunk_t * DHt tiles,
    // which at H3 15s (q=320, k=384, P=2) is the difference between fitting and not.
    // See exp_more_heads_per_row.md §9.
    // Buffers must end below the lowest live L1 buffer (validate_circular_buffer_region enforces
    // exactly this). In the pipeline, global semaphores and persistent buffers occupy the top of
    // L1, so budgeting against the raw L1 size over-promises and the program clashes at allocate.
    const auto lowest_l1_buffer = mesh_device->lowest_occupied_compute_l1_address();
    const uint32_t cb_space_top = lowest_l1_buffer.has_value() ? static_cast<uint32_t>(lowest_l1_buffer.value())
                                                               : mesh_device->l1_size_per_core();
    const uint32_t usable_l1 =
        cb_space_top - mesh_device->allocator()->get_base_allocator_addr(tt::tt_metal::HalMemType::L1);
    // An aliased view shares its buffer's L1. The placeholders are left out of the streamed-Q decision (see above).
    const auto counts_toward_budget = [](const DataflowBufferSpec& dfb) {
        return dfb.unique_id != K_WRITER_IN && dfb.unique_id != V_WRITER_IN && dfb.unique_id != SUM_OUT &&
               dfb.unique_id != SIGNAL;
    };
    uint64_t total_cb_bytes = 0;
    for (const auto& dfb : dataflow_buffers) {
        if (counts_toward_budget(dfb)) {
            total_cb_bytes += static_cast<uint64_t>(dfb.entry_size) * dfb.num_entries;
        }
    }
    const bool stream_q = (num_passes > 1) && (total_cb_bytes > usable_l1);
    if (stream_q) {
        auto& q_in = dataflow_buffers.front();  // Q_IN is the first buffer pushed
        total_cb_bytes -= static_cast<uint64_t>(q_in.entry_size) * q_in.num_entries;
        q_in.num_entries = Sq_chunk_t * DHt;
        total_cb_bytes += static_cast<uint64_t>(q_in.entry_size) * q_in.num_entries;
    }
    // The placeholders do take L1, so the final check counts them.
    total_cb_bytes += 2 * kPlaceholderEntrySize;
    TT_FATAL(
        total_cb_bytes <= usable_l1,
        "Exp ring joint SDPA CBs need {} B but only {} B of L1 are usable at this chunk shape "
        "(q_chunk={}, k_chunk={}, passes={}); reduce k_chunk_size.",
        total_cb_bytes,
        usable_l1,
        q_chunk_size,
        k_chunk_size,
        num_passes);
    log_debug(tt::LogOp, "stream_q: {}", stream_q);

    /**
     * Build per-row store-and-forward chains.
     *
     * Head-serial passes place num_passes heads on every row, and every pass of a row runs on the
     * same cores (logical x in [0, num_q_chunks)), so a row has ONE chain shared by all its passes.
     * One injector per row is required, not merely convenient: each MUX writer pre-configures a
     * single fabric atomic-inc destination for the whole op (see exp_ring_joint_writer.cpp), so
     * every pass of a row must signal the same injector core.
     */
    struct CoreWork {
        CoreCoord logical_core;
        CoreCoord physical_core;
        // Q work descriptor: this core owns flat chunks q_base + p * q_stride for p in [0, q_count).
        uint32_t q_base = 0;
        uint32_t q_stride = 0;
        uint32_t q_count = 0;
    };

    struct CoreChainInfo {
        bool participates = false;
        bool is_injector = false;
        bool is_sink = false;
        CoreCoord prev_physical = CoreCoord{0, 0};
        CoreCoord next_physical = CoreCoord{0, 0};
        uint32_t mcast_num_dests = 0;
        uint32_t mcast_sender_wait = 0;
    };

    std::vector<CoreWork> core_work(num_sdpa_cores);
    std::vector<CoreChainInfo> core_chain_info(num_sdpa_cores);

    /**
     * Row-aligned work assignment over head-segments. The flat chunk encoding is unchanged:
     *     flat = (batch * NH + head) * num_q_chunks + q_chunk
     * Pass p of core (x, y) owns segment s = p * rows + y, chunk x within it. Since
     * num_q_chunks = segs_per_head * sdpa_grid.x, the flat id collapses to the same affine form
     * the kernels already consume:
     *     flat = (s / segs_per_head) * num_q_chunks + (s % segs_per_head) * sdpa_grid.x + x
     *          = s * sdpa_grid.x + x = q_base + p * q_stride
     * with q_base = y * sdpa_grid.x + x and q_stride = rows * sdpa_grid.x.
     *
     * Two properties the kernels rely on:
     *   - every kernel derives (batch, head, q_chunk) from the flat id per pass, so a
     *     pass-dependent q_chunk (segments) needs no kernel change;
     *   - when total_segments % rows != 0 an entire row idles the final pass, so all cores of a
     *     row always run the same number of passes (required for K/V CB pointer lockstep under
     *     mcast).
     */
    const uint32_t q_stride = rows * sdpa_grid.x;
    for (uint32_t i = 0; i < num_sdpa_cores; ++i) {
        const CoreCoord core = {i % sdpa_grid.x, i / sdpa_grid.x};
        auto& work = core_work.at(i);
        work.logical_core = core;
        work.physical_core = device->worker_core_from_logical_core(core);
        work.q_base = core.y * sdpa_grid.x + core.x;
        work.q_stride = q_stride;
        work.q_count = 0;
        for (uint32_t p = 0; p < num_passes; ++p) {
            const uint32_t seg_id = p * rows + core.y;
            if (seg_id >= total_segments) {
                break;
            }
            work.q_count++;
        }
    }

    log_debug(
        tt::LogOp,
        "[ExpRingJointSDPA] grid={}x{}={} cores, B={}, NH={}, num_q_chunks={}({} local+{} joint), "
        "passes_per_row={}, q_stride={}",
        sdpa_grid.x,
        sdpa_grid.y,
        num_sdpa_cores,
        B,
        NH,
        num_q_chunks,
        num_local_q_chunks,
        num_joint_q_chunks,
        num_passes,
        q_stride);

    // One chain per row, over that row's participating cores in ascending logical x (which is
    // ascending physical x within a row). Injector is refined below for DRAM channel spreading.
    std::vector<std::vector<uint32_t>> row_chain_cores(rows);
    for (uint32_t y = 0; y < rows; ++y) {
        auto& chain_cores = row_chain_cores[y];
        for (uint32_t x = 0; x < sdpa_grid.x; ++x) {
            const uint32_t core_idx = y * sdpa_grid.x + x;
            if (core_work.at(core_idx).q_count == 0) {
                continue;
            }
            chain_cores.push_back(core_idx);
        }

        if (chain_cores.size() < 2) {
            continue;  // a single-core row needs no store-and-forward
        }

        for (std::size_t idx = 0; idx < chain_cores.size(); ++idx) {
            const uint32_t core_idx = chain_cores[idx];
            auto& chain = core_chain_info.at(core_idx);

            chain.participates = true;
            chain.is_injector = (idx == 0);
            chain.is_sink = (idx + 1 == chain_cores.size());

            if (idx > 0) {
                chain.prev_physical = core_work.at(chain_cores[idx - 1]).physical_core;
            }
            if (idx + 1 < chain_cores.size()) {
                const uint32_t next_core_idx = chain_cores[idx + 1];
                chain.next_physical = core_work.at(next_core_idx).physical_core;
            }
        }
    }

    {
        uint32_t num_chains = 0;
        std::string hist_str;
        for (uint32_t y = 0; y < rows; ++y) {
            if (row_chain_cores[y].size() >= 2) {
                num_chains++;
                hist_str += std::to_string(row_chain_cores[y].size()) + " ";
            }
        }
        log_debug(
            tt::LogOp,
            "[ExpRingJointSDPA] {} row chains (lengths: {})",
            num_chains,
            hist_str.empty() ? "none" : hist_str);
    }

    // Multicast eligibility, evaluated per row. All-or-nothing: mcast is mandatory for this op, so
    // a single ineligible row is a hard error below rather than a per-row fallback.
    uint32_t mcast_chains = 0;
    {
        struct McastCandidate {
            std::vector<uint32_t> core_indices;
        };
        std::vector<McastCandidate> candidates;
        candidates.reserve(rows);
        bool all_eligible = true;

        for (uint32_t y = 0; y < rows && all_eligible; ++y) {
            const auto& chain_cores = row_chain_cores[y];
            if (chain_cores.size() < 2) {
                continue;
            }

            // Condition 1: all physical cores share the same Y coordinate.
            const uint32_t ref_y = core_work[chain_cores[0]].physical_core.y;
            bool same_row = true;
            for (std::size_t ci = 1; ci < chain_cores.size(); ++ci) {
                if (core_work[chain_cores[ci]].physical_core.y != ref_y) {
                    same_row = false;
                    break;
                }
            }
            if (!same_row) {
                all_eligible = false;
                log_debug(tt::LogOp, "Row {}: mcast ineligible - cores span multiple physical rows", y);
                break;
            }

            // Condition 2: no non-chain worker core inside the mcast rectangle.
            uint32_t min_x = core_work[chain_cores[0]].physical_core.x;
            uint32_t max_x = min_x;
            for (const auto& ci : chain_cores) {
                const uint32_t x = core_work[ci].physical_core.x;
                min_x = std::min(min_x, x);
                max_x = std::max(max_x, x);
            }

            bool has_gap = false;
            for (uint32_t ci = 0; ci < num_sdpa_cores; ++ci) {
                const auto& phys = core_work[ci].physical_core;
                if (phys.y != ref_y || phys.x < min_x || phys.x > max_x) {
                    continue;
                }
                if (std::find(chain_cores.begin(), chain_cores.end(), ci) == chain_cores.end()) {
                    has_gap = true;
                    break;
                }
            }
            if (has_gap) {
                all_eligible = false;
                log_debug(tt::LogOp, "Row {}: mcast ineligible - non-chain worker core inside mcast rectangle", y);
                break;
            }

            // Every participating core owns one Q chunk per head-serial pass.
            candidates.push_back(McastCandidate{chain_cores});
        }

        if (all_eligible && !candidates.empty()) {
            mcast_chains = candidates.size();
            // Track injector physical X columns for DRAM channel spreading across rows.
            std::vector<uint32_t> injector_phys_x;
            injector_phys_x.reserve(candidates.size());
            for (const auto& cand : candidates) {
                const uint32_t chain_size = cand.core_indices.size();
                const uint32_t num_receivers = chain_size - 1;

                uint32_t injector_idx = cand.core_indices[0];
                for (const auto& ci : cand.core_indices) {
                    if (core_chain_info[ci].is_injector) {
                        injector_idx = ci;
                        break;
                    }
                }

                // Reselect injector for DRAM channel spreading: pick the core whose physical X is
                // furthest from all previously chosen injectors.
                {
                    uint32_t best_idx = injector_idx;
                    uint32_t best_dist = 0;
                    for (const auto& ci : cand.core_indices) {
                        const uint32_t phys_x = core_work[ci].physical_core.x;
                        uint32_t min_dist = UINT32_MAX;
                        for (uint32_t ix : injector_phys_x) {
                            const uint32_t d = (phys_x > ix) ? (phys_x - ix) : (ix - phys_x);
                            min_dist = std::min(min_dist, d);
                        }
                        if (min_dist > best_dist) {
                            best_dist = min_dist;
                            best_idx = ci;
                        }
                    }
                    if (best_idx != injector_idx) {
                        core_chain_info[injector_idx].is_injector = false;
                        core_chain_info[injector_idx].is_sink = true;
                        core_chain_info[best_idx].is_injector = true;
                        core_chain_info[best_idx].is_sink = false;
                        injector_idx = best_idx;
                    }
                }
                injector_phys_x.push_back(core_work[injector_idx].physical_core.x);

                uint32_t min_x = core_work[cand.core_indices[0]].physical_core.x;
                uint32_t max_x = min_x;
                for (std::size_t ci = 1; ci < cand.core_indices.size(); ++ci) {
                    const uint32_t x = core_work[cand.core_indices[ci]].physical_core.x;
                    min_x = std::min(min_x, x);
                    max_x = std::max(max_x, x);
                }
                const uint32_t injector_y = core_work[injector_idx].physical_core.y;
                const CoreCoord rect_start = CoreCoord{min_x, injector_y};
                const CoreCoord rect_end = CoreCoord{max_x, injector_y};

                // noc_async_write_multicast (non-loopback) never writes to self, so
                // num_dests must be num_receivers (chain_size - 1), not chain_size.
                const uint32_t mcast_num_dests = num_receivers;

                auto& injector_chain = core_chain_info[injector_idx];
                injector_chain.prev_physical = rect_start;
                injector_chain.next_physical = rect_end;
                injector_chain.mcast_num_dests = mcast_num_dests;
                injector_chain.mcast_sender_wait = num_receivers;

                for (const auto& ci : cand.core_indices) {
                    if (ci == injector_idx) {
                        continue;
                    }
                    auto& receiver_chain = core_chain_info[ci];
                    receiver_chain.prev_physical = core_work[injector_idx].physical_core;
                    receiver_chain.next_physical = CoreCoord{0, 0};
                    receiver_chain.is_sink = true;
                }

                log_debug(
                    tt::LogOp,
                    "Row mcast enabled - {} receivers, injector core {} (phys_x={}), num_dests={} -> rect "
                    "({},{}) to ({},{})",
                    num_receivers,
                    injector_idx,
                    core_work[injector_idx].physical_core.x,
                    mcast_num_dests,
                    rect_start.x,
                    rect_start.y,
                    rect_end.x,
                    rect_end.y);
            }
        }

        log_debug(
            tt::LogOp,
            "Multicast eligibility: {}/{} row chains using mcast (all-or-nothing)",
            mcast_chains,
            static_cast<uint32_t>(candidates.size()));
    }

    log_debug(
        tt::LogOp,
        "[ExpRingJointSDPA] mcast: {} ({}/{} chains)",
        mcast_chains > 0 ? "ENABLED" : "DISABLED",
        mcast_chains,
        mcast_chains > 0 ? mcast_chains
                         : static_cast<uint32_t>(std::count_if(
                               core_chain_info.begin(), core_chain_info.end(), [](const CoreChainInfo& c) {
                                   return c.is_injector;
                               })));

    // Validate that mcast is enabled on all chains
    {
        const uint32_t total_chains = std::count_if(
            core_chain_info.begin(), core_chain_info.end(), [](const CoreChainInfo& c) { return c.is_injector; });
        TT_FATAL(
            mcast_chains == total_chains,
            "Exp ring joint SDPA requires mcast on all chains. Got {}/{} chains using mcast.",
            mcast_chains,
            total_chains);
    }

    // mcast_enabled now that chain construction is complete
    const bool mcast_enabled = mcast_chains > 0;

    // Map core row -> injector physical coordinates for MUX writer signaling. Per row (not per
    // head) because all passes of a row share one injector — the MUX writer bakes a single
    // atomic-inc destination for the whole op.
    std::vector<std::optional<CoreCoord>> injector_physical_by_row(rows);
    for (uint32_t ci = 0; ci < num_sdpa_cores; ++ci) {
        if (core_chain_info[ci].is_injector) {
            injector_physical_by_row.at(core_work[ci].logical_core.y) = core_work[ci].physical_core;
        }
    }

    // Split-head forwarding dedup roles (see the buddy_gate semaphore comment). Enabled per row
    // pair (2i, 2i+1), which shares one head in EVERY pass when segs_per_head == 2 and the row
    // count is even (head = (p*rows + y) / 2, and p*rows is even). Requirements per pair: same
    // fabric direction half (identical deterministic ring sequences and identical remote
    // destination device — the cross-direction middle pair keeps duplicate forwarding), equal
    // q_count (identical gate schedules), and both injectors known. Roles: 0 = none (forward and
    // gate as before), 1 = leader (forward; relay gate to buddy), 2 = follower (skip forwarding;
    // gate on the leader's relay).
    std::vector<uint32_t> row_dedup_role(sdpa_grid.y, 0);
    std::vector<CoreCoord> row_buddy_injector(sdpa_grid.y, CoreCoord{0, 0});
    if (mcast_chains > 0 && segs_per_head == 2 && (sdpa_grid.y % 2 == 0)) {
        for (uint32_t y = 0; y + 1 < sdpa_grid.y; y += 2) {
            const uint32_t yf = y + 1;
            const bool same_direction = (y < num_workers_per_link) == (yf < num_workers_per_link);
            const uint32_t qc_leader = core_work.at(y * sdpa_grid.x).q_count;
            const uint32_t qc_follower = core_work.at(yf * sdpa_grid.x).q_count;
            const auto& inj_leader = injector_physical_by_row.at(y);
            const auto& inj_follower = injector_physical_by_row.at(yf);
            if (same_direction && qc_leader == qc_follower && qc_leader > 0 && inj_leader.has_value() &&
                inj_follower.has_value()) {
                row_dedup_role[y] = 1;
                row_dedup_role[yf] = 2;
                row_buddy_injector[y] = inj_follower.value();
                row_buddy_injector[yf] = inj_leader.value();
            }
        }
    }

    // Follower rows send nothing over fabric, so they do not connect to the MUX at all: each MUX
    // has channels only for the FORWARDING rows of its column and direction half, and the freed L1
    // goes into deeper per-channel buffering (num_buffers_per_channel is scaled up by the client
    // reduction). With dedup off every row forwards and this reduces to the original 1:1 layout.
    uint32_t fwd_rows_dir0 = 0;
    uint32_t fwd_rows_dir1 = 0;
    for (uint32_t y = 0; y < sdpa_grid.y; ++y) {
        if (row_dedup_role[y] == 2) {
            continue;
        }
        if (y < num_workers_per_link) {
            fwd_rows_dir0++;
        } else {
            fwd_rows_dir1++;
        }
    }
    TT_FATAL(
        fwd_rows_dir0 == fwd_rows_dir1 && fwd_rows_dir0 > 0,
        "Split-head dedup produced asymmetric forwarding groups ({} backward vs {} forward): the "
        "shared MUX config and termination count require equal per-direction client counts.",
        fwd_rows_dir0,
        fwd_rows_dir1);
    const uint32_t num_mux_clients_per_group = fwd_rows_dir0;

    // ---- Fabric MUXes (the runtime adds the MUX kernels and their L1) ----
    // Default: MUX cores are placed at the last x coordinate of the user grid.
    //   Backward MUX: first y (0) and last y (sdpa_grid.y - 1). Forward MUX: middle y - 1 and middle y.
    // Bottom-row experiment: MUX cores sit on the last ROW of the user grid, transposing the same
    //   arrangement — backward at the first and last x, forward at the middle pair.
    const uint32_t mid = mux_on_bottom_row ? sdpa_grid.x / 2 : sdpa_grid.y / 2;
    const uint32_t fabric_mux_col = user_grid.x - 1;  // Last column of user_grid (default placement)
    const uint32_t fabric_mux_row = user_grid.y - 1;  // Last row of user_grid (bottom-row placement)
    const bool mux_top_cluster = exp_sdpa_mux_top_cluster();
    const std::vector<CoreCoord> mux_backward_logical_cores =
        mux_on_bottom_row ? std::vector<CoreCoord>{{0, fabric_mux_row}, {sdpa_grid.x - 1, fabric_mux_row}}
        : mux_top_cluster ? std::vector<CoreCoord>{{fabric_mux_col, 0}, {fabric_mux_col, 1}}
                          : std::vector<CoreCoord>{{fabric_mux_col, 0}, {fabric_mux_col, sdpa_grid.y - 1}};
    const std::vector<CoreCoord> mux_forward_logical_cores =
        mux_on_bottom_row ? std::vector<CoreCoord>{{mid - 1, fabric_mux_row}, {mid, fabric_mux_row}}
        : mux_top_cluster ? std::vector<CoreCoord>{{fabric_mux_col, 2}, {fabric_mux_col, 3}}
                          : std::vector<CoreCoord>{{fabric_mux_col, mid - 1}, {fabric_mux_col, mid}};

    // The caller's num_buffers_per_channel is calibrated for one channel per row; with follower
    // rows disconnected, redistribute the same L1 across the remaining channels.
    const uint32_t num_mux_buffers_per_channel =
        args.num_buffers_per_channel * num_workers_per_link / num_mux_clients_per_group;
    TT_FATAL(
        num_mux_buffers_per_channel <= std::numeric_limits<uint8_t>::max(),
        "Exp ring joint SDPA fabric MUX needs {} buffers per channel, more than a MUX channel holds ({}).",
        num_mux_buffers_per_channel,
        std::numeric_limits<uint8_t>::max());

    // One MUX per (direction, link): direction 0 is backward (top row half), 1 is forward (bottom row half).
    // The link is the fabric writer column: column sdpa_grid.x-2 is link 0, column sdpa_grid.x-1 is link 1.
    const std::array<std::optional<MeshCoordinate>, 2> direction_peer = {backward_coord, forward_coord};
    const std::array<const std::vector<CoreCoord>*, 2> direction_mux_cores = {
        &mux_backward_logical_cores, &mux_forward_logical_cores};
    const auto mux_name = [](uint32_t direction, uint32_t link) {
        return FabricMuxSpecName{fmt::format("mux_{}_{}", direction == 0 ? "bwd" : "fwd", link)};
    };
    // The fabric writer KernelSpec of the forwarding rows of `direction` on link `link`.
    const auto mux_writer_name = [](uint32_t direction, uint32_t link) {
        return KernelSpecName{fmt::format("writer_fabric_{}_{}", direction == 0 ? "bwd" : "fwd", link)};
    };
    // The client that terminates the MUX of `direction` on link `link`: the first forwarding row of the direction half
    // in the link's column, as in the legacy op.
    const auto termination_master_node = [&](uint32_t direction, uint32_t link) {
        uint32_t row = direction * num_workers_per_link;
        while (row + 1 < (direction + 1) * num_workers_per_link && row_dedup_role.at(row) == 2) {
            row++;
        }
        return CoreCoord{sdpa_grid.x - 2 + link, row};
    };
    const auto self_node_id = mesh_device->get_fabric_node_id(coord);
    Group<FabricMuxSpec> fabric_muxes;
    for (uint32_t direction = 0; direction < 2; ++direction) {
        if (!direction_peer[direction].has_value()) {
            continue;
        }
        const FabricTarget target =
            fabric_target(*mesh_device, self_node_id, mesh_device->get_fabric_node_id(*direction_peer[direction]));
        for (uint32_t link = 0; link < args.num_links; ++link) {
            fabric_muxes.push_back(FabricMuxSpec{
                .unique_id = mux_name(direction, link),
                .node = direction_mux_cores[direction]->at(link),
                .target = target,
                .link = link,
                .num_buffers_per_channel = static_cast<uint8_t>(num_mux_buffers_per_channel),
                .version_specific_config =
                    FabricMuxSpecV1Config{
                        .termination_master =
                            {
                                .kernel = mux_writer_name(direction, link),
                                .node = termination_master_node(direction, link),
                            },
                    },
            });
        }
    }

    // All-gather CT args for the fabric writer (integrated K/V all-gather on MUX client columns)
    const uint32_t ag_page_size = input_tensor_k.mesh_buffer().page_size();
    const size_t ag_packet_size_bytes = tt::tt_fabric::get_tt_fabric_channel_buffer_size_bytes(*mesh_device);
    constexpr uint32_t max_scatter_addresses = 4;
    const uint32_t ag_packet_size_in_pages =
        std::min(static_cast<uint32_t>(ag_packet_size_bytes / ag_page_size), max_scatter_addresses);

    // K/V tensor shape info for all-gather RT args
    const auto& ag_input_shape = input_tensor_k.padded_shape();
    const auto& ag_output_shape = gathered_input_tensor_k.padded_shape();
    TT_ASSERT(!(ag_input_shape[3] % tt::constants::TILE_WIDTH));
    TT_ASSERT(!(ag_output_shape[3] % tt::constants::TILE_WIDTH));
    const uint32_t ag_output_Wt = ag_output_shape[3] / tt::constants::TILE_WIDTH;
    const uint32_t ag_output_Ht = ag_output_shape[2] / tt::constants::TILE_HEIGHT;

    // Fabric writer splits. The fabric writer is one kernel per fabric MUX, on the forwarding rows of the MUX's link
    // column and direction half, plus one follower kernel on the split-head dedup follower rows of both columns (they
    // forward nothing and bind no MUX). The non-fabric writer runs on columns 0..(sdpa_grid.x-3).
    struct WriterSplit {
        KernelSpecName name;
        std::set<CoreRange> nodes;
        std::optional<FabricMuxSpecName> mux;
        // The link whose per-link semaphore the split binds as out_ready. The follower never reads out_ready, and
        // binds link 0's.
        uint32_t out_ready_link = 0;
    };
    constexpr uint32_t kNumFabricMuxWriters = 4;
    constexpr uint32_t kFollowerWriter = kNumFabricMuxWriters;
    std::array<WriterSplit, kNumFabricMuxWriters + 1> writer_splits;
    for (uint32_t direction = 0; direction < 2; ++direction) {
        for (uint32_t link = 0; link < 2; ++link) {
            auto& split = writer_splits[(2 * direction) + link];
            split.name = mux_writer_name(direction, link);
            if (direction_peer[direction].has_value() && link < args.num_links) {
                split.mux = mux_name(direction, link);
            }
            split.out_ready_link = link;
        }
    }
    writer_splits[kFollowerWriter].name = KernelSpecName{"writer_fabric_follower"};
    const auto fabric_writer_of = [&](const CoreCoord& core) -> uint32_t {
        if (row_dedup_role.at(core.y) == 2) {
            return kFollowerWriter;
        }
        const uint32_t direction = (core.y < num_workers_per_link) ? 0 : 1;
        const uint32_t link = (core.x == sdpa_grid.x - 1) ? 1 : 0;
        return (2 * direction) + link;
    };
    // Fabric writer: columns sdpa_grid.x-2 and sdpa_grid.x-1 (backward and forward MUX clients)
    for (uint32_t y = 0; y < sdpa_grid.y; ++y) {
        for (uint32_t x = sdpa_grid.x - 2; x < sdpa_grid.x; ++x) {
            const CoreCoord core = {x, y};
            writer_splits.at(fabric_writer_of(core)).nodes.insert(CoreRange(core));
        }
    }
    // Each MUX writer runs on exactly the clients that its MUX was sized for.
    for (uint32_t i = 0; i < kNumFabricMuxWriters; ++i) {
        const auto& split = writer_splits[i];
        TT_FATAL(!split.nodes.empty(), "Fabric MUX writer {} has no node.", *split.name);
        if (!split.mux.has_value()) {
            continue;
        }
        const auto clients = corerange_to_cores(CoreRangeSet(split.nodes));
        TT_FATAL(
            clients.size() == num_mux_clients_per_group,
            "Fabric MUX writer {} has {} clients, but its MUX expects {}.",
            *split.name,
            clients.size(),
            num_mux_clients_per_group);
    }

    // Live-length tensor for all three kernels -- each derives chunk-skip counts from it and
    // the credit/gate protocol requires they agree.
    KernelSpec::CompilerOptions::Defines kernel_defines(defines);
    auto writer_fabric_defines = defines;
    writer_fabric_defines["USE_MUX"] = "1";

    // Reader: Q/K/V and the gathered K/V into compute's buffers and the fabric writer's views, plus the
    // store-and-forward chains.
    KernelSpec reader{
        .unique_id = READER,
        .source = "ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels/dataflow/exp_ring_joint_reader.cpp",
        .compiler_options = {.defines = kernel_defines},
        .dfb_bindings =
            {
                dfb_binding(Q_IN, DFBEndpointType::PRODUCER),
                dfb_binding(K_IN, DFBEndpointType::PRODUCER),
                dfb_binding(V_IN, DFBEndpointType::PRODUCER),
                dfb_binding(K_WRITER_IN, DFBEndpointType::PRODUCER),
                dfb_binding(V_WRITER_IN, DFBEndpointType::PRODUCER),
            },
        .semaphore_bindings =
            {
                SemaphoreBinding{.semaphore_spec_name = SENDER_SEM, .accessor_name = *SENDER_SEM},
                SemaphoreBinding{.semaphore_spec_name = RECEIVER_SEM, .accessor_name = *RECEIVER_SEM},
                SemaphoreBinding{.semaphore_spec_name = VALID_SEM, .accessor_name = *VALID_SEM},
                SemaphoreBinding{.semaphore_spec_name = RECEIVER_B_SEM, .accessor_name = *RECEIVER_B_SEM},
                SemaphoreBinding{.semaphore_spec_name = SENDER_V_SEM, .accessor_name = *SENDER_V_SEM},
                SemaphoreBinding{.semaphore_spec_name = BUDDY_GATE_SEM, .accessor_name = *BUDDY_GATE_SEM},
            },
        .tensor_bindings =
            {
                tensor_binding(INPUT_Q),
                tensor_binding(INPUT_K),
                tensor_binding(INPUT_V),
                tensor_binding(GATHERED_K),
                tensor_binding(GATHERED_V),
                tensor_binding(JOINT_Q),
                tensor_binding(JOINT_K),
                tensor_binding(JOINT_V),
            },
        .global_semaphore_bindings =
            {
                GlobalSemaphoreBinding{
                    .global_semaphore_parameter_name = LINK_SEMAPHORES[0],
                    .accessor_name = *LINK_SEMAPHORES[0],
                },
                GlobalSemaphoreBinding{
                    .global_semaphore_parameter_name = LINK_SEMAPHORES[1],
                    .accessor_name = *LINK_SEMAPHORES[1],
                },
            },
        .compile_time_args =
            {
                {"B", B},
                {"NH", NH},
                {"DHt", DHt},
                {"Sq_chunk_t", Sq_chunk_t},
                {"Sk_chunk_t", Sk_chunk_t},
                {"local_padded_Nt", local_padded_Nt},
                {"padded_Nt", padded_Nt},
                {"logical_n_ct", static_cast<uint32_t>(args.logical_n)},
                {"logical_nt_ct", logical_nt},
                {"Lt", Lt},
                {"L", L},
                {"num_local_q_chunks", num_local_q_chunks},
                {"num_local_k_chunks", num_local_k_chunks},
                {"num_joint_k_chunks", num_joint_k_chunks},
                {"num_q_chunks", num_q_chunks},
                {"ring_size_ct", args.ring_size},
                {"qk_subblock_h", qk_out_subblock_h},
                {"mcast_enabled", mcast_enabled},
                {"stream_q", stream_q},
                // Trace-safe logical_n: presence flag.
                {"has_logical_n_tensor", has_logical_n_tensor},
            },
        .runtime_arg_schema =
            {
                .runtime_arg_names =
                    {
                        "q_base",          "q_stride",        "q_count",          "is_chain_participant",
                        "is_injector",     "is_sink",         "prev_physical_x",  "prev_physical_y",
                        "next_physical_x", "next_physical_y", "mcast_num_dests",  "mcast_sender_wait",
                        "is_mux_writer",   "num_links",       "ring_size",        "ring_index",
                        "direction",       "dedup_role",      "buddy_injector_x", "buddy_injector_y",
                    },
            },
        .hw_config = create_reader_datamovement_config(),
    };
    if (has_logical_n_tensor) {
        reader.dfb_bindings.push_back(dfb_binding(DERIVED, DFBEndpointType::PRODUCER));
        reader.tensor_bindings.push_back(tensor_binding(LOGICAL_N));
    }

    // Non-fabric writer: columns 0..(sdpa_grid.x-3)
    // sdpa_grid.x-2 and sdpa_grid.x-1 are fabric MUX client columns
    CoreRange sdpa_writer_range({0, 0}, {sdpa_grid.x - 3, sdpa_grid.y - 1});
    KernelSpec writer{
        .unique_id = WRITER,
        .source = "ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels/dataflow/exp_ring_joint_writer.cpp",
        .compiler_options = {.defines = kernel_defines},
        .dfb_bindings =
            {
                dfb_binding(SCALE_IN, DFBEndpointType::PRODUCER),
                dfb_binding(IDENTITY_SCALE_IN, DFBEndpointType::PRODUCER),
                dfb_binding(COL_IDENTITY, DFBEndpointType::PRODUCER),
                dfb_binding(OUT, DFBEndpointType::CONSUMER),
                // Drained by the fabric writer only; every writer builds the views.
                dfb_binding(K_WRITER_IN, DFBEndpointType::CONSUMER),
                dfb_binding(V_WRITER_IN, DFBEndpointType::CONSUMER),
            },
        .tensor_bindings =
            {
                tensor_binding(OUTPUT),
                // Zero-seq when no joint; unused at runtime (L=0 => no joint writes).
                tensor_binding(JOINT_OUTPUT),
            },
        .compile_time_args =
            {
                {"B", B},
                {"NH", NH},
                {"DHt", DHt},
                {"Sq_chunk_t", Sq_chunk_t},
                {"Sk_chunk_t", Sk_chunk_t},
                {"local_padded_Nt", local_padded_Nt},
                {"logical_n_ct", static_cast<uint32_t>(args.logical_n)},
                {"logical_nt_ct", logical_nt},
                {"Lt", Lt},
                {"L", L},
                {"num_local_q_chunks", num_local_q_chunks},
                {"num_local_k_chunks", num_local_k_chunks},
                {"num_joint_k_chunks", num_joint_k_chunks},
                {"num_q_chunks", num_q_chunks},
                {"identity_scalar_packed", packed_identity_scalar},
                {"scale_val", scale_packed},
                {"ring_size_ct", args.ring_size},
                {"global_n_partial_col", global_n_partial_col},
                {"joint_l_partial_col", joint_l_partial_col},
                {"out_subblock_h", static_cast<uint32_t>(out_out_subblock_h)},
                {"has_logical_n_tensor", has_logical_n_tensor},
            },
        .runtime_arg_schema =
            {
                .runtime_arg_names =
                    {
                        "q_base",
                        "q_stride",
                        "q_count",
                        "ring_size",
                        "ring_index",
                        "direction",
                    },
            },
        .hw_config = create_writer_datamovement_config(),
    };
    if (needs_lightweight_mask) {
        writer.dfb_bindings.push_back(dfb_binding(MASK_IN, DFBEndpointType::PRODUCER));
    }
    if (has_logical_n_tensor) {
        writer.tensor_bindings.push_back(tensor_binding(LOGICAL_N));
    }

    // Fabric writer splits: the non-fabric writer plus the integrated K/V all-gather on the MUX client columns.
    Group<KernelSpec> fabric_writers;
    for (const auto& split : writer_splits) {
        if (split.nodes.empty()) {
            continue;
        }
        KernelSpec fabric_writer = writer;
        fabric_writer.unique_id = split.name;
        fabric_writer.compiler_options.defines = KernelSpec::CompilerOptions::Defines(writer_fabric_defines);
        fabric_writer.tensor_bindings.push_back(tensor_binding(GATHERED_K));
        fabric_writer.tensor_bindings.push_back(tensor_binding(GATHERED_V));
        fabric_writer.global_semaphore_bindings.push_back(GlobalSemaphoreBinding{
            .global_semaphore_parameter_name = LINK_SEMAPHORES.at(split.out_ready_link),
            .accessor_name = "out_ready",
        });
        fabric_writer.compile_time_args.emplace("ag_packet_size_in_pages", ag_packet_size_in_pages);
        fabric_writer.compile_time_args.emplace("ag_page_size", ag_page_size);
        for (const char* name : {
                 "injector_noc_x",
                 "injector_noc_y",
                 "num_muxes_in_direction",
                 "my_mux_index",
                 "ag_output_Wt",
                 "ag_output_Ht",
                 "dedup_skip_forward",
             }) {
            fabric_writer.runtime_arg_schema.runtime_arg_names.push_back(name);
        }
        if (split.mux.has_value()) {
            fabric_writer.advanced_options.fabric_mux_bindings.push_back(FabricMuxBinding{
                .fabric_mux_spec_name = *split.mux,
                .accessor_name = "mux",
            });
        }
        fabric_writers.push_back(std::move(fabric_writer));
    }

    auto compute_hw_config = to_compute_hardware_config(args.compute_kernel_config);
    KernelSpec compute{
        .unique_id = COMPUTE,
        .source = "ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels/compute/exp_ring_joint_sdpa.cpp",
        .compiler_options = {.defines = kernel_defines, .opt_level = KernelBuildOptLevel::O3},
        .dfb_bindings =
            {
                dfb_binding(Q_IN, DFBEndpointType::CONSUMER),
                dfb_binding(K_IN, DFBEndpointType::CONSUMER),
                dfb_binding(V_IN, DFBEndpointType::CONSUMER),
                dfb_binding(SCALE_IN, DFBEndpointType::CONSUMER),
                dfb_binding(IDENTITY_SCALE_IN, DFBEndpointType::CONSUMER),
                dfb_binding(COL_IDENTITY, DFBEndpointType::CONSUMER),
                dfb_binding(OUT, DFBEndpointType::PRODUCER),
            },
        // Streaming-only compute kernel: NH and the classic matmul block params (in0_block_w,
        // num_subblocks, num_blocks) are not consumed — only the subblock shapes are.
        .compile_time_args =
            {
                {"DHt", DHt},
                {"Sq_chunk_t", Sq_chunk_t},
                {"Sk_chunk_t", Sk_chunk_t},
                {"local_padded_N", local_padded_N},
                {"local_padded_Nt", local_padded_Nt},
                {"logical_n_ct", static_cast<uint32_t>(args.logical_n)},
                {"logical_nt_ct", logical_nt},
                {"Lt", Lt},
                {"L", L},
                {"num_local_k_chunks", num_local_k_chunks},
                {"num_joint_k_chunks", num_joint_k_chunks},
                {"ring_size_ct", args.ring_size},
                {"qk_subblock_w", qk_out_subblock_w},
                {"qk_subblock_h", qk_out_subblock_h},
                {"out_subblock_w", out_out_subblock_w},
                {"out_subblock_h", out_out_subblock_h},
                {"scale_fp32", scale_packed},
                {"use_streaming_compute", use_streaming_compute},
                {"global_n_partial_col", global_n_partial_col},
                {"joint_l_partial_col", joint_l_partial_col},
                {"stream_q", stream_q},
                // Single-pass programs keep the original persist-in-scratch accumulator path: the L1
                // state FIFO only earns its per-iteration entry/exit cost (redirected packs + a dual
                // max write) when several head-passes share a core. The 1-pass shapes are gated by
                // utilization-band perf tests calibrated on the scratch path.
                {"use_state_fifo", num_passes > 1},
                // Trace-safe logical_n: compute reads the live values from the reader's derived buffer.
                {"has_logical_n_tensor", has_logical_n_tensor},
            },
        .runtime_arg_schema =
            {
                .runtime_arg_names =
                    {
                        "q_base",
                        "q_stride",
                        "q_count",
                        "ring_size",
                        "ring_index",
                        "direction",
                    },
            },
        .hw_config = compute_hw_config,
    };
    // Compute's own scratch and state buffers: it both fills and drains each of them.
    std::vector<DFBSpecName> compute_self_loops = {
        MAX_IN,
        PREV_OUT,
        SUM_OUT,
        SIGNAL,
        MAX_OUT,
        QK_IM,
        OUT_IM_A,
        OUT_IM_B,
        MAX_A,
        MAX_B,
        SUM_A,
        SUM_B,
        EXP_MAX_DIFF};
    if (use_streaming_compute) {
        compute_self_loops.push_back(RECIP_SCRATCH);
        compute_self_loops.push_back(SUM_IN);
    }
    for (const auto& dfb : compute_self_loops) {
        compute.dfb_bindings.push_back(dfb_binding(dfb, DFBEndpointType::PRODUCER));
        compute.dfb_bindings.push_back(dfb_binding(dfb, DFBEndpointType::CONSUMER));
    }
    if (needs_lightweight_mask) {
        compute.dfb_bindings.push_back(dfb_binding(MASK_IN, DFBEndpointType::CONSUMER));
    }
    if (has_logical_n_tensor) {
        compute.dfb_bindings.push_back(dfb_binding(DERIVED, DFBEndpointType::CONSUMER));
    }

    Group<WorkUnitSpec> work_units;
    work_units.push_back(WorkUnitSpec{
        .name = *WRITER,
        .kernels = {READER, WRITER, COMPUTE},
        .target_nodes = CoreRangeSet(sdpa_writer_range),
    });
    for (const auto& split : writer_splits) {
        if (split.nodes.empty()) {
            continue;
        }
        work_units.push_back(WorkUnitSpec{
            .name = *split.name,
            .kernels = {READER, split.name, COMPUTE},
            .target_nodes = CoreRangeSet(split.nodes),
        });
    }

    KernelRunArgs reader_run_args{.kernel = READER};
    KernelRunArgs writer_run_args{.kernel = WRITER};
    KernelRunArgs compute_run_args{.kernel = COMPUTE};
    std::map<uint32_t, KernelRunArgs> fabric_writer_run_args;
    for (uint32_t i = 0; i < writer_splits.size(); ++i) {
        if (!writer_splits[i].nodes.empty()) {
            fabric_writer_run_args.emplace(i, KernelRunArgs{.kernel = writer_splits[i].name});
        }
    }

    // Set reader rt args
    for (uint32_t i = 0; i < num_sdpa_cores; ++i) {
        CoreCoord core = {i % sdpa_grid.x, i / sdpa_grid.x};

        // Row-aligned head-serial work descriptor: chunks q_base + p*q_stride, p in [0, q_count).
        const auto& work = core_work.at(i);

        // Direction: top half of rows = backward (0), bottom half = forward (1)
        const uint32_t direction = (core.y < num_workers_per_link) ? 0 : 1;

        // log the above
        log_debug(tt::LogOp, "core: {}", i);
        log_debug(tt::LogOp, "x={},y={}", core.x, core.y);
        log_debug(tt::LogOp, "q_base={}, q_stride={}, q_count={}", work.q_base, work.q_stride, work.q_count);

        // Chain runtime args for store-and-forward
        const auto& chain = core_chain_info.at(i);

        log_debug(
            tt::LogOp,
            "core logical=({},{})->phys=({},{}), q_base={} stride={} count={}, chain={{part:{}, inj:{}, sink:{}}}",
            core.x,
            core.y,
            core_work.at(i).physical_core.x,
            core_work.at(i).physical_core.y,
            work.q_base,
            work.q_stride,
            work.q_count,
            chain.participates,
            chain.is_injector,
            chain.is_sink);

        // Determine if this core's writer has a valid MUX connection (for reader-side forwarding).
        // Split-head dedup follower rows forward nothing, so their clients do not connect and
        // their readers do not feed the fabric writer views (k_writer_in / v_writer_in) at all.
        const bool row_forwards = row_dedup_role.at(core.y) != 2;
        const bool is_mux_writer = (core.x >= sdpa_grid.x - 2);
        bool is_mux_writer_valid = false;
        if (is_mux_writer && row_forwards) {
            const uint32_t half_within_col = core.y / num_workers_per_link;
            const bool is_backward = (half_within_col == 0);
            const uint32_t link = (core.x == sdpa_grid.x - 1) ? 1 : 0;
            const bool link_in_range = (link < args.num_links) && (link < mux_backward_logical_cores.size()) &&
                                       (link < mux_forward_logical_cores.size());
            if (link_in_range) {
                const bool valid = is_backward ? backward_coord.has_value() : forward_coord.has_value();
                is_mux_writer_valid = valid;
            }
        }
        // The per-link GlobalSemaphores for chunk-level sync are bindings of the program.
        AddRuntimeArgsForNode(
            reader_run_args.runtime_arg_values,
            core,
            {
                {"q_base", work.q_base},
                {"q_stride", work.q_stride},
                {"q_count", work.q_count},
                {"is_chain_participant", chain.participates},
                {"is_injector", chain.is_injector},
                {"is_sink", chain.is_sink},
                {"prev_physical_x", static_cast<uint32_t>(chain.prev_physical.x)},
                {"prev_physical_y", static_cast<uint32_t>(chain.prev_physical.y)},
                {"next_physical_x", static_cast<uint32_t>(chain.next_physical.x)},
                {"next_physical_y", static_cast<uint32_t>(chain.next_physical.y)},
                {"mcast_num_dests", chain.mcast_num_dests},
                {"mcast_sender_wait", chain.mcast_sender_wait},
                {"is_mux_writer", is_mux_writer_valid},
                {"num_links", args.num_links},
                // Fused-op synchronization: ring_size, ring_index, direction
                {"ring_size", static_cast<uint32_t>(args.ring_size)},
                {"ring_index", device_index},
                {"direction", direction},
                // Split-head forwarding dedup descriptor (meaningful on injector cores only).
                {"dedup_role", row_dedup_role.at(core.y)},
                {"buddy_injector_x", static_cast<uint32_t>(row_buddy_injector.at(core.y).x)},
                {"buddy_injector_y", static_cast<uint32_t>(row_buddy_injector.at(core.y).y)},
            });

        // Writer args
        KernelRunArgs& this_writer_run_args =
            is_mux_writer ? fabric_writer_run_args.at(fabric_writer_of(core)) : writer_run_args;
        AddRuntimeArgsForNode(
            this_writer_run_args.runtime_arg_values,
            core,
            {
                {"q_base", work.q_base},
                {"q_stride", work.q_stride},
                {"q_count", work.q_count},
                {"ring_size", static_cast<uint32_t>(args.ring_size)},
                {"ring_index", device_index},
                {"direction", direction},
            });

        if (is_mux_writer) {
            // Direction is determined by row half: top half = backward, bottom half = forward.
            // Link is determined by column: col sdpa_grid.x-2 = link 0, col sdpa_grid.x-1 = link 1.
            const uint32_t link = (core.x == sdpa_grid.x - 1) ? 1 : 0;

            // MUX writer RT args: injector coords, AG params, forwarding dedup flag. The out_ready
            // semaphore is the binding of this core's writer split.
            // The injector this MUX writer signals is its own row's injector: all passes of a
            // row share one injector, and this atomic-inc destination is baked once for the
            // whole op. A participating row without an injector is a host bug, not a runtime
            // condition, so fail loudly instead of signaling core (0,0).
            const auto& row_injector = injector_physical_by_row.at(core.y);
            TT_FATAL(
                row_injector.has_value(),
                "MUX writer core ({},{}) has no injector for row {}: chain construction is inconsistent.",
                core.x,
                core.y,
                core.y);
            const CoreCoord injector_physical = row_injector.value();
            AddRuntimeArgsForNode(
                this_writer_run_args.runtime_arg_values,
                core,
                {
                    {"injector_noc_x", static_cast<uint32_t>(injector_physical.x)},
                    {"injector_noc_y", static_cast<uint32_t>(injector_physical.y)},
                    {"num_muxes_in_direction", args.num_links},
                    {"my_mux_index", link},
                    {"ag_output_Wt", ag_output_Wt},
                    {"ag_output_Ht", ag_output_Ht},
                    // Split-head forwarding dedup: follower rows' clients skip fabric data + semincs
                    // (the leader row of the pair sends byte-identical packets).
                    {"dedup_skip_forward", row_dedup_role.at(core.y) == 2 ? 1u : 0u},
                });
        }

        // Compute args
        AddRuntimeArgsForNode(
            compute_run_args.runtime_arg_values,
            core,
            {
                {"q_base", work.q_base},
                {"q_stride", work.q_stride},
                {"q_count", work.q_count},
                {"ring_size", static_cast<uint32_t>(args.ring_size)},
                {"ring_index", device_index},
                {"direction", direction},
            });
    }

    Group<KernelSpec> kernels;
    kernels.push_back(std::move(reader));
    kernels.push_back(std::move(writer));
    for (auto& fabric_writer : fabric_writers) {
        kernels.push_back(std::move(fabric_writer));
    }
    kernels.push_back(std::move(compute));

    Group<TensorParameter> tensor_parameters = {
        TensorParameter{.unique_id = INPUT_Q, .spec = input_tensor_q.mesh_tensor().tensor_spec()},
        TensorParameter{.unique_id = INPUT_K, .spec = input_tensor_k.mesh_tensor().tensor_spec()},
        TensorParameter{.unique_id = INPUT_V, .spec = input_tensor_v.mesh_tensor().tensor_spec()},
        TensorParameter{.unique_id = GATHERED_K, .spec = gathered_input_tensor_k.mesh_tensor().tensor_spec()},
        TensorParameter{.unique_id = GATHERED_V, .spec = gathered_input_tensor_v.mesh_tensor().tensor_spec()},
        TensorParameter{.unique_id = JOINT_Q, .spec = joint_tensor_q.mesh_tensor().tensor_spec()},
        TensorParameter{.unique_id = JOINT_K, .spec = joint_tensor_k.mesh_tensor().tensor_spec()},
        TensorParameter{.unique_id = JOINT_V, .spec = joint_tensor_v.mesh_tensor().tensor_spec()},
        TensorParameter{.unique_id = OUTPUT, .spec = output_tensor.mesh_tensor().tensor_spec()},
        TensorParameter{.unique_id = JOINT_OUTPUT, .spec = joint_output_tensor.mesh_tensor().tensor_spec()},
    };
    if (has_logical_n_tensor) {
        tensor_parameters.push_back(
            TensorParameter{.unique_id = LOGICAL_N, .spec = tensor_args.logical_n_tensor->mesh_tensor().tensor_spec()});
    }

    ProgramSpec spec{
        .name = "exp_ring_joint_sdpa",
        .kernels = std::move(kernels),
        .dataflow_buffers = std::move(dataflow_buffers),
        .semaphores = std::move(semaphores),
        .tensor_parameters = std::move(tensor_parameters),
        .global_semaphore_parameters =
            {
                GlobalSemaphoreParameter{.unique_id = LINK_SEMAPHORES[0]},
                GlobalSemaphoreParameter{.unique_id = LINK_SEMAPHORES[1]},
            },
        .work_units = std::move(work_units),
    };
    spec.advanced_options.fabric_muxes = std::move(fabric_muxes);

    ProgramRunArgs run_params;
    run_params.kernel_run_args.push_back(std::move(reader_run_args));
    run_params.kernel_run_args.push_back(std::move(writer_run_args));
    for (auto& [split, run_args] : fabric_writer_run_args) {
        run_params.kernel_run_args.push_back(std::move(run_args));
    }
    run_params.kernel_run_args.push_back(std::move(compute_run_args));
    bind_parameters(args, tensor_args, tensor_return_value, run_params);

    return MeshWorkloadArtifacts::PerCoordProgram{
        .range = ttnn::MeshCoordinateRange(coord),
        .spec = std::move(spec),
        .run_params = std::move(run_params),
    };
}

}  // namespace CMAKE_UNIQUE_NAMESPACE
}  // namespace

// Exp ring-joint SDPA builds one program per coord: device_index / forward_coord / backward_coord
// and the fabric targets of the MUXes all depend on the mesh coordinate, so programs cannot be
// shared across coords.
ttnn::device_operation::MeshWorkloadArtifacts ExpRingJointSDPAMeshWorkloadFactory::create_mesh_workload_artifacts(
    const ExpRingJointSDPAParams& operation_attributes,
    const ExpRingJointSDPAInputs& tensor_args,
    ExpRingJointSDPAResult& tensor_return_value,
    const ttnn::MeshCoordinateRangeSet& tensor_coords) {
    ttnn::device_operation::MeshWorkloadArtifacts artifacts;
    const auto coords = tensor_coords.coords();
    artifacts.programs.reserve(coords.size());
    for (const auto& coord : coords) {
        artifacts.programs.push_back(CMAKE_UNIQUE_NAMESPACE::build_exp_ring_joint_sdpa_program_at(
            operation_attributes, tensor_args, tensor_return_value, coord));
    }
    return artifacts;
}

tt::tt_metal::ProgramRunArgs ExpRingJointSDPAMeshWorkloadFactory::override_runtime_arguments(
    const ExpRingJointSDPAParams& operation_attributes,
    const ExpRingJointSDPAInputs& tensor_args,
    ExpRingJointSDPAResult& tensor_return_value,
    const ttnn::MeshCoordinateRange& /*range*/) {
    // Every tensor binding, and the hash-excluded per-link GlobalSemaphores: the semaphores are not in the
    // program-cache key, so a cache hit may bring a different set.
    tt::tt_metal::ProgramRunArgs run_args;
    CMAKE_UNIQUE_NAMESPACE::bind_parameters(operation_attributes, tensor_args, tensor_return_value, run_args);
    return run_args;
}

}  // namespace ttnn::prim
